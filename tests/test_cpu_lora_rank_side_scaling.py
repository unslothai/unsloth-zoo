# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

import copy

import pytest
import torch

peft = pytest.importorskip("peft")
from peft import LoraConfig, get_peft_model  # noqa: E402
from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from unsloth_zoo.cpu import ops  # noqa: E402

WIDTH, ROWS = 48, 32


class _Net(torch.nn.Module):
    def __init__(self, width = WIDTH):
        super().__init__()
        self.up = torch.nn.Linear(width, 2 * width, bias = False)
        self.down = torch.nn.Linear(2 * width, width, bias = False)

    def forward(self, x):
        return self.down(torch.nn.functional.silu(self.up(x)))


class _WideMuls(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        kwargs = kwargs or {}
        if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar) and isinstance(args[0], torch.Tensor) \
                and args[0].dim() == 2 and args[0].shape[0] == ROWS and args[0].shape[1] in (WIDTH, 2 * WIDTH) \
                and (not isinstance(args[1], torch.Tensor) or args[1].numel() == 1):
            self.count += 1
        return func(*args, **kwargs)


def _model(dtype, r = 8, alpha = 16, use_rslora = False, use_dora = False, lora_bias = False, dropout = 0.0,
           adapters = 1):
    torch.manual_seed(0)
    net = _Net().to(dtype)
    config = lambda: LoraConfig(r = r, lora_alpha = alpha, target_modules = ["up", "down"],  # noqa: E731
                                lora_dropout = dropout, use_dora = use_dora, use_rslora = use_rslora,
                                lora_bias = lora_bias)
    model = get_peft_model(net, config())
    for k in range(1, adapters):
        model.add_adapter(f"extra{k}", config())
    if adapters > 1:
        model.base_model.set_adapter(["default"] + [f"extra{k}" for k in range(1, adapters)])
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.05)
    return model


def _step(model, x, amp_dtype):
    model.zero_grad(set_to_none = True)
    torch.manual_seed(1)
    x = x.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype = amp_dtype, enabled = amp_dtype is not None, cache_enabled = False):
        out = model(x)
        loss = (out.float() * torch.linspace(-1, 1, out.numel()).view_as(out)).sum()
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    grads["input"] = x.grad.clone()
    return out.detach(), loss.detach(), grads


@pytest.fixture
def stock_forward():
    original = LoraLinear.forward
    stock = getattr(original, "_unsloth_original", original)
    LoraLinear.forward = stock
    yield stock
    LoraLinear.forward = original


def _run(model, x, amp, patched, stock):
    LoraLinear.forward = stock
    if patched:
        assert ops.patch_peft_lora_rank_side_scaling()
    with _WideMuls() as muls:
        out, loss, grads = _step(model, x, amp)
    LoraLinear.forward = stock
    return out, loss, grads, muls.count


_PRECISIONS = [(torch.float32, None), (torch.bfloat16, torch.bfloat16), (torch.float32, torch.bfloat16)]


@pytest.mark.parametrize("precision", _PRECISIONS, ids = ["fp32", "bf16_autocast", "fp32_autocast"])
@pytest.mark.parametrize("r,alpha,rslora", [(16, 16, False), (8, 16, False), (16, 8, False), (16, 64, True)],
                         ids = ["scale1", "scale2", "scale0.5", "rslora16"])
def test_same_bits_without_wide_multiplies(precision, r, alpha, rslora, stock_forward):
    dtype, amp = precision
    model = _model(dtype, r = r, alpha = alpha, use_rslora = rslora)
    x = torch.randn(ROWS, WIDTH).to(dtype)
    ref = _run(copy.deepcopy(model), x, amp, False, stock_forward)
    new = _run(model, x, amp, True, stock_forward)
    # PEFT multiplies both LoRA outputs forward and their gradients backward.
    assert ref[3] == 4
    assert new[3] == 0
    assert torch.equal(new[0], ref[0]) and new[0].dtype == ref[0].dtype
    assert torch.equal(new[1], ref[1])
    assert new[2].keys() == ref[2].keys() and len(ref[2]) == 5
    for name in ref[2]:
        assert torch.equal(new[2][name], ref[2][name]), name


@pytest.mark.parametrize("case", ["scale1.5", "rslora_not_pow2", "dora", "lora_bias", "dropout", "merged",
                                  "disabled", "two_adapters"])
def test_peft_forward_kept_or_same_bits(case, stock_forward):
    kwargs = {"scale1.5": dict(r = 16, alpha = 24), "rslora_not_pow2": dict(r = 8, alpha = 16, use_rslora = True),
              "dora": dict(use_dora = True), "lora_bias": dict(lora_bias = True), "dropout": dict(dropout = 0.1),
              "two_adapters": dict(adapters = 2)}.get(case, {})
    model = _model(torch.float32, **kwargs)
    if case == "lora_bias":
        for name, p in model.named_parameters():
            if "lora_B" in name and name.endswith("bias"):
                torch.nn.init.normal_(p, std = 0.05)
    if case == "merged":
        model.merge_adapter()
    x = torch.randn(ROWS, WIDTH)
    run = lambda m, patched: _run(m, x, None, patched, stock_forward)  # noqa: E731
    if case == "disabled":
        with model.disable_adapter():
            ref, new = run(copy.deepcopy(model), False), run(model, True)
    else:
        ref, new = run(copy.deepcopy(model), False), run(model, True)
    if case in ("dropout", "two_adapters"):
        assert ref[3] > 0 and new[3] == 0  # vanilla adapters: still the rank-side path
    else:
        assert new[3] == ref[3]
    assert torch.equal(new[1], ref[1])
    for name in ref[2]:
        assert torch.equal(new[2][name], ref[2][name]), name


def test_peft_forward_kept_for_adapter_names(stock_forward):
    model = _model(torch.float32).eval()  # PEFT takes adapter_names in inference only
    x = torch.randn(ROWS, WIDTH)
    names = ["default"] * (ROWS // 2) + ["__base__"] * (ROWS // 2)
    LoraLinear.forward = stock_forward
    ref = model(x, adapter_names = names)
    assert ops.patch_peft_lora_rank_side_scaling()
    assert torch.equal(model(x, adapter_names = names), ref)


def test_peft_forward_kept_for_decode_rows(stock_forward):
    model = _model(torch.float32)
    layer = model.base_model.model.up
    assert ops._rank_side_scaling(layer, torch.randn(ROWS, WIDTH), (), {}) == [("default", 2.0)]
    assert ops._rank_side_scaling(layer, torch.randn(2, ROWS // 2 - 1, WIDTH), (), {}) is None
    assert ops._rank_side_scaling(layer, torch.randn(1, 1, WIDTH), (), {}) is None
    x = torch.randn(1, WIDTH)
    ref = _run(copy.deepcopy(model), x, None, False, stock_forward)
    new = _run(model, x, None, True, stock_forward)
    assert torch.equal(new[0], ref[0]) and torch.equal(new[1], ref[1])


def test_peft_forward_kept_under_compile(monkeypatch, stock_forward):
    model = _model(torch.float32)
    x = torch.randn(ROWS, WIDTH)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    ref, new = _run(copy.deepcopy(model), x, None, False, stock_forward), _run(model, x, None, True, stock_forward)
    assert new[3] == ref[3] == 4


def test_same_bits_compiled(stock_forward):
    model = _model(torch.float32)
    x = torch.randn(ROWS, WIDTH)
    torch._dynamo.reset()
    LoraLinear.forward = stock_forward
    ref = torch.compile(copy.deepcopy(model))(x)
    assert ops.patch_peft_lora_rank_side_scaling()
    torch._dynamo.reset()
    new = torch.compile(model)(x)
    torch._dynamo.reset()
    assert torch.equal(new, ref)


def test_installed_by_cpu_training_defaults(monkeypatch, stock_forward):
    from unsloth_zoo.cpu import trainer
    monkeypatch.delenv("UNSLOTH_CPU_LORA_RANK_SCALING", raising = False)
    trainer.install_cpu_training_defaults()
    assert getattr(LoraLinear.forward, "_unsloth_cpu", False)
    assert ops.patch_peft_lora_rank_side_scaling()
    assert LoraLinear.forward._unsloth_original is stock_forward


def test_kill_switch(monkeypatch, stock_forward):
    from unsloth_zoo.cpu import trainer
    monkeypatch.setenv("UNSLOTH_CPU_LORA_RANK_SCALING", "0")
    trainer.install_cpu_training_defaults()
    assert LoraLinear.forward is stock_forward


def test_fp16_keeps_output_side_scaling(stock_forward):
    # fp16's narrow range: a rank-side multiply can overflow where PEFT's output-side one stays finite.
    model = _model(torch.float32, r = 1, alpha = 16)
    for name, p in model.named_parameters():
        if "lora_A" in name:
            torch.nn.init.constant_(p, 8192.0 / WIDTH)
        if "lora_B" in name:
            torch.nn.init.constant_(p, 1e-3)
    layer = model.base_model.model.up
    x = torch.ones(ROWS, WIDTH)
    with torch.autocast("cpu", dtype = torch.float16):
        LoraLinear.forward = stock_forward
        ref = layer(x)
        assert ops.patch_peft_lora_rank_side_scaling()
        new = layer(x)
    LoraLinear.forward = stock_forward
    assert torch.isfinite(ref).all()
    assert torch.equal(new, ref)


def _compiled_graphs(model, sizes, patched, stock):
    LoraLinear.forward = stock
    if patched:
        assert ops.patch_peft_lora_rank_side_scaling()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    try:
        # The tuned module: PeftModel.forward's context manager breaks fullgraph capture on torch 2.6.
        compiled = torch.compile(model.base_model.model, backend = backend, fullgraph = True, dynamic = True)
        outs = [compiled(torch.randn(n, WIDTH, generator = torch.Generator().manual_seed(n))) for n in sizes]
    finally:
        torch._dynamo.reset()
        LoraLinear.forward = stock
    return len(graphs), outs


def test_row_cutoff_adds_no_compile_guard(stock_forward):
    # The row cutoff must not be traced: with dynamic rows it guarded on 32 and recompiled when crossing it.
    model = _model(torch.float32)
    sizes = (24, 40, 30, 48)
    ref_graphs, ref = _compiled_graphs(copy.deepcopy(model), sizes, False, stock_forward)
    new_graphs, new = _compiled_graphs(model, sizes, True, stock_forward)
    assert new_graphs == ref_graphs == 1
    assert all(torch.equal(a, b) for a, b in zip(new, ref))
