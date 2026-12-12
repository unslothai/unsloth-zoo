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

"""The CPU rank-side LoRA forward adds the base output into B's fresh product instead of allocating a third
[rows, out_features] tensor, with the same bits as PEFT's forward. Hooks on B (or global hooks) keep the
out-of-place sum, since they can hold on to or replace B's output."""

from __future__ import annotations

import pytest
import torch

peft = pytest.importorskip("peft")
from peft import LoraConfig, get_peft_model  # noqa: E402
from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from unsloth_zoo.cpu import ops  # noqa: E402

WIDTH, ROWS = 48, 64


class _Adds(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.out_of_place = 0
        self.in_place = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.add.Tensor and out.dim() >= 2 and out.shape[-2] == ROWS:
            self.out_of_place += 1
        elif func is torch.ops.aten.add_.Tensor and out.dim() >= 2 and out.shape[-2] == ROWS:
            self.in_place += 1
        return out


@pytest.fixture
def stock_forward():
    original = LoraLinear.forward
    stock = getattr(original, "_unsloth_original", original)
    LoraLinear.forward = stock
    yield stock
    LoraLinear.forward = original


def _model(dtype):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(WIDTH, 2 * WIDTH, bias = False), torch.nn.SiLU(),
                              torch.nn.Linear(2 * WIDTH, WIDTH, bias = False)).to(dtype)
    model = get_peft_model(net, LoraConfig(r = 8, lora_alpha = 16, target_modules = ["0", "2"]))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.05)
    return model


def _step(model, x, amp, patched, stock):
    LoraLinear.forward = stock
    if patched:
        assert ops.patch_peft_lora_rank_side_scaling()
    model.zero_grad(set_to_none = True)
    x = x.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype = torch.bfloat16, enabled = amp, cache_enabled = False):
        with _Adds() as adds:  # forward only: backward accumulates the input gradient out of place
            out = model(x)
        (out.float() * torch.linspace(-1, 1, out.numel()).view_as(out)).sum().backward()
    with torch.no_grad(), _Adds() as eval_adds:
        eval_out = model(x)
    LoraLinear.forward = stock
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    grads["input"] = x.grad.clone()
    return out.detach(), eval_out, grads, (adds.in_place, adds.out_of_place, eval_adds.in_place)


def _same(a, b):
    assert a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.parametrize("dtype, amp, batch", [(torch.float32, False, False), (torch.float32, False, True),
                                               (torch.bfloat16, False, False), (torch.float16, False, False),
                                               (torch.float32, True, False)])
def test_in_place_sum_same_bits(stock_forward, dtype, amp, batch):
    model = _model(dtype)
    x = torch.randn(2, ROWS, WIDTH) if batch else torch.randn(ROWS, WIDTH)
    x = x.to(dtype)
    ref = _step(model, x, amp, False, stock_forward)
    new = _step(model, x, amp, True, stock_forward)
    _same(ref[0], new[0])
    _same(ref[1], new[1])
    assert ref[2].keys() == new[2].keys()
    for k in ref[2]:
        _same(ref[2][k], new[2][k])
    in_place, out_of_place, eval_in_place = new[3]
    assert in_place == 2 and out_of_place == 0 and eval_in_place == 2, new[3]


def test_narrower_adapter_keeps_out_of_place_sum(stock_forward):
    # bf16 B with an fp32 base output: the sum is fp32, so B's product cannot hold it.
    model = _model(torch.float32)
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.data = p.data.bfloat16()
    x = torch.randn(ROWS, WIDTH)
    ref = _step(model, x, False, False, stock_forward)
    new = _step(model, x, False, True, stock_forward)
    _same(ref[0], new[0])
    assert new[3][0] == 0 and new[3][2] == 0, new[3]


def test_hooks_keep_out_of_place_sum(stock_forward):
    model = _model(torch.float32)
    x = torch.randn(ROWS, WIDTH)
    ref = _step(model, x, False, False, stock_forward)
    kept = []
    handle = model.base_model.model[0].lora_B["default"].register_forward_hook(lambda m, i, o: kept.append(o))
    try:
        new = _step(model, x, False, True, stock_forward)
    finally:
        handle.remove()
    _same(ref[0], new[0])
    assert new[3][0] == 1  # only the unhooked Linear adds in place
    # The hooked output is still B's own product, untouched by the base output.
    assert not any(torch.equal(o, ref[0]) for o in kept)
    handle = torch.nn.modules.module.register_module_forward_hook(lambda m, i, o: None)
    try:
        new = _step(model, x, False, True, stock_forward)
    finally:
        handle.remove()
    _same(ref[0], new[0])
    assert new[3][0] == 0 and new[3][2] == 0
