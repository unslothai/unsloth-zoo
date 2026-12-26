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

import inspect

import pytest
import torch
import torch.nn.functional as F

qat = pytest.importorskip("torchao.quantization.qat")
from torchao.quantization import quantize_  # noqa: E402
from torchao.utils import TorchAOBaseTensor  # noqa: E402
from unsloth_zoo.fused_losses import unsloth_fused_ce_loss  # noqa: E402
from unsloth_zoo.fused_losses import fused_linear as fl  # noqa: E402
from unsloth_zoo.fused_losses.cross_entropy_loss import lm_head_needs_module_forward  # noqa: E402
from unsloth_zoo.fused_losses.forward_adapter import lm_head_fake_quantize  # noqa: E402

V, H = 256, 64


def _config(scheme):
    from torchao.quantization import Int8DynamicActivationIntxWeightConfig, IntxWeightOnlyConfig
    from torchao.quantization.granularity import PerGroup

    if scheme == "int8-int4":
        return Int8DynamicActivationIntxWeightConfig(weight_dtype = torch.int4, weight_granularity = PerGroup(32))
    return IntxWeightOnlyConfig(weight_dtype = torch.int4, granularity = PerGroup(32))


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(H, V, bias = False)


def _fused_loss(head, hidden, labels):
    hs, w = lm_head_fake_quantize(head, hidden)
    return unsloth_fused_ce_loss(None, hs, w, None, labels, torch_compile = False, lm_head_module = head)


def _stock_loss(head, hidden, labels):
    logits = head(hidden)[:, :-1].reshape(-1, V).float()
    return F.cross_entropy(logits, labels[:, 1:].reshape(-1))


@pytest.mark.parametrize("scheme", ["int8-int4", "intx-weight-only"])
def test_converted_head_labelled_forward(scheme):
    torch.manual_seed(0)
    model = Toy()
    hidden = torch.randn(2, 17, H)
    labels = torch.randint(0, V, (2, 17))
    labels[0, :3] = -100
    quantize_(model, qat.QATConfig(_config(scheme), step = "prepare"))
    with torch.no_grad():
        fake = _fused_loss(model.lm_head, hidden, labels)
    quantize_(model, qat.QATConfig(_config(scheme), step = "convert"))
    head = model.lm_head
    assert isinstance(head.weight, TorchAOBaseTensor)
    assert lm_head_needs_module_forward(head)
    with torch.no_grad():
        loss = _fused_loss(head, hidden, labels)  # Regression: fused ops raised NotImplementedError for this head.
        ref = _stock_loss(head, hidden, labels)
    torch.testing.assert_close(loss, ref, rtol = 1e-5, atol = 1e-5)
    # Convert numerics are the fake quant numerics, up to rounding.
    assert abs(float(loss) - float(fake)) < 1e-2, (float(loss), float(fake))


def test_plain_head_keeps_fused_kernel():
    assert not lm_head_needs_module_forward(torch.nn.Linear(H, V, bias = False))


def test_fused_ops_dequantize_quantized_weight():
    torch.manual_seed(0)
    model = Toy()
    quantize_(model, _config("intx-weight-only"))
    w = model.lm_head.weight
    assert isinstance(w, TorchAOBaseTensor)
    dense = w.dequantize()
    hidden = torch.randn(10, H)
    targets = torch.randint(0, V, (10,))
    with torch.no_grad():
        got = fl.fused_linear_cross_entropy(hidden, w, None, targets, divisor = 10)
        want = fl.fused_linear_cross_entropy(hidden, dense, None, targets, divisor = 10)
        torch.testing.assert_close(got, want)
        torch.testing.assert_close(fl.fused_linear_logprobs(hidden, w, targets),
                                   fl.fused_linear_logprobs(hidden, dense, targets))


@pytest.mark.parametrize("peft_lora", [False, True])
def test_per_tensor_activation_scale_keeps_ignored_rows(peft_lora):
    # Per-tensor activation scale reads ignored rows too (the last hidden row is dropped by the shift).
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig
    from torchao.quantization.granularity import PerTensor

    torch.manual_seed(0)
    model = Toy()
    quantize_(model, Int8DynamicActivationInt8WeightConfig(granularity = PerTensor()))
    head = model.lm_head
    if peft_lora:
        peft = pytest.importorskip("peft")
        from peft.tuners.lora.torchao import TorchaoLoraLinear

        hook = inspect.signature(TorchaoLoraLinear.__init__).parameters.get("get_apply_tensor_subclass")
        if hook is not None and hook.default is hook.empty:
            pytest.skip("this PEFT adds LoRA to a TorchAO layer only for a model Transformers quantized (0.19)")
        model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["lm_head"], init_lora_weights = False))
        head = model.base_model.model.lm_head
    hidden = torch.randn(2, 17, H)
    hidden[:, -1] *= 50
    labels = torch.randint(0, V, (2, 17))
    with torch.no_grad():
        loss = unsloth_fused_ce_loss(None, hidden, None, None, labels, torch_compile = False, lm_head_module = head)
        ref = _stock_loss(head, hidden, labels)
    torch.testing.assert_close(loss, ref, rtol = 1e-5, atol = 1e-5)


def test_float8_linear_head_uses_module_forward_and_matches_stock():
    from torchao.float8 import Float8LinearConfig
    from torchao.float8.float8_linear import Float8Linear
    from unsloth_zoo.fused_losses.forward_adapter import unsloth_fused_lm_head_loss

    torch.manual_seed(0)
    lin = torch.nn.Linear(H, V, bias = False, dtype = torch.bfloat16)
    head = Float8Linear.from_float(lin, Float8LinearConfig(emulate = True))
    assert lm_head_needs_module_forward(head)
    _, w = lm_head_fake_quantize(head, torch.randn(2, 8, H, dtype = torch.bfloat16))
    assert w is None

    hidden_ref = torch.randn(2, 8, H, dtype = torch.bfloat16, requires_grad = True)
    hidden_fused = hidden_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, V, (2, 8))

    head_ref = Float8Linear.from_float(
        torch.nn.Linear(H, V, bias = False, dtype = torch.bfloat16), Float8LinearConfig(emulate = True)
    )
    head_ref.weight.data.copy_(head.weight.data)

    loss_ref = _stock_loss(head_ref, hidden_ref, labels)
    loss_ref.backward()

    loss_fused = unsloth_fused_lm_head_loss(hidden_fused, head, labels, torch_compile = False)
    loss_fused.backward()

    # Raw unquantized loss differs from FP8 emulated loss, proving FP8 forward/backward ran.
    with torch.no_grad():
        raw_logits = F.linear(hidden_ref.detach(), head.weight.detach())[:, :-1].reshape(-1, V).float()
        loss_raw = F.cross_entropy(raw_logits, labels[:, 1:].reshape(-1))
    assert abs(float(loss_ref.detach()) - float(loss_raw)) > 1e-4
    torch.testing.assert_close(loss_fused, loss_ref, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(hidden_fused.grad, hidden_ref.grad, rtol = 1e-4, atol = 1e-4)
    torch.testing.assert_close(head.weight.grad, head_ref.weight.grad, rtol = 1e-4, atol = 1e-4)


@pytest.mark.parametrize("scheme", ["nvfp4", "mxfp8"])
def test_forward_fake_quant_qat_head_needs_module_forward(scheme):
    from torchao.prototype.mx_formats import (
        MXDynamicActivationMXWeightConfig,
        NVFP4DynamicActivationNVFP4WeightConfig,
    )

    cfg = (
        NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel = False)
        if scheme == "nvfp4"
        else MXDynamicActivationMXWeightConfig(
            activation_dtype = torch.float8_e4m3fn, weight_dtype = torch.float8_e4m3fn
        )
    )
    model = Toy().to(torch.bfloat16)
    quantize_(model, qat.QATConfig(cfg, step = "prepare"))
    assert lm_head_needs_module_forward(model.lm_head)
    _, w = lm_head_fake_quantize(model.lm_head, torch.randn(2, 4, H, dtype = torch.bfloat16))
    assert w is None

    # The real NVFP4 / MX matmul needs FP4 / MX tensor cores; stand in for it with a forward that differs from
    # hidden @ weight.T, so a loss that skips the head's forward cannot match the stock one.
    from unsloth_zoo.fused_losses.forward_adapter import unsloth_fused_lm_head_loss

    head = model.lm_head
    head.forward = lambda x: F.linear(x, head.weight.detach().float().round_(decimals = 1).to(x.dtype) * 0.5)
    hidden = torch.randn(2, 8, H, dtype = torch.bfloat16)
    labels = torch.randint(0, V, (2, 8))
    with torch.no_grad():
        loss = unsloth_fused_lm_head_loss(hidden, head, labels, torch_compile = False)
        ref = _stock_loss(head, hidden, labels)
        raw = F.cross_entropy(
            F.linear(hidden, head.weight)[:, :-1].reshape(-1, V).float(), labels[:, 1:].reshape(-1)
        )
    assert abs(float(ref) - float(raw)) > 1e-3
    torch.testing.assert_close(loss, ref, rtol = 1e-4, atol = 1e-4)

    peft = pytest.importorskip("peft")
    wrapped = peft.utils.other.ModulesToSaveWrapper(model.lm_head, "default")
    assert lm_head_needs_module_forward(wrapped)
