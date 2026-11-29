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
"""No-grad CPU calls of a PEFT LoRA Linear (rollout decode, reference forwards) skip PEFT's per-call module dispatch
but compute the same ops in the same order: outputs bitwise equal to PEFT's forward (fp32 / bf16 base, fp32
adapters, with and without CPU autocast); gradients, dropout, hooks, disabled / several adapters and DoRA keep PEFT's
forward, and UNSLOTH_CPU_LORA_NOGRAD_FAST=0 leaves it untouched."""
import pytest
import torch

peft = pytest.importorskip("peft")


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = torch.nn.Linear(64, 96, bias = False)
        self.o = torch.nn.Linear(96, 64, bias = True)

    def forward(self, x):
        return self.o(torch.relu(self.q(x)))


@pytest.fixture
def lora_linear(monkeypatch):
    from peft.tuners.lora.layer import Linear as LoraLinear
    from unsloth_zoo.cpu import ops
    forward = LoraLinear.forward
    while getattr(forward, "_unsloth_cpu_nograd", False):  # an earlier test may have installed the patch already
        forward = forward.__wrapped__
    monkeypatch.setattr(LoraLinear, "forward", forward)  # PEFT's own forward, restored after the test
    monkeypatch.setattr(ops, "LORA_NOGRAD_ENGAGED", [0])
    monkeypatch.delenv("UNSLOTH_CPU_LORA_NOGRAD_FAST", raising = False)
    return LoraLinear


def _model(dropout = 0.0, base_dtype = torch.float32, use_dora = False):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    model = get_peft_model(_Net(), LoraConfig(r = 8, lora_alpha = 16, target_modules = ["q", "o"],
                                               lora_dropout = dropout, use_dora = use_dora))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.05)
        if "base_layer" in name or "lora" not in name:
            p.data = p.data.to(base_dtype) if "lora" not in name else p.data
    model.train()  # rollouts decode in train mode
    return model


@pytest.mark.parametrize("base_dtype,autocast", [(torch.float32, False), (torch.bfloat16, False), (torch.bfloat16, True)])
def test_bitwise_equal_to_peft(lora_linear, base_dtype, autocast):
    from unsloth_zoo.cpu import ops
    model = _model(base_dtype = base_dtype)
    x = torch.randn(3, 5, 64, generator = torch.Generator().manual_seed(1)).to(base_dtype)

    def run():
        with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16, enabled = autocast):
            return model(x)
    reference = run()
    assert ops.patch_peft_lora_nograd_forward() is True
    fast = run()
    assert ops.LORA_NOGRAD_ENGAGED[0] == 2  # both LoRA layers took the fast path
    assert fast.dtype == reference.dtype and torch.equal(fast, reference)


def test_fallbacks(lora_linear, monkeypatch):
    from unsloth_zoo.cpu import ops
    assert ops.patch_peft_lora_nograd_forward() is True
    x = torch.randn(2, 64)
    model = _model()
    model(x).sum().backward()  # gradients: PEFT's forward
    assert ops.LORA_NOGRAD_ENGAGED[0] == 0
    with torch.no_grad():
        with model.disable_adapter():
            model(x)
        assert ops.LORA_NOGRAD_ENGAGED[0] == 0
        handle = model.base_model.model.q.lora_A["default"].register_forward_hook(lambda *a: None)
        model(x)
        handle.remove()
        assert ops.LORA_NOGRAD_ENGAGED[0] == 1  # only the hook-free layer
        _model(dropout = 0.1)(x)
        assert ops.LORA_NOGRAD_ENGAGED[0] == 1
        _model(use_dora = True)(x)
        assert ops.LORA_NOGRAD_ENGAGED[0] == 1


def test_kill_switch(lora_linear, monkeypatch):
    from unsloth_zoo.cpu import ops
    original = lora_linear.forward
    monkeypatch.setenv("UNSLOTH_CPU_LORA_NOGRAD_FAST", "0")
    assert ops.patch_peft_lora_nograd_forward() is False and lora_linear.forward is original
    monkeypatch.delenv("UNSLOTH_CPU_LORA_NOGRAD_FAST")
    assert ops.patch_peft_lora_nograd_forward() is True
    patched = lora_linear.forward
    assert patched is not original and ops.patch_peft_lora_nograd_forward() is True and lora_linear.forward is patched
