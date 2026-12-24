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

"""merge_and_unload into a 4-bit expert stack keeps a LoRA smaller than half a 4-bit step."""

import pytest
import torch
import torch.nn as nn

bnb = pytest.importorskip("bitsandbytes")
peft = pytest.importorskip("peft")

from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as M  # noqa: E402

SHAPE = (4, 96, 64)


class _Experts(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.gate_up_proj = stack


class _Moe(nn.Module):
    def __init__(self, stack):
        super().__init__()
        self.experts = _Experts(stack)


def _dense(param):
    return M._dequantize_bnb4bit_expert_weights(param, torch.float32).float()


@pytest.mark.parametrize("mode", ["auto", "nearest"])
def test_merge_and_unload_keeps_a_small_expert_lora(monkeypatch, mode):
    lora_merge = pytest.importorskip("unsloth.models.lora_merge")
    if not hasattr(lora_merge, "merge_nf4_stack"):
        pytest.skip("this unsloth quantizes merged expert stacks again")
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
    M.patch_peft_param_wrapper_4bit_expert_shape()
    M.patch_peft_param_wrapper_merge_4bit()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    stack = M._make_expert_params4bit(
        (torch.randn(SHAPE) * 0.02).to(device), requires_grad = False, quant_type = "nf4"
    )
    if getattr(stack, "quant_state", None) is None:
        stack = stack._quantize(device)
    stack._original_shape = torch.Size(SHAPE)
    try:
        config = peft.LoraConfig(r = 4, target_modules = [], target_parameters = ["experts.gate_up_proj"])
        model = peft.get_peft_model(_Moe(stack), config)
    except (TypeError, ValueError) as error:
        pytest.skip(f"this PEFT has no LoRA for parameters: {error}")
    layer = next(m for m in model.modules() if getattr(m, "parameter_name", None) == "gate_up_proj")
    base = _dense(stack)
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_()
        layer.lora_B["default"].weight *= 0.01 * base.norm() / layer.get_delta_weight("default").norm()
    delta = layer.get_delta_weight("default").detach().float()
    merged = _dense(model.merge_and_unload().experts.gate_up_proj)
    share = float(((merged - base) * delta).sum() / delta.square().sum())
    assert merged.shape == SHAPE
    assert share < 0.5 if mode == "nearest" else 0.85 < share < 1.15
