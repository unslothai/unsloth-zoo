# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

peft = pytest.importorskip("peft")
from peft import LoraConfig, get_peft_model  # noqa: E402

from unsloth_zoo import saving_utils as S  # noqa: E402

NUM_EXPERTS = 4
HIDDEN = 8
INTERMEDIATE = 8
RANK = 3


class _Experts(nn.Module):
    num_experts = NUM_EXPERTS

    def __init__(self, is_transposed = False):
        super().__init__()
        self.is_transposed = is_transposed
        if is_transposed:  # GPT-OSS keeps (E, in, out)
            self.gate_up_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, 2 * INTERMEDIATE))
            self.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, INTERMEDIATE, HIDDEN))
        else:
            self.gate_up_proj = nn.Parameter(torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN))
            self.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, INTERMEDIATE))

    def forward(self, x):
        return x


class _Mlp(nn.Module):
    def __init__(self, is_transposed):
        super().__init__()
        self.experts = _Experts(is_transposed)


class _ToyMoE(nn.Module):
    def __init__(self, is_transposed = False):
        super().__init__()
        self.mlp = _Mlp(is_transposed)

    def forward(self, x):
        return x


def _pristine_get_delta_weight(wrapper):
    from peft.tuners.lora.layer import ParamWrapper

    function = ParamWrapper.get_delta_weight
    return getattr(function, "__wrapped__", function)(wrapper, "default")


def _lora_model(target_parameters, is_transposed):
    torch.manual_seed(0)
    model = get_peft_model(
        _ToyMoE(is_transposed),
        LoraConfig(r = RANK, lora_alpha = 2 * RANK, lora_dropout = 0.0, target_modules = [],
                   target_parameters = target_parameters),
    )
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:  # lora_B starts at zero, which would hide any orientation error
                parameter.copy_(torch.randn(parameter.shape, generator = generator) * 0.3)
    wrappers = {
        module.parameter_name: module for module in model.modules()
        if getattr(module, "parameter_name", None) and hasattr(module, "lora_A")
    }
    return model, wrappers


def _stats(model, parameter_name):
    lora_weights, _ = S.create_lora_statistics(model, merge_into_original = True, return_state_dict = True)
    key = next(k for k in lora_weights if k.endswith("mlp.experts"))
    stats = S._paramwrapper_expert_lora(lora_weights, key + "." + parameter_name)
    assert stats is not None, sorted(lora_weights)
    return stats


def _merge(parameter_name, W, stats, is_transposed):
    S._reset_moe_merge_state()
    helper = S._merge_moe_fused_down_proj_expert if parameter_name == "down_proj" \
        else S._merge_moe_fused_gate_up_expert
    merged = helper(W.detach().clone().float(), stats, torch.float32, is_transposed = is_transposed)
    return merged, dict(S._MOE_MERGE_STATE)


@pytest.mark.parametrize("target_parameters", [
    ["experts.down_proj"],
    ["experts.gate_up_proj", "experts.down_proj"],
])
@pytest.mark.parametrize("is_transposed", [False, True])
def test_fused_merge_is_the_stack_plus_pefts_own_delta(target_parameters, is_transposed):
    model, wrappers = _lora_model(target_parameters, is_transposed)
    for parameter_name, wrapper in wrappers.items():
        W = wrapper.get_param().detach().clone().float()
        want = W + _pristine_get_delta_weight(wrapper).float()
        assert (want - W).abs().max() > 1e-2
        stats = _stats(model, parameter_name)
        merged, state = _merge(parameter_name, W, stats, is_transposed)
        assert state["fallback"] == 0 and state["applied"] == 1, state
        torch.testing.assert_close(merged, want, atol = 1e-5, rtol = 1e-5, msg = lambda m: f"{parameter_name}: {m}")


@pytest.mark.parametrize("is_transposed", [False, True])
def test_square_stack_without_a_layout_hint_still_merges(is_transposed):
    model, wrappers = _lora_model(["experts.down_proj"], is_transposed)
    wrapper = wrappers["down_proj"]
    W = wrapper.get_param().detach().clone().float()
    want = W + _pristine_get_delta_weight(wrapper).float()
    merged, state = _merge("down_proj", W, _stats(model, "down_proj"), None)
    assert state["fallback"] == 0 and state["applied"] == 1, state
    torch.testing.assert_close(merged, want, atol = 1e-5, rtol = 1e-5)


def test_the_orientation_follows_the_peft_wrapper():
    """PEFT 0.19+ records the swap on the wrapper; 0.18 never swaps."""
    _, wrappers = _lora_model(["experts.down_proj"], False)
    wrapper = wrappers["down_proj"]
    swapped = bool(getattr(wrapper, "_did_swap_in_out_features", False))
    assert S._paramwrapper_delta_transposed(wrapper) is (not swapped)
    W = wrapper.get_param()
    delta = _pristine_get_delta_weight(wrapper)
    A = wrapper.lora_A["default"].weight.reshape(NUM_EXPERTS, RANK, -1)
    B = wrapper.lora_B["default"].weight.reshape(W.shape[1], RANK, NUM_EXPERTS)
    BA = torch.einsum("ore,eri->eoi", B, A) * wrapper.scaling["default"]
    torch.testing.assert_close(delta, BA.transpose(1, 2) if not swapped else BA, atol = 1e-6, rtol = 1e-6)
