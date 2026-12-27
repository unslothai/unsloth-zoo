# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from torch import nn

E, H, I, R = 3, 6, 4, 2


class _Experts(nn.Module):
    """input_last means [E, out, in] (F.linear) stacks, else [E, in, out]."""

    def __init__(self, input_last):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = E, H, I
        gate_up = (E, 2 * I, H) if input_last else (E, H, 2 * I)
        down = (E, H, I) if input_last else (E, I, H)
        g = torch.Generator().manual_seed(0)
        self.gate_up_proj = nn.Parameter(torch.randn(gate_up, generator = g))
        self.down_proj = nn.Parameter(torch.randn(down, generator = g))

    def forward(self, x):
        return x


class _Block(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.experts = experts

    def forward(self, x):
        return self.experts(x)


def _patched_class(native_input_last):
    return type("Qwen3VLMoeTextExperts", (_Experts,), {
        "_unsloth_expert_lora_factors_swapped": native_input_last,
        "_unsloth_native_stack_input_last": native_input_last,
    })


def _deltas(model):
    out = {}
    for module in model.modules():
        if type(module).__name__ == "ParamWrapper":
            out[module.parameter_name] = module.get_delta_weight("default").detach()
    return out


def _lora(model):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    cfg = LoraConfig(r = R, lora_alpha = 2 * R, init_lora_weights = False,
                     target_parameters = ["experts.gate_up_proj", "experts.down_proj"])
    return get_peft_model(model, cfg)


@pytest.mark.parametrize("native_input_last", [True, False], ids = ["transformers5", "transformers4"])
@pytest.mark.parametrize("live_input_last", [True, False], ids = ["vllm_stacks", "unsloth_init_stacks"])
def test_saved_expert_lora_loads_in_vanilla_peft_for_the_stacks_the_model_holds(native_input_last, live_input_last):
    import peft.utils.save_and_load as save_and_load
    from unsloth_zoo.temporary_patches.moe_lora_factor_swap import patch_expert_lora_factor_swap

    patch_expert_lora_factor_swap()
    trained = _lora(_Block(_patched_class(native_input_last)(input_last = live_input_last)))
    want = _deltas(trained)
    assert set(want) == {"gate_up_proj", "down_proj"}, want
    state = save_and_load.get_peft_model_state_dict(trained)

    # Vanilla is transformers' own class, in its own layout.
    vanilla = _lora(_Block(_Experts(input_last = native_input_last)))
    save_and_load.set_peft_model_state_dict(vanilla, state)
    got = _deltas(vanilla)
    for name, delta in want.items():
        if live_input_last != native_input_last:
            delta = delta.transpose(1, 2)
        assert got[name].shape == delta.shape, (name, got[name].shape, delta.shape)
        torch.testing.assert_close(got[name], delta, rtol = 1e-6, atol = 1e-6)

    again = _lora(_Block(_patched_class(native_input_last)(input_last = live_input_last)))
    save_and_load.set_peft_model_state_dict(again, state)
    for name, delta in _deltas(again).items():
        torch.testing.assert_close(delta, want[name], rtol = 1e-6, atol = 1e-6)
