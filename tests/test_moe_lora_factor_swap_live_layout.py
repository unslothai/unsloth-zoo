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

"""The expert LoRA save rewrite follows the stacks a model holds, not the class Unsloth patched.

Qwen3-VL-MoE's patched __init__ stores the stacks [E, in, out], but fast_inference re-points them at vLLM's
w13 [E, 2I, H] / w2 [E, H, I], which is transformers 5.x's own layout. Deciding the rewrite from the class flag
alone swapped those factors anyway, so the saved adapter did not load in vanilla PEFT (size mismatch), while
Unsloth's own reload swapped it back and hid it. Each case below saves through get_peft_model_state_dict and loads
the file into a model built the way vanilla transformers builds it; every expert delta must be the trained one.
"""

import pytest
import torch
from torch import nn

E, H, I, R = 3, 6, 4, 2


class _Experts(nn.Module):
    """A stand-in experts module: input_last = [E, out, in] (F.linear) stacks, else [E, in, out]."""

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
    # What patch_qwen3_vl_moe records: the stored layout differs from transformers' when transformers' is [E, out, in].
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

    # Vanilla: transformers' own class (no Unsloth flags) in its own layout.
    vanilla = _lora(_Block(_Experts(input_last = native_input_last)))
    save_and_load.set_peft_model_state_dict(vanilla, state)
    got = _deltas(vanilla)
    for name, delta in want.items():
        if live_input_last != native_input_last:
            delta = delta.transpose(1, 2)
        assert got[name].shape == delta.shape, (name, got[name].shape, delta.shape)
        torch.testing.assert_close(got[name], delta, rtol = 1e-6, atol = 1e-6)

    # Unsloth's own reload into the stacks it trained on gives back the trained factors.
    again = _lora(_Block(_patched_class(native_input_last)(input_last = live_input_last)))
    save_and_load.set_peft_model_state_dict(again, state)
    for name, delta in _deltas(again).items():
        torch.testing.assert_close(delta, want[name], rtol = 1e-6, atol = 1e-6)
