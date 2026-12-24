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
"""CPU: a generated token visits a few experts of a layer. Only their LoRA factors are rebuilt, with the same output."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

peft = pytest.importorskip("peft")
try:
    from peft.tuners.lora.layer import ParamWrapper
except ImportError:
    pytest.skip("this PEFT has no parameter targets", allow_module_level = True)

from unsloth_zoo.temporary_patches import moe_utils as mu

E, H, I, R, K = 16, 32, 24, 4, 2


class Experts(nn.Module):
    def __init__(self, transposed):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn = E, H, I, F.silu
        shapes = ((E, H, 2 * I), (E, I, H)) if transposed else ((E, 2 * I, H), (E, H, I))
        self.gate_up_proj, self.down_proj = (nn.Parameter(torch.randn(s) * 0.1) for s in shapes)
        if transposed:
            self.is_transposed = True

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return mu.forward_native_moe_loop(self, hidden_states, top_k_index, top_k_weights)


class Model(nn.Module):
    def __init__(self, transposed = False):
        super().__init__()
        self.experts = Experts(transposed)

    def forward(self, x, index, weights):
        return self.experts(x, index, weights)


def _peft_model(transposed = False, adapters = ("default",), B = True):
    torch.manual_seed(0)
    model = Model(transposed)
    config = peft.LoraConfig(r = R, lora_alpha = 2 * R, target_modules = [], target_parameters = [
        "experts.gate_up_proj", "experts.down_proj"])
    model = peft.get_peft_model(model, config)
    if B:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_" in n:
                    p.normal_(0, 0.1)
    return model


def _batch(tokens, k = K, seed = 1):
    g = torch.Generator().manual_seed(seed)
    index = torch.stack([torch.randperm(E, generator = g)[:k] for _ in range(tokens)])
    return torch.randn(tokens, H, generator = g), index, torch.rand(tokens, k, generator = g)


@pytest.fixture(autouse = True)
def patched_wrapper(monkeypatch):
    mu.patch_param_wrapper_for_moe()
    monkeypatch.setattr(ParamWrapper, "forward", mu._patched_param_wrapper_forward)   # not the compile cache's copy


@pytest.fixture
def built(monkeypatch):
    """How many experts' factors each extraction builds."""
    seen, real = [], mu.extract_moe_lora_weights_for_grouped_mm

    def spy(wrapper, A, B, scaling, num_experts, **kw):
        seen.append(num_experts)
        return real(wrapper, A, B, scaling, num_experts, **kw)

    monkeypatch.setattr(mu, "extract_moe_lora_weights_for_grouped_mm", spy)
    return seen


@pytest.mark.parametrize("layout", ["rank_major", "grouped_by_expert"])
@pytest.mark.parametrize("transposed", [False, True])
def test_a_token_gets_the_output_of_the_whole_stacks(monkeypatch, built, layout, transposed):
    monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", layout)
    model = _peft_model(transposed)
    batch = _batch(2)
    model(*batch)                           # the first call measures whether the forward applies a LoRA itself
    built.clear()
    want = model(*batch).detach()           # gradients on: the whole stacks
    assert built == [E] * 2
    with torch.no_grad():
        built.clear()
        got = model(*batch)
        assert built == [len(set(batch[1].flatten().tolist()))] * 2
        with model.disable_adapter():
            assert not torch.allclose(model(*batch), want, rtol = 1e-2)
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)


def test_long_prompts_and_a_single_expert_read_the_whole_stacks(built):
    model = _peft_model()
    for tokens, k in ((E * 8, K), (1, 1)):
        batch = _batch(tokens, k)
        model(*batch)
        want = model(*batch).detach()
        with torch.no_grad():
            built.clear()
            torch.testing.assert_close(model(*batch), want, rtol = 1e-5, atol = 1e-6)
            assert built == [E] * 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "no GPU")
def test_a_card_keeps_the_whole_stacks(built):
    model, batch = _peft_model().cuda(), [t.cuda() for t in _batch(3)]
    with torch.no_grad():
        model(*batch)
        built.clear()
        model(*batch)
    assert built == [E] * 2


def test_two_active_adapters_add_up():
    model = _peft_model()
    try:
        model.add_adapter("second", peft.LoraConfig(r = R, lora_alpha = R, target_modules = [], target_parameters = [
            "experts.gate_up_proj", "experts.down_proj"]))
    except ValueError as error:
        pytest.skip(str(error))     # older PEFT: one adapter with parameter targets
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.normal_(0, 0.1)
    model.base_model.set_adapter(["default", "second"])
    batch = _batch(3)
    want = model(*batch).detach()
    with torch.no_grad():
        torch.testing.assert_close(model(*batch), want, rtol = 1e-5, atol = 1e-6)
