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

"""The 'unsloth' experts implementation hands dense experts without expert LoRA (full finetuning, attention-only
LoRA) and experts with their own gate to transformers' kernels; the checkpoint replay must still differentiate the
experts the first pass picked, as forward_moe_backend does."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import unsloth_zoo.gradient_checkpointing as gcm
from unsloth_zoo.gradient_checkpointing import (
    MOE_GC_ROUTING_STATS,
    Unsloth_Gradient_Checkpointer,
    Unsloth_Offloaded_Gradient_Checkpointer,
)

modeling = pytest.importorskip("transformers.models.olmoe.modeling_olmoe")
if not hasattr(modeling, "OlmoeExperts"):
    pytest.skip("transformers < 5 keeps OLMoE experts in an nn.ModuleList", allow_module_level = True)
mei = pytest.importorskip("unsloth_zoo.temporary_patches.moe_experts_interface")
if mei._experts_interface() is None:
    pytest.skip("this transformers has no experts interface", allow_module_level = True)
mei.patch_experts_interface()

T, H, I, E, K = 24, 8, 8, 6, 2   # torch._grouped_mm wants 16-byte strides


class CustomGateExperts(modeling.OlmoeExperts):
    """Its own _apply_gate: the dispatcher sends it to transformers' grouped_mm or the eager forward."""

    def _apply_gate(self, gate_up_out):
        gate, up = gate_up_out.chunk(2, dim = -1)
        return torch.nn.functional.silu(gate) * up * 0.5


class Layer(torch.nn.Module):
    def __init__(self, experts_cls, flip_in_grad_mode):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        config = modeling.OlmoeConfig(hidden_size = H, intermediate_size = I, num_experts = E, num_experts_per_tok = K)
        self.experts = experts_cls(config)
        with torch.no_grad():
            for p in self.experts.parameters():
                p.copy_(torch.randn(p.shape, generator = g) * 0.3)
        self.router = torch.nn.Parameter(torch.randn(H, E, generator = g))
        # Added to the logits only in grad mode: many tokens pick other experts in the replay.
        self.register_buffer("swing", torch.randn(E, generator = g) * 3.0)
        self.flip_in_grad_mode = flip_in_grad_mode

    def forward(self, x):
        logits = x @ self.router
        if self.flip_in_grad_mode and torch.is_grad_enabled():
            logits = logits + self.swing
        weights, index = torch.topk(torch.softmax(logits.float(), dim = -1), K, dim = -1)
        weights = (weights / weights.sum(-1, keepdim = True)).to(x.dtype)
        return x + mei.unsloth_experts_forward(self.experts, x, index, weights)


def _run(layer, x, checkpointer):
    x = x.detach().clone().requires_grad_(True)
    layer.zero_grad(set_to_none = True)
    out = checkpointer.apply(layer, x) if checkpointer is not None else layer(x)
    (out.float() ** 2).sum().backward()
    return {n: p.grad.clone() for n, p in layer.experts.named_parameters()}


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING", raising = False)
    MOE_GC_ROUTING_STATS.clear()
    yield
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None


@pytest.mark.parametrize("experts_cls", [modeling.OlmoeExperts, CustomGateExperts], ids = ["dense", "custom_gate"])
@pytest.mark.parametrize("checkpointer", [Unsloth_Gradient_Checkpointer, Unsloth_Offloaded_Gradient_Checkpointer])
def test_replay_takes_the_first_pass_experts(experts_cls, checkpointer, monkeypatch):
    calls = {"n": 0}
    backend = mei._moe_utils_module().get_forward_moe_backend()

    def no_backend(*args, **kwargs):
        calls["n"] += 1
        return backend(*args, **kwargs)

    # These experts must take the paths that skip forward_moe_backend (which has its own replay).
    monkeypatch.setattr(mei._moe_utils_module(), "_CACHED_FORWARD_MOE_BACKEND", no_backend)
    torch.manual_seed(0)
    x = torch.randn(T, H)
    reference = _run(Layer(experts_cls, flip_in_grad_mode = False), x, None)
    MOE_GC_ROUTING_STATS.clear()
    grads = _run(Layer(experts_cls, flip_in_grad_mode = True), x, checkpointer)
    assert calls["n"] == 0
    assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1, MOE_GC_ROUTING_STATS
    assert MOE_GC_ROUTING_STATS["mismatch"] == 0
    for name, ref in reference.items():
        torch.testing.assert_close(grads[name], ref, msg = lambda m, name = name: f"{name}: {m}")


def test_kill_switch_shows_the_swing_moves_the_expert_grads(monkeypatch):
    # The check above can fail: without the replay the swing reaches the expert grads.
    monkeypatch.setenv("UNSLOTH_MOE_GC_SAME_ROUTING", "0")
    torch.manual_seed(0)
    x = torch.randn(T, H)
    reference = _run(Layer(modeling.OlmoeExperts, flip_in_grad_mode = False), x, None)
    grads = _run(Layer(modeling.OlmoeExperts, flip_in_grad_mode = True), x, Unsloth_Gradient_Checkpointer)
    worst = max(float((grads[n] - r).abs().max()) for n, r in reference.items())
    assert worst > 1e-2, worst
