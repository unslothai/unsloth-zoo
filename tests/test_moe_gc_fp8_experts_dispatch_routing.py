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

"""FineGrainedFP8 MoE experts reach Unsloth through ALL_FP8_EXPERTS_FUNCTIONS (_unsloth_fp8_dispatch), not
forward_moe_backend: under an Unsloth gradient checkpoint the replay must still differentiate the experts the
first (no grad) pass picked. The FP8 GEMM itself is swapped for the dense eager experts so this runs on CPU."""

import inspect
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
    pytest.skip(reason = "transformers < 5 keeps OLMoE experts in an nn.ModuleList", allow_module_level = True)
try:
    from transformers.integrations.finegrained_fp8 import ALL_FP8_EXPERTS_FUNCTIONS
except ImportError:
    pytest.skip(reason = "this transformers has no FP8 experts interface", allow_module_level = True)
from unsloth_zoo.temporary_patches import moe_utils_fp8 as fp8

T, H, I, E, K = 24, 8, 8, 6, 2


class Layer(torch.nn.Module):
    def __init__(self, flip_in_grad_mode):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        config = modeling.OlmoeConfig(hidden_size = H, intermediate_size = I, num_experts = E, num_experts_per_tok = K)
        self.experts = modeling.OlmoeExperts(config)
        with torch.no_grad():
            for p in self.experts.parameters():
                p.copy_(torch.randn(p.shape, generator = g) * 0.3)
        self.router = torch.nn.Parameter(torch.randn(H, E, generator = g))
        self.register_buffer("swing", torch.randn(E, generator = g) * 3.0)
        self.flip_in_grad_mode = flip_in_grad_mode

    def forward(self, x):
        logits = x @ self.router
        if self.flip_in_grad_mode and torch.is_grad_enabled():
            logits = logits + self.swing
        weights, index = torch.topk(torch.softmax(logits.float(), dim = -1), K, dim = -1)
        weights = (weights / weights.sum(-1, keepdim = True)).to(x.dtype)
        return x + ALL_FP8_EXPERTS_FUNCTIONS["unsloth"](self.experts, x, index, weights)


def _run(layer, x, checkpointer):
    x = x.detach().clone().requires_grad_(True)
    layer.zero_grad(set_to_none = True)
    out = checkpointer.apply(layer, x) if checkpointer is not None else layer(x)
    (out.float() ** 2).sum().backward()
    return {n: p.grad.clone() for n, p in layer.experts.named_parameters()}


@pytest.fixture(autouse = True)
def _dense_fp8_backend(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING", raising = False)
    fp8.patch_fp8_experts_interface()
    eager = inspect.unwrap(modeling.OlmoeExperts.forward)
    monkeypatch.setattr(fp8, "forward_moe_backend_fp8", lambda self, h, i, w: eager(self, h, i, w))
    monkeypatch.setattr(fp8, "_experts_are_fp4", lambda module: False)
    monkeypatch.setattr(fp8, "_experts_are_expert_parallel", lambda module: False)
    MOE_GC_ROUTING_STATS.clear()
    yield
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None


@pytest.mark.parametrize("checkpointer", [Unsloth_Gradient_Checkpointer, Unsloth_Offloaded_Gradient_Checkpointer])
def test_fp8_dispatch_replay_takes_the_first_pass_experts(checkpointer):
    torch.manual_seed(0)
    x = torch.randn(T, H)
    reference = _run(Layer(flip_in_grad_mode = False), x, None)
    MOE_GC_ROUTING_STATS.clear()
    grads = _run(Layer(flip_in_grad_mode = True), x, checkpointer)
    assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1, MOE_GC_ROUTING_STATS
    assert MOE_GC_ROUTING_STATS["mismatch"] == 0
    for name, ref in reference.items():
        torch.testing.assert_close(grads[name], ref, msg = lambda m, name = name: f"{name}: {m}")


def test_fp8_dispatch_outside_a_checkpoint_keeps_the_given_routing():
    torch.manual_seed(0)
    x = torch.randn(T, H)
    layer = Layer(flip_in_grad_mode = False)
    with torch.no_grad():
        logits = x @ layer.router
        weights, index = torch.topk(torch.softmax(logits, dim = -1), K, dim = -1)
        got = ALL_FP8_EXPERTS_FUNCTIONS["unsloth"](layer.experts, x, index, weights)
        want = inspect.unwrap(modeling.OlmoeExperts.forward)(layer.experts, x, index, weights)
    torch.testing.assert_close(got, want)
    assert not MOE_GC_ROUTING_STATS.get("stored")
