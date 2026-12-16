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

"""transformers < 5 Qwen3-MoE: Unsloth's sparse block forward (ModuleList experts) must replay the first pass's
routing inside a gradient checkpoint, as forward_moe_backend does on transformers 5."""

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

modeling = pytest.importorskip("transformers.models.qwen3_moe.modeling_qwen3_moe")
if hasattr(modeling, "Qwen3MoeExperts"):
    pytest.skip("transformers 5 routes Qwen3-MoE through forward_moe_backend", allow_module_level = True)
from unsloth_zoo.temporary_patches.qwen3_moe import patch_qwen3_moe

T, H, E, K = 24, 16, 6, 2


class SwingGate(torch.nn.Linear):
    """Router whose logits move only in grad mode: the replay picks other experts for many tokens."""

    def forward(self, x):
        out = super().forward(x)
        if self.swing is not None and torch.is_grad_enabled():
            out = out + self.swing
        return out


def _block(swing):
    patch_qwen3_moe()
    code = modeling.Qwen3MoeSparseMoeBlock.forward.__code__
    assert "router_forward" in code.co_names + code.co_freevars   # Unsloth's forward, not transformers'
    torch.manual_seed(0)
    config = modeling.Qwen3MoeConfig(hidden_size = H, moe_intermediate_size = 8, num_experts = E,
                                     num_experts_per_tok = K, norm_topk_prob = True)
    block = modeling.Qwen3MoeSparseMoeBlock(config)
    gate = SwingGate(H, E, bias = False)
    gate.weight.data.copy_(block.gate.weight.data)
    gate.swing = torch.randn(E, generator = torch.Generator().manual_seed(1)) * 3.0 if swing else None
    block.gate = gate
    return block


def _run(block, x, checkpointer):
    x = x.detach().clone().requires_grad_(True)
    fn = lambda h: block(h)[0]
    out = checkpointer.apply(fn, x) if checkpointer is not None else fn(x)
    (out.float() ** 2).sum().backward()
    return {n: p.grad.clone() for n, p in block.experts.named_parameters() if p.grad is not None}


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING", raising = False)
    MOE_GC_ROUTING_STATS.clear()
    yield
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None


@pytest.mark.parametrize("checkpointer", [Unsloth_Gradient_Checkpointer, Unsloth_Offloaded_Gradient_Checkpointer])
def test_replay_takes_the_first_pass_experts(checkpointer):
    x = torch.randn(1, T, H, generator = torch.Generator().manual_seed(2))
    reference = _run(_block(swing = False), x, None)
    MOE_GC_ROUTING_STATS.clear()
    grads = _run(_block(swing = True), x, checkpointer)
    assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1, MOE_GC_ROUTING_STATS
    assert MOE_GC_ROUTING_STATS["mismatch"] == 0
    assert set(grads) == set(reference), (sorted(grads), sorted(reference))   # the same experts get gradients
    for name, ref in reference.items():
        torch.testing.assert_close(grads[name], ref, msg = lambda m, name = name: f"{name}: {m}")


def test_kill_switch_shows_the_swing_moves_the_expert_grads(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GC_SAME_ROUTING", "0")
    x = torch.randn(1, T, H, generator = torch.Generator().manual_seed(2))
    reference = _run(_block(swing = False), x, None)
    grads = _run(_block(swing = True), x, Unsloth_Gradient_Checkpointer)
    assert set(grads) != set(reference) or any(
        float((grads[n] - r).abs().max()) > 1e-2 for n, r in reference.items()
    )
