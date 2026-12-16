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

"""Rollout routing replay (R3) under torch's reentrant checkpoint (use_gradient_checkpointing = True, or "unsloth"
below 512 tokens). The rollout replay finds a recompute's forward by its natural routing; a recompute that routes
naturally differently from the first pass would fall back to natural experts. The checkpoint routing frame keeps the
first pass's (forced) experts, so the gradients equal the unchecked run's."""

import os
import sys

import pytest
import torch
import torch.utils.checkpoint as torch_checkpoint

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.path.dirname(__file__))

modeling = pytest.importorskip("transformers.models.qwen3_moe.modeling_qwen3_moe")
if not hasattr(modeling, "Qwen3MoeExperts"):
    pytest.skip("transformers 5 Qwen3-MoE experts (forward_moe_backend)", allow_module_level = True)

import unsloth_zoo.gradient_checkpointing as gcm
from unsloth_zoo.temporary_patches.qwen3_moe import patch_qwen3_moe
import test_routing_replay as base
from test_routing_replay import replay  # noqa: F401  (fixture)
from test_moe_gc_torch_reentrant_checkpoint import _torch_checkpoint_function

SEQUENCES = [([5, 6, 7], [30, 31, 32, 33])]


def _run(checkpointing, swing):
    m = base._model()
    m.train()
    if checkpointing:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": True})
    m.model.embed_tokens.weight.requires_grad_(True)
    base.rr.reset_routing_replay()
    base._install(m)
    if swing:
        for layer in m.model.layers:
            delta = torch.randn(m.config.hidden_size, generator = torch.Generator().manual_seed(7)) * 3.0

            def pre(mod, args, delta = delta):
                # Grad mode only: the recompute's router sees a moved input, so its natural routing differs.
                if torch.is_grad_enabled():
                    return (args[0] + delta.to(args[0].dtype),) + tuple(args[1:])
            layer.mlp.gate.register_forward_pre_hook(pre, prepend = True)
    forced = base._forced_rows(base._model(), SEQUENCES, shift = 2)
    base.rr.record_routed_experts([base._request(*SEQUENCES[0], forced[0].numpy())])
    gcm.MOE_GC_ROUTING_STATS.clear()
    ids = SEQUENCES[0][0] + SEQUENCES[0][1]
    logits = m(input_ids = torch.tensor([ids])).logits
    logits.float().pow(2).mean().backward()
    # The last layer's experts: earlier layers also get the router input gradient, which the replay takes only for
    # tokens whose recompute picked the same expert set (moe_checkpoint_routing's blend rule), so they differ by design.
    return logits.detach(), {
        n: p.grad.clone() for n, p in m.model.layers[-1].mlp.experts.named_parameters() if p.grad is not None
    }


def test_divergent_recompute_keeps_the_rollout_experts(replay, monkeypatch):
    patch_qwen3_moe()
    monkeypatch.setattr(torch_checkpoint, "CheckpointFunction", _torch_checkpoint_function())
    gcm.patch_checkpoint_function_routing()
    ref_logits, ref_experts = _run(checkpointing = False, swing = False)
    logits, experts = _run(checkpointing = True, swing = True)
    assert gcm.MOE_GC_ROUTING_STATS["reused"] == base.NUM_LAYERS, gcm.MOE_GC_ROUTING_STATS
    torch.testing.assert_close(logits, ref_logits)
    assert set(experts) == set(ref_experts)
    for name, ref in ref_experts.items():
        torch.testing.assert_close(experts[name], ref, msg = lambda m, name = name: f"{name}: {m}")


def test_without_the_frames_the_divergent_recompute_loses_the_rollout_experts(replay, monkeypatch):
    # Main's torch reentrant checkpoint: the check above can fail.
    patch_qwen3_moe()
    monkeypatch.setattr(torch_checkpoint, "CheckpointFunction", _torch_checkpoint_function())
    _, ref_experts = _run(checkpointing = False, swing = False)
    _, experts = _run(checkpointing = True, swing = True)
    assert gcm.MOE_GC_ROUTING_STATS == {}
    assert any(not torch.equal(experts[n], r) for n, r in ref_experts.items())
