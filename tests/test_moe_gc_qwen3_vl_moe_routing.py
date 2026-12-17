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

"""Qwen3-VL-MoE's patched sparse MoE block replays the first pass's routing in a gradient checkpoint
recompute: its experts forwards (grouped_mm, Triton, sonic, loop) never reach forward_moe_backend, so the
block takes the routing itself. A router that routes differently in grad mode must not move the expert
gradients under the checkpoint (transformers 4.57 nn.Linear gate and 5.x top-k router alike)."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import unsloth_zoo.gradient_checkpointing as gcm  # noqa: E402
from unsloth_zoo.gradient_checkpointing import (  # noqa: E402
    MOE_GC_ROUTING_STATS,
    Unsloth_Gradient_Checkpointer,
    Unsloth_Offloaded_Gradient_Checkpointer,
)

modeling = pytest.importorskip("transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe")
config_module = pytest.importorskip("transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe")
if not hasattr(modeling, "Qwen3VLMoeTextExperts"):
    pytest.skip(
        reason = "patch_qwen3_vl_moe needs the fused Qwen3VLMoeTextExperts, which this transformers lacks",
        allow_module_level = True,
    )
from unsloth_zoo.temporary_patches.qwen3_vl_moe import patch_qwen3_vl_moe  # noqa: E402

patch_qwen3_vl_moe()
T, H, I, E, K = 24, 16, 8, 8, 2


def _block(swing):
    config = config_module.Qwen3VLMoeTextConfig(
        hidden_size = H, intermediate_size = 16, moe_intermediate_size = I, num_experts = E, num_experts_per_tok = K,
        num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 8,
    )
    torch.manual_seed(0)
    block = modeling.Qwen3VLMoeTextSparseMoeBlock(config)
    with torch.no_grad():
        g = torch.Generator().manual_seed(0)
        for p in block.parameters():
            p.copy_(torch.randn(p.shape, generator = g) * 0.5)
    if swing:
        bump = torch.randn(E, generator = torch.Generator().manual_seed(1)) * 4.0

        def swing_router(module, args, output):
            if not torch.is_grad_enabled():
                return output
            if isinstance(output, tuple):  # 5.x router: (logits, scores, indices)
                logits, scores, index = output
                return logits, scores.flip(-1), (index + 1) % E
            return output + bump.to(output.dtype)  # 4.57 nn.Linear gate: logits

        block.gate.register_forward_hook(swing_router)
    return block.train()


def _run(block, x, checkpointer):
    x = x.detach().clone().requires_grad_(True)

    def fn(h):
        out = block(h)
        return out[0] if isinstance(out, tuple) else out

    out = checkpointer.apply(fn, x) if checkpointer is not None else fn(x)
    (out.float() ** 2).sum().backward()
    return {n: p.grad.clone() for n, p in block.experts.named_parameters() if p.grad is not None}


def _x():
    return torch.randn(1, T, H, generator = torch.Generator().manual_seed(2))


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING", raising = False)
    MOE_GC_ROUTING_STATS.clear()
    yield
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None


@pytest.mark.parametrize("checkpointer", [Unsloth_Gradient_Checkpointer, Unsloth_Offloaded_Gradient_Checkpointer])
def test_replay_takes_the_first_pass_routing(checkpointer):
    reference = _run(_block(swing = False), _x(), None)
    MOE_GC_ROUTING_STATS.clear()
    grads = _run(_block(swing = True), _x(), checkpointer)
    assert MOE_GC_ROUTING_STATS["stored"] >= 1, MOE_GC_ROUTING_STATS
    assert MOE_GC_ROUTING_STATS["reused"] == MOE_GC_ROUTING_STATS["stored"], MOE_GC_ROUTING_STATS
    assert MOE_GC_ROUTING_STATS["mismatch"] == 0
    assert set(grads) == set(reference) and grads
    for name, ref in reference.items():
        torch.testing.assert_close(grads[name], ref, msg = lambda m, name = name: f"{name}: {m}")


def test_kill_switch_shows_the_swing_moves_the_expert_grads(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GC_SAME_ROUTING", "0")
    reference = _run(_block(swing = False), _x(), None)
    grads = _run(_block(swing = True), _x(), Unsloth_Gradient_Checkpointer)
    assert any(float((grads[n] - r).abs().max()) > 1e-3 for n, r in reference.items())
    assert MOE_GC_ROUTING_STATS["stored"] == 0


def test_no_checkpoint_stores_nothing():
    block = _block(swing = False)
    block(_x())
    assert MOE_GC_ROUTING_STATS == {}
