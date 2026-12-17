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

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

transformers = pytest.importorskip("transformers")
if int(transformers.__version__.split(".")[0]) != 4:
    pytest.skip("transformers 5 replays the top-k in forward_moe_backend", allow_module_level = True)

import unsloth_zoo.gradient_checkpointing as gcm
from unsloth_zoo.gradient_checkpointing import (
    MOE_GC_ROUTING_STATS,
    Unsloth_Gradient_Checkpointer,
    Unsloth_Offloaded_Gradient_Checkpointer,
)
from unsloth_zoo.temporary_patches.moe_legacy_router_replay import (
    LEGACY_MOE_ROUTERS,
    patch_moe_legacy_router_replay,
)

T, H, E, K = 24, 16, 8, 2
CONFIGS = {
    "Qwen3MoeSparseMoeBlock": ("Qwen3MoeConfig", dict(num_experts = E, moe_intermediate_size = 8)),
    "GptOssMLP": ("GptOssConfig", dict(num_local_experts = E)),
    "MixtralSparseMoeBlock": ("MixtralConfig", dict(num_local_experts = E)),
    "Qwen2MoeSparseMoeBlock": ("Qwen2MoeConfig", dict(num_experts = E, moe_intermediate_size = 8,
                                                      shared_expert_intermediate_size = 8)),
    "Qwen3NextSparseMoeBlock": ("Qwen3NextConfig", dict(num_experts = E, moe_intermediate_size = 8,
                                                        shared_expert_intermediate_size = 8)),
    "OlmoeSparseMoeBlock": ("OlmoeConfig", dict(num_experts = E)),
    "Ernie4_5_MoeSparseMoeBlock": ("Ernie4_5_MoeConfig", dict(moe_num_experts = E, moe_k = K, moe_intermediate_size = 8,
                                                              moe_num_shared_experts = 1)),
    "PhimoeSparseMoeBlock": ("PhimoeConfig", dict(num_local_experts = E)),
    "GraniteMoeMoE": ("GraniteMoeConfig", dict(num_local_experts = E)),
    "GraniteMoeHybridMoE": ("GraniteMoeHybridConfig", dict(num_local_experts = E, mamba_n_heads = 8)),
    "GraniteMoeSharedMoE": ("GraniteMoeSharedConfig", dict(num_local_experts = E, shared_intermediate_size = 8)),
    "DeepseekV3MoE": ("DeepseekV3Config", dict(n_routed_experts = E, moe_intermediate_size = 8, n_group = 1,
                                               topk_group = 1, n_shared_experts = 1)),
    "Glm4MoeMoE": ("Glm4MoeConfig", dict(n_routed_experts = E, moe_intermediate_size = 8, n_group = 1,
                                         topk_group = 1, n_shared_experts = 1)),
}
ROUTERS = {block: (module, path, kind) for module, block, path, kind in LEGACY_MOE_ROUTERS}


def _router(block, path):
    for name in path.split("."):
        block = getattr(block, name)
    return block


def _build(block_name, swing):
    module_name, path, kind = ROUTERS[block_name]
    modeling = pytest.importorskip(module_name)
    config_name, extra = CONFIGS[block_name]
    config = getattr(modeling, config_name)(hidden_size = H, intermediate_size = 8, num_experts_per_tok = K,
                                            router_jitter_noise = 0.0, input_jitter_noise = 0.0, **extra)
    torch.manual_seed(0)
    block = getattr(modeling, block_name)(config)
    with torch.no_grad():
        g = torch.Generator().manual_seed(0)
        for p in block.parameters():
            p.copy_(torch.randn(p.shape, generator = g) * 0.5)
    router = _router(block, path)
    assert getattr(router, "_unsloth_router_replay", False), "the patched __init__ installs the replay hook"
    if swing:
        weight = router.weight
        bump = torch.randn(weight.shape[0], generator = torch.Generator().manual_seed(1)) * 4.0

        def swing_logits(module, args, output):
            if not torch.is_grad_enabled():
                return output
            if kind == "logits":
                return output + bump.to(output.dtype)
            if kind == "scores_indices":
                scores, index = output
                return scores.roll(1, dims = -1), (index + 1) % E
            index, weights = output
            return (index + 1) % E, weights
        # Prepended: the replay hook must see the swung output.
        router.register_forward_hook(swing_logits, prepend = True)
    block.train()
    return block


def _run(block, x, checkpointer):
    x = x.detach().clone().requires_grad_(True)

    def fn(h):
        out = block(h)
        return out[0] if isinstance(out, tuple) else out
    out = checkpointer.apply(fn, x) if checkpointer is not None else fn(x)
    (out.float() ** 2).sum().backward()
    return {n: p.grad.clone() for n, p in block.named_parameters() if p.grad is not None and "gate" not in n
            and "router" not in n}


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING", raising = False)
    patch_moe_legacy_router_replay()
    MOE_GC_ROUTING_STATS.clear()
    yield
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None


def _x():
    return torch.randn(1, T, H, generator = torch.Generator().manual_seed(2))


@pytest.mark.parametrize("block_name", list(CONFIGS))
@pytest.mark.parametrize("checkpointer", [Unsloth_Gradient_Checkpointer, Unsloth_Offloaded_Gradient_Checkpointer])
def test_replay_takes_the_first_pass_experts(block_name, checkpointer):
    reference = _run(_build(block_name, swing = False), _x(), None)
    MOE_GC_ROUTING_STATS.clear()
    grads = _run(_build(block_name, swing = True), _x(), checkpointer)
    # >= 1: patch_qwen3_moe's own forward replay adds a second entry if an earlier test applied it.
    assert MOE_GC_ROUTING_STATS["stored"] >= 1, MOE_GC_ROUTING_STATS
    assert MOE_GC_ROUTING_STATS["reused"] == MOE_GC_ROUTING_STATS["stored"], MOE_GC_ROUTING_STATS
    assert MOE_GC_ROUTING_STATS["mismatch"] == 0
    assert set(grads) == set(reference), sorted(set(grads) ^ set(reference))
    for name, ref in reference.items():
        torch.testing.assert_close(grads[name], ref, msg = lambda m, name = name: f"{name}: {m}")


@pytest.mark.parametrize("block_name", list(CONFIGS))
def test_kill_switch_shows_the_swing_moves_the_expert_grads(block_name, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GC_SAME_ROUTING", "0")
    reference = _run(_build(block_name, swing = False), _x(), None)
    grads = _run(_build(block_name, swing = True), _x(), Unsloth_Gradient_Checkpointer)
    assert set(grads) != set(reference) or any(
        float((grads[n] - r).abs().max()) > 1e-3 for n, r in reference.items()
    )


@pytest.mark.parametrize("block_name", ["MixtralSparseMoeBlock", "DeepseekV3MoE", "GptOssMLP"])
def test_no_checkpoint_returns_the_router_output_itself(block_name):
    block = _build(block_name, swing = False)
    module_name, path, kind = ROUTERS[block_name]
    router = _router(block, path)
    seen = {}
    router.register_forward_hook(lambda m, a, o: seen.setdefault("out", o))
    x = _x()
    block(x)
    assert MOE_GC_ROUTING_STATS == {}
