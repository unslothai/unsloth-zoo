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

import importlib

from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING
from .utils import logger

__all__ = ["patch_moe_legacy_router_replay", "install_moe_legacy_router_replay", "LEGACY_MOE_ROUTERS"]

# Kinds: "logits" = [T, E]; "topk" = (top-k ids, weights); "scores_indices" = ([T, E] scores, ids).
# Qwen3-MoE: on supported GPUs the grouped ModuleList forward replaces patch_qwen3_moe's and routes from self.gate.
LEGACY_MOE_ROUTERS = (
    ("transformers.models.qwen3_moe.modeling_qwen3_moe", "Qwen3MoeSparseMoeBlock", "gate", "logits"),
    ("transformers.models.mixtral.modeling_mixtral", "MixtralSparseMoeBlock", "gate", "logits"),
    ("transformers.models.qwen2_moe.modeling_qwen2_moe", "Qwen2MoeSparseMoeBlock", "gate", "logits"),
    # Qwen3-Next: patch_qwen3_next_moe needs 5.x's Qwen3NextExperts, so 4.x keeps the stock forward.
    ("transformers.models.qwen3_next.modeling_qwen3_next", "Qwen3NextSparseMoeBlock", "gate", "logits"),
    ("transformers.models.olmoe.modeling_olmoe", "OlmoeSparseMoeBlock", "gate", "logits"),
    # ERNIE 4.5 MoE: patch_ernie4_5_moe needs 5.x's experts class, so 4.x keeps the stock forward (fp32 gate).
    ("transformers.models.ernie4_5_moe.modeling_ernie4_5_moe", "Ernie4_5_MoeSparseMoeBlock", "gate", "logits"),
    ("transformers.models.phimoe.modeling_phimoe", "PhimoeSparseMoeBlock", "gate", "logits"),
    ("transformers.models.granitemoe.modeling_granitemoe", "GraniteMoeMoE", "router.layer", "logits"),
    # Granite 4.0-H (tiny / small) and GraniteMoeShared copy GraniteMoe's TopKGating; 5.x routes them through forward_moe_backend.
    ("transformers.models.granitemoehybrid.modeling_granitemoehybrid", "GraniteMoeHybridMoE", "router.layer", "logits"),
    ("transformers.models.granitemoeshared.modeling_granitemoeshared", "GraniteMoeSharedMoE", "router.layer", "logits"),
    ("transformers.models.deepseek_v3.modeling_deepseek_v3", "DeepseekV3MoE", "gate", "topk"),
    ("transformers.models.glm4_moe.modeling_glm4_moe", "Glm4MoeMoE", "gate", "topk"),
    ("transformers.models.gpt_oss.modeling_gpt_oss", "GptOssMLP", "router", "scores_indices"),
)


def _replay_logits_hook(module, args, output):
    from unsloth_zoo.gradient_checkpointing import moe_checkpoint_router_logits
    return moe_checkpoint_router_logits(module, output)


def _replay_topk_hook(module, args, output):
    from unsloth_zoo.gradient_checkpointing import moe_checkpoint_routing
    if not isinstance(output, tuple) or len(output) != 2:
        return output
    return moe_checkpoint_routing(module, *output)


def _replay_scores_indices_hook(module, args, output):
    from unsloth_zoo.gradient_checkpointing import moe_checkpoint_routing
    if not isinstance(output, tuple) or len(output) != 2:
        return output
    indices, scores = moe_checkpoint_routing(module, output[1], output[0])
    return scores, indices


_HOOKS = {"logits": _replay_logits_hook, "topk": _replay_topk_hook, "scores_indices": _replay_scores_indices_hook}
# Pure in the output and the thread's checkpoint frame, so block swap's window may run them twice.
for _hook in _HOOKS.values():
    _hook._unsloth_router_replay = True
del _hook


def install_moe_legacy_router_replay(block, router_path, kind):
    router = block
    for name in router_path.split("."):
        router = getattr(router, name, None)
        if router is None:
            return None
    if getattr(router, "_unsloth_router_replay", False):
        return router
    router.register_forward_hook(_HOOKS[kind])
    router._unsloth_router_replay = True
    return router


def _transformers_major():
    try:
        import transformers
        return int(transformers.__version__.split(".")[0])
    except Exception:
        return None


def patch_moe_legacy_router_replay():
    if _transformers_major() != 4:
        return
    for module_name, block_name, router_path, kind in LEGACY_MOE_ROUTERS:
        try:
            modeling = importlib.import_module(module_name)
            block_cls = getattr(modeling, block_name)
        except Exception:
            continue
        if getattr(block_cls, "_unsloth_router_replay_init", False):
            continue
        original_init = block_cls.__init__

        def __init__(self, *args, _original_init = original_init, _path = router_path, _kind = kind, **kwargs):
            _original_init(self, *args, **kwargs)
            install_moe_legacy_router_replay(self, _path, _kind)

        __init__.__wrapped__ = original_init
        block_cls.__init__ = __init__
        block_cls._unsloth_router_replay_init = True
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: {block_name} replays its routing in gradient checkpoint recomputes.")
pass
TEMPORARY_PATCHES.append(patch_moe_legacy_router_replay)
