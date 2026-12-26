# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


from .common import (
    TEMPORARY_PATCHES,
    UNSLOTH_ENABLE_LOGGING,
)
from .utils import (
    patch_function,
    logger,
)
from .qwen3_moe import _make_qwen_moe_sparse_moe_block_forward


def patch_qwen2_moe():
    # Compiled, the block guards on per-layer routing replay hook state and recompiles per layer.
    try:
        import transformers.models.qwen2_moe.modeling_qwen2_moe as modeling
        block = modeling.Qwen2MoeSparseMoeBlock
        modeling.Qwen2MoeTopKRouter  # transformers >= 5
    except Exception:
        return
    try:
        forward = _make_qwen_moe_sparse_moe_block_forward(
            use_shared_expert = True,
            module_name = "unsloth_zoo.temporary_patches.qwen2_moe",
        )
        patch_function(block, "forward", forward)
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(f"Unsloth: Could not patch Qwen2MoeSparseMoeBlock: {e}")
pass
TEMPORARY_PATCHES.append(patch_qwen2_moe)
