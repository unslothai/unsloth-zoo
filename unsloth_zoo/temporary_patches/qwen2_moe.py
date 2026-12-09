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
    # Compiled, the block traces the routing replay router hooks and guards on their per-layer
    # state, recompiling per layer until the limit. Qwen3-MoE / Qwen3-Next / Qwen3.5-MoE share this forward.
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
