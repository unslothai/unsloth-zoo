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
    """Qwen2-MoE (Qwen1.5-MoE) SparseMoeBlock: the shared Qwen MoE block forward, eager in training.

    The block is otherwise compiled as its own region, so Dynamo traces the routing replay hooks of
    every router: their per-layer state (`layer_inputs[i]`, `len(record)`) becomes a guard, and each of
    the 24 layers recompiles the block and the decoder layer until the recompile limit. On Colab
    A100-80 the first GRPO step of Qwen1.5-MoE-A2.7B with routing replay did not finish in 40 minutes.
    Qwen3-MoE / Qwen3-Next / Qwen3.5-MoE already run this forward.
    """
    try:
        import transformers.models.qwen2_moe.modeling_qwen2_moe as modeling
        block = modeling.Qwen2MoeSparseMoeBlock
        modeling.Qwen2MoeTopKRouter  # transformers >= 5: the router returns (logits, weights, ids)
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
