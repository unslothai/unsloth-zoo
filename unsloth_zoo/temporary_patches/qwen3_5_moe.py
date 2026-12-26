# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from .common import (
    TEMPORARY_PATCHES,
    UNSLOTH_ENABLE_LOGGING,
)
from .utils import (
    patch_function,
    raise_error,
    logger,
)
from .moe_utils import patch_param_wrapper_for_moe
from .qwen3_moe import (
    _make_qwen_moe_lora_extractor,
    _make_qwen_moe_experts_forward,
    _make_qwen_moe_sparse_moe_block_forward,
    _patch_causal_lm_forward_for_hidden_states,
)


def patch_qwen3_5_moe():
    try:
        import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe
        transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeSparseMoeBlock
    except Exception as e:
        return

    patch_param_wrapper_for_moe()
    _qwen3_5_lora_extractor = _make_qwen_moe_lora_extractor()

    try:
        import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe
        transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeExperts._unsloth_lora_extractor_fn = staticmethod(_qwen3_5_lora_extractor)
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(f"Unsloth: Could not register Qwen3_5MoeExperts LoRA extractor: {e}")

    try:
        forward = _make_qwen_moe_experts_forward(
            module_name="unsloth_zoo.temporary_patches.qwen3_5_moe"
        )
        patch_function(
            transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeExperts,
            "forward",
            forward,
        )

        sparse_moe_block_forward = _make_qwen_moe_sparse_moe_block_forward(
            use_shared_expert=True,
            module_name="unsloth_zoo.temporary_patches.qwen3_5_moe",
        )
        patch_function(
            transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeSparseMoeBlock,
            "forward",
            sparse_moe_block_forward,
        )
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(f"Unsloth: Could not patch Qwen3_5MoeExperts or Qwen3_5MoeSparseMoeBlock: {e}")

    try:
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            Qwen3_5MoeForCausalLM,
            MoeCausalLMOutputWithPast,
        )
        _patch_causal_lm_forward_for_hidden_states(
            Qwen3_5MoeForCausalLM,
            MoeCausalLMOutputWithPast,
            "Qwen3_5MoeForCausalLM",
            extra_output_kwargs_fn=lambda outputs: {
                "aux_loss": None,
                "router_logits": outputs.router_logits,
            },
        )
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(f"Unsloth: Could not patch Qwen3_5MoeForCausalLM.forward: {e}")

TEMPORARY_PATCHES.append(patch_qwen3_5_moe)
