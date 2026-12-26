# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from .common import (
    TEMPORARY_PATCHES,
    UNSLOTH_ENABLE_LOGGING,
)
from .utils import (
    patch_function,
    logger,
)

from .moe_utils import (
    patch_param_wrapper_for_moe,
    get_forward_moe_backend,
    extract_moe_lora_weights_for_grouped_mm,
)


def _make_lfm2_moe_lora_extractor():
    """3D layout: gate_up_proj (E, 2*I, H), down_proj (E, H, I)."""
    def _get_lfm2_moe_lora_dims(wrapper):
        if wrapper is None or not hasattr(wrapper, "get_base_layer"):
            return None, None

        base = wrapper.get_base_layer()
        param_name = getattr(wrapper, "parameter_name", None)
        if param_name == "gate_up_proj":
            input_dim = getattr(base, "hidden_dim", None)
            output_dim = getattr(base, "intermediate_dim", None)
            return input_dim, None if output_dim is None else 2 * output_dim
        if param_name == "down_proj":
            return getattr(base, "intermediate_dim", None), getattr(base, "hidden_dim", None)

        return None, None

    def _lfm2_moe_lora_extractor(wrapper, weight_A, weight_B, scaling, num_experts):
        input_dim, output_dim = _get_lfm2_moe_lora_dims(wrapper)
        return extract_moe_lora_weights_for_grouped_mm(
            wrapper,
            weight_A,
            weight_B,
            scaling,
            num_experts,
            input_dim=input_dim,
            output_dim=output_dim,
            model_name="LFM2 MoE",
            enable_logging=UNSLOTH_ENABLE_LOGGING,
            logger_obj=logger,
        )

    return _lfm2_moe_lora_extractor


def patch_lfm2_moe():
    """The native grouped-mm forward cannot consume a packed 2D bnb Params4bit gate_up_proj under 4bit QLoRA."""
    # Idempotent: qwen3_moe installs it too.
    patch_param_wrapper_for_moe()

    # Transformers < 5 has no Lfm2MoeExperts.
    try:
        from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeExperts
    except Exception:
        return

    if getattr(Lfm2MoeExperts, "_unsloth_already_patched", False):
        return

    _lfm2_lora_extractor = _make_lfm2_moe_lora_extractor()
    Lfm2MoeExperts._unsloth_lora_extractor_fn = staticmethod(_lfm2_lora_extractor)

    # Pass the function itself: patch_function serializes the source, so a closure var would be a NameError.
    patch_function(Lfm2MoeExperts, "forward", get_forward_moe_backend())
    Lfm2MoeExperts._unsloth_already_patched = True

    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: Patched LFM2 MoE experts for Split LoRA support.")


TEMPORARY_PATCHES.append(patch_lfm2_moe)
