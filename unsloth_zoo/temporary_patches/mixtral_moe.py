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


def _make_mixtral_moe_lora_extractor():
    """Fused 3D layout: gate_up_proj (E, 2*I, H), down_proj (E, H, I)."""
    def _get_mixtral_moe_lora_dims(wrapper):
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

    def _mixtral_moe_lora_extractor(wrapper, weight_A, weight_B, scaling, num_experts):
        input_dim, output_dim = _get_mixtral_moe_lora_dims(wrapper)
        return extract_moe_lora_weights_for_grouped_mm(
            wrapper,
            weight_A,
            weight_B,
            scaling,
            num_experts,
            input_dim=input_dim,
            output_dim=output_dim,
            model_name="Mixtral MoE",
            enable_logging=UNSLOTH_ENABLE_LOGGING,
            logger_obj=logger,
        )

    return _mixtral_moe_lora_extractor


def patch_mixtral_moe():
    """Native MixtralExperts.forward runs F.linear on packed 4-bit weights, which raises a shape error."""
    patch_param_wrapper_for_moe()

    # Transformers < 5 has no MixtralExperts.
    try:
        from transformers.models.mixtral.modeling_mixtral import MixtralExperts
    except Exception:
        return

    if getattr(MixtralExperts, "_unsloth_already_patched", False):
        return

    _mixtral_lora_extractor = _make_mixtral_moe_lora_extractor()
    MixtralExperts._unsloth_lora_extractor_fn = staticmethod(_mixtral_lora_extractor)

    # No closure: patch_function serializes the source, so a closure variable would be a NameError. Mirrors lfm2_moe.py.
    patch_function(MixtralExperts, "forward", get_forward_moe_backend())
    MixtralExperts._unsloth_already_patched = True

    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: Patched Mixtral MoE experts for Split LoRA support.")


TEMPORARY_PATCHES.append(patch_mixtral_moe)
