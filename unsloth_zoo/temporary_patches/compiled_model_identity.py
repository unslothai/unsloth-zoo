# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Keep compiled-cache model classes counted as transformers' own code (is_custom_code)."""
from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING
from .utils import logger

__all__ = ["patch_compiled_model_is_custom_code", "UNSLOTH_COMPILED_MODULE_PREFIX"]

UNSLOTH_COMPILED_MODULE_PREFIX = "unsloth_compiled_module_"


def patch_compiled_model_is_custom_code():
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return
    original = PreTrainedModel.__dict__.get("is_custom_code", None)
    if original is None or getattr(original, "_unsloth_patched", False):
        return
    original_function = original.__func__ if isinstance(original, classmethod) else original

    def is_custom_code(cls) -> bool:
        if cls.is_remote_code():
            return True
        module = getattr(cls, "__module__", "") or ""
        if module.startswith("transformers."):
            return False
        if module.startswith(UNSLOTH_COMPILED_MODULE_PREFIX):
            return False
        return bool(original_function(cls))

    method = classmethod(is_custom_code)
    method._unsloth_patched = True
    PreTrainedModel.is_custom_code = method
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: Patched PreTrainedModel.is_custom_code so compiled classes keep their checkpoint conversions.")
pass

TEMPORARY_PATCHES.append(patch_compiled_model_is_custom_code)
