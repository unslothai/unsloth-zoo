# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Transformers 5.0.0-5.5.4 refuse Gemma 3 vision training on text rows without token_type_ids."""

import inspect

# Only TEMPORARY_PATCHES: cpu/runtime.py loads this file with a stand-in .common.
from .common import TEMPORARY_PATCHES

__all__ = ["patch_gemma3_text_rows"]


def _plain_mask_for_text_rows(original):
    names = list(inspect.signature(original).parameters)

    # No functools.wraps: the compiler would copy the source behind __wrapped__.
    def create_causal_mask_mapping(*args, **kwargs):
        given = {**dict(zip(names, args)), **kwargs}
        if given.get("token_type_ids") is None and given.get("pixel_values") is None:
            given["is_training"] = False
            return original(**given)
        return original(*args, **kwargs)

    create_causal_mask_mapping.__doc__ = original.__doc__
    create_causal_mask_mapping._unsloth_original = original
    return create_causal_mask_mapping


def patch_gemma3_text_rows():
    try:
        from transformers.models.gemma3 import modeling_gemma3
    except Exception:
        return False
    original = getattr(modeling_gemma3, "create_causal_mask_mapping", None)
    if original is None or hasattr(original, "_unsloth_original"):
        return False
    try:
        refuses = "`token_type_ids` is required" in inspect.getsource(original)
        names = inspect.signature(original).parameters
    except (OSError, TypeError, ValueError):
        return False
    if not refuses or not {"token_type_ids", "pixel_values", "is_training"} <= set(names):
        return False
    modeling_gemma3.create_causal_mask_mapping = _plain_mask_for_text_rows(original)
    return True


TEMPORARY_PATCHES.append(patch_gemma3_text_rows)
