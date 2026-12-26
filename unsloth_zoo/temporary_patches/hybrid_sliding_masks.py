# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Self-contained (imports only .common) for the CPU backend."""

import logging
import os

from .common import TEMPORARY_PATCHES

__all__ = [
    "patch_hybrid_sliding_generate_masks",
]

logger = logging.getLogger(__name__)
_ENABLE_LOGGING = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"


def _unwrap_chain(fn):
    seen = []
    while fn is not None and not any(fn is s for s in seen) and len(seen) < 16:
        seen.append(fn)
        fn = getattr(fn, "__wrapped__", None) or getattr(fn, "_torchdynamo_orig_callable", None)
    return seen


def _is_builder(fn, name, known):
    for f in _unwrap_chain(fn):
        if any(f is k for k in known):
            return True
        if getattr(f, "__name__", None) == name and getattr(f, "__module__", None) == "transformers.masking_utils":
            return True
    return False


def patch_hybrid_sliding_generate_masks():
    """transformers 5.24 gives hybrid_sliding layers a full causal mask, but their KV states are window bounded."""
    try:
        import transformers.masking_utils as masking_utils
    except Exception:
        return
    mapping = getattr(masking_utils, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", None)
    entry = mapping.get("hybrid_sliding") if isinstance(mapping, dict) else None
    if not isinstance(entry, dict) or not callable(entry.get("sliding_attention")):
        return
    known_causal = [
        getattr(masking_utils, name, None)
        for name in ("create_causal_mask", "_unsloth_original_create_causal_mask", "_old_create_causal_mask")
    ] + [mapping.get("full_attention")]
    known_causal = [f for f in known_causal if callable(f)]
    current = entry["sliding_attention"]
    if not _is_builder(current, "create_causal_mask", known_causal):
        return
    # The unwrapped original comes first, as a wrapper may be compiled.
    candidates = (
        mapping.get("sliding_attention"),
        getattr(masking_utils, "_unsloth_original_create_sliding_window_causal_mask", None),
        getattr(masking_utils, "create_sliding_window_causal_mask", None),
    )
    for sliding in candidates:
        if callable(sliding) and _is_builder(sliding, "create_sliding_window_causal_mask", ()):
            entry["sliding_attention"] = sliding
            if _ENABLE_LOGGING:
                logger.info("Unsloth: hybrid_sliding layers get a sliding window mask in generate.")
            return


TEMPORARY_PATCHES.append(patch_hybrid_sliding_generate_masks)
