# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# Routes Muse Glimmer's sliding layers to gemma-4's O(S*w) kernel; its router needs is_sliding, absent here.

import os
import functools
import torch
from .common import TEMPORARY_PATCHES, logger
from .utils import raise_error
from .gemma4_banded_attention import _banded_sdpa_core, _mask_is_plain_band

__all__ = ["patch_muse_glimmer_banded_sliding_attention"]

try:
    from flash_attn import flash_attn_func as _flash_attn_func
    _HAS_FA2 = True
except Exception:
    _flash_attn_func = None
    _HAS_FA2 = False

_ORIG_SDPA = [None]
_PACK_MASKED_DECODE = False
_ENGAGED = [0]
_BANDED_ENGAGED = [0]
_DEFERRED = [0]

# Blocking costs ~2x causal FLOPs below 2w (band spans the triangle); engage only from 3w.
_MIN_SEQ_MULTIPLE_OF_WINDOW = 3


@functools.lru_cache(maxsize=1)
def _enabled():
    """Must not depend on flash-attn; call _enabled.cache_clear() after changing the env var."""
    return os.environ.get("UNSLOTH_MUSE_GLIMMER_BANDED_SDPA", "1") != "0"


@functools.lru_cache(maxsize=1)
def _force_banded():
    """Call cache_clear() after changing the env var."""
    return os.environ.get("UNSLOTH_MUSE_GLIMMER_BANDED_FORCE", "0") == "1"


def _is_muse_glimmer_sliding_module(module):
    """Matches by class name, not isinstance, to cover compiled copies."""
    if not getattr(module, "is_local_attention", False): return False
    cls = type(module).__name__
    return cls.startswith("MuseGlimmerText") and cls.endswith("Attention")


def _sdpa_maybe_muse_glimmer_banded(module, query, key, value, attention_mask,
                                    dropout=0.0, scaling=None, is_causal=None, **kwargs):
    # Transformers before pack_gqa repeats K and V over all query heads. For one token the heads of a group can attend to their KV head together.
    if (_PACK_MASKED_DECODE and query.ndim == 4 and query.shape[2] == 1
            and type(module).__name__ == "MuseGlimmerTextAttention"
            and not module.training and not torch.is_grad_enabled() and not dropout
            and attention_mask is not None and attention_mask.ndim == 4
            and attention_mask.shape[1:3] == (1, 1) and attention_mask.dtype == torch.bool
            and kwargs.get("position_bias") is None and not kwargs.get("output_attentions", False)
            and key.ndim == value.ndim == 4 and key.shape == value.shape
            and query.shape[0] == key.shape[0] and query.shape[1] > key.shape[1]
            and query.shape[1] == key.shape[1] * module.num_key_value_groups):
        b, heads, _, dim = query.shape
        grouped = query.reshape(b, key.shape[1], module.num_key_value_groups, dim)
        out = torch.nn.functional.scaled_dot_product_attention(
            grouped, key, value, attn_mask=attention_mask, scale=scaling, is_causal=False,
        )
        return out.reshape(b, 1, heads, dim).contiguous(), None

    if (_enabled()
            and _is_muse_glimmer_sliding_module(module)
            and query.dim() == 4):
        w = kwargs.get("sliding_window", None) or getattr(module, "sliding_window", None)
        Sq = query.shape[2]
        Sk = key.shape[2]
        # Without a mask, a bidirectional call (is_causal False) must not be forced causal.
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        # Active dropout defers: the block-local kernel's tiled RNG stream cannot match full SDPA's.
        active_dropout = dropout if getattr(module, "training", False) else 0.0
        if (w and Sq == Sk and Sq >= _MIN_SEQ_MULTIPLE_OF_WINDOW * w
                and active_dropout == 0.0
                and (attention_mask is not None or causal)
                and _mask_is_plain_band(attention_mask, Sq, w)):
            use_fa2 = (_HAS_FA2 and not _force_banded()
                       and query.shape[-1] <= 256
                       and query.dtype in (torch.float16, torch.bfloat16))
            if use_fa2:
                try:
                    # flash_attn_func wants (B, S, H, D); a causal window of w keys is window_size=(w-1, 0).
                    out = _flash_attn_func(
                        query.transpose(1, 2),
                        key.transpose(1, 2),
                        value.transpose(1, 2),
                        dropout_p=0.0,
                        softmax_scale=scaling,
                        causal=True,
                        window_size=(w - 1, 0),
                    )
                    if not torch.compiler.is_compiling():
                        _ENGAGED[0] += 1
                        if _ENGAGED[0] == 1:
                            logger.info_once(
                                f"Unsloth: FlashAttention-2 sliding window engaged for "
                                f"Muse Glimmer (window={w})."
                            )
                    return out, None
                except Exception as e:
                    logger.warning_once(
                        f"Unsloth: Muse Glimmer FA2 sliding fell back to banded SDPA ({e})")
            try:
                ng = getattr(module, "num_key_value_groups", query.shape[1] // key.shape[1])
                out = _banded_sdpa_core(query, key, value, w, scaling, 0.0, ng)
                if not torch.compiler.is_compiling():
                    _BANDED_ENGAGED[0] += 1
                    if _BANDED_ENGAGED[0] == 1:
                        logger.info_once(
                            f"Unsloth: banded sliding SDPA engaged for Muse Glimmer "
                            f"(window={w})."
                        )
                return out, None
            except Exception as e:
                logger.warning_once(
                    f"Unsloth: Muse Glimmer banded sliding fell back to SDPA ({e})")
        # Not while compiling: dynamo guards on the value, recompiling every call (unsloth#14063).
        if not torch.compiler.is_compiling():
            _DEFERRED[0] += 1
    return _ORIG_SDPA[0](module, query, key, value, attention_mask,
                         dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)


def patch_muse_glimmer_banded_sliding_attention():
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception as e:
        raise_error("transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS", e)
        return
    try:
        current = ALL_ATTENTION_FUNCTIONS["sdpa"]
    except Exception as e:
        raise_error("ALL_ATTENTION_FUNCTIONS['sdpa']", e)
        return
    # Under someone's own wrapper we are still installed: wrapping it too would call ourselves forever.
    if getattr(current, "_unsloth_muse_glimmer_banded", False) or _ORIG_SDPA[0] not in (None, current):
        return
    global _PACK_MASKED_DECODE
    from transformers.integrations import sdpa_attention
    _PACK_MASKED_DECODE = (not hasattr(sdpa_attention, "pack_gqa")
                           and os.environ.get("UNSLOTH_MUSE_GLIMMER_PACK_GQA", "1") != "0")
    _ORIG_SDPA[0] = current
    # Forward the wrapped router's sentinels, or it would wrap again when TEMPORARY_PATCHES reruns.
    try:
        for name, value in vars(current).items():
            if name.startswith("_unsloth_"):
                setattr(_sdpa_maybe_muse_glimmer_banded, name, value)
    except Exception:
        pass
    _sdpa_maybe_muse_glimmer_banded._unsloth_muse_glimmer_banded = True
    # AttentionInterface.register() does not update the global mapping that layers read.
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _sdpa_maybe_muse_glimmer_banded


def unpatch_muse_glimmer_banded_sliding_attention():
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:
        return
    current = ALL_ATTENTION_FUNCTIONS.get("sdpa", None)
    if getattr(current, "_unsloth_muse_glimmer_banded", False) and _ORIG_SDPA[0] is not None:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = _ORIG_SDPA[0]


TEMPORARY_PATCHES.append(patch_muse_glimmer_banded_sliding_attention)
