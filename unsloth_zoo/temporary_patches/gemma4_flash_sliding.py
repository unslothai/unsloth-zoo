# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# Routes only sliding layers to an O(S*w) kernel; global, padded and non-band masks use the original SDPA.

import os
import functools
import torch
from .common import TEMPORARY_PATCHES, logger
from .utils import raise_error
from .gemma4_banded_attention import _banded_sdpa_core, _mask_is_plain_band, _packed_documents

__all__ = ["patch_gemma4_flash_sliding"]

try:
    from flash_attn import flash_attn_func as _flash_attn_func
    _HAS_FA2 = True
except Exception:
    _flash_attn_func = None
    _HAS_FA2 = False

_ORIG_SDPA = [None]
_ENGAGED = [0]
_BANDED_ENGAGED = [0]
_CAUSAL_ENGAGED = [0]


@functools.lru_cache(maxsize=1)
def _enabled():
    """Do not gate on _HAS_FA2: the banded path needs no flash-attn. Cached: cache_clear() after an env change."""
    return os.environ.get("UNSLOTH_GEMMA4_FLASH_SLIDING", "1") != "0"


@functools.lru_cache(maxsize=1)
def _force_banded():
    """Cached: call _force_banded.cache_clear() after changing UNSLOTH_BANDED_SDPA at runtime."""
    return os.environ.get("UNSLOTH_BANDED_SDPA", "0") == "1"


def _sdpa_maybe_flash_sliding(module, query, key, value, attention_mask,
                              dropout=0.0, scaling=None, is_causal=None, **kwargs):
    # Forced float32 full finetuning gives Gemma4VisionAttention fp32 q / k but fp16 v.
    if not (query.dtype == key.dtype == value.dtype):
        qkv_dtype = torch.promote_types(torch.promote_types(query.dtype, key.dtype), value.dtype)
        query, key, value = query.to(qkv_dtype), key.to(qkv_dtype), value.to(qkv_dtype)
    if (_enabled()
            and getattr(module, "is_sliding", False)
            and type(module).__name__.startswith("Gemma4")
            and query.dim() == 4 and query.shape[-1] <= 256):
        w = kwargs.get("sliding_window", None) or getattr(module, "sliding_window", None)
        Sq = query.shape[2]
        Sk = key.shape[2]
        # Without a mask, a bidirectional call (is_causal False) must not be forced causal.
        causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        # No `Sq > w` gate: at seq_len == window transformers still passes a band mask (slow SDPA kernel).
        packed_seq_lengths = kwargs.get("packed_seq_lengths", None)
        if (attention_mask is None and _packed_documents(packed_seq_lengths)
                and not torch.compiler.is_compiling()):
            logger.warning_once(
                "Unsloth: a packed gemma-4 row reached attention without a document mask "
                "(no position_ids?), so its documents attend each other."
            )
        if (w and Sq == Sk
                and (attention_mask is not None or causal)
                and _mask_is_plain_band(attention_mask, Sq, w, packed_seq_lengths=packed_seq_lengths)):
            covers_all = Sq <= w
            # A runtime FA2 failure must fall through to the banded kernel.
            use_fa2 = (_HAS_FA2 and not _force_banded()
                       and query.dtype in (torch.float16, torch.bfloat16))
            if use_fa2:
                try:
                    # flash_attn_func wants (B, S, H, D); a causal window of w keys is window_size=(w-1, 0).
                    out = _flash_attn_func(
                        query.transpose(1, 2),
                        key.transpose(1, 2),
                        value.transpose(1, 2),
                        dropout_p=dropout if module.training else 0.0,
                        softmax_scale=scaling,
                        causal=True,
                        window_size=(w - 1, 0),
                    )
                    _ENGAGED[0] += 1
                    if _ENGAGED[0] == 1:
                        logger.info_once(
                            f"Unsloth: FlashAttention-2 sliding window engaged for gemma-4 "
                            f"(window={w})."
                        )
                    return out, None                      # (B, S, H, D), no weights
                except Exception as e:
                    logger.warning_once(f"Unsloth: gemma-4 FA2 sliding fell back to banded SDPA ({e})")
            # Band covers the whole sequence: is_causal instead of a mask lets SDPA pick flash.
            if covers_all:
                try:
                    out = torch.nn.functional.scaled_dot_product_attention(
                        query, key, value,
                        dropout_p=dropout if module.training else 0.0,
                        is_causal=True, scale=scaling, enable_gqa=True,
                    )
                    _CAUSAL_ENGAGED[0] += 1
                    if _CAUSAL_ENGAGED[0] == 1:
                        logger.info_once(
                            f"Unsloth: causal SDPA engaged for gemma-4 sliding layers "
                            f"(seq_len <= window={w})."
                        )
                    return out.transpose(1, 2).contiguous(), None
                except Exception as e:
                    logger.warning_once(f"Unsloth: gemma-4 causal SDPA fell back to masked SDPA ({e})")
                return _ORIG_SDPA[0](module, query, key, value, attention_mask,
                                     dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
            try:
                # ng folds the kv heads up to the q heads as SDPA's GQA expansion does.
                ng = getattr(module, "num_key_value_groups", query.shape[1] // key.shape[1])
                out = _banded_sdpa_core(
                    query, key, value, w, scaling,
                    dropout if module.training else 0.0, ng,
                )
                _BANDED_ENGAGED[0] += 1
                if _BANDED_ENGAGED[0] == 1:
                    logger.info_once(
                        f"Unsloth: banded sliding SDPA engaged for gemma-4 "
                        f"(window={w})."
                    )
                return out, None                      # (B, S, H, D), no weights
            except Exception as e:
                logger.warning_once(f"Unsloth: gemma-4 banded sliding fell back to SDPA ({e})")
    return _ORIG_SDPA[0](module, query, key, value, attention_mask,
                         dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)


def patch_gemma4_flash_sliding():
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
    if getattr(current, "_unsloth_gemma4_flash", False) or _ORIG_SDPA[0] not in (None, current):
        return
    _ORIG_SDPA[0] = current
    _sdpa_maybe_flash_sliding._unsloth_gemma4_flash = True
    # AttentionInterface.register() does not update the global mapping that layers read.
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _sdpa_maybe_flash_sliding


TEMPORARY_PATCHES.append(patch_gemma4_flash_sliding)
