# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

from typing import Any

try:
    import mlx.core as mx
    _MLX_AVAILABLE = True
except ImportError:
    _MLX_AVAILABLE = False

if _MLX_AVAILABLE:
    from .runtime_cce import (
        _normalize_label_smoothing,
        make_chunked_cross_entropy_loss,
        make_runtime_cce_loss_fused_finalize,
    )
else:
    def _normalize_label_smoothing(value):
        # Mirror the MLX implementation's domain check so validation is consistent whether or not MLX is installed.
        import math
        import numbers
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(
                f"label_smoothing must be a real number in [0, 1], got {value!r}")
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"label_smoothing must be a finite value in [0, 1], got {value!r}")
        return value

    def make_chunked_cross_entropy_loss(**kwargs):
        raise RuntimeError("mlx is required for CCE loss but is not installed")

    def make_runtime_cce_loss_fused_finalize(**kwargs):
        raise RuntimeError("mlx is required for CCE loss but is not installed")

__all__ = [
    "make_chunked_cross_entropy_loss",
    "make_runtime_cce_loss_fused_finalize",
    "clear_cce_cache",
]


_RUNTIME_CCE_CACHE: dict[tuple, Any] = {}


def _get_runtime_cce(
    *,
    ignore_index: int,
    logit_softcap: float,
    chunk_size: int = 0,
    quantized: bool = False,
    group_size: int | None = None,
    bits: int | None = None,
    mode: str = "affine",
    label_smoothing: float = 0.0,
    weight_is_frozen: bool = False,
    precompute_hidden_gradient: bool = False,
):
    # Normalize BEFORE key lookup: a cached entry must never let an invalid value (e.g. True -> 1.0) bypass validation.
    label_smoothing = _normalize_label_smoothing(label_smoothing)
    key = (ignore_index, logit_softcap, chunk_size, quantized, group_size, bits, mode, label_smoothing, weight_is_frozen, precompute_hidden_gradient)
    runtime_cce = _RUNTIME_CCE_CACHE.get(key)
    if runtime_cce is None:
        runtime_cce, _ = make_chunked_cross_entropy_loss(
            ignore_index=ignore_index,
            logit_softcap=logit_softcap,
            chunk_size=chunk_size,
            quantized=quantized,
            group_size=group_size,
            bits=bits,
            mode=mode,
            label_smoothing=label_smoothing,
            weight_is_frozen=weight_is_frozen,
            precompute_hidden_gradient=precompute_hidden_gradient,
        )
        _RUNTIME_CCE_CACHE[key] = runtime_cce
    return runtime_cce


def clear_cce_cache():
    """Clear the CCE kernel cache (call when switching models/devices)."""
    _RUNTIME_CCE_CACHE.clear()
