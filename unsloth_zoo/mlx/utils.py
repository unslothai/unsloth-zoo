# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import mlx.core as mx
import mlx.nn as nn
import mlx.utils
import ast
import collections
import contextlib
import contextvars
import copy
import dis
import functools
import inspect
import itertools
import importlib
import importlib.util
import json
import math
import numbers
import operator
import textwrap
import numpy as np
import os
import pickle
import random
import re
import sys
import shutil
import stat
import struct
import tempfile
import queue as _queue_module
import threading
import time
import types
import unicodedata
import warnings
import weakref
import zlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial, wraps
from pathlib import Path
from typing import NamedTuple

from packaging.version import Version as _Version


from unsloth_zoo.mlx.cce import _get_runtime_cce
from unsloth_zoo.private_staging import keep_mode, precreate_private_temp, weights_staging
from unsloth_zoo.prompt_completion_boundary import _prompt_completion_boundary
from unsloth_zoo.mlx.cce.runtime_cce import _normalize_label_smoothing


_LLAMA_CPP_PATCHER_ENV_LOCK = threading.Lock()


def _safe_token_denominator(ntoks):
    return mx.maximum(ntoks.astype(mx.float32), mx.array(1.0, dtype=mx.float32))


def _normalize_seed(seed, default=3407):
    return default if seed is None else int(seed)


class _MLXNormOutputCastState:
    __slots__ = ("patched_classes", "missing", "lock")

    def __init__(self):
        self.patched_classes = set()
        self.missing = object()
        self.lock = threading.RLock()


_MLX_NORM_OUTPUT_CAST_STATE = _MLXNormOutputCastState()


def _mlx_norm_path_part_is_norm(part: str) -> bool:
    return "norm" in part or part.startswith("ln_") or part == "ln_f"


def is_mlx_norm_parameter_path(path) -> bool:
    parts = str(path).lower().split(".")
    return any(_mlx_norm_path_part_is_norm(part) for part in parts[:-1])


def is_mlx_norm_module_path(path) -> bool:
    return any(
        _mlx_norm_path_part_is_norm(part)
        for part in str(path).lower().split(".")
    )


def _join_mlx_parameter_path(module_path, parameter_path):
    if module_path and parameter_path:
        return f"{module_path}.{parameter_path}"
    return module_path or parameter_path


def _mlx_norm_runtime():
    import mlx.core as _mx
    import mlx.nn as _nn
    from mlx.utils import tree_flatten as _tree_flatten

    return _mx, _nn, _tree_flatten


def _has_mlx_norm_selected_floating_parameter(module_path, module) -> bool:
    _mx, _nn, tree_flatten = _mlx_norm_runtime()
    try:
        parameters = module.parameters()
    except Exception:
        return False

    module_path_selected = is_mlx_norm_module_path(module_path)
    try:
        for parameter_path, value in tree_flatten(parameters):
            if (
                hasattr(value, "dtype")
                and _mx.issubdtype(value.dtype, _mx.floating)
                and (
                    module_path_selected
                    or is_mlx_norm_parameter_path(parameter_path)
                    or is_mlx_norm_parameter_path(
                        _join_mlx_parameter_path(module_path, parameter_path)
                    )
                )
            ):
                return True
    except Exception:
        return False
    return False


def _has_mlx_floating_parameter(module) -> bool:
    _mx, _nn, tree_flatten = _mlx_norm_runtime()
    try:
        parameters = module.parameters()
    except Exception:
        return False

    try:
        for _, value in tree_flatten(parameters):
            if hasattr(value, "dtype") and _mx.issubdtype(value.dtype, _mx.floating):
                return True
    except Exception:
        return False
    return False


def _has_mlx_parameterized_non_norm_children(module) -> bool:
    _mx, _nn, tree_flatten = _mlx_norm_runtime()
    try:
        children = module.children()
    except Exception:
        return False

    try:
        is_module = getattr(_nn.Module, "is_module", None)
        child_items = (
            tree_flatten(children, is_leaf=is_module)
            if is_module is not None else tree_flatten(children)
        )
        for _, child in child_items:
            if (
                isinstance(child, _nn.Module)
                and "norm" not in type(child).__name__.lower()
                and _has_mlx_floating_parameter(child)
            ):
                return True
    except Exception:
        return False
    return False


def is_mlx_norm_output_cast_candidate(module_path, module) -> bool:
    _mx, _nn, tree_flatten = _mlx_norm_runtime()
    base_norm_classes = tuple(
        cls for cls in (getattr(_nn, "RMSNorm", None), getattr(_nn, "LayerNorm", None))
        if isinstance(cls, type)
    )
    norm_cls = type(module)
    if base_norm_classes and issubclass(norm_cls, base_norm_classes):
        return True
    if "norm" not in norm_cls.__name__.lower():
        return False
    if _has_mlx_parameterized_non_norm_children(module):
        return False
    if not _has_mlx_norm_selected_floating_parameter(module_path, module):
        return False
    return True


def mlx_norm_input_dtype(args, kwargs):
    for value in args:
        if hasattr(value, "dtype"):
            return value.dtype
    for value in kwargs.values():
        if hasattr(value, "dtype"):
            return value.dtype
    return None


def iter_mlx_norm_output_cast_classes(model=None):
    _mx, _nn, tree_flatten = _mlx_norm_runtime()
    norm_classes = []
    seen = set()

    for norm_cls in (getattr(_nn, "RMSNorm", None), getattr(_nn, "LayerNorm", None)):
        if isinstance(norm_cls, type):
            norm_classes.append(norm_cls)
            seen.add(norm_cls)

    if model is not None:
        try:
            named_modules = model.named_modules()
        except Exception:
            named_modules = ()
        for module_path, module in named_modules:
            if is_mlx_norm_output_cast_candidate(module_path, module):
                norm_cls = type(module)
                if norm_cls not in seen:
                    norm_classes.append(norm_cls)
                    seen.add(norm_cls)

    return tuple(norm_classes)


def _set_mlx_norm_output_cast_classes(enabled: bool, norm_classes) -> None:
    patched_classes = _MLX_NORM_OUTPUT_CAST_STATE.patched_classes
    for norm_cls in norm_classes:
        patched = norm_cls in patched_classes
        if enabled:
            original_call = norm_cls.__call__
            current_is_wrapper = getattr(
                original_call, "_unsloth_norm_output_cast_wrapper", False
            )
            if patched and not current_is_wrapper:
                patched_classes.discard(norm_cls)
                patched = False
            if (
                patched
                or current_is_wrapper
            ):
                continue

            def norm_call_cast_output(self, *args, _original_call=original_call, **kwargs):
                input_dtype = mlx_norm_input_dtype(args, kwargs)
                out = _original_call(self, *args, **kwargs)
                if (
                    input_dtype is not None
                    and hasattr(out, "dtype")
                    and out.dtype != input_dtype
                ):
                    return out.astype(input_dtype)
                return out

            norm_call_cast_output._unsloth_norm_output_cast_wrapper = True
            norm_call_cast_output._unsloth_original_call = original_call
            norm_cls._unsloth_original_call = original_call
            norm_cls.__call__ = norm_call_cast_output
            norm_cls._unsloth_cast_output_to_input_dtype = True
            patched_classes.add(norm_cls)
        elif patched:
            if not getattr(norm_cls.__call__, "_unsloth_norm_output_cast_wrapper", False):
                patched_classes.discard(norm_cls)
                continue
            original_call = getattr(norm_cls, "_unsloth_original_call", None)
            if original_call is not None:
                norm_cls.__call__ = original_call
            norm_cls._unsloth_original_call = None
            norm_cls._unsloth_cast_output_to_input_dtype = False
            patched_classes.discard(norm_cls)


def mlx_norm_output_cast_patched_classes():
    with _MLX_NORM_OUTPUT_CAST_STATE.lock:
        return tuple(_MLX_NORM_OUTPUT_CAST_STATE.patched_classes)


def snapshot_mlx_norm_output_cast_state(norm_classes=None):
    with _MLX_NORM_OUTPUT_CAST_STATE.lock:
        patched_classes = _MLX_NORM_OUTPUT_CAST_STATE.patched_classes
        missing = _MLX_NORM_OUTPUT_CAST_STATE.missing
        snapshot_classes = []
        seen = set()
        for norm_cls in patched_classes:
            snapshot_classes.append(norm_cls)
            seen.add(norm_cls)
        for norm_cls in norm_classes or ():
            if isinstance(norm_cls, type) and norm_cls not in seen:
                snapshot_classes.append(norm_cls)
                seen.add(norm_cls)

        return tuple(
            (
                norm_cls,
                norm_cls in patched_classes,
                norm_cls.__dict__.get("__call__", missing),
                norm_cls.__dict__.get(
                    "_unsloth_original_call",
                    missing,
                ),
                norm_cls.__dict__.get(
                    "_unsloth_cast_output_to_input_dtype",
                    missing,
                ),
            )
            for norm_cls in snapshot_classes
        )


def _restore_mlx_norm_output_cast_attr(norm_cls, attr_name, value) -> None:
    if value is _MLX_NORM_OUTPUT_CAST_STATE.missing:
        try:
            delattr(norm_cls, attr_name)
        except AttributeError:
            pass
    else:
        setattr(norm_cls, attr_name, value)


def restore_mlx_norm_output_cast_state(snapshot) -> None:
    with _MLX_NORM_OUTPUT_CAST_STATE.lock:
        patched_classes = _MLX_NORM_OUTPUT_CAST_STATE.patched_classes
        desired = {}
        for entry in snapshot:
            try:
                norm_cls, was_patched, call, original_call, cast_output = entry
            except (TypeError, ValueError):
                continue
            if isinstance(norm_cls, type):
                desired[norm_cls] = (was_patched, call, original_call, cast_output)

        for norm_cls, (was_patched, call, original_call, cast_output) in desired.items():
            current_call = getattr(norm_cls, "__call__", None)
            current_is_wrapper = getattr(
                current_call, "_unsloth_norm_output_cast_wrapper", False
            )
            if not was_patched and not current_is_wrapper:
                patched_classes.discard(norm_cls)
                continue
            _restore_mlx_norm_output_cast_attr(norm_cls, "__call__", call)
            _restore_mlx_norm_output_cast_attr(
                norm_cls, "_unsloth_original_call", original_call
            )
            _restore_mlx_norm_output_cast_attr(
                norm_cls, "_unsloth_cast_output_to_input_dtype", cast_output
            )
            if was_patched:
                patched_classes.add(norm_cls)
            else:
                patched_classes.discard(norm_cls)


def set_mlx_norm_output_cast_to_input_dtype(enabled: bool, model=None) -> None:
    """Patches norm classes process-wide: overlapping runs in one process are unsafe; snapshot and restore the state."""
    with _MLX_NORM_OUTPUT_CAST_STATE.lock:
        try:
            from . import compile as _mlx_compile
            _mlx_compile.set_qwen3_vision_norm_cast_output(enabled)
        except Exception:
            pass

        norm_classes = list(iter_mlx_norm_output_cast_classes(model))
        if not enabled:
            norm_classes.extend(
                norm_cls for norm_cls in mlx_norm_output_cast_patched_classes()
                if norm_cls not in norm_classes
            )
        _set_mlx_norm_output_cast_classes(enabled, norm_classes)


# MLX raises on backward through a gather/scatter index; detaching indices changes no forward value.
_MLX_INDEX_PRODUCERS = ("argpartition", "argsort", "argmax", "argmin")
_MLX_INDEX_CONSUMERS = {  # index-argument positions, by op
    "take": (1,), "take_along_axis": (1,), "put_along_axis": (1,),
    "gather_mm": (2, 3), "gather_qmm": (4, 5)}
_MLX_INDEX_KEYWORDS = frozenset(("indices", "lhs_indices", "rhs_indices"))
_MLX_INDEX_OP_NAMES = _MLX_INDEX_PRODUCERS + tuple(_MLX_INDEX_CONSUMERS)
_MLX_INDEX_GRADIENT_LOCK = threading.RLock()
# Runs still needing mlx.core wrapped: process-wide and guarded by the lock, as unpatching is process-wide.
_MLX_TRAINING_PATCH_DEPTH = 0
# Whether this context is inside a training step: a global would let one thread's eval clear another's flag.
_MLX_TRAINING_ACTIVE_DEPTH = contextvars.ContextVar(
    "unsloth_mlx_training_active_depth", default=0)
# Tuple, not list: a mutable ContextVar default is shared by every context that never set one.
_MLX_TRAINING_PAUSE_STACK = contextvars.ContextVar(
    "unsloth_mlx_training_pause_stack", default=())
# MLX differentiates integer arrays, so only real index positions are detached.
_MLX_INTEGER_DTYPES = frozenset((mx.int8, mx.int16, mx.int32, mx.int64,
                                 mx.uint8, mx.uint16, mx.uint32, mx.uint64))


def _detach_if_index(value):
    return (mx.stop_gradient(value)
            if getattr(value, "dtype", None) in _MLX_INTEGER_DTYPES else value)


def _wrap_mlx_index_op(name, original):
    positions = _MLX_INDEX_CONSUMERS.get(name)

    @wraps(original)
    def wrapper(*args, **kwargs):
        if not mlx_training_patches_active():
            return original(*args, **kwargs)
        if positions is None:  # producer: the result is entirely an index
            return mx.stop_gradient(original(*args, **kwargs))
        return original(
            *(_detach_if_index(arg) if i in positions else arg
              for i, arg in enumerate(args)),
            **{key: _detach_if_index(value) if key in _MLX_INDEX_KEYWORDS
               else value for key, value in kwargs.items()},
        )

    wrapper._unsloth_index_stop_gradient = True
    wrapper._unsloth_index_original = original
    return wrapper


def _set_mlx_index_gradient_stop(enabled: bool) -> None:
    for name in _MLX_INDEX_OP_NAMES:
        current = getattr(mx, name, None)
        if current is None:
            continue
        patched = bool(getattr(current, "_unsloth_index_stop_gradient", False))
        if enabled and not patched:
            setattr(mx, name, _wrap_mlx_index_op(name, current))
        elif not enabled and patched:
            setattr(mx, name, current._unsloth_index_original)

    current = getattr(mx.array, "__getitem__", None)
    if current is None:
        return
    patched = bool(getattr(current, "_unsloth_index_stop_gradient", False))
    if enabled and not patched:
        @wraps(current)
        def getitem(array, key):
            if mlx_training_patches_active():
                key = _detach_integer_arrays(key)
            return current(array, key)

        getitem._unsloth_index_stop_gradient = True
        getitem._unsloth_index_original = current
        mx.array.__getitem__ = getitem
    elif not enabled and patched:
        mx.array.__getitem__ = current._unsloth_index_original


# Array-masked training SDPA runs MLX's unfused fallback, scoring every key even outside the window.
_TRAINING_ATTENTION_BLOCK = 512
_WINDOW_MASKS = {}


def _register_window_mask(mask, window):
    key = id(mask)

    def forget(ref):
        if _WINDOW_MASKS.get(key, (None,))[0] is ref:
            del _WINDOW_MASKS[key]

    _WINDOW_MASKS[key] = (weakref.ref(mask, forget), window)


def _registered_window(mask):
    ref, window = _WINDOW_MASKS.get(id(mask), (None, None))
    return window if ref is not None and ref() is mask else None


def _carry_window_masks(outer, inner):
    """`mx.checkpoint` hands the layer new array objects for its arguments."""
    (outer_args, outer_kwargs), (inner_args, inner_kwargs) = outer, inner
    pairs = [*zip(outer_args, inner_args),
             *((outer_kwargs[k], inner_kwargs.get(k)) for k in outer_kwargs)]
    for before, after in pairs:
        if (window := _registered_window(before)) is not None:
            _register_window_mask(after, window)


class _PaddingFreeLayout(NamedTuple):
    """Flat [1, total] <-> right-padded [num_rows, span]; slots[n] is token n's padded position; total >= span."""
    slots: mx.array
    num_rows: int
    span: int

    @property
    def total(self):
        return self.slots.shape[0]


def _padding_free_layout(slots, row_mask):
    return _PaddingFreeLayout(slots, *row_mask.shape)


def _padding_free_capacity(tokens, num_rows, span):
    """At least span, rounded to 64; None below an eighth saved, where scatter and gather cost more than padding."""
    capacity = -(-max(tokens, span, 1) // 64) * 64
    return capacity if capacity * 8 <= num_rows * span * 7 else None


_PADDING_FREE_LAYOUT = contextvars.ContextVar("unsloth_mlx_padding_free_layout", default=None)


@contextlib.contextmanager
def _padding_free_scope(layout):
    token = _PADDING_FREE_LAYOUT.set(layout)
    try:
        yield
    finally:
        _PADDING_FREE_LAYOUT.reset(token)


def _wrap_create_causal_mask(original):
    @wraps(original)
    def wrapper(N, offset=0, window_size=None, *args, **kwargs):
        plain = (isinstance(offset, int) and offset == 0 and not args
                 and all(v is None for v in kwargs.values()))
        layout = _PADDING_FREE_LAYOUT.get()
        if plain and layout is not None and N == layout.total:
            # Mixers see [num_rows, span] rows; _padding_free_mask refuses any other mask shape.
            N = layout.span
        mask = original(N, offset, window_size, *args, **kwargs)
        if window_size is not None and plain and mlx_training_patches_active():
            _register_window_mask(mask, window_size)
        return mask

    wrapper._unsloth_original = original
    return wrapper


def _windowed_attention(sdpa, q, k, v, scale, window, block):
    # Blocks fold into the batch: per-block slices would exceed Metal's kernel argument limit in the backward.
    B, T = q.shape[0], q.shape[-2]
    n = -(-T // block)

    def fold(t, with_previous):
        t = mx.pad(t, [(0, 0), (0, 0), (0, n * block - T), (0, 0)])
        t = t.reshape(B, t.shape[1], n, block, t.shape[-1])
        if with_previous:
            previous = mx.pad(t[:, :, :-1], [(0, 0), (0, 0), (1, 0), (0, 0), (0, 0)])
            t = mx.concatenate([previous, t], axis=3)
        return t.transpose(0, 2, 1, 3, 4).reshape(B * n, t.shape[1], t.shape[3], t.shape[4])

    rows = mx.arange(n)[:, None, None] * block + mx.arange(block)[:, None]
    cols = mx.arange(n)[:, None, None] * block + mx.arange(-block, block)
    mask = (cols >= 0) & (rows >= cols) & (rows < cols + window)
    mask = mx.broadcast_to(mask[None, :, None], (B, n, 1, block, 2 * block))
    mask = mask.reshape(B * n, 1, block, 2 * block)
    out = sdpa(fold(q, False), fold(k, True), fold(v, True), scale=scale, mask=mask)
    out = out.reshape(B, n, -1, block, out.shape[-1]).transpose(0, 2, 1, 3, 4)
    return out.reshape(B, -1, n * block, out.shape[-1])[..., :T, :]


def _windowing_pays(q, k, block):
    # Skipped scores vs padded, folded q/k/v copies; 2.5 is empirical.
    heads, T, dim = q.shape[1], q.shape[2], q.shape[3]
    padded = -(-T // block) * block
    skipped = heads * (T * T - 2 * block * padded)
    return skipped >= 2.5 * (heads + 2 * k.shape[1]) * padded * dim


# mlx 0.32.4 trains head dims above 256 fused only on NAX; elsewhere its fallback builds all T x S scores.
_FUSED_TRAINING_HEAD_DIM = 256
_CHUNKED_ATTENTION_QUERIES = 512


def _chunking_bounds_scores(q, v, mask):
    from .attention import _stock_runs_nax

    return (max(q.shape[-1], v.shape[-1]) > _FUSED_TRAINING_HEAD_DIM and q.shape[-2] > _CHUNKED_ATTENTION_QUERIES
            and v.shape[-2] >= q.shape[-2] and (mask is None or isinstance(mask, mx.array) or mask == "causal") and not _stock_runs_nax())


def _query_chunked_attention(sdpa, q, k, v, scale, mask, block):
    # Peak memory grows with T rather than T^2.
    T, S = q.shape[-2], k.shape[-2]
    n = -(-T // block)
    bounds = [T * i // n for i in range(n + 1)]
    outputs = []
    for start, stop in zip(bounds, bounds[1:]):
        # Causal chunks keep keys only through their last row, where mlx's lower-right causal mask aligns.
        keys = S - T + stop if isinstance(mask, str) else S
        rows = mask
        if isinstance(mask, mx.array) and mask.ndim >= 2 and mask.shape[-2] == T:
            rows = mask[..., start:stop, :]
        outputs.append(sdpa(q[..., start:stop, :], k[..., :keys, :], v[..., :keys, :], scale=scale, mask=rows))
    return mx.concatenate(outputs, axis=2)


def _as_array_mask(q, k, mask):
    T, S = q.shape[-2], k.shape[-2]
    if mask is None:
        return mx.ones((T, S), dtype=mx.bool_)
    return mx.arange(S)[None] <= mx.arange(S - T, S)[:, None]


# mlx 0.32.5 fused SDPA VJP keeps its P and dS tiles in input dtype; fp32 wins only at these sizes.
_FP32_CAUSAL_HEAD_DIMS = frozenset((64, 128))
_FP32_CAUSAL_MIN_QUERIES = 2047
# Set by MLXTrainer under float16 loss scaling: scaled grads do not underflow, so fp32 only costs time.
_MLX_LOSS_SCALED_TRAINING = contextvars.ContextVar("unsloth_mlx_loss_scaled_training", default=False)


def _fp32_runs_stock_kernels():
    # NAX GPUs run fp32 attention on their NAX kernels only under TF32; otherwise the fp32 route can cost more.
    from .attention import _stock_runs_nax, _tf32_enabled

    return _tf32_enabled() or not _stock_runs_nax()


def _fp32_attention_routes(q, k, v, mask, head_dims):
    D, T = k.shape[-1], q.shape[-2]
    return (os.environ.get("UNSLOTH_MLX_FP32_TRAIN_ATTENTION", "1") != "0"
            and q.dtype == k.dtype == v.dtype and q.dtype in (mx.bfloat16, mx.float16) and T > 8
            and D == v.shape[-1] and D in head_dims
            and (mask is None or isinstance(mask, str) and mask == "causal" and T <= k.shape[-2])
            and mx.metal.is_available() and mx.default_device() == mx.gpu)


def _fp32_attention(sdpa, q, k, v, scale, mask):
    out = sdpa(q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale=scale, mask=mask)
    return out.astype(q.dtype)


# Vision head dims of the Qwen3-VL family (Qwen3.5 64, Qwen3-VL 72 and 80).
_FP32_VISION_HEAD_DIMS = frozenset((64, 72, 80))


def fused_vision_attention(q, k, v, *, scale):
    """fp32 inputs inside a training step, stock dtype outside; on None the caller keeps its explicit path."""
    if not _fp32_attention_routes(q, k, v, None, _FP32_VISION_HEAD_DIMS):
        return None
    sdpa = mx.fast.scaled_dot_product_attention
    sdpa = getattr(sdpa, "_unsloth_original", sdpa)
    if mlx_training_patches_active():
        return _fp32_attention(sdpa, q, k, v, scale, None)
    return sdpa(q, k, v, scale=scale)


def _wrap_training_sdpa(original):
    @wraps(original)
    def wrapper(q, k, v, *, scale, mask=None, **kwargs):
        T = q.shape[-2]
        # mlx 0.32.4's fused VJP raises for <= 8 queries and for sinks: an array mask goes unfused.
        if (T <= 8 or kwargs.get("sinks") is not None) and (
                mask is None or isinstance(mask, str) and mask == "causal") and mlx_training_patches_active():
            mask = _as_array_mask(q, k, mask)
        if (isinstance(mask, mx.array) and mask.shape == (T, T) and k.shape[-2] == T
                and all(value is None for value in kwargs.values())):
            window = _registered_window(mask)
            if window is not None:
                block = max(_TRAINING_ATTENTION_BLOCK, window)
                if _windowing_pays(q, k, block):
                    return _windowed_attention(original, q, k, v, scale, window, block)
        # Disjoint by head dim: D64/D128 fp32 route, D > 256 query chunks, else stock.
        if (all(value is None for value in kwargs.values()) and isinstance(mask, str) and mask == "causal"
                and T >= _FP32_CAUSAL_MIN_QUERIES and mlx_training_patches_active()
                and not _MLX_LOSS_SCALED_TRAINING.get()
                and _fp32_attention_routes(q, k, v, mask, _FP32_CAUSAL_HEAD_DIMS) and _fp32_runs_stock_kernels()):
            return _fp32_attention(original, q, k, v, scale, mask)
        if (all(value is None for value in kwargs.values()) and mlx_training_patches_active()
                and _chunking_bounds_scores(q, v, mask)):
            return _query_chunked_attention(original, q, k, v, scale, mask, _CHUNKED_ATTENTION_QUERIES)
        return original(q, k, v, scale=scale, mask=mask, **kwargs)

    wrapper._unsloth_original = original
    return wrapper


def _set_mlx_windowed_attention(enabled: bool) -> None:
    targets = [(mx.fast, "scaled_dot_product_attention", _wrap_training_sdpa)]
    for name in ("mlx_lm.models.base", "mlx_vlm.models.base"):
        if sys.modules.get(name) is not None:
            targets.append((sys.modules[name], "create_causal_mask", _wrap_create_causal_mask))
    for module, attr, wrap in targets:
        current = getattr(module, attr, None)
        if current is None:
            continue
        original = getattr(current, "_unsloth_original", None)
        if enabled and original is None:
            setattr(module, attr, wrap(current))
        elif not enabled and original is not None:
            setattr(module, attr, original)


def _train_qmm_call(native):
    from . import matmul

    def call(self, x):
        routed = matmul.call_dense_train_qmm(self, x) if mlx_training_patches_active() else None
        if routed is None:
            return native(self, x)
        return routed + self["bias"] if "bias" in self else routed

    # Outside a training context every call is the native one, so contracts pinning the native still hold.
    call._unsloth_original = call._unsloth_exact_route_of = native
    return call


def _set_mlx_train_qmm(enabled: bool) -> None:
    current = nn.QuantizedLinear.__call__
    original = getattr(current, "_unsloth_original", None)
    # A __call__ someone else rebound keeps its behaviour: only mlx's own method takes the route.
    if enabled and original is None and getattr(current, "__module__", "").startswith("mlx.nn."):
        from . import matmul
        if matmul.dense_train_qmm_available():
            nn.QuantizedLinear.__call__ = _train_qmm_call(current)
    elif not enabled and original is not None:
        nn.QuantizedLinear.__call__ = original


def acquire_mlx_training_patches() -> None:
    """Reference-counted: mlx.core patches are process-wide, so an inner run must not unpatch an outer one."""
    global _MLX_TRAINING_PATCH_DEPTH
    with _MLX_INDEX_GRADIENT_LOCK:
        from .attention import install_sparse_attention_training
        install_sparse_attention_training()
        if _MLX_TRAINING_PATCH_DEPTH == 0:
            _set_mlx_index_gradient_stop(True)
            _set_mlx_windowed_attention(True)
            _set_mlx_train_qmm(True)
        _MLX_TRAINING_PATCH_DEPTH += 1
    _MLX_TRAINING_ACTIVE_DEPTH.set(_MLX_TRAINING_ACTIVE_DEPTH.get() + 1)


def release_mlx_training_patches() -> None:
    global _MLX_TRAINING_PATCH_DEPTH
    with _MLX_INDEX_GRADIENT_LOCK:
        if _MLX_TRAINING_PATCH_DEPTH == 0:
            return
        _MLX_TRAINING_PATCH_DEPTH -= 1
        if _MLX_TRAINING_PATCH_DEPTH == 0:
            _set_mlx_index_gradient_stop(False)
            _set_mlx_windowed_attention(False)
            _set_mlx_train_qmm(False)
    _MLX_TRAINING_ACTIVE_DEPTH.set(max(0, _MLX_TRAINING_ACTIVE_DEPTH.get() - 1))


def pause_mlx_training_patches() -> bool:
    """Clears only this context's flag; returns whether process-wide patches came off, for resume."""
    global _MLX_TRAINING_PATCH_DEPTH
    _MLX_TRAINING_PAUSE_STACK.set(
        _MLX_TRAINING_PAUSE_STACK.get() + (_MLX_TRAINING_ACTIVE_DEPTH.get(),))
    _MLX_TRAINING_ACTIVE_DEPTH.set(0)
    with _MLX_INDEX_GRADIENT_LOCK:
        if _MLX_TRAINING_PATCH_DEPTH != 1:
            return False
        _MLX_TRAINING_PATCH_DEPTH = 0
        _set_mlx_index_gradient_stop(False)
        _set_mlx_windowed_attention(False)
        _set_mlx_train_qmm(False)
        return True


def resume_mlx_training_patches(paused: bool) -> None:
    """Increments, never assigns 1: another trainer may have acquired the patches during the pause."""
    global _MLX_TRAINING_PATCH_DEPTH
    with _MLX_INDEX_GRADIENT_LOCK:
        if paused:
            if _MLX_TRAINING_PATCH_DEPTH == 0:
                _set_mlx_index_gradient_stop(True)
                _set_mlx_windowed_attention(True)
                _set_mlx_train_qmm(True)
            _MLX_TRAINING_PATCH_DEPTH += 1
    stack = _MLX_TRAINING_PAUSE_STACK.get()
    if stack:
        _MLX_TRAINING_ACTIVE_DEPTH.set(stack[-1])
        _MLX_TRAINING_PAUSE_STACK.set(stack[:-1])


def mlx_training_patches_active() -> bool:
    return _MLX_TRAINING_ACTIVE_DEPTH.get() > 0


_MLX_GELU_APPROX_FINITE_GRAD = None


def _gelu_approx_finite_grad(x):
    # Before mlx 0.32.5 fp16 grads are NaN for large |x|; clipping other dtypes can trip a shapeless compile bug.
    if x.dtype != mx.float16:
        return 0.5 * x * (1 + mx.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
    t = mx.clip(x, -10, 10)
    u = 1 + mx.tanh(math.sqrt(2 / math.pi) * (t + 0.044715 * t**3))
    v = mx.stop_gradient(u)
    return 0.5 * x * v + 0.5 * t * (u - v)


def apply_gelu_approx_finite_grad() -> bool:
    """Must run before a model is first traced: mx.compile'd callers keep the function they traced."""
    global _MLX_GELU_APPROX_FINITE_GRAD
    activations = importlib.import_module("mlx.nn.layers.activations")
    if _MLX_GELU_APPROX_FINITE_GRAD is None:
        _MLX_GELU_APPROX_FINITE_GRAD = mx.compile(_gelu_approx_finite_grad, shapeless=True)
    if nn.gelu_approx is _MLX_GELU_APPROX_FINITE_GRAD and activations.gelu_approx is _MLX_GELU_APPROX_FINITE_GRAD:
        return False
    # nn.GELU resolves the activations module's name, model code resolves nn's.
    nn.gelu_approx = activations.gelu_approx = _MLX_GELU_APPROX_FINITE_GRAD
    return True



def _get_transformer_layers(model):
    pending = collections.deque([getattr(model, "language_model", model)])
    seen = set()
    while pending:
        module = pending.popleft()
        if module is None or id(module) in seen:
            continue
        seen.add(id(module))
        for name in ("layers", "blocks"):
            layers = getattr(module, name, None)
            if isinstance(layers, (list, tuple)):
                return layers
        for name in ("decoder", "model", "transformer", "layers", "blocks"):
            pending.append(getattr(module, name, None))
    return None


def _get_vision_encoder_layers(model):
    vt = getattr(model, "vision_tower", None) or getattr(model, "vision_model", None)
    if vt is None:
        return None
    for path in (
        ("vision_model", "encoder", "layers"),  # Gemma3 SigLIP
        ("blocks",),                             # Qwen2.5-VL ViT
        ("encoder", "layers"),
        ("vision_model", "layers"),
        ("layers",),
    ):
        cur = vt
        for name in path:
            cur = getattr(cur, name, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "__len__") and len(cur) > 0:
            return cur
    return None


def _detach_integer_arrays(value):
    """mx.checkpoint makes every argument a primal, so token ids a layer embeds would be differentiated as indices."""
    if isinstance(value, list):
        return [_detach_integer_arrays(v) for v in value]
    if isinstance(value, tuple):
        detached = tuple(_detach_integer_arrays(v) for v in value)
        # Rebuilding a NamedTuple as a plain tuple would break a layer's field access.
        return type(value)(*detached) if hasattr(value, "_fields") else detached
    if isinstance(value, dict):
        return {k: _detach_integer_arrays(v) for k, v in value.items()}
    return _detach_if_index(value)


def _traced_writes(written: dict, seen: dict) -> dict:
    """Entries a layer added or replaced that a checkpoint can return: arrays or tuples / lists of them."""
    def traced(value):
        return isinstance(value, mx.array) or (
            isinstance(value, (tuple, list)) and value and all(isinstance(v, mx.array) for v in value))
    return {k: v for k, v in written.items() if seen.get(k) is not v and traced(v)}


def _shared_containers(args, kwargs):
    """Keys of the dict and list arguments a layer may write into for later layers to read."""
    return [k for k, v in (*enumerate(args), *kwargs.items()) if isinstance(v, (dict, list))]


def _argument(args, kwargs, key):
    return args[key] if isinstance(key, int) else kwargs[key]


def _entries(container):
    return dict(enumerate(container)) if isinstance(container, list) else dict(container)


def _passthrough(x):
    # Gives each returned write its own cotangent: mx.vjp skips stop_gradient outputs and seeds duplicates once.
    return mx.depends([x], [x])[0]


@mx.custom_function
def _tie_shared_kv_cotangent(x, shared_kv):
    return x, shared_kv


@_tie_shared_kv_cotangent.vjp
def _tie_shared_kv_cotangent_vjp(primals, cotangents, outputs):
    # Runs the K/V cotangent with this layer's backward; deferred, it keeps every borrower's T x T arrays alive.
    d_x, d_shared_kv = cotangents
    return mx.depends(d_x, list(d_shared_kv)), d_shared_kv


def _tie_to_hidden_state(args, shared_kv):
    if (not args or not isinstance(args[0], mx.array)
            or not isinstance(shared_kv, (tuple, list)) or not shared_kv
            or not all(isinstance(a, mx.array) for a in shared_kv)):
        return args, shared_kv
    x, shared_kv = _tie_shared_kv_cotangent(args[0], tuple(shared_kv))
    return (x, *args[1:]), shared_kv


_GC_BYPASS_DEPTH = contextvars.ContextVar("unsloth_mlx_gc_bypass_depth", default=0)


@contextlib.contextmanager
def gradient_checkpointing_bypassed():
    """Checkpointed layers out of training run their own __call__ inside this context."""
    depth = _GC_BYPASS_DEPTH.get()
    _GC_BYPASS_DEPTH.set(depth + 1)
    try:
        yield
    finally:
        _GC_BYPASS_DEPTH.set(depth)


_CHECKPOINTED_LAYERS = contextvars.ContextVar("unsloth_mlx_checkpointed_layers", default=float("inf"))


@contextlib.contextmanager
def checkpointed_layers(count):
    token = _CHECKPOINTED_LAYERS.set(count)
    try:
        yield
    finally:
        _CHECKPOINTED_LAYERS.reset(token)


def exempt_from_gradient_checkpointing(model):
    """For an inference engine sharing the layer classes, which would otherwise run the checkpoint wrapper."""
    for _, module in model.named_modules():
        module._unsloth_no_checkpoint = True
    return model


# The key dropout continues from while a VJP reruns a checkpointed layer; per context, as threads can train.
_DROPOUT_REPLAY = contextvars.ContextVar("unsloth_mlx_dropout_replay", default=None)
_bernoulli = mx.random.bernoulli


def _replayable_bernoulli(p=0.5, shape=None, key=None, **kwargs):
    """nn.Dropout draws from this; MLX has no way to set its global key back to a traced one."""
    replay = _DROPOUT_REPLAY.get()
    if key is None and replay is not None:
        replay[0], key = mx.random.split(replay[0])  # as the global key steps
    return _bernoulli(p, shape, key, **kwargs)


def _checkpoint(fn):
    """The VJP's second call of fn must draw the first call's dropout masks, or the gradient is wrong."""
    if callable(mx.random.state):  # the torch shim, whose checkpoint restores the RNG itself
        return mx.checkpoint(fn)
    replay = _DROPOUT_REPLAY.get()  # set when an outer checkpoint is repeating this one
    key, forward = mx.random.state[0] if replay is None else replay[0], True

    def call(*args, **kwargs):
        nonlocal forward
        if forward:
            forward = False
            return fn(*args, **kwargs)
        token = _DROPOUT_REPLAY.set([key])
        try:
            return fn(*args, **kwargs)
        finally:
            _DROPOUT_REPLAY.reset(token)

    return mx.checkpoint(call)


def _patch_layer_class_for_gc(layer_cls):
    if getattr(layer_cls, '_orig_call', None) is not None:
        return
    mx.random.bernoulli = _replayable_bernoulli
    layer_cls._orig_call = layer_cls.__call__
    fn = layer_cls.__call__

    def checkpointed_fn(self, *args, **kwargs):
        if (getattr(self, "_unsloth_no_checkpoint", False) or (_GC_BYPASS_DEPTH.get() and not self.training)
                or getattr(self, "_unsloth_layer_index", -1) >= _CHECKPOINTED_LAYERS.get()):
            return fn(self, *args, **kwargs)
        slot = next((a for a in args if isinstance(a, (_SharedKVSlot, _PrefixKVSlot, _PrefixStateSlot))), None)
        if slot is None and isinstance(kwargs.get("cache"), (_PrefixKVSlot, _PrefixStateSlot)):
            slot = kwargs["cache"]
        # The VJP recomputes the layer after the loss returned and cleared the padding-free scope.
        layout = _PADDING_FREE_LAYOUT.get()
        if slot is None:
            if "shared_kv" in kwargs:
                args, kwargs["shared_kv"] = _tie_to_hidden_state(
                    args, kwargs["shared_kv"])
            # Layers can write into a dict or list later layers read; checkpoint copies arguments, so return the writes.
            shared = _shared_containers(args, kwargs)
            # Holding those containers in the closure would form a cycle through the MLX graph that Python's gc cannot see.
            outer = (tuple(None if i in shared else a for i, a in enumerate(args)),
                     {k: None if k in shared else v for k, v in kwargs.items()})
            wrote = False

            def inner_fn(params, *args, **kwargs):
                nonlocal wrote
                self.update(params)
                _carry_window_masks(outer, (args, kwargs))
                args = tuple(_detach_integer_arrays(a) for a in args)
                kwargs = {k: _detach_integer_arrays(v) for k, v in kwargs.items()}
                containers = [_argument(args, kwargs, key) for key in shared]
                before = [_entries(c) for c in containers]
                with _padding_free_scope(layout):
                    out = fn(self, *args, **kwargs)
                writes = [mlx.utils.tree_map(_passthrough, _traced_writes(_entries(c), seen))
                          for c, seen in zip(containers, before)]
                wrote = any(writes)
                # Writes go first: mx.checkpoint misaligns cotangents after an output with no gradient (an index).
                return (writes, out) if wrote else out
            out = _checkpoint(inner_fn)(
                self.trainable_parameters(), *args, **kwargs)
            if not wrote:
                return out
            writes, out = out
            for key, written in zip(shared, writes):
                target = _argument(args, kwargs, key)
                if isinstance(target, dict):
                    target.update(written)
                else:
                    for k in sorted(written):
                        target[k:k + 1] = [written[k]]
            return out

        # Shared K/V must be a traced argument and result; reading it off the slot makes the VJP drop the gradient.
        outer = (args, kwargs)

        def inner_fn(params, borrowed, *args, **kwargs):
            self.update(params)
            slot.install(borrowed)
            _carry_window_masks(outer, (args, kwargs))
            args = tuple(_detach_integer_arrays(a) for a in args)
            kwargs = {k: _detach_integer_arrays(v) for k, v in kwargs.items()}
            with _padding_free_scope(layout):
                out = fn(self, *args, **kwargs)
            # mx.vjp seeds a repeated output with its first cotangent only: K/V also in out (Gemma 4's) cross once.
            leaves = {id(leaf): index for index, (_, leaf) in enumerate(mlx.utils.tree_flatten(out))}
            repeated[:] = [leaves.get(id(state)) for state in slot.recorded()]
            return out, tuple(None if index is not None else state for state, index in zip(slot.recorded(), repeated))

        repeated = []
        args, borrowed = _tie_to_hidden_state(args, slot.borrow())
        out, recorded = _checkpoint(inner_fn)(
            self.trainable_parameters(), borrowed, *args, **kwargs)
        leaves = [leaf for _, leaf in mlx.utils.tree_flatten(out)]
        slot.install(tuple(state if index is None else leaves[index] for state, index in zip(recorded, repeated)))
        return out

    layer_cls.__call__ = checkpointed_fn


def _unpatch_layer_class_gc(layer_cls):
    orig = getattr(layer_cls, '_orig_call', None)
    if orig is not None:
        layer_cls.__call__ = orig
        del layer_cls._orig_call


def apply_gradient_checkpointing(model):
    """Patches the class of the language and vision layers to run under mx.checkpoint."""
    lm_layers = _get_transformer_layers(model)
    if lm_layers is not None and len(lm_layers) > 0:
        _patch_layer_class_for_gc(type(lm_layers[0]))
        for index, layer in enumerate(lm_layers):
            layer._unsloth_layer_index = index

    vt_layers = _get_vision_encoder_layers(model)
    if vt_layers is not None and len(vt_layers) > 0:
        _patch_layer_class_for_gc(type(vt_layers[0]))


def gradient_checkpointing_applied(model):
    layers = _get_transformer_layers(model)
    return bool(layers) and getattr(type(layers[0]), "_orig_call", None) is not None


def remove_gradient_checkpointing(model):
    lm_layers = _get_transformer_layers(model)
    if lm_layers is not None and len(lm_layers) > 0:
        _unpatch_layer_class_gc(type(lm_layers[0]))
    vt_layers = _get_vision_encoder_layers(model)
    if vt_layers is not None and len(vt_layers) > 0:
        _unpatch_layer_class_gc(type(vt_layers[0]))


@contextlib.contextmanager
def decoder_training(model, gradient_checkpointing=True):
    from unsloth_zoo.gated_delta_vjp import patch_gated_delta, patch_gated_delta_vlm, patch_gated_delta_vlm_shared
    from .compile import model_has_gated_delta_layers, model_has_qwen35_attention_layers
    from .loader import _disable_fused_input_projections, _disable_fused_mrope, _fix_qwen35_attention_cache

    unfused = {"fused_apply": [], "fuse_in": []}
    acquire_mlx_training_patches()
    try:
        if gradient_checkpointing:
            apply_gradient_checkpointing(model)
        if model_has_gated_delta_layers(model):
            # mlx-vlm's copies first, or patch_gated_delta's sweep warns about them.
            patch_gated_delta_vlm()
            patch_gated_delta_vlm_shared()
            patch_gated_delta()
        if model_has_qwen35_attention_layers(model):
            _fix_qwen35_attention_cache(model)
            unfused["fused_apply"] = _disable_fused_mrope(model)
        unfused["fuse_in"] = _disable_fused_input_projections(model)
        yield
    finally:
        for flag, modules in unfused.items():
            for module in modules:
                setattr(module, flag, True)
        if gradient_checkpointing:
            remove_gradient_checkpointing(model)
        release_mlx_training_patches()


_TRAINABLE = "trainable.safetensors"


def save_trainable(model, folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(Path(folder) / _TRAINABLE), dict(mlx.utils.tree_flatten(model.trainable_parameters())))


def load_trainable(model, folder):
    model.update(mlx.utils.tree_unflatten(list(mx.load(str(Path(folder) / _TRAINABLE)).items())))
    mx.eval(model.parameters())


@functools.lru_cache(maxsize=None)
def _add_lora():
    return mx.compile(lambda y, z, scale: y + (scale * z).astype(y.dtype), shapeless=True)


# One threadgroup per row: its threads sum x @ A, then each writes its share of scale * (z @ B). It does not read the
# layer's output, so Metal runs it beside the layer; _add_lora then adds the two.
_LORA_SOURCE = """
    uint t = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
    device const T* values = x + row * D;
    float z[R];
    for (uint k = 0; k < R; k++) z[k] = 0;
    for (uint d = t; d < D; d += THREADS) {
        float v = float(values[d]);
        for (uint k = 0; k < R; k++) z[k] = fma(v, a[d * R + k], z[k]);
    }
    threadgroup float sums[32 * R];
    for (uint k = 0; k < R; k++) sums[simdgroup_index_in_threadgroup * R + k] = simd_sum(z[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < R; k++) {
        z[k] = 0;
        for (uint g = 0; g < simdgroups_per_threadgroup; g++) z[k] += sums[g * R + k];
    }
    for (uint n = t; n < N; n += THREADS) {
        float delta = 0;
        for (uint k = 0; k < R; k++) delta = fma(z[k], b[k * N + n], delta);
        out[row * N + n] = scale[0] * delta;
    }
"""
_LORA_THREADS, _LORA_ROWS, _LORA_MAX_RANK = 256, range(2, 65), 64  # mx.matmul is as fast on a single row
_LORA_DRAFTING = [0]  # open contexts that draft tokens: a nested one also stops the launches of the context around it


@functools.lru_cache(maxsize=None)
def _lora_kernel():
    return mx.fast.metal_kernel(name="unsloth_lora_beside", input_names=["x", "a", "b", "scale"],
                                output_names=["out"], source=_LORA_SOURCE)


def _lora_launch(x, y, a, b, scale):
    (width, rank), outputs = a.shape, y.shape[-1]
    delta = _lora_kernel()(
        inputs=[x, a, b, mx.array([scale], mx.float32)],
        template=[("T", x.dtype), ("D", width), ("N", outputs), ("R", rank), ("THREADS", _LORA_THREADS)],
        grid=(_LORA_THREADS, x.size // width, 1), threadgroup=(_LORA_THREADS, 1, 1),
        output_shapes=[y.shape], output_dtypes=[mx.float32])[0]
    return _add_lora()(y, delta, 1.0)


@functools.lru_cache(maxsize=None)
def _lora_launch_works(dtype, rank):
    if not mx.metal.is_available() or mx.default_device().type != mx.gpu:
        return False
    x, y, a, b = (mx.random.normal(shape, key=mx.random.key(i))
                  for i, shape in enumerate(((3, 1, 320), (3, 1, 352), (320, rank), (rank, 352))))
    x, y = x.astype(dtype), y.astype(dtype)
    try:
        want = y.astype(mx.float32) + 0.01 * ((x.astype(mx.float32) @ a) @ b)
        off = mx.abs(_lora_launch(x, y, a, b, 0.01).astype(mx.float32) - want).max() / mx.abs(want).max()
        return off.item() < 0.01
    except Exception:
        return False


def _is_stock_lora_call(call):
    return (call.__module__, call.__qualname__) == ("mlx_lm.tuner.lora", "LoRALinear.__call__")


_LORA_CALLS = []


@contextlib.contextmanager
def _lora_call(ours, stock):
    """Contexts can exit out of order, so each removes only its own call and restores the newest left."""
    from mlx_lm.tuner.lora import LoRALinear
    ours._unsloth_stock_lora_call = stock
    _LORA_CALLS.append(ours)
    LoRALinear.__call__ = ours
    try:
        yield
    finally:
        _LORA_CALLS.remove(ours)
        if hasattr(LoRALinear.__call__, "_unsloth_stock_lora_call"):
            LoRALinear.__call__ = _LORA_CALLS[-1] if _LORA_CALLS else stock


@contextlib.contextmanager
def whole_lora_sums():
    """In training, fold a 16-bit layer's LoRA into its matmul (mlx-lm's rounding drops small LoRAs); quantized would need float32, costing over 4% of a step."""
    from mlx_lm.tuner.lora import LoRALinear
    outside = LoRALinear.__call__
    stock = getattr(outside, "_unsloth_stock_lora_call", outside)
    if os.environ.get("UNSLOTH_MLX_WHOLE_LORA", "1") == "0" or not _is_stock_lora_call(stock):
        yield
        return

    def whole(self, x):
        linear = self.linear
        if type(linear) is not nn.Linear or x.dtype not in (mx.bfloat16, mx.float16) or linear.weight.dtype != x.dtype:
            return stock(self, x)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        y = mx.addmm((self.scale * z).astype(x.dtype), x, linear.weight.T)
        return y + linear.bias if "bias" in linear else y

    with _lora_call(whole, stock):
        yield


@contextlib.contextmanager
def lean_lora_calls(call=None):
    """Run mlx-lm's LoRALinear with fewer Metal launches: each one waits for the one before, and on a few rows those
    waits take longer than the arithmetic. One-token steps of 2 to 64 rows run the adapter in one launch beside the layer
    (`_LORA_SOURCE`), which rounds differently from mx.matmul but not worse; UNSLOTH_MLX_LORA_KERNEL=0 turns that off. Elsewhere, and where
    `call` drafts tokens and needs every block width to agree, the bits are mlx-lm's own: the scale, cast and sum fuse
    into one, and projections that share an input (q / k / v, gate / up) share its cast to float32. Layers in training,
    which draw dropout, run mlx-lm's own call. UNSLOTH_MLX_LEAN_LORA=0 turns all of this off. The caller holds the
    generation lock."""
    from mlx_lm.tuner.lora import LoRALinear
    outside = LoRALinear.__call__
    stock = getattr(outside, "_unsloth_stock_lora_call", outside)
    install = (os.environ.get("UNSLOTH_MLX_LEAN_LORA", "1") != "0" and _is_stock_lora_call(stock)
               and getattr(outside, "__name__", None) != "lean")
    add, last = _add_lora() if install else None, [None, None]
    single = install and os.environ.get("UNSLOTH_MLX_LORA_KERNEL", "1") != "0" and mx.default_device().type == mx.gpu
    drafts = "speculative" in ((call,) if isinstance(call, str) else call or ())

    def lean(self, x):
        if self.training:
            return (outside if outside in _LORA_CALLS else stock)(self, x)
        # A 16-bit adapter (kept as saved) may promote with x to float32, so casting x to its dtype would round.
        if self.lora_a.dtype != mx.float32 or x.dtype == mx.float32:
            return stock(self, x)
        y = self.linear(x)
        if (single and not _LORA_DRAFTING[0] and x.ndim == 3 and x.shape[1] == 1 and x.shape[0] in _LORA_ROWS and y.dtype == x.dtype
                and self.lora_b.dtype == mx.float32 and self.lora_a.shape[1] <= _LORA_MAX_RANK
                and _lora_launch_works(x.dtype, self.lora_a.shape[1])):
            return _lora_launch(x, y, self.lora_a, self.lora_b, self.scale)
        if last[0] is not x:
            last[:] = x, x.astype(mx.float32)
        z = (last[1] @ self.lora_a) @ self.lora_b
        return add(y, z, self.scale) if y.dtype == x.dtype else y + (self.scale * z).astype(x.dtype)

    _LORA_DRAFTING[0] += drafts
    try:
        with _lora_call(lean, stock) if install else contextlib.nullcontext():
            yield
    finally:
        _LORA_DRAFTING[0] -= drafts
        last[:] = None, None


# Families mixing tokens only in a _PADDING_FREE_MIXERS child, with no position-dependent backbone input.
_PADDING_FREE_MODEL_TYPES = frozenset((
    "llama", "mistral", "qwen2", "qwen3", "qwen3_moe", "gemma3_text", "qwen3_next"))
# mlx-vlm families whose embedder output is per token, besides positions and masks that only the mixers read.
_PADDING_FREE_VLM_MODEL_TYPES = frozenset(("qwen3_5", "qwen3_5_moe", "gemma4"))
_PADDING_FREE_MIXERS = ("self_attn", "linear_attn")


def _padding_free_mask(mask, layout):
    if not isinstance(mask, mx.array):
        return mask
    # Masks built at the flat length come out span-sized (_wrap_create_causal_mask).
    if mask.shape[-2:] != (layout.span, layout.span):
        raise NotImplementedError(
            f"Unsloth MLX: padding-free cannot map a {mask.shape} attention mask onto {layout.span}-token rows.")
    window = _registered_window(mask)
    return "causal" if window is not None and layout.span <= window else mask


def _is_padding_free_mixer_arg(value):
    """Masks, positions, offsets and borrowed K/V already sit in the per-row layout; a cache would not."""
    if isinstance(value, (tuple, list)):
        return all(isinstance(v, mx.array) for v in value)
    return value is None or isinstance(value, (str, int, mx.array))


def _padding_free_mixer_forward(original, module, x, layout, args, kwargs):
    if not all(_is_padding_free_mixer_arg(v) for v in (*args, *kwargs.values())):
        raise NotImplementedError("Unsloth MLX: padding-free token mixers run without a cache.")
    num_rows, span = layout.num_rows, layout.span
    if args:
        args = (_padding_free_mask(args[0], layout), *args[1:])
    if "mask" in kwargs:
        kwargs = {**kwargs, "mask": _padding_free_mask(kwargs["mask"], layout)}
    # Right padding: pad slots follow every real token of their row, so causal mixers never read them.
    padded = mx.zeros((num_rows * span, x.shape[-1]), dtype=x.dtype).at[layout.slots].add(x[0])
    out = original(module, padded.reshape(num_rows, span, -1), *args, **kwargs)
    head = out[0] if isinstance(out, tuple) else out
    if not isinstance(head, mx.array):
        raise NotImplementedError(
            f"Unsloth MLX: padding-free cannot map {type(module).__name__}'s {type(head).__name__} output.")
    head = mx.take(head.reshape(num_rows * span, -1), layout.slots, axis=0)[None]
    # Gemma 4 hands its K/V to later layers' mixers, which read them in the same per-row layout.
    return (head, *out[1:]) if isinstance(out, tuple) else head


def _patch_padding_free_mixer(mixer_cls):
    if "_unsloth_padding_free_call" in vars(mixer_cls):
        return False
    original = mixer_cls.__call__

    @wraps(original)
    def padding_free_call(self, x, *args, **kwargs):
        layout = _PADDING_FREE_LAYOUT.get()
        if layout is None or getattr(x, "ndim", 0) != 3 or x.shape[:2] != (1, layout.total):
            return original(self, x, *args, **kwargs)
        return _padding_free_mixer_forward(original, self, x, layout, args, kwargs)

    padding_free_call._unsloth_padding_free = True
    mixer_cls._unsloth_padding_free_call = original
    mixer_cls.__call__ = padding_free_call
    return True


def padding_free_mixer_classes(model):
    """(token-mixer classes, None) for a model padding-free supports, else (None, the reason it does not)."""
    config = getattr(model, "_config", None) or getattr(model, "config", None)
    model_type = _config_get(config, "model_type") if config is not None else None
    model_type = model_type or getattr(model, "model_type", None)
    layers = _get_transformer_layers(model)
    vlm = _is_vlm_model(model)
    if model_type not in (_PADDING_FREE_VLM_MODEL_TYPES if vlm else _PADDING_FREE_MODEL_TYPES) or not layers:
        return None, (
            f"model_type={model_type!r} is not supported; supported text families: "
            f"{', '.join(sorted(_PADDING_FREE_MODEL_TYPES))}; vision families: "
            f"{', '.join(sorted(_PADDING_FREE_VLM_MODEL_TYPES))}")
    if vlm and _shared_kv_slot_count(model):
        # Cache slots would carry K/V across the flat and padded layouts.
        return None, "it needs an mlx-vlm that threads Gemma 4 shared K/V itself (0.5.0+)"
    mixer_classes = []
    for layer in layers:
        mixers = [getattr(layer, name) for name in _PADDING_FREE_MIXERS
                  if isinstance(getattr(layer, name, None), nn.Module)]
        if len(mixers) != 1:
            return None, f"it cannot find the token mixer of {type(layer).__name__}"
        if type(mixers[0]) not in mixer_classes:
            mixer_classes.append(type(mixers[0]))
    return mixer_classes, None


def install_padding_free(model):
    """Returns classes for remove_padding_free; patches are process-global, so concurrent runs are unsafe."""
    mixer_classes, reason = padding_free_mixer_classes(model)
    if reason is not None:
        raise NotImplementedError(f"Unsloth MLX: padding_free=True: {reason}.")
    return [cls for cls in mixer_classes if _patch_padding_free_mixer(cls)]


def remove_padding_free(mixer_classes):
    for cls in mixer_classes:
        original = vars(cls).get("_unsloth_padding_free_call")
        if original is not None and getattr(vars(cls).get("__call__"), "_unsloth_padding_free", False):
            cls.__call__ = original
            del cls._unsloth_padding_free_call


def make_padding_free_loss_fn(loss_fn):
    """Text batches may end with (slots, row_mask); VLM dicts carry slots over their attention_mask's rows."""
    def padding_free_loss_fn(model, *args, **kwargs):
        if args and isinstance(args[-1], (tuple, list)):
            *args, layout = args
            with _padding_free_scope(_padding_free_layout(*layout)):
                return loss_fn(model, *args, **kwargs)
        if args and isinstance(args[0], dict) and "_unsloth_padding_free_slots" in args[0]:
            batch = args[0]
            with _padding_free_scope(_padding_free_layout(batch["_unsloth_padding_free_slots"], batch["attention_mask"])):
                return loss_fn(model, *args, **kwargs)
        return loss_fn(model, *args, **kwargs)

    padding_free_loss_fn.__dict__.update(vars(loss_fn))
    compiled = getattr(loss_fn, "_unsloth_compiled_loss_fn", None)
    if compiled is not None:
        padding_free_loss_fn._unsloth_compiled_loss_fn = make_padding_free_loss_fn(compiled)
    return padding_free_loss_fn


def _get_text_model(model):
    if hasattr(model, "language_model"):
        return model.language_model
    return model


def _get_text_backbone(model):
    tm = _get_text_model(model)
    backbone = getattr(tm, "model", None)
    if backbone is None and getattr(tm, "lm_head", None) is not None:
        # The Mamba lineage (Nemotron-H) names its stack `backbone`.
        backbone = getattr(tm, "backbone", None)
        if not callable(backbone):
            return None
    # An MLX module with no forward (Molmo3's core) only holds the stack; its owner's full forward runs it.
    if isinstance(backbone, nn.Module) and not callable(backbone) and not _has_hidden_stack(backbone):
        return None
    return backbone


def _get_encoder_decoder_backbone(model):
    tm = _get_text_model(model)
    backbone = getattr(model, "model", None)
    if (getattr(tm, "_parent", None) is model
            and callable(getattr(backbone, "encoder", None))
            and getattr(backbone, "decoder", None) is getattr(tm, "model", None)):
        return backbone
    return None


def _get_output_transform_owner(model):
    # A non-owning decoder view omits the parent's post-projection transforms.
    if _get_encoder_decoder_backbone(model) is not None:
        return model
    return _get_text_model(model)


def _validate_output_token_mask(model):
    tm = _get_text_model(model)
    ids = getattr(tm, "_dummy_tokenizer_ids", None)
    if ids is None or getattr(ids, "size", 0) == 0:
        return
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(type(tm).__call__)))
    except (OSError, TypeError, SyntaxError):
        return
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                and _self_attr_chain(node.slice) == "_dummy_tokenizer_ids"):
            # This scatter's VJP can fault on Metal even when forward succeeds.
            raise ValueError(
                "Unsloth: unsafe output token mask: vocabulary token IDs index "
                "the batch axis of [batch, sequence, vocabulary] logits. "
                "Training is disabled to prevent a Metal address fault; the "
                "backend must mask the final (vocabulary) axis instead."
            )


def _has_hidden_stack(obj):
    if obj is None:
        return False
    return (
        hasattr(obj, "embed_tokens")
        and hasattr(obj, "layers")
        and hasattr(obj, "norm")
    )


def _build_gemma_image_attention_mask(token_type_ids, attention_mask=None,
                                      window_size=None):
    seq_len = token_type_ids.shape[1]
    q_idx = mx.arange(seq_len)[:, None]
    kv_idx = mx.arange(seq_len)[None, :]
    causal = q_idx >= kv_idx
    if window_size is not None:
        causal = mx.logical_and(causal, q_idx < kv_idx + int(window_size))

    is_image = token_type_ids == 1
    previous_image = mx.concatenate(
        [mx.zeros_like(is_image[:, :1]), is_image[:, :-1]],
        axis=1,
    )
    new_image_start = mx.logical_and(is_image, mx.logical_not(previous_image))
    group_ids = mx.cumsum(new_image_start.astype(mx.int32), axis=1) - 1
    group_ids = mx.where(is_image, group_ids, -1)
    same_image_group = mx.logical_and(
        group_ids[:, :, None] == group_ids[:, None, :],
        group_ids[:, :, None] >= 0,
    )

    mask = mx.logical_or(causal[None, :, :], same_image_group)
    if attention_mask is not None:
        valid = attention_mask.astype(mx.bool_)
        mask = mx.logical_and(mask, valid[:, :, None])
        mask = mx.logical_and(mask, valid[:, None, :])
    return mx.expand_dims(mask, axis=1)


# These read the padding mask or a stored _full_attn_mask; elsewhere a supplied mask replaces causality.
_VLM_FAMILIES_KEEPING_FORWARDED_MASK = frozenset({
    "gemma3", "paligemma",
    "llava_qwen2", "fastvlm",                    # FastVLM answers to both
    "falcon_ocr", "falcon_perception", "falcon-perception",
})


def _keeps_forwarded_mask(model):
    model_type = _config_get(getattr(model, "config", None), "model_type")
    # mlx-vlm lower-cases model_type to resolve the module but keeps the config's own spelling.
    return str(model_type).lower() in _VLM_FAMILIES_KEEPING_FORWARDED_MASK


class _SharedKVSlot:
    """Lets KV-shared layers borrow K/V in training; checkpointing needs K/V as arguments, not attribute reads."""

    __slots__ = ("keys", "values")

    def __init__(self):
        self.keys = None
        self.values = None

    @property
    def offset(self):
        return 0

    @property
    def state(self):
        return self.keys, self.values

    def update_and_fetch(self, keys, values):
        self.keys, self.values = keys, values
        return keys, values

    def borrow(self):
        return None if self.keys is None else (self.keys, self.values)

    def install(self, borrowed):
        if borrowed is not None:
            self.keys, self.values = borrowed

    def recorded(self):
        return self.keys, self.values


# RoPEs that rotate by position alone; a name cannot vouch for custom classes, so callers gate on model type.
_POSITION_ONLY_ROPES = frozenset((
    "RoPE", "EagerRoPE", "Llama3RoPE", "YarnRoPE", "ProportionalRoPE", "MRoPERotaryEmbedding", "Qwen3_5RotaryEmbedding",
))


def _length_dependent_ropes(backbone):
    names = {type(module).__name__ for _, module in backbone.named_modules()}
    return sorted(name for name in names if ("RoPE" in name or "Rotary" in name) and name not in _POSITION_ONLY_ROPES)


def _repeat_prefix(prefix, repeats, interleaved=False):
    return mx.repeat(prefix, repeats, axis=0) if interleaved else mx.concatenate([prefix] * repeats)


class _PrefixKVSlot:
    """Records a prompt's post-RoPE K/V, or prepends recorded K/V to each row at offset = prompt length."""

    __slots__ = ("keys", "values", "offset", "repeats", "recording", "interleaved")
    borrow, install, recorded = _SharedKVSlot.borrow, _SharedKVSlot.install, _SharedKVSlot.recorded

    def __init__(self, prefix=None, repeats=1, interleaved=False):
        self.keys, self.values = (None, None) if prefix is None else prefix
        self.offset = 0 if prefix is None else prefix[0].shape[-2]
        self.repeats, self.recording, self.interleaved = repeats, prefix is None, interleaved

    def update_and_fetch(self, keys, values):
        if self.recording:
            self.keys, self.values = keys, values
            return keys, values
        return tuple(
            mx.concatenate([_repeat_prefix(prefix, self.repeats, self.interleaved), own], axis=-2)
            for prefix, own in ((self.keys, keys), (self.values, values))
        )

    def make_mask(self, N, return_array=False, window_size=None):
        if window_size is None and not return_array:
            return "causal" if N > 1 else None
        queries, keys = mx.arange(self.offset, self.offset + N)[:, None], mx.arange(self.offset + N)[None]
        mask = queries >= keys
        return mask if window_size is None else mask & (queries < keys + window_size)


class _PrefixStateSlot:
    """_PrefixKVSlot for linear-attention layers; it has no __slots__ since mlx-vlm tags caches with metadata."""

    lengths = None

    def __init__(self, prefix=None, repeats=1, interleaved=False):
        self.cache = [None, None] if prefix is None else list(prefix)
        self.repeats, self.recording, self.interleaved = repeats, prefix is None, interleaved

    def borrow(self):
        return None if self.cache[0] is None else tuple(self.cache)

    def install(self, borrowed):
        # A checkpoint recompute must not start the prompt's recording pass from the state it recorded.
        self.cache = [None, None] if borrowed is None else list(borrowed)

    def recorded(self):
        return tuple(self.cache)

    def __getitem__(self, index):
        state = self.cache[index]
        return state if self.recording or state is None else _repeat_prefix(state, self.repeats, self.interleaved)

    def update_window(self, index, source, width, *, lengths=None):
        if self.recording:
            self.cache[index] = source[:, source.shape[1] - width:]

    def update_recurrent(self, index, length, update):
        output, state = update(self[index], None)[:2]
        if self.recording:
            self.cache[index] = state
        return output, state


def _prefix_cache(backbone, recorded=None, repeats=1, interleaved=False):
    """Recording slots, or slots extending `recorded`; None where gemma4 reads another layer's K/V."""
    if recorded is not None:
        return [None if slot is None else type(slot)(slot.recorded(), repeats, interleaved) for slot in recorded]
    sources = getattr(backbone, "previous_kvs", None) or range(len(backbone.layers))
    return [
        None if source != index else _PrefixStateSlot() if getattr(layer, "is_linear", False) else _PrefixKVSlot()
        for index, (layer, source) in enumerate(zip(backbone.layers, sources))
    ]


# These scale token embeddings only on the ids path; gemma3 is absent as _run_hidden_stack compensates.
_VLM_EMBED_SCALE_FAMILIES = frozenset({"gemma3n_text"})


def _vlm_embed_scale(model):
    config = getattr(getattr(_get_text_model(model), "model", None), "config", None)
    if _config_get(config, "model_type") not in _VLM_EMBED_SCALE_FAMILIES:
        return None
    hidden_size = _config_get(config, "hidden_size")
    return float(hidden_size) ** 0.5 if hidden_size else None


def _apply_vlm_embed_scale(model, input_ids, merged_embeds):
    """Finds unscaled positions by difference, not id: an id mask would rescale gemma3n's closing audio delimiter."""
    scale = _vlm_embed_scale(model)
    if scale is None or input_ids is None:
        return merged_embeds
    backbone = getattr(_get_text_model(model), "model", None)
    embed_tokens = getattr(backbone, "embed_tokens", None)
    if embed_tokens is None:
        return merged_embeds
    raw = embed_tokens(input_ids).astype(merged_embeds.dtype)
    untouched = mx.all(merged_embeds == raw, axis=-1, keepdims=True)
    # Scale in the embedding dtype like the ids path; an fp32 product rounded to bf16 gives different values.
    return mx.where(untouched, merged_embeds * scale, merged_embeds)


# Families whose MLX stack scales embeddings by sqrt(hidden_size) after the module, exposing no attribute.
_MLX_SQRT_EMBED_SCALE_FAMILIES = frozenset({
    "gemma", "gemma2", "gemma3", "gemma3n",
})
# Fallback when transformers lacks the family; minicpm3 is absent: its reference scales outside the embedding.
_SCALED_INSIDE_WHEN_UNASKABLE = frozenset({
    "gemma3", "gemma3n", "gemma4", "gemma4_unified",
})


def _model_type_base(model_type):
    return str(model_type or "").removesuffix("_text")


@lru_cache(maxsize=None)
def _transformers_scales_inside_embedding(model_type):
    """None if undeterminable; reads transformers via its loader, never imports it (no torch on macOS arm64)."""
    base = _model_type_base(model_type)
    if not base:
        return None
    try:
        spec = importlib.util.find_spec(f"transformers.models.{base}.modeling_{base}")
    except Exception:
        return None
    if spec is None or spec.loader is None:
        return None
    marker = "ScaledWordEmbedding"
    try:
        source = spec.loader.get_source(spec.name)
    except Exception:
        source = None
    if source is not None:
        return marker in source
    try:
        code = spec.loader.get_code(spec.name)
    except Exception:
        code = None
    if code is None:
        return None
    # A module-level class binds its name, so the flat scan is enough.
    return any(marker in name for name in code.co_names)


def _neftune_embed_scale(model):
    """The multiply MLX applies after the embedding module, by which NEFTune noise is divided, or None."""
    text_model = _get_text_model(model)
    backbone = getattr(text_model, "model", None)
    # mlx-lm keeps this on `args`, mlx-vlm on `config`, at either level.
    holders = (backbone, text_model, getattr(backbone, "args", None),
               getattr(backbone, "config", None), getattr(text_model, "args", None),
               getattr(text_model, "config", None))

    def _first(key):
        for holder in holders:
            value = None if holder is None else _config_get(holder, key)
            if value is not None:
                return value
        return None

    def _usable(value):
        """Positive float or None. Truthiness is not enough: 0-d arrays convert, but multi-element arrays and strings do
        not, and a non-positive scale flips or blows up the noise; unusable counts as absent so the next candidate is
        tried."""
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number) or number <= 0.0:
            return None
        return number

    model_type = str(_first("model_type") or "")
    base = _model_type_base(model_type)
    scale = _usable(getattr(backbone, "embed_scale", None))  # gemma4, gemma4_unified
    if scale is None:
        scale = _usable(_first("scale_emb"))                 # a config value, not a sqrt
    if scale is None and base in _MLX_SQRT_EMBED_SCALE_FAMILIES:
        hidden_size = _usable(_first("hidden_size"))
        scale = hidden_size ** 0.5 if hidden_size else None
    if scale is None:
        return None
    inside = _transformers_scales_inside_embedding(model_type)
    if inside is None:
        inside = base in _SCALED_INSIDE_WHEN_UNASKABLE
    return scale if inside else None


def _vlm_compares_embedding_values(model):
    """True when the forward finds merged positions by comparing embedding values, which per-call noise invalidates;
    also matches the normalized model type, since _vlm_embed_scale would miss a bare family name; refusing errs safe."""
    if _vlm_embed_scale(model) is not None:
        return True
    config = getattr(getattr(_get_text_model(model), "model", None), "config", None)
    base = _model_type_base(_config_get(config, "model_type"))
    if not base:
        return False
    return any(base == _model_type_base(family)
               for family in _VLM_EMBED_SCALE_FAMILIES)


def _identify_vlm_embedding_module(model):
    """Identifies the embedding by observed output shapes: an untied lm_head shares the weight shape."""
    calls, stack, swapped, recorders = [], [], [], {}
    def _recorder(base):
        cls = recorders.get(base)
        if cls is None:
            class _Probe(base):
                def __call__(self, *args, **kwargs):
                    stack.append(id(self))
                    enclosing = frozenset(stack[:-1])
                    try:
                        out = base.__call__(self, *args, **kwargs)
                    finally:
                        stack.pop()
                    calls.append((self, getattr(out, "shape", None), enclosing))
                    return out
            # The save-window DoRA check reads the class name.
            _Probe.__name__ = base.__name__
            _Probe.__qualname__ = getattr(base, "__qualname__", base.__name__)
            cls = recorders[base] = _Probe
        return cls

    try:
        seen = set()
        for _, module in model.named_modules():
            # One module can appear under several names; wrapping it twice would leave a recorder installed.
            if id(module) in seen:
                continue
            seen.add(id(module))
            base = type(module)
            try:
                module.__class__ = _recorder(base)
            except TypeError:
                continue
            swapped.append((module, base))
        ids = mx.array([[0, 1, 2]], dtype=mx.int32)
        try:
            embed_result = model.get_input_embeddings(ids, None)
        except TypeError:
            embed_result = model.get_input_embeddings(ids)
        merged, _ = _unpack_embed_result(embed_result, model, input_ids=ids)
    except Exception:
        return None
    finally:
        for module, base in swapped:
            module.__class__ = base

    shape = getattr(merged, "shape", None)
    if shape is None:
        return None
    matching = [(m, enclosing) for m, s, enclosing in calls if s == shape]
    matching_ids = {id(m) for m, _ in matching}
    outermost = {id(m): m for m, enclosing in matching
                 if not (enclosing & matching_ids)}
    if len(outermost) != 1:
        return None
    return next(iter(outermost.values()))


def _probe_vlm_embedding_module(model):
    """Leaves training mode alone, as flipping it requantizes quantized-activation weights; restores the RNG key."""
    # Never rebind mx.random.state: it shadows mx.compile's sentinel, freezing NEFTune into a fixed offset.
    rng_key = _mlx_rng_key()
    try:
        return _identify_vlm_embedding_module(model)
    except Exception:
        return None
    finally:
        _restore_mlx_rng_key(rng_key)


def _shared_kv_slot_count(model):
    """0 without K/V sharing; first_kv_shared_layer_idx is no test, as it is positive even with zero sharing."""
    backbone = getattr(_get_text_model(model), "model", None)
    if backbone is None:
        return 0
    config = getattr(backbone, "config", None)
    if not (_config_get(config, "num_kv_shared_layers") or 0):
        return 0
    # mlx-vlm 0.5.0+ threads shared K/V itself; passing our shorter slot list would drop the shared tail.
    from .loader import _gemma4_has_native_shared_kv
    if _gemma4_has_native_shared_kv(backbone):
        return 0
    return getattr(backbone, "first_kv_shared_layer_idx", 0) or 0


def _build_shared_kv_caches(model):
    slots = _shared_kv_slot_count(model)
    return [_SharedKVSlot() for _ in range(slots)] if slots else None


def _run_hidden_stack(stack, inputs, inputs_embeds=None, **kwargs):
    from mlx_vlm.models.base import create_attention_mask

    config = getattr(stack, "config", None)
    if inputs_embeds is None:
        h = stack.embed_tokens(inputs)
    else:
        h = inputs_embeds
    if inputs_embeds is not None and _config_get(config, "model_type") == "gemma3_text":
        h *= mx.array(_config_get(config, "hidden_size")**0.5, mx.bfloat16).astype(h.dtype)

    cache = kwargs.get("cache")
    if cache is None:
        cache = [None] * len(stack.layers)
    mask = kwargs.get("mask")
    if mask is None:
        mask = kwargs.get("attention_mask_4d")
    # No fallback to the 2-D attention_mask: layers use the mask verbatim, so it would replace causality.
    token_type_ids = kwargs.get("token_type_ids")
    token_type_mask = None
    if token_type_ids is not None:
        attention_mask = kwargs.get("attention_mask")
        token_type_mask = _build_gemma_image_attention_mask(
            token_type_ids,
            attention_mask=attention_mask,
        )
    if mask is None and token_type_mask is None:
        mask = create_attention_mask(h, cache)

    # Fall back to config when the stack lacks these, else windowed layers would all go global.
    sliding_window_pattern = getattr(stack, "sliding_window_pattern", None)
    if sliding_window_pattern is None:
        sliding_window_pattern = _config_get(config, "sliding_window_pattern")
    window_size = getattr(stack, "window_size", None)
    if window_size is None:
        window_size = _config_get(config, "sliding_window")
    sliding_token_type_mask = None
    if token_type_ids is not None and sliding_window_pattern and window_size:
        sliding_token_type_mask = _build_gemma_image_attention_mask(
            token_type_ids,
            attention_mask=kwargs.get("attention_mask"),
            window_size=window_size,
        )

    for i, (layer, c) in enumerate(zip(stack.layers, cache)):
        local_mask = mask
        if token_type_mask is not None:
            is_global = not sliding_window_pattern or (
                i % sliding_window_pattern == sliding_window_pattern - 1
            )
            local_mask = token_type_mask if is_global else sliding_token_type_mask
        h = layer(h, local_mask, c)
    return stack.norm(h)


def _has_direct_hidden_stack(model):
    tm = _get_text_model(model)
    return not hasattr(tm, "model") and _has_hidden_stack(tm)


def _forward_text_hidden_states(model, inputs, inputs_embeds=None, **kwargs):
    composite = _get_encoder_decoder_backbone(model)
    if composite is not None:
        hidden, _ = composite(inputs, **_filter_backbone_kwargs(composite, kwargs))
        return hidden
    tm = _get_text_model(model)
    if (inputs_embeds is None and getattr(model, "_unsloth_text_only_vlm", False)
            and _get_backbone_embed_kwarg(_get_text_backbone(model) or tm) is not None
            and callable(getattr(model, "get_input_embeddings", None))):
        inputs_embeds, embed_kwargs = _unpack_embed_result(
            model.get_input_embeddings(inputs, None), model, input_ids=inputs,
        )
        kwargs = {**embed_kwargs, **kwargs}
    backbone = _get_text_backbone(model)
    if backbone is not None:
        if (
            inputs_embeds is not None
            and "token_type_ids" in kwargs
            and _config_get(getattr(backbone, "config", None), "model_type") == "gemma3_text"
            and _has_hidden_stack(backbone)
        ):
            return _run_hidden_stack(backbone, inputs, inputs_embeds=inputs_embeds, **kwargs)
        if getattr(backbone, "lm_head", None) is not None and _has_hidden_stack(backbone):
            return _run_hidden_stack(backbone, inputs, inputs_embeds=inputs_embeds, **kwargs)
        embed_kwarg = _get_backbone_embed_kwarg(backbone)

        if "attention_mask_4d" in kwargs and "mask" not in kwargs:
            kwargs["mask"] = kwargs.pop("attention_mask_4d")
        backbone_kwargs = _filter_backbone_kwargs(backbone, kwargs)
        rope_args = getattr(tm, "args", getattr(backbone, "config", None))
        rope_config = (
            _config_get(rope_args, "rope_parameters")
            or _config_get(rope_args, "rope_scaling")
        )
        if (
            inputs_embeds is None
            and backbone_kwargs.get("position_ids") is None
            and backbone_kwargs.get("cache") is None
            and hasattr(tm, "_position_ids")
            and _config_get(rope_config, "mrope_section") is not None
        ):
            # Text prefill uses identical sequential positions on all mRoPE axes.
            position_ids = mx.broadcast_to(
                mx.arange(inputs.shape[1]), (3, inputs.shape[0], inputs.shape[1]),
            )
            backbone_kwargs = _filter_backbone_kwargs(backbone, {**backbone_kwargs, "position_ids": position_ids})
        if inputs_embeds is not None:
            backbone_kwargs[embed_kwarg] = inputs_embeds
        hidden = backbone(inputs, **backbone_kwargs)
        return hidden[0] if isinstance(hidden, tuple) else hidden

    if not _has_direct_hidden_stack(model):
        raise ValueError("Text model does not expose a separable hidden-state backbone")
    return _run_hidden_stack(tm, inputs, inputs_embeds=inputs_embeds, **kwargs)


OutputHeadDescriptor = collections.namedtuple(
    "OutputHeadDescriptor",
    ["module", "path", "status", "has_additive_bias", "quantized",
     "wrapper_type", "raw", "candidate_module", "candidate_path"],
)

_RAW_HEAD_TYPES = (nn.Linear, nn.QuantizedLinear, nn.Embedding, nn.QuantizedEmbedding)


def _self_attr_chain(node):
    """Dotted chain for an attribute rooted at self, else None; subscripts and calls break the chain."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id == "self":
        return ".".join(reversed(parts))
    return None


def _output_accessor_chains(tree):
    """Chains accessed as self.X.as_linear(...) or self.X.weight.T."""
    chains = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "as_linear":
            chain = _self_attr_chain(node.func.value)
            if chain:
                chains.append(chain)
        elif isinstance(node, ast.Attribute) and node.attr == "T" \
                and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "weight":
            chain = _self_attr_chain(node.value.value)
            if chain:
                chains.append(chain)
    return chains


def _analyze_output_route(tm):
    """Returns (accessor_modules, called_module_ids, references_tie_flag); dead branches count as evidence."""
    cls = type(tm)

    def _parse(method):
        try:
            return ast.parse(textwrap.dedent(inspect.getsource(method)))
        except (OSError, TypeError, AttributeError, SyntaxError):
            return None

    entry = _parse(getattr(cls, "__call__", None))
    if entry is None:
        return {}, set(), False
    trees = [entry]
    invoked = {
        node.func.attr
        for node in ast.walk(entry)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
    }
    for helper in invoked - {"__call__"}:
        method = getattr(cls, helper, None)
        if callable(method):
            tree = _parse(method)
            if tree is not None:
                trees.append(tree)

    def _resolve(chain):
        obj = tm
        for part in chain.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj

    modules, called, references_flag = {}, set(), False
    for tree in trees:
        for chain in _output_accessor_chains(tree):
            obj = _resolve(chain)
            if obj is not None:
                modules[id(obj)] = (chain, obj)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "tie_word_embeddings":
                references_flag = True
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                chain = _self_attr_chain(node.func)
                if chain:
                    obj = _resolve(chain)
                    if obj is not None:
                        called.add(id(obj))
    return modules, called, references_flag


def _output_accessor_modules(tm):
    return _analyze_output_route(tm)[0]


def _resolve_embedding_anchor(owner, types, accessor_modules=None):
    """Several candidates resolve only by live accessor identity: dimensions can be stale after a vocab resize."""
    children = getattr(owner, "children", None)
    if not callable(children):
        return None
    found = [(n, c) for n, c in children().items() if type(c) in types]
    if len(found) > 1 and accessor_modules:
        found = [e for e in found if id(e[1]) in accessor_modules]
    return found[0] if len(found) == 1 else None


def _embedding_dims(emb):
    """Returns (vocab, hidden); QuantizedEmbedding packs its weight, so its shape is not usable."""
    if type(emb) is nn.QuantizedEmbedding:
        return int(emb.num_embeddings), int(emb.dims)
    return int(emb.weight.shape[0]), int(emb.weight.shape[1])


def _linear_semantic_dims(layer):
    out_dim, in_dim = int(layer.weight.shape[0]), int(layer.weight.shape[1])
    bits = getattr(layer, "bits", None)
    if isinstance(bits, int) and bits > 0 and hasattr(layer, "scales"):
        in_dim = in_dim * 32 // int(bits)
    return out_dim, in_dim


def _resolve_module_path(model, path):
    obj = model
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def describe_output_head(model):
    """Resolve the live output head from affirmative evidence only; a missing lm_head never implies tying."""
    prefix = "language_model." if hasattr(model, "language_model") else ""
    tm = _get_text_model(model)
    backbone = getattr(tm, "model", None)
    if backbone is not None:
        emb_owner, emb_prefix = backbone, prefix + "model."
    else:
        emb_owner, emb_prefix = tm, prefix
    accessor_modules, called_modules, references_flag = _analyze_output_route(tm)
    emb_entry = _resolve_embedding_anchor(
        emb_owner, (nn.Embedding, nn.QuantizedEmbedding),
        accessor_modules=accessor_modules,
    )

    flags, flag_attr_present = [], False
    # Some VLM language stacks carry the live tie flag only on tm.config.
    for holder in (tm, getattr(tm, "args", None), getattr(tm, "config", None)):
        if holder is None or not hasattr(holder, "tie_word_embeddings"):
            continue
        flag_attr_present = True
        value = holder.tie_word_embeddings
        # The forward uses the flag by truthiness, and from_dict may leave it an int or string.
        try:
            flags.append(bool(value))
        except Exception:
            pass
    conflicting = len(set(flags)) > 1

    # A True tie flag is contradicted when the route calls a live lm_head and shows no sign of tying.
    live_head_ids = {
        id(owner.lm_head)
        for owner in (tm, backbone)
        if owner is not None and getattr(owner, "lm_head", None) is not None
    }
    flag_contradicted = (
        bool(live_head_ids & called_modules)
        and not references_flag
        and (emb_entry is None or id(emb_entry[1]) not in accessor_modules)
    )

    head, path, status = None, None, "unknown"
    if conflicting:
        pass
    elif flags and flags[0]:
        # Never fall through to a possibly dead lm_head under a truthy tie flag: it would train the wrong weight.
        if emb_entry is not None and not flag_contradicted:
            head, path, status = emb_entry[1], emb_prefix + emb_entry[0], "tied"
    elif getattr(tm, "lm_head", None) is not None:
        head, path, status = tm.lm_head, prefix + "lm_head", "untied"
    elif backbone is not None and getattr(backbone, "lm_head", None) is not None:
        head, path, status = backbone.lm_head, prefix + "model.lm_head", "untied"
    elif not flag_attr_present and emb_entry is not None:
        if id(emb_entry[1]) in accessor_modules:
            head, path, status = emb_entry[1], emb_prefix + emb_entry[0], "tied"

    candidate, candidate_path = None, None
    if status == "unknown" and emb_entry is not None:
        vocab, hidden = _embedding_dims(emb_entry[1])
        owners = [(tm, prefix)]
        if backbone is not None:
            owners.append((backbone, prefix + "model."))
        matches, seen = [], set()
        for owner, owner_prefix in owners:
            for name, child in (owner.children() if callable(getattr(owner, "children", None)) else {}).items():
                if id(child) in seen:
                    continue
                seen.add(id(child))
                if (type(child) in (nn.Linear, nn.QuantizedLinear)
                        and _linear_semantic_dims(child) == (vocab, hidden)):
                    matches.append((owner_prefix + name, child))
        if len(matches) == 1:
            candidate_path, candidate = matches[0]

    target = head if head is not None else candidate
    return OutputHeadDescriptor(
        module=head,
        path=path,
        status=status,
        has_additive_bias=(target is not None and "bias" in target),
        quantized=(target is not None and hasattr(target, "scales")),
        wrapper_type=(type(target) if target is not None else None),
        raw=(target is not None and type(target) in _RAW_HEAD_TYPES),
        candidate_module=candidate,
        candidate_path=candidate_path,
    )


def _cce_head_ineligibility(desc):
    """Reason fused CCE must not run for this head, or None when eligible."""
    if desc.status == "unknown":
        return "unresolved output-head topology"
    if not desc.raw and not _is_hadamard_packed_linear(desc.module):
        return f"non-raw output-head wrapper ({desc.wrapper_type.__name__})"
    if desc.has_additive_bias:
        return "additive output-head bias"
    return None


def _rotate_head_input(head, hidden):
    if getattr(head, "block", 0) and _is_hadamard_packed_linear(head):
        return _hadamard_rotate(head, hidden)
    return hidden


def _get_lm_head_layer(model):
    desc = describe_output_head(model)
    if desc.module is None:
        raise ValueError(
            "Unsloth: output-head topology is unresolved for this model; "
            "gate on describe_output_head before requesting the head layer."
        )
    return desc.module


def _is_quantized_layer(layer):
    return hasattr(layer, "scales")


def _logit_softcap_unset(tm):
    return not any(hasattr(holder, "final_logit_softcapping") for holder in (tm, getattr(tm, "args", None)))


def _get_logit_softcap(model):
    tm = _get_output_transform_owner(model)
    softcap = getattr(tm, "final_logit_softcapping", None)
    if softcap is None and hasattr(tm, "args"):
        softcap = getattr(tm.args, "final_logit_softcapping", None)
    # Inkling 2 caps from its text config alone; a model that sets the knob itself, even to None, decides.
    if _logit_softcap_unset(tm):
        softcap = getattr(getattr(tm, "config", None), "final_logit_softcapping", None)
    return float(softcap) if softcap is not None and softcap > 0 else 0.0


def _get_logit_scale(model):
    """Returns (scale, invalid) for the forward's logit_scale, which CCE bypasses; callers fall back if invalid."""
    tm = _get_output_transform_owner(model)
    # args serves cohere/cohere2/cohere2_moe, config serves aya_vision; no upstream forward reads it off the module.
    scale = None
    if hasattr(tm, "args"):
        scale = getattr(tm.args, "logit_scale", None)
    if scale is None and hasattr(tm, "config"):
        scale = getattr(tm.config, "logit_scale", None)
    return _validated_head_multiplier(scale)


def _validated_head_multiplier(scale):
    """Returns (scale, invalid); scale is None when absent or a no-op 1.0."""
    if scale is None:
        return None, False
    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        return None, True
    try:
        scale = float(scale)
    except (TypeError, ValueError, OverflowError):
        return None, True
    if not np.isfinite(scale):
        return None, True
    if scale == 1.0:
        return None, False
    # Extreme scales can under/overflow before accumulation, so fail closed outside the validated range.
    if scale != 0.0 and not (2.0 ** -6 <= abs(scale) <= 2.0 ** 2):
        return None, True
    return scale, False


_KNOB_MISSING = object()

# Lookup sites in consumer-preference order; attr is the live module attribute, which may drift from config.
_HEAD_TRANSFORM_KNOBS = {
    "logit_scale": ("args", "config"),          # Cohere: out * logit_scale
    "output_multiplier": ("attr", "args", "config"),  # Muse Glimmer: pre-softcap multiply
    "logits_scaling": ("attr", "args", "config"),  # Granite: out / logits_scaling
    "logits_mup_width_multiplier": ("args", "config"),  # Inkling: divides the head's input
    "lm_head_multiplier": ("args", "config"),   # Falcon-H1 tied composite
    "dim_model_base": ("args", "config"),       # MiniCPM untied ratio divide
    "mup_width_multiplier": ("attr", "args", "config"),  # Phi3Small masked tail
}
# Fused CCE scales before it caps, so a knob listed above asserts that its model does too.
_KNOB_AUX_SITES = {
    "embedding_multiplier": ("args", "config"),
    "hidden_size": ("args", "config"),
}


def _knob_values_equal(a, b):
    """Raising or non-boolean comparisons count as disagreement."""
    try:
        return a is b or bool(a == b)
    except Exception:
        return False


def _knob_value(tm, name, sites):
    """Returns (value, conflict); a present None is a value, _KNOB_MISSING means no site defines the knob."""
    holders = {"attr": tm, "args": getattr(tm, "args", None), "config": getattr(tm, "config", None)}
    found = [v for site in sites if holders[site] is not None
             for v in (getattr(holders[site], name, _KNOB_MISSING),)
             if v is not _KNOB_MISSING]
    if not found:
        return _KNOB_MISSING, False
    conflict = any(not _knob_values_equal(v, found[0]) for v in found[1:])
    return found[0], conflict


def _validated_knob(value, source):
    """Returns (value, problem), where problem is a reason string or None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None, f"{source} is not a finite real scalar"
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None, f"{source} is not a finite real scalar"
    if not np.isfinite(value):
        return None, f"{source} is not a finite real scalar"
    return value, None


def _detect_logit_softcap(model):
    """Returns (softcap, problem); RecurrentGemma's logits_soft_cap caps for any truthy value."""
    tm = _get_output_transform_owner(model)
    # Presence, not value: an explicit None still makes the dual-attr combination unverified.
    legacy = getattr(tm, "final_logit_softcapping", _KNOB_MISSING)
    if legacy is _KNOB_MISSING and hasattr(tm, "args"):
        legacy = getattr(tm.args, "final_logit_softcapping", _KNOB_MISSING)
    if _logit_softcap_unset(tm):
        legacy = getattr(getattr(tm, "config", None), "final_logit_softcapping", _KNOB_MISSING)
    alias, conflict = _knob_value(tm, "logits_soft_cap", ("args", "config"))
    if conflict:
        return 0.0, ("logits_soft_cap differs between its configuration "
                     "sites")
    if alias is not _KNOB_MISSING and legacy is not _KNOB_MISSING:
        return 0.0, ("both final_logit_softcapping and logits_soft_cap are "
                     "present, an unverified combination")
    if alias is _KNOB_MISSING:
        return _get_logit_softcap(model), None
    if alias is None:
        return 0.0, None  # falsy: the forward skips the cap entirely
    value, problem = _validated_knob(alias, "logits_soft_cap")
    if problem is not None:
        return 0.0, problem
    if value == 0.0:
        return 0.0, None  # falsy: the forward skips the cap entirely
    if value < 0:
        return 0.0, "logits_soft_cap must be positive when set"
    return value, None


def _aux_knob(tm, name):
    value, conflict = _knob_value(tm, name, _KNOB_AUX_SITES[name])
    if conflict or value is _KNOB_MISSING:
        return None, (f"{name} is missing or inconsistent across its "
                      "configuration sites")
    return _validated_knob(value, name)


def _detect_head_transform(model, head_status):
    """Returns (scale, problem): a problem means fall back to eager, scale None is a no-op."""
    tm = _get_output_transform_owner(model)
    if getattr(tm, "multimax", None) is not None:
        return None, "MultiMax (ERNIE 5.5) reshapes logits after the output head, which fused CCE cannot reproduce"
    present = {}
    for name, sites in _HEAD_TRANSFORM_KNOBS.items():
        value, conflict = _knob_value(tm, name, sites)
        if conflict:
            return None, f"{name} is inconsistent across its configuration sites"
        if value is not _KNOB_MISSING:
            present[name] = value
    if len(present) > 1:
        return None, ("multiple output-transform knobs are present "
                      f"({', '.join(present)}), an unverified combination")
    if not present:
        return None, None
    knob, raw = next(iter(present.items()))
    if knob == "mup_width_multiplier":
        # Phi3Small masks dummy-token logits after the divide, so presence alone makes the tail non-scalar.
        return None, ("mup_width_multiplier models mask logits after the "
                      "output head, which fused CCE cannot reproduce")
    if knob in ("logit_scale", "output_multiplier"):
        # The forward would multiply logits by None, so fail closed rather than run unscaled.
        if raw is None:
            return None, f"{knob} is present but None"
        scale, invalid = (
            _get_logit_scale(model)
            if knob == "logit_scale"
            else _validated_head_multiplier(raw)
        )
        if invalid:
            return None, (f"{knob} cannot be applied by fused CCE "
                          "(non-finite, non-scalar, or outside the "
                          "supported range)")
        return scale, None
    # The remaining knobs are ratios num/den mirrored from their forwards.
    if knob in ("logits_scaling", "logits_mup_width_multiplier"):
        num, problem = 1.0, None
        den, p2 = _validated_knob(raw, knob)
    elif knob == "lm_head_multiplier":
        if head_status != "tied":  # the untied branch applies the plain head
            return None, None
        num, problem = _validated_knob(raw, knob)
        den, p2 = _aux_knob(tm, "embedding_multiplier")
    else:  # dim_model_base: divide by hidden_size/dim_model_base pre-head
        if head_status != "untied":  # the tied branch is a plain matmul
            return None, None
        num, problem = _validated_knob(raw, knob)
        den, p2 = _aux_knob(tm, "hidden_size")
    problem = problem or p2
    if problem is None and den == 0.0:
        problem = f"the {knob} configuration divides the logits by zero"
    if problem is not None:
        return None, problem
    scale = num / den
    if scale == 1.0:
        return None, None
    if not np.isfinite(scale) or not (2.0 ** -6 <= abs(scale) <= 2.0 ** 2):
        return None, (f"effective logit scale {scale!r} from {knob} is "
                      "outside the range validated for fused CCE")
    return scale, None


def _is_lm_head_trainable(model):
    """Whether fused CCE needs the head's weight gradient; if False, callers wrap it in mx.stop_gradient."""
    trainable = dict(mlx.utils.tree_flatten(model.trainable_parameters()))
    # Module-anchored, so unrelated trainables with lora in their name are not treated as adapters.
    adapter_keys = set(collect_mlx_lora_adapter_tensors(model))
    # Skip reload-leaked base tensors in a LoRA-wrapped head but keep intentional trainables like lm_head.bias.
    _lora_module_names = [name for name, _ in iter_mlx_lora_modules(model)]
    lora_module_prefixes = tuple(f"{name}." for name in _lora_module_names if name)
    has_root_lora_module = any(name == "" for name in _lora_module_names)
    head_module = describe_output_head(model).module
    head_prefix = None
    if head_module is not None:
        for name, module in model.named_modules():
            if module is head_module and name:
                head_prefix = f"{name}."
                break
    if head_prefix is None:
        return False
    for key in trainable:
        if key in adapter_keys:
            continue
        if _is_base_tensor_inside_lora_module(
            key, lora_module_prefixes, has_root_lora_module,
        ):
            continue
        if key.startswith(head_prefix):
            return True
    return len(trainable) == 0  # no LoRA = full fine-tuning


def _supports_text_lora_cce(desc, label_smoothing):
    if (desc.status == "unknown" or desc.raw or label_smoothing != 0.0
            or not mx.metal.is_available()):
        return False
    from unsloth_zoo.mlx.cce.runtime_cce import supported_lora_head

    head = desc.module
    if (not supported_lora_head(head) or not 1024 <= head.lora_a.shape[0] <= 4096
            or head.linear.weight.shape[0] < 8192):
        return False
    return type(head.linear) is not nn.QuantizedLinear or head.lora_a.shape[1] <= 32


def _kept_head_rows(model, rows):
    """Inkling slices its padded head's logits to unpadded_vocab_size, so CCE must not score the other rows."""
    tm = _get_text_model(model)
    for holder in (tm, getattr(tm, "args", None), getattr(tm, "config", None)):
        kept = getattr(holder, "unpadded_vocab_size", None)
        if isinstance(kept, int) and 0 < kept < rows:
            return kept
    return None


def _head_rows(rows, *arrays):
    return arrays if rows is None else tuple(None if a is None else a[:rows] for a in arrays)


def _make_text_lora_cce_loss_fn(head_desc, logit_scale, softcap, rows=None):
    from unsloth_zoo.mlx.cce.runtime_cce import make_lora_head_cce

    head = head_desc.module
    quantized = type(head.linear) is nn.QuantizedLinear
    kernel = make_lora_head_cce(
        chunk_size=4096 if head.lora_a.shape[0] > 2048 else 2048,
        adapter_scale=head.scale,
        logit_scale=1.0 if logit_scale is None else logit_scale,
        logit_softcap=softcap,
        group_size=head.linear.group_size if quantized else None,
        bits=head.linear.bits if quantized else None,
        mode=head.linear.mode if quantized else "affine",
    )
    baseline = make_baseline_loss_fn()
    vocab_size = head.linear.weight.shape[0]
    head_path = head_desc.path

    def loss_fn(model, batch, lengths, labels=None):
        n_tokens = batch.shape[0] * max(0, batch.shape[1] - 1)
        if n_tokens < 1024 or n_tokens * vocab_size < 16 * 1024 * 1024:
            return baseline(model, batch, lengths, labels)
        inputs = batch[:, :-1]
        targets = batch[:, 1:] if labels is None else labels[:, 1:]
        hidden = _forward_text_hidden_states(model, inputs)
        targets = _normalize_cce_label_dtype(targets)
        steps = mx.arange(1, targets.shape[1] + 1)
        mask = (steps >= lengths[:, 0:1]) & (steps < lengths[:, 1:])
        if labels is not None:
            mask = mask & (targets != -100)
        targets = mx.where(mask, targets, mx.array(-100, dtype=targets.dtype))
        count = mask.sum()
        live_head = _resolve_module_path(model, head_path)
        base = live_head.linear
        hidden = hidden.reshape((-1, hidden.shape[-1]))
        rank_hidden = live_head.dropout(hidden) @ live_head.lora_a
        weight, scales, biases, bias = _head_rows(
            rows, base.weight, base.scales if quantized else None, base.get("biases") if quantized else None,
            base.get("bias"))
        lora_b = live_head.lora_b if rows is None else live_head.lora_b[:, :rows]
        losses = kernel(hidden, weight, scales, biases, rank_hidden, lora_b, bias, targets.reshape((-1,)))
        return losses.sum() / _safe_token_denominator(count), count

    loss_fn._unsloth_cce_backend = "runtime-cce-lora-head"
    return loss_fn


def _runtime_cce_by_mode(**kwargs):
    loss_only = _get_runtime_cce(**kwargs)
    if not (kwargs.get("quantized") or kwargs.get("weight_is_frozen")):
        return lambda model: loss_only
    # Training builds a frozen head's hidden gradient in the forward, which would double evaluation cost.
    training = _get_runtime_cce(**kwargs, precompute_hidden_gradient=True)
    return lambda model: training if model.training else loss_only


def _reduce_token_losses(loss, ntoks, dft):
    loss = loss.astype(mx.float32)
    if dft:
        # TRL's dft_loss: -p.detach() * log p per token, where p = exp(-loss); masked tokens carry loss 0.
        loss = loss * mx.stop_gradient(mx.exp(-loss))
    return loss.sum() / _safe_token_denominator(ntoks)


def make_cce_loss_fn(model, label_smoothing=0.0, loss_type="nll"):
    """Chunked CCE without full logits; loss_type="dft" applies only on the runtime-cce backend, fallbacks ignore it."""
    label_smoothing = _normalize_label_smoothing(label_smoothing)
    dft = loss_type == "dft"
    # Backboneless models cannot yield pre-head hidden states, so only the full forward is faithful.
    if _get_text_backbone(model) is None and not _has_direct_hidden_stack(model):
        print("Unsloth: text model does not expose a separable hidden-state "
              "backbone for CCE; falling back to standard cross-entropy.")
        loss_fn = make_baseline_loss_fn(label_smoothing=label_smoothing)
        loss_fn._unsloth_cce_backend = "baseline-fallback"
        return loss_fn
    head_desc = describe_output_head(model)
    _lora_cce = _supports_text_lora_cce(head_desc, label_smoothing)
    _ineligible = None if _lora_cce else _cce_head_ineligibility(head_desc)
    if _ineligible is not None:
        print(f"Unsloth: fused CCE cannot faithfully use this model's output "
              f"head ({_ineligible}); falling back to standard cross-entropy.")
        loss_fn = make_baseline_loss_fn(label_smoothing=label_smoothing)
        loss_fn._unsloth_cce_backend = "baseline-fallback"
        return loss_fn
    logit_scale, _transform_problem = _detect_head_transform(model, head_desc.status)
    if _transform_problem is not None:
        print(f"Unsloth: {_transform_problem}; falling back to standard cross-entropy.")
        loss_fn = make_baseline_loss_fn(label_smoothing=label_smoothing)
        loss_fn._unsloth_cce_backend = "baseline-fallback"
        return loss_fn

    softcap, _softcap_problem = _detect_logit_softcap(model)
    if _softcap_problem is not None:
        print(f"Unsloth: {_softcap_problem}; falling back to standard cross-entropy.")
        loss_fn = make_baseline_loss_fn(label_smoothing=label_smoothing)
        loss_fn._unsloth_cce_backend = "baseline-fallback"
        return loss_fn
    if _lora_cce:
        loss_fn = make_baseline_loss_fn(label_smoothing=label_smoothing)
        loss_fn._unsloth_cce_backend = "baseline-fallback"
        loss_fn._unsloth_compiled_loss_fn = _make_text_lora_cce_loss_fn(
            head_desc, logit_scale, softcap, _kept_head_rows(model, head_desc.module.linear.weight.shape[0]),
        )
        return loss_fn

    if softcap > 0:
        print(f"Unsloth: CCE using logit_softcap={softcap} for this model.")
    if logit_scale is not None:
        print(f"Unsloth: CCE using logit_scale={logit_scale} for this model.")

    lm_layer = head_desc.module
    _rows = _kept_head_rows(model, lm_layer.weight.shape[0])
    use_quantized = _is_quantized_layer(lm_layer)

    _head_path = head_desc.path

    def _get_backbone(model):
        return _forward_text_hidden_states

    def _get_lm_weight_layer(model):
        return _resolve_module_path(model, _head_path)

    if use_quantized:
        # Quantized CCE backward zeros the weight gradient, so full fine-tuning would silently skip the head update.
        if getattr(model, "_unsloth_full_finetuning", False):
            raise ValueError(
                "Unsloth: full_finetuning=True with a quantized LM head is "
                "not supported. The CCE backward zeros the quantized weight "
                "gradient, so the LM head would never update. Load the "
                "unquantized base model for full fine-tuning, or use LoRA "
                "(full_finetuning=False) on this quantized base."
            )
        group_size = getattr(lm_layer, "group_size", 64)
        bits = getattr(lm_layer, "bits", 4)
        quant_mode = getattr(lm_layer, "mode", "affine")
        print(
            "Unsloth: CCE using quantized matmul "
            f"(group_size={group_size}, bits={bits}, mode={quant_mode})"
        )
        _has_biases = hasattr(lm_layer, "biases")

        rt_cce = _runtime_cce_by_mode(
            ignore_index=-100,
            logit_softcap=softcap,
            quantized=True,
            group_size=group_size,
            bits=bits,
            mode=quant_mode,
            label_smoothing=label_smoothing,
        )

        def loss_fn(model, batch, lengths, labels=None, cce_indices=None):
            if labels is None:
                inputs, targets = batch[:, :-1], batch[:, 1:]
            else:
                inputs = batch[:, :-1]
                targets = labels[:, 1:]
            hidden = _get_backbone(model)(model, inputs)
            layer = _get_lm_weight_layer(model)
            w = layer.weight
            sc = layer.scales
            bi = layer.biases if _has_biases else None
            if bi is None and quant_mode == "affine":
                bi = mx.zeros_like(sc)
            w, sc, bi = _head_rows(_rows, w, sc, bi)
            steps = mx.arange(1, targets.shape[1] + 1)
            length_mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
            # Widen unsigned dtypes so mx.where can inject the signed -100.
            targets = _normalize_cce_label_dtype(targets)
            if labels is None:
                mask = length_mask
            else:
                mask = mx.logical_and(targets != -100, length_mask)
            ignore = mx.array(-100, dtype=targets.dtype)
            masked_targets = mx.where(mask, targets, ignore)
            ntoks = mask.sum()
            hidden_flat = hidden.reshape((-1, hidden.shape[-1]))
            if logit_scale is not None:
                # (h * s) @ W equals s * (h @ W), so softcap sees scaled logits and cached kernels stay scale-independent.
                hidden_flat = hidden_flat * logit_scale
            targets_flat = masked_targets.reshape((-1,))  # runtime CCE validates dtype before narrowing
            hidden_flat, targets_flat = _compact_cce_inputs(
                hidden_flat, targets_flat, cce_indices,
            )
            hidden_flat = _rotate_head_input(layer, hidden_flat)
            loss = rt_cce(model)(hidden_flat, w, sc, bi, targets_flat)
            loss = _reduce_token_losses(loss, ntoks, dft)
            return loss, ntoks
    else:
        _skip_weight_grad = not _is_lm_head_trainable(model)
        if _skip_weight_grad:
            print("Unsloth: CCE skipping weight gradient (LM head is frozen).")

        rt_cce = _runtime_cce_by_mode(
            ignore_index=-100,
            logit_softcap=softcap,
            label_smoothing=label_smoothing,
            weight_is_frozen=_skip_weight_grad,
        )

        def loss_fn(model, batch, lengths, labels=None, cce_indices=None):
            if labels is None:
                inputs, targets = batch[:, :-1], batch[:, 1:]
            else:
                inputs = batch[:, :-1]
                targets = labels[:, 1:]
            hidden = _get_backbone(model)(model, inputs)
            w, = _head_rows(_rows, _get_lm_weight_layer(model).weight)
            if _skip_weight_grad:
                w = mx.stop_gradient(w)
            steps = mx.arange(1, targets.shape[1] + 1)
            length_mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
            # Same widen-to-int64 rationale as the quantized branch above.
            targets = _normalize_cce_label_dtype(targets)
            if labels is None:
                mask = length_mask
            else:
                mask = mx.logical_and(targets != -100, length_mask)
            ignore = mx.array(-100, dtype=targets.dtype)
            masked_targets = mx.where(mask, targets, ignore)
            ntoks = mask.sum()
            hidden_flat = hidden.reshape((-1, hidden.shape[-1]))
            if logit_scale is not None:
                # Same pre-scaling identity as the quantized branch above.
                hidden_flat = hidden_flat * logit_scale
            targets_flat = masked_targets.reshape((-1,))  # runtime CCE validates dtype before narrowing
            hidden_flat, targets_flat = _compact_cce_inputs(
                hidden_flat, targets_flat, cce_indices,
            )
            loss = rt_cce(model)(hidden_flat, w, targets_flat)
            loss = _reduce_token_losses(loss, ntoks, dft)
            return loss, ntoks

    loss_fn._unsloth_cce_backend = "runtime-cce"
    loss_fn._unsloth_cce_compaction = lm_layer.weight.shape[0] >= 8192
    return loss_fn


def _compact_cce_inputs(hidden, targets, indices):
    if indices is None:
        return hidden, targets
    safe_indices = mx.maximum(indices, 0)
    hidden = mx.take(hidden, safe_indices, axis=0)
    targets = mx.take(targets, safe_indices, axis=0)
    targets = mx.where(indices >= 0, targets, mx.array(-100, targets.dtype))
    return hidden, targets


def _model_logits(output):
    logits = getattr(output, "logits", None)
    if logits is not None:
        return logits
    if hasattr(output, "logits"):
        # Unwrapping to None instead leaves a 'NoneType' has no attribute 'ndim' error inside cross-entropy.
        raise ValueError(
            "Unsloth: the model returned an output wrapper whose `logits` is "
            "None, so there is nothing to compute a loss from."
        )
    return output


def _masked_correct(logits, targets, mask):
    hits = mx.logical_and(mx.argmax(logits, axis=-1) == targets, mask.astype(mx.bool_))
    return hits.astype(mx.float32).sum()


def make_baseline_loss_fn(label_smoothing=0.0):
    """Builds the standard cross-entropy loss over full logits; the returned loss_fn gives (loss, ntoks)."""
    eps = _normalize_label_smoothing(label_smoothing)
    if eps > 0.0:

        def _token_ce(logits, targets):
            # HF LabelSmoother form: lse - (1-eps)*target - eps*mean_v, reduced in float32.
            logits32 = logits.astype(mx.float32)
            lse = mx.logsumexp(logits32, axis=-1)
            tgt = mx.take_along_axis(
                logits32, mx.expand_dims(targets, -1), axis=-1
            ).squeeze(-1)
            return lse - (1.0 - eps) * tgt - eps * logits32.mean(axis=-1)
    else:
        _token_ce = nn.losses.cross_entropy

    def loss_fn(model, batch, lengths, labels=None, return_correct=False):
        if labels is None:
            # Half-open [start, end) mask, matching mlx_lm's lengths convention.
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            logits = _model_logits(model(inputs))
            steps = mx.arange(1, targets.shape[1] + 1)
            mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
            ce = _token_ce(logits, targets) * mask
            ntoks = mask.sum()
            # Raw ntoks without a safe denominator, to match mlx_lm default_loss exactly.
            ce = ce.astype(mx.float32).sum() / ntoks
            if return_correct:
                return ce, ntoks, _masked_correct(logits, targets, mask)
            return ce, ntoks
        # labels-aware path: train_on_responses_only style masking.
        inputs = batch[:, :-1]
        # Widen unsigned dtypes so the targets != -100 compare sees signed int64.
        targets = _normalize_cce_label_dtype(labels[:, 1:])
        logits = _model_logits(model(inputs))
        steps = mx.arange(1, targets.shape[1] + 1)
        length_mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
        if labels is None:
            mask = length_mask.astype(mx.float32)
        else:
            mask = mx.logical_and(targets != -100, length_mask).astype(mx.float32)
        # MLX cross-entropy has no ignore_index; the mask already zeros these positions in the loss.
        safe_targets = mx.where(
            targets == -100, mx.array(0, dtype=targets.dtype), targets,
        )
        ce = _token_ce(logits, safe_targets) * mask
        ntoks = mask.sum()
        loss = ce.astype(mx.float32).sum() / _safe_token_denominator(ntoks)
        if return_correct:
            return loss, ntoks, _masked_correct(logits, safe_targets, mask)
        return loss, ntoks

    loss_fn._unsloth_token_accuracy = True
    return loss_fn


# Shared with the CUDA collator so the two backends cannot drift apart.
from unsloth_zoo.vlm_tokens import VLM_PLACEHOLDER_TOKENS, PictureRows, collate_image_column_rows, column_image_count, image_places, place_column_images, short_row, single_image_column, tell_column_images_placed, text_turns_as_parts, _FIXED_BUDGET_MODEL_TYPES, _processor_image_size, _shrink_to_processor_size
_IMAGE_TOKEN_STRINGS = tuple(VLM_PLACEHOLDER_TOKENS)


def _append_unique_int(ids, value):
    if value is None:
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            _append_unique_int(ids, item)
        return
    try:
        value = int(value)
    except (TypeError, ValueError):
        return
    if value not in ids:
        ids.append(value)


def _convert_token_to_id(tokenizer, token):
    try:
        token_ids = tokenizer.convert_tokens_to_ids([token])
    except Exception:
        try:
            token_ids = tokenizer.convert_tokens_to_ids(token)
        except Exception:
            return None
    if isinstance(token_ids, (list, tuple)):
        token_id = token_ids[0] if token_ids else None
    else:
        token_id = token_ids
    if token_id is None:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None and token_id == unk_id:
        return None
    return token_id


def _get_vlm_ignore_token_ids(processor=None, config=None, model=None):
    """Token IDs to ignore in VLM SFT labels, mirroring the CUDA vision collator's best-effort masking."""
    if processor is None and model is not None:
        processor = getattr(model, "_processor", None)
    if config is None and model is not None:
        config = getattr(model, "_config", None)

    ids = []
    tokenizer = _get_processor_tokenizer(processor)
    if tokenizer is not None:
        for tok_str in _IMAGE_TOKEN_STRINGS:
            _append_unique_int(ids, _convert_token_to_id(tokenizer, tok_str))

        for attr in (
            "image_token",
            "video_token",
            "audio_token",
            "boi_token",
            "eoi_token",
            # Gemma 4 wraps every audio run in these, as boi/eoi wrap an image run (processing_gemma4.py).
            "boa_token",
            "eoa_token",
        ):
            token = getattr(tokenizer, attr, None)
            if token is not None:
                _append_unique_int(ids, _convert_token_to_id(tokenizer, token))

        for attr in ("image_token", "video_token", "audio_token"):
            token = getattr(processor, attr, None)
            if isinstance(token, str):
                _append_unique_int(ids, _convert_token_to_id(tokenizer, token))

        for attr in (
            "image_token_id",
            "video_token_id",
            "audio_token_id",
            # Delimiters around a media run are generated like the run, so they are not targets either.
            "audio_start_id",
            "audio_end_id",
            "boa_token_id",
            "eoa_token_id",
        ):
            _append_unique_int(ids, getattr(tokenizer, attr, None))

    for key in (
        "image_token_index",
        "image_token_id",
        "video_token_index",
        "video_token_id",
        "audio_token_index",
        "audio_token_id",
        "boi_token_index",
        "boi_token_id",
        "eoi_token_index",
        "eoi_token_id",
        # Gemma 4 declares its audio delimiters here (gemma4/config.py).
        "boa_token_index",
        "boa_token_id",
        "eoa_token_index",
        "eoa_token_id",
    ):
        _append_unique_int(ids, _config_get(config, key, None))

    # Phi-4 declares its audio placeholder <|endoftext11|> in neither tokenizer attributes nor checkpoint config.
    for token_id in _get_vlm_audio_soft_token_ids(processor, config) or ():
        _append_unique_int(ids, token_id)

    if not ids:
        return None
    return ids


def _get_image_token_ids(model):
    return _get_vlm_ignore_token_ids(model=model)


def _get_vlm_audio_soft_token_ids(processor=None, config=None):
    """Repeated audio placeholder IDs only; image and per-clip begin/end audio delimiters are excluded."""
    ids = []
    tokenizer = _get_processor_tokenizer(processor)
    if tokenizer is not None:
        for tok_str in _AUDIO_SOFT_TOKEN_STRINGS:
            _append_unique_int(ids, _convert_token_to_id(tokenizer, tok_str))
        token = getattr(tokenizer, "audio_token", None)
        if token is not None:
            _append_unique_int(ids, _convert_token_to_id(tokenizer, token))
        _append_unique_int(ids, getattr(tokenizer, "audio_token_id", None))
    for source in (config, getattr(processor, "config", None)):
        for key in ("audio_token_index", "audio_token_id"):
            _append_unique_int(ids, _config_get(source, key, None))
    return ids


def _normalize_cce_label_dtype(labels):
    """Widens unsigned labels to int64; uint64 >= 2**63 maps to an out-of-vocab sentinel, never to -100."""
    if labels is None:
        return labels
    dtype = getattr(labels, "dtype", None)
    if dtype is None:
        return labels
    uint64_dtype = getattr(mx, "uint64", None)
    if uint64_dtype is not None and dtype == uint64_dtype:
        # uint64 compares crash the torch shim, so cast first; labels_i64 < 0 catches every uint64 >= 2**63.
        labels_i64 = labels.astype(mx.int64)
        invalid_sentinel = mx.array((1 << 62), dtype=mx.int64)
        return mx.where(labels_i64 < 0, invalid_sentinel, labels_i64)
    unsigned_dtypes = tuple(
        d for d in (
            getattr(mx, "uint8", None),
            getattr(mx, "uint16", None),
            getattr(mx, "uint32", None),
        )
        if d is not None
    )
    if dtype in unsigned_dtypes:
        return labels.astype(mx.int64)
    return labels


def _stage_vlm_label_mask_np(inputs, ignore_token_ids=None, labels=None):
    """Decides only which positions are ignored; float compares mirror MLX float32 narrowing."""
    generated = labels is None
    if labels is None:
        labels = inputs.get(_RAW_INPUT_IDS_FOR_LABELS)
        if labels is None:
            labels = inputs["input_ids"]
    if isinstance(labels, np.ndarray):
        values = labels
    elif hasattr(labels, "tolist"):
        try:
            values = np.asarray(labels)  # dtype-preserving (torch fp16 etc.)
        except (TypeError, ValueError):
            values = np.asarray(labels.tolist())
    else:
        values = np.asarray(labels)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.dtype == np.float64:
        values = values.astype(np.float32)
    if np.issubdtype(values.dtype, np.integer):
        # Same normalization finalize uses (wide unsigned ids -> int64 sentinels)
        values = _normalize_numpy_cce_labels(values)
    mask = values == -100
    if generated and any(
        inputs.get(key) is not None
        for key in ("pixel_values", "pixel_values_videos", "images")
    ):
        mask = mask | (values < 0)
    if ignore_token_ids:
        compare = np.asarray(list(ignore_token_ids))
        if np.issubdtype(values.dtype, np.floating):
            compare = compare.astype(values.dtype)  # mirror mx scalar narrowing
        mask = mask | np.isin(values, compare)
    spans = _audio_span_positions_np(inputs, mask.shape)
    if spans is not None:
        mask = mask | spans
    attention = inputs.get("attention_mask")
    if attention is not None:
        attention_np = (
            attention if isinstance(attention, np.ndarray)
            else np.asarray(
                attention.tolist() if hasattr(attention, "tolist")
                else attention
            )
        )
        if attention_np.ndim == 1:
            attention_np = attention_np.reshape(1, -1)
        if attention_np.dtype == np.float64:
            attention_np = attention_np.astype(np.float32)
        mask = mask | (attention_np.astype(np.int32) == 0)
    if inputs.get("_unsloth_suffix_only_loss", False):
        mask = mask | (np.asarray(inputs["token_type_ids"]) == 0)
    return mask

def _reject_mlx_valued_vlm(context):
    raise ValueError(
        f"Unsloth MLX VLM: {context} produced MLX-array values; the prefetch "
        "producer must not convert MLX values off the consumer thread. Use "
        "streaming_prefetch_batches=0 for this stream."
    )


def _reject_non_integer_host_vlm_ids(context):
    raise ValueError(
        f"Unsloth MLX VLM: {context} produced non-integer host token ids, "
        "which need the synchronous legacy conversion path. Use "
        "streaming_prefetch_batches=0 for this stream."
    )


def _vlm_ids_integer_host(inputs):
    """True for integer host ids; float or exotic dtypes take the bit-exact legacy path."""
    ids = inputs.get(_RAW_INPUT_IDS_FOR_LABELS)
    if ids is None:
        ids = inputs.get("input_ids")
    if isinstance(ids, np.ndarray):
        return np.issubdtype(ids.dtype, np.integer)
    if isinstance(ids, (list, tuple)):
        def _all_integer_leaves(value):
            if isinstance(value, (list, tuple)):
                return all(_all_integer_leaves(element) for element in value)
            return (
                isinstance(value, (int, np.integer))
                and not isinstance(value, bool)
            )
        return _all_integer_leaves(ids)
    try:
        arr = np.asarray(ids)
    except (TypeError, ValueError):
        return False
    return np.issubdtype(arr.dtype, np.integer)


def _vlm_inputs_host_valued(inputs):
    return not any(_contains_mlx_values(value) for value in inputs.values())


class _HostStagedVLMBatch:
    """Host-side VLM batch; producer mode materializes MLX outputs first, as lazy graphs cannot cross threads."""

    __slots__ = ("inputs", "label_mask", "widen_labels_int64", "host_valued",
                 "ignore_token_ids", "config", "prefinalized", "pc_opaque",
                 "pc_audio")

    def __init__(self, inputs, label_mask, host_valued=True,
                 ignore_token_ids=None, config=None, prefinalized=None,
                 widen_labels_int64=False, pc_opaque=None, pc_audio=None):
        self.inputs = inputs
        self.label_mask = label_mask
        self.host_valued = host_valued
        self.ignore_token_ids = ignore_token_ids
        self.config = config
        self.prefinalized = prefinalized
        self.widen_labels_int64 = widen_labels_int64
        self.pc_opaque = pc_opaque
        # Checked after the deferred combine: the ids only exist once it runs.
        self.pc_audio = pc_audio


def _finalize_vlm_batch(staged, keep_raw_carrier=False, phase=None):
    """Converts staged VLM batches to MLX; call only from the consumer thread."""
    if staged.prefinalized is not None:
        return _prepare_vlm_batch_for_compile(
            staged.prefinalized, staged.config, phase=phase,
        )
    if staged.pc_opaque is not None:
        (prompt_inputs, completion_inputs, flush_side, pad_id, max_seq_length,
         completion_only_loss, image_token_ids, image_context_limit) = staged.pc_opaque
        audio_counts, audio_soft_ids, audio_budget = (
            staged.pc_audio or (None, None, None)
        )
        inner = _combine_vlm_prompt_completion_inputs(
            prompt_inputs, completion_inputs, flush_side, pad_id,
            max_seq_length,
            ignore_token_ids=staged.ignore_token_ids,
            completion_only_loss=completion_only_loss,
            image_token_ids=image_token_ids,
            image_context_limit=image_context_limit,
            audio_counts=audio_counts, audio_soft_ids=audio_soft_ids,
            audio_budget=audio_budget,
        )
        inner.config = staged.config
        return _finalize_vlm_batch(
            inner, keep_raw_carrier=keep_raw_carrier, phase=phase,
        )
    batch = _to_mx_vlm_batch(staged.inputs)
    if staged.label_mask is None:
        # Opaque processor outputs (MLX arrays) run the legacy label path on the consumer thread.
        batch["labels"] = _apply_vlm_label_masks(
            batch, ignore_token_ids=staged.ignore_token_ids,
        )
        batch.pop(_RAW_INPUT_IDS_FOR_LABELS, None)
        return _prepare_vlm_batch_for_compile(batch, staged.config, phase=phase)
    if staged.label_mask is not None:
        # Values use the same converted ids as the legacy path, so conversion-time errors match exactly.
        raw = (
            batch.get(_RAW_INPUT_IDS_FOR_LABELS)
            if keep_raw_carrier
            else batch.pop(_RAW_INPUT_IDS_FOR_LABELS, None)
        )
        base = _normalize_cce_label_dtype(
            raw if raw is not None else batch["input_ids"]
        )
        ignore = mx.array(-100, dtype=base.dtype)
        labels = mx.where(mx.array(staged.label_mask), ignore, base)
        if staged.widen_labels_int64:
            labels = mx.array(
                np.asarray(labels.tolist(), dtype=np.int64)
            )  # legacy completion-branch coercion, verbatim
        batch["labels"] = labels
    return _prepare_vlm_batch_for_compile(batch, staged.config, phase=phase)


def _mask_label_token_ids(targets, ignore_token_ids, ignore_index=-100):
    if not ignore_token_ids:
        return targets
    # Widen unsigned dtypes so the signed ignore_index can be injected.
    targets = _normalize_cce_label_dtype(targets)
    should_ignore = targets == ignore_token_ids[0]
    for tok_id in ignore_token_ids[1:]:
        should_ignore = should_ignore | (targets == tok_id)
    ignore = mx.array(ignore_index, dtype=targets.dtype)
    return mx.where(should_ignore, ignore, targets)


def _mask_image_tokens(targets, image_token_ids):
    return _mask_label_token_ids(targets, image_token_ids)


def _apply_vlm_label_masks(batch_dict, labels=None, ignore_token_ids=None,
                           ignore_index=-100):
    # Do not narrow to int32: invalid ids such as uint32(2**32-100) would wrap to -100.
    generated = labels is None
    if labels is None:
        labels = batch_dict.get(_RAW_INPUT_IDS_FOR_LABELS, batch_dict["input_ids"])
    labels = _normalize_cce_label_dtype(labels)
    if generated and (
        batch_dict.get("pixel_values") is not None
        or batch_dict.get("pixel_values_videos") is not None
    ):
        # Processor-generated negative image placeholders are not vocabulary targets.
        labels = mx.where(labels < 0, mx.array(ignore_index, dtype=labels.dtype), labels)
    labels = _mask_label_token_ids(labels, ignore_token_ids, ignore_index)
    spans = _audio_span_positions_np(batch_dict, labels.shape)
    if spans is not None:
        # Host staging could not claim this processor output, so its audio spans are masked here.
        labels = mx.where(mx.array(spans),
                          mx.array(ignore_index, dtype=labels.dtype), labels)
    attention_mask = batch_dict.get("attention_mask")
    if attention_mask is not None:
        ignore = mx.array(ignore_index, dtype=labels.dtype)
        labels = mx.where(attention_mask == 0, ignore, labels)
    if batch_dict.get("_unsloth_suffix_only_loss", False):
        labels = mx.where(batch_dict["token_type_ids"] == 0,
                          mx.array(ignore_index, dtype=labels.dtype), labels)
    return labels


def _mask_prompt_tokens(targets, assistant_token_id):
    """Masks positions before each row's first assistant token; a row without the token is left unmasked."""
    if assistant_token_id <= 0:
        return targets
    targets = _normalize_cce_label_dtype(targets)
    is_assistant = (targets == assistant_token_id)
    cumulative = mx.cumsum(is_assistant.astype(mx.int32), axis=1)
    has_assistant = mx.any(is_assistant, axis=1, keepdims=True)
    prompt_mask = mx.logical_and(has_assistant, cumulative == 0)
    ignore = mx.array(-100, dtype=targets.dtype)
    return mx.where(prompt_mask, ignore, targets)


def _is_vlm_model(model) -> bool:
    if getattr(model, "_unsloth_text_only_vlm", False):
        return False
    explicit_flag = getattr(model, "_is_vlm_model", None)
    if explicit_flag is not None:
        return bool(explicit_flag)
    if not hasattr(model, "language_model"):
        return False
    return any(hasattr(model, attr) for attr in
               ("vision_tower", "vision_model", "vision_encoder", "visual",
                "multi_modal_projector", "audio_tower"))


def _align_logits_with_labels(logits, labels):
    """VLMs can inject vision tokens that change the logits length relative to the labels."""
    l_seq = logits.shape[1]
    t_seq = labels.shape[1]
    if l_seq > t_seq:
        logits = logits[:, :t_seq, :]
    elif t_seq > l_seq:
        labels = labels[:, :l_seq]
    return logits, labels


def _trim_sequence_aligned_vlm_kwargs(extra_kwargs, seq_len):
    """The loss shifts input_ids before the model builds rotary embeddings, so position_ids must be trimmed to match."""
    position_ids = extra_kwargs.get("position_ids")
    if position_ids is not None and hasattr(position_ids, "shape"):
        if position_ids.shape[-1] != seq_len:
            extra_kwargs["position_ids"] = position_ids[..., :seq_len]
    return extra_kwargs


def _one_column_per_id(model, batch_dict, states):
    """FastVLM's embedder turns an image's one id into all its patches: keep each id's last column, which predicts the next."""
    ids, pixels = batch_dict["input_ids"], batch_dict.get("pixel_values")
    config = getattr(model, "config", None)
    if pixels is None or _mlx_vlm_canonical_model_type(_config_get(config, "model_type")) != "fastvlm":
        return states
    patch = _config_get(_config_get(config, "vision_config"), "patch_size")
    patches = -(-pixels.shape[-2] // patch) * -(-pixels.shape[-1] // patch)
    widths = mx.where(ids == _config_get(config, "image_token_index"), patches, 1)
    if batch_dict.get("attention_mask") is not None:
        widths = widths * batch_dict["attention_mask"].astype(widths.dtype)
    columns = mx.cumsum(widths, axis=1) - 1
    if _config_get(config, "tokenizer_padding_side") == "left":
        columns = columns + states.shape[1] - widths.sum(axis=1, keepdims=True)
    columns = mx.clip(columns, 0, states.shape[1] - 1)
    return mx.take_along_axis(states, columns[..., None], axis=1)


def _vlm_forward_logits(model, batch_dict):
    input_ids = batch_dict["input_ids"]
    pixel_values = batch_dict.get("pixel_values")
    attention_mask = batch_dict.get("attention_mask")

    # The caller shifts: Qwen3-VL mRoPE/deepstack need the full sequence, as in `_vlm_hidden_states`.
    inputs = input_ids

    # Extras (e.g. image_grid_thw) pass through; `_unsloth_*` carriers do not.
    fwd_kwargs = {
        k: v for k, v in batch_dict.items()
        if k not in ("input_ids", "pixel_values", "attention_mask", "labels")
        and not k.startswith("_unsloth_")
        and v is not None
    }
    _apply_static_vlm_metadata(model, batch_dict, fwd_kwargs)
    fwd_kwargs = _trim_sequence_aligned_vlm_kwargs(fwd_kwargs, inputs.shape[1])
    # Always sent: 13 families declare `mask` without a default (None = their own).
    fwd_kwargs["mask"] = (
        attention_mask if _keeps_forwarded_mask(model) else None
    )
    shared_kv = _build_shared_kv_caches(model)
    if shared_kv is not None:
        fwd_kwargs["cache"] = shared_kv
    # gemma3n scales embeddings only on the ids path; without this rescale text embeddings train too small.
    scaled_embeds = None
    # Self-routed generation wrappers consume premerged embeddings, not pixels.
    if (_vlm_embed_scale(model) is not None
            or getattr(model, "language_model", None) is model):
        embed_result = model.get_input_embeddings(
            inputs,
            pixel_values,
            mask=fwd_kwargs.get("mask"),
            **{k: v for k, v in fwd_kwargs.items()
               if k not in ("mask", "cache")},
        )
        merged_embeds, embed_kwargs = _unpack_embed_result(
            embed_result, model, input_ids=inputs, attention_mask=attention_mask,
        )
        scaled_embeds = _apply_vlm_embed_scale(model, inputs, merged_embeds)
        # per_layer_inputs etc. come from the merge; do not recompute from ids.
        for key, value in embed_kwargs.items():
            fwd_kwargs.setdefault(key, value)
    if scaled_embeds is not None:
        # Not `model(...)`: mlx-vlm <= 0.4.4 re-embeds from ids there and drops `inputs_embeds`.
        output = _get_text_model(model)(
            inputs, inputs_embeds=scaled_embeds,
            **_drop_pair_token_type_ids(batch_dict, fwd_kwargs),
        )
    else:
        output = model(inputs, pixel_values=pixel_values, **fwd_kwargs)
    return _one_column_per_id(model, batch_dict, _model_logits(output))


def make_vlm_baseline_loss_fn(model=None, assistant_token_id=0,
                              ignore_token_ids=None):
    _image_token_ids = (
        ignore_token_ids
        if ignore_token_ids is not None
        else (_get_image_token_ids(model) if model is not None else None)
    )
    _assistant_token_id = assistant_token_id

    def loss_fn(model, batch_dict, return_correct=False):
        input_ids = batch_dict["input_ids"]
        attention_mask = batch_dict.get("attention_mask")
        labels = batch_dict.get("labels")
        logits = _vlm_forward_logits(model, batch_dict).astype(mx.float32)
        logits = logits[:, :-1, :]

        if labels is not None:
            targets = _normalize_cce_label_dtype(labels[:, 1:])
            targets = _mask_image_tokens(targets, _image_token_ids)
            # _apply_vlm_label_masks ignores assistant boundaries; mask here.
            targets = _mask_prompt_tokens(targets, _assistant_token_id)
            logits, targets = _align_logits_with_labels(logits, targets)
            if attention_mask is not None:
                length_mask = attention_mask[:, 1:][:, :targets.shape[1]]
            else:
                length_mask = mx.ones_like(targets, dtype=mx.float32)
            mask = mx.logical_and(targets != -100, length_mask).astype(mx.float32)
        else:
            # Raw ids: the int32 narrow could wrap wide invalid ids to -100 and hide them from the CCE check.
            target_source = batch_dict.get(_RAW_INPUT_IDS_FOR_LABELS, input_ids)
            targets = _normalize_cce_label_dtype(target_source[:, 1:])

            # Vision token injection can change seq length
            logits, targets = _align_logits_with_labels(logits, targets)

            if attention_mask is not None:
                length_mask = attention_mask[:, 1:]
                length_mask = length_mask[:, :targets.shape[1]]
            else:
                length_mask = mx.ones_like(targets, dtype=mx.float32)

            targets = _mask_image_tokens(targets, _image_token_ids)
            targets = _mask_prompt_tokens(targets, _assistant_token_id)
            mask = mx.where(
                targets == -100,
                mx.array(0, dtype=length_mask.dtype),
                length_mask,
            )

        # MLX cross_entropy has no ignore_index; the mask zeroes these positions.
        safe_targets = mx.where(
            targets == -100, mx.array(0, dtype=targets.dtype), targets,
        )
        ce = nn.losses.cross_entropy(logits, safe_targets) * mask
        ntoks = mask.sum()
        loss = ce.astype(mx.float32).sum() / _safe_token_denominator(ntoks)
        if return_correct:
            return loss, ntoks, _masked_correct(logits, safe_targets, mask)
        return loss, ntoks

    loss_fn._unsloth_cce_backend = "baseline-ce"
    loss_fn._unsloth_token_accuracy = True
    return loss_fn


# Forwarded only where `Model.__call__` does too, so both losses agree (stock gemma4_unified drops it).
_VLM_MM_TOKEN_TYPE_FORWARDING_MODEL_TYPES = frozenset({"gemma4", "gemma4_unified"})


@lru_cache(maxsize=None)
def _call_forwards_mm_token_type_ids(call):
    try:
        return "mm_token_type_ids" in inspect.getsource(call)
    except (OSError, TypeError):
        return False


def _drop_pair_token_type_ids(batch_dict, kwargs):
    """Gemma3 reads token_type_ids 1 as image and attends bidirectionally, leaking future answer tokens."""
    if not batch_dict.get("_unsloth_suffix_only_loss", False):
        return kwargs
    return {k: v for k, v in kwargs.items() if k != "token_type_ids"}


def _apply_static_vlm_metadata(model, batch_dict, kwargs):
    embedder = getattr(model, "get_input_embeddings", None)
    keys = getattr(embedder, "_unsloth_static_vlm_metadata", ())
    if getattr(embedder, "_unsloth_static_metadata_with_positions", False) and (
        not getattr(model, "training", False) or kwargs.get("position_ids") is None
    ):
        return
    if not keys:
        # Compile only: an unpatched tower still calls `.tolist()` on what it is handed.
        decision = getattr(model, "_unsloth_compile_decision", None)
        if decision is None or not getattr(decision, "enabled", False):
            return
        keys = _VLM_STATIC_METADATA_MODEL_TYPES.get(
            _mlx_vlm_canonical_model_type(
                _config_get(getattr(model, "config", None), "model_type")
            ),
            (),
        )
    static = batch_dict.get("_unsloth_static_vlm_metadata", {})
    for key in keys:
        if key in static:
            kwargs[key] = static[key]


def _unpack_embed_result(embed_result, model, input_ids=None, attention_mask=None):
    backbone_kwargs = {}
    if hasattr(embed_result, "inputs_embeds"):
        merged_embeds = embed_result.inputs_embeds
        if getattr(embed_result, "attention_mask_4d", None) is not None:
            model_type = _config_get(getattr(model, "config", None), "model_type")
            if model_type != "gemma3":
                backbone_kwargs["attention_mask_4d"] = embed_result.attention_mask_4d
        if getattr(embed_result, "position_ids", None) is not None:
            backbone_kwargs["position_ids"] = embed_result.position_ids
        if getattr(embed_result, "per_layer_inputs", None) is not None:
            backbone_kwargs["per_layer_inputs"] = embed_result.per_layer_inputs
        if getattr(embed_result, "visual_pos_masks", None) is not None:
            backbone_kwargs["visual_pos_masks"] = embed_result.visual_pos_masks
        if getattr(embed_result, "deepstack_visual_embeds", None) is not None:
            backbone_kwargs["deepstack_visual_embeds"] = embed_result.deepstack_visual_embeds
        if getattr(embed_result, "cross_attention_states", None) is not None:
            backbone_kwargs["cross_attention_states"] = embed_result.cross_attention_states
        if getattr(embed_result, "cross_attention_mask", None) is not None:
            backbone_kwargs["cross_attention_mask"] = embed_result.cross_attention_mask
        if getattr(embed_result, "full_text_row_masked_out_mask", None) is not None:
            backbone_kwargs["full_text_row_masked_out_mask"] = (
                embed_result.full_text_row_masked_out_mask
            )
        if getattr(embed_result, "decoder_inputs_embeds", None) is not None:
            backbone_kwargs["decoder_inputs_embeds"] = embed_result.decoder_inputs_embeds
        if getattr(embed_result, "attention_mask", None) is not None:
            backbone_kwargs["attention_mask"] = embed_result.attention_mask
    else:
        merged_embeds = embed_result

    lm = getattr(model, "language_model", None)
    if lm is not None and "position_ids" not in backbone_kwargs:
        pos_ids = getattr(lm, "_position_ids", None)
        if pos_ids is not None:
            backbone_kwargs["position_ids"] = pos_ids
        elif (hasattr(lm, "_position_ids") and input_ids is not None
              and callable(getattr(lm, "get_rope_index", None))):
            # The model owns the positional axes; a cached field alone says nothing about rank.
            pos_ids, _ = lm.get_rope_index(input_ids, attention_mask=attention_mask)
            backbone_kwargs["position_ids"] = pos_ids

    return merged_embeds, backbone_kwargs


def _get_backbone_embed_kwarg(backbone):
    # An override that only forwards **kwargs hides its parent's embeddings kwarg, so walk the MRO past it.
    calls = [klass.__dict__["__call__"] for klass in type(backbone).__mro__ if "__call__" in klass.__dict__]
    for call in calls or [getattr(backbone, "__call__", None)]:
        try:
            params = inspect.signature(call).parameters
        except (TypeError, ValueError):
            return None
        for name in ("inputs_embeds", "input_embeddings", "input_embeds"):
            if name in params and params[name].kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
            ):
                return name
        if not any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
            return None
    return None


def _filter_backbone_kwargs(backbone, kwargs):
    try:
        params = inspect.signature(backbone.__call__).parameters
    except (AttributeError, TypeError, ValueError):
        return kwargs
    if "image_mask" in params and "image_mask" not in kwargs:
        kwargs = dict(kwargs)
        kwargs["image_mask"] = kwargs.pop("visual_pos_masks", None)
    # Required backbone arguments this call lacks (MiniCPM5's cache, capture_layers) take None.
    required = [
        name for name, param in list(params.items())[1:]
        if param.default is inspect.Parameter.empty and name not in kwargs
        and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]
    if required:
        kwargs = {**kwargs, **dict.fromkeys(required)}
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return kwargs
    allowed = set(params)
    return {k: v for k, v in kwargs.items() if k in allowed}


# Backbone inputs the per-row mixers or the mask builders read; they stay padded.
_PADDING_FREE_VLM_ROW_KWARGS = frozenset(("position_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"))


def _padding_free_vlm_inputs(inputs, embeds, kwargs, layout):
    shape = (layout.num_rows, layout.span)
    if embeds is None or embeds.shape[:2] != shape or inputs.shape != shape:
        raise NotImplementedError("Unsloth MLX: padding-free needs one merged embedding per input token.")

    def flat(a):
        return mx.take(a.reshape(shape[0] * shape[1], *a.shape[2:]), layout.slots, axis=0)[None]

    kwargs = dict(kwargs)
    if kwargs.get("per_layer_inputs") is not None:
        kwargs["per_layer_inputs"] = flat(kwargs["per_layer_inputs"])
    unknown = sorted(k for k, v in kwargs.items()
                     if v is not None and k != "per_layer_inputs" and k not in _PADDING_FREE_VLM_ROW_KWARGS)
    if unknown:
        raise NotImplementedError(f"Unsloth MLX: padding-free cannot place the backbone inputs {unknown}.")
    return flat(inputs), flat(embeds), kwargs


def _vlm_hidden_states(model, batch_dict, cache=None):
    """Pre-lm_head hidden states, for the flat stream's tokens in a padding-free scope; vision and merge run padded."""
    input_ids = batch_dict["input_ids"]
    pixel_values = batch_dict.get("pixel_values")
    attention_mask = batch_dict.get("attention_mask")

    # The full sequence; the caller shifts it.
    inputs = input_ids
    fwd_attn_mask = attention_mask

    use_collated_position_ids = bool(
        batch_dict.get("_unsloth_collated_position_ids")
    )
    extra_kwargs = {
        k: v for k, v in batch_dict.items()
        if k not in ("input_ids", "pixel_values", "attention_mask", "labels")
        and not k.startswith("_unsloth_")
        and v is not None
    }
    _apply_static_vlm_metadata(model, batch_dict, extra_kwargs)
    extra_kwargs = _trim_sequence_aligned_vlm_kwargs(extra_kwargs, inputs.shape[1])

    backbone = _get_text_backbone(model)
    if (_get_encoder_decoder_backbone(model) is not None
            or (backbone is not None and _get_backbone_embed_kwarg(backbone) is None)):
        merged_embeds = None
        backbone_kwargs = dict(extra_kwargs, pixel_values=pixel_values)
        backbone_kwargs["mask"] = (
            fwd_attn_mask if _keeps_forwarded_mask(model) else None
        )
    else:
        embed_result = model.get_input_embeddings(
            inputs,
            pixel_values,
            mask=fwd_attn_mask,
            **extra_kwargs,
        )
        merged_embeds, backbone_kwargs = _unpack_embed_result(
            embed_result, model, input_ids=inputs, attention_mask=attention_mask,
        )
        merged_embeds = _apply_vlm_embed_scale(model, inputs, merged_embeds)
    # Collated mRoPE ids match CUDA; recomputing them in the embedder changes the Qwen3-VL loss.
    if use_collated_position_ids and "position_ids" in extra_kwargs:
        backbone_kwargs["position_ids"] = extra_kwargs["position_ids"]
    if "token_type_ids" in _drop_pair_token_type_ids(batch_dict, extra_kwargs):
        backbone_kwargs["token_type_ids"] = extra_kwargs["token_type_ids"]
        if attention_mask is not None:
            backbone_kwargs["attention_mask"] = attention_mask
    if (
        "mm_token_type_ids" in extra_kwargs
        and _config_get(getattr(model, "config", None), "model_type")
        in _VLM_MM_TOKEN_TYPE_FORWARDING_MODEL_TYPES
        and _call_forwards_mm_token_type_ids(getattr(type(model), "__call__", None))
    ):
        backbone_kwargs["mm_token_type_ids"] = extra_kwargs["mm_token_type_ids"]

    shared_kv = _build_shared_kv_caches(model) if cache is None else cache
    if shared_kv is not None:
        backbone_kwargs["cache"] = shared_kv
    layout = _PADDING_FREE_LAYOUT.get()
    # Mirrors mlx-vlm 0.8.5's Gemma 3 call: padding_mask keeps left padding out of attention.
    mirrors_model_call = (merged_embeds is not None and "token_type_ids" not in backbone_kwargs
                          and _keeps_forwarded_mask(model))
    backbone_params = inspect.signature(getattr(_get_text_backbone(model), "__call__", None) or (lambda: None)).parameters
    if mirrors_model_call and layout is None and fwd_attn_mask is not None and "padding_mask" in backbone_params:
        backbone_kwargs["padding_mask"] = fwd_attn_mask
    if layout is not None:
        inputs, merged_embeds, backbone_kwargs = _padding_free_vlm_inputs(
            inputs, merged_embeds, backbone_kwargs, layout)
    if mirrors_model_call and "has_image_tokens" in backbone_params:
        backbone_kwargs["has_image_tokens"] = pixel_values is not None

    return _one_column_per_id(model, batch_dict, _forward_text_hidden_states(
        model,
        inputs,
        inputs_embeds=merged_embeds,
        **backbone_kwargs,
    ))


def _qwen35_image_features(model, pixels, inputs):
    tower = model.vision_tower
    return tower(pixels.astype(tower.patch_embed.proj.weight.dtype), inputs["image_grid_thw"])[0]


def _gemma4_image_features(model, pixels, inputs):
    return model.embed_vision(model.vision_tower(pixels, inputs.get("image_position_ids")))


# Families whose embedder takes cached_image_features; Qwen3-VL is absent: that path drops its deepstack.
_VLM_IMAGE_ENCODERS = {
    "qwen3_5": (_qwen35_image_features, ("image_grid_thw",), ("vision_tower",)),
    "qwen3_5_moe": (_qwen35_image_features, ("image_grid_thw",), ("vision_tower",)),
    "gemma4": (_gemma4_image_features, ("image_position_ids",), ("vision_tower", "embed_vision")),
}


_VLMImageEncoder = collections.namedtuple("_VLMImageEncoder", ("encode", "keys", "modules", "module_ids"))


def _vlm_image_encoder(model):
    entry = _VLM_IMAGE_ENCODERS.get(_mlx_vlm_canonical_model_type(
        _config_get(getattr(model, "config", None), "model_type")
    ))
    if entry is None:
        return None
    modules = tuple(getattr(model, name, None) for name in entry[2])
    if any(module is None for module in modules):
        return None
    children = [child for module in modules for _, child in module.named_modules()]
    if any(
        # Each copy and pass would draw its own mask.
        child.training and type(child).__name__.endswith("Dropout") and _get_mlx_dropout_probability(child) > 0
        for child in children
    ):
        return None
    return _VLMImageEncoder(entry[0], entry[1], modules, frozenset(map(id, children)))


def _vlm_image_features(model, batch_dict, copies=1):
    """Features of images repeated `copies` times from one tower run; None when there is no cached path."""
    encoder = _vlm_image_encoder(model)
    pixels = batch_dict.get("pixel_values")
    if encoder is None or pixels is None or batch_dict.get("pixel_values_videos") is not None:
        return None
    encode, keys = encoder.encode, encoder.keys
    inputs = {k: v for k, v in batch_dict.items() if not k.startswith("_unsloth_") and v is not None}
    _apply_static_vlm_metadata(model, batch_dict, inputs)

    def first(value):
        size = value.shape[0] if hasattr(value, "shape") else len(value)
        return None if size % copies else value[:size // copies]

    parts = {key: first(inputs[key]) for key in keys if key in inputs}
    pixels = first(pixels)
    if pixels is None or any(part is None for part in parts.values()):
        return None
    features = encode(model, pixels, parts)
    return mx.concatenate([features] * copies, axis=-2) if copies > 1 else features


def _vlm_cce_forward(model, batch_dict, image_token_ids=None,
                     assistant_token_id=0):
    input_ids = batch_dict["input_ids"]
    attention_mask = batch_dict.get("attention_mask")
    labels = batch_dict.get("labels")
    layout = _PADDING_FREE_LAYOUT.get()
    hidden = _vlm_hidden_states(model, batch_dict)
    if layout is None:
        hidden = hidden[:, :-1, :]

    if labels is not None:
        targets = labels[:, 1:]
        masked_targets = _mask_image_tokens(targets, image_token_ids)
        if attention_mask is not None:
            length_mask = attention_mask[:, 1:][:, :masked_targets.shape[1]]
        else:
            length_mask = mx.ones_like(masked_targets, dtype=mx.bool_)
        masked_targets = mx.where(
            mx.logical_and(masked_targets != -100, length_mask),
            masked_targets,
            -100,
        )
        # Completion-only masking; _apply_vlm_label_masks doesn't do this.
        masked_targets = _mask_prompt_tokens(masked_targets, assistant_token_id)
        ntoks = (masked_targets != -100).sum()
    else:
        # Raw ids: the int32 narrow could wrap wide invalid ids to -100 and hide them from the CCE check.
        target_source = batch_dict.get(_RAW_INPUT_IDS_FOR_LABELS, input_ids)
        targets = _normalize_cce_label_dtype(target_source[:, 1:])

        if attention_mask is not None:
            length_mask = attention_mask[:, 1:][:, :targets.shape[1]]
        else:
            length_mask = mx.ones_like(targets, dtype=mx.float32)

        ignore = mx.array(-100, dtype=targets.dtype)
        masked_targets = mx.where(length_mask, targets, ignore)

        masked_targets = _mask_image_tokens(masked_targets, image_token_ids)
        masked_targets = _mask_prompt_tokens(masked_targets, assistant_token_id)

        ntoks = (masked_targets != -100).sum()

    if layout is not None:
        # Each flat token predicts its row's next token; a row's last token, pad and dummy slots carry -100.
        masked_targets = mx.pad(masked_targets, ((0, 0), (0, 1)), constant_values=-100)
        return hidden, mx.take(masked_targets.reshape(-1), layout.slots)[None], ntoks

    # Vision token injection changes the sequence length.
    h_seq, t_seq = hidden.shape[1], masked_targets.shape[1]
    if h_seq > t_seq:
        hidden = hidden[:, :t_seq, :]
    elif t_seq > h_seq:
        masked_targets = masked_targets[:, :h_seq]
        ntoks = (masked_targets != -100).sum()

    return hidden, masked_targets, ntoks


def _config_get(config, key, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _multimodal_config(config):
    # Qwen3-Omni keeps its multimodal settings under the thinker.
    return _config_get(config, "thinker_config", None) or config


def _config_to_mapping(config):
    if isinstance(config, dict):
        return config
    if config is None:
        return {}
    return {
        key: getattr(config, key)
        for key in dir(config)
        if not key.startswith("_") and not callable(getattr(config, key))
    }


def _phi4mm_token_ids(config):
    """Phi-4-multimodal's config.json declares no image or audio token id, so read mlx-vlm's dataclass defaults."""
    image_id = _config_get(config, "image_token_index")
    audio_id = _config_get(config, "audio_token_index")
    if image_id is None or audio_id is None:
        from mlx_vlm.models.phi4mm.config import ModelConfig as _Phi4MMConfig

        fields = _Phi4MMConfig.__dataclass_fields__
        if image_id is None:
            image_id = fields["image_token_index"].default
        if audio_id is None:
            audio_id = fields["audio_token_index"].default
    return int(image_id), int(audio_id)


def _normalize_grid_thw(grid_thw):
    if grid_thw is None:
        return None
    if isinstance(grid_thw, mx.array):
        grid_thw = grid_thw.tolist()
    elif hasattr(grid_thw, "tolist"):
        grid_thw = grid_thw.tolist()

    normalized = []
    for item in grid_thw:
        if hasattr(item, "tolist"):
            item = item.tolist()
        normalized.append(tuple(int(x) for x in item))
    return tuple(normalized)


MLX_VLM_FAMILY_ALIASES = {"qwen4_moe": "qwen4_exp"}


def _mlx_vlm_canonical_model_type(model_type):
    """Resolve exactly the module spelling mlx-vlm imports, including hyphens."""
    if not model_type:
        return ""
    name = str(model_type).lower()
    try:
        from mlx_vlm.utils import MODEL_REMAPPING
        name = MODEL_REMAPPING.get(name, name)
    except Exception:
        pass
    return name


# Families whose mlx-vlm code needs the vision grid as an array; others keep a tuple mx.compile will not trace.
_VLM_ARRAY_GRID_MODEL_TYPES = frozenset({
    "glm4v",
    "glm_ocr",
    "muse_glimmer",
    "glm5_next",
})


# mlx-vlm embedders that never read `pixel_values_videos`, so clips would train as plain text.
_VLM_TEXT_ONLY_EMBEDDER_MODEL_TYPES = {
    "glm4v",
    "glm4v_moe",
    "ernie4_5_moe_vl",
    "paddleocr_vl",
}

# Upstream embedders that encode images and videos in one forward.
_VLM_MIXED_MEDIA_MODEL_TYPES = {"gemma4"}


def _vlm_encodes_both_media(model_type):
    if model_type in _VLM_MIXED_MEDIA_MODEL_TYPES:
        return True
    model_cls = getattr(sys.modules.get(f"mlx_vlm.models.{model_type}"), "Model", None)
    embedder = getattr(model_cls, "get_input_embeddings", None)
    return getattr(embedder, "_unsloth_mixed_media", False)


# Towers that read these keys on the host, where mx.compile would pass a tracer, get Python values.
_VLM_STATIC_METADATA_MODEL_TYPES = {
    # Its embedder reads only the image grid; there is no video pixel path.
    "dots_ocr": ("image_grid_thw",),
    "minimax_m3_vl": ("image_grid_thw", "video_grid_thw"),
    "muse_glimmer": ("image_grid_thw", "video_grid_thw"),
    "kimi_k3": ("grid_thws", "image_grid_hws", "video_grid_hws"),
    "ernie4_5_moe_vl": ("image_grid_thw", "video_grid_thw"),
    "glm5_next": ("image_grid_thw", "video_grid_thw"),
    # One `_as_grid_list` call reads whichever of the two the batch carries.
    "mage_vl": ("image_grid_thw", "video_grid_thw"),
    # Pixtral's vision tower, which mistral3 and mistral4 checkpoints also load.
    "mistral3": ("image_sizes",),
    "mistral5": ("image_sizes",),
    "pixtral": ("image_sizes",),
}


def _normalize_size_tuples(values):
    if values is None:
        return None
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        return tuple(_normalize_size_tuples(item) for item in values)
    return int(values)


def _normalize_int_tuple(values):
    if values is None:
        return None
    if isinstance(values, mx.array):
        values = values.tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    return tuple(int(x) for x in values)


def _normalize_numpy_cce_labels(labels):
    """np.uint64 above 2**63-1 overflows int64, so it maps to an invalid 1<<62 sentinel, not ignore_index -100."""
    labels_np = np.asarray(labels)
    if labels_np.dtype == np.uint64:
        overflow_mask = labels_np > np.uint64((1 << 63) - 1)
        return np.where(
            overflow_mask,
            np.int64(1 << 62),
            labels_np.astype(np.int64),
        )
    if np.issubdtype(labels_np.dtype, np.unsignedinteger):
        return labels_np.astype(np.int64)
    return labels_np


def _expand_image_token_sequences(
    input_ids,
    attention_mask,
    image_token_id,
    repeat_count,
    labels=None,
):
    input_ids_np = np.asarray(input_ids)
    attention_mask_np = (
        np.asarray(attention_mask)
        if attention_mask is not None
        else np.ones_like(input_ids_np, dtype=np.int32)
    )
    labels_np = _normalize_numpy_cce_labels(labels) if labels is not None else None

    expanded_ids = []
    expanded_masks = []
    expanded_labels = [] if labels_np is not None else None
    max_len = 0
    for row_idx, (row_ids, row_mask) in enumerate(zip(input_ids_np, attention_mask_np)):
        new_ids = []
        new_mask = []
        new_labels = [] if labels_np is not None else None
        row_labels_list = labels_np[row_idx].tolist() if labels_np is not None else None
        for pos, (token_id, mask_value) in enumerate(zip(row_ids.tolist(), row_mask.tolist())):
            if int(token_id) == int(image_token_id):
                new_ids.extend([int(image_token_id)] * int(repeat_count))
                new_mask.extend([int(mask_value)] * int(repeat_count))
                if new_labels is not None:
                    new_labels.extend([-100] * int(repeat_count))
            else:
                new_ids.append(int(token_id))
                new_mask.append(int(mask_value))
                if new_labels is not None:
                    new_labels.append(int(row_labels_list[pos]))
        expanded_ids.append(new_ids)
        expanded_masks.append(new_mask)
        if expanded_labels is not None:
            expanded_labels.append(new_labels)
        max_len = max(max_len, len(new_ids))

    padded_ids = np.zeros((len(expanded_ids), max_len), dtype=np.int32)
    padded_masks = np.zeros((len(expanded_masks), max_len), dtype=np.int32)
    # int64 so wide invalid labels survive until the runtime CCE validity check.
    padded_labels = (
        np.full((len(expanded_labels), max_len), -100, dtype=np.int64)
        if expanded_labels is not None else None
    )
    for row_idx, (row_ids, row_mask) in enumerate(zip(expanded_ids, expanded_masks)):
        row_len = len(row_ids)
        padded_ids[row_idx, :row_len] = row_ids
        padded_masks[row_idx, :row_len] = row_mask
        if padded_labels is not None:
            padded_labels[row_idx, :row_len] = expanded_labels[row_idx]

    if padded_labels is not None:
        return mx.array(padded_ids), mx.array(padded_masks), mx.array(padded_labels)
    return mx.array(padded_ids), mx.array(padded_masks)


def _expand_token_runs(
    input_ids,
    attention_mask,
    replacements_by_batch,
    labels=None,
):
    input_ids_np = np.asarray(input_ids)
    attention_mask_np = (
        np.asarray(attention_mask)
        if attention_mask is not None
        else np.ones_like(input_ids_np, dtype=np.int32)
    )
    labels_np = _normalize_numpy_cce_labels(labels) if labels is not None else None

    expanded_ids = []
    expanded_masks = []
    expanded_labels = [] if labels_np is not None else None
    max_len = 0
    for row_idx, (row_ids, row_mask, replacements) in enumerate(zip(
        input_ids_np,
        attention_mask_np,
        replacements_by_batch,
    )):
        replacements = sorted(replacements, key=lambda item: item[0])
        new_ids = []
        new_mask = []
        new_labels = [] if labels_np is not None else None
        row_labels_list = labels_np[row_idx].tolist() if labels_np is not None else None
        prev = 0
        row_ids_list = row_ids.tolist()
        row_mask_list = row_mask.tolist()
        for start, end, token_id, repeat in replacements:
            start = int(start)
            end = int(end)
            repeat = int(repeat)
            if start > prev:
                new_ids.extend(row_ids_list[prev:start])
                new_mask.extend(row_mask_list[prev:start])
                if new_labels is not None:
                    new_labels.extend(row_labels_list[prev:start])
            new_ids.extend([int(token_id)] * repeat)
            fill_mask = int(row_mask_list[start]) if start < len(row_mask_list) else 1
            new_mask.extend([fill_mask] * repeat)
            if new_labels is not None:
                new_labels.extend([-100] * repeat)
            prev = end
        if prev < len(row_ids_list):
            new_ids.extend(row_ids_list[prev:])
            new_mask.extend(row_mask_list[prev:])
            if new_labels is not None:
                new_labels.extend(row_labels_list[prev:])
        expanded_ids.append(new_ids)
        expanded_masks.append(new_mask)
        if expanded_labels is not None:
            expanded_labels.append(new_labels)
        max_len = max(max_len, len(new_ids))

    padded_ids = np.zeros((len(expanded_ids), max_len), dtype=np.int32)
    padded_masks = np.zeros((len(expanded_masks), max_len), dtype=np.int32)
    # int64 so wide invalid labels survive expansion without OverflowError.
    padded_labels = (
        np.full((len(expanded_labels), max_len), -100, dtype=np.int64)
        if expanded_labels is not None else None
    )
    for row_idx, (row_ids, row_mask) in enumerate(zip(expanded_ids, expanded_masks)):
        row_len = len(row_ids)
        padded_ids[row_idx, :row_len] = row_ids
        padded_masks[row_idx, :row_len] = row_mask
        if padded_labels is not None:
            padded_labels[row_idx, :row_len] = expanded_labels[row_idx]

    if padded_labels is not None:
        return mx.array(padded_ids), mx.array(padded_masks), mx.array(padded_labels)
    return mx.array(padded_ids), mx.array(padded_masks)


def _build_qwen_position_ids(
    input_ids,
    attention_mask,
    image_grid_thw,
    video_grid_thw,
    image_token_id,
    video_token_id,
    spatial_merge_size,
    video_time_intervals=None,
):
    batch_size, seq_length = input_ids.shape
    position_ids = np.ones((3, batch_size, seq_length), dtype=np.int32)

    image_grids = list(image_grid_thw or ())
    video_grids = list(video_grid_thw or ())
    image_index = 0
    video_index = 0

    for batch_idx in range(batch_size):
        valid_len = (
            int(attention_mask[batch_idx].sum())
            if attention_mask is not None
            else seq_length
        )
        tokens = input_ids[batch_idx, :valid_len].tolist()
        if valid_len == 0:
            continue

        llm_pos_ids_list = []
        st = 0

        while st < valid_len:
            try:
                ed_image = tokens.index(image_token_id, st)
            except ValueError:
                ed_image = valid_len + 1

            try:
                ed_video = tokens.index(video_token_id, st)
            except ValueError:
                ed_video = valid_len + 1

            ed = min(ed_image, ed_video)
            if ed > valid_len:
                text_len = valid_len - st
                if text_len > 0:
                    start_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
                    text_ids = np.broadcast_to(
                        np.arange(text_len, dtype=np.int32)[None, :],
                        (3, text_len),
                    )
                    llm_pos_ids_list.append(text_ids + start_idx)
                break

            text_len = ed - st
            start_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            if text_len > 0:
                text_ids = np.broadcast_to(
                    np.arange(text_len, dtype=np.int32)[None, :],
                    (3, text_len),
                )
                llm_pos_ids_list.append(text_ids + start_idx)
                start_idx += text_len

            time_interval = 1
            if ed_image < ed_video:
                t, h, w = image_grids[image_index]
                image_index += 1
            else:
                t, h, w = video_grids[video_index]
                if video_time_intervals is not None:
                    time_interval = video_time_intervals[video_index]
                video_index += 1

            llm_grid_t = int(t)
            llm_grid_h = int(h) // spatial_merge_size
            llm_grid_w = int(w) // spatial_merge_size

            # In float32 and truncated per frame, as mlx-vlm does: float64 lands a frame lower for some rates.
            t_index = np.broadcast_to(
                (np.arange(llm_grid_t, dtype=np.float32) * np.float32(time_interval)).astype(np.int32)[:, None],
                (llm_grid_t, llm_grid_h * llm_grid_w),
            ).reshape(-1)
            h_index = np.broadcast_to(
                np.arange(llm_grid_h, dtype=np.int32)[None, :, None],
                (llm_grid_t, llm_grid_h, llm_grid_w),
            ).reshape(-1)
            w_index = np.broadcast_to(
                np.arange(llm_grid_w, dtype=np.int32)[None, None, :],
                (llm_grid_t, llm_grid_h, llm_grid_w),
            ).reshape(-1)
            llm_pos_ids_list.append(
                np.stack([t_index, h_index, w_index], axis=0) + start_idx
            )
            st = ed + (llm_grid_t * llm_grid_h * llm_grid_w)

        if llm_pos_ids_list:
            batch_positions = np.concatenate(llm_pos_ids_list, axis=1)
            batch_positions = batch_positions[:, :valid_len]
        else:
            batch_positions = np.broadcast_to(
                np.arange(valid_len, dtype=np.int32)[None, :],
                (3, valid_len),
            )

        position_ids[:, batch_idx, :valid_len] = batch_positions

    return mx.array(position_ids)


def _build_glm_ocr_position_ids(
    input_ids,
    attention_mask,
    image_grid_thw,
    video_grid_thw,
    image_start_token_id,
    image_token_id,
    video_token_id,
    spatial_merge_size,
):
    batch_size, seq_length = input_ids.shape
    position_ids = np.ones((3, batch_size, seq_length), dtype=np.int32)

    image_grids = list(image_grid_thw or ())
    video_grids = list(video_grid_thw or ())
    image_index = 0
    video_index = 0

    for batch_idx in range(batch_size):
        valid_len = (
            int(attention_mask[batch_idx].sum())
            if attention_mask is not None
            else seq_length
        )
        tokens = input_ids[batch_idx, :valid_len].tolist()
        if valid_len == 0:
            continue

        masked_tokens = tokens[:]
        llm_pos_ids_list = []
        st = 0

        try:
            vision_start_index = masked_tokens.index(image_start_token_id)
            vision_token = (
                masked_tokens[vision_start_index + 1]
                if vision_start_index + 1 < len(masked_tokens)
                else None
            )
            image_nums = sum(
                masked_tokens[idx + 1] == image_token_id
                for idx, token in enumerate(masked_tokens[:-1])
                if token == image_start_token_id
            )
            video_nums = int(vision_token == video_token_id)
        except ValueError:
            image_nums = 0
            video_nums = 0

        remain_images = image_nums
        remain_videos = video_nums

        for _ in range(image_nums + video_nums):
            try:
                ed_image = masked_tokens.index(image_token_id, st) if remain_images > 0 else valid_len + 1
            except ValueError:
                ed_image = valid_len + 1
            try:
                ed_video = masked_tokens.index(video_token_id, st) if remain_videos > 0 else valid_len + 1
            except ValueError:
                ed_video = valid_len + 1

            if ed_image < ed_video:
                t, h, w = image_grids[image_index]
                image_index += 1
                remain_images -= 1
                ed = ed_image
            else:
                t, h, w = video_grids[video_index]
                video_index += 1
                remain_videos -= 1
                ed = ed_video

            llm_grid_t = int(t)
            llm_grid_h = int(h) // spatial_merge_size
            llm_grid_w = int(w) // spatial_merge_size

            text_len = ed - st
            start_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            if text_len > 0:
                text_ids = np.broadcast_to(
                    np.arange(text_len, dtype=np.int32)[None, :],
                    (3, text_len),
                )
                llm_pos_ids_list.append(text_ids + start_idx)
                start_idx += text_len

            t_index = np.broadcast_to(
                np.arange(llm_grid_t, dtype=np.int32)[:, None],
                (llm_grid_t, llm_grid_h * llm_grid_w),
            ).reshape(-1)
            h_index = np.broadcast_to(
                np.arange(llm_grid_h, dtype=np.int32)[None, :, None],
                (llm_grid_t, llm_grid_h, llm_grid_w),
            ).reshape(-1)
            w_index = np.broadcast_to(
                np.arange(llm_grid_w, dtype=np.int32)[None, None, :],
                (llm_grid_t, llm_grid_h, llm_grid_w),
            ).reshape(-1)

            llm_pos_ids_list.append(
                np.stack([t_index, h_index, w_index], axis=0) + start_idx
            )
            st = ed + (llm_grid_t * llm_grid_h * llm_grid_w)

        if st < valid_len:
            start_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
            text_len = valid_len - st
            text_ids = np.broadcast_to(
                np.arange(text_len, dtype=np.int32)[None, :],
                (3, text_len),
            )
            llm_pos_ids_list.append(text_ids + start_idx)

        if llm_pos_ids_list:
            batch_positions = np.concatenate(llm_pos_ids_list, axis=1)
            batch_positions = batch_positions[:, :valid_len]
        else:
            batch_positions = np.broadcast_to(
                np.arange(valid_len, dtype=np.int32)[None, :],
                (3, valid_len),
            )

        position_ids[:, batch_idx, :valid_len] = batch_positions

    return mx.array(position_ids)


_RAW_INPUT_IDS_FOR_LABELS = "_unsloth_raw_input_ids_for_labels"

# Only these are padded; any other array sharing an extent declines the batch.
_VLM_WIDTH_PADDABLE_KEYS = {
    "input_ids": "pad",
    "attention_mask": 0,
    "labels": -100,
    _RAW_INPUT_IDS_FOR_LABELS: "pad",
    "token_type_ids": 0,
    "mm_token_type_ids": 0,
}
# Width-derived arrays generated AFTER width finalization (sequence axis last).
_VLM_WIDTH_GENERATED_KEYS = ("position_ids",)
_VLM_QWEN_FRAME_SPLIT_MODEL_TYPES = frozenset({
    "qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4", "qwen4_moe", "prism_hadamard_qwen35",
})

_VLM_QWEN_POSITION_MODEL_TYPES = frozenset({
    "qwen2_vl",
    "qwen2_5_vl",
    "paddleocr_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4_exp",
    "qwen4",
    "qwen4_moe",
    "prism_hadamard_qwen35",
    # Their upstream `get_rope_index` computes the same positions.
    "qwen3_omni_moe",
    "glm4v",
    "glm4v_moe",
})
_VLM_POSITION_GENERATING_MODEL_TYPES = (
    _VLM_QWEN_POSITION_MODEL_TYPES | {"glm_ocr"}
)


def _vlm_pipeline_disposable_keys(config):
    """Keys the position phase overwrites, so they can neither decline a batch nor forbid extents."""
    model_type = _config_get(config, "model_type")
    if model_type in _VLM_POSITION_GENERATING_MODEL_TYPES:
        return frozenset(("position_ids",))
    if model_type == "phi3_v":
        return frozenset(("image_positions",))
    return frozenset()


def _vlm_width_survey(batch_dict, disposable_keys=None):
    """Returns (text_width, symbolic_axes, padable, forbidden); planned widths must avoid forbidden extents."""
    if not _MX_ARRAY_CAPTURES_VALID:
        return None, None, False, frozenset()

    def dims_of(value):
        return tuple(
            int(dim)
            for dim in _MX_ARRAY_SHAPE.__get__(value, _MX_ARRAY_TYPE)
        )

    input_ids = batch_dict.get("input_ids")
    if type(input_ids) is not _MX_ARRAY_TYPE:
        return None, None, False, frozenset()
    ids_shape = dims_of(input_ids)
    if len(ids_shape) != 2:
        return None, None, False, frozenset()
    width = ids_shape[1]
    if disposable_keys is None:
        disposable_keys = frozenset()
    axes = {}
    forbidden = set()
    declined = False

    def visit_untouched(node):
        nonlocal declined
        if declined:
            return
        # Dispatch on raw runtime types like the family serializer, since __class__ can lie.
        node_type = type(node)
        if node_type is _MX_ARRAY_TYPE:
            extents = dims_of(node)
            forbidden.update(extents)
            if width in extents:
                declined = True
            return
        if issubclass(node_type, dict):
            for value in dict.values(node):
                visit_untouched(value)
            return
        if issubclass(node_type, Mapping):
            declined = True
            return
        if issubclass(node_type, (list, tuple)):
            if issubclass(node_type, tuple) and node_type is not tuple:
                # The serializer marks tuple subclasses unstable; agree with it.
                declined = True
                return
            walk = (
                list.__iter__(node)
                if issubclass(node_type, list)
                else tuple.__iter__(node)
            )
            for item in walk:
                visit_untouched(item)
            return
        if node_type is bool or node_type is float or node_type is str:
            return
        if node_type is int:
            # Out-of-int64 constants are opaque to mx.compile, so they cannot pad.
            if -(2 ** 63) <= node < 2 ** 63:
                return
            declined = True
            return
        if node is None:
            return
        declined = True

    for key, value in dict.items(batch_dict):
        if key in _VLM_WIDTH_PADDABLE_KEYS and type(value) is _MX_ARRAY_TYPE:
            value_dims = dims_of(value)
            if len(value_dims) == 2 and value_dims[1] == width:
                axes[(key,)] = 1
            elif width in value_dims:
                declined = True
            else:
                forbidden.update(value_dims)
            continue
        if key in disposable_keys:
            # The position phase rebuilds this key, so it neither declines the batch nor forbids extents.
            if (
                key in _VLM_WIDTH_GENERATED_KEYS
                and type(value) is _MX_ARRAY_TYPE
            ):
                value_dims = dims_of(value)
                if value_dims and value_dims[-1] == width:
                    axes[(key,)] = len(value_dims) - 1
            continue
        visit_untouched(value)
    if declined:
        return width, None, False, frozenset(forbidden)
    attention_mask = batch_dict.get("attention_mask")
    if type(attention_mask) is _MX_ARRAY_TYPE and (
        len(dims_of(attention_mask)) == 2
    ):
        mask_np = np.asarray(attention_mask)
        for row in (mask_np != 0).astype(np.int8):
            content = int(row.sum())
            if content and not bool(row[:content].all()):
                return width, None, False, frozenset(forbidden)
    return width, axes, True, frozenset(forbidden)


def _finalize_vlm_batch_width(
    batch_dict, target_width, pad_token_id, disposable_keys=None,
):
    """Call after expansion and masking but before width-derived sidecars; declined batches pass through unpadded."""
    width, _axes, padable, forbidden = _vlm_width_survey(
        batch_dict, disposable_keys=disposable_keys,
    )
    if not padable:
        return batch_dict
    target_width = operator.index(target_width)
    context_limit = batch_dict.get("_unsloth_image_context_limit")
    if context_limit is not None and target_width > context_limit:
        raise ValueError(
            f"Unsloth MLX: padded image batch width {target_width} exceeds "
            f"the model context limit {context_limit}."
        )
    if target_width < width:
        raise ValueError(
            f"Unsloth MLX: VLM width plan endpoint {target_width} is below "
            f"this batch's prepared width {width}; endpoints must cover "
            f"every member batch."
        )
    if target_width == width:
        return batch_dict
    if target_width in forbidden:
        raise ValueError(
            f"Unsloth MLX: VLM width plan endpoint {target_width} collides "
            f"with an extent of an array the pipeline does not pad; "
            f"endpoints must avoid every member batch's untouched extents."
        )
    for key, pad_value in _VLM_WIDTH_PADDABLE_KEYS.items():
        value = batch_dict.get(key)
        # Read metadata through the captured descriptors, so a patched property cannot skip a pad.
        if type(value) is not _MX_ARRAY_TYPE:
            continue
        value_shape = tuple(
            int(dim) for dim in _MX_ARRAY_SHAPE.__get__(value, _MX_ARRAY_TYPE)
        )
        if len(value_shape) != 2 or value_shape[1] != width:
            continue
        fill = pad_token_id if pad_value == "pad" else pad_value
        if fill is None:
            raise ValueError(
                "Unsloth MLX: a tokenizer pad id is required to pad "
                f"'{key}' to a planned width."
            )
        tail = mx.full(
            (value_shape[0], target_width - width),
            fill,
            dtype=_MX_ARRAY_DTYPE.__get__(value, _MX_ARRAY_TYPE),
        )
        batch_dict[key] = mx.concatenate([value, tail], axis=1)
    return batch_dict


def _prepare_vlm_batch_for_compile(batch_dict, config, phase=None):
    """"content" may rebuild text arrays; "positions" needs the final text width; None runs both."""
    if phase is None:
        batch_dict = _prepare_vlm_batch_for_compile(
            batch_dict, config, phase="content",
        )
        return _prepare_vlm_batch_for_compile(
            batch_dict, config, phase="positions",
        )
    if phase == "positions":
        return _vlm_positions_for_compile(batch_dict, config)
    if phase != "content":
        raise ValueError(f"unknown VLM prepare phase: {phase!r}")
    validate_legacy_image_batch(batch_dict)
    # This marker is pipeline-private: processor output carrying it would misclassify foreign position ids.
    batch_dict.pop("_unsloth_collated_position_ids", None)
    model_type = _config_get(config, "model_type")
    vision_config = _config_to_mapping(_config_get(config, "vision_config", {}))

    image_grid_thw = _normalize_grid_thw(batch_dict.get("image_grid_thw"))
    video_grid_thw = _normalize_grid_thw(batch_dict.get("video_grid_thw"))
    # Kimi's processor names this metadata differently and emits two-element rows for stills.
    grid_thws = _normalize_grid_thw(batch_dict.get("grid_thws"))
    image_grid_hws = _normalize_grid_thw(batch_dict.get("image_grid_hws"))
    video_grid_hws = _normalize_grid_thw(batch_dict.get("video_grid_hws"))
    image_sizes = _normalize_size_tuples(batch_dict.get("image_sizes"))
    spatial_shapes = _normalize_size_tuples(batch_dict.get("spatial_shapes"))
    images_spatial_crop = _normalize_size_tuples(batch_dict.get("images_spatial_crop"))
    audio_embed_sizes = _normalize_int_tuple(batch_dict.get("audio_embed_sizes"))
    # Resolved, not raw: an aliased config is routed to the canonical family's tower.
    grid_as_array = (
        _mlx_vlm_canonical_model_type(model_type) in _VLM_ARRAY_GRID_MODEL_TYPES
    )
    static_metadata = {}
    for key, normalized in (
        ("image_grid_thw", image_grid_thw),
        ("video_grid_thw", video_grid_thw),
        ("spatial_shapes", spatial_shapes),
        ("image_sizes", image_sizes),
        ("images_spatial_crop", images_spatial_crop),
        ("grid_thws", grid_thws),
        ("image_grid_hws", image_grid_hws),
        ("video_grid_hws", video_grid_hws),
    ):
        if normalized is not None:
            value = batch_dict[key]
            if isinstance(value, (mx.array, np.ndarray)):
                pass  # Never downgrade what the processor emitted.
            elif grid_as_array and key in ("image_grid_thw", "video_grid_thw"):
                value = mx.array(normalized, dtype=mx.int32)
            else:
                value = normalized
            batch_dict[key] = value
            static_metadata[key] = normalized
    # An always-present empty dict would add a new key to every text-only batch's pytree.
    if static_metadata:
        batch_dict["_unsloth_static_vlm_metadata"] = static_metadata
    if audio_embed_sizes is not None:
        # The model calls .item() on each entry, so hand over an array.
        batch_dict["audio_embed_sizes"] = mx.array(list(audio_embed_sizes))

    if model_type == "multi_modality":
        input_ids = batch_dict.get("input_ids")
        if input_ids is not None:
            _labels = batch_dict.get("labels")
            _raw_labels = batch_dict.get(_RAW_INPUT_IDS_FOR_LABELS)
            # Without labels, expand the raw carrier so wide invalid ids stay visible; with labels, drop it as stale.
            _label_source = _labels if _labels is not None else _raw_labels
            _expanded = _expand_image_token_sequences(
                input_ids=input_ids,
                attention_mask=batch_dict.get("attention_mask"),
                image_token_id=int(_config_get(config, "image_token_index")),
                repeat_count=int(_config_get(config, "num_image_tokens")),
                labels=_label_source,
            )
            if _labels is not None:
                batch_dict["input_ids"], batch_dict["attention_mask"], batch_dict["labels"] = _expanded
                batch_dict.pop(_RAW_INPUT_IDS_FOR_LABELS, None)
            elif _raw_labels is not None:
                batch_dict["input_ids"], batch_dict["attention_mask"], batch_dict[_RAW_INPUT_IDS_FOR_LABELS] = _expanded
            else:
                batch_dict["input_ids"], batch_dict["attention_mask"] = _expanded

    if model_type in {"phi4-siglip", "phi4_siglip"}:
        input_ids = batch_dict.get("input_ids")
        pixel_attention_mask = batch_dict.get("pixel_attention_mask")
        if input_ids is not None:
            input_ids_np = np.asarray(input_ids)
            batch_dict["image_token_positions"] = tuple(
                tuple(
                    int(pos)
                    for pos in np.where(row == -200)[0].tolist()
                )
                for row in input_ids_np
            )
        if pixel_attention_mask is not None:
            pam_np = np.asarray(pixel_attention_mask)
            pixel_valid_lengths = tuple(
                int(row.astype(np.int32).sum()) for row in pam_np
            )
            batch_dict["pixel_valid_lengths"] = pixel_valid_lengths
            if input_ids is not None:
                replacements = []
                image_idx = 0
                for batch_positions in batch_dict["image_token_positions"]:
                    batch_replacements = []
                    for pos in batch_positions:
                        repeat = pixel_valid_lengths[image_idx]
                        batch_replacements.append((pos, pos + 1, -200, repeat))
                        image_idx += 1
                    replacements.append(tuple(batch_replacements))
                _labels = batch_dict.get("labels")
                _raw_labels = batch_dict.get(_RAW_INPUT_IDS_FOR_LABELS)
                _label_source = _labels if _labels is not None else _raw_labels
                _expanded = _expand_token_runs(
                    input_ids=input_ids,
                    attention_mask=batch_dict.get("attention_mask"),
                    replacements_by_batch=tuple(replacements),
                    labels=_label_source,
                )
                if _labels is not None:
                    batch_dict["input_ids"], batch_dict["attention_mask"], batch_dict["labels"] = _expanded
                    batch_dict.pop(_RAW_INPUT_IDS_FOR_LABELS, None)
                elif _raw_labels is not None:
                    batch_dict["input_ids"], batch_dict["attention_mask"], batch_dict[_RAW_INPUT_IDS_FOR_LABELS] = _expanded
                else:
                    batch_dict["input_ids"], batch_dict["attention_mask"] = _expanded

    if model_type == "phi4mm":
        input_ids = batch_dict.get("input_ids")
        pixel_attention_mask = batch_dict.get("pixel_attention_mask")
        if input_ids is not None:
            input_ids_np = np.asarray(input_ids)
            image_token_id, audio_token_id = _phi4mm_token_ids(config)
            batch_dict["image_token_positions"] = tuple(
                tuple(
                    int(pos)
                    for pos in np.where(row == image_token_id)[0].tolist()
                )
                for row in input_ids_np
            )
            audio_spans = []
            for row in input_ids_np:
                spans = []
                idx = 0
                row_list = row.tolist()
                while idx < len(row_list):
                    if int(row_list[idx]) != audio_token_id:
                        idx += 1
                        continue
                    start = idx
                    while idx < len(row_list) and int(row_list[idx]) == audio_token_id:
                        idx += 1
                    spans.append((start, idx))
                audio_spans.append(tuple(spans))
            batch_dict["audio_token_spans"] = tuple(audio_spans)
            input_ids_np = np.asarray(input_ids)
        if pixel_attention_mask is not None:
            pam_np = np.asarray(pixel_attention_mask)
            batch_dict["pixel_valid_lengths"] = tuple(
                int(row.astype(np.int32).sum()) for row in pam_np
            )
        if input_ids is not None:
            image_positions = batch_dict.get("image_token_positions", ())
            audio_spans = batch_dict.get("audio_token_spans", ())
            pixel_valid_lengths = batch_dict.get("pixel_valid_lengths")
            replacements = []
            image_idx = 0
            audio_idx = 0
            image_token_id, audio_token_id = _phi4mm_token_ids(config)
            for batch_idx, row in enumerate(input_ids_np):
                batch_replacements = []
                for pos in image_positions[batch_idx]:
                    repeat = (
                        int(pixel_valid_lengths[image_idx])
                        if pixel_valid_lengths is not None
                        else 1
                    )
                    batch_replacements.append((pos, pos + 1, image_token_id, repeat))
                    image_idx += 1
                for start, end in audio_spans[batch_idx]:
                    repeat = int(audio_embed_sizes[audio_idx]) if audio_embed_sizes is not None else int(end - start)
                    batch_replacements.append((start, end, audio_token_id, repeat))
                    audio_idx += 1
                replacements.append(tuple(batch_replacements))
            if replacements:
                _labels = batch_dict.get("labels")
                _raw_labels = batch_dict.get(_RAW_INPUT_IDS_FOR_LABELS)
                _label_source = _labels if _labels is not None else _raw_labels
                _expanded = _expand_token_runs(
                    input_ids=input_ids,
                    attention_mask=batch_dict.get("attention_mask"),
                    replacements_by_batch=tuple(replacements),
                    labels=_label_source,
                )
                if _labels is not None:
                    batch_dict["input_ids"], batch_dict["attention_mask"], batch_dict["labels"] = _expanded
                    batch_dict.pop(_RAW_INPUT_IDS_FOR_LABELS, None)
                elif _raw_labels is not None:
                    batch_dict["input_ids"], batch_dict["attention_mask"], batch_dict[_RAW_INPUT_IDS_FOR_LABELS] = _expanded
                else:
                    batch_dict["input_ids"], batch_dict["attention_mask"] = _expanded

    context_limit = batch_dict.get("_unsloth_image_context_limit")
    if context_limit is not None and batch_dict["input_ids"].shape[1] > context_limit:
        raise ValueError(
            f"Unsloth MLX: expanded image batch width {batch_dict['input_ids'].shape[1]} "
            f"exceeds the model context limit {context_limit}."
        )
    return batch_dict


@lru_cache(maxsize=None)
def _qwen2_5_vl_spaces_video_by_time():
    """Whether the installed mlx-vlm spaces Qwen2.5-VL video frames by tokens_per_second (0.8.1+)."""
    try:
        language = importlib.import_module("mlx_vlm.models.qwen2_5_vl.language")
        return "tokens_per_second" in inspect.getsource(language.LanguageModel.get_rope_index)
    except Exception:
        return False


def _vlm_positions_for_compile(batch_dict, config):
    """Needs the final text arrays; planned padding tails never shift a content position."""
    model_type = _config_get(config, "model_type")
    config = _multimodal_config(config)
    vision_config = _config_to_mapping(_config_get(config, "vision_config", {}))
    image_grid_thw = _normalize_grid_thw(batch_dict.get("image_grid_thw"))
    video_grid_thw = _normalize_grid_thw(batch_dict.get("video_grid_thw"))
    video_timing = batch_dict.pop("_unsloth_second_per_grid_ts", None)
    video_time_intervals = None
    if model_type == "qwen2_5_vl" and video_grid_thw and _qwen2_5_vl_spaces_video_by_time():
        tokens_per_second = vision_config.get("tokens_per_second", 2)
        video_time_intervals = [
            np.float32(tokens_per_second) * np.float32(video_timing[i] if video_timing else 1)
            for i in range(len(video_grid_thw))
        ]

    if model_type in _VLM_QWEN_POSITION_MODEL_TYPES:
        if model_type in _VLM_QWEN_FRAME_SPLIT_MODEL_TYPES and video_grid_thw:
            # These processors put a timestamp between temporal patches, so each is its own (1, h, w) span.
            video_grid_thw = tuple((1, h, w) for t, h, w in video_grid_thw for _ in range(t))
        input_ids = batch_dict.get("input_ids")
        if input_ids is not None:
            input_ids_np = np.asarray(input_ids)
            attention_mask = batch_dict.get("attention_mask")
            attention_mask_np = (
                np.asarray(attention_mask)
                if attention_mask is not None
                else None
            )
            batch_dict["position_ids"] = _build_qwen_position_ids(
                input_ids=input_ids_np,
                attention_mask=attention_mask_np,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                image_token_id=int(_config_get(config, "image_token_id", _config_get(config, "image_token_index"))),
                video_token_id=int(_config_get(config, "video_token_id", _config_get(config, "video_token_index"))),
                spatial_merge_size=int(vision_config.get("spatial_merge_size", 2)),
                video_time_intervals=video_time_intervals,
            )
            batch_dict["_unsloth_collated_position_ids"] = True

    if model_type == "glm_ocr":
        input_ids = batch_dict.get("input_ids")
        if input_ids is not None:
            input_ids_np = np.asarray(input_ids)
            attention_mask = batch_dict.get("attention_mask")
            attention_mask_np = (
                np.asarray(attention_mask)
                if attention_mask is not None
                else None
            )
            batch_dict["position_ids"] = _build_glm_ocr_position_ids(
                input_ids=input_ids_np,
                attention_mask=attention_mask_np,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                image_start_token_id=int(_config_get(config, "image_start_token_id")),
                image_token_id=int(_config_get(config, "image_token_id")),
                video_token_id=int(_config_get(config, "video_token_id")),
                spatial_merge_size=int(vision_config.get("spatial_merge_size", 2)),
            )
            batch_dict["_unsloth_collated_position_ids"] = True

    if model_type == "phi3_v":
        input_ids = batch_dict.get("input_ids")
        if input_ids is not None:
            input_ids_np = np.asarray(input_ids)
            batch_dict["image_positions"] = tuple(
                tuple(int(x) for x in pos)
                for pos in np.argwhere(input_ids_np < 0).tolist()
            )

    return batch_dict


def make_vlm_cce_loss_fn(model, assistant_token_id=0, ignore_token_ids=None, loss_type="nll"):
    """CCE loss with baseline fallback; assistant_token_id > 0 masks tokens before its first occurrence."""
    dft = loss_type == "dft"
    def _marked_vlm_baseline():
        loss_fn = make_vlm_baseline_loss_fn(
            model,
            assistant_token_id=assistant_token_id,
            ignore_token_ids=ignore_token_ids,
        )
        loss_fn._unsloth_cce_backend = "baseline-fallback"
        return loss_fn

    if not hasattr(model, "get_input_embeddings"):
        import warnings
        warnings.warn(
            "VLM model does not have get_input_embeddings — "
            "falling back to baseline CE loss.",
            stacklevel=2,
        )
        return _marked_vlm_baseline()

    if _get_text_backbone(model) is None and not _has_direct_hidden_stack(model):
        import warnings
        warnings.warn(
            "VLM text stack does not expose a separable hidden-state backbone for CCE; "
            "falling back to baseline CE loss.",
            stacklevel=2,
        )
        return _marked_vlm_baseline()

    backbone = _get_text_backbone(model)
    token_ids_only = (
        backbone is not None and _get_backbone_embed_kwarg(backbone) is None
        and _get_encoder_decoder_backbone(model) is None
    )
    if dft and token_ids_only:
        # Media batches on this backbone score through the baseline loss, which has no DFT weighting.
        return _marked_vlm_baseline()

    head_desc = describe_output_head(model)
    _ineligible = _cce_head_ineligibility(head_desc)
    if _ineligible is not None:
        print(f"Unsloth: fused CCE cannot faithfully use this model's output "
              f"head ({_ineligible}); falling back to standard cross-entropy.")
        return _marked_vlm_baseline()

    logit_scale, _transform_problem = _detect_head_transform(model, head_desc.status)
    if _transform_problem is not None:
        print(f"Unsloth: {_transform_problem}; falling back to standard cross-entropy.")
        return _marked_vlm_baseline()

    softcap, _softcap_problem = _detect_logit_softcap(model)
    if _softcap_problem is not None:
        print(f"Unsloth: {_softcap_problem}; falling back to standard cross-entropy.")
        return _marked_vlm_baseline()
    if softcap > 0:
        print(f"Unsloth: VLM CCE using logit_softcap={softcap} for this model.")
    if logit_scale is not None:
        print(f"Unsloth: VLM CCE using logit_scale={logit_scale} for this model.")
    lm_layer = head_desc.module
    _rows = _kept_head_rows(model, lm_layer.weight.shape[0])
    use_quantized = _is_quantized_layer(lm_layer)
    _head_path = head_desc.path
    # Evaluated once, so call this after LoRA setup.
    _skip_weight_grad = not _is_lm_head_trainable(model)

    _image_token_ids = (
        ignore_token_ids
        if ignore_token_ids is not None
        else _get_image_token_ids(model)
    )
    if _image_token_ids is not None:
        print(f"Unsloth: Masking {len(_image_token_ids)} image token IDs from VLM loss.")
    _assistant_token_id = assistant_token_id
    if _assistant_token_id > 0:
        print(f"Unsloth: Completion-only training (assistant_token_id={_assistant_token_id}).")

    if use_quantized:
        # Backstop in case the loader check is bypassed: a quantized LM head would silently never update.
        if getattr(model, "_unsloth_full_finetuning", False):
            raise ValueError(
                "Unsloth: full_finetuning=True with a quantized VLM LM head "
                "is not supported. The CCE backward zeros the quantized "
                "weight gradient, so the LM head would never update. Load "
                "the unquantized base model for full fine-tuning, or use "
                "LoRA on this quantized base."
            )
        group_size = getattr(lm_layer, "group_size", 64)
        bits = getattr(lm_layer, "bits", 4)
        quant_mode = getattr(lm_layer, "mode", "affine")

        rt_cce = _runtime_cce_by_mode(
            ignore_index=-100,
            logit_softcap=softcap,
            quantized=True,
            group_size=group_size,
            bits=bits,
            mode=quant_mode,
        )

        def loss_fn(model, batch_dict):
            hidden, masked_targets, ntoks = _vlm_cce_forward(
                model, batch_dict, image_token_ids=_image_token_ids,
                assistant_token_id=_assistant_token_id)
            lm_head = _resolve_module_path(model, _head_path)
            w = lm_head.weight
            sc = lm_head.scales
            bi = getattr(lm_head, "biases", None)
            if bi is None and quant_mode == "affine":
                bi = mx.zeros_like(sc)
            w, sc, bi = _head_rows(_rows, w, sc, bi)
            # The quantized backward already returns zero weight gradients, so stop_gradient is not needed here.
            hidden_flat = hidden.reshape((-1, hidden.shape[-1]))
            if logit_scale is not None:
                # (h * s) @ W equals s * (h @ W), so scaling the hidden states applies logit_scale.
                hidden_flat = hidden_flat * logit_scale
            targets_flat = masked_targets.reshape((-1,))  # runtime CCE validates dtype before narrowing
            indices = batch_dict.get("_unsloth_cce_indices")
            if indices is not None and masked_targets.shape[1] > 0:
                columns = indices[:, 1]
                flat = indices[:, 0] * masked_targets.shape[1] + columns
                flat = mx.where((columns >= 0) & (columns < masked_targets.shape[1]), flat, -1)
                hidden_flat, targets_flat = _compact_cce_inputs(hidden_flat, targets_flat, flat)
            hidden_flat = _rotate_head_input(lm_head, hidden_flat)
            loss = rt_cce(model)(hidden_flat, w, sc, bi, targets_flat)
            loss = _reduce_token_losses(loss, ntoks, dft)
            return loss, ntoks
    else:
        if _skip_weight_grad:
            print("Unsloth: VLM CCE skipping weight gradient (LM head is frozen).")

        rt_cce = _runtime_cce_by_mode(
            ignore_index=-100,
            logit_softcap=softcap,
            weight_is_frozen=_skip_weight_grad,
        )

        def loss_fn(model, batch_dict):
            hidden, masked_targets, ntoks = _vlm_cce_forward(
                model, batch_dict, image_token_ids=_image_token_ids,
                assistant_token_id=_assistant_token_id)
            w, = _head_rows(_rows, _resolve_module_path(model, _head_path).weight)
            if _skip_weight_grad:
                w = mx.stop_gradient(w)
            hidden_flat = hidden.reshape((-1, hidden.shape[-1]))
            if logit_scale is not None:
                # Same pre-scaling identity as the quantized branch above.
                hidden_flat = hidden_flat * logit_scale
            targets_flat = masked_targets.reshape((-1,))  # runtime CCE validates dtype before narrowing
            indices = batch_dict.get("_unsloth_cce_indices")
            if indices is not None and masked_targets.shape[1] > 0:
                columns = indices[:, 1]
                flat = indices[:, 0] * masked_targets.shape[1] + columns
                flat = mx.where((columns >= 0) & (columns < masked_targets.shape[1]), flat, -1)
                hidden_flat, targets_flat = _compact_cce_inputs(hidden_flat, targets_flat, flat)
            loss = rt_cce(model)(hidden_flat, w, targets_flat)
            loss = _reduce_token_losses(loss, ntoks, dft)
            return loss, ntoks

    if token_ids_only:
        cce_loss_fn = loss_fn
        baseline_loss_fn = _marked_vlm_baseline()
        noticed_media_fallback = False

        def loss_fn(model, batch_dict):
            nonlocal noticed_media_fallback
            if (any(
                    batch_dict.get(key) is not None
                    for key in ("pixel_values", "pixel_values_videos")
                ) or _vlm_batch_carries_audio(batch_dict)):
                if not noticed_media_fallback:
                    print("Unsloth: CCE backbone cannot accept multimodal embeddings; using standard cross-entropy for media batches.")
                    noticed_media_fallback = True
                return baseline_loss_fn(model, batch_dict)
            return cce_loss_fn(model, batch_dict)

    loss_fn._unsloth_cce_backend = "runtime-cce"
    loss_fn._unsloth_cce_compaction = lm_layer.weight.shape[0] >= 8192
    if use_quantized:
        # Absolute import: transformers' remote-code walk cannot resolve a dotted relative import.
        from unsloth_zoo.mlx.cce import runtime_cce
        budget = runtime_cce._CHUNK_BUDGET or runtime_cce._get_memory_budget()
        base_chunk = max(2048, (lm_layer.weight.shape[0] + 15) // 16)
        # Keep half-capacity and 256-row projections on the same vocabulary chunks.
        loss_fn._unsloth_cce_small_capacity_limit = budget // (base_chunk * 4)
    return loss_fn


def _get_vlm_image_size(config, processor):
    ip = getattr(processor, "image_processor", None)
    if _config_get(config, "model_type") in _FIXED_BUDGET_MODEL_TYPES \
        and getattr(ip, "max_soft_tokens", None) is None \
        and _processor_image_size(ip, 1024, 768) is not None:
        return partial(_shrink_to_processor_size, ip)
    vc = config.get("vision_config") if isinstance(config, dict) else getattr(config, "vision_config", None)
    if vc is not None:
        sz = vc.get("image_size") if isinstance(vc, dict) else getattr(vc, "image_size", None)
        if isinstance(sz, int) and sz > 0:
            return sz
    # Gemma 4 resizes to its soft-token budget itself; its `size` (224) is nominal, not an input limit.
    if getattr(ip, "max_soft_tokens", None) is not None:
        return None
    if ip is not None:
        sz = getattr(ip, "size", None)
        candidate = None
        if isinstance(sz, dict):
            # In Qwen2.5-VL style dicts, shortest_edge and longest_edge are pixel areas, not dimensions.
            if "longest_edge" in sz and sz.get("longest_edge", 0) > 1_000_000:
                pass
            else:
                h = sz.get("height", sz.get("shortest_edge", 0))
                if isinstance(h, int) and 0 < h < 4096:
                    candidate = h
        elif isinstance(sz, int) and sz > 0:
            candidate = sz
        if candidate is not None and candidate > _vlm_encoder_tile(vc, ip):
            return candidate
    return 512


def _vlm_pos_int(obj, *keys):
    for key in keys:
        val = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _vlm_encoder_tile(*sources):
    """Largest patch * merge side in pixels across vision_config and image processor."""
    tile = 0
    for src in sources:
        patch = None if src is None else _vlm_pos_int(src, "native_patch_size", "patch_size")
        if patch is not None:
            merge = _vlm_pos_int(src, "adapter_merge_size", "spatial_merge_size", "merge_size") or 1
            tile = max(tile, patch * merge)
    return tile


def _is_vlm_no_resize_image_size(image_size):
    return image_size is None or (
        isinstance(image_size, str) and image_size.lower() == "max"
    )


def _resolve_vlm_image_size(image_size, config, processor):
    if isinstance(image_size, str) and image_size.lower() == "max":
        return None
    if image_size is None:
        return _get_vlm_image_size(config, processor)
    return image_size


def _has_chat_template(obj):
    template = getattr(obj, "chat_template", None)
    return isinstance(template, str) and len(template.strip()) > 0


def _get_processor_tokenizer(processor):
    if processor is None:
        return None
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not processor and callable(tokenizer):
        return tokenizer
    # On HF fast tokenizers _tokenizer is the low-level Rust backend; unwrap only wrappers lacking the HF API.
    if hasattr(processor, "convert_tokens_to_ids"):
        return processor
    if hasattr(processor, "_tokenizer"):
        return processor._tokenizer
    return getattr(processor, "tokenizer", processor)


_MLX_BUILTIN_CHAT_TEMPLATES = {
    "alpaca": """{% for message in messages %}{% if message['role'] == 'user' %}### Instruction:
{{ message['content'] }}

{% elif message['role'] == 'assistant' %}### Response:
{{ message['content'] }}
{% endif %}{% endfor %}""",
}


def _mlx_builtin_chat_template(chat_template):
    if not isinstance(chat_template, str):
        return None
    return _MLX_BUILTIN_CHAT_TEMPLATES.get(chat_template.strip().lower())


def _apply_mlx_chat_template_override(target, chat_template, *, is_vlm=False):
    if chat_template is None:
        return target

    original_tokenizer = _get_processor_tokenizer(target)
    tokenizer = original_tokenizer
    builtin_template = _mlx_builtin_chat_template(chat_template)
    if builtin_template is not None:
        tokenizer.chat_template = builtin_template
    elif isinstance(chat_template, str) and ("{{" in chat_template or "{%" in chat_template):
        tokenizer.chat_template = chat_template
    else:
        try:
            from unsloth.chat_templates import get_chat_template

            if isinstance(chat_template, (tuple, list)):
                tokenizer = get_chat_template(tokenizer, *chat_template)
            else:
                tokenizer = get_chat_template(tokenizer, chat_template)
        except Exception as exc:
            kind = "VLM" if is_vlm else "text"
            raise ValueError(
                f"Unsloth MLX {kind}: could not apply the requested chat template "
                f"{chat_template!r}. Pass a valid Unsloth template name or a raw "
                "Jinja chat_template string."
            ) from exc

    if is_vlm:
        if tokenizer is not original_tokenizer and hasattr(target, "tokenizer"):
            target.tokenizer = tokenizer
        if _has_chat_template(tokenizer):
            target.chat_template = tokenizer.chat_template
        return target
    return tokenizer


def normalize_mlx_chat_template(
    target,
    *,
    chat_template=None,
    model_name=None,
    model_path=None,
    model_type=None,
    is_vlm=False,
    strict=False,
):
    if target is None:
        return target

    if chat_template is not None:
        target = _apply_mlx_chat_template_override(target, chat_template, is_vlm=is_vlm)

    if model_name is not None:
        setattr(target, "_unsloth_model_name", model_name)
    if model_type is not None:
        setattr(target, "_unsloth_model_type", model_type)

    tokenizer = _get_processor_tokenizer(target)
    if is_vlm and not _has_chat_template(target):
        if not _has_chat_template(tokenizer):
            for source in (model_path, getattr(target, "_unsloth_model_name", None),
                           getattr(tokenizer, "name_or_path", None)):
                if not source or not Path(source).is_dir():
                    continue
                template_path = Path(source) / "chat_template.jinja"
                if template_path.is_file():
                    tokenizer.chat_template = template_path.read_text(encoding="utf-8")
                    break
                template_path = Path(source) / "chat_template.json"
                if template_path.is_file():
                    from .loader import _read_json_file
                    template = _read_json_file(template_path).get("chat_template")
                    if isinstance(template, dict):
                        template = template.get("default")
                    if isinstance(template, str) and template:
                        tokenizer.chat_template = template
                        break
        if not _has_chat_template(target) and _has_chat_template(tokenizer):
            target.chat_template = tokenizer.chat_template

    template_target = target if is_vlm else tokenizer
    if strict and not _has_chat_template(template_target):
        _raise_mlx_chat_template_error(target, is_vlm=is_vlm)
    return target


def normalize_vlm_processor_chat_template(
    processor,
    *,
    chat_template=None,
    model_name=None,
    model_path=None,
    model_type=None,
    strict=False,
):
    """Copies the tokenizer's chat template to the processor, where Transformers' apply_chat_template() reads it."""
    return normalize_mlx_chat_template(
        processor,
        chat_template=chat_template,
        model_name=model_name,
        model_path=model_path,
        model_type=model_type,
        is_vlm=True,
        strict=strict,
    )


def _contains_mlx_values(value):
    if isinstance(value, mx.array):
        return True
    if isinstance(value, (list, tuple)):
        for element in value:
            if type(element) is int or type(element) is bool or type(element) is float:
                continue
            if _contains_mlx_values(element):
                return True
        return False
    if isinstance(value, Mapping):
        return any(_contains_mlx_values(element) for element in value.values())
    return False


def _collect_mlx_values(value, out):
    if isinstance(value, mx.array):
        out.append(value)
    elif isinstance(value, (list, tuple)):
        for element in value:
            _collect_mlx_values(element, out)
    elif isinstance(value, Mapping):
        for element in value.values():
            _collect_mlx_values(element, out)


def _materialize_mlx_values(*trees):
    """Call on the thread that created the arrays: lazy MLX arrays cannot be evaluated elsewhere."""
    arrays = []
    for tree in trees:
        _collect_mlx_values(tree, arrays)
    if arrays:
        mx.eval(*arrays)


def _reject_mlx_valued_text(context):
    raise ValueError(
        f"Unsloth MLX text: {context} carried MLX-array values; the prefetch "
        "producer must not convert MLX values off the consumer thread. Use "
        "streaming_prefetch_batches=0 for this stream."
    )


def _guard_host_token_output(value, state, context):
    if state is not None and _contains_mlx_values(value):
        if state.get("reject_mlx_valued"):
            raise ValueError(
                f"Unsloth MLX: {context} returned an MLX array; the prefetch "
                "producer must not convert MLX values off the consumer "
                "thread. Use streaming_prefetch_batches=0."
            )
        state["host_valued"] = False
    return value


def encode_mlx_text(tokenizer, text, state=None, *, add_special_tokens=None):
    """Tokenize text while mirroring Unsloth's double-BOS guard."""
    if add_special_tokens is None:
        add_special_tokens = True
        bos_token = getattr(tokenizer, "bos_token", None)
        if bos_token is not None and text.startswith(bos_token):
            add_special_tokens = False

    try:
        encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    except TypeError:
        encoded = tokenizer.encode(text)
    return _guard_host_token_output(encoded, state, "the tokenizer")


def _raise_mlx_chat_template_error(target, *, is_vlm=False):
    if is_vlm:
        _raise_vlm_chat_template_error(target)
    model_name = getattr(target, "_unsloth_model_name", None) or "this text model"
    model_type = getattr(target, "_unsloth_model_type", None)
    detail = f" ({model_type})" if model_type else ""
    raise ValueError(
        f"Unsloth MLX text: {model_name}{detail} has no tokenizer chat_template. "
        "Use an instruction/chat checkpoint, pass chat_template= to "
        "FastLanguageModel.from_pretrained(), set MLXTrainingConfig(chat_template=...), "
        "or provide formatting_func / a pre-rendered text column."
    )


def _raise_vlm_chat_template_error(processor):
    model_name = getattr(processor, "_unsloth_model_name", None) or "this VLM"
    model_type = getattr(processor, "_unsloth_model_type", None)
    detail = f" ({model_type})" if model_type else ""
    raise ValueError(
        f"Unsloth MLX VLM: {model_name}{detail} has no processor chat_template. "
        "For VLM training, Unsloth will not silently install ChatML because base "
        "vision-language models often require model-specific image tokens. Use an "
        "instruction/chat checkpoint, pass chat_template= to "
        "FastLanguageModel.from_pretrained(), set MLXTrainingConfig(vlm_chat_template=...), "
        "or provide formatting_func that returns already-templated text."
    )


_MLX_CHAT_READERS = weakref.WeakKeyDictionary()


def _read_mlx_turns(target, turns, *, is_vlm=False, renamed=False, row=None):
    from unsloth_zoo.sharegpt_turns import _ChatReader
    if target is None or not isinstance(turns, list):
        return turns
    if not isinstance(row, Mapping): row = None
    template = getattr(target, "chat_template", None) or getattr(_get_processor_tokenizer(target), "chat_template", None)
    try:
        known, readers = _MLX_CHAT_READERS[target]
        if known == template and is_vlm in readers: return readers[is_vlm](turns, renamed, row)
    except (KeyError, TypeError):
        known, readers = None, {}
    if known != template: readers = {}
    try: owner = weakref.ref(target)
    except TypeError: owner = lambda: target
    read = readers[is_vlm] = _ChatReader(lambda turns, row: _render_mlx_messages(owner(), turns, is_vlm=is_vlm, row=row), template)
    try: _MLX_CHAT_READERS[target] = template, readers
    except TypeError: pass
    return read(turns, renamed, row)


def _row_chat(row, target=None, *, is_vlm=False):
    from unsloth_zoo.sharegpt_turns import _standardize_turns
    turns = row.get("messages")
    if turns is None:
        turns = row.get("conversations")
    elif isinstance(turns, list) and not any(isinstance(turn, dict) and turn.get("from") is not None for turn in turns):
        return _read_mlx_turns(target, turns, is_vlm=is_vlm, row=row)
    if isinstance(turns, list):
        turns = _read_mlx_turns(target, _standardize_turns(turns, row), is_vlm=is_vlm, renamed=True, row=row)
    return turns


def _keep_named_chat(row, field):
    turns = row.get(field) if field in ("messages", "conversations") else None
    if not isinstance(turns, list) or not turns or not isinstance(turns[0], dict):
        return row
    others = {"text", "content", "instruction", "messages", "conversations"} - {field}
    return {name: value for name, value in row.items() if name not in others}


def _no_chat_error(row):
    names = [name for name in ("messages", "conversations") if name in row]
    if names:
        return ValueError(
            f"Unsloth MLX: a row holds no chat, its {' and '.join(f'`{name}`' for name in names)} "
            f"{'are' if len(names) > 1 else 'is'} empty: {str(row)[:200]}. Leave such rows out with `dataset.filter`."
        )


def _select_vlm_messages_or_raw(item, processor=None):
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return item
    turns = _row_chat(item, processor, is_vlm=True)
    return item if turns is None else turns


def _select_mlx_messages_or_raw(item, target=None, *, is_vlm=False):
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return item
    turns = _row_chat(item, target, is_vlm=is_vlm)
    return item if turns is None else turns


def _clean_vlm_none_keys(obj):
    """Remove Arrow-created None keys without mutating the source dataset row."""
    if isinstance(obj, list):
        return [_clean_vlm_none_keys(x) for x in obj]
    if isinstance(obj, dict):
        return {
            key: _clean_vlm_none_keys(value)
            for key, value in obj.items()
            if value is not None
        }
    return obj


def _normalize_mlx_messages(messages, *, is_vlm=False, target=None, row=None):
    if isinstance(messages, str):
        return messages
    messages = _clean_vlm_none_keys(messages)
    if isinstance(messages, dict) and "role" in messages and "content" in messages:
        messages = [messages]
    messages = _read_mlx_turns(target, messages, is_vlm=is_vlm, row=row)
    if not isinstance(messages, list):
        kind = "VLM" if is_vlm else "text"
        raise TypeError(
            f"Unsloth MLX {kind}: expected a dataset row with messages/conversations, "
            "a list of chat messages, or a formatted text string."
        )

    normalized = []
    for message in messages:
        if not isinstance(message, dict):
            kind = "VLM" if is_vlm else "text"
            raise TypeError(
                f"Unsloth MLX {kind}: every chat message must be a dict with role/content."
            )
        msg = dict(message)
        content = msg.get("content", "")
        if isinstance(content, str):
            msg["content"] = content
        elif isinstance(content, list):
            if is_vlm:
                parts = []
                for part in content:
                    if isinstance(part, str):
                        parts.append({"type": "text", "text": part})
                    elif isinstance(part, dict):
                        clean = _clean_vlm_none_keys(part)
                        for key in ("input_image", "image_url"):
                            if key in clean:
                                clean.setdefault("image", clean.pop(key))
                        # Chat templates render a video placeholder only for type/key `video`.
                        video = _video_part_payload(clean)
                        for key in ("video_url", "input_video"):
                            clean.pop(key, None)
                        if video is not None:
                            clean["video"] = video
                        # Gemma 3n's template renders a placeholder for 'audio' alone, so aliases must be renamed.
                        if "type" not in clean:
                            if "text" in clean:
                                clean["type"] = "text"
                            elif "image" in clean:
                                clean["type"] = "image"
                            elif "video" in clean:
                                clean["type"] = "video"
                            elif any(alias in clean for alias in _AUDIO_PART_TYPES):
                                clean["type"] = "audio"
                        elif clean["type"] in ("image_url", "input_image"):
                            clean["type"] = "image"
                        elif clean["type"] in ("video_url", "input_video"):
                            clean["type"] = "video"
                        elif clean["type"] in _AUDIO_PART_TYPES:
                            clean["type"] = "audio"
                        parts.append(clean)
                msg["content"] = parts
            else:
                texts = []
                for part in content:
                    if isinstance(part, str):
                        texts.append(part)
                    elif isinstance(part, dict):
                        clean = _clean_vlm_none_keys(part)
                        if clean.get("type") == "text" or "text" in clean:
                            texts.append(str(clean.get("text", "")))
                msg["content"] = "".join(texts)
        else:
            msg["content"] = str(content)
        normalized.append(msg)
    return normalized


def _normalize_mlx_pair(target, prompt, completion, row):
    from unsloth_zoo.sharegpt_turns import _read_pair
    halves = map(_clean_vlm_none_keys, (prompt, completion))
    halves = [[half] if isinstance(half, dict) and "role" in half and "content" in half else half for half in halves]
    return [_normalize_mlx_messages(half) for half in _read_pair(partial(_read_mlx_turns, target, row=row), *halves)]


def _normalize_vlm_messages(messages, processor=None, row=None):
    return _normalize_mlx_messages(messages, is_vlm=True, target=processor, row=row)


def _collapse_vlm_assistant_content(messages):
    collapsed = copy.deepcopy(messages)
    for message in collapsed:
        if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
            continue
        texts = []
        for part in message["content"]:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                texts.append(part)
        message["content"] = "".join(texts)
    return collapsed


def _vlm_numbered_audio_stem(processor):
    # mlx-vlm states the stem where its processor expands `<|audio_N|>` (Phi-4).
    module = sys.modules.get(type(processor).__module__)
    stem = getattr(module, "AUDIO_PLACEHOLDER_PATTERN", None)
    return stem if isinstance(stem, str) and stem.startswith("<|") else None


def _flatten_vlm_content_for_text_template(messages, image_token=None, audio_stem=None):
    """Rebuilds shallowly, since deepcopy would clone every PIL image on each row."""
    flattened = []
    clips = 0
    for message in messages:
        content = message.get("content", "")
        if not isinstance(content, list):
            flattened.append(message)
            continue
        texts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
            elif isinstance(part, dict) and part.get("type") == "image" and image_token:
                texts.append(image_token)
            elif audio_stem and _is_vlm_audio_part(part):
                # Back-to-back runs of one soft token would count as one clip.
                if clips and "".join(texts).endswith(f"{audio_stem}{clips}|>"):
                    texts.append("\n")
                clips += 1
                texts.append(f"{audio_stem}{clips}|>")
            elif isinstance(part, str):
                texts.append(part)
        flattened.append({**message, "content": "".join(texts)})
    return flattened


def _flatten_vlm_messages_to_content_parts(messages):
    parts = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    parts.append({"type": "text", "text": part})
                elif isinstance(part, dict):
                    parts.append(_clean_vlm_none_keys(part))
        elif content:
            parts.append({"type": "text", "text": str(content)})
    return parts


def _count_vlm_image_parts(messages):
    if isinstance(messages, str):
        return 0
    count = 0
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content", "")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                count += 1
    return count


def _vlm_image_token(processor):
    for owner in (processor, _get_processor_tokenizer(processor)):
        for name in ("image_token", "boi_token"):
            token = getattr(owner, name, None)
            if isinstance(token, str) and token:
                return token
    module = sys.modules.get(type(processor).__module__)
    for name in ("DEFAULT_IMAGE_TOKEN", "IMAGE_TOKEN", "IMAGE_PLACEHOLDER"):
        token = getattr(module, name, None)
        if isinstance(token, str) and token:
            return token
    return None


def _vlm_image_markers(processor):
    owners = (processor, _get_processor_tokenizer(processor))
    markers = {_vlm_image_token(processor) or "<image>", *(getattr(owner, "boi_token", None) for owner in owners)}
    if hasattr(processor, "_unsloth_legacy_image_spec"): markers.add("<image>")
    markers.add("<|image_1|>")  # Phi's numbered images
    return [marker for marker in markers if isinstance(marker, str) and marker]


def _vlm_column_count(images):
    if isinstance(images, (list, tuple)): return column_image_count(images)
    shape = getattr(images, "shape", None)
    if shape is None: return int(bool(images))
    return int(len(shape) in (2, 3) or len(shape) == 4 and shape[0] == 1)


def _place_vlm_column_images(processor, item, messages):
    images = item.get("images") if isinstance(item, dict) else None
    if images is None or not isinstance(messages, list): return messages
    count = _vlm_column_count(images)
    placed = place_column_images(messages, count, _vlm_image_markers(processor)) if count else messages
    if placed is not messages: tell_column_images_placed()
    return placed


def _vlm_row_trains_on_a_picture(item, messages, processor, reject_mlx_valued=False):
    from PIL import Image

    row, key = short_row(item, messages, _vlm_image_markers(processor), Image.new("RGB", (64, 64)))
    trial = partial(_collate_vlm_batch, [row], processor, None, None, reject_mlx_valued=reject_mlx_valued)
    return _known_vlm_picture_rows(processor).takes(key, trial, _tell_vlm_image_column)


def _known_vlm_picture_rows(processor):
    known = getattr(processor, "_unsloth_picture_rows", None)
    if not isinstance(known, PictureRows): processor._unsloth_picture_rows = known = PictureRows()
    return known


def _tell_vlm_image_column(message):
    warnings.warn(f"Unsloth MLX: {message}", stacklevel=2)


def _read_vlm_image_column(item, messages, processor, reject_mlx_valued=False):
    if not isinstance(item, dict) or item.get("image") is None: return item
    if _vlm_vision_part_state(messages)[0]: return item  # _extract_vlm_media fills image parts from this column
    images = single_image_column(item, messages, partial(_vlm_image_markers, processor))
    if images is None or not _vlm_row_trains_on_a_picture(item, messages, processor, reject_mlx_valued): return item
    images = _known_vlm_picture_rows(processor).read(images, partial(_resize_vlm_images, image_size=None), _tell_vlm_image_column)
    return item if images is None else {**item, "images": images}


def _read_vlm_prompt_completion_images(item, processor):
    images = item.get("images") if isinstance(item, dict) else None
    if images is None or (isinstance(images, (str, bytes, list, tuple, dict)) and not images): return item
    if isinstance(images, (list, tuple)) and all(image is None for image in images): return item
    prompt, completion = item.get("prompt", ""), item.get("completion", "")
    turns = prompt if isinstance(prompt, list) else [{"content": str(prompt)}]
    if isinstance(prompt, list) and isinstance(completion, list): turns = turns + completion
    keys = ("image", "image_url", "input_image")
    parts = [part for turn in turns if isinstance(turn, dict) and isinstance(turn.get("content"), list) for part in turn["content"]]
    if any(isinstance(part, dict) and part.get("type") in keys and any(part.get(key) is not None for key in keys) for part in parts):
        return item
    count, markers = _vlm_column_count(images), _vlm_image_markers(processor)
    placed = isinstance(prompt, list) and place_column_images(turns, count, markers) is not turns
    places = count if placed else image_places(turns, markers)
    reason = None
    if not count or places not in (None, count):
        reason = f"{count} readable pictures for {places} places in the text"
    else:
        entries = [image for image in images if image is not None] if isinstance(images, (list, tuple)) else [images]
        try:
            return {**item, "images": _resize_vlm_images(entries, None)}
        except Exception as error:
            reason = error
    warnings.warn(f"Unsloth MLX: could not use the images of a row, so it trains on its text only: {reason}", stacklevel=2)
    return {key: value for key, value in item.items() if key != "images"}


def _vlm_render_preserves_content(text, messages):
    if not isinstance(text, str) or not text.strip():
        return False
    normalized = " ".join(text.split())
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, list):
            if content and str(content) in text:
                return False
            parts = [p.get("text", "") if isinstance(p, dict) else p for p in content]
        else:
            parts = [content]
        if any(" ".join(str(part).split()) not in normalized for part in parts):
            return False
    return True


def _processor_accepts_assistant_list_content(processor):
    cached = getattr(processor, "_unsloth_assistant_single_content", None)
    if cached is not None:
        return not cached

    # "keep_list": see _mark_vlm_image_parts.
    probe = [
        {"role": "user", "content": [{"type": "text", "text": "Hi", "keep_list": True}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello", "keep_list": True}]},
    ]
    try:
        processor.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
        processor._unsloth_assistant_single_content = False
        return True
    except Exception:
        try:
            processor.apply_chat_template(
                _collapse_vlm_assistant_content(probe),
                tokenize=False,
                add_generation_prompt=False,
            )
            processor._unsloth_assistant_single_content = True
            return False
        except Exception:
            processor._unsloth_assistant_single_content = False
            return True


@lru_cache(maxsize=64)
def _vlm_single_image_marker(model_type):
    from mlx_vlm.prompt_utils import get_message_json

    return get_message_json(model_type, "", num_images=1)["content"]


def _vlm_token_messages(processor, messages):
    model_type = getattr(processor, "_unsloth_model_type", None)
    if not model_type:
        return messages
    from mlx_vlm.prompt_utils import get_message_json

    rendered = []
    image_offset = 0
    for message in messages:
        count = _count_vlm_image_parts([message])
        offset = image_offset
        image_offset += count
        parts = message.get("content")
        if not isinstance(parts, list) or any(
            not isinstance(part, dict) or part.get("type") not in ("text", "image")
            for part in parts
        ):
            rendered.append(message)
            continue
        text = "".join(str(part.get("text", "")) for part in parts
                       if part.get("type") == "text")
        if hasattr(processor, "_unsloth_legacy_image_spec"):
            rendered.append({**message, "content": "".join(
                "<image>\n" if part["type"] == "image" else str(part.get("text", "")) for part in parts)})
            continue
        try:
            native = get_message_json(
                model_type, text, role=message.get("role", "user"), num_images=count,
            )
        except ValueError:
            native = None
        content = native.get("content") if isinstance(native, dict) else None
        if isinstance(content, str) and (not count or content != text):
            if count and model_type != "unlimited-ocr":  # One marker covers all pages there.
                marker = _vlm_single_image_marker(model_type)
                numbered = marker == "<|image_1|>"
                if numbered or marker.strip() not in text:
                    markers = (
                        (f"<|image_{n}|>" for n in range(offset + 1, image_offset + 1))
                        if numbered else itertools.repeat(marker)
                    )
                    content = "".join(
                        next(markers) if part["type"] == "image" else str(part.get("text", ""))
                        for part in parts
                    )
            message = {**message, "content": content}
        rendered.append(message)
    return rendered


def _mark_vlm_image_parts(messages, image_token):
    """Shallow copy (deepcopy duplicates PIL images); keep_list stops Unsloth newline-joining blocks (unsloth#26857)."""
    if not image_token:
        return messages
    marked = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, list):
            message = {**message, "content": [
                {"type": "text", "text": image_token, "keep_list": True}
                if isinstance(part, dict) and part.get("type") == "image" else part
                for part in content
            ]}
        marked.append(message)
    return marked


def _render_vlm_messages(
    processor,
    messages,
    /,
    *,
    add_generation_prompt=False,
    **template_options,
):
    if isinstance(messages, str):
        return messages
    messages = _normalize_vlm_messages(messages, processor, {"chat_template_kwargs": template_options})
    normalize_vlm_processor_chat_template(processor, strict=False)
    tokenizer = _get_processor_tokenizer(processor)
    renderer = processor if callable(getattr(processor, "apply_chat_template", None)) else tokenizer
    image_token = _vlm_image_token(processor)
    audio_stem = _vlm_numbered_audio_stem(processor)
    if not _has_chat_template(renderer):
        return "\n".join(
            message.get("content", "")
            for message in _flatten_vlm_content_for_text_template(
                messages, image_token, audio_stem,
            )
        )

    render_messages = _vlm_token_messages(processor, messages)
    if not _processor_accepts_assistant_list_content(renderer):
        render_messages = _collapse_vlm_assistant_content(render_messages)
    image_count = _count_vlm_image_parts(messages)
    image_tokens = {token for token in (image_token, getattr(processor, "boi_token", None),
                                        getattr(tokenizer, "boi_token", None)) if token}

    placed = None
    if image_count and getattr(processor, "_unsloth_model_type", None) == "gemma3":
        placed = [original if _count_vlm_image_parts([original]) else rendered_turn
                  for original, rendered_turn in zip(messages, render_messages)]

    def _candidates():
        # Built lazily: the later shapes allocate, and the first one renders for nearly every family.
        if placed is not None:
            yield placed
        yield render_messages
        marked = _mark_vlm_image_parts(render_messages, image_token)
        yield marked
        yield _flatten_vlm_content_for_text_template(messages, image_token, audio_stem)
        yield _flatten_vlm_messages_to_content_parts(marked)
        if rendered is None:
            yield messages
            yield _mark_vlm_image_parts(messages, image_token)
            yield _collapse_vlm_assistant_content(messages)
            yield text_turns_as_parts(messages)

    error = None
    rendered = None
    for candidate in _candidates():
        try:
            text = renderer.apply_chat_template(
                candidate,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **template_options,
            )
        except Exception as exc:
            error = exc
            continue
        if not isinstance(text, str) or not text.strip():
            continue
        if rendered is None and candidate is not placed:
            rendered = text
        if not all(_vlm_render_preserves_content(text, source) for source in (messages, candidate)):
            continue
        if image_tokens and max(text.count(token) for token in image_tokens) < image_count:
            continue
        return text
    if rendered is not None:
        # Templates may legitimately drop or rewrite content, so the checks above never fail an accepted render.
        return rendered
    raise RuntimeError(
        "Unsloth MLX VLM: failed to render chat messages with this "
        "processor chat_template. Check that the dataset roles/content "
        "schema matches the model family, or pass a formatting_func that "
        "returns pre-rendered text."
    ) from error


def _looks_like_mlx_chat_messages(value):
    return (
        isinstance(value, list)
        and len(value) > 0
        and all(isinstance(x, dict) and ("role" in x or "content" in x) for x in value)
    )


def _mlx_row_tools(row):
    # As in TRL's SFTTrainer; empty tools are dropped because Llama renders tool boilerplate for [].
    tools = row.get("tools") if isinstance(row, Mapping) else None
    if isinstance(tools, str):
        tools = json.loads(tools) if tools.strip() else None
    return tools or None


def _vlm_row_template_options(row, messages):
    if not isinstance(row, Mapping) or not isinstance(messages, list):
        return {}
    tools = _mlx_row_tools(row)
    options = {} if tools is None else {"tools": tools}
    # Arrow fills absent struct fields with None, not a template override.
    if kwargs := row.get("chat_template_kwargs"):
        options.update((key, value) for key, value in kwargs.items() if value is not None)
    for key in ("tokenize", "add_generation_prompt", "continue_final_message"):
        options.pop(key, None)
    return options


def _vlm_prompt_completion(row, processor=None):
    from unsloth_zoo.sharegpt_turns import _read_pair
    read = partial(_read_mlx_turns, processor, is_vlm=True, row=row)
    prompt, completion = _read_pair(read, row.get("prompt", ""), row.get("completion", ""))
    if processor is not None and isinstance(prompt, list):
        turns = completion if isinstance(completion, list) else []
        turns = _place_vlm_column_images(processor, row, prompt + turns)
        prompt, turns = turns[:len(prompt)], turns[len(prompt):]
        if isinstance(completion, list): completion = turns
    prompt = _normalize_vlm_messages(prompt)
    completion = _normalize_vlm_messages(completion)
    if isinstance(completion, list) and isinstance(prompt, str):
        prompt = [{"role": "user", "content": prompt}]
    return prompt, completion


def _render_mlx_messages(target, messages, *, is_vlm=False, row=None):
    if is_vlm:
        messages = _normalize_mlx_messages(messages, is_vlm=True)
        return _render_vlm_messages(target, messages, **_vlm_row_template_options(row, messages))

    tokenizer = _get_processor_tokenizer(target)
    normalize_mlx_chat_template(tokenizer, is_vlm=False, strict=True)
    messages = _normalize_mlx_messages(messages, is_vlm=False, target=target, row=row)
    if isinstance(messages, str):
        return messages
    template_kwargs = {"add_generation_prompt": False}
    tools = _mlx_row_tools(row)
    if tools is not None:
        template_kwargs["tools"] = tools
    if isinstance(row, Mapping):
        template_kwargs.update(row.get("chat_template_kwargs") or {})
    template_kwargs["tokenize"] = False

    try:
        return tokenizer.apply_chat_template(messages, **template_kwargs)
    except Exception as exc:
        raise RuntimeError(
            "Unsloth MLX text: failed to render chat messages with this "
            "tokenizer chat_template. Check that dataset roles/content match the "
            "model template, or pass formatting_func that returns pre-rendered text."
        ) from exc


def render_mlx_chat_example(
    target,
    item,
    *,
    dataset_text_field="text",
    is_vlm=False,
    allow_raw_text=True,
):
    _validate_mlx_training_row(target, item)
    if item is None:
        return None
    if isinstance(item, str):
        return item if allow_raw_text else None
    if _looks_like_mlx_chat_messages(item):
        return _render_mlx_messages(target, item, is_vlm=is_vlm)
    if not isinstance(item, dict):
        return None

    item = _keep_named_chat(item, dataset_text_field)
    if dataset_text_field in item and item[dataset_text_field]:
        value = item[dataset_text_field]
        if isinstance(value, str):
            return value
        if _looks_like_mlx_chat_messages(value):
            return _render_mlx_messages(target, value, is_vlm=is_vlm, row=item)

    for key in ("text", "content", "instruction"):
        value = item.get(key)
        if isinstance(value, str) and value:
            return value

    messages = _select_mlx_messages_or_raw(item, target, is_vlm=is_vlm)
    if messages is not item:
        return _render_mlx_messages(target, messages, is_vlm=is_vlm, row=item)

    if "prompt" in item and "completion" in item:
        if is_vlm and all(
            (allow_raw_text and isinstance(half, str)) or _looks_like_mlx_chat_value(half)
            for half in (item["prompt"], item["completion"])
        ):
            prompt, completion = _vlm_prompt_completion(item)
            if isinstance(prompt, str):
                return prompt + completion
            options = _vlm_row_template_options(item, prompt)
            if isinstance(completion, str):
                return _render_vlm_messages(target, prompt, add_generation_prompt=True, **options) + completion
            return _render_vlm_messages(target, prompt + completion, **options)
        if (
            not is_vlm
            and _looks_like_mlx_chat_value(item["prompt"])
            and _looks_like_mlx_chat_value(item["completion"])
        ):
            messages = _normalize_mlx_messages(item["prompt"]) + _normalize_mlx_messages(item["completion"])
            return _render_mlx_messages(target, messages, row=item)
        prompt = render_mlx_chat_example(
            target, item.get("prompt"), dataset_text_field=dataset_text_field,
            is_vlm=is_vlm, allow_raw_text=allow_raw_text,
        )
        completion = render_mlx_chat_example(
            target, item.get("completion"), dataset_text_field=dataset_text_field,
            is_vlm=is_vlm, allow_raw_text=allow_raw_text,
        )
        if prompt is not None or completion is not None:
            return (prompt or "") + (completion or "")

    if item.get(dataset_text_field) is None and (error := _no_chat_error(item)):
        raise error
    return None


def collect_mlx_texts(target, item, *, dataset_text_field="text", is_vlm=False):
    if item is None:
        return []
    if isinstance(item, list) and not _looks_like_mlx_chat_messages(item):
        texts = []
        for value in item:
            texts.extend(
                collect_mlx_texts(
                    target, value,
                    dataset_text_field=dataset_text_field,
                    is_vlm=is_vlm,
                )
            )
        return texts
    text = render_mlx_chat_example(
        target,
        item,
        dataset_text_field=dataset_text_field,
        is_vlm=is_vlm,
    )
    own = item.get("chat_template_kwargs") if isinstance(item, Mapping) else None
    return [text + _mlx_chat_stops(target).end_of_text(text, own)] if text else []


def _render_mlx_prompt_completion_texts(
    target,
    item,
    *,
    dataset_text_field="text",
    is_vlm=False,
):
    if not isinstance(item, dict) or "prompt" not in item or "completion" not in item:
        return None
    prompt = render_mlx_chat_example(
        target,
        item.get("prompt"),
        dataset_text_field=dataset_text_field,
        is_vlm=is_vlm,
    )
    completion = render_mlx_chat_example(
        target,
        item.get("completion"),
        dataset_text_field=dataset_text_field,
        is_vlm=is_vlm,
    )
    if prompt is None and completion is None:
        return None
    return prompt or "", completion or ""


def _looks_like_mlx_chat_value(value):
    return (
        _looks_like_mlx_chat_messages(value)
        or (
            isinstance(value, dict)
            and "role" in value
            and "content" in value
        )
    )


def _flatten_mlx_chat_template_ids(value, state=None):
    if isinstance(value, Mapping):
        value = value["input_ids"]
    value = _guard_host_token_output(value, state, "the chat template")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if len(value) > 0 and isinstance(value[0], list):
        value = value[0]
    return list(value)


def _flatten_mlx_chat_template_field(value, field_name, state=None):
    if isinstance(value, Mapping):
        value = value[field_name]
    value = _guard_host_token_output(value, state, "the chat template")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if len(value) > 0 and isinstance(value[0], list):
        value = value[0]
    return list(value)


def _apply_mlx_chat_template_ids(tokenizer, messages, _unsloth_state=None, /, **kwargs):
    try:
        return _flatten_mlx_chat_template_ids(
            tokenizer.apply_chat_template(messages, **kwargs),
            state=_unsloth_state,
        )
    except TypeError:
        kwargs.pop("return_dict", None)
        return _flatten_mlx_chat_template_ids(
            tokenizer.apply_chat_template(messages, **kwargs),
            state=_unsloth_state,
        )


def _apply_mlx_chat_template_dict(tokenizer, messages, _unsloth_state=None, /, **kwargs):
    try:
        value = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        if kwargs.get("return_assistant_tokens_mask"):
            raise
        kwargs.pop("return_assistant_tokens_mask", None)
        kwargs.pop("return_dict", None)
        value = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(value, Mapping):
        value = {"input_ids": value}
    if _unsloth_state is not None:
        for field_value in value.values():
            _guard_host_token_output(field_value, _unsloth_state, "the chat template")
    return value


_MLX_CHAT_STOPS = weakref.WeakKeyDictionary()


def _mlx_chat_stops(tokenizer):
    from unsloth_zoo.chat_stops import _ChatStops, _response_tokenizer, _tell_chat_stops, _trains_to_stop
    key = str(getattr(tokenizer, "chat_template", None)), _trains_to_stop()
    try:
        known, stops = _MLX_CHAT_STOPS[tokenizer]
        if known == key: return stops
    except (KeyError, TypeError):
        pass
    stops = _ChatStops(
        _response_tokenizer(tokenizer)[0],
        lambda messages: tokenizer.apply_chat_template(messages, tokenize=False),
    )
    if stops.answer is not None: _tell_chat_stops(stops)
    try: _MLX_CHAT_STOPS[tokenizer] = key, stops
    except TypeError: pass
    return stops


def _apply_mlx_text_label_masks(input_ids, *, completion_mask=None, assistant_mask=None, stops=None):
    labels = list(input_ids) if stops is None or not stops.harmony else stops.labels(input_ids)
    if completion_mask is not None:
        labels = [
            int(label) if int(mask) != 0 else -100
            for label, mask in zip(labels, completion_mask)
        ]
    if assistant_mask is not None:
        labels = [
            int(label) if int(mask) != 0 else -100
            for label, mask in zip(labels, assistant_mask)
        ]
    return labels


def _validate_mlx_assistant_mask(input_ids, assistant_mask, *, source):
    if len(assistant_mask) != len(input_ids):
        raise ValueError(
            f"Unsloth MLX: {source} assistant_masks must match input_ids length."
        )
    if not any(int(mask) == 1 for mask in assistant_mask):
        raise RuntimeError(
            "You're using `assistant_only_loss=True`, but at least one example has "
            "no assistant tokens. This usually means the tokenizer's chat template "
            "doesn't generate assistant masks — it may be missing the "
            "`{% generation %}` keyword. Please check the template and ensure "
            "it's correctly configured to support assistant masking."
        )


def _is_mlx_sft_conversational_value(value):
    return (
        isinstance(value, list)
        and len(value) > 0
        and isinstance(value[0], Mapping)
        and "role" in value[0]
        and "content" in value[0]
    )


def _is_mlx_sft_conversational_row(item):
    if _is_mlx_sft_conversational_value(item):
        return True
    if not isinstance(item, Mapping):
        return False
    if "prompt" in item or "completion" in item:
        return (
            _looks_like_mlx_chat_value(item.get("prompt"))
            and _looks_like_mlx_chat_value(item.get("completion"))
        )
    for key in ("prompt", "chosen", "rejected", "completion", "messages"):
        if _is_mlx_sft_conversational_value(item.get(key)):
            return True
    return False


def _validate_mlx_text_assistant_only_dataset(dataset):
    """Checks only the first sample, like SFTTrainer."""
    for item in dataset:
        if not _is_mlx_sft_conversational_row(item):
            raise ValueError(
                "You set `assistant_only_loss=True`, but the dataset is not "
                "conversational. This option is only supported for "
                "conversational datasets."
            )
        return


def _tokenize_mlx_conversational_prompt_completion(
    tokenizer,
    prompt,
    completion,
    *,
    tools=None,
    chat_template_kwargs=None,
    assistant_only_loss=False,
    completion_only_loss=None,
    state=None,
):
    row = {"tools": tools, "chat_template_kwargs": chat_template_kwargs}
    prompt_messages, completion_messages = _normalize_mlx_pair(tokenizer, prompt, completion, row)
    template_kwargs = dict(chat_template_kwargs or {})
    prompt_ids = _apply_mlx_chat_template_ids(
        tokenizer,
        prompt_messages,
        state,
        tokenize=True,
        add_generation_prompt=True,
        tools=tools,
        **template_kwargs,
    )
    prompt_completion_processed = _apply_mlx_chat_template_dict(
        tokenizer,
        prompt_messages + completion_messages,
        state,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=bool(assistant_only_loss),
        tools=tools,
        **template_kwargs,
    )
    input_ids = _flatten_mlx_chat_template_field(
        prompt_completion_processed, "input_ids", state=state,
    )
    assistant_mask = None
    if "assistant_masks" in prompt_completion_processed:
        assistant_mask = _flatten_mlx_chat_template_field(
            prompt_completion_processed, "assistant_masks", state=state,
        )
        _validate_mlx_assistant_mask(
            input_ids, assistant_mask, source="conversational"
        )
    elif assistant_only_loss:
        _validate_mlx_assistant_mask(
            input_ids, [0] * len(input_ids), source="conversational"
        )
    prompt_length = len(prompt_ids)
    if completion_only_loss is not False and input_ids[:prompt_length] != prompt_ids:
        render = partial(tokenizer.apply_chat_template, tokenize=False, tools=tools, **template_kwargs)
        prompt_text = render(prompt_messages, add_generation_prompt=True)
        full_text, end = _split_rendered_chat(render, prompt_text, prompt_messages, completion_messages)
        try:
            prompt_length = _mlx_prompt_completion_boundary(
                encode_mlx_text(tokenizer, full_text[:end], state=state, add_special_tokens=False), input_ids,
            )
        except ValueError:  # the text encodes to other ids than the template returned
            prompt_length = _prompt_completion_boundary(prompt_ids, input_ids)
    stops = _mlx_chat_stops(tokenizer)
    end = stops.end(completion_messages, template_kwargs)
    if end is not None:
        input_ids = [*input_ids, end[1]]
        if assistant_mask is not None: assistant_mask = [*assistant_mask, 1]
    return _mask_mlx_prompt_completion_labels(
        tokenizer,
        prompt_length,
        input_ids,
        append_eos=False,
        completion_only_loss=completion_only_loss,
        assistant_mask=assistant_mask,
        stops=stops,
    )


def _tokenize_mlx_prompt_completion(
    tokenizer,
    prompt,
    completion,
    *,
    append_eos=True,
    completion_only_loss=None,
    state=None,
):
    encoded = _encode_mlx_prompt_completion(
        tokenizer, prompt, prompt + completion, append_eos=False, state=state,
    )
    return _mask_mlx_prompt_completion_labels(
        tokenizer,
        encoded.prompt_length,
        list(encoded.input_ids),
        append_eos=append_eos,
        completion_only_loss=completion_only_loss,
    )


@dataclass(frozen=True)
class _MLXPromptCompletionTokens:

    prompt_ids: tuple
    input_ids: tuple
    prompt_length: int


def _mlx_prompt_completion_boundary(
    prompt_ids, input_ids, *, strict=True, step_back=False,
):
    """step_back skips the prefix check like ORPOTrainer.build_tokenized_answer; preference prompts only."""
    prompt_ids = tuple(prompt_ids)
    input_ids = tuple(input_ids)
    if input_ids[:len(prompt_ids)] == prompt_ids:
        return len(prompt_ids)
    if not strict:
        shared = 0
        while shared < min(len(prompt_ids), len(input_ids)):
            if prompt_ids[shared] != input_ids[shared]:
                break
            shared += 1
        return shared
    prompt_length = min(max(0, len(prompt_ids) - 1), len(input_ids))
    if not step_back and input_ids[:prompt_length] != prompt_ids[:prompt_length]:
        raise ValueError(
            "Unsloth MLX: tokenized prompt and prompt+completion differ before "
            "the final prompt token; only a boundary merge is supported."
        )
    return prompt_length


def _chats_with_a_changed_text(messages):
    for index in reversed(range(len(messages))):
        message = messages[index]
        changes, content, calls = [], message.get("content"), message.get("tool_calls")
        # Calls go first: Gemma 4 moves content beside a call after its result. Names stay, as results may repeat them.
        for i in reversed(range(len(calls) if isinstance(calls, list) else 0)):
            if not isinstance(calls[i], Mapping):
                continue
            function = calls[i].get("function") or calls[i]
            changed = {"\ue000": "\ue000"}
            changed = {**function, "arguments": json.dumps(changed) if isinstance(function.get("arguments"), str) else changed}
            changed = {**calls[i], "function": changed} if "function" in calls[i] else changed
            changes.append({"tool_calls": [*calls[:i], changed, *calls[i + 1:]]})
        changes.append({"content": [*content, {"type": "text", "text": "\ue000"}] if isinstance(content, list) else "\ue000"})
        for change in changes:
            yield [*messages[:index], {**message, **change}, *messages[index + 1:]]


def _split_at_changed_text(text, changed):
    start = len(_common_text_prefix(text, changed))
    tail = len(_common_text_prefix(text[start:][::-1], changed[start:][::-1]))
    return text[start:len(text) - tail], text[len(text) - tail:]


def _split_rendered_chat(render, prompt_text, prompt, completion):
    """The full chat's text and where the prompt ends in it; templates may rewrite the prompt once a completion follows."""
    full_text, start = render(prompt + completion), 0
    if full_text.startswith(prompt_text):
        return full_text, len(prompt_text)
    for changed in _chats_with_a_changed_text(prompt):
        try:
            others = render(changed, add_generation_prompt=True), render(changed + completion)
        except Exception:  # noqa: BLE001
            continue
        (prompt_span, prompt_tail), (full_span, full_tail) = map(_split_at_changed_text, (prompt_text, full_text), others)
        if others[0] != prompt_text and others[1] != full_text and full_span in prompt_span:
            start = len(full_text) - len(full_tail)
            end = start + len(_common_text_prefix(prompt_tail, full_tail))
            break
    else:
        warnings.warn(
            "Unsloth MLX: the chat template rewrites this prompt once its completion follows, and none of its texts shows "
            "where it ends. The loss mask was matched instead and may be off; check the labels.",
            stacklevel=2,
        )
        end = _prompt_completion_boundary(list(prompt_text), list(full_text))
    # <think> and <tool_call> differ inside one token.
    return full_text, start + len(re.sub(r"[<\[][^<>\[\]\s]*$", "", full_text[start:end]))


def _encode_mlx_prompt_completion(
    tokenizer, prompt_text, full_text, *, append_eos=True, state=None,
    step_back=False,
):
    prompt_ids = tuple(int(x) for x in encode_mlx_text(
        tokenizer, prompt_text, state=state,
    ))
    input_ids = [int(x) for x in encode_mlx_text(
        tokenizer, full_text, state=state,
    )]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if append_eos and eos_id is not None and (
        not input_ids or input_ids[-1] != int(eos_id)
    ):
        input_ids.append(int(eos_id))
    input_ids = tuple(input_ids)
    return _MLXPromptCompletionTokens(
        prompt_ids,
        input_ids,
        # A template may re-render the prompt's last message once a completion follows, so it may not be a prefix.
        _mlx_prompt_completion_boundary(
            prompt_ids, input_ids, strict=full_text.startswith(prompt_text),
            step_back=step_back,
        ),
    )


def _mask_mlx_prompt_completion_labels(
    tokenizer,
    prompt_length,
    input_ids,
    *,
    append_eos=True,
    completion_only_loss=None,
    assistant_mask=None,
    stops=None,
):
    eos_id = getattr(tokenizer, "eos_token_id", None) if append_eos else None
    if eos_id is not None and (not input_ids or input_ids[-1] != eos_id):
        input_ids.append(int(eos_id))
        if assistant_mask is not None:
            assistant_mask.append(0)
    completion_mask = None
    if completion_only_loss is not False:
        completion_mask = [0] * min(prompt_length, len(input_ids))
        completion_mask.extend([1] * (len(input_ids) - len(completion_mask)))
    labels = _apply_mlx_text_label_masks(
        input_ids,
        completion_mask=completion_mask,
        assistant_mask=assistant_mask,
        stops=stops,
    )
    return input_ids, labels


def _tokenize_mlx_prompt_completion_row(
    tokenizer,
    item,
    *,
    dataset_text_field="text",
    append_eos=True,
    completion_only_loss=None,
    assistant_only_loss=False,
    state=None,
):
    if not isinstance(item, dict) or "prompt" not in item or "completion" not in item:
        return None
    prompt = item.get("prompt")
    completion = item.get("completion")
    if _looks_like_mlx_chat_value(prompt) and _looks_like_mlx_chat_value(completion):
        return _tokenize_mlx_conversational_prompt_completion(
            tokenizer,
            prompt,
            completion,
            tools=_mlx_row_tools(item),
            chat_template_kwargs=item.get("chat_template_kwargs"),
            assistant_only_loss=assistant_only_loss,
            completion_only_loss=completion_only_loss,
            state=state,
        )
    pair = _render_mlx_prompt_completion_texts(
        tokenizer,
        item,
        dataset_text_field=dataset_text_field,
        is_vlm=False,
    )
    if pair is None:
        return None
    return _tokenize_mlx_prompt_completion(
        tokenizer,
        pair[0],
        pair[1],
        append_eos=append_eos,
        completion_only_loss=completion_only_loss,
        state=state,
    )


def _mlx_answers_in_prompt(row, response_part=None):
    """Whether a pair's prompt may hold answers; `response_part` opens one in plain text."""
    if not isinstance(row, Mapping) or "prompt" not in row or "completion" not in row:
        return False
    prompt = row["prompt"]
    if _looks_like_mlx_chat_value(prompt):
        return isinstance(prompt, list) and any(turn.get("role") not in ("system", "developer", "user", "tool") for turn in prompt)
    if not isinstance(prompt, str):
        return False
    marker = (response_part or "").strip()
    return not marker or marker in prompt.rstrip().removesuffix(marker)


def _mlx_prompt_length_in_text(tokenizer, row, text, input_ids, *, dataset_text_field="text"):
    """How many tokens of `text` belong to the pair's prompt; None when `text` does not start with it."""
    prompt, completion = row["prompt"], row["completion"]
    if _looks_like_mlx_chat_value(prompt) and _looks_like_mlx_chat_value(completion):
        prompt, completion = _normalize_mlx_pair(tokenizer, prompt, completion, row)
        options = {"tools": _mlx_row_tools(row), **(row.get("chat_template_kwargs") or {}), "tokenize": False}
        options.pop("continue_final_message", None)  # refused beside add_generation_prompt
        render = partial(tokenizer.apply_chat_template, **options)
        rendered = render(prompt, add_generation_prompt=True)
        if text.startswith(rendered):
            prompt = rendered
        else:
            full_text, end = _split_rendered_chat(render, rendered, prompt, completion)
            prompt = full_text[:end]
    else:
        prompt = _render_mlx_prompt_completion_texts(tokenizer, row, dataset_text_field=dataset_text_field)[0]
    if not text.startswith(prompt):
        return None
    # Encoding only the completion is the cheaper way to find where the prompt ends.
    tail = list(encode_mlx_text(tokenizer, text[len(prompt):], add_special_tokens=False))
    for end in (len(input_ids), len(input_ids) - 1):        # an EOS may have been added
        if tail and input_ids[max(end - len(tail), 0):end] == tail:
            return end - len(tail)
    return _mlx_prompt_completion_boundary(encode_mlx_text(tokenizer, prompt), input_ids, strict=False)


ASSISTANT_ONLY_AFTER_GENERATION_PROMPT = "after_generation_prompt"


def _tokenize_mlx_assistant_messages_row(tokenizer, item, state=None, after_generation_prompt=False):
    messages = (
        item if _looks_like_mlx_chat_messages(item)
        else _select_mlx_messages_or_raw(item, tokenizer)
    )
    if messages is item and not _looks_like_mlx_chat_messages(messages):
        return None
    messages = _normalize_mlx_messages(messages, is_vlm=False, target=tokenizer, row=item)
    if isinstance(messages, str):
        return None
    template_kwargs = (
        dict(item.get("chat_template_kwargs") or {})
        if isinstance(item, Mapping) else {}
    )
    processed = _apply_mlx_chat_template_dict(
        tokenizer,
        messages,
        state,
        return_dict=True,
        tokenize=True,
        return_assistant_tokens_mask=True,
        tools=_mlx_row_tools(item),
        **template_kwargs,
    )
    input_ids = _flatten_mlx_chat_template_field(processed, "input_ids", state=state)
    assistant_mask = None
    if "assistant_masks" in processed:
        assistant_mask = _flatten_mlx_chat_template_field(processed, "assistant_masks", state=state)
        _validate_mlx_assistant_mask(input_ids, assistant_mask, source="text")
    else:
        _validate_mlx_assistant_mask(input_ids, [0] * len(input_ids), source="text")
    stops = _mlx_chat_stops(tokenizer)
    end = stops.end(messages, template_kwargs)
    if end is not None:
        input_ids, assistant_mask = [*input_ids, end[1]], assistant_mask and [*assistant_mask, 1]
    labels = (
        _apply_mlx_text_label_masks(input_ids, assistant_mask=assistant_mask, stops=stops)
        if assistant_mask is not None else None
    )
    if after_generation_prompt and labels is not None and messages[-1].get("role") == "assistant":
        from .distill import chatml_row, supports_byte_offsets

        options = _vlm_row_template_options(item, messages)
        if supports_byte_offsets(tokenizer) or callable(getattr(tokenizer, "encode", None)):
            _, cut = chatml_row(tokenizer, messages, template_kwargs=options)
        else:
            prompt_ids = _apply_mlx_chat_template_ids(
                tokenizer, messages[:-1], state, tokenize=True, add_generation_prompt=True, **options,
            )
            cut = len(prompt_ids) if input_ids[:max(len(prompt_ids) - 1, 0)] == prompt_ids[:-1] else 0
        labels[:cut] = [-100] * min(cut, len(labels))
    return input_ids, labels


def _prepare_labeled_text_dataset(
    dataset,
    tokenizer,
    dataset_text_field="text",
    formatting_func=None,
    append_eos=True,
    completion_only_loss=None,
    assistant_only_loss=False,
):
    formatted = []
    for item in dataset:
        source = formatting_func(item) if formatting_func is not None else item
        sources = source if (
            isinstance(source, list) and not _looks_like_mlx_chat_messages(source)
        ) else [source]
        for row in sources:
            _validate_mlx_image_input(tokenizer, _row_has_images(row))
            tokenized = _tokenize_mlx_prompt_completion_row(
                tokenizer,
                row,
                dataset_text_field=dataset_text_field,
                append_eos=append_eos,
                completion_only_loss=completion_only_loss,
                assistant_only_loss=assistant_only_loss,
            )
            if tokenized is None and assistant_only_loss:
                tokenized = _tokenize_mlx_assistant_messages_row(
                    tokenizer, row,
                    after_generation_prompt=assistant_only_loss == ASSISTANT_ONLY_AFTER_GENERATION_PROMPT,
                )
            if tokenized is None and assistant_only_loss:
                raise ValueError(
                    "You set `assistant_only_loss=True`, but the dataset is not "
                    "conversational. This option is only supported for "
                    "conversational datasets."
                )
            if tokenized is not None and tokenized[0]:
                formatted.append(tokenized)
    return formatted


def _materialize_mlx_token_field(value, field_name, state):
    if state is not None and _contains_mlx_values(value):
        if state.get("reject_mlx_valued"):
            raise ValueError(
                f"Unsloth MLX: pretokenized '{field_name}' is an MLX array; "
                "the prefetch producer must not convert MLX values off the "
                "consumer thread. Use streaming_prefetch_batches=0 "
                "(synchronous mode) for MLX-valued rows."
            )
        state["host_valued"] = False
    return value.tolist() if hasattr(value, "tolist") else value


def _coerce_mlx_token_list(value, field_name, state=None):
    value = _materialize_mlx_token_field(value, field_name, state)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Unsloth MLX: pretokenized '{field_name}' must be a sequence.")
    if value and isinstance(value[0], (list, tuple)):
        raise ValueError(f"Unsloth MLX: pretokenized '{field_name}' must be one sequence.")
    return [int(token) for token in value]


def _mlx_pretokenized_bounds(mask, length):
    if not isinstance(mask, (list, tuple)) or len(mask) != length:
        return 0, length
    kept = mask.count(1)
    if not 0 < kept < length or kept + mask.count(0) != length:
        return 0, length
    start = mask.index(1)
    # Length-based batches cannot represent holes. Never splice separate spans.
    if 0 in mask[start:start + kept]:
        return 0, length
    return start, start + kept


def _mlx_text_pad_id(tokenizer):
    pad_id = getattr(tokenizer, "pad_token_id", None)
    return int(pad_id) if pad_id is not None else 0


def _resolve_mlx_pretokenized_completion_only_loss(dataset, completion_only_loss):
    """Matches SFTTrainer's default, resolved from the first raw row."""
    if completion_only_loss is not None:
        return completion_only_loss
    for item in dataset:
        return isinstance(item, Mapping) and "prompt" in item and "completion" in item
    return False


def _prompt_completion_formatter_conflict(
    dataset, formatting_func, completion_only_loss
):
    """SFTTrainer by default rejects a formatting_func that erases the prompt/completion boundary."""
    if formatting_func is None or completion_only_loss is not None:
        return False
    for item in dataset:
        return isinstance(item, Mapping) and "prompt" in item and "completion" in item
    return False


def _tokenize_mlx_pretokenized_row(
    item,
    *,
    completion_only_loss=None,
    assistant_only_loss=False,
    state=None,
    max_seq_length=None,
    view=None,
):
    if not isinstance(item, Mapping) or "input_ids" not in item:
        return None

    input_ids = _coerce_mlx_token_list(item["input_ids"], "input_ids", state=state)
    labels = None
    if item.get("labels") is not None:
        labels = _coerce_mlx_token_list(item["labels"], "labels", state=state)
        if len(labels) != len(input_ids):
            raise ValueError(
                "Unsloth MLX: pretokenized 'labels' must match 'input_ids' length."
            )

    if completion_only_loss is True and item.get("completion_mask") is not None:
        completion_mask = _coerce_mlx_token_list(
            item["completion_mask"], "completion_mask", state=state,
        )
        if len(completion_mask) != len(input_ids):
            raise ValueError(
                "Unsloth MLX: pretokenized 'completion_mask' must match "
                "'input_ids' length."
            )
        labels = labels if labels is not None else list(input_ids)
        labels = [
            int(label) if int(mask) != 0 else -100
            for label, mask in zip(labels, completion_mask)
        ]

    assistant_masks = item.get("assistant_masks")
    if assistant_only_loss and assistant_masks is None and labels is None:
        raise ValueError(
            "Unsloth MLX: pretokenized assistant_only_loss=True rows must "
            "include 'assistant_masks' or explicit 'labels'."
        )

    # Match TRL's collator: pretokenized assistant_masks are labels metadata.
    if assistant_masks is not None:
        assistant_mask = _coerce_mlx_token_list(
            assistant_masks, "assistant_masks", state=state,
        )
        if len(assistant_mask) != len(input_ids):
            raise ValueError(
                "Unsloth MLX: pretokenized 'assistant_masks' must match "
                "'input_ids' length."
            )
        if assistant_only_loss:
            _validate_mlx_assistant_mask(
                input_ids, assistant_mask, source="pretokenized",
            )
        labels = labels if labels is not None else list(input_ids)
        labels = _apply_mlx_text_label_masks(
            labels,
            assistant_mask=assistant_mask,
        )

    attention = item.get("attention_mask")
    start, stop = 0, len(input_ids)
    if attention is not None:
        attention = _materialize_mlx_token_field(attention, "attention_mask", state)
        start, stop = _mlx_pretokenized_bounds(attention, len(input_ids))
    if max_seq_length is not None:
        stop = min(stop, start + max_seq_length)
    if start or stop < len(input_ids):
        input_ids = input_ids[start:stop]
        if labels is not None:
            labels = labels[start:stop]
    if view is not None:
        for field in ("attention_mask", "completion_mask", "assistant_masks"):
            mask = attention if field == "attention_mask" else item.get(field)
            if hasattr(mask, "tolist"):
                mask = mask.tolist()
            if isinstance(mask, (list, tuple)) and (
                not mask or not isinstance(mask[0], (list, tuple))
            ):
                view[field] = list(mask[start:stop])
    return input_ids, labels


def _prepare_pretokenized_text_dataset(
    dataset,
    *,
    tokenizer=None,
    completion_only_loss=None,
    assistant_only_loss=False,
):
    completion_only_loss = _resolve_mlx_pretokenized_completion_only_loss(
        dataset,
        completion_only_loss,
    )
    formatted = []
    saw_pretokenized = False
    saw_other = False
    label_states = []
    for item in dataset:
        _validate_mlx_image_input(tokenizer, _row_has_images(item))
        sources = item if (
            isinstance(item, list) and not _looks_like_mlx_chat_messages(item)
        ) else [item]
        for row in sources:
            tokenized = _tokenize_mlx_pretokenized_row(
                row,
                completion_only_loss=completion_only_loss,
                assistant_only_loss=assistant_only_loss,
            )
            if tokenized is not None:
                saw_pretokenized = True
                label_states.append(tokenized[1] is not None)
                if len(tokenized[0]) >= 2:
                    formatted.append(tokenized)
            else:
                saw_other = True
    if saw_pretokenized and saw_other:
        raise ValueError(
            "Unsloth MLX: pretokenized text datasets with 'input_ids' cannot "
            "be mixed with rows that need text formatting/tokenization."
        )
    if label_states:
        has_labels = label_states[0]
        if any(has_labels != state for state in label_states):
            raise ValueError(
                "Unsloth MLX: pretokenized rows with labels/completion_mask "
                "must not be mixed with rows that do not provide labels."
            )
    return formatted, saw_pretokenized


def _ensure_reiterable_text_dataset(dataset):
    """Materialize one-shot text iterables before probing for labeled rows."""
    if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        return dataset
    return list(dataset)


def _is_mlx_lazy_text_source(dataset):
    try:
        from datasets import Dataset as HFDataset
        from datasets import IterableDataset as HFIterableDataset
    except ImportError:
        pass
    else:
        if isinstance(dataset, HFIterableDataset):
            return True
        if isinstance(dataset, HFDataset):
            return False
    if isinstance(dataset, Sequence):
        return False
    if isinstance(dataset, Iterator):
        return True
    source_mro = type(dataset).__mro__
    # Map-style methods may be unusable, so they are not probed just to classify the source.
    if any("__iter__" in cls.__dict__ for cls in source_mro):
        return True
    # A source with only __getitem__ iterates via Python's sequence fallback, so it stays lazy.
    has_getitem = any("__getitem__" in cls.__dict__ for cls in source_mro)
    has_len = any("__len__" in cls.__dict__ for cls in source_mro)
    return has_getitem and not has_len


def _is_mlx_hf_iterable_text_source(dataset):
    """Checked via sys.modules so datasets is never imported; an unimported package has no instances."""
    hf_datasets = sys.modules.get("datasets")
    hf_iterable = getattr(hf_datasets, "IterableDataset", None)
    return hf_iterable is not None and isinstance(dataset, hf_iterable)


def _mlx_lazy_text_source(dataset):
    return getattr(dataset, "_mlx_source_dataset", dataset)


class _MLXIterableTokenizedDatasetView:
    """Deliberately has no __len__ or __getitem__; keeps the source's replay or one-shot behavior."""

    _INVALIDATED_SOURCE_METADATA = frozenset((
        "column_names", "features", "info", "num_columns", "supervised_keys",
    ))

    def __init__(
        self,
        dataset,
        tokenizer,
        *,
        dataset_text_field="text",
        formatting_func=None,
        append_eos=True,
        completion_only_loss=None,
        assistant_only_loss=False,
        max_seq_length=None,
        response_mask_fn=None,
    ):
        self._mlx_source_dataset = dataset
        self._tokenizer = tokenizer
        self._dataset_text_field = dataset_text_field
        self._formatting_func = formatting_func
        self._append_eos = append_eos
        self._completion_only_loss = completion_only_loss
        self._assistant_only_loss = assistant_only_loss
        self._max_seq_length = max_seq_length
        self._response_mask_fn = response_mask_fn

    def __getattr__(self, name):
        """Exposes public metadata and cursor state, not raw transforms."""
        if name.startswith("_") or name in self._INVALIDATED_SOURCE_METADATA:
            raise AttributeError(name)
        value = getattr(self._mlx_source_dataset, name)
        if callable(value):
            raise AttributeError(name)
        return value

    def set_epoch(self, epoch):
        set_epoch = getattr(self._mlx_source_dataset, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

    def set_response_mask(self, mask_fn):
        self._response_mask_fn = mask_fn

    def set_tokenizer(self, tokenizer):
        self._tokenizer = tokenizer

    def _iter_tokenized_rows(
        self, dataset=None, *, state=None, include_source=False,
    ):
        source = self._mlx_source_dataset if dataset is None else dataset
        return _iter_lazy_tokenized_text_rows(
            source,
            self._tokenizer,
            dataset_text_field=self._dataset_text_field,
            formatting_func=self._formatting_func,
            append_eos=self._append_eos,
            completion_only_loss=self._completion_only_loss,
            assistant_only_loss=self._assistant_only_loss,
            max_seq_length=self._max_seq_length,
            response_mask_fn=self._response_mask_fn,
            state=state,
            include_source=include_source,
        )

    def __iter__(self):
        for source, input_ids, labels in self._iter_tokenized_rows(
            include_source=True,
        ):
            row = dict(source) if isinstance(source, Mapping) else {}
            row["input_ids"] = list(input_ids)
            row.pop("labels", None)
            if labels is not None:
                row["labels"] = list(labels)
            yield row


def _labeled_row_has_supervision(labels, max_seq_length):
    # An all-masked batch aborts training; labels[1:max_seq_length] follows the causal shift and length cap.
    if labels is None:
        return True
    return any(int(x) != -100 for x in labels[1:max_seq_length])


class _HostStagedTextBatch:
    """host_valued is False if any field arrived as an MLX array, which the prefetch producer rejects."""

    __slots__ = ("ids", "lengths_info", "labels", "host_valued")

    def __init__(self, ids, lengths_info, labels, host_valued=True):
        self.ids = ids
        self.lengths_info = lengths_info
        self.labels = labels
        self.host_valued = host_valued


def _is_host_valued_field(value):
    return not _contains_mlx_values(value)


def _finalize_text_batch(staged):
    """The single point where staged text batches become MLX arrays."""
    labels_array = (
        mx.array(staged.labels) if staged.labels is not None else None
    )
    return mx.array(staged.ids), mx.array(staged.lengths_info), labels_array


def _stage_tokenized_text_batch(
    batch_items,
    max_seq_length,
    pad_id=0,
    labels_expected=None,
    host_valued=None,
    width_policy=None,
):
    """No MLX work here; the lazy pipeline passes host_valued, as row normalization hides MLX origin."""
    valid_items = [item for item in batch_items if item is not None]
    lengths = [
        0 if item is None else min(len(item[0]), max_seq_length)
        for item in batch_items
    ]
    max_length = max(lengths)
    if max_length == 0:
        max_length = min(2, max_seq_length)
    if width_policy is not None:
        # True lengths stay in lengths_info, so masking is unaffected.
        endpoint = width_policy(max_length)
        if endpoint is not None:
            max_length = endpoint
    batch_ids = np.full((len(batch_items), max_length), int(pad_id), dtype=np.int32)
    has_labels = (
        valid_items[0][1] is not None
        if valid_items else bool(labels_expected)
    )
    if any(
        (labels is not None) != has_labels
        for ids, labels in valid_items
    ):
        raise ValueError(
            "Unsloth MLX: pretokenized rows with labels/completion_mask must "
            "not be batched with rows that do not provide labels."
        )
    if host_valued is None:
        host_valued = all(
            _is_host_valued_field(item[0])
            and (item[1] is None or _is_host_valued_field(item[1]))
            for item in valid_items
        )
    batch_labels = (
        np.full((len(batch_items), max_length), -100, dtype=np.int64)
        if has_labels else None
    )
    for row_idx, item in enumerate(batch_items):
        if item is None:
            continue
        ids, labels = item
        length = lengths[row_idx]
        batch_ids[row_idx, :length] = ids[:length]
        if batch_labels is not None:
            batch_labels[row_idx, :length] = labels[:length]
    lengths_info = [[0, length] for length in lengths]
    return _HostStagedTextBatch(batch_ids, lengths_info, batch_labels, host_valued)


def _create_tokenized_text_batch(batch_items, max_seq_length, pad_id=0,
                                 labels_expected=None):
    # host_valued=True skips the provenance scan: this finalizes immediately.
    return _finalize_text_batch(_stage_tokenized_text_batch(
        batch_items, max_seq_length, pad_id=pad_id,
        labels_expected=labels_expected, host_valued=True,
    ))


def _create_labeled_text_batch(batch_items, max_seq_length, pad_id=0):
    return _create_tokenized_text_batch(batch_items, max_seq_length, pad_id=pad_id)


_INT32_MIN = -(2 ** 31)
_INT32_MAX = 2 ** 31 - 1


def _compact_token_row(values):
    """Read-only int32 array for a 1-D integer row that fits int32, else a tuple of ints."""
    wide = None
    if isinstance(values, (list, tuple)):
        # fromiter coerces each element like int().
        try:
            wide = np.fromiter(values, dtype=np.int64, count=len(values))
        except (TypeError, ValueError, OverflowError):
            wide = None
    else:
        try:
            array = np.asarray(values)
        except Exception:
            array = None
        if array is not None and array.ndim == 1 and array.dtype.kind in "iu":
            wide = array
    if wide is not None and (
        wide.size == 0
        or (int(wide.min()) >= _INT32_MIN and int(wide.max()) <= _INT32_MAX)
    ):
        compact = wide.astype(np.int32)
        compact.flags.writeable = False
        return compact
    return tuple(int(token) for token in values)


def _token_row_key(values):
    if isinstance(values, np.ndarray):
        return tuple(values.tolist())
    return values


def _count_supervised_labels(window):
    if isinstance(window, np.ndarray):
        return int(np.count_nonzero(window != -100))
    return len(window) - window.count(-100)


@dataclass(frozen=True, eq=False)
class _FiniteTextRow:
    input_ids: tuple
    offset: int = 0
    labels: tuple | None = None

    # By value: a compact row equals its tuple twin.
    def _key(self):
        return (
            _token_row_key(self.input_ids),
            self.offset,
            None if self.labels is None else _token_row_key(self.labels),
        )

    def __eq__(self, other):
        if other.__class__ is not self.__class__:
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self):
        return hash(self._key())


def _finite_text_pad_width(raw_width, *, pad_to_multiple=0, minimum_width=1,
                           max_seq_length):
    """Fixed order: round up to 1 + k * pad_to_multiple, then minimum width, then the max_seq_length cap."""
    width = int(raw_width)
    if pad_to_multiple:
        width = 1 + pad_to_multiple * (
            (width + pad_to_multiple - 1) // pad_to_multiple
        )
    if width < minimum_width:
        width = minimum_width
    return min(int(max_seq_length), width)


class _FiniteVisitMixin:

    __slots__ = ()

    _VISIT_POLICIES = ("identity", "epoch_permute")

    @property
    def visit_policy(self):
        return self._visit_policy

    def batch_index_for_visit(self, absolute_visit):
        """epoch_permute keeps the stored order for epoch 0, then permutes by seed and epoch, never ambient RNG."""
        count = len(self._schedule)
        if count == 0:
            raise ValueError("cannot resolve a visit on an empty schedule")
        # operator.index rejects fractional visits instead of truncating them.
        visit = operator.index(absolute_visit)
        if visit < 0:
            raise ValueError("absolute_visit must be non-negative")
        epoch, position = divmod(visit, count)
        if self._visit_policy != "epoch_permute" or epoch == 0:
            return position
        cached = self._visit_epoch_cache
        if cached is None or cached[0] != epoch:
            cached = (epoch, self._build_visit_permutation(epoch))
            self._visit_epoch_cache = cached
        return cached[1][position]

    def _build_visit_permutation(self, epoch):
        rng = np.random.RandomState(
            (int(self._visit_seed) + int(epoch)) % (2 ** 32)
        )
        return tuple(
            int(index) for index in rng.permutation(len(self._schedule))
        )

    # The original cut stays until the shape planner settles, since sorting can add compiled shapes.
    def install_length_sorted_windows(self, schedule, widths=None):
        self._window_sort_layouts = {
            False: (self._schedule, self._widths),
            True: (
                tuple(tuple(batch) for batch in schedule),
                None if widths is None else tuple(int(x) for x in widths),
            ),
        }
        self.use_length_sorted_windows(True)

    @property
    def has_window_sort_choice(self):
        return getattr(self, "_window_sort_layouts", None) is not None

    def use_length_sorted_windows(self, enabled):
        self._schedule, self._widths = self._window_sort_layouts[bool(enabled)]

    def settle_window_sort(self):
        self._window_sort_layouts = None


class FiniteTextBatchPlan(_FiniteVisitMixin):

    __slots__ = (
        "_rows",
        "_schedule",
        "_widths",
        "max_seq_length",
        "pad_id",
        "minimum_width",
        "pad_to_multiple",
        "label_dtype",
        "_shape_plan",
        "_visit_policy",
        "_visit_seed",
        "_visit_epoch_cache",
        "_cycle_length",
        "_cce_capacities",
        "_padding_free_capacities",
        "_window_sort_layouts",
    )

    def __init__(
        self,
        rows,
        schedule,
        *,
        max_seq_length,
        pad_id,
        minimum_width=1,
        pad_to_multiple=0,
        widths=None,
        label_dtype=np.int64,
        visit_policy="identity",
        visit_seed=None,
        cycle_length=None,
    ):
        self._rows = tuple(rows)
        self._schedule = tuple(tuple(batch) for batch in schedule)
        self._widths = None if widths is None else tuple(int(x) for x in widths)
        self.max_seq_length = int(max_seq_length)
        self.pad_id = int(pad_id)
        self.minimum_width = int(minimum_width)
        self.pad_to_multiple = int(pad_to_multiple)
        self.label_dtype = np.dtype(label_dtype)
        self._shape_plan = None
        self._cce_capacities = {}
        self._padding_free_capacities = {}
        self._window_sort_layouts = None
        self._visit_policy = str(visit_policy)
        # Normalized eagerly so a plan rebuilt on resume derives identical visits, whatever the ambient RNG state.
        self._visit_seed = (
            None if self._visit_policy == "identity"
            else _normalize_seed(visit_seed)
        )
        self._visit_epoch_cache = None
        # Micro-batches per dataset pass, not len(schedule), which num_batches can extend over several passes.
        self._cycle_length = (
            None if cycle_length is None else max(1, int(cycle_length))
        )
        if self.max_seq_length < 1:
            raise ValueError("max_seq_length must be positive")
        if self.minimum_width < 0:
            raise ValueError("minimum_width must be non-negative")
        if self.pad_to_multiple < 0:
            raise ValueError("pad_to_multiple must be non-negative")
        if self._widths is not None and len(self._widths) != len(self._schedule):
            raise ValueError("widths must contain one entry per scheduled batch")
        if self._visit_policy not in self._VISIT_POLICIES:
            raise ValueError(
                f"visit_policy must be one of {self._VISIT_POLICIES}, "
                f"got {visit_policy!r}"
            )

    @property
    def rows(self):
        return self._rows

    @property
    def schedule(self):
        return self._schedule

    @property
    def widths(self):
        return self._widths

    def __len__(self):
        return len(self._schedule)

    @property
    def cycle_length(self):
        return self._cycle_length

    def batch_width(self, index):
        # Explicit widths are authoritative, so skip the per-row length scan.
        if self._widths is not None:
            return self._widths[int(index)]
        batch_indices = self._schedule[index]
        lengths = [
            0
            if row_index is None
            else min(
                len(self._rows[int(row_index)].input_ids),
                self.max_seq_length,
            )
            for row_index in batch_indices
        ]
        return _finite_text_pad_width(
            max(lengths, default=0),
            pad_to_multiple=self.pad_to_multiple,
            minimum_width=self.minimum_width,
            max_seq_length=self.max_seq_length,
        )

    def batch_family(self, index):
        batch_indices = self._schedule[index]
        real_rows = [
            self._rows[int(row_index)]
            for row_index in batch_indices
            if row_index is not None
        ]
        has_labels = bool(
            (real_rows and real_rows[0].labels is not None)
            or (
                not real_rows
                and self._rows
                and self._rows[0].labels is not None
            )
        )
        batch_size = len(batch_indices)
        return (
            "text_tuple_3",
            ((batch_size, "sequence"), "int32"),
            ((batch_size, 2), "int32"),
            (
                ((batch_size, "sequence"), self.label_dtype.name)
                if has_labels else None
            ),
        )

    def set_shape_plan(self, shape_plan):
        if getattr(shape_plan.report, "action", None) not in ("exact", "bucket"):
            raise ValueError("only exact or bucket shape plans can be installed")
        self._shape_plan = shape_plan

    def configure_cce_compaction(self, enabled=True):
        self._cce_capacities = {}
        if not enabled:
            return
        row_counts = {}

        def supervised(row_index):
            count = row_counts.get(row_index)
            if count is None:
                row = self._rows[row_index]
                end = min(len(row.input_ids), self.max_seq_length)
                start = max(1, row.offset)
                if row.labels is None:
                    count = max(0, end - start)
                else:
                    count = _count_supervised_labels(row.labels[start:end])
                row_counts[row_index] = count
            return count

        counts = {}
        for index, batch_indices in enumerate(self._schedule):
            count = sum(
                supervised(row_index)
                for row_index in batch_indices if row_index is not None
            )
            family = self.batch_family(index)
            widths = {self.batch_width(index)}
            if self._shape_plan is not None:
                widths.add(self._shape_plan.endpoint_for(family, min(widths)))
            for width in widths:
                key = (family, width)
                counts[key] = max(counts.get(key, 0), count)
        # A fixed capacity per admitted shape avoids extra compiled variants.
        for (family, width), count in counts.items():
            capacity = max(256, ((count + 255) // 256) * 256)
            tokens = family[1][0][0] * (width - 1)
            if capacity * 2 <= tokens:
                self._cce_capacities[family, width] = capacity

    def configure_padding_free(self, enabled=True, indices=None):
        """One fixed capacity per (family, width) adds no compiled variants; returns (padding-free shapes, all shapes)."""
        self._padding_free_capacities = {}
        if not enabled:
            return 0, 0
        counts = {}
        for index in range(len(self._schedule)) if indices is None else indices:
            batch_indices, family = self._schedule[index], self.batch_family(index)
            widths = {self.batch_width(index)}
            if self._shape_plan is not None:
                widths.add(self._shape_plan.endpoint_for(family, min(widths)))
            for width in widths:
                tokens = sum(
                    min(len(self._rows[row_index].input_ids), self.max_seq_length, width - 1)
                    for row_index in batch_indices if row_index is not None
                )
                counts[family, width] = max(counts.get((family, width), 0), tokens)
        for (family, width), count in counts.items():
            capacity = _padding_free_capacity(count, family[1][0][0], width - 1)
            if capacity is not None:
                self._padding_free_capacities[family, width] = capacity
        return len(self._padding_free_capacities), len(counts)

    def _padding_free_batch(self, index, width, capacity, cce_capacity):
        """Dummy tail tokens are unsupervised and map to spare pad slots so slots stays injective."""
        batch_indices = self._schedule[index]
        span = width - 1
        ids = np.full(capacity + 1, self.pad_id, dtype=np.int32)
        labels = np.full(capacity + 1, -100, dtype=self.label_dtype)
        slots = np.empty(capacity, dtype=np.int32)
        row_mask = np.zeros((len(batch_indices), span), dtype=np.bool_)
        total = 0
        for batch_row, row_index in enumerate(batch_indices):
            if row_index is None:
                continue
            row = self._rows[row_index]
            end = min(len(row.input_ids), self.max_seq_length, width)
            count = min(end, span)
            if count <= 0:
                continue
            if total + count > capacity:
                raise RuntimeError("Unsloth MLX: padding-free batch exceeds its planned capacity.")
            source = row.input_ids if row.labels is None else row.labels
            targets = np.array(source[1:end], dtype=self.label_dtype)
            targets[np.arange(1, end) < row.offset] = -100
            ids[total:total + count] = row.input_ids[:count]
            labels[total + 1:total + end] = targets
            slots[total:total + count] = batch_row * span + np.arange(count)
            row_mask[batch_row, :count] = True
            total += count
        slots[total:] = np.flatnonzero(~row_mask.reshape(-1))[:capacity - total]
        batch = (
            mx.array(ids[None]),
            mx.array([[0, total + 1]], dtype=mx.int32),
            mx.array(labels[None]),
        )
        if cce_capacity is not None:
            selected = np.flatnonzero(labels[1:] != -100)
            indices = np.full(cce_capacity, -1, dtype=np.int32)
            indices[:len(selected)] = selected
            batch += (mx.array(indices),)
        return (*batch, (mx.array(slots), mx.array(row_mask)))

    def prepare_cce_batch(self, index, batch):
        width = batch[0].shape[1]
        capacity = self._cce_capacities.get((self.batch_family(index), width))
        flat = self._padding_free_capacities.get((self.batch_family(index), width))
        if flat is not None:
            # The head still sees prompt tokens on the flat stream, so any capacity below it pays.
            return self._padding_free_batch(
                index, width, flat, capacity if capacity is not None and capacity < flat else None)
        if capacity is None:
            return batch
        selected = []
        for batch_row, row_index in enumerate(self._schedule[index]):
            if row_index is None:
                continue
            row = self._rows[row_index]
            end = min(len(row.input_ids), self.max_seq_length, width)
            start = max(1, row.offset)
            if end <= start:
                continue
            positions = np.arange(start, end, dtype=np.int64)
            if row.labels is not None:
                positions = positions[
                    np.asarray(row.labels[start:end], dtype=np.int64) != -100
                ]
            selected.extend((positions + (batch_row * (width - 1) - 1)).tolist())
        indices = np.full(capacity, -1, dtype=np.int32)
        indices[:len(selected)] = selected
        return (*batch, mx.array(indices))

    def materialize(self, index, *, phase=None):
        batch_indices = self._schedule[index]
        selected = [
            None if row_index is None else self._rows[int(row_index)]
            for row_index in batch_indices
        ]
        real_rows = [row for row in selected if row is not None]
        has_labels = bool(
            (real_rows and real_rows[0].labels is not None)
            or (
                not real_rows
                and self._rows
                and self._rows[0].labels is not None
            )
        )
        if any((row.labels is not None) != has_labels for row in real_rows):
            raise ValueError(
                "Unsloth MLX: labeled and unlabeled text rows cannot share a batch."
            )

        lengths = [
            0 if row is None else min(len(row.input_ids), self.max_seq_length)
            for row in selected
        ]
        raw_width = self.batch_width(index)
        width = raw_width
        if self._shape_plan is not None and phase is not None:
            family = self.batch_family(index)
            width = self._shape_plan.endpoint_for(family, raw_width)
            if not self._shape_plan.allows(
                family, raw_width, phase,
            ):
                raise RuntimeError(
                    "Unsloth MLX: compiled text batch signature was not "
                    "admitted by the finite shape plan."
                )
        batch_ids = np.full(
            (len(selected), width), self.pad_id, dtype=np.int32,
        )
        batch_labels = (
            np.full((len(selected), width), -100, dtype=self.label_dtype)
            if has_labels else None
        )
        lengths_info = np.zeros((len(selected), 2), dtype=np.int32)

        for row_index, (row, length) in enumerate(zip(selected, lengths)):
            if row is None:
                continue
            lengths_info[row_index] = (int(row.offset), length)
            batch_ids[row_index, :length] = row.input_ids[:length]
            if batch_labels is not None:
                batch_labels[row_index, :length] = row.labels[:length]

        return (
            mx.array(batch_ids),
            mx.array(lengths_info),
            mx.array(batch_labels) if batch_labels is not None else None,
        )

    def __getitem__(self, index):
        return self.materialize(index)

    def materialize_all(self):
        batches = [self[index] for index in range(len(self))]
        mx.eval(
            [batch for batch, _lengths, _labels in batches]
            + [lengths for _batch, lengths, _labels in batches]
            + [labels for _batch, _lengths, labels in batches if labels is not None]
        )
        return batches


def _finite_text_rows(tokenized, *, with_offsets=False):
    rows = []
    for item in tokenized:
        if with_offsets:
            input_ids, offset = item
            labels = None
        else:
            input_ids, labels = item
            offset = 0
        rows.append(
            _FiniteTextRow(
                _compact_token_row(input_ids),
                int(offset),
                None if labels is None else _compact_token_row(labels),
            )
        )
    return tuple(rows)


def _shuffled_full_batch_schedule(
    row_count,
    batch_size,
    *,
    sort_key,
    num_batches,
    seed,
    keep_remainder=False,
):
    if row_count < (1 if keep_remainder else batch_size):
        raise ValueError(
            f"Dataset must have at least batch_size={batch_size}"
            f" examples but only has {row_count}."
        )
    indices = sorted(range(row_count), key=sort_key)
    groups = [
        tuple(indices[start : start + batch_size])
        for start in range(0, row_count if keep_remainder else row_count - batch_size + 1, batch_size)
    ]
    # Plan-local RNG with a canonicalized seed, so a resume in a fresh process can rebuild the schedule.
    rng = np.random.RandomState(_normalize_seed(seed))
    schedule = []
    while True:
        for group_index in rng.permutation(len(groups)):
            schedule.append(groups[int(group_index)])
            if num_batches is not None and len(schedule) >= num_batches:
                return tuple(schedule), len(groups)
        if num_batches is None:
            return tuple(schedule), len(groups)


def _create_tokenized_text_plan(tokenized, batch_size, max_seq_length,
                                num_batches=None, seed=42, pad_id=0, keep_remainder=False):
    tokenized = [
        row for row in tokenized
        if _labeled_row_has_supervision(row[1], max_seq_length)
    ]
    schedule, cycle_length = _shuffled_full_batch_schedule(
        len(tokenized),
        batch_size,
        sort_key=lambda index: len(tokenized[index][0]),
        num_batches=num_batches,
        seed=seed,
        keep_remainder=keep_remainder,
    )
    return FiniteTextBatchPlan(
        _finite_text_rows(tokenized),
        schedule,
        cycle_length=cycle_length,
        max_seq_length=max_seq_length,
        pad_id=pad_id,
        # Only one full shuffled cycle can be re-permuted per epoch; truncated or expanded schedules replay as stored.
        visit_policy="epoch_permute" if num_batches is None else "identity",
        visit_seed=seed,
    )


def _create_tokenized_text_batches(tokenized, batch_size, max_seq_length,
                                   num_batches=None, seed=42, pad_id=0):
    return _create_tokenized_text_plan(
        tokenized,
        batch_size,
        max_seq_length,
        num_batches=num_batches,
        seed=seed,
        pad_id=pad_id,
    ).materialize_all()


def _create_labeled_text_batches(tokenized, batch_size, max_seq_length,
                                 num_batches=None, seed=42, pad_id=0):
    return _create_tokenized_text_batches(
        tokenized,
        batch_size,
        max_seq_length,
        num_batches=num_batches,
        seed=seed,
        pad_id=pad_id,
    )


def _iterate_tokenized_text_batches(tokenized, batch_size, max_seq_length,
                                    seed=42, loop=False, pad_id=0):
    tokenized = [
        row for row in tokenized
        if _labeled_row_has_supervision(row[1], max_seq_length)
    ]
    if len(tokenized) < batch_size:
        raise ValueError(
            f"Dataset must have at least batch_size={batch_size}"
            f" examples but only has {len(tokenized)}."
        )

    idx = sorted(range(len(tokenized)), key=lambda i: len(tokenized[i][0]))
    batch_idx = [
        idx[i : i + batch_size]
        for i in range(0, len(idx) - batch_size + 1, batch_size)
    ]
    if seed is not None:
        np.random.seed(int(seed))

    while True:
        for batch_group_idx in np.random.permutation(len(batch_idx)):
            batch_items = [tokenized[i] for i in batch_idx[batch_group_idx]]
            yield _create_tokenized_text_batch(
                batch_items, max_seq_length, pad_id=pad_id
            )
        if not loop:
            break


def _iterate_labeled_text_batches(tokenized, batch_size, max_seq_length,
                                  seed=42, loop=False, pad_id=0):
    yield from _iterate_tokenized_text_batches(
        tokenized,
        batch_size,
        max_seq_length,
        seed=seed,
        loop=loop,
        pad_id=pad_id,
    )


_VLM_SIZES_ONLY = contextvars.ContextVar("vlm_sizes_only", default=False)
_VLM_KEPT_PICTURES = contextvars.ContextVar("vlm_kept_pictures", default=None)


@contextlib.contextmanager
def _vlm_sizes_only(library_code):
    """Shapes and ids only: the cheap resize filter is for library processors; custom ones get real pixels."""
    token = _VLM_SIZES_ONLY.set(library_code)
    try:
        yield
    finally:
        _VLM_SIZES_ONLY.reset(token)


@contextlib.contextmanager
def _vlm_kept_pictures(pictures):
    token = _VLM_KEPT_PICTURES.set(pictures)
    try:
        yield
    finally:
        _VLM_KEPT_PICTURES.reset(token)


def _resize_vlm_images(images, image_size):
    from PIL import Image

    target = (image_size, image_size) if isinstance(image_size, int) else image_size
    sizes_only = _VLM_SIZES_ONLY.get()
    resample = Image.Resampling.NEAREST if sizes_only else Image.Resampling.LANCZOS
    pictures = _VLM_KEPT_PICTURES.get()
    resized = []
    for image in images:
        source = id(image)
        keep = pictures is not None and source in pictures
        if keep and pictures[source] is not None and pictures[source][0] is image_size:
            resized.append(pictures[source][1])
            continue
        if isinstance(image, (bytes, dict, str, os.PathLike)):
            from io import BytesIO
            if isinstance(image, dict):
                image = image.get("bytes") or image.get("path") or image.get("url")
            if isinstance(image, str) and image.startswith(("http://", "https://")):
                from unsloth_zoo.vision_utils import fetch_remote_media_bytes
                image = fetch_remote_media_bytes(image)
            elif isinstance(image, str) and image.startswith("data:image"):
                from base64 import b64decode
                image = b64decode(image.split("base64,", 1)[1])
            elif isinstance(image, str) and image.startswith("file://"):
                from unsloth_zoo.vision_utils import resolve_file_uri_to_path
                image = resolve_file_uri_to_path(image)
            if isinstance(image, bytes):
                image = BytesIO(image)
            from unsloth_zoo.image_orientation import turn_upright
            image = turn_upright(Image.open(image))
        if isinstance(image, Image.Image):
            if not (sizes_only and isinstance(image_size, int)):
                image = image.convert("RGB")
            if _is_vlm_no_resize_image_size(image_size):
                pass
            elif sizes_only and getattr(image_size, "func", None) is _shrink_to_processor_size:
                image = image_size(image, resample=resample)
            elif callable(image_size):
                image = image_size(image)
            elif isinstance(image_size, int):
                # Only shrink, as processors handle upscaling; scale by the larger side so tall images shrink too.
                width, height = image.size
                side = max(width, height)
                if side > image_size:
                    new_width = max(1, (width * image_size + side // 2) // side)
                    new_height = max(1, (height * image_size + side // 2) // side)
                    image = image.resize((new_width, new_height), resample)
                if sizes_only:
                    image = image.convert("RGB")
            else:
                image = image.resize(target, resample)
            resized.append(image)
            if keep and pictures[source] is None:
                pictures[source] = (image_size, image)
            elif keep:
                del pictures[source]
        else:
            resized.append(image)
    return resized


def _vlm_vision_part_state(messages):
    bare_placeholder_types = set()
    has_media_payload = False
    if not isinstance(messages, list):
        return bare_placeholder_types, has_media_payload
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content", "")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") not in ("image", "image_url", "input_image",
                                       "video", "video_url", "input_video"):
                continue
            if any(key in part for key in ("image", "image_url", "input_image",
                                           "video", "video_url", "input_video")):
                has_media_payload = True
            else:
                bare_placeholder_types.add(part.get("type"))
    return bare_placeholder_types, has_media_payload


_VIDEO_PART_TYPES = ("video", "video_url", "input_video")
# Frames, and pictures that a row wants in a size of its own. A size in one part can be meant for a column's picture.
_VLM_ORIGINAL_SIZE_KEYS = (*_VIDEO_PART_TYPES, "videos", "resized_height", "resized_width", "min_pixels", "max_pixels")


# A class, so no dataset field can forge an already-decoded clip.
_DecodedClip = collections.namedtuple("_DecodedClip", ("frames", "fps"))


def _is_decoded_clip(video):
    """A frames array/tensor, or a list of them; a list of frame paths still needs fetch_video."""
    if hasattr(video, "shape"):
        return True
    return isinstance(video, (list, tuple)) and bool(video) and hasattr(video[0], "shape")


def _video_part_payload(part):
    for key in _VIDEO_PART_TYPES:
        value = part.get(key)
        if value is not None:
            # OpenAI-style {"url": ...} and HF datasets' Video feature {"path": ...}.
            if isinstance(value, dict):
                for inner in ("url", "path"):
                    if isinstance(value.get(inner), str):
                        return value[inner]
            return value
    return None


def _require_video_runtime():
    import importlib.util

    # HF video processors and the frame decoder need torch, which the MLX extra does not install.
    if importlib.util.find_spec("torch") is None:
        raise ImportError(
            "Unsloth MLX VLM: video rows need PyTorch and torchvision for frame decoding and the "
            "processor's video path. Install them with `pip install torch torchvision`."
        )


def _video_element_dict(video):
    if isinstance(video, dict):
        if "video" in video:
            return video
        if isinstance(video.get("path"), str):
            return {**video, "video": video["path"]}
        return {"video": video}
    return {"video": video}


def _missing_local_video(element):
    from unsloth_zoo.vision_utils import _ffmpeg_protocol, _is_network_share, resolve_file_uri_to_path

    path = element.get("video")
    if not isinstance(path, str) or _ffmpeg_protocol(path) not in ("", "file"):
        return None
    try:
        path = resolve_file_uri_to_path(path)
        if not path or path[:5].lower() == "file:" or _is_network_share(path):
            return None
        os.stat(path)
    except FileNotFoundError:
        return path
    except (OSError, ValueError):
        return None


def _vlm_size_factor(processor):
    """CUDA's frame resize factor, patch_size * 2; None keeps fetch_video's default."""
    for name in ("video_processor", "image_processor"):
        patch = getattr(getattr(processor, name, None), "patch_size", None)
        if isinstance(patch, dict):
            patch = (patch.get("height"), patch.get("width"))
        if isinstance(patch, (tuple, list)) and patch and all(isinstance(p, int) and p > 0 for p in patch):
            # As CUDA: a non-square patch resizes on the least common multiple.
            patch = math.lcm(*patch)
        if isinstance(patch, int) and patch > 0:
            return patch * 2
    return None


def _vlm_clip_frames(processor):
    """Frames per clip the processor takes at inference; None reads clips at 2 frames per second."""
    video_processor = getattr(processor, "video_processor", None)
    if video_processor is None:
        return None
    from unsloth_zoo.vision_utils import _fixed_frame_count
    return _fixed_frame_count(video_processor)


def _bind_prompt_media(row, messages, *kinds):
    row = dict(row)
    for kind in kinds:
        parts = [
            part for message in messages if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") == kind
        ]
        if not parts:
            continue
        keys = (kind + "s", kind) if kind != "audio" else ("audio", "audios")
        column = []
        for key in keys:
            value = row.get(key)
            if value is not None:
                column = value if isinstance(value, list) else [value]
                column = [item for item in column if item is not None]
                if kind == "video" and column:
                    row[key] = column = [
                        {k: v for k, v in item.items() if v is not None} if isinstance(item, dict) else item
                        for item in column
                    ]
                if column:
                    break
        aliases = _AUDIO_PART_TYPES if kind == "audio" else (kind,)
        inline = [next((part[k] for k in aliases if k in part), None) for part in parts]
        bare = [part for part, value in zip(parts, inline) if value is None]
        if kind == "image" and not bare and row.get("images") is None:
            continue
        if len(bare) in (0, len(parts)) and len(column) in (0, len(parts)):
            if kind == "image" and bare and column:
                row["images"] = column
            continue
        if len(column) == len(parts):
            bare = parts
        if len(column) != len(bare):
            raise ValueError(
                f"Unsloth MLX: {len(bare)} bare {kind} placeholders but {len(column)} column items. "
                "Supply one item per bare placeholder in prompt order."
            )
        for part, item in zip(bare, column):
            media = {kind: item}
            if kind == "video":
                media = _video_element_dict(list(item) if isinstance(item, tuple) else item)
            if part.get(kind) is not None:
                part.clear()
            part.update(media, type=kind)
        for key in keys:
            row.pop(key, None)
    return row


def _flat_media_column(column, kind):
    ndim, flat = 3 if kind == "image" else 4, []
    for entry in column:
        if isinstance(entry, (list, tuple)):
            nested = not any(isinstance(x, (list, tuple)) or kind == "video" and getattr(x, "ndim", 0) != ndim for x in entry)
        else:
            nested = getattr(entry, "ndim", 0) == ndim + 1
        flat.extend(entry if nested else [entry])
    return [entry for entry in flat if entry is not None]


def _bind_mixed_media(item, messages, processor, prompt_completion=False):
    if not isinstance(item, dict) or not isinstance(messages, list):
        return item
    parts = [
        part for message in messages
        for part in (message["content"] if isinstance(message.get("content"), list) else [{"text": message.get("content")}])
    ]
    for kind in ("image", "video"):
        filled = [part.get(kind) is not None for part in parts if part.get("type") == kind]
        columns = (item.get(kind + "s"), item.get(kind))
        if all(filled) or not any(filled) or all(
            column is None or isinstance(column, (list, tuple)) and all(entry is None for entry in column)
            for column in columns
        ):
            continue
        if kind == "image":
            slots = image_places(messages, _vlm_image_markers(processor)) or len(filled)
        else:
            marker = getattr(processor, "video_token", None)
            slots = len(filled) + (sum(str(part.get("text")).count(marker) for part in parts) if marker else 0)
        column = columns[0]
        if isinstance(column, (list, tuple)) or getattr(column, "ndim", 0) in (1, 4 if kind == "image" else 5):
            flat = _flat_media_column(column, kind)
            full = len(flat) == slots and not (kind == "image" and prompt_completion)
            if full and isinstance(column, (list, tuple)):  # nested media stay nested: the extractor does not resize them
                flat = type(column)(entry for entry in column if entry is not None)
            item = {**item, kind + "s": flat}
            if full:
                continue  # the extractor reads a full column itself, but hides a prompt/completion row's images
        item = _bind_prompt_media(item, messages, kind)
    return item


def _extract_vlm_media(
    item,
    messages,
    image_size,
    *,
    suppress_process_errors=False,
    size_factor=None,
    clip_frames=None,
    default_video_fps=None,
):
    """Returns (images, videos, video_kwargs); videos are decoded frame arrays, never paths."""
    factor_kwargs = {} if size_factor is None else {"size_factor": size_factor}
    if clip_frames:
        factor_kwargs["clip_frames"] = clip_frames
    images = []
    videos = []
    video_kwargs = {}
    top_level_image = []
    top_level_videos = []
    videos_from_row = False
    has_image_parts = False
    has_video_parts = False
    bare_placeholder_types, has_media_payload = _vlm_vision_part_state(messages)
    has_only_bare_image_placeholders = bare_placeholder_types == {"image"}
    if isinstance(item, dict):
        image = item.get("images")
        if image is not None:
            images = list(image) if isinstance(image, list) else [image]  # a copy: the prompt's media join it below
            if any(entry is None for entry in images): images = [entry for entry in images if entry is not None]
        elif "image" in item:
            image = item.get("image")
            if image is not None:
                top_level_image = image if isinstance(image, list) else [image]
        video = item.get("videos")
        if video is not None:
            videos = list(video) if isinstance(video, list) else [video]
            videos_from_row = True
        elif "video" in item:
            video = item.get("video")
            if video is not None:
                top_level_videos = video if isinstance(video, list) else [video]

    if (not images or not videos) and isinstance(messages, list):
        collect_images = not images
        collect_videos = not videos
        for message in messages:
            content = message.get("content", "")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type == "image":
                    has_image_parts = True
                    if collect_images:
                        image = part.get("image")
                        if image is not None:
                            if any(key in part for key in ("resized_height", "resized_width", "min_pixels", "max_pixels")):
                                from unsloth_zoo.vision_utils import fetch_image
                                image = _resize_vlm_images([image], None)[0]
                                image = fetch_image({**part, "image": image}, image_processor=False)
                            images.append(image)
                elif part_type in ("video", "video_url", "input_video"):
                    has_video_parts = True
                    if collect_videos:
                        video = _video_part_payload(part)
                        if video is not None and not _is_decoded_clip(video):
                            videos.append({**part, "video": video})
                        elif video is not None:
                            # Already-decoded frames skip the decoder but keep the part's rate.
                            videos.append(_DecodedClip(video, part.get("fps")))

    if (
        not images
        and top_level_image
        and has_only_bare_image_placeholders
        and not has_media_payload
    ):
        images = top_level_image

    if not videos and top_level_videos and "video" in bare_placeholder_types:
        videos = top_level_videos
        videos_from_row = True
    if videos_from_row and isinstance(messages, list):
        # A bare placeholder's decode hints (video_start, nframes, fps) belong to the row clip it stands for.
        hints = [
            {k: v for k, v in part.items() if k != "type" and k not in _VIDEO_PART_TYPES}
            for message in messages if isinstance(message, dict) and isinstance(message.get("content"), list)
            for part in message["content"]
            if isinstance(part, dict) and part.get("type") in _VIDEO_PART_TYPES and _video_part_payload(part) is None
        ]
        paired = []
        for i, video in enumerate(videos):
            hint = hints[i] if i < len(hints) else {}
            if isinstance(video, _DecodedClip):
                pass
            elif _is_decoded_clip(video):
                video = _DecodedClip(video, hint.get("fps")) if hint else video
            elif isinstance(video, (list, tuple)):
                video = {**hint, "video": list(video)}
            elif hint and isinstance(video, (str, bytes, dict)):
                video = {**hint, **_video_element_dict(video)}
            paired.append(video)
        videos = paired

    needs_images = not images and has_image_parts
    needs_videos = not videos and has_video_parts
    if (needs_images or needs_videos) and isinstance(messages, list):
        try:
            from unsloth_zoo.vision_utils import process_vision_info

            extracted = process_vision_info(
                messages, return_video_kwargs=True, keep_image_size=True, image_processor=False, **factor_kwargs,
            )  # False: mlx-vlm drops the alpha at inference too
        except Exception:
            if not suppress_process_errors:
                raise
            extracted = None
        if isinstance(extracted, tuple) and extracted:
            maybe_images = extracted[0]
            if not images and maybe_images is not None:
                images = maybe_images if isinstance(maybe_images, list) else [maybe_images]
            if len(extracted) > 1:
                maybe_videos = extracted[1]
                if not videos and maybe_videos is not None:
                    videos = maybe_videos if isinstance(maybe_videos, list) else [maybe_videos]
                    if len(extracted) > 2 and isinstance(extracted[2], dict):
                        video_kwargs = dict(extracted[2])

    if videos and any(isinstance(video, (str, bytes, dict, _DecodedClip)) for video in videos):
        # Never suppressed: a dropped clip would leave its placeholder to train as text.
        _require_video_runtime()
        from unsloth_zoo.vision_utils import fetch_video

        decoded = []
        sampled_fps = list(video_kwargs.get("fps") or [])
        for video in videos:
            if isinstance(video, _DecodedClip):
                decoded.append(video.frames)
                rate = video.fps if video.fps is not None else default_video_fps
                if rate is not None:
                    sampled_fps.append(float(rate))
            elif isinstance(video, (str, bytes, dict)):
                element = _video_element_dict(video)
                try:
                    frames, fps = fetch_video(
                        element, return_video_sample_fps=True, image_processor=False,
                        **({"image_factor": size_factor} if size_factor is not None else {}),
                        **({"clip_frames": clip_frames} if clip_frames else {}),
                    )
                except Exception as error:
                    missing = _missing_local_video(element)
                    if missing is None:
                        raise
                    raise FileNotFoundError(
                        f"Unsloth MLX: video file not found: {missing}. Check the video paths in your dataset."
                    ) from error
                decoded.append(frames)
                sampled_fps.append(fps)
            else:
                decoded.append(video)
                if default_video_fps is not None:
                    sampled_fps.append(float(default_video_fps))
        videos = decoded
        if len(sampled_fps) == len(videos) and "fps" not in video_kwargs:
            video_kwargs["fps"] = sampled_fps

    if has_video_parts and not videos:
        raise ValueError(
            "Unsloth MLX VLM: this row has a video placeholder but no video could be found or decoded. "
            "Put the clip in the video part or a top-level `videos` column."
        )

    return _resize_vlm_images(images, image_size), videos, video_kwargs


def _extract_vlm_images(
    item,
    messages,
    image_size,
    *,
    suppress_process_errors=False,
):
    images, _, _ = _extract_vlm_media(
        item, messages, image_size, suppress_process_errors=suppress_process_errors,
    )
    return images


def _vlm_turns_wait_for_images(messages, markers):
    waiting = False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else (content,):
            if isinstance(part, dict):
                if part.get("type") in ("image", "image_url", "input_image"):
                    if any(part.get(key) is not None for key in ("image", "image_url", "input_image")): return False
                    waiting = True
                part = part.get("text")
            waiting = waiting or isinstance(part, str) and any(marker in part for marker in markers)
    return waiting


def _extract_vlm_pc_media(
    item, prompt_messages, completion_messages, image_size, size_factor=None, clip_frames=None,
    image_markers=(),
):
    messages = (prompt_messages or []) + (completion_messages or [])
    if messages:
        # Hide the images, but keep the videos: no branch below recovers them.
        if isinstance(item, dict) and item.get("images") is not None and not (
            _vlm_column_count(item["images"]) and _vlm_turns_wait_for_images(messages, image_markers)
        ):
            item = {
                key: value for key, value in item.items()
                if key in ("video", "videos")
            }
        images, videos, video_kwargs = _extract_vlm_media(
            item, messages, image_size, suppress_process_errors=True, size_factor=size_factor,
            clip_frames=clip_frames,
        )
        if images or videos:
            return images, videos, video_kwargs
        return [], [], {}

    if not isinstance(item, dict):
        return [], [], {}
    images = []
    if "images" in item:
        try:
            from unsloth_zoo.vision_utils import process_vision_info

            raw_images = item["images"]
            parts = [{"type": "image", "image": raw_images[i]} for i in range(len(raw_images)) if raw_images[i] is not None]
            vision_infos = [{"role": "user", "content": parts}]
            extracted = process_vision_info(
                vision_infos, return_video_kwargs=True, keep_image_size=True, image_processor=False,
            )
            images = extracted[0] if isinstance(extracted, tuple) and extracted else None
            if images is None:
                images = []
            elif not isinstance(images, list):
                images = [images]
        except Exception:
            images = []
    videos, video_kwargs = [], {}
    # No messages means no placeholder, so the weak `video` key counts as `videos`.
    clips = item.get("videos") if item.get("videos") is not None else item.get("video")
    if clips is not None:
        _, videos, video_kwargs = _extract_vlm_media(
            {"videos": clips}, [], image_size, size_factor=size_factor, clip_frames=clip_frames,
        )
    return _resize_vlm_images(images, image_size), videos, video_kwargs


def _extract_vlm_pc_images(item, prompt_messages, completion_messages, image_size):
    images, _, _ = _extract_vlm_pc_media(
        item, prompt_messages, completion_messages, image_size,
    )
    return images


_AUDIO_PART_TYPES = ("audio", "audio_url", "input_audio")

# Repeated placeholders only: begin/end delimiters would corrupt run counting.
_AUDIO_SOFT_TOKEN_STRINGS = (
    "<audio_soft_token>",   # Gemma 3n
    "<|audio|>",            # Gemma 4
    "<|AUDIO|>",            # Qwen2.5-Omni
    "<so_embedding>",       # Nemotron Nano Omni
    # Phi-4-multimodal reuses a spare special token, exposed nowhere else.
    "<|endoftext11|>",
)

class _AudioVersions(NamedTuple):

    minimum: str

    def admits(self, installed):
        if not installed:
            return False
        try:
            found = _Version(installed)
            # Only published final releases were probed.
            if found.is_prerelease or found.is_postrelease or found.local:
                return False
            return _Version(self.minimum) <= found
        except Exception:
            return False

    def __str__(self):
        return f">={self.minimum}"


# mlx-vlm below 0.6.2 cannot load Gemma 4 E2B (Blaizzy/mlx-vlm#1301); below 0.6.10, pre-converted Nemotron convs fail.
_AUDIO_QUALIFIED_FAMILIES: "dict[str, _AudioVersions]" = {
    "gemma3n": _AudioVersions("0.4.4"),
    "gemma4": _AudioVersions("0.6.2"),
    "gemma4_unified": _AudioVersions("0.6.5"),
    "nemotron_h_nano_omni": _AudioVersions("0.6.10"),
    "qwen3_omni_moe": _AudioVersions("0.6.7"),
    "phi4mm": _AudioVersions("0.4.4"),
    "minicpmo": _AudioVersions("0.4.4"),
    "lfm3_audio": _AudioVersions("0.7.11"),
    "lfm3_omni": _AudioVersions("0.7.11"),
}

# Older transformers releases expand these families' audio tokens differently.
_AUDIO_MIN_TRANSFORMERS = {"gemma4": (5, 5), "gemma4_unified": (5, 5)}

_AUDIO_CAST_HINT = (
    "Cast the dataset column with "
    "datasets.Audio(sampling_rate=<processor rate>) so rows decode to samples "
    "at the rate the model's feature extractor expects."
)


def _audio_family_from_processor(processor):
    module = getattr(type(processor), "__module__", "") or ""
    for part in module.lower().split("."):
        if part.startswith("processing_"):
            return part[len("processing_"):]
    parts = module.lower().split(".")
    if "models" in parts:
        index = parts.index("models")
        if index + 1 < len(parts):
            return parts[index + 1]
    name = getattr(type(processor), "__name__", "") or ""
    return name.lower().replace("processor", "").strip("_")


@lru_cache(maxsize=1)
def _installed_mlx_vlm_version():
    try:
        from importlib.metadata import version

        return str(version("mlx-vlm"))
    except Exception:
        try:
            import mlx_vlm

            return str(getattr(mlx_vlm, "__version__", "") or "")
        except Exception:
            return ""


def _check_audio_transformers_floor(family):
    floor = _AUDIO_MIN_TRANSFORMERS.get(family)
    if not floor:
        return
    try:
        import transformers

        version = transformers.__version__
        # Compare the whole version, not .release, which reads 5.5rc1 as 5.5.
        found = _Version(version)
    except Exception:
        raise NotImplementedError(
            f"Unsloth MLX: audio training for '{family}' requires transformers "
            f"{floor[0]}.{floor[1]} or newer, and the installed version could "
            f"not be determined."
        ) from None
    if found < _Version(f"{floor[0]}.{floor[1]}"):
        raise NotImplementedError(
            f"Unsloth MLX: audio training for '{family}' was verified on "
            f"transformers {floor[0]}.{floor[1]}, but {version} is installed; "
            f"older releases handle its audio token expansion differently. "
            f"Upgrade transformers to train on audio with this model."
        )


# Gemma 4's audio encoder has two stride-2, kernel-3 time convs, each padding one frame on either side.
_GEMMA4_AUDIO_SUBSAMPLE_BLOCKS = 2


def _gemma4_audio_frame_mask(extractor, waveform, sampling_rate):
    """Extracts the clip alone: batching pads to the longest clip and would shift its valid frame count."""
    features = extractor(
        [np.asarray(waveform, dtype=np.float32)],
        sampling_rate=sampling_rate,
        return_attention_mask=True,
    )
    if "input_features_mask" in features:
        return np.asarray(features["input_features_mask"])[0].astype(bool)
    # Without a mask, Gemma 4 treats every frame as real audio.
    return np.ones(
        int(np.asarray(features["input_features"]).shape[-2]), dtype=bool,
    )


def _gemma4_audio_encoder_positions(frames):
    for _ in range(_GEMMA4_AUDIO_SUBSAMPLE_BLOCKS):
        kept = (len(frames) + 2 - 3) // 2 + 1
        frames = frames[::2][:kept]
    return int(frames.sum())


def _gemma4_audio_placeholder_count(processor, waveform, sampling_rate):
    """Must equal the audio tower's output positions; mlx-vlm's ceil(duration / 40 ms) count can run one over."""
    extractor = getattr(processor, "feature_extractor", None)
    if extractor is None:
        raise NotImplementedError(
            f"Unsloth MLX: {type(processor).__name__} has no audio feature "
            f"extractor, so the number of audio placeholders a clip needs "
            f"cannot be determined."
        )
    return _gemma4_audio_encoder_positions(
        _gemma4_audio_frame_mask(extractor, waveform, sampling_rate),
    )


def _trim_gemma4_audio_batch_mask(inputs, clips, processor):
    """Restores each clip's own frame mask so batch-padding silence is not counted as valid speech frames."""
    extractor = getattr(processor, "feature_extractor", None)
    features = inputs.get("input_features")
    if extractor is None or features is None:
        return inputs
    mask = inputs.get("input_features_mask")
    # Without a mask every padded frame looks real, so one is written even if the extractor reports none.
    shape = np.asarray(features).shape[:2]
    if mask is not None and np.asarray(mask).shape != shape:
        # Nothing downstream checks this, and a mask short of its features would broadcast over uncovered rows.
        raise ValueError(
            f"Unsloth MLX: {type(processor).__name__} returned an audio mask "
            f"of shape {tuple(np.asarray(mask).shape)} for features of shape "
            f"{tuple(np.asarray(features).shape)}, so audio positions cannot "
            f"be paired with their clips."
        )
    if shape[0] != len(clips):
        # The feature-count check reports this; a partial repair would hide it.
        return inputs
    if len(clips) < 2:
        # A single clip has no batch padding to trim.
        return inputs
    trimmed = np.zeros(shape, dtype=bool)
    default_rate = audio_extractor_sampling_rate(processor)
    for row, clip in enumerate(clips[:shape[0]]):
        waveform, rate = clip if isinstance(clip, tuple) else (clip, None)
        solo = _gemma4_audio_frame_mask(
            extractor, waveform,
            rate or getattr(clip, "sampling_rate", None) or default_rate,
        )
        keep = min(len(solo), shape[1])
        trimmed[row, :keep] = solo[:keep]
    inputs["input_features_mask"] = (
        trimmed if mask is None else trimmed.astype(np.asarray(mask).dtype)
    )
    return inputs


def _repair_gemma4_audio_processor(processor):
    if not callable(getattr(processor, "_compute_audio_num_tokens", None)):
        raise NotImplementedError(
            f"Unsloth MLX: {type(processor).__name__} does not expose "
            f"_compute_audio_num_tokens, so its audio placeholder count cannot "
            f"be matched to the model's audio encoder. This mlx-vlm release is "
            f"not usable for Gemma 4 audio training."
        )
    # Bound on the instance: a class-level patch would affect every use of the processor type in this process.
    processor._compute_audio_num_tokens = partial(
        _gemma4_audio_placeholder_count, processor,
    )


_AUDIO_PROCESSOR_REPAIRS = {"gemma4": _repair_gemma4_audio_processor}

_AUDIO_BATCH_MASK_REPAIRS = {"gemma4": _trim_gemma4_audio_batch_mask}

_AUDIO_NO_OWN_HOOK = object()


def _audio_count_corrected(processor):
    hook = getattr(processor, "_compute_audio_num_tokens", None)
    return (isinstance(hook, partial)
            and hook.func is _gemma4_audio_placeholder_count)


def _audio_repaired_processor(processor):
    """Returns a copy that counts audio placeholders as the encoder does, leaving the shared processor untouched."""
    repair = _AUDIO_PROCESSOR_REPAIRS.get(
        _audio_family_from_processor(processor),
    )
    if repair is None:
        return processor
    corrected = copy.copy(processor)
    # Restore only an instance-level hook; pinning an inherited one would shadow the class's own.
    state = getattr(processor, "__dict__", None) or {}
    own_hook = state.get("_compute_audio_num_tokens", _AUDIO_NO_OWN_HOOK)
    repair(corrected)
    if _audio_count_corrected(processor):
        # The copy shares state with the caller's processor, so undo the correction there and refuse.
        if own_hook is _AUDIO_NO_OWN_HOOK:
            del corrected._compute_audio_num_tokens
        else:
            corrected._compute_audio_num_tokens = own_hook
        raise NotImplementedError(
            f"Unsloth MLX: copying {type(processor).__name__} does not give an "
            f"independent object, so its audio placeholder count cannot be "
            f"corrected without changing the processor this run was handed."
        )
    return corrected


def _repair_audio_batch(inputs, clips, processor):
    repair = _AUDIO_BATCH_MASK_REPAIRS.get(
        _audio_family_from_processor(processor),
    )
    # Placeholder count and batch mask must be corrected together; either alone misaligns them.
    if not clips or repair is None or not _audio_count_corrected(processor):
        return inputs
    return repair(inputs, clips, processor)


def _check_audio_family_gate(processor):
    family = _audio_family_from_processor(processor)
    probed = _AUDIO_QUALIFIED_FAMILIES.get(family)
    installed = _installed_mlx_vlm_version()
    if probed and probed.admits(installed):
        _check_audio_transformers_floor(family)
        return family
    if not _AUDIO_QUALIFIED_FAMILIES:
        raise NotImplementedError(
            f"Unsloth MLX: audio inputs were found in this dataset, but audio "
            f"training is not enabled for any model family yet (this row uses "
            f"'{family}'). Remove the audio content to train on the text and "
            f"image parts of this dataset."
        )
    supported = ", ".join(
        f"{name} (mlx-vlm {versions})"
        for name, versions in sorted(_AUDIO_QUALIFIED_FAMILIES.items())
    )
    if probed:
        raise NotImplementedError(
            f"Unsloth MLX: audio training for '{family}' has only been verified "
            f"on mlx-vlm {probed}, but mlx-vlm "
            f"{installed or 'unknown'} is installed. Pin a verified version to "
            f"train on audio. Verified: {supported}."
        )
    raise NotImplementedError(
        f"Unsloth MLX: audio training is not supported for '{family}'. "
        f"Verified families: {supported}."
    )


def audio_extractor_sampling_rate(processor):
    for holder in (
        getattr(processor, "feature_extractor", None),
        # Some name their audio extractor separately, and only it knows the rate.
        getattr(processor, "audio_processor", None),
        processor,
    ):
        rate = getattr(holder, "sampling_rate", None)
        if rate is None and holder is processor:
            rate = getattr(processor, "audio_sampling_rate", None)
        if rate:
            try:
                return int(rate)
            except (TypeError, ValueError):
                continue
    return None


class AudioInputCapability(NamedTuple):
    """processor_ok and model_ok are None when not evaluated; capable needs both True."""

    capable: bool
    reason: str
    processor_ok: "bool | None"
    model_ok: "bool | None"


_AUDIO_PROBE_TONES = (440.0, 1760.0)
_AUDIO_PROBE_SECONDS = 0.2
_AUDIO_PROBE_RATE = 16000
# Marker-free by contract: callers supply candidate prompts with their processor's marker through texts.
_AUDIO_PROBE_TEXT = "Describe the audio."


def _audio_probe_tone(rate, hertz):
    """Builds a fresh tone each call, so a processor keying on buffer identity never sees the same object twice."""
    count = max(int(rate * _AUDIO_PROBE_SECONDS), 1)
    time = np.arange(count, dtype=np.float32) / float(rate)
    return (0.25 * np.sin(2.0 * np.pi * hertz * time)).astype(np.float32)


def _audio_probe_fingerprint(value):
    """Fingerprints arrays by their bytes, so output that only echoes the call cannot pass as evidence."""
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _audio_probe_fingerprint(value[key]))
            for key in sorted(value, key=str)
        )
    if isinstance(value, (list, tuple)):
        return tuple(_audio_probe_fingerprint(item) for item in value)
    if type(value) is _MX_ARRAY_TYPE:
        try:
            value = np.asarray(value)
        except Exception:
            # Cast only dtypes numpy lacks, where float32 is lossless; casting all would collapse large exact integers.
            value = np.asarray(value.astype(mx.float32))
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return ("object_array", value.shape, repr(value.tolist()))
        return ("array", value.shape, str(value.dtype), value.tobytes())
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return _audio_probe_fingerprint(np.asarray(value.detach().cpu()))
    return ("scalar", repr(value))


def _audio_probe_once(processor, text, kwarg, rate, hertz, held):
    clip = _AudioClip(_audio_probe_tone(rate, hertz), rate)
    # Held for the probe's lifetime so no later buffer can reuse its address.
    held.append(clip)
    payload = _format_vlm_audio_for_processor([[clip]], processor=processor)
    # A payload-shape refusal must not report a working checkpoint as not capable.
    return _call_pairing_audio_on_refusal(
        lambda call_kwargs: processor(**call_kwargs),
        {"text": [text], kwarg: payload}, kwarg,
        lambda clips: _audio_payload_as_pairs([clip], processor),
    )


def _audio_probe_processor(processor, texts):
    """After a warm-up, the same tone twice must agree and a second tone must differ."""
    try:
        kwarg = _vlm_processor_audio_kwarg(processor)
    except Exception:
        return False, "the processor accepts no audio argument"
    rate = audio_extractor_sampling_rate(processor) or _AUDIO_PROBE_RATE
    held = []
    raised = None
    for text in texts:
        try:
            _audio_probe_once(processor, text, kwarg, rate,
                              _AUDIO_PROBE_TONES[0], held)
        except Exception:
            pass  # a warm-up is discarded on any outcome, by design
        try:
            first = _audio_probe_fingerprint(
                _audio_probe_once(processor, text, kwarg, rate,
                                  _AUDIO_PROBE_TONES[0], held))
            again = _audio_probe_fingerprint(
                _audio_probe_once(processor, text, kwarg, rate,
                                  _AUDIO_PROBE_TONES[0], held))
            other = _audio_probe_fingerprint(
                _audio_probe_once(processor, text, kwarg, rate,
                                  _AUDIO_PROBE_TONES[1], held))
        except Exception as exc:
            raised = exc
            continue
        if first != again:
            raised = None
            continue  # not repeatable: its outputs prove nothing either way
        if first != other:
            return True, "audio content changed the processor output"
    if raised is not None:
        return False, f"the processor raised on audio ({type(raised).__name__})"
    return False, (
        "the processor accepted audio and produced no audio-dependent output"
    )


def _model_carries_audio_modules(model):
    """Walks named_modules because model families name and nest their audio modules differently."""
    walk = getattr(model, "named_modules", None)
    if walk is None:
        return False
    for entry in walk():
        name = entry[0] if isinstance(entry, tuple) else entry
        lowered = str(name).lower()
        if (
            "audio" in lowered
            or lowered.startswith("sound_")
            or ".sound_" in lowered
        ):
            return True
    return False


def audio_input_capability(model, processor, texts=None):
    """Never raises; a positive does not prove features merge correctly. texts gives candidate prompts."""
    processor_ok = model_ok = None
    try:
        if isinstance(texts, str):
            texts = [texts]
        candidates = [*(texts or ()), _AUDIO_PROBE_TEXT]
        processor_ok, reason = _audio_probe_processor(processor, candidates)
        if model is None:
            return AudioInputCapability(False, reason, processor_ok, None)
        model_ok = _model_carries_audio_modules(model)
        if not model_ok:
            reason = "the model carries no audio modules"
        return AudioInputCapability(
            bool(processor_ok and model_ok), reason, processor_ok, model_ok,
        )
    except BaseException as exc:  # a load must never fail on this check
        return AudioInputCapability(
            False, f"the capability check could not run ({type(exc).__name__})",
            processor_ok, model_ok,
        )


class _AudioClip(np.ndarray):
    """Views, slices and copies keep sampling_rate; concatenation, stacking, np.asarray and pickling drop it."""

    def __new__(cls, samples, sampling_rate):
        obj = np.asarray(samples, dtype=np.float32).view(cls)
        obj.sampling_rate = int(sampling_rate)
        return obj

    def __array_finalize__(self, obj):
        if obj is not None:
            self.sampling_rate = getattr(obj, "sampling_rate", None)


def _audio_samples_to_mono(samples, *, channel_first):
    """channel_first must come from the source's layout: a short clip can have more channels than samples."""
    array = np.asarray(samples)
    if array.ndim == 1:
        return array
    if array.ndim == 2 and channel_first:
        return array.mean(axis=0)
    raise ValueError(
        f"Unsloth MLX: expected a mono waveform, got an array of shape "
        f"{array.shape}. Provide single-channel audio, or let "
        f"datasets.Audio decode the column so channels are handled for you."
    )


def _normalize_audio_clip(clip, expected_rate):
    """Decoded audio must carry its own sampling rate, or features silently change."""
    if isinstance(clip, (str, os.PathLike)):
        raise ValueError(
            f"Unsloth MLX: audio file paths are not decoded during training. "
            f"{_AUDIO_CAST_HINT}"
        )
    if hasattr(clip, "get_all_samples"):
        # datasets 4.x decoder: its rate is fixed at construction.
        decoded = clip.get_all_samples()
        samples = _audio_samples_to_mono(
            getattr(decoded, "data", decoded), channel_first=True,
        )
        rate = getattr(decoded, "sample_rate", None)
    elif isinstance(clip, dict):
        if clip.get("array") is not None:
            samples = _audio_samples_to_mono(clip["array"], channel_first=False)
            rate = clip.get("sampling_rate")
        elif "path" in clip or "bytes" in clip:
            raise ValueError(
                f"Unsloth MLX: this audio column is undecoded (it carries "
                f"'path'/'bytes'). {_AUDIO_CAST_HINT}"
            )
        else:
            raise ValueError(
                f"Unsloth MLX: unrecognized audio value; expected decoded "
                f"samples with a sampling rate. {_AUDIO_CAST_HINT}"
            )
    else:
        raise ValueError(
            f"Unsloth MLX: audio values must carry their sampling rate, so a "
            f"bare {type(clip).__name__} cannot be used. {_AUDIO_CAST_HINT}"
        )

    if rate is None:
        raise ValueError(
            f"Unsloth MLX: this audio value has no sampling rate. "
            f"{_AUDIO_CAST_HINT}"
        )
    if expected_rate is not None and int(rate) != expected_rate:
        raise ValueError(
            f"Unsloth MLX: audio is sampled at {int(rate)} Hz but this model's "
            f"feature extractor expects {expected_rate} Hz, and resampling is "
            f"not performed during training. {_AUDIO_CAST_HINT}"
        )
    return _AudioClip(np.asarray(samples, dtype=np.float32), int(rate))


def _is_vlm_audio_part(part):
    # The template also renders a placeholder for a key-only {"audio": clip} part.
    return isinstance(part, dict) and (
        part.get("type") in _AUDIO_PART_TYPES
        or any(key in part for key in _AUDIO_PART_TYPES)
    )


def _vlm_audio_part_state(messages):
    bare_placeholders = False
    payloads = []
    if not isinstance(messages, list):
        return bare_placeholders, payloads
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content", "")
        if not isinstance(content, list):
            continue
        for part in content:
            if not _is_vlm_audio_part(part):
                continue
            payload = None
            for key in _AUDIO_PART_TYPES:
                if part.get(key) is not None:
                    payload = part[key]
                    break
            if payload is None:
                bare_placeholders = True
            else:
                payloads.append(payload)
    return bare_placeholders, payloads


def _raw_row_has_audio(item):
    """Best-effort check on the raw row; unparseable shapes count as audio-free and fail later in collation."""
    if isinstance(item, list):
        # A bare message list is a valid row; a formatter could drop its clips before the gate sees them.
        try:
            return any(_vlm_audio_part_state(_normalize_vlm_messages(item)))
        except Exception:
            return False
    if not isinstance(item, dict):
        return False
    if "role" in item and "content" in item:
        # A single message is a valid row, and _select_vlm_messages_or_raw returns it raw, so scan it here.
        try:
            if any(_vlm_audio_part_state(_normalize_vlm_messages(item))):
                return True
        except Exception:
            return False
    for key in ("audio", "audios"):
        value = item.get(key)
        if value is not None and (not isinstance(value, list) or value):
            return True
    try:
        for candidate in (item.get("prompt"), item.get("completion"),
                          _select_vlm_messages_or_raw(item)):
            if candidate is item or not isinstance(candidate, (list, dict)):
                continue
            messages = candidate if isinstance(candidate, list) else [candidate]
            if any(_vlm_audio_part_state(_normalize_vlm_messages(messages))):
                return True
    except Exception:
        return False
    return False


def _format_vlm_row_gating_audio(row, formatting_func, processor):
    """Gates audio before the formatter can hide it from the later collation gate."""
    _validate_mlx_image_input(processor, _row_has_images(row))
    if formatting_func is not None:
        if _raw_row_has_audio(row):
            _check_audio_family_gate(processor)
        row = formatting_func(row)
    _validate_mlx_training_row(processor, row)
    return row


def _extract_vlm_audio(item, messages, processor):
    bare_placeholders, payloads = _vlm_audio_part_state(messages)
    column = []
    if isinstance(item, dict):
        for key in ("audio", "audios"):
            value = item.get(key)
            if value is None:
                continue
            candidate = value if isinstance(value, list) else [value]
            if candidate:
                # An empty column must not shadow a populated alias.
                column = candidate
                break
    if payloads and column:
        raise ValueError(
            "Unsloth MLX: this row carries audio both inside its messages and "
            "in an 'audio'/'audios' column. Keep one source so clips pair with "
            "their placeholders unambiguously."
        )
    if payloads and bare_placeholders:
        raise ValueError(
            "Unsloth MLX: this row mixes audio placeholders that carry a clip "
            "with placeholders that do not. Give every audio placeholder its "
            "own clip so features pair with the right positions."
        )
    clips = list(payloads) or column

    if not clips:
        if bare_placeholders:
            raise ValueError(
                "Unsloth MLX: this row has an audio placeholder but no audio "
                "data. Provide the clip in the message part or an 'audio' column."
            )
        return []

    _check_audio_family_gate(processor)
    expected_rate = audio_extractor_sampling_rate(processor)
    return [_normalize_audio_clip(clip, expected_rate) for clip in clips]


# Payload keys only: masks and size vectors can survive a dropped payload.
_AUDIO_FEATURE_PAYLOAD_KEYS = (
    "input_features", "input_audio_embeds", "audio_features", "sound_clips",
)

# These may be ragged lists with one tensor per image or clip; collapsing to value[0] drops later media.
_VLM_RAGGED_MEDIA_PAYLOAD_KEYS = (
    *_AUDIO_FEATURE_PAYLOAD_KEYS,
    "pixel_values",
    "pixel_values_videos",
    "image_position_ids",
    "video_position_ids",
)


def _assert_audio_features_present(inputs, expected, processor):
    """Without a feature payload, training would run on placeholders with nothing behind them."""
    if not expected or not isinstance(inputs, Mapping):
        return
    for key in _AUDIO_FEATURE_PAYLOAD_KEYS:
        value = inputs.get(key)
        if value is None:
            continue
        shape = getattr(value, "shape", None)
        if shape is not None and all(int(dim) for dim in shape):
            found = int(shape[0])
        elif isinstance(value, (list, tuple)) and value:
            found = len(value)
        else:
            continue
        if found != expected:
            raise ValueError(
                f"Unsloth MLX: {type(processor).__name__} returned {found} "
                f"audio feature entr(ies) for {expected} clip(s), so features "
                f"and placeholder runs cannot be paired."
            )
        return
    raise ValueError(
        f"Unsloth MLX: {type(processor).__name__} returned no audio features "
        f"for a batch whose text carries audio placeholders, so those "
        f"placeholders have nothing behind them. The cause is upstream of this "
        f"check -- for instance the checkpoint ships no audio feature extractor "
        f"(look for an audio section in its preprocessor configuration), or a "
        f"placeholder was rendered for a clip the processor never received. "
        f"Otherwise train on the text and image parts of this dataset."
    )


def _image_bounds_per_row(inputs):
    """Bounds are absolute columns including left pads, so any repair that moves tokens invalidates them."""
    bounds = inputs.get("image_bound") if isinstance(inputs, Mapping) else None
    if bounds is None:
        return None
    rows = []
    for row in bounds:
        spans = np.asarray(row).reshape(-1, 2) if np.size(row) else np.empty((0, 2))
        rows.append([(int(start), int(end)) for start, end in spans])
    return rows


def _audio_bounds_per_row(inputs):
    """Processor-stated (start, end) spans per row; they can be wrong, see _assert_audio_bounds_intact."""
    bounds = inputs.get("audio_bounds") if isinstance(inputs, Mapping) else None
    if bounds is None:
        return None
    rows = []
    for row in bounds:
        spans = np.asarray(row).reshape(-1, 2) if np.size(row) else np.empty((0, 2))
        rows.append([(int(start), int(end)) for start, end in spans])
    return rows


def _audio_span_positions_np(inputs, shape):
    """Audio positions are found by span, not token id: MiniCPM-o's <unk> marker is also a real unknown word."""
    bounds = _audio_bounds_per_row(inputs)
    if not bounds or len(shape) != 2:
        return None
    rows, width = int(shape[0]), int(shape[1])
    positions = np.zeros((rows, width), dtype=bool)
    # Callers run after the collation check, which refuses spans outside their row.
    for row, spans in enumerate(bounds[:rows]):
        for start, end in spans:
            positions[row, int(start):int(end)] = True
    return positions if positions.any() else None


def _assert_audio_bounds_intact(rows, ids, attention_mask, audio_counts,
                                max_seq_length, processor):
    """Requires one span per clip, over attended content, each naming one repeated token common to the batch."""
    ids_np = np.asarray(ids)
    if ids_np.ndim == 1:
        ids_np = ids_np.reshape(1, -1)
    if ids_np.ndim != 2:
        raise ValueError(
            f"Unsloth MLX: cannot verify audio alignment against input_ids of "
            f"shape {ids_np.shape}."
        )
    mask_np = None if attention_mask is None else np.asarray(attention_mask)
    if mask_np is not None and mask_np.ndim == 1:
        mask_np = mask_np.reshape(1, -1)
    width = int(ids_np.shape[1])
    if not (len(rows) == len(audio_counts) == int(ids_np.shape[0])):
        raise ValueError(
            f"Unsloth MLX: {type(processor).__name__} reported audio spans for "
            f"{len(rows)} row(s) against {len(audio_counts)} dataset row(s) and "
            f"{ids_np.shape[0]} tokenized row(s), so audio clips cannot be "
            f"paired with their rows."
        )
    total = 0
    marker = None
    for index, (spans, expected) in enumerate(zip(rows, audio_counts)):
        attended = (
            width if mask_np is None
            else int(mask_np[index].astype(bool).sum())
        )
        # Audio rows only: stated-span processors report bounds for every row, including audio-free ones.
        if expected and max_seq_length and attended > int(max_seq_length):
            raise ValueError(
                f"Unsloth MLX: row {index} is {attended} tokens but "
                f"max_seq_length={max_seq_length}; this processor did not apply "
                f"the truncation it was given, and some divert it to their audio "
                f"feature extractor instead."
            )
        if len(spans) != expected:
            raise ValueError(
                f"Unsloth MLX: row {index} carries {expected} audio clip(s) but "
                f"the processor reported {len(spans)} audio span(s). Every clip "
                f"needs exactly one placeholder in the rendered text, none may "
                f"be dropped by truncation, and no extra may be added."
            )
        for start, end in spans:
            if end <= start:
                raise ValueError(
                    f"Unsloth MLX: row {index} has an audio span ({start}, "
                    f"{end}) that does not run forwards, so its clip has no "
                    f"positions to occupy."
                )
            if start < 0 or end > width:
                raise ValueError(
                    f"Unsloth MLX: row {index} has an audio span ({start}, "
                    f"{end}) outside its {width} position(s), so the span names "
                    f"tokens the row does not have."
                )
            # Check attended positions, not a count: a left-padded row holds its content at the top of the range.
            if mask_np is not None and not mask_np[index][start:end].astype(bool).all():
                raise ValueError(
                    f"Unsloth MLX: row {index} has an audio span ({start}, "
                    f"{end}) covering padding, so its clip is not aligned with "
                    f"the tokens the model attends."
                )
            # A delimiter in the rendered text shifts later spans onto ordinary tokens; only a run check reveals it.
            run = np.unique(ids_np[index][start:end])
            if run.size != 1 or (marker is not None and run[0] != marker):
                raise ValueError(
                    f"Unsloth MLX: row {index} has an audio span ({start}, "
                    f"{end}) that does not name a placeholder run. The rendered "
                    f"text most likely carries an audio delimiter of its own, "
                    f"which shifts the positions the processor reports."
                )
            marker = run[0]
        total += len(spans)
    return total


def _extractor_window_samples(processor):
    extractor = getattr(processor, "audio_processor", None) or getattr(
        processor, "feature_extractor", None
    )
    samples = getattr(extractor, "n_samples", None)
    try:
        if samples is None:
            # Gemma's extractors state the window as call defaults.
            defaults = inspect.signature(extractor.__call__).parameters
            if defaults["truncation"].default is True:
                samples = defaults["max_length"].default
        return int(samples) if samples is not None else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _audio_run_cap_samples(processor):
    length = getattr(processor, "audio_seq_length", None)
    period = getattr(processor, "audio_ms_per_token", None)
    rate = audio_extractor_sampling_rate(processor)
    # A corrected count follows the audio the extractor keeps, not the cap.
    corrected = _audio_family_from_processor(processor) in _AUDIO_PROCESSOR_REPAIRS
    if corrected or not (length and period and rate):
        return None
    return int(length) * int(period) * int(rate) // 1000


def _audio_clip_limit_samples(processor):
    limits = (_extractor_window_samples(processor), _audio_run_cap_samples(processor))
    return min((limit for limit in limits if limit), default=None)


def _split_audio_past_the_window(messages, clips, processor):
    """Splits clips past the processor's limit into near-equal pieces, each with its own placeholder."""
    if not clips:
        return messages, clips
    limit = _audio_clip_limit_samples(processor)
    counts = [max(1, -(-len(clip) // limit)) if limit else 1 for clip in clips]
    # Rows the dataset rendered itself reach here as a string.
    if max(counts, default=1) < 2 or not isinstance(messages, list):
        return messages, clips
    parts = sum(
        _is_vlm_audio_part(part) for message in messages
        if isinstance(message.get("content"), list) for part in message["content"]
    )
    if parts != len(clips):
        return messages, clips
    repeats = iter(counts)
    split = [
        {**message, "content": [
            copy for part in message["content"]
            for copy in [part] * (next(repeats) if _is_vlm_audio_part(part) else 1)
        ]} if isinstance(message.get("content"), list) else message
        for message in messages
    ]
    pieces = []
    for clip, count in zip(clips, counts):
        if count == 1:
            pieces.append(clip)
            continue
        size = -(-len(clip) // count)
        pieces.extend(clip[start:start + size] for start in range(0, len(clip), size))
    return split, pieces


def _audio_delimiter_strings(processor):
    tokenizer = _get_processor_tokenizer(processor)
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    if convert is None:
        return ()
    found = []
    for attr in ("audio_start_id", "audio_end_id"):
        token_id = getattr(tokenizer, attr, None)
        if token_id is None:
            continue
        try:
            token = convert(int(token_id))
        except Exception:
            continue
        if isinstance(token, str) and token:
            found.append(token)
    return tuple(found)


def _assert_text_carries_no_audio_delimiters(texts, clips, processor):
    """Spans pair the n-th open and close delimiter per row, so delimiters in the text shift the pairing."""
    delimiters = _audio_delimiter_strings(processor)
    if not delimiters:
        return
    for index, (text, row) in enumerate(zip(texts or (), clips or ())):
        if not row or not isinstance(text, str):
            continue
        for delimiter in delimiters:
            if delimiter in text:
                raise ValueError(
                    f"Unsloth MLX: row {index} already contains {delimiter}, "
                    f"which {type(processor).__name__} generates around the "
                    f"audio it inserts and locates its clips by. Remove it and "
                    f"mark the audio the way the model's template does."
                )


def _assert_audio_clips_fit_the_extractor(clips, processor):
    """Placeholders are counted from the whole waveform, so any past the extractor window would get no audio."""
    window = _extractor_window_samples(processor)
    if not window or not clips:
        return
    rate = audio_extractor_sampling_rate(processor)
    for index, row in enumerate(clips):
        for clip in row or ():
            length = int(np.asarray(clip).shape[0])
            if length <= window:
                continue
            seconds = f", {window / rate:.0f}s" if rate else ""
            raise ValueError(
                f"Unsloth MLX: row {index} carries a {length}-sample audio clip "
                f"but {type(processor).__name__} keeps only the first {window} "
                f"samples of one clip ({window}{seconds}), so the row asks for "
                f"more audio positions than the model can fill. Split the clip."
            )


_reported_cut_audio = set()


def _assert_audio_runs_cover_their_clips(clips, processor):
    """Gemma 4 unified caps placeholders but keeps every frame, so surplus frames spill onto the next clip."""
    if not any(clips or ()):
        return
    advice = "Split the clip, or give the row as messages."
    limit = _audio_clip_limit_samples(processor)
    cut = limit == _extractor_window_samples(processor)
    name = type(processor).__name__
    if not limit:
        return
    rate = audio_extractor_sampling_rate(processor)
    seconds = f" ({limit / rate:.0f}s)" if rate else ""
    batch = [(index, clip) for index, row in enumerate(clips) for clip in row or ()]
    for position, (index, clip) in enumerate(batch):
        length = int(np.asarray(clip).shape[0])
        if length <= limit:
            continue
        if not cut and position + 1 < len(batch):
            raise ValueError(
                f"Unsloth MLX: row {index} carries a {length}-sample audio "
                f"clip but {name} writes placeholders for at most {limit} "
                f"samples of one clip{seconds} while keeping all of its "
                f"audio, so the surplus lands on the next clip's positions. "
                f"{advice}"
            )
        if name not in _reported_cut_audio:
            _reported_cut_audio.add(name)
            warnings.warn(
                f"Unsloth MLX: {name} uses only the first {limit} samples of "
                f"an audio clip{seconds} and this dataset has a longer one "
                f"({length} samples), so the rest is not trained on. {advice}",
                stacklevel=2,
            )


def _assert_audio_runs_intact(inputs, audio_counts, processor, max_seq_length,
                              truncated=True, clips=None):
    """Checks one placeholder run per clip, or the processor's stated spans when it reports them."""
    ids = inputs.get("input_ids") if isinstance(inputs, Mapping) else None
    if ids is None:
        if not any(audio_counts):
            return
        raise ValueError(
            "Unsloth MLX: the processor returned no input_ids for a batch "
            "containing audio, so audio/text alignment cannot be verified."
        )
    bounds = _audio_bounds_per_row(inputs)
    if bounds is not None:
        # Stated spans take precedence over inferred runs.
        total_runs = _assert_audio_bounds_intact(
            bounds, ids, inputs.get("attention_mask"), audio_counts,
            max_seq_length if truncated else None, processor,
        )
        _assert_audio_features_present(inputs, total_runs, processor)
        _assert_audio_clips_fit_the_extractor(clips, processor)
        return
    soft_ids = _get_vlm_audio_soft_token_ids(processor)
    if not soft_ids:
        if not any(audio_counts):
            return
        raise ValueError(
            f"Unsloth MLX: could not resolve the audio placeholder token for "
            f"{type(processor).__name__}, so audio/text alignment cannot be "
            f"verified. This model family is not usable for audio training."
        )
    total_runs = _assert_audio_runs_intact_ids(
        ids, inputs.get("attention_mask"), audio_counts, soft_ids,
        max_seq_length if truncated else None,
        budget=_audio_fixed_budget(processor),
    )
    # Placeholders without a clip also misalign the sequence, e.g. when a formatter dropped the clip.
    _assert_audio_features_present(inputs, total_runs, processor)
    _assert_audio_runs_cover_their_clips(clips, processor)


def _assert_audio_runs_intact_ids(ids, attention_mask, audio_counts, soft_ids,
                                  max_seq_length, budget=None):
    """Returns the total number of placeholder runs across all rows."""
    if not soft_ids:
        return 0
    total_runs = 0
    rows = np.asarray(ids)
    attention_mask = (
        np.asarray(attention_mask) if attention_mask is not None else None
    )
    if rows.ndim == 1:
        # Some processors emit a single unbatched row.
        rows = rows[None, :]
    if attention_mask is not None and attention_mask.ndim == 1:
        attention_mask = attention_mask[None, :]
    if rows.ndim != 2:
        raise ValueError(
            f"Unsloth MLX: cannot verify audio alignment against input_ids of "
            f"shape {rows.shape}."
        )
    if rows.shape[0] != len(audio_counts):
        raise ValueError(
            f"Unsloth MLX: the processor returned {rows.shape[0]} row(s) for "
            f"{len(audio_counts)} dataset row(s), so audio clips cannot be "
            f"matched to their rows."
        )
    soft_array = np.array(sorted(soft_ids), dtype=rows.dtype)
    attention = attention_mask
    for index, expected_clips in enumerate(audio_counts):
        if index >= rows.shape[0]:
            continue
        row = rows[index]
        valid = (
            attention[index] > 0 if attention is not None
            else np.ones(row.shape, dtype=bool)
        )
        is_soft = np.isin(row, soft_array) & valid
        begins = is_soft & ~np.concatenate(([False], is_soft[:-1]))
        starts = int(begins.sum())
        total_runs += starts
        if expected_clips and budget:
            # Check every run, not the total: a short run can hide behind a long one and misalign clips.
            ends = is_soft & ~np.concatenate((is_soft[1:], [False]))
            lengths = (np.flatnonzero(ends) - np.flatnonzero(begins) + 1).tolist()
            if any(int(length) != budget for length in lengths):
                raise ValueError(
                    f"Unsloth MLX: row {index} has audio placeholder run(s) of "
                    f"length {[int(length) for length in lengths]} but this "
                    f"model merges {budget} per clip, so its audio cannot be "
                    f"aligned. Check whether the row was truncated, or whether "
                    f"its rendered text carries placeholder tokens of its own."
                )
        if expected_clips and starts != expected_clips:
            raise ValueError(
                f"Unsloth MLX: row {index} carries {expected_clips} audio "
                f"clip(s) but {starts} placeholder run(s) survived "
                f"tokenization. Every clip needs its own placeholder in the "
                f"rendered text, and none may be dropped by truncation."
            )
        # Audio rows only: plain text or image batches may legitimately exceed the cap.
        if max_seq_length is None or not expected_clips:
            continue
        if int(valid.sum()) > int(max_seq_length):
            # Some processors divert truncation kwargs to their audio extractor, leaving the text over the cap.
            raise ValueError(
                f"Unsloth MLX: row {index} is {int(valid.sum())} tokens but "
                f"max_seq_length={max_seq_length}; this processor did not apply "
                f"truncation, so an audio placeholder run could be cut later "
                f"without being detected. Use a shorter clip or raise "
                f"max_seq_length."
            )
    return total_runs


def _vlm_processor_prefers_nested_audio(processor):
    cls = processor.__class__
    marker = f"{getattr(cls, '__module__', '')}.{getattr(cls, '__name__', '')}".lower()
    # Given a flat list, these processors may hand all clips to row 0 when the text lacks audio markers.
    return any(name in marker for name in ("minicpmo",))


def _call_pairing_audio_on_refusal(invoke, kwargs, audio_kwarg, to_pairs):
    """Retries once with (samples, rate) pairs, since the accepted audio shape is not discoverable."""
    try:
        return invoke(kwargs)
    except ValueError as error:
        clips = kwargs.get(audio_kwarg)
        if not clips or "unpack" not in str(error):
            raise
        retried = dict(kwargs)
        retried[audio_kwarg] = to_pairs(clips)
        try:
            return invoke(retried)
        except Exception:
            raise error from None


def _mlx_vlm_audio_rate(processor):
    """The rate mlx-vlm assumes for audio it forwards untouched."""
    extractor = getattr(processor, "feature_extractor", None)
    return getattr(extractor, "sampling_rate", None) or 16000


def _audio_payload_as_pairs(clips, processor):
    """Nested rows are paired clip by clip; pairing a whole row would fuse it or fail in numpy."""
    default_rate = audio_extractor_sampling_rate(processor)

    def _pair(clip):
        return (np.asarray(clip),
                getattr(clip, "sampling_rate", None) or default_rate)

    return [[_pair(clip) for clip in row] if isinstance(row, (list, tuple))
            else _pair(row)
            for row in clips]


def _format_vlm_audio_for_processor(all_audio, processor=None):
    if not all_audio or not any(all_audio):
        return None
    if processor is not None and _vlm_processor_prefers_nested_audio(processor):
        return [list(clips) if clips else [] for clips in all_audio]
    flattened = []
    for clips in all_audio:
        if clips:
            flattened.extend(clips)
    return flattened or None


def _vlm_processor_audio_kwarg(processor):
    try:
        parameters = inspect.signature(processor.__call__).parameters
    except (TypeError, ValueError):
        return "audio"
    if "audio" in parameters:
        return "audio"
    if "audios" in parameters:
        return "audios"
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return "audio"
    raise ValueError(
        f"Unsloth MLX: {type(processor).__name__} does not accept audio inputs, "
        f"but this dataset carries audio."
    )


def _flatten_vlm_images(all_images):
    flattened = []
    for images in all_images:
        if isinstance(images, (list, tuple)):
            flattened.extend(images)
        else:
            flattened.append(images)
    return flattened


def _nest_vlm_images_by_sample(all_images):
    nested = []
    for images in all_images:
        if images is None:
            nested.append([])
        elif isinstance(images, (list, tuple)):
            nested.append(list(images))
        else:
            nested.append([images])
    return nested


def _vlm_processor_prefers_nested_images(processor):
    cls = processor.__class__
    marker = f"{getattr(cls, '__module__', '')}.{getattr(cls, '__name__', '')}".lower()
    return any(
        name in marker
        for name in (
            "deepseek_vl",
            "falcon",
            "gemma3",
            "gemma3n",
            "idefics",
            "lfm2_vl",
            "minicpmo",
            "mistral",
            "mllama",
            "paligemma",
            "pixtral",
            "smolvlm",
        )
    )


def _format_vlm_images_for_processor(all_images, processor=None, image_layout=None):
    if not any(all_images):
        return None
    if image_layout == "nested":
        return _nest_vlm_images_by_sample(all_images)
    if image_layout == "flat":
        return _flatten_vlm_images(all_images)
    if processor is not None and _vlm_processor_prefers_nested_images(processor):
        return _nest_vlm_images_by_sample(all_images)
    return _flatten_vlm_images(all_images)



# Rows hold different clip and image counts, so these keys convert row by row, never stacked.
_VLM_PER_ROW_MEDIA_KEYS = ("audio_bounds", "image_bound", "tgt_sizes")


def _to_mx_vlm_batch(inputs):
    if inputs.get("pixel_values") is None and inputs.get("images") is not None:
        inputs = dict(inputs)
        inputs["pixel_values"] = inputs.pop("images")
    batch = {}
    for key, value in inputs.items():
        if key == "sound_clips" and isinstance(value, (list, tuple)):
            # Nemotron's outer list is the clip axis; stacked clips would be downmixed as one 2-D clip.
            batch[key] = [
                x if isinstance(x, mx.array) else mx.array(np.asarray(x))
                for x in value
            ]
            continue
        if key in _VLM_PER_ROW_MEDIA_KEYS and isinstance(value, (list, tuple)):
            batch[key] = [mx.array(np.asarray(row)) for row in value]
            continue
        if isinstance(value, mx.array):
            batch[key] = value
        elif hasattr(value, "shape"):
            batch[key] = mx.array(value)
        elif isinstance(value, list) and len(value) > 0 and hasattr(value[0], "shape"):
            try:
                batch[key] = mx.stack([
                    mx.array(x) if not isinstance(x, mx.array) else x
                    for x in value
                ])
            except Exception:
                if key in _VLM_RAGGED_MEDIA_PAYLOAD_KEYS and len(value) > 1:
                    # Keeping only value[0] would leave one media payload for the ids and labels of every entry.
                    batch[key] = [
                        x if isinstance(x, mx.array) else mx.array(np.asarray(x))
                        for x in value
                    ]
                else:
                    batch[key] = mx.array(value[0]) if not isinstance(value[0], mx.array) else value[0]
        else:
            batch[key] = value

    for key in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in batch and not isinstance(batch[key], mx.array):
            batch[key] = mx.array(batch[key])
        if key in batch and len(batch[key].shape) == 1:
            batch[key] = batch[key].reshape((1, -1))

    if "input_ids" in batch:
        # Keep ids from before the int32 narrow: invalid ids like uint32(2**32-100) would wrap to -100.
        if "labels" not in batch:
            batch[_RAW_INPUT_IDS_FOR_LABELS] = _normalize_cce_label_dtype(
                batch["input_ids"]
            )
        batch["input_ids"] = batch["input_ids"].astype(mx.int32)
    if "attention_mask" in batch:
        batch["attention_mask"] = batch["attention_mask"].astype(mx.int32)
    # Do not narrow labels to int32: runtime CCE validates the original dtype.
    if "labels" in batch:
        batch["labels"] = _normalize_cce_label_dtype(batch["labels"])
    if "token_type_ids" in batch:
        batch["token_type_ids"] = batch["token_type_ids"].astype(mx.int32)
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = batch["mm_token_type_ids"].astype(mx.int32)

    return batch


_PYTORCH_ONLY_PROCESSOR_OUTPUT = (
    "Only returning PyTorch tensors is currently supported."
)


def _convert_vlm_processor_output(value, return_tensors):

    import torch

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return mx.array(value) if return_tensors == "mlx" else value.numpy()
    if isinstance(value, Mapping):
        converted = copy.copy(value)
        for key, item in value.items():
            converted[key] = _convert_vlm_processor_output(item, return_tensors)
        return converted
    if isinstance(value, list):
        return [_convert_vlm_processor_output(item, return_tensors) for item in value]
    if isinstance(value, tuple):
        converted = tuple(
            _convert_vlm_processor_output(item, return_tensors) for item in value
        )
        return (
            type(value)(*converted)
            if hasattr(value, "_fields")
            else type(value)(converted)
        )
    return value


_VLM_COMPONENT_KWARGS = contextvars.ContextVar("vlm_component_kwargs", default={})


def _scope_vlm_component_call(component):
    cls = type(component)
    original = cls.__call__
    if getattr(original, "_unsloth_vlm_component_kwargs", False):
        return

    @wraps(original)
    def scoped(self, *args, **kwargs):
        options = _VLM_COMPONENT_KWARGS.get().get(id(self))
        if options is not None:
            excluded, defaults = options
            kwargs = {**defaults, **kwargs}
            kwargs = {k: v for k, v in kwargs.items() if k not in excluded}
        return original(self, *args, **kwargs)

    scoped._unsloth_vlm_component_kwargs = True
    try:
        cls.__call__ = scoped
    except (TypeError, AttributeError):
        # Native callables cannot be patched and keep their own dispatch.
        pass


def _invoke_vlm_processor(processor_call, args, kwargs):
    processor = args[0] if args and hasattr(args[0], "image_processor") else processor_call
    tokenizer = getattr(processor, "tokenizer", None)
    image_processor = getattr(processor, "image_processor", None)
    if not callable(tokenizer) or not callable(image_processor):
        return processor_call(*args, **kwargs)
    from transformers.processing_utils import ImagesKwargs, TextKwargs

    text_keys = set(TextKwargs.__annotations__)
    image_keys = set(ImagesKwargs.__annotations__)
    _scope_vlm_component_call(tokenizer)
    _scope_vlm_component_call(image_processor)
    # Scope options per call, so they stay isolated from other calls and threads.
    options = dict(_VLM_COMPONENT_KWARGS.get())
    options[id(image_processor)] = (text_keys - image_keys, {})
    options[id(tokenizer)] = (
        image_keys - text_keys,
        {"padding": kwargs["padding"]} if "padding" in kwargs else {},
    )
    token = _VLM_COMPONENT_KWARGS.set(options)
    try:
        return processor_call(*args, **kwargs)
    finally:
        _VLM_COMPONENT_KWARGS.reset(token)


def _call_vlm_processor(processor_call, args, kwargs):

    return_tensors = kwargs.get("return_tensors")
    try:
        return _invoke_vlm_processor(processor_call, args, kwargs)
    except ValueError as error:
        if (
            return_tensors not in {"mlx", "np"}
            or str(error) != _PYTORCH_ONLY_PROCESSOR_OUTPUT
        ):
            raise

    retry_kwargs = dict(kwargs)
    retry_kwargs["return_tensors"] = "pt"
    output = _invoke_vlm_processor(processor_call, args, retry_kwargs)
    return _convert_vlm_processor_output(output, return_tensors)


_VLM_MM_TOKEN_TYPE_PROCESSOR_MARKERS = (
    "gemma3",
    "gemma4",
    "qwen3_vl",
    "qwen3_5",
)


def _effective_processor_call_owner(cls):
    """First MRO class that defines __call__, which tells inherited calls from subclass overrides."""

    return next(
        (
            candidate
            for candidate in getattr(cls, "__mro__", (cls,))
            if "__call__" in getattr(candidate, "__dict__", {})
        ),
        cls,
    )


def _processor_class_owns_gemma3n_token_types(cls):

    owner = _effective_processor_call_owner(cls)
    # Class names can be reused by custom processors; the module supplying __call__ identifies the owner.
    module = str(getattr(owner, "__module__", "")).lower()
    # Remote-code loads put the marker in a module suffix, never as its own path component.
    return "gemma3n" in module


def _vlm_processor_requests_mm_token_type_ids(processor):
    """Whether the processor wants mm_token_type_ids, judged by the class defining __call__, not wrapper names."""

    cls = processor.__class__
    owner = _effective_processor_call_owner(cls)
    module = str(getattr(owner, "__module__", "")).lower()
    if _processor_class_owns_gemma3n_token_types(cls):
        return False
    marker = f"{module}.{getattr(owner, '__name__', '')}".lower()
    return any(
        owner in marker
        for owner in _VLM_MM_TOKEN_TYPE_PROCESSOR_MARKERS
    )


def _mlx_vlm_process_inputs_adapter(original):

    if getattr(original, "_unsloth_pytorch_processor_output", False):
        return original

    @wraps(original)
    def patched(
        processor,
        prompts,
        images=None,
        audio=None,
        add_special_tokens=False,
        padding=True,
        padding_side="left",
        return_tensors="mlx",
        **kwargs,
    ):
        call_kwargs = dict(
            images=images,
            audio=audio,
            add_special_tokens=add_special_tokens,
            padding=padding,
            padding_side=padding_side,
            return_tensors=return_tensors,
            **kwargs,
        )
        # mlx-vlm refuses tuples, so pairs are built only after a bare-waveform refusal.
        def _as_pairs(clips):
            rate = _mlx_vlm_audio_rate(processor)
            return [(np.asarray(clip), rate) for clip in clips]

        return _call_pairing_audio_on_refusal(
            lambda kw: _call_vlm_processor(original, (processor, prompts), kw),
            call_kwargs, "audio", _as_pairs,
        )

    patched._unsloth_pytorch_processor_output = True
    return patched


def _drop_unsupported_processor_kwargs(processor, kwargs):
    """Filters up front, since per-keyword retries fail again when a second keyword is also rejected."""
    try:
        params = inspect.signature(processor.__call__).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


_LEGACY_IMAGE_SPEC = "_unsloth_legacy_image_spec"


def bind_legacy_image_processor(model, processor):
    from mlx_vlm.models.base import BaseImageProcessor
    image_processor = getattr(processor, "image_processor", None)
    if (
        getattr(model, "_unsloth_vision_released", False)
        or hasattr(processor, "tokenizer")
        or not isinstance(image_processor, BaseImageProcessor)
    ):
        return
    from PIL import Image

    merge_name = "_prepare_inputs_for_multimodal"
    merge = getattr(model, merge_name, None)
    token_id = _config_get(getattr(model, "config", None), "image_token_index")
    if (not callable(merge) or token_id is None
            or tuple(inspect.signature(merge).parameters) !=
            ("image_features", "inputs_embeds", "input_ids")):
        return
    shapes = []

    def capture(self, image_features, inputs_embeds, input_ids):
        shapes.append(image_features.shape)
        return inputs_embeds

    namespace = vars(model)
    existed, previous = merge_name in namespace, namespace.get(merge_name)
    try:
        object.__setattr__(model, merge_name, types.MethodType(capture, model))
        with _preserved_preprocessing_rng():
            pixels = np.stack(image_processor.preprocess([Image.new("RGB", (32, 32))]))
            model.get_input_embeddings(mx.array([[0, token_id, 0]]), mx.array(pixels))
    finally:
        if existed:
            object.__setattr__(model, merge_name, previous)
        else:
            object.__delattr__(model, merge_name)
    if len(shapes) != 1 or len(shapes[0]) not in (2, 3) or math.prod(shapes[0][:-1]) < 1:
        raise ValueError("Unsloth MLX: legacy image preprocessing requires one nonempty projected feature sequence.")
    count = math.prod(shapes[0][:-1])
    setattr(processor, _LEGACY_IMAGE_SPEC, (int(token_id), count, tuple(pixels.shape[1:])))
    model._unsloth_legacy_image_token_count = count


def legacy_image_inputs(processor, texts, all_images, max_seq_length, truncation=True,
                        image_context_limit=None):
    from mlx_vlm.models.base import BaseImageProcessor
    if hasattr(processor, "tokenizer") or not isinstance(getattr(processor, "image_processor", None), BaseImageProcessor) or not any(all_images):
        return None
    from mlx_vlm.utils import prepare_inputs

    spec = getattr(processor, _LEGACY_IMAGE_SPEC, None)
    if spec is None:
        raise ValueError("Unsloth MLX: legacy image training requires an expanded-image merge; load with patch_mode='patched'.")
    token_id, count, pixel_shape = spec
    if (not all(len(images) == 1 for images in all_images)
            or not all(text.count("<image>") == 1 for text in texts)):
        raise ValueError("Unsloth MLX: legacy image rows require exactly one image and <image> placeholder.")
    inputs = prepare_inputs(
        processor, images=[images[0] for images in all_images],
        prompts=texts, image_token_index=token_id,
    )
    if tuple(inputs["pixel_values"].shape[1:]) != pixel_shape:
        raise ValueError("Unsloth MLX: variable image shapes require a processor that expands its own image tokens.")
    ids, mask = _expand_image_token_sequences(
        inputs["input_ids"], inputs["attention_mask"], token_id, count,
    )
    if truncation and max_seq_length and ids.shape[1] > max_seq_length:
        side = getattr(processor, "truncation_side", "right")
        columns = slice(-max_seq_length, None) if side == "left" else slice(0, max_seq_length)
        required = _image_span_expansion_required(
            {"input_ids": ids, "attention_mask": mask},
            {"input_ids": ids[:, columns], "attention_mask": mask[:, columns]},
            [token_id], max_seq_length, image_context_limit, side=side,
        )
        if required:
            inputs["_unsloth_image_context_limit"] = image_context_limit
            columns = slice(-required, None) if side == "left" else slice(0, required)
        ids, mask = ids[:, columns], mask[:, columns]
    inputs["input_ids"], inputs["attention_mask"] = ids, mask
    inputs[_LEGACY_IMAGE_SPEC] = (token_id, count)
    validate_legacy_image_batch(inputs)
    return inputs


def validate_legacy_image_batch(batch):
    spec = batch.get(_LEGACY_IMAGE_SPEC)
    if spec is None:
        return
    token_id, count = spec
    ids = np.asarray(batch["input_ids"])
    retained = (ids == token_id).sum(axis=1)
    if np.any(retained != count):
        raise ValueError(
            f"Unsloth MLX: truncation split or removed an image span "
            f"({count} visual tokens required per row, retained {retained.tolist()}). "
            "Increase max_seq_length."
        )


def _ensure_vlm_pad_token(processor):
    tokenizer = _get_processor_tokenizer(processor)
    if getattr(tokenizer, "pad_token_id", None) is None:
        eos = getattr(tokenizer, "eos_token", None)
        if eos is not None:
            tokenizer.pad_token = eos
        elif callable(getattr(tokenizer, "convert_ids_to_tokens", None)):
            # Reuse an in-vocabulary id; masks distinguish padding from real tokens.
            token = tokenizer.convert_ids_to_tokens(0)
            if token is not None:
                tokenizer.pad_token = token
    return tokenizer


def _validate_mlx_image_input(target, has_images):
    if has_images and getattr(target, "_unsloth_supports_images", None) is False:
        name = getattr(target, "_unsloth_modality_model_type", type(target).__name__)
        raise ValueError(
            getattr(target, "_unsloth_image_input_error", None)
            or f"Unsloth MLX: `{name}` has no vision path; image and video inputs are not supported."
        )


def _row_has_images(item):
    if isinstance(item, (list, tuple)):
        return any(_row_has_images(part) for part in item)
    if not isinstance(item, dict):
        return False
    if item.get("type") in ("image", "image_url", "input_image",
                            "video", "video_url", "input_video"):
        return True
    for key in ("image", "images", "image_url", "input_image", "pixel_values",
                "video", "videos", "video_url", "input_video", "pixel_values_videos"):
        value = item.get(key)
        if value is not None and not (isinstance(value, (list, tuple)) and not value):
            return True
    return any(_row_has_images(item.get(key)) for key in (
        "messages", "conversations", "content", "prompt", "completion", "text",
    ))


def _validate_mlx_training_row(target, item):
    has_images = _row_has_images(item)
    _validate_mlx_image_input(target, has_images)
    error = getattr(target, "_unsloth_text_training_error", None)
    if error and not has_images and not _raw_row_has_audio(item):
        raise ValueError(error)


def _check_one_modality(images, audio):
    if len({"image" if row else bool(clips) for row, clips in zip(images, audio)}) > 1:
        raise ValueError(
            "Unsloth MLX: Phi-4 chooses one set of decoder weights per batch. "
            "Group rows with images, rows with only audio, and text rows separately."
        )


def _processor_vlm_inputs(
    processor,
    texts,
    all_images,
    max_seq_length,
    suffixes=None,
    truncation=True,
    padding_side=None,
    all_audio=None,
    image_context_limit=None,
    all_videos=None,
    all_video_kwargs=None,
):
    _validate_mlx_image_input(processor, any(all_images) or any(all_videos or ()))
    if getattr(processor, "_unsloth_one_modality", False):
        _check_one_modality(all_images, all_audio or [()] * len(texts))
    model_type = getattr(processor, "_unsloth_model_type", None) or getattr(processor, "model_type", None)
    marker = getattr(processor, "image_token", None)
    if any(all_images) and marker and model_type in ("gemma4", "gemma4_unified"):
        # Gemma 4 consumes a flat list of images across prompts.
        for index, (text, row) in enumerate(zip(texts, _nest_vlm_images_by_sample(all_images))):
            if text.count(marker) != len(row):
                raise ValueError(
                    f"Unsloth: row {index} has {len(row)} images and {text.count(marker)} image markers."
                )
    legacy = legacy_image_inputs(
        processor, texts, all_images, max_seq_length, truncation, image_context_limit,
    )
    if legacy is not None:
        if any(all_videos or ()):
            raise ValueError(
                f"Unsloth MLX: `{type(processor).__name__}` is a legacy image-only "
                "processor; video rows need a video-capable processor (Qwen-VL family)."
            )
        return legacy
    tokenizer = _ensure_vlm_pad_token(processor)
    images = _format_vlm_images_for_processor(all_images, processor=processor)
    audio = _format_vlm_audio_for_processor(all_audio, processor=processor)
    videos = None
    video_proc_kwargs = {}
    if all_videos and any(all_videos):
        if "videos" not in _drop_unsupported_processor_kwargs(processor, {"videos": True}):
            raise ValueError(
                f"Unsloth MLX: `{type(processor).__name__}` does not accept video "
                "inputs. Video rows need a video-capable processor (Qwen-VL family)."
            )
        model_type = _mlx_vlm_canonical_model_type(model_type)
        if model_type in _VLM_TEXT_ONLY_EMBEDDER_MODEL_TYPES:
            raise ValueError(
                f"Unsloth MLX: video training is not supported for {model_type} yet; "
                "its MLX backbone drops `pixel_values_videos` on the floor."
            )
        # Like the CUDA collator, pass fps only when it aligns clip for clip.
        nested = [list(row) for row in all_videos if row]
        flat_fps = []
        aligned = True
        for row, kw in zip(all_videos, all_video_kwargs or []):
            if not row:
                continue
            row_fps = (kw or {}).get("fps") if isinstance(kw, dict) else None
            if row_fps is None or len(row_fps) != len(row):
                aligned = False
                break
            flat_fps.extend(row_fps)
        _require_video_runtime()
        from unsloth_zoo.vision_utils import video_processor_kwargs

        videos, video_proc_kwargs = video_processor_kwargs(
            processor, nested, flat_fps if aligned else [],
        )
        # mlx-vlm processors read a passed fps=None as the rate (Qwen3-Omni divides by it); omit it as unknown.
        video_proc_kwargs = {k: v for k, v in video_proc_kwargs.items() if v is not None}
        # mlx-vlm treats each element of `videos` as one clip.
        videos = [video for row in videos for video in row]
        if any(all_images) and not _vlm_encodes_both_media(model_type):
            # Other embedders encode one stream per forward; the other's tokens would train as text.
            raise ValueError(
                "Unsloth MLX VLM: a batch cannot mix images and videos yet. Keep image and video rows "
                "in separate datasets or batches."
            )
    text_only = images is None and audio is None and videos is None and callable(tokenizer)
    if text_only:
        processor = tokenizer
    base_kwargs = dict(
        text=texts,
        padding=True,
        return_tensors="np",
        add_special_tokens=False,
    )
    base_kwargs = _drop_unsupported_processor_kwargs(processor, base_kwargs)
    if videos is not None:
        base_kwargs["videos"] = videos
        base_kwargs.update(
            _drop_unsupported_processor_kwargs(processor, video_proc_kwargs)
        )
    audio_kwarg = None
    if audio is not None:
        audio_kwarg = _vlm_processor_audio_kwarg(processor)
        base_kwargs[audio_kwarg] = audio
        # Collate through the repaired copy; the caller's processor stays unchanged.
        processor = _audio_repaired_processor(processor)
    if truncation:
        base_kwargs.update(_drop_unsupported_processor_kwargs(processor, {
            "truncation": True,
            **({} if max_seq_length is None else {"max_length": max_seq_length}),
        }))
        if audio is not None:
            # transformers fans flat max_length out to audio as a sample budget; empty audio_kwargs shields it.
            base_kwargs.update(_drop_unsupported_processor_kwargs(
                processor, {"audio_kwargs": {}},
            ))
    if padding_side is not None:
        base_kwargs["padding_side"] = padding_side
    if images is not None:
        image_layouts = (
            ("nested", "flat")
            if _vlm_processor_prefers_nested_images(processor)
            else ("flat", "nested")
        )
    else:
        image_layouts = (None,)
    if suffixes is not None and any(suffix is not None for suffix in suffixes):
        base_kwargs["text_pair" if text_only else "suffix"] = [
            (suffix or "") + (getattr(tokenizer, "eos_token", None) or "")
            if text_only else (suffix or "") for suffix in suffixes
        ]
        if text_only:
            base_kwargs["return_token_type_ids"] = True
    if _vlm_processor_requests_mm_token_type_ids(processor):
        base_kwargs["return_mm_token_type_ids"] = True

    def _run_layouts():
        first_error = None
        for image_layout in image_layouts:
            proc_kwargs = dict(base_kwargs)
            if image_layout is not None:
                proc_kwargs["images"] = _format_vlm_images_for_processor(
                    all_images,
                    processor=processor,
                    image_layout=image_layout,
                )
            try:
                return _call_vlm_processor(processor, (), proc_kwargs)
            except TypeError as exc:
                if (
                    "audio_kwargs" in str(exc)
                    and "unexpected keyword argument" in str(exc)
                    and "audio_kwargs" in proc_kwargs
                ):
                    # Gemma 4 forwards leftover kwargs to its tokenizer, so it rejects the audio_kwargs shield.
                    proc_kwargs.pop("audio_kwargs")
                    try:
                        return _call_vlm_processor(processor, (), proc_kwargs)
                    except Exception as retry_exc:
                        if first_error is None:
                            first_error = retry_exc
                        if len(image_layouts) == 1:
                            raise
                        continue
                if (
                    "add_special_tokens" in str(exc)
                    # Bound twice, or not accepted: both mean drop and retry.
                    and ("multiple values" in str(exc)
                         or "unexpected keyword argument" in str(exc))
                    and "add_special_tokens" in proc_kwargs
                ):
                    proc_kwargs.pop("add_special_tokens", None)
                    try:
                        return _call_vlm_processor(processor, (), proc_kwargs)
                    except Exception as retry_exc:
                        if first_error is None:
                            first_error = retry_exc
                        if len(image_layouts) == 1:
                            raise
                        continue
                if "padding_side" in str(exc) and "padding_side" in proc_kwargs:
                    proc_kwargs.pop("padding_side", None)
                    try:
                        return _call_vlm_processor(processor, (), proc_kwargs)
                    except Exception as retry_exc:
                        if first_error is None:
                            first_error = retry_exc
                        if len(image_layouts) == 1:
                            raise
                        continue
                if first_error is None:
                    first_error = exc
                if len(image_layouts) == 1:
                    raise
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                if len(image_layouts) == 1:
                    raise
        raise first_error

    def _require_video_output(inputs):
        # A processor can accept `videos` and still emit nothing for them.
        if videos is not None and not any("video" in key and inputs.get(key) is not None for key in inputs):
            raise ValueError(
                f"Unsloth MLX: `{type(processor).__name__}` accepted the video inputs but returned no video "
                "features, so the clips would train as text. Video rows need a video-capable processor (Qwen-VL family)."
            )
        return inputs

    if audio_kwarg is None:
        inputs = _require_video_output(_run_layouts())
        # Free-form floats or Mappings in second_per_grid_ts would fracture compile families.
        timing = inputs.pop("second_per_grid_ts", None)
        if timing is not None:
            inputs["_unsloth_second_per_grid_ts"] = tuple(float(t) for t in np.asarray(timing).reshape(-1))
        inputs.pop("video_metadata", None)
        if text_only and "text_pair" in base_kwargs:
            inputs["labels"] = np.where(
                np.asarray(inputs["token_type_ids"]) == 0, -100,
                np.asarray(inputs["input_ids"]),
            )
            inputs["_unsloth_suffix_only_loss"] = True
        return inputs

    def _run_audio_layouts():
        return _repair_audio_batch(
            _run_layouts(), base_kwargs[audio_kwarg], processor,
        )

    def _invoke(kwargs):
        base_kwargs[audio_kwarg] = kwargs[audio_kwarg]
        return _run_audio_layouts()

    return _require_video_output(_call_pairing_audio_on_refusal(
        _invoke, {audio_kwarg: audio}, audio_kwarg,
        lambda clips: _audio_payload_as_pairs(clips, processor),
    ))


def _as_numpy_vlm_field(inputs, key):
    value = inputs[key]
    arr = np.asarray(value)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


# Processor-authored arrays aligned to the token columns, beyond `_VLM_WIDTH_PADDABLE_KEYS`.
_VLM_PROCESSOR_TOKEN_ALIGNED_KEYS = ("images_seq_mask",)

# Compaction may move only keys inert at zero, since the gather writes zero into vacated slots.
_VLM_RELOCATABLE_SIDECAR_KEYS = tuple(
    key for key, inert in _VLM_WIDTH_PADDABLE_KEYS.items()
    if inert == 0 and key != "attention_mask"
) + _VLM_PROCESSOR_TOKEN_ALIGNED_KEYS


def _vlm_token_aligned_sidecars(inputs, ids_shape):
    """Fields are matched by name, since an (images, 2) grid can match a two-token batch by shape."""
    sidecars = {}
    for key in _VLM_RELOCATABLE_SIDECAR_KEYS:
        if inputs.get(key) is None:
            continue
        values = _as_numpy_vlm_field(inputs, key)
        if values.shape == ids_shape:
            sidecars[key] = values
    return sidecars


def _right_pad_vlm_rows(inputs, processor):
    """Compacts real tokens to the front: once the mask is withheld, causality excludes only trailing pads."""
    value = inputs.get("attention_mask") if hasattr(inputs, "get") else None
    if value is None:
        return inputs
    mask = _as_numpy_vlm_field(inputs, "attention_mask")
    # An interior pad counts as much as a leading one.
    moved = np.any(mask[:, :-1] < mask[:, 1:], axis=1)
    if not moved.any():
        return inputs
    generated = [
        key for key in _VLM_WIDTH_GENERATED_KEYS if inputs.get(key) is not None
    ]
    if generated:
        # Coordinates of the layout the repair replaces, not labels that travel.
        raise ValueError(
            f"Unsloth MLX: {type(processor).__name__} left-padded this batch "
            f"and supplied its own {', '.join(generated)}, which cannot be "
            f"re-derived for the repaired row order."
        )
    bounds = _audio_bounds_per_row(inputs) or ()
    # Only rows the repair moves lose their span coordinates.
    stale = [
        index for index, spans in enumerate(bounds)
        if spans and index < moved.shape[0] and bool(moved[index])
    ]
    if stale:
        # Spans index the pre-repair layout and nothing re-derives them, so audio would land on wrong tokens.
        raise ValueError(
            f"Unsloth MLX: {type(processor).__name__} did not put row(s) "
            f"{stale} content-first despite being asked for right-padded rows, "
            f"and reports their audio positions as spans, which name the layout "
            f"the repair replaces."
        )
    # Sidecar relocation skips `image_bound`, so stale spans would silently misplace image features.
    image_stale = [
        index for index, spans in enumerate(_image_bounds_per_row(inputs) or ())
        if spans and index < moved.shape[0] and bool(moved[index])
    ]
    if image_stale:
        raise ValueError(
            f"Unsloth MLX: {type(processor).__name__} did not put row(s) "
            f"{image_stale} content-first despite being asked for right-padded "
            f"rows, and reports their image positions as spans, which name the "
            f"layout the repair replaces."
        )
    ids = _as_numpy_vlm_field(inputs, "input_ids")
    extras = _vlm_token_aligned_sidecars(inputs, ids.shape)
    ids, mask, extras = _flush_vlm_arrays_to_side(
        ids, mask, "right", _vlm_pad_token_id(processor, default=0), extras,
    )
    inputs["input_ids"] = ids
    inputs["attention_mask"] = mask
    for key, values in extras.items():
        inputs[key] = values
    return inputs


def _common_text_prefix(left, right):
    end = 0
    for lhs, rhs in zip(left, right):
        if lhs != rhs:
            break
        end += 1
    return left[:end]


def _vlm_tokenizer_padding_side(processor):
    tokenizer = _get_processor_tokenizer(processor)
    side = getattr(tokenizer, "padding_side", "right")
    return "left" if side == "left" else "right"


def _vlm_pad_token_id(processor, default=None):
    tokenizer = _get_processor_tokenizer(processor)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        if default is not None:
            return default
        raise ValueError(
            "Tokenizer must define `pad_token_id` for prompt-completion collation."
        )
    return int(pad_id)


def _concat_vlm_token_type_ids(prompt_inputs, completion_inputs, p_ids, c_ids):
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key not in prompt_inputs and key not in completion_inputs:
            continue
        p_tt = (
            _as_numpy_vlm_field(prompt_inputs, key)
            if key in prompt_inputs else np.zeros_like(p_ids)
        )
        c_tt = (
            _as_numpy_vlm_field(completion_inputs, key)
            if key in completion_inputs else np.zeros_like(c_ids)
        )
        return key, np.concatenate((p_tt, c_tt), axis=1)
    return None, None


def _flush_vlm_arrays_to_side(input_ids, attention_mask, side, pad_id, extras):
    keep = attention_mask.astype(bool)
    if keep.all():
        return input_ids, attention_mask, extras

    batch, seq_len = input_ids.shape
    counts = keep.sum(axis=1)
    ranks = np.cumsum(keep, axis=1) - 1
    if side == "left":
        dst = (seq_len - counts)[:, None] + ranks
    else:
        dst = ranks

    row_idx, col_src = np.nonzero(keep)
    col_dst = dst[row_idx, col_src].astype(np.int64)

    new_ids = np.full(input_ids.shape, pad_id, dtype=input_ids.dtype)
    new_mask = np.zeros(attention_mask.shape, dtype=attention_mask.dtype)
    new_ids[row_idx, col_dst] = input_ids[row_idx, col_src]
    new_mask[row_idx, col_dst] = 1

    new_extras = {}
    for key, values in extras.items():
        out = np.zeros(values.shape, dtype=values.dtype)
        out[row_idx, col_dst] = values[row_idx, col_src]
        new_extras[key] = out

    max_count = int(counts.max()) if counts.size else 0
    if 0 < max_count < seq_len:
        sl = slice(seq_len - max_count, seq_len) if side == "left" else slice(0, max_count)
        new_ids = new_ids[:, sl]
        new_mask = new_mask[:, sl]
        new_extras = {key: value[:, sl] for key, value in new_extras.items()}

    return new_ids, new_mask, new_extras


def _truncate_vlm_arrays_by_side(input_ids, attention_mask, side, max_seq_length, extras):
    if max_seq_length is None or max_seq_length <= 0 or input_ids.shape[1] <= max_seq_length:
        return input_ids, attention_mask, extras
    if side == "left":
        # Keep each row's start like CUDA's _left_truncation_index; [-max_seq_length:] cut the prompt.
        starts = input_ids.shape[1] - np.maximum(np.count_nonzero(attention_mask, axis=1), max_seq_length)
        idx = starts[:, None] + np.arange(max_seq_length)

    def take(value):
        if side == "left":
            return np.take_along_axis(value, idx, axis=1)
        return value[:, :max_seq_length]

    return (
        take(input_ids),
        take(attention_mask),
        {key: take(value) for key, value in extras.items()},
    )


def _image_truncation_token_ids(processor, ignore_token_ids):
    ids = list(_get_vlm_ignore_token_ids(processor) or ())
    for token_id in ignore_token_ids or ():
        _append_unique_int(ids, token_id)
    for source in (processor, _get_processor_tokenizer(processor)):
        for key in ("image_token_ids", "image_token_id", "image_token_index"):
            _append_unique_int(ids, getattr(source, key, None))
    return ids


def _vlm_image_context_limit(config):
    limits = []
    for source in (config, _config_get(config, "text_config", None)):
        for key in ("max_position_embeddings", "max_sequence_length", "max_seq_len"):
            value = _config_get(source, key, None)
            if isinstance(value, int) and 0 < value < 2**31:
                limits.append(value)
    return min(limits) if limits else None


def _image_span_expansion_required(full_inputs, inputs, token_ids, max_seq_length,
                                   context_limit=None, side="right"):
    full_ids = _as_numpy_vlm_field(full_inputs, "input_ids")
    ids = _as_numpy_vlm_field(inputs, "input_ids")
    full_mask = (np.ones_like(full_ids) if full_inputs.get("attention_mask") is None
                 else _as_numpy_vlm_field(full_inputs, "attention_mask"))
    mask = (np.ones_like(ids) if inputs.get("attention_mask") is None
            else _as_numpy_vlm_field(inputs, "attention_mask"))
    lost = []
    required = 0
    for index, (full_row, row) in enumerate(zip(full_ids, ids)):
        valid = np.flatnonzero(full_mask[index])
        full_row = full_row[full_mask[index].astype(bool)]
        row = row[mask[index].astype(bool)]
        expected = full_row[np.isin(full_row, token_ids or ()) | (full_row < 0)]
        retained = row[np.isin(row, token_ids or ()) | (row < 0)]
        if not np.array_equal(expected, retained):
            lost.append(index)
            # Columns the row spans from the kept edge, not the batch width.
            if valid.size:
                required = max(required, int(
                    full_ids.shape[1] - valid[0] if side == "left" else valid[-1] + 1))
    if not lost:
        return 0
    if context_limit is None or required > context_limit:
        raise ValueError(
            f"Unsloth MLX: max_seq_length={max_seq_length} truncates an image "
            f"span in batch row {lost[0]}. Set max_seq_length>={required} to "
            f"retain the complete row; automatic expansion requires a known "
            f"model context limit >= {required} (got {context_limit})."
        )
    import warnings
    warnings.warn(
        f"Unsloth MLX: preserving complete image spans in {len(lost)} row(s) "
        f"by expanding this batch from max_seq_length={max_seq_length} to "
        f"{required} tokens (model context limit {context_limit}).",
        stacklevel=3,
    )
    return required


def _collate_vlm_prompt_completion_batch(
    items,
    processor,
    max_seq_length,
    image_size,
    ignore_token_ids=None,
    completion_only_loss=None,
    reject_mlx_valued=False,
    image_context_limit=None,
):
    prompt_texts = []
    completion_texts = []
    all_images = []
    all_audio = []
    all_videos = []
    all_video_kwargs = []

    for item in items:
        if item.get("image") is not None:
            turns, completion = item.get("prompt", ""), item.get("completion", "")
            turns = turns + (completion if isinstance(completion, list) else []) if isinstance(turns, list) else [{"content": str(turns)}]
            item = _read_vlm_image_column(item, turns, processor, reject_mlx_valued)
        item = _read_vlm_prompt_completion_images(item, processor)
        prompt, completion = _vlm_prompt_completion(item, processor)
        prompt_messages = prompt if isinstance(prompt, list) else None
        completion_messages = completion if isinstance(completion, list) else None
        template_options = _vlm_row_template_options(item, prompt_messages)
        # Scan the completion too, so a misplaced clip cannot pass the gate.
        if any(_vlm_audio_part_state(completion_messages or [])):
            raise ValueError(
                "Unsloth MLX: audio in the completion half is not supported; "
                "put the audio in the prompt so it conditions the response."
            )
        if any(
            isinstance(part, dict) and (part.get("type") in _VIDEO_PART_TYPES or any(k in part for k in _VIDEO_PART_TYPES))
            for message in (completion_messages or []) if isinstance(message, dict)
            for part in (message.get("content") if isinstance(message.get("content"), list) else ())
        ):
            # The completion half is tokenized without media, so its placeholders would never be expanded.
            raise ValueError(
                "Unsloth MLX: video in the completion half is not supported; "
                "put the video in the prompt so it conditions the response."
            )
        audio = _extract_vlm_audio(item, prompt_messages or [], processor)
        if prompt_messages is not None:
            prompt_messages, audio = _split_audio_past_the_window(
                prompt_messages, audio, processor,
            )
        all_audio.append(audio)
        item = _bind_mixed_media(
            item, (prompt_messages or []) + (completion_messages or []), processor, prompt_completion=True,
        )

        if prompt_messages is not None:
            prompt_text = _render_vlm_messages(
                processor,
                prompt_messages,
                add_generation_prompt=True,
                **template_options,
            )
        else:
            prompt_text = str(prompt)

        if completion_messages is not None:
            render = partial(_render_vlm_messages, processor, **template_options)
            full_text, end = _split_rendered_chat(render, prompt_text, prompt_messages, completion_messages)
            prompt_text, completion_text = full_text[:end], full_text[end:]
        else:
            completion_text = str(completion)
        markers = _vlm_image_markers(processor)
        images, videos, video_kwargs = _extract_vlm_pc_media(
            item, prompt_messages, completion_messages, image_size,
            size_factor=_vlm_size_factor(processor), clip_frames=_vlm_clip_frames(processor),
            image_markers=markers,
        )
        # Pictures beyond the prompt's places belong to the completion; a marker alone may be an answer quoting it.
        prompt_places = image_places(prompt_messages or [{"content": str(prompt)}], markers)
        bare, filled = _vlm_vision_part_state(completion_messages)
        written = str(completion_messages)
        if filled or bare and any(completion_text.count(marker) > written.count(marker) for marker in (*markers, "<|image_")) or (
            prompt_places is not None and len(images) > prompt_places
        ):
            raise ValueError(
                "Unsloth MLX: an image in the completion half is not supported; "
                "put the image in the prompt so it conditions the response."
            )

        prompt_texts.append(prompt_text)
        completion_texts.append(completion_text)
        all_images.append(images)
        all_videos.append(videos)
        all_video_kwargs.append(video_kwargs)

    prompt_inputs = _processor_vlm_inputs(
        processor,
        prompt_texts,
        all_images,
        max_seq_length,
        truncation=False,
        padding_side="left",
        all_audio=all_audio,
        all_videos=all_videos,
        all_video_kwargs=all_video_kwargs,
    )
    # Untruncated halves: only run presence is checkable until the combine.
    audio_counts = [len(clips) for clips in all_audio]
    if any(audio_counts) and _audio_bounds_per_row(prompt_inputs) is not None:
        # Spans are absolute coordinates into one half; combine, flush and truncate can move tokens off them.
        raise NotImplementedError(
            f"Unsloth MLX: {type(processor).__name__} reports audio positions as "
            f"spans, which prompt/completion collation can move the tokens out "
            f"from under. Use a single `text`/messages column for audio rows "
            f"with this model."
        )
    _assert_audio_runs_intact(
        prompt_inputs, audio_counts, processor, None, truncated=False,
        clips=all_audio,
    )
    audio_budget = _audio_fixed_budget(processor)
    audio_soft_ids = (
        _get_vlm_audio_soft_token_ids(processor) if any(audio_counts) else None
    )
    image_token_ids = _image_truncation_token_ids(processor, ignore_token_ids)
    completion_inputs = _processor_vlm_inputs(
        processor,
        completion_texts,
        [[] for _ in completion_texts],
        max_seq_length,
        truncation=False,
        padding_side="right",
    )

    pc_host_valued = (
        _vlm_inputs_host_valued(prompt_inputs)
        and _vlm_inputs_host_valued(completion_inputs)
    )
    # The carrier transports data, never the live processor, so read tokenizer scalars on this thread.
    flush_side = _vlm_tokenizer_padding_side(processor)
    pad_id = _vlm_pad_token_id(processor)
    if not pc_host_valued and reject_mlx_valued:
        # Materialize here: lazy MLX arrays cannot cross threads.
        _materialize_mlx_values(prompt_inputs, completion_inputs)
        return _HostStagedVLMBatch(
            None, None, host_valued=False,
            ignore_token_ids=ignore_token_ids,
            pc_opaque=(prompt_inputs, completion_inputs, flush_side, pad_id,
                       max_seq_length, completion_only_loss, image_token_ids, image_context_limit),
            pc_audio=(audio_counts, audio_soft_ids, audio_budget),
        )
    return _combine_vlm_prompt_completion_inputs(
        prompt_inputs, completion_inputs, flush_side, pad_id, max_seq_length,
        ignore_token_ids=ignore_token_ids,
        completion_only_loss=completion_only_loss,
        image_token_ids=image_token_ids,
        image_context_limit=image_context_limit,
        reject_mlx_valued=reject_mlx_valued,
        audio_counts=audio_counts, audio_soft_ids=audio_soft_ids,
        audio_budget=audio_budget,
    )


def _combine_vlm_prompt_completion_inputs(
    prompt_inputs,
    completion_inputs,
    flush_side,
    pad_id,
    max_seq_length,
    ignore_token_ids=None,
    completion_only_loss=None,
    reject_mlx_valued=False,
    audio_counts=None,
    audio_soft_ids=None,
    audio_budget=None,
    image_token_ids=None,
    image_context_limit=None,
):
    """Takes tokenizer scalars, never the processor: it may run on the consumer thread via pc_opaque."""
    pc_host_valued = (
        _vlm_inputs_host_valued(prompt_inputs)
        and _vlm_inputs_host_valued(completion_inputs)
    )
    p_ids = _as_numpy_vlm_field(prompt_inputs, "input_ids")
    c_ids = _as_numpy_vlm_field(completion_inputs, "input_ids")
    p_mask = _as_numpy_vlm_field(prompt_inputs, "attention_mask")
    c_mask = _as_numpy_vlm_field(completion_inputs, "attention_mask")
    input_ids = np.concatenate((p_ids, c_ids), axis=1)
    attention_mask = np.concatenate((p_mask, c_mask), axis=1)
    completion_mask = np.concatenate((np.zeros_like(p_mask), c_mask), axis=1)
    token_type_key, token_type_ids = _concat_vlm_token_type_ids(
        prompt_inputs, completion_inputs, p_ids, c_ids,
    )

    extras = {"completion_mask": completion_mask}
    if token_type_key is not None:
        extras[token_type_key] = token_type_ids

    input_ids, attention_mask, extras = _flush_vlm_arrays_to_side(
        input_ids, attention_mask, flush_side, pad_id, extras,
    )
    full_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
    full_extras = extras
    expanded = False
    input_ids, attention_mask, extras = _truncate_vlm_arrays_by_side(
        input_ids, attention_mask, flush_side, max_seq_length, extras,
    )
    if any(prompt_inputs.get(key) is not None for key in ("pixel_values", "images", "pixel_values_videos")):
        required = _image_span_expansion_required(
            full_inputs, {"input_ids": input_ids, "attention_mask": attention_mask},
            image_token_ids or ignore_token_ids, max_seq_length, image_context_limit,
            side=flush_side,
        )
        expanded = bool(required)
        if expanded:
            input_ids, attention_mask, extras = _truncate_vlm_arrays_by_side(
                full_inputs["input_ids"], full_inputs["attention_mask"], flush_side,
                required, full_extras,
            )
    # Truncation keeps CUDA's side; the rows still have to arrive right-padded.
    input_ids, attention_mask, extras = _flush_vlm_arrays_to_side(
        input_ids, attention_mask, "right", pad_id, extras,
    )
    if audio_counts and any(audio_counts):
        # A cut audio run still leaves one run per clip, identifiable only by length, so check the fixed budget.
        _assert_audio_runs_intact_ids(
            input_ids, attention_mask, audio_counts, audio_soft_ids,
            input_ids.shape[1] if expanded else max_seq_length, budget=audio_budget,
        )

    combined_inputs = dict(prompt_inputs)
    if expanded:
        combined_inputs["_unsloth_image_context_limit"] = image_context_limit
    combined_inputs["input_ids"] = input_ids
    combined_inputs["attention_mask"] = attention_mask
    if token_type_key is not None:
        combined_inputs[token_type_key] = extras[token_type_key]
    completion_only_loss_enabled = (
        True if completion_only_loss is None else bool(completion_only_loss)
    )
    if pc_host_valued and _vlm_ids_integer_host(combined_inputs):
        label_mask = _stage_vlm_label_mask_np(
            combined_inputs, ignore_token_ids=ignore_token_ids,
        )
        if completion_only_loss_enabled:
            label_mask = label_mask | (
                np.asarray(extras["completion_mask"]) == 0
            )
        return _HostStagedVLMBatch(
            combined_inputs, label_mask, ignore_token_ids=ignore_token_ids,
            widen_labels_int64=completion_only_loss_enabled,
        )
    if reject_mlx_valued:
        # Float or exotic ids must never reach MLX conversion off the consumer thread.
        _reject_non_integer_host_vlm_ids("the processor")
    batch = _to_mx_vlm_batch(combined_inputs)
    batch["labels"] = _apply_vlm_label_masks(
        batch, ignore_token_ids=ignore_token_ids,
    )
    if completion_only_loss_enabled:
        legacy_np = np.asarray(batch["labels"].tolist(), dtype=np.int64)
        legacy_np[np.asarray(extras["completion_mask"]) == 0] = -100
        batch["labels"] = mx.array(legacy_np)
    return _HostStagedVLMBatch(
        None, None, host_valued=False,
        ignore_token_ids=ignore_token_ids, prefinalized=batch,
    )


def _collate_vlm_batch(items, processor, max_seq_length, image_size,
                       reject_mlx_valued=False,
                       formatting_func=None, ignore_token_ids=None,
                       completion_only_loss=None,
                       return_prompt_completion=False, image_context_limit=None):
    normalize_vlm_processor_chat_template(processor, strict=False)
    if reject_mlx_valued and any(_contains_mlx_values(item) for item in items):
        # Reject before formatting or the processor touches them off-thread.
        _reject_mlx_valued_vlm("the dataset row")
    if formatting_func is not None:
        # Gate the rows as supplied: a formatter must not hide audio.
        for item in items:
            if _raw_row_has_audio(item):
                _check_audio_family_gate(processor)
                break
    formatted_items = []
    for item in items:
        _validate_mlx_image_input(processor, _row_has_images(item))
        if formatting_func is not None:
            formatted = formatting_func(item)
            if reject_mlx_valued and _contains_mlx_values(formatted):
                # Formatters can introduce MLX values after the row scan.
                _reject_mlx_valued_vlm("the formatting function")
            item = formatted
        _validate_mlx_training_row(processor, item)
        formatted_items.append(item)

    collate = partial(
        _collate_formatted_vlm_rows, processor=processor, max_seq_length=max_seq_length, image_size=image_size,
        reject_mlx_valued=reject_mlx_valued, ignore_token_ids=ignore_token_ids,
        completion_only_loss=completion_only_loss, return_prompt_completion=return_prompt_completion,
        image_context_limit=image_context_limit,
    )
    return collate_image_column_rows(
        collate, formatted_items, partial(_known_vlm_picture_rows, processor), _tell_vlm_image_column,
    )


def _collate_formatted_vlm_rows(formatted_items, processor, max_seq_length, image_size, reject_mlx_valued,
                                ignore_token_ids, completion_only_loss, return_prompt_completion, image_context_limit):
    if (
        formatted_items
        and isinstance(formatted_items[0], dict)
        and "prompt" in formatted_items[0]
        and "completion" in formatted_items[0]
    ):
        batch = _collate_vlm_prompt_completion_batch(
            formatted_items, processor, max_seq_length, image_size,
            ignore_token_ids=ignore_token_ids,
            completion_only_loss=completion_only_loss,
            reject_mlx_valued=reject_mlx_valued,
            image_context_limit=image_context_limit,
        )
        return (batch, True) if return_prompt_completion else batch

    all_texts = []
    all_images = []
    all_audio = []
    all_videos = []
    all_video_kwargs = []
    all_suffixes = []

    for item in formatted_items:
        raw = _select_vlm_messages_or_raw(item, processor)
        if raw is not item:
            read = _read_vlm_image_column(item, raw, processor, reject_mlx_valued)
            raw, item = _place_vlm_column_images(processor, read, raw), read
        if raw is item:
            text = render_mlx_chat_example(processor, item, is_vlm=True)
            # A bare message list still carries media parts.
            messages = (
                _normalize_vlm_messages(item if isinstance(item, list) else [item])
                if isinstance(item, (list, dict)) else []
            )
        else:
            messages = _normalize_vlm_messages(raw)
            item = _bind_mixed_media(item, messages, processor)
            text = _render_vlm_messages(processor, messages, **_vlm_row_template_options(item, messages))
        if not text:
            raise ValueError(
                "Unsloth MLX VLM: no text could be rendered for this dataset row. "
                "Provide messages/conversations, a text field, or a formatting_func."
            )
        images, videos, video_kwargs = _extract_vlm_media(
            item, messages, image_size, size_factor=_vlm_size_factor(processor),
            clip_frames=_vlm_clip_frames(processor),
        )
        audio = _extract_vlm_audio(item, messages, processor)
        if raw is not item or isinstance(item, list):
            split, audio = _split_audio_past_the_window(messages, audio, processor)
            if split is not messages and raw is item:
                text = render_mlx_chat_example(processor, split, is_vlm=True)
            elif split is not messages:
                text = _render_vlm_messages(processor, split, **_vlm_row_template_options(item, split))
        all_texts.append(text)
        all_images.append(images)
        all_videos.append(videos)
        all_video_kwargs.append(video_kwargs)
        all_audio.append(audio)
        all_suffixes.append(item.get("suffix") if isinstance(item, dict) else None)

    if any(all_audio):
        _assert_text_carries_no_audio_delimiters(all_texts, all_audio, processor)
    inputs = _right_pad_vlm_rows(
        _processor_vlm_inputs(
            processor, all_texts, all_images, max_seq_length,
            suffixes=all_suffixes,
            padding_side="right",
            all_audio=all_audio,
            image_context_limit=image_context_limit,
            all_videos=all_videos,
            all_video_kwargs=all_video_kwargs,
        ),
        processor,
    )
    if ((any(all_images) or any(all_videos)) and max_seq_length
            and _as_numpy_vlm_field(inputs, "input_ids").shape[1] >= max_seq_length):
        full_inputs = _right_pad_vlm_rows(_processor_vlm_inputs(
            processor, all_texts, all_images, max_seq_length,
            suffixes=all_suffixes, truncation=False, padding_side="right",
            all_audio=all_audio,
            all_videos=all_videos,
            all_video_kwargs=all_video_kwargs,
        ), processor)
        required = _image_span_expansion_required(
            full_inputs, inputs,
            _image_truncation_token_ids(processor, ignore_token_ids), max_seq_length,
            image_context_limit,
        )
        if required:
            inputs = _right_pad_vlm_rows(_processor_vlm_inputs(
                processor, all_texts, all_images, required,
                suffixes=all_suffixes, padding_side="right", all_audio=all_audio,
                all_videos=all_videos, all_video_kwargs=all_video_kwargs,
            ), processor)
            inputs["_unsloth_image_context_limit"] = image_context_limit
    audio_counts = [len(clips) for clips in all_audio]
    effective_length = (
        _as_numpy_vlm_field(inputs, "input_ids").shape[1]
        if inputs.get("_unsloth_image_context_limit") is not None else max_seq_length
    )
    _assert_audio_runs_intact(inputs, audio_counts, processor, effective_length,
                             clips=all_audio)
    if _vlm_inputs_host_valued(inputs) and _vlm_ids_integer_host(inputs):
        label_mask = _stage_vlm_label_mask_np(
            inputs, ignore_token_ids=ignore_token_ids,
        )
        staged = _HostStagedVLMBatch(
            inputs, label_mask, ignore_token_ids=ignore_token_ids,
        )
    elif reject_mlx_valued and not _vlm_inputs_host_valued(inputs):
        # Materialize here: lazy MLX arrays cannot cross threads. Labels are decided at finalize.
        _materialize_mlx_values(inputs)
        staged = _HostStagedVLMBatch(
            inputs, None, host_valued=False,
            ignore_token_ids=ignore_token_ids,
        )
    elif reject_mlx_valued:
        # Host-valued non-integer ids: legacy conversion would run producer-side.
        _reject_non_integer_host_vlm_ids("the processor")
    else:
        # MLX-valued outputs get labels here, then are wrapped so the finalizer remains the only exit to the trainer.
        staged = _label_mlx_vlm_inputs(inputs, ignore_token_ids)
    return (staged, False) if return_prompt_completion else staged


def _label_mlx_vlm_inputs(inputs, ignore_token_ids):
    batch = _to_mx_vlm_batch(inputs)
    batch["labels"] = _apply_vlm_label_masks(
        batch, ignore_token_ids=ignore_token_ids,
    )
    return _HostStagedVLMBatch(
        None, None, host_valued=False,
        ignore_token_ids=ignore_token_ids, prefinalized=batch,
    )


def _apply_response_mask_to_vlm_batch(batch_dict, mask_fn, ignore_token_ids=None):
    # Mask on raw ids: int32 narrowing can wrap wide invalid ids to -100.
    raw_input_ids = batch_dict.pop(_RAW_INPUT_IDS_FOR_LABELS, None)
    input_ids = raw_input_ids if raw_input_ids is not None else batch_dict["input_ids"]
    ids_list = input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids
    mask_batch = {"input_ids": ids_list}
    existing_labels = batch_dict.get("labels")
    if existing_labels is not None:
        labels_list = (
            existing_labels.tolist()
            if hasattr(existing_labels, "tolist") else existing_labels
        )
        mask_batch["labels"] = _normalize_numpy_cce_labels(labels_list)
    result = mask_fn(mask_batch)
    labels_list = result["labels"]
    if hasattr(labels_list, "tolist"):
        labels_list = labels_list.tolist()
    # Widen unsigned label dtypes so mx.where with -100 does not crash and wide invalid ids stay sentinels.
    labels_np = _normalize_numpy_cce_labels(labels_list)
    labels_array = _normalize_cce_label_dtype(mx.array(labels_np))
    batch_dict["labels"] = _apply_vlm_label_masks(
        batch_dict,
        labels=labels_array,
        ignore_token_ids=ignore_token_ids,
    )
    return batch_dict


def _vlm_trainable_label_rows(batch_dict):
    if isinstance(batch_dict, _HostStagedVLMBatch):
        if batch_dict.prefinalized is not None:
            return _vlm_trainable_label_rows(batch_dict.prefinalized)
        mask = batch_dict.label_mask
        if mask is None:
            return None
        mask_np = mask if mask.ndim > 1 else mask.reshape(1, -1)
        return [bool(np.any(~row[1:])) for row in mask_np]
    labels = batch_dict.get("labels")
    if labels is None:
        return None
    labels_np = np.asarray(labels.tolist() if hasattr(labels, "tolist") else labels)
    if labels_np.ndim == 1:
        labels_np = labels_np.reshape(1, -1)
    # Loss supervises labels[:, 1:] (causal shift), so the first column never trains.
    return [bool(np.any(row[1:] != -100)) for row in labels_np]


def _build_response_masked_vlm_batch(
    items,
    processor,
    config,
    max_seq_length,
    image_size,
    response_mask_fn=None,
    formatting_func=None,
    ignore_token_ids=None,
    completion_only_loss=None,
    return_prompt_completion=False,
    yield_host_staged=False,
    reject_mlx_valued=False,
    target_width=None,
    width_policy=None,
    collated=None,
):
    """target_width pads after expansion and masking so tails stay inert."""
    staged, is_prompt_completion = collated or _collate_vlm_batch(
        items, processor, max_seq_length, image_size,
        reject_mlx_valued=reject_mlx_valued,
        formatting_func=formatting_func,
        ignore_token_ids=ignore_token_ids,
        completion_only_loss=completion_only_loss,
        return_prompt_completion=True,
        image_context_limit=_vlm_image_context_limit(config),
    )
    staged.config = config
    # Unplanned batches stay single-pass so a broken batch raises before the response-mask callback.
    widening = target_width is not None or (
        width_policy is not None and getattr(width_policy, "armed", True)
    )
    phase = "content" if widening else None

    def _seal(batch_dict):
        """Pad to the chosen endpoint before recording positions."""
        target = target_width
        if target is None and widening and width_policy is not None:
            target = _resolve_stream_vlm_target(
                batch_dict, config, processor, width_policy,
            )
        if target is None:
            return _prepare_vlm_batch_for_compile(
                batch_dict, config, phase="positions",
            ) if widening else batch_dict
        tokenizer = getattr(processor, "tokenizer", processor)
        batch_dict = _finalize_vlm_batch_width(
            batch_dict, target,
            getattr(tokenizer, "pad_token_id", None),
            disposable_keys=_vlm_pipeline_disposable_keys(config),
        )
        return _prepare_vlm_batch_for_compile(
            batch_dict, config, phase="positions",
        )

    if response_mask_fn is not None:
        # Image-token expansion shifts positions, so response masking needs converted tensors and cannot be staged.
        if yield_host_staged:
            raise ValueError(
                "Unsloth MLX VLM: train_on_responses_only streams are not "
                "covered by the prefetch producer yet; use "
                "streaming_prefetch_batches=0 for response-masked VLM "
                "streams."
            )
        batch_dict = _finalize_vlm_batch(
            staged, keep_raw_carrier=True, phase=phase,
        )
        completion = batch_dict.get("labels") if is_prompt_completion else None
        batch_dict = _apply_response_mask_to_vlm_batch(
            batch_dict,
            response_mask_fn,
            ignore_token_ids=ignore_token_ids,
        )
        if completion is not None:
            # As in the vision collator both must keep a token. Unlike there, a row left with none keeps its completion.
            labels = mx.where(completion == -100, completion, batch_dict["labels"])
            batch_dict["labels"] = mx.where((labels != -100).any(axis=-1, keepdims=True), labels, completion)
        batch_dict = _seal(batch_dict)
        if return_prompt_completion:
            return batch_dict, is_prompt_completion
        return batch_dict
    if yield_host_staged:
        if target_width is not None:
            # Staging defers conversion, so there is no width to pad yet.
            raise ValueError(
                "Unsloth MLX VLM: a planned target_width cannot be applied to "
                "a host-staged batch; finalize on the consumer thread first."
            )
        if return_prompt_completion:
            return staged, is_prompt_completion
        return staged
    batch_dict = _seal(_finalize_vlm_batch(staged, phase=phase))
    if return_prompt_completion:
        return batch_dict, is_prompt_completion
    return batch_dict


def _filter_trainable_vlm_indices(
    dataset,
    indices,
    processor,
    config,
    max_seq_length,
    image_size,
    response_mask_fn,
    formatting_func=None,
    ignore_token_ids=None,
    completion_only_loss=None,
):
    """Filter VLM rows before batching, matching CUDA dataset.filter order."""
    kept_indices = []
    cache_rows = formatting_func is not None and not getattr(formatting_func, "_unsloth_read_per_slot", False)
    formatted_items = {} if cache_rows else None
    supervision = {}
    removed = 0
    # Formatted rows outlive later reads, so a reused decode buffer could rewrite them.
    media_pins = []
    library_code = _vlm_pipeline_is_library_code(processor, response_mask_fn, image_size)
    fit = _vlm_rows_at_training_size(image_size)
    for idx in indices:
        item = _format_vlm_row_gating_audio(
            dataset[idx], formatting_func, processor,
        )
        with _vlm_sizes_only(library_code):
            batch_dict, is_prompt_completion = _build_response_masked_vlm_batch(
                [item],
                processor,
                config,
                max_seq_length,
                image_size,
                response_mask_fn=response_mask_fn,
                formatting_func=None,
                ignore_token_ids=ignore_token_ids,
                completion_only_loss=completion_only_loss,
                return_prompt_completion=True,
            )
        valid_rows = _vlm_trainable_label_rows(batch_dict)
        # Removal uses the causal-shift predicate, the checker flag the full row; a 1-token row can pass only one.
        labels = batch_dict.get("labels")
        if labels is None:
            checker_good = True
        else:
            first_row = labels.tolist()[0]
            checker_good = any(int(x) != -100 for x in first_row)
        if formatted_items is not None:
            read, item = [item], None
            item = fit(read.pop)
        if is_prompt_completion:
            kept_indices.append(idx)
            supervision[idx] = checker_good
            if formatted_items is not None:
                formatted_items[idx] = _snapshot_formatted_vlm_row(
                    item, _pins=media_pins,
                )
            continue
        if valid_rows is not None and len(valid_rows) == 1 and not valid_rows[0]:
            removed += 1
            continue
        kept_indices.append(idx)
        supervision[idx] = checker_good
        if formatted_items is not None:
            formatted_items[idx] = _snapshot_formatted_vlm_row(
                item, _pins=media_pins,
            )
    _verify_vlm_media_pins(media_pins)
    return kept_indices, removed, formatted_items, supervision


# Depth 8 covers a chat row; the bound stops self-referential rows from recursing forever.
_VLM_ROW_SNAPSHOT_DEPTH = 8


def _vlm_pil_image_is_decoded(image):
    """Reads _im first: on Pillow 11+ .im raises before load, on older releases it is None until loaded."""
    for attribute in ("_im", "im"):
        try:
            return getattr(image, attribute) is not None
        except Exception:
            continue
    return True


def _vlm_media_bytes_digest(array):
    """CRC-32 over the whole buffer: sums and xors miss flips or rolls, and sparse samples miss mutations."""
    flat = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    return zlib.crc32(memoryview(flat))


def _vlm_media_fingerprint(payload):
    """Content probe for mutable media; None skips it, as for undecoded PIL images, which probing would decode."""
    try:
        if isinstance(payload, _LazyVLMImage):
            # A released handle re-opens its path, so file identity is the probe.
            return ("lazyfile", payload.path, _vlm_file_identity(payload.path))
        if isinstance(payload, np.ndarray):
            return ("ndarray", payload.shape, str(payload.dtype),
                    _vlm_media_bytes_digest(payload))
        if isinstance(payload, (bytes, bytearray)):
            return ("bytes", len(payload),
                    _vlm_media_bytes_digest(np.frombuffer(bytes(payload), dtype=np.uint8)))
        pil_image = sys.modules.get("PIL.Image")
        if pil_image is not None and isinstance(payload, pil_image.Image):
            if not _vlm_pil_image_is_decoded(payload):
                return None
            return ("image", payload.mode, payload.size,
                    _vlm_media_bytes_digest(np.asarray(payload)))
        torch_module = sys.modules.get("torch")
        if torch_module is not None and isinstance(payload, torch_module.Tensor):
            return ("tensor", tuple(payload.shape), str(payload.dtype),
                    _vlm_media_bytes_digest(payload.detach().cpu().numpy()))
        # mlx arrays support in-place __setitem__, so they can alias like numpy arrays.
        if isinstance(payload, _MX_ARRAY_TYPE):
            return ("mx", payload.shape, str(payload.dtype),
                    _vlm_media_bytes_digest(np.asarray(payload)))
    except Exception:
        # An unprobeable payload is simply not covered by the check.
        return None
    return None


def _verify_vlm_media_pins(pins, *, since_construction=False):
    for payload, taken in pins:
        if taken is None:
            continue
        if _vlm_media_fingerprint(payload) != taken:
            if isinstance(payload, _LazyVLMImage):
                _raise_vlm_lazy_file_changed(payload.path)
            if since_construction:
                raise ValueError(
                    "Unsloth MLX VLM: a dataset image changed between "
                    "trainer setup and the batch that uses it, so this batch "
                    "would train on pixels the sample no longer holds. "
                    "Batches are built on demand, so a payload mutated in "
                    "place after setup is still live here. Keep dataset "
                    "images immutable for the run, or hand the trainer a copy."
                )
            raise ValueError(
                "Unsloth MLX VLM: a dataset image changed after the row "
                "holding it was read, so stored rows no longer match their "
                "own samples. This happens when __getitem__ decodes into one "
                "reused buffer (or returns a view over one) instead of "
                "returning a fresh image per row. Return a copy from "
                "__getitem__, for example image.copy() or array.copy()."
            )


def _snapshot_formatted_vlm_row(item, _depth=0, _pins=None):
    """Protects stored rows from a mutating formatting_func; containers are rebuilt, media only referenced."""
    if _depth >= _VLM_ROW_SNAPSHOT_DEPTH:
        return item
    if isinstance(item, dict):
        snapshot = copy.copy(item)
        for key, value in item.items():
            snapshot[key] = _snapshot_formatted_vlm_row(value, _depth + 1, _pins)
        return snapshot
    if isinstance(item, list):
        return [
            _snapshot_formatted_vlm_row(value, _depth + 1, _pins) for value in item
        ]
    if type(item) is tuple:
        # Tuple elements can be mutable; tuple subclasses are left alone since their constructors differ.
        return tuple(
            _snapshot_formatted_vlm_row(value, _depth + 1, _pins) for value in item
        )
    if _pins is not None:
        fingerprint = _vlm_media_fingerprint(item)
        if fingerprint is not None:
            _pins.append((item, fingerprint))
    return item


class _FiniteVLMRow:
    """pins let materialize catch a payload mutated after construction, since the plan holds it unconverted."""

    __slots__ = ("item", "checker_good", "pins")

    def __init__(self, item, checker_good=True, pins=()):
        self.item = item
        self.checker_good = bool(checker_good)
        self.pins = pins


def _pinned_finite_vlm_row(item, checker_good=True, *, _all_pins=None, snapshot=True):
    pins = []
    stored = _snapshot_formatted_vlm_row(item, _pins=pins)
    if _all_pins is not None:
        _all_pins.extend(pins)
    return _FiniteVLMRow(
        stored if snapshot else item,
        checker_good,
        tuple(pins),
    )


def _same_decoded_vlm_picture(first, second):
    """Not Pillow's ==: it leaves out palette alpha and EXIF edits, and copies both pictures whole."""
    if (first.mode, first.size, first.info) != (second.mode, second.size, second.info):
        return False
    if getattr(first, "_exif", None) != getattr(second, "_exif", None):
        return False
    if any(first.getpalette(raw) != second.getpalette(raw) for raw in ("RGB", None)):
        return False
    width, height = first.size
    rows = max(1, (1 << 18) // max(1, width))
    boxes = ((0, top, width, min(height, top + rows)) for top in range(0, height, rows))
    return all(first.crop(box).tobytes() == second.crop(box).tobytes() for box in boxes)


def _same_vlm_value(first, second, _depth=0):
    """Exact equality of two reads of one row; anything unknown counts as different."""
    if first is second:
        return True
    kind = type(first)
    if kind is not type(second) or _depth >= _VLM_ROW_SNAPSHOT_DEPTH:
        return False
    if kind is dict:
        return list(first) == list(second) and all(
            _same_vlm_value(first[key], second[key], _depth + 1) for key in first
        )
    if kind in (list, tuple):
        return len(first) == len(second) and all(
            _same_vlm_value(a, b, _depth + 1) for a, b in zip(first, second)
        )
    if kind is float:
        return first.hex() == second.hex()
    if kind in (str, int, bool, bytes, bytearray):
        return first == second
    if kind is _LazyVLMImage:
        return first.path == second.path
    if kind is np.ndarray:
        return first.dtype == second.dtype and not first.dtype.hasobject and np.array_equal(first, second)
    pil_image = sys.modules.get("PIL.Image")
    if pil_image is not None and isinstance(first, pil_image.Image):
        return (
            _vlm_pil_image_is_decoded(first) and _vlm_pil_image_is_decoded(second)
            and _same_decoded_vlm_picture(first, second)
        )
    return False


def _shared_finite_vlm_row(kept, item, checker_good, all_pins):
    """kept (an earlier read of the row) if this read equals it, so epochs do not each hold the pictures."""
    pins = []
    row = _pinned_finite_vlm_row(item, checker_good, _all_pins=pins)
    if kept is not None:
        try:
            if [taken for _, taken in kept.pins] == [taken for _, taken in pins] and _same_vlm_value(
                kept.item, row.item
            ):
                return kept
        except Exception:
            pass
    all_pins.extend(pins)
    return row


# Descriptors are captured at import so later mx.array patches cannot forge shape or dtype.
_MX_ARRAY_TYPE = mx.array
_MX_ARRAY_SHAPE = getattr(mx.array, "shape", None)
_MX_ARRAY_DTYPE = getattr(mx.array, "dtype", None)
_MX_DTYPE_TABLE = tuple(
    (dtype_obj, dtype_name)
    for dtype_name in (
        "bool_", "uint8", "uint16", "uint32", "uint64",
        "int8", "int16", "int32", "int64",
        "float16", "float32", "float64", "bfloat16", "complex64",
    )
    for dtype_obj in (getattr(mx, dtype_name, None),)
    if dtype_obj is not None
)
_MX_DTYPE_EQ = getattr(type(getattr(mx, "int32", None)), "__eq__", None)


def _vlm_family_dtype_name(dtype_value):
    """Dtype reads mint fresh wrappers, so compare with the __eq__ and singletons captured at import."""
    if _MX_DTYPE_EQ is None:
        return None
    for candidate, name in _MX_DTYPE_TABLE:
        try:
            if _MX_DTYPE_EQ(dtype_value, candidate) is True:
                return name
        except Exception:
            return None
    return None


def _validate_mx_array_captures():
    if _MX_ARRAY_SHAPE is None or _MX_ARRAY_DTYPE is None:
        return False
    try:
        probe = mx.zeros((3, 7), dtype=mx.int16)
        return (
            tuple(_MX_ARRAY_SHAPE.__get__(probe, _MX_ARRAY_TYPE)) == (3, 7)
            and _vlm_family_dtype_name(
                _MX_ARRAY_DTYPE.__get__(probe, _MX_ARRAY_TYPE)
            ) == "int16"
        )
    except Exception:
        return False


_MX_ARRAY_CAPTURES_VALID = _validate_mx_array_captures()


# The first-read tag wins; types are held weakly so per-batch types can be reclaimed.
_VLM_TYPE_TAG_CACHE = {}


def _vlm_family_type_tag(node_type):
    """A type whose introspection varies keeps its first tag for its lifetime."""
    entry = _VLM_TYPE_TAG_CACHE.get(id(node_type))
    if entry is not None and entry[0]() is node_type:
        return entry[1]
    try:
        tag = f"{node_type.__module__}.{node_type.__qualname__}"
    except Exception:
        tag = "unidentifiable.type"
    if len(_VLM_TYPE_TAG_CACHE) >= 256:
        for key in [
            key
            for key, (type_ref, _tag) in _VLM_TYPE_TAG_CACHE.items()
            if type_ref() is None
        ]:
            del _VLM_TYPE_TAG_CACHE[key]
    try:
        _VLM_TYPE_TAG_CACHE[id(node_type)] = (weakref.ref(node_type), tag)
    except TypeError:
        pass
    return tag


def _vlm_family_encode_key(key):
    """Encodes exact built-in keys at least as finely as mx.compile's __hash__; others get unstable_key, unplannable."""
    key_type = type(key)
    if key_type is bool or key_type is int:
        return ("int", int(key))
    if key_type is float:
        if key != key:
            return ("unstable_key", "float-nan")
        return ("float", struct.pack("<d", key).hex())
    if key_type is str:
        return ("str", key)
    if key_type is bytes:
        return ("bytes", key)
    if key is None:
        return ("none",)
    if key_type is tuple:
        return ("seq",) + tuple(_vlm_family_encode_key(item) for item in key)
    return ("unstable_key", _vlm_family_type_tag(key_type))



def _audio_fixed_budget(processor, config=None):
    """None when a per-token duration exists: audio_soft_tokens_per_image is then only an upper bound (Gemma 4)."""
    if getattr(processor, "audio_ms_per_token", None):
        return None
    for source in (config, getattr(processor, "config", None)):
        value = _config_get(source, "audio_soft_tokens_per_image", None)
        if value:
            return int(value)
    length = getattr(processor, "audio_seq_length", None)
    if length:
        return int(length)
    return None


_AUDIO_TOWER_ATTRS = (
    "audio_tower", "embed_audio", "audio_encoder", "audio_projection",
    "audio_projection_layer", "sound_encoder", "sound_projection",
)
_AUDIO_OUTPUT_ATTRS = ("talker", "code2wav")


_AUDIO_MERGE_SENTINEL = "_unsloth_audio_merge_patched"
_AUDIO_MERGE_HOLDERS = "_unsloth_audio_merge_holders"
_AUDIO_MERGE_ORIGINAL = "_unsloth_audio_merge_original"
# The hold count update is not atomic under the GIL; two trainers could both install a wrapper.
_AUDIO_MERGE_LOCK = threading.Lock()

# In these families padding shifts the next row's audio merge; Gemma 3n and Phi-4 must not get this patch.
_AUDIO_MERGE_PATCH_FAMILIES = frozenset({"gemma4"})


def audio_merge_patch_needed(config):
    """Case-insensitive because mlx-vlm lowercases model_type when selecting the module."""
    model_type = _config_get(config, "model_type")
    return str(model_type).lower() in _AUDIO_MERGE_PATCH_FAMILIES


def _compact_audio_features(embeddings, padding_mask, placeholders_per_row):
    """Drops padded frames (True in padding_mask), which the upstream placeholder walk would consume."""
    selected = []
    counts = []
    for index in range(embeddings.shape[0]):
        keep = ~np.asarray(padding_mask[index]).astype(bool)
        counts.append(int(keep.sum()))
        if counts[-1]:
            selected.append(embeddings[index][mx.array(np.nonzero(keep)[0])])

    clip = 0
    for row, wanted in enumerate(int(n) for n in placeholders_per_row):
        filled = 0
        while filled < wanted and clip < len(counts):
            filled += counts[clip]
            clip += 1
        if filled != wanted:
            raise ValueError(
                f"Unsloth MLX: row {row} has {wanted} audio placeholder(s) but "
                f"its clips produced {filled} valid audio position(s). Audio "
                f"and text cannot be paired for this row."
            )
    if clip != len(counts):
        raise ValueError(
            f"Unsloth MLX: this batch carries {len(counts)} audio clip(s) but "
            f"only {clip} could be matched to placeholder runs."
        )
    if not selected:
        return embeddings[:0].reshape(0, embeddings.shape[-1])
    return mx.concatenate(selected, axis=0)


def install_audio_merge_patch(model, audio_token_id):
    """Patches the instance, not the class; True means a hold that must be released exactly once."""
    # Capture, install and record under one lock, or an installer mid-restore captures the outgoing wrapper.
    with _AUDIO_MERGE_LOCK:
        holders = getattr(model, _AUDIO_MERGE_HOLDERS, 0)
        if holders:
            # Another run holds it: take a hold so it outlives whoever finishes first.
            setattr(model, _AUDIO_MERGE_HOLDERS, holders + 1)
            return True
        original = model.get_input_embeddings
        had_instance_attr = "get_input_embeddings" in vars(model)
        audio_keys = ("input_features", "input_features_mask",
                      "audio_features", "audio_mask")

        def patched(input_ids=None, pixel_values=None, **kwargs):
            features = kwargs.get("input_features", kwargs.get("audio_features"))
            valid = kwargs.get("input_features_mask")
            if features is None or valid is None:
                return original(input_ids=input_ids, pixel_values=pixel_values, **kwargs)
            # Model builds text and vision embeddings; audio is merged here.
            rest = {k: v for k, v in kwargs.items() if k not in audio_keys}
            result = original(input_ids=input_ids, pixel_values=pixel_values, **rest)
            embeds = getattr(result, "inputs_embeds", result)
            encoded, padding = model.audio_tower(features, ~valid)
            audio_embeds = model.embed_audio(encoded)
            placeholders = np.asarray(input_ids == audio_token_id).sum(axis=1)
            source = _compact_audio_features(audio_embeds, padding, placeholders)
            # Without this cast the merge widens the whole LM input to float32.
            source = source.astype(embeds.dtype)
            mask = mx.broadcast_to(
                mx.expand_dims(input_ids == audio_token_id, -1), embeds.shape,
            )
            merged = _masked_scatter_rowwise(embeds, mask, source)
            if hasattr(result, "inputs_embeds"):
                result.inputs_embeds = merged
                return result
            return merged

        model.get_input_embeddings = patched
        setattr(model, _AUDIO_MERGE_SENTINEL, True)
        setattr(model, _AUDIO_MERGE_HOLDERS, 1)
        # Record a prior instance-level wrapper so removal restores it, not deletes it.
        setattr(model, _AUDIO_MERGE_ORIGINAL, original if had_instance_attr else None)
        return True


def remove_audio_merge_patch(model):
    with _AUDIO_MERGE_LOCK:
        holders = getattr(model, _AUDIO_MERGE_HOLDERS, 0)
        if holders <= 0:
            return False
        if holders > 1:
            setattr(model, _AUDIO_MERGE_HOLDERS, holders - 1)
            return False
        # Restore inside the lock together with the count drop.
        previous = getattr(model, _AUDIO_MERGE_ORIGINAL, None)
        if previous is not None:
            model.get_input_embeddings = previous
        else:
            try:
                del model.get_input_embeddings
            except AttributeError:
                pass
        setattr(model, _AUDIO_MERGE_SENTINEL, False)
        setattr(model, _AUDIO_MERGE_ORIGINAL, None)
        setattr(model, _AUDIO_MERGE_HOLDERS, 0)
        return True


def _masked_scatter_rowwise(embeds, mask, source):
    flat_mask = mask.flatten().astype(mx.int32)
    indices = mx.cumsum(flat_mask) - 1
    flat_source = source.flatten()
    aligned = flat_source[mx.clip(indices, 0, flat_source.size - 1)]
    return mx.where(flat_mask, aligned, embeds.flatten()).reshape(embeds.shape)


def freeze_audio_modules(model):
    """Audio modules are inference-only here: the merge assumes output is a fixed function of the clip."""
    frozen = []
    seen = set()
    for attr in _AUDIO_TOWER_ATTRS + _AUDIO_OUTPUT_ATTRS:
        for owner in (
            model,
            getattr(model, "language_model", None),
            getattr(model, "thinker", None),
        ):
            module = getattr(owner, attr, None) if owner is not None else None
            if module is None or not hasattr(module, "freeze"):
                continue
            # Freeze every owner: a distinct thinker.audio_tower beside a top-level one would stay trainable.
            if id(module) in seen:
                continue
            seen.add(id(module))
            module.freeze(recurse=True)
            frozen.append(attr)
    return frozen


def _vlm_batch_carries_audio(batch):
    """Audio features have no padable axis, so batches carrying them cannot be planned for compiled signatures."""
    if not isinstance(batch, Mapping):
        return False
    for key in _AUDIO_FEATURE_PAYLOAD_KEYS:
        value = batch.get(key)
        if value is None:
            continue
        # MiniCPM-o returns audio_features shaped (0, 80, 0) for text-only batches; empty means no audio.
        shape = getattr(value, "shape", None)
        if shape is not None:
            if all(int(dim) for dim in shape):
                return True
            continue
        if not hasattr(value, "__len__") or len(value):
            return True
    return False


def _vlm_batch_family(batch, symbolic_axes=None):
    """Compile-key family mirroring mx.compile's pytree walk; symbolic_axes maps leaf paths to the sequence axis."""
    def encode(node, path):
        # Use the raw runtime type, as mx.compile's PyDict_Check and PyList_Check do; __class__ can lie.
        node_type = type(node)
        if issubclass(node_type, dict):
            return ("dict",) + tuple(
                (_vlm_family_encode_key(key), encode(value, path + (key,)))
                for key, value in dict.items(node)
            )
        if issubclass(node_type, Mapping):
            tag = _vlm_family_type_tag(node_type)
            try:
                entries = tuple(
                    (_vlm_family_encode_key(key), encode(value, path + (key,)))
                    for key, value in node.items()
                )
            except Exception:
                # mx.compile rejects non-dict mappings unread, so a raising items() must not break surveying.
                return ("mapping", tag, "unreadable")
            return ("mapping", tag) + entries
        if issubclass(node_type, (list, tuple)):
            # A tuple subclass can override iteration, so mx.compile's walk and ours could see different items.
            if issubclass(node_type, tuple) and node_type is not tuple:
                return ("unstable_const", _vlm_family_type_tag(node_type))
            # mlx >= 0.33 traces [x] and (x,) separately (ml-explore/mlx#5113).
            is_list = issubclass(node_type, list)
            walk = list.__iter__(node) if is_list else tuple.__iter__(node)
            return ("list" if is_list else "tuple",) + tuple(
                encode(item, path + (position,))
                for position, item in enumerate(walk)
            )
        if node_type is _MX_ARRAY_TYPE:
            # Read metadata through validated import-time descriptors, so no patchable protocol participates.
            if not _MX_ARRAY_CAPTURES_VALID:
                return ("unstable_const", _vlm_family_type_tag(node_type))
            shape = _MX_ARRAY_SHAPE.__get__(node, node_type)
            dims = [operator.index(dim) for dim in shape]
            axis = None if symbolic_axes is None else symbolic_axes.get(path)
            if axis is not None:
                dims[operator.index(axis)] = "sequence"
            dtype_name = _vlm_family_dtype_name(
                _MX_ARRAY_DTYPE.__get__(node, node_type)
            )
            if dtype_name is None:
                return ("unstable_const", _vlm_family_type_tag(node_type))
            return ("array", tuple(dims), dtype_name)
        if node_type is bool or node_type is int:
            # transforms.cpp casts constants to int64; anything outside is rejected.
            if not -(2 ** 63) <= node < 2 ** 63:
                return ("opaque", "builtins.int")
            return ("int", int(node))
        if node_type is float:
            return ("float", struct.pack("<d", node).hex())
        if node_type is str:
            return ("str", node)
        if node is None:
            return ("none",)
        if issubclass(node_type, (bool, int, float, str, _MX_ARRAY_TYPE)):
            return ("unstable_const", _vlm_family_type_tag(node_type))
        return ("opaque", _vlm_family_type_tag(node_type))

    return encode(batch, ())


def _vlm_family_is_plannable(family):
    """False for components that can split a family across compile keys or that the compile walk rejects."""
    if not isinstance(family, tuple) or not family:
        return True
    if family[0] in ("unstable_key", "unstable_const", "mapping", "opaque"):
        return False
    return all(
        _vlm_family_is_plannable(item)
        for item in family
        if isinstance(item, tuple)
    )


def _vlm_family_divergence(expected, observed, path="batch"):
    if expected == observed:
        return None
    if (
        isinstance(expected, tuple)
        and isinstance(observed, tuple)
        and expected[:1] == observed[:1]
        and expected[:1] and expected[0] in ("dict", "list", "tuple")
    ):
        kind = expected[0]
        if len(expected) != len(observed):
            if kind == "dict":
                def _key_names(entries):
                    return {
                        repr(
                            key[1]
                            if key[:1] == ("str",) and len(key) == 2
                            else key
                        )
                        for key, _child in entries
                    }
                expected_keys = _key_names(expected[1:])
                observed_keys = _key_names(observed[1:])
                added = sorted(observed_keys - expected_keys)
                missing = sorted(expected_keys - observed_keys)
                if added or missing:
                    return (
                        f"{path}: runtime batch "
                        + " and ".join(
                            part for part in (
                                added and f"added keys {', '.join(added)}",
                                missing and f"lost keys {', '.join(missing)}",
                            ) if part
                        )
                    )
            return (
                f"{path}: {kind} entry count {len(expected) - 1} in the "
                f"surveyed family vs {len(observed) - 1} at runtime"
            )
        for position, (exp, obs) in enumerate(zip(expected[1:], observed[1:])):
            if kind == "dict":
                (exp_key, exp_child), (obs_key, obs_child) = exp, obs
                if exp_key != obs_key:
                    return (
                        f"{path}: key {position} is {exp_key!r} in the "
                        f"surveyed family vs {obs_key!r} at runtime"
                    )
                step = (
                    exp_key[1]
                    if exp_key[:1] == ("str",) and len(exp_key) == 2
                    else exp_key
                )
                deeper = _vlm_family_divergence(
                    exp_child, obs_child, f"{path}[{step!r}]",
                )
            else:
                deeper = _vlm_family_divergence(exp, obs, f"{path}[{position}]")
            if deeper is not None:
                return deeper
    return f"{path}: surveyed {expected!r} vs runtime {observed!r}"


# Keyed on kind: messages interpolate values, which would defeat the warnings registry.
_reported_unrewindable_keys = set()


def _warn_unrewindable_key(kind, message):
    """Never raises; avoids catch_warnings because MLX training runs these paths from more than one thread."""
    if kind in _reported_unrewindable_keys:
        return
    _reported_unrewindable_keys.add(kind)
    try:
        warnings.warn(message, RuntimeWarning, stacklevel = 3)
    except Exception:
        # A filter may promote the warning to an error, and stderr may be closed; neither may abort the run.
        try:
            print(message, file = sys.stderr)
        except Exception:
            pass


def _mlx_rng_array():
    try:
        return mx.random.state[0]
    except Exception:
        return None


def _mlx_rng_key(key=None):
    try:
        words = (mx.random.state[0] if key is None else key).tolist()
    except Exception:
        return None
    if len(words) != 2:
        _warn_unrewindable_key(
            "word-count",
            f"Unsloth: MLX now exposes a {len(words)}-word random key. Unsloth "
            "can only rewind the two-word form, so a run that falls back from "
            "mx.compile to eager will not have its RNG restored and may diverge "
            "from an eager run of the same seed."
        )
        return None
    return _as_uint32_pair(int(words[0]), int(words[1]))


def _as_uint32_pair(high, low):
    """Out-of-range words return None: wrapping (2**32, 0) would restore the wrong key (0, 0)."""
    converted = []
    for word in (high, low):
        if not -(2**31) <= word < 2**32:
            _warn_unrewindable_key(
                "word-range",
                f"Unsloth: MLX exposed a random key word of {word}, which is not "
                "a 32-bit word. Unsloth cannot rewind this key, so a run that "
                "falls back from mx.compile to eager will not have its RNG "
                "restored and may diverge from an eager run of the same seed."
            )
            return None
        converted.append(word & 0xFFFFFFFF)
    return (converted[0], converted[1])


def _restore_mlx_rng_key(words):
    """Reseeds because mlx 0.32.1 made mx.random.state refuse item assignment; unguarded so failures surface."""
    if words is None:
        return
    pair = _as_uint32_pair(int(words[0]), int(words[1]))
    if pair is None:
        return
    mx.random.seed((pair[0] << 32) | pair[1])


def _compile_state_snapshot(tree):
    """A trace that raises leaves placeholder arrays and added keys in the captured state, which eager eval rejects."""
    snapshot = []
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            snapshot.append((node, dict(node)))
            pending.extend(node.values())
        elif isinstance(node, list):
            snapshot.append((node, list(node)))
            pending.extend(node)
    return snapshot


def _restore_compile_state(snapshot):
    # The plain container methods: nn.Module overrides update() with a strict tree merge.
    for node, contents in snapshot:
        if isinstance(node, dict):
            dict.clear(node)
            dict.update(node, contents)
        else:
            list.__setitem__(node, slice(None), contents)


def recompute_in_backward(fn, captured):
    """Run a compiled step with mlx 0.33's MLX_COMPILE_RECOMPUTE pass, dropping the pass if it raises."""
    enabled = True

    def call(*args, **kwargs):
        nonlocal enabled
        # mlx reads the setting whenever a call (re)traces.
        if enabled:
            rng_before, captured_before = _mlx_rng_key(), _compile_state_snapshot(captured)
            try:
                with mx.config.scoped_update(MLX_COMPILE_RECOMPUTE=1):
                    return fn(*args, **kwargs)
            except IndexError as e:
                # mlx 0.33.0 fails on an output that is a stop_gradient of a recomputed value (ml-explore/mlx#5186).
                warnings.warn(f"Unsloth: MLX_COMPILE_RECOMPUTE failed ({e}); compiling without it.", RuntimeWarning)
                _restore_mlx_rng_key(rng_before)
                _restore_compile_state(captured_before)
                enabled = False
        return fn(*args, **kwargs)
    return call


def _preprocessing_rng_states(with_mlx=True):
    states = []
    torch_module = sys.modules.get("torch")
    for read in (
        random.getstate,
        lambda: pickle.dumps(np.random.get_state(legacy=False)),
        lambda: None if torch_module is None else torch_module.random.get_rng_state().numpy().tobytes(),
        lambda: (_mlx_rng_key() or object()) if with_mlx else None,
    ):
        try:
            states.append(read())
        except Exception:
            states.append(object())
    return states


_VLM_LIBRARY_PACKAGES = frozenset({"transformers", "mlx_vlm", "unsloth", "unsloth_zoo"})
_VLM_DECORATOR_PACKAGES = _VLM_LIBRARY_PACKAGES | {"torch", "functools", "contextlib", "dataclasses"}


def _vlm_pipeline_is_library_code(processor, *hooks):
    def root(module):
        return str(module).partition(".")[0]

    pending = [processor, *hooks] + [
        getattr(processor, name, None)
        for name in ("tokenizer", "image_processor", "video_processor", "feature_extractor")
    ]
    seen = {}
    while pending:
        value = pending.pop()
        if value is None or isinstance(value, (type, int, str, tuple, list)) or id(value) in seen:
            continue
        seen[id(value)] = value
        if isinstance(value, partial):
            pending += [value.func, *filter(callable, (*value.args, *value.keywords.values()))]
        elif isinstance(value, types.MethodType):
            pending += [value.__func__, value.__self__]
        elif isinstance(value, (types.FunctionType, functools._lru_cache_wrapper)):
            # functools.wraps copies __module__, so ask where the function was really defined.
            if isinstance(value, types.FunctionType) and (
                root(value.__globals__.get("__name__")) not in _VLM_DECORATOR_PACKAGES
            ):
                return False
            pending.append(getattr(value, "__wrapped__", None))
        elif root(type(value).__module__) not in _VLM_LIBRARY_PACKAGES:
            return False
        else:
            pending += filter(callable, getattr(value, "__dict__", {}).values())
            for klass in type(value).__mro__[:-1]:
                for member in vars(klass).values():
                    member = member.fget if isinstance(member, property) else getattr(member, "__func__", member)
                    if callable(member):
                        pending.append(member)
    return True


def _preprocessing_rng_snapshot(with_mlx=True):
    states = []
    try:
        states.append((random.setstate, random.getstate()))
    except Exception:
        pass
    try:
        states.append((np.random.set_state, np.random.get_state()))
    except Exception:
        pass
    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        try:
            states.append((
                torch_module.random.set_rng_state,
                torch_module.random.get_rng_state(),
            ))
        except Exception:
            pass
    return states, _mlx_rng_key() if with_mlx else None


def _restore_preprocessing_rng(taken):
    states, mlx_key = taken
    for restore, snapshot in states:
        try:
            restore(snapshot)
        except Exception:
            pass
    _restore_mlx_rng_key(mlx_key)


@contextlib.contextmanager
def _preserved_preprocessing_rng(with_mlx=True):
    taken = _preprocessing_rng_snapshot(with_mlx)
    try:
        yield
    finally:
        _restore_preprocessing_rng(taken)


def _vlm_file_identity(path):
    """File identity; a change exposes a rewritten shared path that would give every row the last sample's pixels."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return (status.st_dev, status.st_ino, status.st_mtime_ns, status.st_size)


def _raise_vlm_lazy_file_changed(path):
    raise ValueError(
        "Unsloth MLX VLM: the file backing a dataset image changed after the "
        f"row holding it was read ({path}), so stored rows no longer match "
        "their own samples. This happens when __getitem__ writes every sample "
        "to one shared path and returns Image.open(path). Write one file per "
        "sample, or return a decoded copy from __getitem__, for example "
        "Image.open(path).copy()."
    )


class _LazyVLMImage:
    """Stand-in for a file-backed PIL image, since PIL.Image.open pins one descriptor per row until decoded."""

    __slots__ = ("path", "identity")

    def __init__(self, path):
        self.path = path
        self.identity = _vlm_file_identity(path)

    def open(self):
        # The file can be rewritten between planning and materializing this row.
        if _vlm_file_identity(self.path) != self.identity:
            _raise_vlm_lazy_file_changed(self.path)
        from PIL import Image as _PIL_Image

        return _PIL_Image.open(self.path)


def _vlm_releasable_image_path(value):
    """Caller-owned streams cannot be reopened, and seeked images would reopen at frame zero, so both give None."""
    if not getattr(value, "_exclusive_fp", False):
        return None
    if getattr(value, "fp", None) is None:
        return None
    if getattr(value, "_im", None) is not None:
        return None
    filename = getattr(value, "filename", None)
    if not isinstance(filename, str) or not filename:
        return None
    tell = getattr(value, "tell", None)
    if callable(tell):
        try:
            if tell() != 0:
                return None
        except Exception:
            return None
    try:
        # An absolute path survives a later chdir; checking it here fails at build time, not mid-epoch.
        path = os.path.abspath(filename)
        if not os.path.isfile(path):
            return None
    except Exception:
        return None
    return path


def _map_vlm_row(item, change, _depth=0):
    if _depth >= _VLM_ROW_SNAPSHOT_DEPTH:
        return item
    changed = change(item)
    if changed is not item:
        return changed
    if isinstance(item, dict):
        mapped = None
        for key, value in item.items():
            new_value = _map_vlm_row(value, change, _depth + 1)
            if new_value is not value:
                if mapped is None:
                    mapped = copy.copy(item)
                mapped[key] = new_value
        return item if mapped is None else mapped
    if isinstance(item, (list, tuple)):
        walked = [_map_vlm_row(value, change, _depth + 1) for value in item]
        if all(new is old for new, old in zip(walked, item)):
            return item
        if isinstance(item, list):
            return walked
        if type(item) is tuple:
            return tuple(walked)
        try:
            return type(item)(*walked)
        except TypeError:
            return tuple(walked)
    return item


def _release_vlm_row_image_handles(item):
    def release(value):
        path = _vlm_releasable_image_path(value)
        return value if path is None else _LazyVLMImage(path)

    return _map_vlm_row(item, release)


def _restore_vlm_row_image_handles(item):
    return _map_vlm_row(item, lambda value: value.open() if isinstance(value, _LazyVLMImage) else value)


def _vlm_rows_at_training_size(image_size):
    """fit(read) is the row that read() returns, with its pictures at training size where that gives the same batch."""
    from PIL import Image

    if _is_vlm_no_resize_image_size(image_size) or (
        callable(image_size) and getattr(image_size, "func", None) is not _shrink_to_processor_size
    ):
        return lambda read: read()
    worth = None

    def fitted(picture):
        # Pillow keeps 4 bytes per RGB pixel. fetch_image enlarges sides up to 3; Gemma 4 can shrink a picture twice.
        small = _resize_vlm_images([picture], image_size)[0]
        if (
            small.width * small.height * 3 < picture.width * picture.height * len(picture.getbands())
            and min(small.size) > 3
            and _resize_vlm_images([small], image_size)[0].size == small.size
        ):
            return small
        return picture

    def fit(read):
        nonlocal worth
        if worth is False:
            return read()
        kept, plain = {}, True

        def shrink(value):
            nonlocal plain
            if isinstance(value, dict):
                plain = plain and all(value.get(key) is None for key in _VLM_ORIGINAL_SIZE_KEYS)
            elif isinstance(value, (list, tuple)):
                # Only a list in an image column is resized picture by picture, a nested one or a tuple is not.
                plain = plain and (
                    any(value is column for column in columns) or not any(isinstance(v, Image.Image) for v in value))
            if not plain or not isinstance(value, Image.Image) or value.mode not in ("RGB", "RGBA", "L"):
                return value
            original, small = kept.get(id(value), (None, None))
            if original is None or original() is not value:
                try:
                    small = fitted(value)
                except Exception:
                    return value  # a broken picture is reported where the row is used
                if small is value:
                    return value
                kept[id(value)] = weakref.ref(value), small
            return small

        row = read()
        columns = [row[key] for key in ("images", "image") if isinstance(row.get(key), list)] if isinstance(row, dict) else []
        shrunk = _map_vlm_row(row, shrink)
        if not plain:
            return row
        row = columns = None
        # What the dataset still holds, as a list of pictures does, stays the row's picture: a copy would only add memory.
        held = {id(small): original() for original, small in kept.values()}
        if worth is None and held:
            worth = any(original is None for original in held.values())
        return _map_vlm_row(shrunk, lambda value: held.get(id(value)) or value)

    return fit


def _vlm_cce_indices(selected, tokens, small_capacity_limit):
    """Fixed-capacity (row, column) indices padded with -1, or None when the selection exceeds capacity."""
    capacity = tokens // 512 * 256
    if capacity <= 0 or len(selected) > capacity:
        return None
    if 256 < capacity <= small_capacity_limit and len(selected) <= 256:
        capacity = 256
    indices = np.full((capacity, 2), -1, dtype=np.int32)
    indices[:len(selected)] = selected
    return mx.array(indices)


def _compact_vlm_cce_batch(batch, small_capacity_limit=0):
    """Returns None when labels are not 2-D or supervised targets exceed the fixed CCE capacity."""
    labels = batch.get("labels")
    if labels is None or labels.ndim != 2:
        return None
    selected = np.argwhere(np.asarray(labels)[:, 1:] != -100)
    indices = _vlm_cce_indices(selected, labels.shape[0] * (labels.shape[1] - 1), small_capacity_limit)
    return None if indices is None else {**batch, "_unsloth_cce_indices": indices}


def _real_token_count(batch):
    # A helper, so the survey keeps no reference to a batch's mask while it builds the next batch.
    mask = batch.get("attention_mask")
    return None if mask is None else int(np.asarray(mask).astype(bool).sum())


def _padding_free_vlm_batch(batch, capacity, compact, small_capacity_limit=0):
    """Slots hold real tokens in row order, then a dummy tail of pad slots; None if left-padded or over capacity."""
    ids, mask = batch.get("input_ids"), batch.get("attention_mask")
    if ids is None or mask is None or ids.ndim != 2:
        return None
    num_rows, width = ids.shape
    real = np.asarray(mask).astype(bool)
    lengths = real.sum(axis=-1)
    total = int(lengths.sum())
    if real.shape != (num_rows, width) or total > capacity or (real != (np.arange(width) < lengths[:, None])).any():
        return None
    slots = np.concatenate([np.flatnonzero(real), np.flatnonzero(~real)[:capacity - total]]).astype(np.int32)
    flat = {**batch, "_unsloth_padding_free_slots": mx.array(slots)}
    labels = batch.get("labels")
    if compact and labels is not None and labels.ndim == 2:
        targets = np.full((num_rows, width), -100, dtype=np.int64)
        targets[:, :-1] = np.asarray(labels)[:, 1:]
        selected = np.flatnonzero(targets.reshape(-1)[slots] != -100)
        indices = _vlm_cce_indices(
            np.stack([np.zeros_like(selected), selected], axis=1), capacity, small_capacity_limit)
        if indices is not None:
            flat["_unsloth_cce_indices"] = indices
    return flat


class FiniteVLMBatchPlan(_FiniteVisitMixin):
    """Visits are identity-only: VLM epochs replay the stored schedule. The cache keeps only the latest batch."""

    __slots__ = (
        "_rows",
        "_schedule",
        "_empty_masks",
        "_processor",
        "_config",
        "max_seq_length",
        "_image_size",
        "_response_mask_fn",
        "_ignore_token_ids",
        "_completion_only_loss",
        "_visit_policy",
        "_visit_seed",
        "_visit_epoch_cache",
        "_mru",
        "_descriptors",
        "_survey_drew_nothing",
        "_audio_flags",
        "_widths",
        "_padable",
        "_forbidden",
        "_shape_plan",
        "_planned_widths",
        "_cycle_length",
        "_cce_compaction",
        "_cce_dense_batches",
        "_cce_small_capacity_limit",
        "_real_tokens",
        "_padding_free_capacities",
        "_padding_free_dense",
        "_ahead",
    )

    def __init__(
        self,
        rows,
        schedule,
        empty_masks,
        *,
        processor,
        config,
        max_seq_length,
        image_size,
        response_mask_fn=None,
        ignore_token_ids=None,
        completion_only_loss=None,
        cycle_length=None,
    ):
        self._rows = tuple(rows)
        self._schedule = tuple(tuple(int(i) for i in batch) for batch in schedule)
        self._empty_masks = (
            None if empty_masks is None else tuple(
                None if mask is None else tuple(bool(x) for x in mask)
                for mask in empty_masks
            )
        )
        self._processor = processor
        self._config = config
        # None means no cap to the VLM builder.
        self.max_seq_length = (
            None if max_seq_length is None else int(max_seq_length)
        )
        self._image_size = image_size
        self._response_mask_fn = response_mask_fn
        self._ignore_token_ids = ignore_token_ids
        self._completion_only_loss = completion_only_loss
        self._cycle_length = (
            None if cycle_length is None else max(1, int(cycle_length))
        )
        self._visit_policy = "identity"
        self._visit_seed = None
        self._visit_epoch_cache = None
        self._mru = None
        self._descriptors = None
        self._survey_drew_nothing = False
        self._ahead = None
        self._audio_flags = None
        self._widths = None
        self._padable = None
        self._forbidden = None
        self._shape_plan = None
        self._planned_widths = None
        self._cce_compaction = False
        self._cce_dense_batches = set()
        self._cce_small_capacity_limit = 0
        self._real_tokens = None
        self._padding_free_capacities = {}
        self._padding_free_dense = set()
        if self._empty_masks is not None and (
            len(self._empty_masks) != len(self._schedule)
        ):
            raise ValueError(
                "empty_masks must contain one entry per scheduled batch"
            )
        for batch in self._schedule:
            for row_index in batch:
                if not 0 <= row_index < len(self._rows):
                    raise ValueError(
                        "schedule references a row outside the stored rows"
                    )

    @property
    def rows(self):
        return self._rows

    @property
    def schedule(self):
        return self._schedule

    def __len__(self):
        return len(self._schedule)

    @property
    def cycle_length(self):
        """Micro-batches in one dataset pass."""
        return self._cycle_length

    def _items(self, index):
        # Rows are still the caller's objects, so verify media again before payloads reach the processor.
        for i in self._schedule[index]:
            _verify_vlm_media_pins(self._rows[i].pins, since_construction=True)
        return [_restore_vlm_row_image_handles(self._rows[i].item) for i in self._schedule[index]]

    def _build_batch(self, index, target_width=None):
        if self._ahead is not None:
            return self._build_items(index, None, target_width, self._ahead.take(index))
        return self._build_items(index, self._items(index), target_width)

    def _collate(self, index, on_thread=False):
        return _collate_vlm_batch(
            self._items(index), self._processor, self.max_seq_length, self._image_size,
            reject_mlx_valued=on_thread,
            ignore_token_ids=self._ignore_token_ids,
            completion_only_loss=self._completion_only_loss,
            return_prompt_completion=True,
            image_context_limit=_vlm_image_context_limit(self._config),
        )

    def _build_items(self, index, batch_items, target_width=None, collated=None):
        batch_dict = _build_response_masked_vlm_batch(
            batch_items,
            self._processor,
            self._config,
            self.max_seq_length,
            self._image_size,
            response_mask_fn=self._response_mask_fn,
            formatting_func=None,
            ignore_token_ids=self._ignore_token_ids,
            completion_only_loss=self._completion_only_loss,
            target_width=target_width,
            collated=collated,
        )
        empty = (
            self._empty_masks[index] if self._empty_masks is not None else None
        )
        if empty is not None and any(empty):
            batch_dict = _mask_empty_vlm_padding_rows(
                batch_dict, list(empty), processor=self._processor,
            )
        return batch_dict

    def set_shape_plan(self, shape_plan, planned_widths):
        """planned_widths has one event width per scheduled batch, raw for declined batches."""
        if getattr(shape_plan.report, "action", None) not in ("exact", "bucket"):
            raise ValueError("only exact or bucket shape plans can be installed")
        planned_widths = tuple(
            operator.index(width) for width in planned_widths
        )
        if len(planned_widths) != len(self._schedule):
            raise ValueError(
                "planned_widths must contain one entry per scheduled batch"
            )
        self._shape_plan = shape_plan
        self._planned_widths = planned_widths
        self._mru = None

    def configure_cce_compaction(self, enabled=True, *, max_variants=None, small_capacity_limit=0):
        self._cce_compaction = bool(enabled)
        self._cce_dense_batches.clear()
        self._cce_small_capacity_limit = small_capacity_limit if enabled else 0
        plan = self._shape_plan
        if plan is None:
            return None
        raw = frozenset(key for key in plan.raw_catalog if not key[1].endswith((":cce", ":cce256")))
        planned = frozenset(key for key in plan.planned_catalog if not key[1].endswith((":cce", ":cce256")))
        max_variants = plan.report.cap if max_variants is None else max_variants
        self._cce_compaction &= 2 * len(planned) <= max_variants
        if not self._cce_compaction or 3 * len(planned) > max_variants:
            self._cce_small_capacity_limit = 0
        if self._cce_compaction:
            if self._cce_small_capacity_limit:
                small_raw = frozenset((scope, phase + ":cce256", family, width) for scope, phase, family, width in raw)
                small_planned = frozenset((scope, phase + ":cce256", family, width) for scope, phase, family, width in planned)
            else:
                small_raw = small_planned = frozenset()
            # Processor labels can require the dense fallback on later visits.
            raw |= frozenset((scope, phase + ":cce", family, width) for scope, phase, family, width in raw)
            planned |= frozenset((scope, phase + ":cce", family, width) for scope, phase, family, width in planned)
            raw |= small_raw
            planned |= small_planned
        cap = max(plan.report.cap, len(planned))
        report = replace(plan.report, raw_signatures=len(raw), planned_signatures=len(planned),
                         cap=cap, effective_cap=cap)
        self._shape_plan = replace(plan, raw_catalog=raw, planned_catalog=planned, report=report)
        return report

    def configure_padding_free(self, enabled=True, indices=None):
        """Fix one flat-token capacity per (family, width); returns (padding-free shapes, all shapes)."""
        self._padding_free_capacities = {}
        self._padding_free_dense.clear()
        if not enabled:
            return 0, 0
        self.ensure_descriptors()
        counts = {}
        for index in range(len(self._schedule)) if indices is None else indices:
            batch_rows, family, tokens = self._schedule[index], self.batch_family(index), self._real_tokens[index]
            widths = {self._widths[index]}
            if self._shape_plan is not None:
                widths.add(self._shape_plan.endpoint_for(family, self._planned_widths[index]))
            for width in widths:
                if tokens is not None and width is not None:
                    counts[family, width] = (max(counts.get((family, width), (0,))[0], tokens), len(batch_rows))
        for (family, width), (tokens, num_rows) in counts.items():
            capacity = _padding_free_capacity(tokens, num_rows, width)
            if capacity is not None:
                self._padding_free_capacities[family, width] = capacity
        return len(self._padding_free_capacities), len(counts)

    def prepare_cce_batch(self, index, batch):
        ids = batch.get("input_ids")
        capacity = None
        if self._padding_free_capacities and index not in self._padding_free_dense and getattr(ids, "ndim", 0) == 2:
            capacity = self._padding_free_capacities.get((self.batch_family(index), ids.shape[1]))
        if capacity is not None:
            flat = _padding_free_vlm_batch(batch, capacity, self._cce_compaction, self._cce_small_capacity_limit)
            if flat is not None:
                return flat
            # Keep left-padded or regrown slots padded on later visits too.
            self._padding_free_dense.add(index)
        if not self._cce_compaction or index in self._cce_dense_batches:
            return batch
        compacted = _compact_vlm_cce_batch(batch, self._cce_small_capacity_limit)
        if compacted is None:
            # Keep dense slots off the fast path, including later stochastic rebuilds.
            self._cce_dense_batches.add(index)
            return batch
        return compacted

    def materialize(self, index, target_width=None, *, phase=None):
        """With a shape plan, phase selects the planned endpoint width and structural drift raises."""
        index = operator.index(index)
        check_drift = False
        if (
            target_width is None
            and phase is not None
            and self._shape_plan is not None
        ):
            family = self.batch_family(index)
            event_width = self._planned_widths[index]
            if not self._shape_plan.allows(family, event_width, phase):
                raise RuntimeError(
                    "Unsloth MLX: compiled VLM batch signature was not "
                    "admitted by the finite shape plan."
                )
            target_width = self._shape_plan.endpoint_for(family, event_width)
            check_drift = True
        cached = self._mru
        if cached is not None and cached[0] == (index, target_width):
            _key, cached_batch, drift_checked = cached
            # A batch cached by an explicit-width fetch has not passed the drift check.
            if check_drift and not drift_checked:
                self.check_family_drift(index, cached_batch)
                self._mru = (_key, cached_batch, True)
            return cached_batch
        # Drop the cached batch before building the next, or two image/text batches stay resident.
        self._mru = None
        cached = None
        batch_dict = self._build_batch(index, target_width=target_width)
        if check_drift:
            self.check_family_drift(index, batch_dict)
        self._mru = ((index, target_width), batch_dict, check_drift)
        return batch_dict

    def __getitem__(self, index):
        return self.materialize(index)

    def materialize_all(self):
        batches = [self.materialize(index) for index in range(len(self))]
        all_tensors = []
        for batch_dict in batches:
            for value in batch_dict.values():
                if isinstance(value, mx.array):
                    all_tensors.append(value)
        if all_tensors:
            mx.eval(all_tensors)
        return batches

    def supervision_counts(self, max_check=100):
        """Uses construction metadata only, so no rank-local processor work precedes a distributed reduction."""
        seen_bad = 0
        seen_good = 0
        checked = 0
        for batch_index, batch in enumerate(self._schedule):
            empty = (
                self._empty_masks[batch_index]
                if self._empty_masks is not None else None
            )
            for slot, row_index in enumerate(batch):
                padded = bool(empty[slot]) if empty is not None else False
                if padded or not self._rows[row_index].checker_good:
                    seen_bad += 1
                else:
                    seen_good += 1
                checked += 1
                if checked >= max_check:
                    return seen_bad, seen_good
        return seen_bad, seen_good

    def _is_library_code(self):
        return _vlm_pipeline_is_library_code(self._processor, self._response_mask_fn, self._image_size)

    def advance_preprocessing(self, visits):
        """Replays the processor over the first visits so a resumed run's RNG draws match the killed run."""
        visits = min(operator.index(visits), len(self._schedule))
        if visits <= 0:
            return
        if self._survey_drew_nothing and self._is_library_code():
            return
        self._mru = None
        for visit in range(visits):
            batch = self._build_batch(self.batch_index_for_visit(visit))
            del batch
        self._mru = None

    def ensure_descriptors(self):
        """Global preprocessing RNG is preserved, but processor-owned draw state advances by one survey."""
        if self._descriptors is not None:
            return self._descriptors
        self._mru = None
        families = []
        widths = []
        padable_flags = []
        forbidden_sets = []
        audio_flags = []
        real_tokens = []
        with _preserved_preprocessing_rng(), _vlm_sizes_only(self._is_library_code()):
            rng_before = _preprocessing_rng_states()
            drew_nothing = True
            for index in range(len(self._schedule)):
                batch = self._build_batch(index)
                # After every batch: a processor that seeds itself can end on the state it started from.
                drew_nothing = drew_nothing and _preprocessing_rng_states() == rng_before
                real_tokens.append(_real_token_count(batch))
                width, axes, padable, forbidden = _vlm_width_survey(
                    batch,
                    disposable_keys=_vlm_pipeline_disposable_keys(self._config),
                )
                # Symbolic families let padable batches that differ only in text width coincide.
                family = _vlm_batch_family(
                    batch, symbolic_axes=axes if padable else None,
                )
                carries_audio = _vlm_batch_carries_audio(batch)
                del batch
                audio_flags.append(carries_audio)
                families.append(family)
                widths.append(width)
                padable_flags.append(bool(padable))
                forbidden_sets.append(forbidden)
        self._descriptors = tuple(families)
        self._survey_drew_nothing = drew_nothing
        self._real_tokens = tuple(real_tokens)
        self._audio_flags = tuple(audio_flags)
        self._widths = tuple(widths)
        self._padable = tuple(padable_flags)
        self._forbidden = tuple(forbidden_sets)
        return self._descriptors

    @property
    def pad_token_id(self):
        """Without a pad id no batch can be widened."""
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        return getattr(tokenizer, "pad_token_id", None)

    def carries_audio_hint(self):
        """Builds one batch when no survey has run; callers that must materialize nothing should survey first."""
        if self._audio_flags is not None:
            return any(self._audio_flags)
        if not len(self._schedule):
            return False
        with _preserved_preprocessing_rng():
            batch = self._build_batch(0)
        try:
            return _vlm_batch_carries_audio(batch)
        finally:
            del batch

    def carries_audio_in(self, indices):
        """Limited to the named batches: a whole-plan answer would count dropped tail batches."""
        flags = self._audio_flags
        if flags is None:
            raise RuntimeError(
                "Unsloth MLX: VLM batch families have not been surveyed; "
                "call ensure_descriptors() first."
            )
        return any(flags[index] for index in indices if 0 <= index < len(flags))

    def carries_audio(self):
        if self._audio_flags is None:
            raise RuntimeError(
                "Unsloth MLX: VLM batch families have not been surveyed; "
                "call ensure_descriptors() first."
            )
        return any(self._audio_flags)

    def batch_family(self, index):
        if self._descriptors is None:
            raise RuntimeError(
                "Unsloth MLX: VLM batch families have not been surveyed; "
                "call ensure_descriptors() first."
            )
        return self._descriptors[operator.index(index)]

    def batch_width(self, index):
        """None when the batch exposes no 2-D input_ids."""
        if self._descriptors is None:
            raise RuntimeError(
                "Unsloth MLX: VLM batch widths have not been surveyed; "
                "call ensure_descriptors() first."
            )
        return self._widths[operator.index(index)]

    def planned_event_widths(self):
        """Padable widths skip untouched-array extents, even past the surveyed max width; declined batches stay raw."""
        if self._descriptors is None:
            raise RuntimeError(
                "Unsloth MLX: VLM batch widths have not been surveyed; "
                "call ensure_descriptors() first."
            )
        forbidden = set()
        padable_widths = []
        for index in range(len(self._schedule)):
            forbidden.update(self._forbidden[index])
            if self._padable[index]:
                padable_widths.append(self._widths[index])
        surveyed_max = max(padable_widths, default=0)
        widths = []
        for index in range(len(self._schedule)):
            raw_width = self._widths[index]
            if self._padable[index]:
                width = _finite_text_pad_width(
                    raw_width,
                    pad_to_multiple=32,
                    minimum_width=2,
                    max_seq_length=surveyed_max,
                )
                while width in forbidden:
                    width += 1
            else:
                width = raw_width
            widths.append(width)
        return tuple(widths)

    def check_family_drift(self, index, batch):
        """Value nondeterminism in equal-shaped arrays goes undetected by design."""
        index = operator.index(index)
        _width, axes, padable, _forbidden = _vlm_width_survey(
            batch,
            disposable_keys=_vlm_pipeline_disposable_keys(self._config),
        )
        divergence = _vlm_family_divergence(
            self.batch_family(index),
            _vlm_batch_family(batch, symbolic_axes=axes if padable else None),
        )
        if divergence is not None:
            raise RuntimeError(
                f"Unsloth MLX: VLM batch {index} drifted from its surveyed "
                f"compile family ({divergence}). The data pipeline must "
                f"produce structurally identical batches on every visit. The "
                f"shape survey already built every batch once through the "
                f"processor, with the process RNGs preserved around it, so a "
                f"processor drawing from a generator or counter it owns "
                f"privately arrives at training one survey further along its "
                f"own stream and drifts here; run that pipeline with compile "
                f"disabled."
            )



class VLMBatchAhead:
    MIN_SECONDS, MIN_SHARE = 0.005, 0.01
    SLOW_BATCHES = 3
    MAX_BYTES = 256 * 1024 ** 2

    def __init__(self, plan):
        self.plan = plan
        self.usable = (
            os.environ.get("UNSLOTH_BATCH_PREFETCH", "auto").strip().lower() not in ("0", "false", "off")
            and plan._is_library_code()
        )
        self.slow = self.used = 0
        self.seconds = 0.0
        self.ready = None
        plan._ahead = self if self.usable else None

    def _collate(self, index, on_thread=False):
        drawn = _preprocessing_rng_states(with_mlx=not on_thread)
        staged = self.plan._collate(index, on_thread)
        batch = staged[0]
        fields = batch.prefinalized or batch.inputs or {}
        if (
            batch.pc_opaque is not None
            or _preprocessing_rng_states(with_mlx=not on_thread) != drawn
            or sum(getattr(value, "nbytes", 0) for value in fields.values()) > self.MAX_BYTES
        ):
            self.usable = False
        return staged

    def take(self, index):
        ready, self.ready = self.ready, None
        if ready is not None and ready[0] == index:
            self.used += 1
            batch, is_prompt_completion = ready[1]
            if not batch.host_valued:
                batch = _label_mlx_vlm_inputs(batch.inputs, batch.ignore_token_ids)
            return batch, is_prompt_completion
        began = time.perf_counter()
        staged = self._collate(index) if self.usable else self.plan._collate(index)
        self.seconds += time.perf_counter() - began
        return staged

    def _run(self, index):
        try:
            with _preserved_preprocessing_rng(with_mlx=False):
                staged = self._collate(index, on_thread=True)
            if self.usable:
                self.ready = index, staged
        except BaseException:
            self.usable = False

    @contextlib.contextmanager
    def during_step(self, visit):
        if not self.usable:
            yield
            return
        thread = None
        if self.slow >= self.SLOW_BATCHES and visit is not None:
            index, built = self.plan.batch_index_for_visit(visit), self.plan._mru
            if built is None or built[0][0] != index:
                thread = threading.Thread(
                    target=contextvars.copy_context().run, args=(self._run, index),
                    name="unsloth-mlx-vision-batch", daemon=True,
                )
                thread.start()
        began = time.perf_counter()
        try:
            yield
        finally:
            if thread is not None:
                thread.join()
            else:
                worth = self.seconds >= max(self.MIN_SECONDS, self.MIN_SHARE * (time.perf_counter() - began))
                self.slow = min(self.slow + 1, self.SLOW_BATCHES) if worth or self.slow >= self.SLOW_BATCHES else 0
            self.seconds = 0.0


_VLM_EVAL_KEPT_BYTES = 256 * 1024 ** 2


def _vlm_eval_room():
    try:
        memory = int(mx.device_info(mx.gpu).get("memory_size") or 0) if mx.metal.is_available() else 0
    except Exception:
        memory = 0
    return max(_VLM_EVAL_KEPT_BYTES, memory // 50)


class VLMEvalBatchPlan(FiniteVLMBatchPlan):
    __slots__ = ("_read_row", "_kept", "_room", "_pictures", "_draws")

    def __init__(self, read_row, schedule, *args, **kwargs):
        super().__init__([None] * sum(map(len, schedule)), schedule, *args, **kwargs)
        self._read_row = read_row
        self._rows = list(self._rows)
        self._kept = {}
        self._room = _vlm_eval_room()
        self._pictures = {}
        self._draws = [((), None)]

    def _read(self, slots):
        before = _preprocessing_rng_states()
        for slot in slots:
            if self._rows[slot] is None:
                self._rows[slot] = self._read_row(slot)
        _verify_vlm_media_pins([pin for slot in slots for pin in self._rows[slot].pins])
        return _preprocessing_rng_states() != before

    def materialize(self, index, target_width=None, *, phase=None):
        index = range(len(self))[operator.index(index)]
        batch = self._kept.get(index)
        if batch is not None:
            return batch
        slots = self._schedule[index]
        with _preserved_preprocessing_rng():
            if index in self._pictures:
                with _vlm_kept_pictures(self._pictures[index]):
                    return self._build_items(
                        index, [_restore_vlm_row_image_handles(self._rows[slot]) for slot in slots])
            _restore_preprocessing_rng(self._draws[0])
            self._read(slots)
            batch = self._first_build(index, slots)
            self._draws[0] = _preprocessing_rng_snapshot()
            return batch

    def _first_build(self, index, slots):
        from PIL import Image

        items = [_restore_vlm_row_image_handles(self._rows[slot].item) for slot in slots]
        pictures = {}

        def note(value):
            if not isinstance(value, (list, tuple)):
                pictures[id(value)] = None
            return value

        for item in items:
            _map_vlm_row(item, note)
        before = _preprocessing_rng_states()
        with _vlm_kept_pictures(pictures):
            batch = self._build_items(index, items)
        drew = _preprocessing_rng_states() != before
        arrays = [value for value in batch.values() if isinstance(value, _MX_ARRAY_TYPE)]
        mx.eval(arrays)
        size = sum(array.nbytes for array in arrays)
        found = {source: kept for source, kept in pictures.items() if kept is not None}
        originals, held = set(), {id(kept[1]): kept[1].width * kept[1].height * 4 for kept in found.values()}

        def shrink(value):
            # A path stays: it is small, and an equal text in the row can be the same object.
            if id(value) in found and not (isinstance(value, (str, os.PathLike)) and not str(value).startswith("data:")):
                originals.add(id(value))
                return found[id(value)][1]
            if isinstance(value, Image.Image):
                held[id(value)] = value.width * value.height * 4
            else:
                held[id(value)] = len(value) if isinstance(value, (bytes, str)) else getattr(value, "nbytes", 0)
            return value

        items = [_map_vlm_row(item, shrink) for item in items]
        if (
            size <= self._room
            or drew
            or not found
            or batch.get("pixel_values_videos") is not None
            or _vlm_batch_carries_audio(batch)
            or 2 * sum(held.values()) > size
        ):
            self._kept[index] = batch
            self._room -= size
            items = [None] * len(slots)
        else:
            # An id can come back once its picture is gone, so no original stays in the table.
            self._pictures[index] = {
                id(kept[1]) if source in originals else source: kept for source, kept in found.items()}
        for slot, item in zip(slots, items):
            self._rows[slot] = _release_vlm_row_image_handles(item)
        return batch

    def materialize_all(self):
        self._read([
            slot for index, slots in enumerate(self._schedule)
            if index not in self._kept and index not in self._pictures for slot in slots
        ])
        return [
            self.materialize(index) if index in self._kept or index in self._pictures
            else self._first_build(index, self._schedule[index])
            for index in range(len(self))
        ]


def create_vlm_eval_batches(dataset, processor, config, batch_size, max_seq_length, draws=None, **options):
    image_size = _resolve_vlm_image_size(options.get("image_size"), config, processor)
    if not _vlm_pipeline_is_library_code(processor, options.get("response_mask_fn"), image_size):
        return create_vlm_batches(dataset, processor, config, batch_size, max_seq_length, **options)
    plan = _create_vlm_batch_plan(
        dataset, processor, config, batch_size, max_seq_length, rows_on_visit=True, **options)
    if plan is None or not len(plan):
        return []
    drew = plan._read(plan.schedule[0])
    if not drew:
        before = _preprocessing_rng_states()
        plan._first_build(0, plan.schedule[0])
        drew = _preprocessing_rng_states() != before
    batches = plan.materialize_all() if drew else plan
    if draws is not None:
        plan._draws = draws
    plan._draws[:] = [_preprocessing_rng_snapshot()]
    return batches


def _create_vlm_batch_plan(dataset, processor, config, batch_size, max_seq_length,
                       num_batches=None, seed=42, response_mask_fn=None,
                       formatting_func=None, dataset_order="default",
                       num_epochs=None, completion_only_loss=None,
                       image_size=None, comm_group=None,
                       distributed_pad_mode="cycle", rows_on_visit=False):
    """Returns None for an empty dataset."""
    import numpy as np

    if not _vlm_has_sized_index_space(dataset):
        raise ValueError(
            "Unsloth MLX VLM: this path requires a sized dataset exposing "
            "__len__ and __getitem__. Unsized/streaming VLM sources are only "
            "supported for training with streaming=True; unsized VLM "
            "evaluation is a planned follow-up."
        )

    image_size = _resolve_vlm_image_size(image_size, config, processor)
    ignore_token_ids = _get_vlm_ignore_token_ids(processor=processor, config=config)

    schedule = []
    empty_masks = []
    any_empty = False
    seen = 0
    epoch = 0
    global_batch_size = _distributed_global_batch_size(batch_size, comm_group)
    base_seed = _normalize_seed(seed)
    target_epochs = 1 if num_batches is None and num_epochs is None else num_epochs
    base_indices = list(range(len(dataset)))
    total_removed = 0
    formatted_items = None
    _supervision = None
    if response_mask_fn is not None:
        base_indices, total_removed, formatted_items, _supervision = _filter_trainable_vlm_indices(
            dataset,
            base_indices,
            processor,
            config,
            max_seq_length,
            image_size,
            response_mask_fn,
            formatting_func=formatting_func,
            ignore_token_ids=ignore_token_ids,
            completion_only_loss=completion_only_loss,
        )
        if not base_indices and total_removed > 0:
            raise ValueError(
                "Unsloth MLX VLM: no trainable rows remain after "
                "train_on_responses_only masking. Check instruction_part / "
                "response_part and max_seq_length."
            )
    if dataset_order not in (None, "default", "sequential", "torch_randperm"):
        raise ValueError(f"Unsupported MLX VLM dataset_order: {dataset_order!r}")
    if not base_indices:
        return None

    def _epoch_indices(epoch_idx):
        if dataset_order == "torch_randperm":
            order = _torch_randperm_order(len(base_indices), base_seed + epoch_idx)
            return [base_indices[i] for i in order]
        indices = list(base_indices)
        if dataset_order in (None, "default") and (
            num_batches is not None or epoch_idx > 0
        ):
            rng = np.random.RandomState(base_seed + epoch_idx)
            rng.shuffle(indices)
        return indices

    indices = _epoch_indices(epoch)

    while num_batches is None or len(schedule) < num_batches:
        if seen >= len(indices):
            if num_batches is None and target_epochs is not None and epoch + 1 >= target_epochs:
                break
            epoch += 1
            seen = 0
            indices = _epoch_indices(epoch)

        global_indices = indices[seen : seen + global_batch_size]
        seen += len(global_indices)
        if not global_indices:
            break
        bi = _rank_slice_distributed_batch(
            global_indices,
            batch_size,
            comm_group=comm_group,
            pad_source=indices,
            pad_mode=distributed_pad_mode,
        )
        if not bi:
            break
        empty_rows = [idx is None for idx in bi]
        if any(empty_rows):
            pad_idx = next((idx for idx in bi if idx is not None), None)
            if pad_idx is None:
                pad_idx = global_indices[0]
            resolved = [pad_idx if idx is None else idx for idx in bi]
            any_empty = True
            empty_masks.append(tuple(empty_rows))
        else:
            resolved = list(bi)
            empty_masks.append(None)
        schedule.append(tuple(resolved))

    if total_removed > 0:
        print(
            f"Unsloth: Removed {total_removed} VLM samples where all labels "
            f"were -100 after train_on_responses_only masking."
        )

    if rows_on_visit:
        slots = [idx for batch in schedule for idx in batch]
        formatted = None if formatted_items is None else {
            slot: formatted_items[idx] for slot, idx in enumerate(slots)}

        def rows(slot):
            idx = slots[slot]
            item = formatted.pop(slot) if formatted is not None else _format_vlm_row_gating_audio(
                dataset[idx], formatting_func, processor,
            )
            return _pinned_finite_vlm_row(
                _release_vlm_row_image_handles(item),
                True if _supervision is None else _supervision[idx],
                snapshot=formatted is None,
            )

        numbered = iter(range(len(slots)))
        schedule = [tuple(itertools.islice(numbered, len(batch))) for batch in schedule]
    elif formatted_items is None:
        # Rows are read per scheduled slot so stochastic datasets refresh; equal reads share one stored row.
        media_pins = []
        first_reads = {}
        fit = _vlm_rows_at_training_size(image_size)
        rows = []
        for batch in schedule:
            for idx in batch:
                # Release before pinning: a pin holds its payload and would keep each file open.
                row = _shared_finite_vlm_row(
                    first_reads.get(idx),
                    fit(lambda: _release_vlm_row_image_handles(
                        _format_vlm_row_gating_audio(
                            dataset[idx], formatting_func, processor,
                        )
                    )),
                    True if _supervision is None else _supervision[idx],
                    media_pins,
                )
                first_reads.setdefault(idx, row)
                rows.append(row)
        _verify_vlm_media_pins(media_pins)
        remapped = []
        offset = 0
        for batch in schedule:
            remapped.append(tuple(range(offset, offset + len(batch))))
            offset += len(batch)
        schedule = remapped
    else:
        used = []
        seen_used = set()
        for batch in schedule:
            for idx in batch:
                if idx not in seen_used:
                    seen_used.add(idx)
                    used.append(idx)
        position = {idx: pos for pos, idx in enumerate(used)}
        # The filter already formatted these, so rows are referenced, not snapshotted.
        rows = tuple(
            _pinned_finite_vlm_row(
                _release_vlm_row_image_handles(formatted_items[idx]),
                True if _supervision is None else _supervision[idx],
                snapshot=False,
            )
            for idx in used
        )
        schedule = [tuple(position[idx] for idx in batch) for batch in schedule]
    # The trainer needs the exact per-pass count to force the epoch-final optimizer step.
    cycle_length = sum(
        1 for start in range(0, len(base_indices), global_batch_size)
        if _rank_slice_distributed_batch(
            base_indices[start : start + global_batch_size],
            batch_size,
            comm_group=comm_group,
            pad_source=base_indices,
            pad_mode=distributed_pad_mode,
        )
    )
    return (VLMEvalBatchPlan if rows_on_visit else FiniteVLMBatchPlan)(
        rows,
        schedule,
        empty_masks if any_empty else None,
        processor=processor,
        config=config,
        max_seq_length=max_seq_length,
        image_size=image_size,
        response_mask_fn=response_mask_fn,
        ignore_token_ids=ignore_token_ids,
        completion_only_loss=completion_only_loss,
        cycle_length=cycle_length,
    )


def create_vlm_batches(dataset, processor, config, batch_size, max_seq_length,
                       num_batches=None, seed=42, response_mask_fn=None,
                       formatting_func=None, dataset_order="default",
                       num_epochs=None, completion_only_loss=None,
                       image_size=None, comm_group=None,
                       distributed_pad_mode="cycle"):
    plan = _create_vlm_batch_plan(
        dataset, processor, config, batch_size, max_seq_length,
        num_batches=num_batches, seed=seed,
        response_mask_fn=response_mask_fn, formatting_func=formatting_func,
        dataset_order=dataset_order, num_epochs=num_epochs,
        completion_only_loss=completion_only_loss, image_size=image_size,
        comm_group=comm_group, distributed_pad_mode=distributed_pad_mode,
    )
    return [] if plan is None else plan.materialize_all()



def _vlm_has_sized_index_space(dataset):
    """Checks the type, so instance __getattr__ proxies do not count as sized."""
    cls = type(dataset)
    if not callable(getattr(cls, "__len__", None)):
        return False
    if not callable(getattr(cls, "__getitem__", None)):
        return False
    if _is_mlx_hf_iterable_text_source(dataset):
        return False
    torch_data = sys.modules.get("torch.utils.data")
    torch_iterable = getattr(torch_data, "IterableDataset", None)
    if torch_iterable is not None and isinstance(dataset, torch_iterable):
        return False
    return True


def _resolve_stream_vlm_target(batch_dict, config, processor, width_policy):
    """Returns None when the batch cannot or need not be widened."""
    ids = batch_dict.get("input_ids")
    shape = getattr(ids, "shape", None)
    if shape is None or len(shape) < 2:
        return None
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "pad_token_id", None) is None:
        return None
    if getattr(width_policy, "holding", False):
        return None
    width, _axes, padable, forbidden = _vlm_width_survey(
        batch_dict, disposable_keys=_vlm_pipeline_disposable_keys(config),
    )
    if not padable or width is None:
        return None
    target = width_policy(int(width))
    # Bump past extents an untouched array occupies.
    seen = 0
    while target is not None and target in forbidden and seen <= len(forbidden):
        target = width_policy(int(target) + 1)
        seen += 1
    if target is None or target in forbidden:
        return None
    return None if int(target) <= int(width) else int(target)


def _widen_finalized_vlm_batch(batch_dict, config, processor, width_policy):
    target = _resolve_stream_vlm_target(
        batch_dict, config, processor, width_policy,
    )
    if target is None:
        return _prepare_vlm_batch_for_compile(
            batch_dict, config, phase="positions",
        )
    tokenizer = getattr(processor, "tokenizer", processor)
    batch_dict = _finalize_vlm_batch_width(
        batch_dict, target,
        getattr(tokenizer, "pad_token_id", None),
        disposable_keys=_vlm_pipeline_disposable_keys(config),
    )
    return _prepare_vlm_batch_for_compile(
        batch_dict, config, phase="positions",
    )


def _iterate_lazy_vlm_training_batches(
    dataset, processor, config, batch_size, max_seq_length, *,
    response_mask_fn=None, formatting_func=None, dataset_order="default",
    completion_only_loss=None, image_size=None, comm_group=None,
    require_replayable=False, expected_rows_per_pass=None,
    ignore_token_ids=None, yield_host_staged=False, reject_mlx_valued=False,
    should_stop=None, width_policy=None,
):
    if (yield_host_staged or reject_mlx_valued) and response_mask_fn is not None:
        # Zero-touch rejection: no set_epoch, no iterator, no source pull.
        raise ValueError(
            "Unsloth MLX VLM: train_on_responses_only streams are not "
            "covered by the prefetch producer yet; use "
            "streaming_prefetch_batches=0 for response-masked VLM streams."
        )
    if _distributed_rank_size(comm_group)[1] > 1:
        raise ValueError(
            "Unsloth MLX VLM: DDP training with an unsized streaming VLM "
            "source is not supported (every rank would re-consume the global "
            "stream). Use a sized dataset or single-process training; "
            "rank-owned lazy VLM dispatch is a planned follow-up."
        )
    if dataset_order == "torch_randperm":
        raise ValueError(
            "Unsloth MLX VLM: preserve_dataset_order / "
            "dataset_order='torch_randperm' requires a sized "
            "(`__len__`) dataset."
        )
    if dataset_order not in (None, "default", "sequential"):
        raise ValueError(f"Unsupported MLX VLM dataset_order: {dataset_order!r}")

    def _build_batch(items, batch_formatting_func):
        return _build_response_masked_vlm_batch(
            items, processor, config, max_seq_length, image_size,
            response_mask_fn=response_mask_fn,
            formatting_func=batch_formatting_func,
            ignore_token_ids=ignore_token_ids,
            completion_only_loss=completion_only_loss,
            yield_host_staged=yield_host_staged,
            reject_mlx_valued=reject_mlx_valued,
            width_policy=None if yield_host_staged else width_policy,
        )

    def _filter_stream_item(item):
        if response_mask_fn is None:
            return item
        if yield_host_staged or reject_mlx_valued:
            raise ValueError(
                "Unsloth MLX VLM: train_on_responses_only streams are not "
                "covered by the prefetch producer yet; use "
                "streaming_prefetch_batches=0 for response-masked VLM "
                "streams."
            )
        item = _format_vlm_row_gating_audio(item, formatting_func, processor)
        batch_dict, is_prompt_completion = _build_response_masked_vlm_batch(
            [item], processor, config, max_seq_length, image_size,
            response_mask_fn=response_mask_fn,
            formatting_func=None,
            ignore_token_ids=ignore_token_ids,
            completion_only_loss=completion_only_loss,
            return_prompt_completion=True,
        )
        if is_prompt_completion:
            return item
        valid_rows = _vlm_trainable_label_rows(batch_dict)
        if valid_rows is not None and len(valid_rows) == 1 and not valid_rows[0]:
            return None
        return item

    batch_formatting_func = None if response_mask_fn is not None else formatting_func
    source_dataset = _mlx_lazy_text_source(dataset)
    set_epoch = getattr(source_dataset, "set_epoch", None)

    def _set_epoch(value):
        if callable(set_epoch):
            set_epoch(value)

    def _resume_replay_error():
        return RuntimeError(
            "Unsloth MLX VLM: this operation requires a replayable iterable "
            "source; a one-shot iterator cannot be replayed deterministically."
        )

    def _exhaustion_error():
        return RuntimeError(
            "Unsloth MLX VLM: one-shot streaming source is exhausted and "
            "cannot be replayed. Use a replayable iterable or reduce max_steps."
        )

    if require_replayable and isinstance(source_dataset, Iterator):
        raise _resume_replay_error()

    _set_epoch(0)
    current_iterator = iter(source_dataset)
    cached_next_iterator = None
    epoch = 0
    try:
        replayable, cached_next_iterator = _probe_lazy_replayability(
            source_dataset, current_iterator, set_epoch,
            require_replayable, _resume_replay_error,
        )
        while True:
            pending = []
            deferred_final = None
            yielded = False
            source_rows_seen = 0
            prepared_rows_seen = 0
            source_iter = iter(current_iterator)
            while True:
                if should_stop is not None and should_stop():
                    return
                try:
                    item = next(source_iter)
                except StopIteration:
                    break
                if should_stop is not None and should_stop():
                    return  # stop arrived during the blocking pull
                source_rows_seen += 1
                item = _filter_stream_item(item)
                if item is None:
                    if expected_rows_per_pass is not None:
                        raise ValueError(
                            "Unsloth MLX VLM: epoch training requires exactly "
                            "one trainable row per declared source row. Use "
                            "max_steps when rows are filtered."
                        )
                    continue
                prepared_rows_seen += 1
                if (
                    expected_rows_per_pass is not None
                    and source_rows_seen > expected_rows_per_pass
                ):
                    raise ValueError(
                        "Unsloth MLX VLM: the streaming source's declared "
                        "length does not match one trainable row per source "
                        "row. Use max_steps for filtered or expanding streams."
                    )
                pending.append(item)
                if len(pending) < batch_size:
                    continue
                if (
                    expected_rows_per_pass is not None
                    and prepared_rows_seen == expected_rows_per_pass
                ):
                    deferred_final = pending
                    pending = []
                    continue
                yielded = True
                yield _build_batch(pending, batch_formatting_func)
                pending = []

            if should_stop is not None and should_stop():
                return  # skip pass-end validation and flush on cooperative stop
            if expected_rows_per_pass is not None and (
                source_rows_seen != expected_rows_per_pass
                or prepared_rows_seen != expected_rows_per_pass
            ):
                raise ValueError(
                    "Unsloth MLX VLM: the streaming source's declared length "
                    "does not match one trainable row per source row. Use "
                    "max_steps for filtered or expanding streams."
                )
            if deferred_final is not None:
                yielded = True
                yield _build_batch(deferred_final, batch_formatting_func)
                deferred_final = None
            if pending:
                yielded = True
                yield _build_batch(pending, batch_formatting_func)
                pending = []

            exhausted_iterator = current_iterator
            current_iterator = None
            _close_mlx_owned_iterator(exhausted_iterator)
            if not yielded:
                raise ValueError(
                    "Unsloth MLX VLM: streaming dataset produced no trainable rows."
                )
            if replayable is False:
                raise _exhaustion_error()
            epoch += 1
            _set_epoch(epoch)
            if cached_next_iterator is not None:
                current_iterator = cached_next_iterator
                cached_next_iterator = None
                del exhausted_iterator
                continue
            try:
                candidate = iter(source_dataset)
            except Exception as exc:
                if replayable is True:
                    raise RuntimeError(
                        "Unsloth MLX VLM: replayable streaming source failed "
                        f"to create an iterator for epoch {epoch}: {exc}"
                    ) from exc
                raise _exhaustion_error() from exc
            if candidate is exhausted_iterator:
                raise _exhaustion_error()
            current_iterator = candidate
            replayable = True
            del exhausted_iterator
    finally:
        active_iterator = current_iterator
        current_iterator = None
        replay_iterator = cached_next_iterator
        cached_next_iterator = None
        cleanup_iterators = (
            (active_iterator,)
            if replay_iterator is active_iterator
            else (active_iterator, replay_iterator)
        )
        # Close every owned cursor without replacing an in-flight failure.
        for iterator in cleanup_iterators:
            try:
                _close_mlx_owned_iterator(iterator)
            except Exception:
                pass

def iterate_vlm_training_batches(dataset, processor, config, batch_size,
                                  max_seq_length, seed=42,
                                  response_mask_fn=None,
                                  formatting_func=None,
                                  dataset_order="default",
                                  completion_only_loss=None,
                                  image_size=None, comm_group=None,
                                  require_replayable=False,
                                  expected_rows_per_pass=None,
                                  prefetch_batches=0,
                                  prefetch_skip_batches=0,
                                  prefetch_control=None,
                                  width_policy=None):
    import numpy as np

    image_size = _resolve_vlm_image_size(image_size, config, processor)
    ignore_token_ids = _get_vlm_ignore_token_ids(processor=processor, config=config)
    base_seed = _normalize_seed(seed)
    global_batch_size = _distributed_global_batch_size(batch_size, comm_group)

    def _build_batch(items, batch_formatting_func):
        return _build_response_masked_vlm_batch(
            items,
            processor,
            config,
            max_seq_length,
            image_size,
            response_mask_fn=response_mask_fn,
            formatting_func=batch_formatting_func,
            ignore_token_ids=ignore_token_ids,
            completion_only_loss=completion_only_loss,
        )

    if _vlm_has_sized_index_space(dataset):
        if len(dataset) <= 0:
            raise ValueError("Unsloth MLX VLM: streaming dataset produced no rows.")
        base_indices = list(range(len(dataset)))
        total_removed = 0
        formatted_items = None
        if response_mask_fn is not None:
            base_indices, total_removed, formatted_items, _supervision = _filter_trainable_vlm_indices(
                dataset,
                base_indices,
                processor,
                config,
                max_seq_length,
                image_size,
                response_mask_fn,
                formatting_func=formatting_func,
                ignore_token_ids=ignore_token_ids,
                completion_only_loss=completion_only_loss,
            )
            if not base_indices and total_removed > 0:
                raise ValueError(
                    "Unsloth MLX VLM: no trainable rows remain after "
                    "train_on_responses_only masking. Check instruction_part / "
                    "response_part and max_seq_length."
                )
            if total_removed > 0:
                print(
                    f"Unsloth: Removed {total_removed} VLM samples where all "
                    f"labels were -100 after train_on_responses_only masking."
                )
        if not base_indices:
            raise ValueError("Unsloth MLX VLM: streaming dataset produced no rows.")

        def _item(idx):
            return formatted_items[idx] if formatted_items is not None else dataset[idx]

        batch_formatting_func = None if formatted_items is not None else formatting_func
        epoch = 0
        while True:
            if dataset_order == "torch_randperm":
                order = _torch_randperm_order(len(base_indices), base_seed + epoch)
                indices = [base_indices[i] for i in order]
            elif dataset_order == "sequential":
                indices = list(base_indices)
            elif dataset_order in (None, "default"):
                indices = list(base_indices)
                batch_indices = [
                    indices[i : i + global_batch_size]
                    for i in range(0, len(indices), global_batch_size)
                ]
                rng = np.random.default_rng(base_seed + epoch)
                order = rng.permutation(len(batch_indices))
                for b in order:
                    local_indices = _rank_slice_distributed_batch(
                        batch_indices[b],
                        batch_size,
                        comm_group=comm_group,
                        pad_source=indices,
                    )
                    if local_indices:
                        yield _build_batch(
                            [_item(idx) for idx in local_indices],
                            batch_formatting_func,
                        )
                epoch += 1
                continue
            else:
                raise ValueError(f"Unsupported MLX VLM dataset_order: {dataset_order!r}")
            for start in range(0, len(indices), global_batch_size):
                local_indices = _rank_slice_distributed_batch(
                    indices[start : start + global_batch_size],
                    batch_size,
                    comm_group=comm_group,
                    pad_source=indices,
                )
                if local_indices:
                    yield _build_batch(
                        [_item(idx) for idx in local_indices],
                        batch_formatting_func,
                    )
            epoch += 1
    else:
        prefetch_depth = _validate_streaming_prefetch(prefetch_batches)
        if prefetch_depth and _distributed_rank_size(comm_group)[1] == 1:
            # The shared producer thread only stages batches; the VLM finalizer converts them on the consumer thread.
            prefetcher = _LazyTextPrefetcher(
                None,
                prefetch_depth,
                skip_batches=prefetch_skip_batches,
                # Select on presence, not ``armed``: this body runs (audio peek) before arming.
                finalize=(
                    _finalize_vlm_batch
                    if width_policy is None
                    else lambda staged, policy=width_policy: (
                        _widen_finalized_vlm_batch(
                            _finalize_vlm_batch(staged, phase="content"),
                            staged.config, processor, policy,
                        )
                    )
                ),
            )
            prefetcher._make_iterator = (
                lambda pf=prefetcher: _iterate_lazy_vlm_training_batches(
                    dataset, processor, config, batch_size, max_seq_length,
                    response_mask_fn=response_mask_fn,
                    formatting_func=formatting_func,
                    dataset_order=dataset_order,
                    completion_only_loss=completion_only_loss,
                    image_size=image_size,
                    comm_group=None,
                    require_replayable=require_replayable,
                    expected_rows_per_pass=expected_rows_per_pass,
                    ignore_token_ids=ignore_token_ids,
                    yield_host_staged=True,
                    reject_mlx_valued=True,
                    should_stop=pf._stop.is_set,
                )
            )
            if prefetch_control is not None:
                prefetch_control["prefetcher"] = prefetcher
            try:
                yield from prefetcher
            finally:
                prefetcher.close()
            return
        yield from _iterate_lazy_vlm_training_batches(
            dataset, processor, config, batch_size, max_seq_length,
            response_mask_fn=response_mask_fn,
            formatting_func=formatting_func,
            dataset_order=dataset_order,
            completion_only_loss=completion_only_loss,
            image_size=image_size,
            comm_group=comm_group,
            require_replayable=require_replayable,
            expected_rows_per_pass=expected_rows_per_pass,
            ignore_token_ids=ignore_token_ids,
            width_policy=width_policy,
        )


def _prepare_dataset(dataset, tokenizer, dataset_text_field="text",
                     formatting_func=None, chat_template=None,
                     model_name=None, model_type=None,
                     append_eos=True):
    """Pass append_eos=False when the chat template already adds EOS."""
    from mlx_lm.tuner.datasets import CacheDataset

    normalize_mlx_chat_template(
        tokenizer,
        chat_template=chat_template,
        model_name=model_name,
        model_type=model_type,
        is_vlm=False,
        strict=False,
    )

    formatted = []
    for item in dataset:
        if formatting_func is not None:
            result = formatting_func(item)
            _validate_mlx_image_input(tokenizer, _row_has_images(result))
            texts = collect_mlx_texts(
                tokenizer, result, dataset_text_field=dataset_text_field,
                is_vlm=False,
            )
        else:
            texts = collect_mlx_texts(
                tokenizer, item, dataset_text_field=dataset_text_field,
                is_vlm=False,
            )

        for text in texts:
            if text:
                formatted.append({"text": text})

    if not formatted:
        raise ValueError(
            f"No text data found. Provide a dataset with a '{dataset_text_field}' "
            "column, messages/conversations with a tokenizer chat_template, or "
            "a formatting_func that returns text."
        )

    _eos_id = getattr(tokenizer, "eos_token_id", None) if append_eos else None

    class _StudioTextDataset:

        def __init__(self, data, tokenizer, text_key="text", eos_id=None):
            self._data = data
            self.tokenizer = tokenizer
            self.text_key = text_key
            self._eos_id = eos_id

        def process(self, item):
            encoded = encode_mlx_text(self.tokenizer, item[self.text_key])
            if (
                self._eos_id is not None
                and (not encoded or encoded[-1] != self._eos_id)
            ):
                encoded = list(encoded) + [int(self._eos_id)]
            return (encoded, 0)

        def __getitem__(self, idx):
            return self._data[idx]

        def __len__(self):
            return len(self._data)

    return CacheDataset(
        _StudioTextDataset(formatted, tokenizer, text_key="text", eos_id=_eos_id)
    )


def _create_default_text_plan(
    dataset,
    batch_size,
    max_seq_length,
    *,
    num_batches=None,
    seed=42,
    keep_remainder=False,
):
    schedule, cycle_length = _shuffled_full_batch_schedule(
        len(dataset),
        batch_size,
        sort_key=dataset.itemlen,
        num_batches=num_batches,
        seed=seed,
        keep_remainder=keep_remainder,
    )
    rows = _finite_text_rows(
        [dataset[index] for index in range(len(dataset))],
        with_offsets=True,
    )
    return FiniteTextBatchPlan(
        rows,
        schedule,
        cycle_length=cycle_length,
        max_seq_length=max_seq_length,
        pad_id=0,
        # Matches mlx-lm iterate_batches padding to keep its causal-shift contract and bounded signatures.
        minimum_width=2,
        pad_to_multiple=32,
        visit_policy="epoch_permute" if num_batches is None else "identity",
        visit_seed=seed,
    )


def _create_text_batch_plan(dataset, tokenizer, batch_size, max_seq_length,
                            num_batches=None, seed=42,
                            dataset_text_field="text", formatting_func=None,
                            chat_template=None, model_name=None,
                            model_type=None, append_eos=True,
                            completion_only_loss=None,
                            assistant_only_loss=False, comm_group=None,
                            distributed_pad_mode="cycle"):
    """batch_size is per rank; comm_group pads tail batches so ranks get equal counts."""
    # "empty" padding means eval, which scores every row; training keeps mlx-lm's full batches.
    keep_remainder = distributed_pad_mode == "empty"
    dataset = _ensure_reiterable_text_dataset(dataset)
    tokenized, saw_pretokenized = _prepare_pretokenized_text_dataset(
        dataset,
        tokenizer=tokenizer,
        completion_only_loss=completion_only_loss,
        assistant_only_loss=assistant_only_loss,
    )
    if saw_pretokenized:
        return _create_tokenized_text_plan(
            tokenized,
            batch_size,
            max_seq_length,
            num_batches=num_batches,
            seed=seed,
            pad_id=_mlx_text_pad_id(tokenizer),
            keep_remainder=keep_remainder,
        )
    if assistant_only_loss:
        _validate_mlx_text_assistant_only_dataset(dataset)

    if completion_only_loss is not False or assistant_only_loss:
        normalize_mlx_chat_template(
            tokenizer,
            chat_template=chat_template,
            model_name=model_name,
            model_type=model_type,
            is_vlm=False,
            strict=False,
        )
        tokenized = _prepare_labeled_text_dataset(
            dataset,
            tokenizer,
            dataset_text_field=dataset_text_field,
            formatting_func=formatting_func,
            append_eos=append_eos,
            completion_only_loss=completion_only_loss,
            assistant_only_loss=assistant_only_loss,
        )
        if tokenized:
            return _create_tokenized_text_plan(
                tokenized,
                batch_size,
                max_seq_length,
                num_batches=num_batches,
                seed=seed,
                pad_id=_mlx_text_pad_id(tokenizer),
                keep_remainder=keep_remainder,
            )
        if assistant_only_loss:
            raise ValueError(
                "Unsloth MLX: assistant_only_loss=True produced no "
                "assistant-labeled text rows."
            )
        if completion_only_loss is True:
            raise ValueError(
                "Unsloth MLX: text completion_only_loss=True requires "
                "prompt/completion rows."
            )
        if _prompt_completion_formatter_conflict(
            dataset, formatting_func, completion_only_loss
        ):
            raise ValueError(
                "Unsloth MLX: a formatting_func was provided for a prompt/completion "
                "dataset, which drops the completion boundary needed for the default "
                "completion-only loss. Apply your formatting before passing the "
                "dataset, or set completion_only_loss=False."
            )

    ds = _prepare_dataset(
        dataset, tokenizer, dataset_text_field, formatting_func,
        chat_template=chat_template,
        model_name=model_name,
        model_type=model_type,
        append_eos=append_eos,
    )

    if _distributed_rank_size(comm_group)[1] > 1:
        return _create_distributed_text_plan(
            ds, batch_size, max_seq_length,
            num_batches=num_batches,
            seed=seed,
            comm_group=comm_group,
            distributed_pad_mode=distributed_pad_mode,
            tokenizer=tokenizer,
        )
    return _create_default_text_plan(
        ds,
        batch_size,
        max_seq_length,
        num_batches=num_batches,
        seed=seed,
        keep_remainder=keep_remainder,
    )


def create_batches(dataset, tokenizer, batch_size, max_seq_length,
                   num_batches=None, seed=42, dataset_text_field="text",
                   formatting_func=None, chat_template=None,
                   model_name=None, model_type=None, append_eos=True,
                   completion_only_loss=None, assistant_only_loss=False,
                   comm_group=None, distributed_pad_mode="cycle"):
    return _create_text_batch_plan(
        dataset=dataset,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
        num_batches=num_batches,
        seed=seed,
        dataset_text_field=dataset_text_field,
        formatting_func=formatting_func,
        chat_template=chat_template,
        model_name=model_name,
        model_type=model_type,
        append_eos=append_eos,
        completion_only_loss=completion_only_loss,
        assistant_only_loss=assistant_only_loss,
        comm_group=comm_group,
        distributed_pad_mode=distributed_pad_mode,
    ).materialize_all()


def _distributed_rank_size(comm_group=None):
    if comm_group is None:
        return 0, 1
    rank = int(comm_group.rank())
    world_size = int(comm_group.size())
    if world_size < 1:
        raise ValueError(f"Invalid MLX distributed world_size={world_size}.")
    if rank < 0 or rank >= world_size:
        raise ValueError(
            f"Invalid MLX distributed rank={rank} for world_size={world_size}."
        )
    return rank, world_size


def _distributed_global_batch_size(local_batch_size, comm_group=None):
    _, world_size = _distributed_rank_size(comm_group)
    return int(local_batch_size) * world_size


def _rank_slice_distributed_batch(
    items,
    local_batch_size,
    comm_group=None,
    pad_source=None,
    pad_mode="cycle",
):
    """Tail batches are padded so collectives stay aligned; "empty" (eval) pad rows add no tokens."""
    rank, world_size = _distributed_rank_size(comm_group)
    items = list(items)
    if world_size <= 1:
        return items

    target_size = int(local_batch_size) * world_size
    if target_size <= 0:
        raise ValueError("local_batch_size must be positive for distributed batching.")
    if pad_mode not in ("cycle", "empty"):
        raise ValueError(f"Unsupported distributed pad mode: {pad_mode!r}.")
    if len(items) > target_size:
        items = items[:target_size]
    if len(items) < target_size:
        if not items:
            return []
        if pad_mode == "empty":
            items.extend([None] * (target_size - len(items)))
        else:
            source = list(pad_source) if pad_source is not None else list(items)
            if not source:
                return []
            pad_pos = 0
            while len(items) < target_size:
                items.append(source[pad_pos % len(source)])
                pad_pos += 1
    return items[rank:target_size:world_size]


def _make_text_batch_from_items(batch_items, tokenizer, max_seq_length):
    return _finalize_text_batch(
        _stage_text_batch_from_items(batch_items, tokenizer, max_seq_length)
    )


def _stage_text_batch_from_items(batch_items, tokenizer, max_seq_length,
                                 host_valued=True, width_policy=None):
    valid_items = [item for item in batch_items if item is not None]
    with_offsets = bool(
        valid_items
        and isinstance(valid_items[0], tuple)
        and len(valid_items[0]) == 2
    )
    batch = []
    offsets = []
    lengths = []
    for item in batch_items:
        if item is None:
            batch.append([])
            offsets.append(0)
            lengths.append(0)
        elif with_offsets:
            ids, offset = item
            batch.append(ids)
            offsets.append(offset)
            lengths.append(len(ids))
        else:
            batch.append(item)
            offsets.append(0)
            lengths.append(len(item))
    if max(lengths) > max_seq_length:
        print(
            f"[WARNING] Some sequences are longer than {max_seq_length} tokens. "
            f"The longest sentence {max(lengths)} will be truncated to {max_seq_length}. "
            "Consider pre-splitting your data to save memory."
        )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_id = 0 if pad_id is None else int(pad_id)
    # The grid replaces the rounding rule; it caps at max_seq_length itself.
    max_length = None if width_policy is None else width_policy(max(lengths))
    if max_length is None:
        max_length = _finite_text_pad_width(
            max(lengths),
            pad_to_multiple=32,
            minimum_width=2,
            max_seq_length=max_seq_length,
        )
    batch_ids = []
    truncated_lengths = []
    for ids, length in zip(batch, lengths):
        truncated_length = min(length, max_seq_length)
        truncated_lengths.append(truncated_length)
        batch_ids.append(
            list(ids)[:truncated_length]
            + [pad_id] * (max_length - truncated_length)
        )
    return _HostStagedTextBatch(
        np.asarray(batch_ids, dtype=np.int32),
        np.asarray(list(zip(offsets, truncated_lengths)), dtype=np.int32),
        None,
        host_valued,
    )


def _mask_empty_vlm_padding_rows(batch_dict, empty_rows, processor=None):
    """Masks labels only: processors attach row-aligned image features and the forward needs a valid row."""
    if not any(empty_rows):
        return batch_dict
    row_mask = np.asarray(empty_rows, dtype=bool)
    value = batch_dict.get("labels")
    if value is None or not hasattr(value, "shape"):
        return batch_dict
    if int(value.shape[0]) != int(row_mask.shape[0]):
        return batch_dict
    arr = np.asarray(
        value.tolist() if hasattr(value, "tolist") else value,
        dtype=np.int64,
    )
    arr[row_mask] = -100
    batch_dict["labels"] = mx.array(arr)
    return batch_dict


def _create_distributed_text_plan(
    dataset,
    batch_size,
    max_seq_length,
    *,
    num_batches=None,
    seed=42,
    comm_group=None,
    distributed_pad_mode="cycle",
    tokenizer=None,
):
    # CacheDataset.itemlen returns the dict key count (1) for {text} rows, so measure the tokenized row.
    len_fn = lambda idx: len(dataset[idx][0])
    # Length sorting puts rows without a causal target first, which could trip the zero-supervised-token abort.
    idx = sorted((i for i in range(len(dataset)) if len_fn(i) >= 2), key=len_fn)
    if not idx:
        raise ValueError(
            "Unsloth MLX: distributed text dataset has no rows with at least 2 "
            "tokens (need an input and a causal target)."
        )

    global_batch_size = _distributed_global_batch_size(batch_size, comm_group)
    batch_idx = [
        idx[i : i + global_batch_size]
        for i in range(0, len(idx), global_batch_size)
    ]
    rng = np.random.RandomState(_normalize_seed(seed))

    schedule = []
    # Micro-batch count per full pass, even when num_batches truncates the first pass.
    cycle_length = sum(
        1 for group in batch_idx
        if _rank_slice_distributed_batch(
            group,
            batch_size,
            comm_group=comm_group,
            pad_source=idx,
            pad_mode=distributed_pad_mode,
        )
    )
    while True:
        indices = rng.permutation(len(batch_idx))
        for i in indices:
            local_idx = _rank_slice_distributed_batch(
                batch_idx[i],
                batch_size,
                comm_group=comm_group,
                pad_source=idx,
                pad_mode=distributed_pad_mode,
            )
            if not local_idx:
                continue
            schedule.append(tuple(local_idx))
            if num_batches is not None and len(schedule) >= num_batches:
                break
        if num_batches is not None and len(schedule) >= num_batches:
            break
        if num_batches is None:
            break

    rows = _finite_text_rows(
        [dataset[index] for index in range(len(dataset))],
        with_offsets=True,
    )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    return FiniteTextBatchPlan(
        rows,
        schedule,
        cycle_length=cycle_length,
        max_seq_length=max_seq_length,
        pad_id=0 if pad_id is None else int(pad_id),
        minimum_width=2,
        pad_to_multiple=32,
        # Same normalized seed on every rank keeps DDP visit vectors aligned.
        visit_policy="epoch_permute" if num_batches is None else "identity",
        visit_seed=seed,
    )


def _create_distributed_text_batches(
    dataset,
    batch_size,
    max_seq_length,
    *,
    num_batches=None,
    seed=42,
    comm_group=None,
    distributed_pad_mode="cycle",
    tokenizer=None,
):
    return _create_distributed_text_plan(
        dataset,
        batch_size,
        max_seq_length,
        num_batches=num_batches,
        seed=seed,
        comm_group=comm_group,
        distributed_pad_mode=distributed_pad_mode,
        tokenizer=tokenizer,
    ).materialize_all()


def _torch_randperm_order(length, seed):
    seed = 3407 if seed is None else int(seed)
    try:
        import torch
    except Exception:
        # Matches torch.randperm on CPU below its switch to 64-bit draws (2**32 / 20 rows).
        draws = np.random.RandomState(seed & 0xFFFFFFFF)._bit_generator.random_raw(length)
        order = list(range(length))
        for i, draw in enumerate(draws.tolist()):
            j = i + draw % (length - i)
            order[i], order[j] = order[j], order[i]
        return order
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.randperm(length, generator=generator).tolist()


_length_grouped_permutation = _torch_randperm_order


def _finite_epoch_batch_budget(cycle_length, num_epochs, grad_accum):
    """Translate fractional epochs into HF-style accumulation windows."""
    accum = max(1, int(grad_accum or 1))
    per_epoch = max(1, math.ceil(cycle_length / accum))
    budget = max(1, math.ceil(float(num_epochs) * per_epoch))
    whole, rem = divmod(budget, per_epoch)
    return whole * cycle_length + rem * accum


def _finite_row_schedule(
    row_count,
    batch_size,
    *,
    order_for_epoch,
    num_batches=None,
    num_epochs=None,
    grad_accum=None,
    comm_group=None,
):
    global_batch_size = _distributed_global_batch_size(batch_size, comm_group)

    def batches_for_epoch(epoch):
        order = list(order_for_epoch(epoch))
        batches = []
        for start in range(0, row_count, global_batch_size):
            chunk = _rank_slice_distributed_batch(
                order[start : start + global_batch_size],
                batch_size,
                comm_group=comm_group,
                pad_source=order,
            )
            if chunk:
                batches.append(tuple(chunk))
        return tuple(batches)

    return _finite_batch_schedule(
        batches_for_epoch,
        num_batches=num_batches,
        num_epochs=num_epochs,
        grad_accum=grad_accum,
    )


def _finite_batch_schedule(
    batches_for_epoch,
    *,
    num_batches=None,
    num_epochs=None,
    grad_accum=None,
):
    first_batches = tuple(tuple(batch) for batch in batches_for_epoch(0))
    cycle_length = len(first_batches)
    if cycle_length == 0:
        return (), 0
    target = num_batches
    if target is None:
        target = (
            cycle_length
            if num_epochs is None
            else _finite_epoch_batch_budget(cycle_length, num_epochs, grad_accum)
        )
    schedule = []
    epoch = 0
    while len(schedule) < target:
        batches = (
            first_batches
            if epoch == 0
            else tuple(tuple(batch) for batch in batches_for_epoch(epoch))
        )
        if len(batches) != cycle_length:
            raise ValueError("finite epoch schedules must have a stable batch count")
        for batch in batches:
            schedule.append(batch)
            if len(schedule) >= target:
                break
        epoch += 1
    return tuple(schedule), cycle_length


def _length_sorted_windows(schedule, row_length, grad_accum, cycle_length=None):
    """Windows restart at every cycle_length boundary, so each optimizer step keeps its own rows."""
    schedule = tuple(tuple(batch) for batch in schedule)
    accum = max(1, int(grad_accum or 1))
    if accum == 1:
        return schedule
    block = max(1, int(cycle_length or len(schedule) or 1))
    result = list(schedule)
    for block_start in range(0, len(schedule), block):
        block_end = min(block_start + block, len(schedule))
        for start in range(block_start, block_end, accum):
            window = schedule[start:min(start + accum, block_end)]
            rows = sorted(
                (row for batch in window for row in batch),
                key=lambda row: (row is None, 0 if row is None else -row_length(row)),
            )
            offset = 0
            for position, batch in enumerate(window):
                result[start + position] = tuple(rows[offset:offset + len(batch)])
                offset += len(batch)
    return tuple(result)


def _text_row_length(row):
    if isinstance(row, (tuple, list)) and row and isinstance(row[0], (tuple, list)):
        return len(row[0])
    return len(row)


def _length_grouped_order(lengths, batch_size, seed, mega_batch_mult=None):
    # transformers.trainer_pt_utils.get_length_grouped_indices.
    n = len(lengths)
    if n == 0:
        return []
    if mega_batch_mult is None:
        mega_batch_mult = min(n // (batch_size * 4), 50) if batch_size > 0 else 1
        if mega_batch_mult == 0:
            mega_batch_mult = 1

    indices = _length_grouped_permutation(n, seed)
    megabatch_size = max(1, mega_batch_mult * batch_size)
    megabatches = [
        indices[i : i + megabatch_size] for i in range(0, n, megabatch_size)
    ]
    megabatches = [
        sorted(megabatch, key=lambda i: lengths[i], reverse=True)
        for megabatch in megabatches
    ]

    megabatch_maximums = [lengths[megabatch[0]] for megabatch in megabatches]
    max_idx = megabatch_maximums.index(max(megabatch_maximums))
    megabatches[0][0], megabatches[max_idx][0] = (
        megabatches[max_idx][0], megabatches[0][0],
    )

    return [i for megabatch in megabatches for i in megabatch]


def _length_grouped_window(local_batch_size, comm_group=None, grad_accum=None):
    # Mirrors HF Trainer._get_train_sampler: train_batch_size * gradient_accumulation_steps.
    global_batch_size = _distributed_global_batch_size(local_batch_size, comm_group)
    return global_batch_size * max(1, int(grad_accum or 1))


def _create_ordered_text_plan(
    dataset,
    tokenizer,
    batch_size,
    max_seq_length,
    num_batches=None,
    seed=None,
    dataset_order="sequential",
    dataset_text_field="text",
    formatting_func=None,
    chat_template=None,
    model_name=None,
    model_type=None,
    num_epochs=None,
    grad_accum=None,
    append_eos=True,
    completion_only_loss=None,
    assistant_only_loss=False,
    comm_group=None,
    length_sorted_windows=False,
):
    """Text batch plan over an explicit dataset order; under DDP, returns this rank's slice of global batches."""

    labeled = False
    tokenized = []
    dataset = _ensure_reiterable_text_dataset(dataset)
    tokenized_pairs, saw_pretokenized = _prepare_pretokenized_text_dataset(
        dataset,
        tokenizer=tokenizer,
        completion_only_loss=completion_only_loss,
        assistant_only_loss=assistant_only_loss,
    )
    if saw_pretokenized:
        for ids, labels in tokenized_pairs:
            ids = list(ids)[:max_seq_length]
            labels = list(labels)[:max_seq_length] if labels is not None else None
            if len(ids) >= 2:
                tokenized.append((ids, labels))
        labeled = True
    elif assistant_only_loss:
        _validate_mlx_text_assistant_only_dataset(dataset)

    if not labeled and (completion_only_loss is not False or assistant_only_loss):
        normalize_mlx_chat_template(
            tokenizer,
            chat_template=chat_template,
            model_name=model_name,
            model_type=model_type,
            is_vlm=False,
            strict=False,
        )
        for ids, labels in _prepare_labeled_text_dataset(
            dataset,
            tokenizer,
            dataset_text_field=dataset_text_field,
            formatting_func=formatting_func,
            append_eos=append_eos,
            completion_only_loss=completion_only_loss,
            assistant_only_loss=assistant_only_loss,
        ):
            ids = list(ids)[:max_seq_length]
            labels = list(labels)[:max_seq_length]
            if len(ids) >= 2:
                tokenized.append((ids, labels))
        labeled = bool(tokenized)
        if completion_only_loss is True and not labeled:
            raise ValueError(
                "Unsloth MLX: text completion_only_loss=True requires "
                "prompt/completion rows."
            )
        if not labeled and _prompt_completion_formatter_conflict(
            dataset, formatting_func, completion_only_loss
        ):
            raise ValueError(
                "Unsloth MLX: a formatting_func was provided for a prompt/completion "
                "dataset, which drops the completion boundary needed for the default "
                "completion-only loss. Apply your formatting before passing the "
                "dataset, or set completion_only_loss=False."
            )

    if not labeled:
        ds = _prepare_dataset(
            dataset, tokenizer, dataset_text_field, formatting_func,
            chat_template=chat_template,
            model_name=model_name,
            model_type=model_type,
            append_eos=append_eos,
        )

        for row in ds:
            ids = row[0] if isinstance(row, (tuple, list)) else row
            ids = list(ids)[:max_seq_length]
            if len(ids) >= 2:
                tokenized.append(ids)

    if labeled:
        tokenized = [
            row for row in tokenized
            if _labeled_row_has_supervision(row[1], max_seq_length)
        ]

    if not tokenized:
        raise ValueError(
            "Unsloth MLX: ordered dataset produced no trainable token sequences "
            "(need at least two tokens after formatting/truncation)."
        )

    def make_order(epoch):
        base_seed = _normalize_seed(seed)
        if dataset_order == "default":
            return _length_grouped_permutation(len(tokenized), base_seed + epoch)
        if dataset_order == "torch_randperm":
            return _torch_randperm_order(len(tokenized), base_seed + epoch)
        if dataset_order == "length_grouped":
            return _length_grouped_order(
                [_text_row_length(row) for row in tokenized],
                _length_grouped_window(batch_size, comm_group, grad_accum),
                base_seed + epoch,
            )
        if dataset_order not in (None, "sequential"):
            raise ValueError(f"Unsupported MLX dataset_order: {dataset_order!r}")
        return list(range(len(tokenized)))

    schedule, cycle_length = _finite_row_schedule(
        len(tokenized),
        batch_size,
        order_for_epoch=make_order,
        num_batches=num_batches,
        num_epochs=num_epochs,
        grad_accum=grad_accum,
        comm_group=comm_group,
    )

    if labeled:
        rows = _finite_text_rows(tokenized)
    else:
        rows = tuple(
            _FiniteTextRow(_compact_token_row(input_ids))
            for input_ids in tokenized
        )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    plan = FiniteTextBatchPlan(
        rows,
        schedule,
        cycle_length=cycle_length,
        max_seq_length=max_seq_length,
        pad_id=0 if pad_id is None else int(pad_id),
        minimum_width=2,
    )
    if length_sorted_windows:
        plan.install_length_sorted_windows(_length_sorted_windows(
            schedule,
            lambda index: _text_row_length(tokenized[index]),
            grad_accum,
            cycle_length,
        ))
    return plan


def create_ordered_batches(dataset, tokenizer, batch_size, max_seq_length,
                           num_batches=None, seed=None, dataset_order="sequential",
                           dataset_text_field="text",
                           formatting_func=None, chat_template=None,
                           model_name=None, model_type=None,
                           num_epochs=None, grad_accum=None, append_eos=True,
                           completion_only_loss=None, assistant_only_loss=False,
                           comm_group=None):
    return _create_ordered_text_plan(
        dataset=dataset,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
        num_batches=num_batches,
        seed=seed,
        dataset_order=dataset_order,
        dataset_text_field=dataset_text_field,
        formatting_func=formatting_func,
        chat_template=chat_template,
        model_name=model_name,
        model_type=model_type,
        num_epochs=num_epochs,
        grad_accum=grad_accum,
        append_eos=append_eos,
        completion_only_loss=completion_only_loss,
        assistant_only_loss=assistant_only_loss,
        comm_group=comm_group,
    ).materialize_all()


def _iter_tokenized_text_rows(dataset, tokenizer, dataset_text_field="text",
                              formatting_func=None, append_eos=True,
                              max_seq_length=None):
    eos_id = getattr(tokenizer, "eos_token_id", None) if append_eos else None
    for item in dataset:
        if formatting_func is not None:
            item = formatting_func(item)
            _validate_mlx_image_input(tokenizer, _row_has_images(item))
        texts = collect_mlx_texts(
            tokenizer,
            item,
            dataset_text_field=dataset_text_field,
            is_vlm=False,
        )
        for text in texts:
            ids = encode_mlx_text(tokenizer, text)
            if eos_id is not None and (not ids or ids[-1] != eos_id):
                ids = list(ids) + [int(eos_id)]
            if max_seq_length is not None:
                ids = list(ids)[:max_seq_length]
            if len(ids) >= 2:
                yield (ids, 0)


def _apply_mlx_response_mask_to_text_row(input_ids, labels, mask_fn, state=None):
    mask_batch = {"input_ids": [list(input_ids)]}
    if labels is not None:
        # The shared CUDA closure needs tensor-like labels with tolist.
        mask_batch["labels"] = np.asarray([labels], dtype=np.int64)
    result = mask_fn(mask_batch)
    masked = result.get("labels") if isinstance(result, Mapping) else None
    if isinstance(masked, mx.array) and state is not None:
        if state.get("reject_mlx_valued"):
            raise ValueError(
                "Unsloth MLX: the response mask returned an MLX array; the "
                "prefetch producer must not convert MLX values off the "
                "consumer thread. Use streaming_prefetch_batches=0."
            )
        state["host_valued"] = False
    if hasattr(masked, "tolist"):
        masked = masked.tolist()
    if not isinstance(masked, (list, tuple)) or len(masked) != 1:
        raise ValueError(
            "Unsloth MLX: train_on_responses_only masking must return one "
            "labels row for each input_ids row."
        )
    masked = _coerce_mlx_token_list(masked[0], "labels", state=state)
    if len(masked) != len(input_ids):
        raise ValueError(
            "Unsloth MLX: train_on_responses_only labels must match "
            "input_ids length."
        )
    return list(input_ids), masked


def _iter_lazy_tokenized_text_rows(
    dataset,
    tokenizer,
    *,
    dataset_text_field="text",
    formatting_func=None,
    append_eos=True,
    completion_only_loss=None,
    assistant_only_loss=False,
    max_seq_length=None,
    response_mask_fn=None,
    state=None,
    include_source=False,
):
    """Normalize an unsized source one row at a time and lock its schema."""
    state = {} if state is None else state
    reject_rows = bool(state.get("reject_mlx_valued"))
    eos_id = getattr(tokenizer, "eos_token_id", None) if append_eos else None
    saw_usable_this_pass = False
    completion_labels_seen_this_pass = False

    def _output(source, input_ids, labels):
        if include_source:
            return source, input_ids, labels
        return input_ids, labels

    if completion_only_loss is not None:
        state.setdefault(
            "pretokenized_completion_only_loss",
            completion_only_loss,
        )

    def _require_assistant_conversation(row):
        if assistant_only_loss and not _is_mlx_sft_conversational_row(row):
            raise ValueError(
                "You set `assistant_only_loss=True`, but the dataset is not "
                "conversational. This option is only supported for "
                "conversational datasets."
            )

    def _validate_state(kind, labels, *, usable=True, completion_mode=False):
        nonlocal saw_usable_this_pass, completion_labels_seen_this_pass
        schema = state.get("schema")
        has_labels = labels is not None
        label_state = state.get("label_state")
        validate_locked_state = usable or saw_usable_this_pass
        if validate_locked_state and schema is not None and schema != kind:
            raise ValueError(
                "Unsloth MLX: pretokenized text rows with 'input_ids' cannot "
                "be mixed with rows that need text formatting/tokenization."
            )
        if (
            validate_locked_state
            and label_state is not None
            and label_state != has_labels
        ):
            raise ValueError(
                "Unsloth MLX: streaming text rows with labels or masks must "
                "not be mixed with rows that do not provide labels."
            )
        if completion_mode is True:
            if has_labels:
                completion_labels_seen_this_pass = True
            elif completion_labels_seen_this_pass:
                raise ValueError(
                    "Unsloth MLX: streaming text rows with labels or masks must "
                    "not be mixed with rows that do not provide labels."
                )
        if not usable:
            return
        if schema is None:
            state["schema"] = kind
        state.setdefault(
            "pretokenized_completion_only_loss",
            completion_mode,
        )
        if label_state is None:
            state["label_state"] = has_labels
        saw_usable_this_pass = True

    def _resolve_completion_mode(item_has_boundary, row_has_boundary=False):
        if completion_only_loss is not None:
            return completion_only_loss
        if item_has_boundary or row_has_boundary:
            # Inheriting False from an earlier plain-text row would silently train on prompt tokens.
            state["pretokenized_completion_only_loss"] = True
            return True
        if "pretokenized_completion_only_loss" in state:
            return state["pretokenized_completion_only_loss"]
        return False

    def _filtered_label_observation(
        completion_mode,
        has_completion_boundary=False,
    ):
        # The () sentinel marks rows whose labels are empty, which is not a switch to an unlabeled schema.
        label_owned = response_mask_fn is not None or assistant_only_loss or (
            completion_mode is True and has_completion_boundary
        )
        return () if label_owned else None

    for item in dataset:
        _validate_mlx_image_input(tokenizer, _row_has_images(item))
        if reject_rows and _contains_mlx_values(item):
            # Reject before any parse, truthiness probe, or formatter call.
            _reject_mlx_valued_text("the dataset row")
        item_has_completion_boundary = (
            isinstance(item, Mapping)
            and "prompt" in item
            and "completion" in item
        )
        formatter_applied = False
        formatter_needs_completion_boundary = False
        source_rows = item if (
            isinstance(item, list) and not _looks_like_mlx_chat_messages(item)
        ) else [item]
        if not source_rows:
            source_rows = [None]
        source_has_input_ids = any(
            isinstance(row, Mapping) and "input_ids" in row
            for row in source_rows
        )
        if (
            assistant_only_loss
            and formatting_func is not None
            and "assistant_source_checked" not in state
        ):
            # Validate only the first original sample, as the eager path does; pretokenized rows bypass this.
            if not source_has_input_ids:
                _require_assistant_conversation(item)
            state["assistant_source_checked"] = True
        if formatting_func is not None and not source_has_input_ids:
            formatted = formatting_func(item)
            if reject_rows and _contains_mlx_values(formatted):
                # Formatters can introduce MLX values after the row scan.
                _reject_mlx_valued_text("the formatting function")
            _validate_mlx_image_input(tokenizer, _row_has_images(formatted))
            formatter_applied = True
            formatter_needs_completion_boundary = (
                completion_only_loss is None
                and item_has_completion_boundary
            )
            source_rows = formatted if (
                isinstance(formatted, list)
                and not _looks_like_mlx_chat_messages(formatted)
            ) else [formatted]
        if not source_rows:
            # An empty formatter list expands to zero rows, not one invalid row.
            row_completion_only_loss = _resolve_completion_mode(
                item_has_completion_boundary
            )
            _validate_state(
                "raw",
                _filtered_label_observation(
                    row_completion_only_loss,
                    item_has_completion_boundary,
                ),
                usable=False,
                completion_mode=row_completion_only_loss,
            )
            continue

        for row in source_rows:
            prepared_source = item if isinstance(item, Mapping) else row
            row_has_completion_boundary = (
                isinstance(row, Mapping)
                and "prompt" in row
                and "completion" in row
            )
            row_completion_only_loss = _resolve_completion_mode(
                item_has_completion_boundary,
                row_has_completion_boundary,
            )
            view = None
            if include_source and isinstance(row, Mapping) and "input_ids" in row:
                view = dict(prepared_source)
            tokenized = _tokenize_mlx_pretokenized_row(
                row,
                completion_only_loss=row_completion_only_loss,
                assistant_only_loss=assistant_only_loss,
                state=state,
                max_seq_length=max_seq_length,
                view=view,
            )
            if tokenized is not None:
                ids, labels = tokenized
                source_labels = labels
                source_usable = (
                    len(ids) >= 2
                    and _labeled_row_has_supervision(source_labels, len(ids))
                )
                if response_mask_fn is not None:
                    ids, labels = _apply_mlx_response_mask_to_text_row(
                        ids, labels, response_mask_fn, state=state,
                    )
                usable = len(ids) >= 2 and _labeled_row_has_supervision(
                    labels, len(ids)
                )
                if (
                    formatter_applied
                    and row_completion_only_loss is True
                    and source_labels is None
                    and source_usable
                ):
                    if formatter_needs_completion_boundary:
                        raise ValueError(
                            "Unsloth MLX: a formatting_func was provided for a "
                            "prompt/completion dataset, which drops the completion "
                            "boundary needed for the default completion-only loss. "
                            "Apply your formatting before passing the dataset, or set "
                            "completion_only_loss=False."
                        )
                    raise ValueError(
                        "Unsloth MLX: formatting_func produced pretokenized "
                        "input_ids without labels or completion_mask while "
                        "completion-only loss is active."
                    )
                _validate_state(
                    "pretokenized",
                    source_labels,
                    usable=usable,
                    completion_mode=row_completion_only_loss,
                )
                if usable:
                    yield _output(view, ids, labels)
                continue

            _require_assistant_conversation(row)
            labeled = None
            if row_completion_only_loss is not False or assistant_only_loss:
                labeled = _tokenize_mlx_prompt_completion_row(
                    tokenizer,
                    row,
                    dataset_text_field=dataset_text_field,
                    append_eos=append_eos,
                    completion_only_loss=row_completion_only_loss,
                    assistant_only_loss=assistant_only_loss,
                    state=state,
                )
                if labeled is None and assistant_only_loss:
                    labeled = _tokenize_mlx_assistant_messages_row(
                        tokenizer, row, state=state,
                        after_generation_prompt=assistant_only_loss == ASSISTANT_ONLY_AFTER_GENERATION_PROMPT,
                    )
            if labeled is not None:
                ids, labels = labeled
                if max_seq_length is not None:
                    ids = ids[:max_seq_length]
                    labels = labels[:max_seq_length]
                if response_mask_fn is not None:
                    ids, labels = _apply_mlx_response_mask_to_text_row(
                        ids, labels, response_mask_fn, state=state,
                    )
                usable = len(ids) >= 2 and _labeled_row_has_supervision(
                    labels, len(ids)
                )
                _validate_state(
                    "raw",
                    labels,
                    usable=usable,
                    completion_mode=row_completion_only_loss,
                )
                if usable:
                    yield _output(prepared_source, ids, labels)
                continue
            if assistant_only_loss:
                raise ValueError(
                    "You set `assistant_only_loss=True`, but the dataset is not "
                    "conversational. This option is only supported for "
                    "conversational datasets."
                )
            texts = None
            if formatter_applied:
                texts = collect_mlx_texts(
                    tokenizer,
                    row,
                    dataset_text_field=dataset_text_field,
                    is_vlm=False,
                )
                if not texts:
                    _validate_state(
                        "raw",
                        _filtered_label_observation(
                            row_completion_only_loss,
                            item_has_completion_boundary
                            or row_has_completion_boundary,
                        ),
                        usable=False,
                        completion_mode=row_completion_only_loss,
                    )
                    continue

            if texts is None:
                texts = collect_mlx_texts(
                    tokenizer,
                    row,
                    dataset_text_field=dataset_text_field,
                    is_vlm=False,
                )
            if not texts:
                _validate_state(
                    "raw",
                    _filtered_label_observation(
                        row_completion_only_loss,
                        item_has_completion_boundary
                        or row_has_completion_boundary,
                    ),
                    usable=False,
                    completion_mode=row_completion_only_loss,
                )
                continue
            for text in texts:
                ids = list(encode_mlx_text(tokenizer, text, state=state))
                if eos_id is not None and (not ids or ids[-1] != eos_id):
                    ids.append(int(eos_id))
                whole = ids
                if max_seq_length is not None:
                    ids = ids[:max_seq_length]
                source_usable = len(ids) >= 2
                labels = None
                if response_mask_fn is not None:
                    ids, labels = _apply_mlx_response_mask_to_text_row(
                        ids, None, response_mask_fn, state=state,
                    )
                    if len(whole) > len(ids) and getattr(response_mask_fn, "finds_lost_reasoning", False):
                        kept = _apply_mlx_response_mask_to_text_row(
                            whole, None, response_mask_fn, state=state,
                        )[1]
                        labels = [a if b != -100 else -100 for a, b in zip(labels, kept)]
                usable = len(ids) >= 2 and _labeled_row_has_supervision(
                    labels, len(ids)
                )
                if (
                    source_usable
                    and formatter_needs_completion_boundary
                    and row_completion_only_loss is True
                ):
                    raise ValueError(
                        "Unsloth MLX: a formatting_func was provided for a "
                        "prompt/completion dataset, which drops the completion "
                        "boundary needed for the default completion-only loss. "
                        "Apply your formatting before passing the dataset, or set "
                        "completion_only_loss=False."
                    )
                if source_usable and row_completion_only_loss is True:
                    raise ValueError(
                        "Unsloth MLX: text completion_only_loss=True requires "
                        "prompt/completion rows for streaming text training."
                    )
                _validate_state(
                    "raw",
                    labels,
                    usable=usable,
                    completion_mode=row_completion_only_loss,
                )
                if usable:
                    yield _output(prepared_source, ids, labels)


def _close_mlx_owned_iterator(iterator):
    if iterator is None:
        return
    close = getattr(iterator, "close", None)
    if callable(close):
        close()



def _probe_lazy_replayability(source_dataset, current_iterator, set_epoch,
                              require_replayable, resume_error):
    """Returns (replayable, cached_next_iterator); replayable None means unknown until the first restart."""
    if isinstance(source_dataset, Iterator):
        replayable = False
    elif _is_mlx_hf_iterable_text_source(source_dataset):
        replayable = True
    else:
        replayable = None
    cached_next_iterator = None
    if require_replayable:
        if replayable is False:
            raise resume_error()
        if replayable is None:
            try:
                candidate = iter(source_dataset)
            except Exception as exc:
                raise resume_error() from exc
            if candidate is current_iterator:
                raise resume_error()
            if not callable(set_epoch):
                cached_next_iterator = candidate
            else:
                _close_mlx_owned_iterator(candidate)
            replayable = True
    return replayable, cached_next_iterator



def _validate_streaming_prefetch(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "Unsloth MLX: streaming_prefetch_batches must be an integer >= 0 "
            f"(got {value!r})."
        )
    if value < 0:
        raise ValueError(
            "Unsloth MLX: streaming_prefetch_batches must be >= 0 "
            f"(got {value})."
        )
    return value


_PREFETCH_ITEM = "item"
_PREFETCH_END = "end"
_PREFETCH_ERROR = "error"


class _LazyTextPrefetcher:
    """Single-producer prefetch; read-ahead never exceeds depth, and MLX finalization stays on the consumer."""

    _JOIN_TIMEOUT = 5.0
    _QUIESCE_TIMEOUT = 30.0

    def __init__(self, make_iterator, depth, skip_batches=0,
                 finalize=None, include_epoch=False, on_skipped=None):
        self._on_skipped = on_skipped
        self._make_iterator = make_iterator
        self._depth = int(depth)
        self._skip_batches = int(skip_batches)
        self._finalize = finalize or _finalize_text_batch
        self._include_epoch = include_epoch
        self._slots = threading.BoundedSemaphore(self._depth)
        self._envelopes = _queue_module.Queue()
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._quiescent = threading.Event()
        self._ready = threading.Event()
        self._done = threading.Event()
        self._thread = None
        self.orphaned = False
        self._closed = False
        self._lifecycle_lock = threading.Lock()
        self._close_lock = threading.Lock()

    def _run(self):
        iterator = None
        try:
            iterator = self._make_iterator()
            for _ in range(self._skip_batches):
                if self._stop.is_set():
                    return
                try:
                    skipped = next(iterator)
                    if self._on_skipped is not None and skipped.labels is not None:
                        self._on_skipped(skipped.labels)
                except StopIteration:
                    if self._stop.is_set():
                        return  # cooperative stop during skip, not exhaustion
                    raise RuntimeError(
                        "Unsloth: streaming dataset exhausted while "
                        "fast-forwarding to the resume position. Dataset may "
                        "be shorter than the killed run consumed."
                    ) from None
            self._ready.set()
            while not self._stop.is_set():
                if self._pause.is_set():
                    self._quiescent.set()
                    while self._pause.is_set() and not self._stop.is_set():
                        time.sleep(0.005)
                    self._quiescent.clear()
                    continue
                if not self._slots.acquire(timeout=0.05):
                    continue
                try:
                    staged = next(iterator)
                except StopIteration:
                    self._slots.release()
                    self._envelopes.put((_PREFETCH_END, None))
                    return
                except BaseException as exc:  # positioned via FIFO envelope
                    self._slots.release()
                    self._envelopes.put((_PREFETCH_ERROR, exc))
                    return
                self._envelopes.put((_PREFETCH_ITEM, staged))
        except BaseException as exc:
            self._envelopes.put((_PREFETCH_ERROR, exc))
        finally:
            self._ready.set()
            try:
                if iterator is not None:
                    try:
                        _close_mlx_owned_iterator(iterator)
                    except Exception:
                        pass
            finally:
                # quiesce() treats _done as proof the thread left shared objects, so set it only after cleanup.
                self._done.set()

    def _ensure_started(self):
        with self._lifecycle_lock:
            # One lock for check and start, so a concurrent close() cannot report clean and then see a new producer.
            if self._closed or self._stop.is_set():
                raise StopIteration
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="unsloth-mlx-prefetch", daemon=True,
                )
                self._thread.start()
        while not self._ready.wait(timeout=0.1):
            if self._closed or self._stop.is_set():
                raise StopIteration

    def __iter__(self):
        return self

    def __next__(self):
        self._ensure_started()
        while True:
            try:
                kind, payload = self._envelopes.get(timeout=0.5)
            except _queue_module.Empty:
                if self._stop.is_set():
                    raise StopIteration
                continue
            break
        if kind == _PREFETCH_ITEM:
            self._slots.release()
            if self._include_epoch:
                staged, epoch = payload
                return self._finalize(staged), epoch
            return self._finalize(payload)
        if kind == _PREFETCH_END:
            raise StopIteration
        raise payload

    def quiesce(self):
        """RUNNING -> PAUSE_REQUESTED -> QUIESCENT; bounded, actionable."""
        if self._thread is None or not self._thread.is_alive():
            return
        self._pause.set()
        deadline = time.monotonic() + self._QUIESCE_TIMEOUT
        while True:
            if self._quiescent.wait(timeout=0.05):
                return
            if self._done.is_set():
                return
            if time.monotonic() >= deadline:
                self._pause.clear()
                raise RuntimeError(
                    "Unsloth MLX: the prefetch producer did not quiesce (it "
                    "may be blocked inside the tokenizer or source). Use "
                    "streaming_prefetch_batches=0 for this run."
                )

    def resume(self):
        self._pause.clear()

    def close(self):
        """Idempotent; returns False if the producer is still alive, and shared preprocessing is then unsafe to reuse."""
        # Set before the join, so an interrupt leaves the producer marked orphaned, not falsely clean.
        self.orphaned = True
        with self._lifecycle_lock:
            self._stop.set()
            self._pause.clear()
            self._closed = True
            thread = self._thread
        with self._close_lock:
            if thread is not None and thread.is_alive():
                thread.join(timeout=self._JOIN_TIMEOUT)
            terminated = thread is None or not thread.is_alive()
            if terminated:
                # Drain only after the thread is dead; clear orphaned last, so an interrupt keeps it set.
                self._drain_envelopes()
                self.orphaned = False
            return terminated

    def _drain_envelopes(self):
        """Frees queued payloads at close, before the consumer generator is collected."""
        while True:
            try:
                self._envelopes.get_nowait()
            except _queue_module.Empty:
                return

    def orphan_alive(self):
        return self.orphaned and self._thread is not None and self._thread.is_alive()


def _validate_streaming_length_window(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "Unsloth MLX: streaming_text_length_window_batches must be an "
            f"integer >= 1 (got {value!r})."
        )
    if value < 1:
        raise ValueError(
            "Unsloth MLX: streaming_text_length_window_batches must be >= 1 "
            f"(got {value})."
        )
    return value


def _lazy_window_sort_key(item, max_seq_length):
    if item is None:
        return 0
    return min(len(item[0]), max_seq_length)


def _window_batch_permutation(seed, epoch, window_ordinal, count):
    mix = (int(seed) * 1_000_003 + int(epoch) * 9_973 + int(window_ordinal)) % (2 ** 32)
    return np.random.RandomState(mix).permutation(count)


def _iterate_lazy_text_training_batches(
    dataset,
    tokenizer,
    batch_size,
    max_seq_length,
    *,
    dataset_text_field="text",
    formatting_func=None,
    dataset_order="default",
    append_eos=True,
    completion_only_loss=None,
    assistant_only_loss=False,
    response_mask_fn=None,
    comm_group=None,
    require_replayable=False,
    repeat=True,
    distributed_pad_mode="cycle",
    expected_rows_per_pass=None,
    include_epoch=False,
    length_window_batches=1,
    window_seed=0,
    yield_host_staged=False,
    reject_mlx_valued=False,
    should_stop=None,
    width_policy=None,
):
    """Length-groups each window unless sequential or window 1; replay needs a fresh iter(source) per pass."""
    if dataset_order == "torch_randperm":
        raise ValueError(
            "Unsloth MLX: dataset_order='torch_randperm' is not supported for "
            "an unsized streaming text source."
        )
    if dataset_order not in (None, "default", "sequential"):
        raise ValueError(f"Unsupported MLX dataset_order: {dataset_order!r}")

    length_window = _validate_streaming_length_window(length_window_batches)
    if dataset_order == "sequential":
        # Sequential contract: exact source order, length grouping off.
        length_window = 1
    window_seed = _normalize_seed(window_seed)
    # Only multi-rank slicing needs cycle padding; other iterators must not retain a pass-long first batch.
    needs_padding_source = _distributed_rank_size(comm_group)[1] > 1

    prepared_view = (
        dataset if isinstance(dataset, _MLXIterableTokenizedDatasetView) else None
    )
    if prepared_view is not None:
        tokenizer = prepared_view._tokenizer
    source_dataset = _mlx_lazy_text_source(dataset)
    global_batch_size = _distributed_global_batch_size(batch_size, comm_group)
    state = {"reject_mlx_valued": True} if reject_mlx_valued else {}
    epoch = 0
    set_epoch = getattr(source_dataset, "set_epoch", None)

    def _set_epoch(value):
        if callable(set_epoch):
            set_epoch(value)

    def _resume_replay_error():
        return RuntimeError(
            "Unsloth MLX: this operation requires a replayable iterable text "
            "source; a one-shot iterator cannot be replayed deterministically."
        )

    def _exhaustion_error():
        return RuntimeError(
            "Unsloth MLX: one-shot streaming text source is exhausted and "
            "cannot be replayed. Use a replayable iterable or reduce max_steps."
        )

    if require_replayable and isinstance(source_dataset, Iterator):
        raise _resume_replay_error()

    _set_epoch(0)
    current_iterator = iter(source_dataset)
    cached_next_iterator = None
    try:
        replayable, cached_next_iterator = _probe_lazy_replayability(
            source_dataset, current_iterator, set_epoch,
            require_replayable, _resume_replay_error,
        )

        def _make_batch(local_items):
            if state.get("schema") == "raw" and state.get("label_state") is False:
                return _stage_text_batch_from_items(
                    [
                        None if item is None else item[0]
                        for item in local_items
                    ],
                    tokenizer,
                    max_seq_length,
                    host_valued=state.get("host_valued", True),
                    width_policy=width_policy,
                )
            return _stage_tokenized_text_batch(
                local_items,
                max_seq_length,
                pad_id=_mlx_text_pad_id(tokenizer),
                labels_expected=state.get("label_state"),
                host_valued=state.get("host_valued", True),
                width_policy=width_policy,
            )

        def _yield_value(local_items):
            staged = _make_batch(local_items)
            batch = staged if yield_host_staged else _finalize_text_batch(staged)
            return (batch, epoch) if include_epoch else batch

        while True:
            pending = []
            deferred_final = None
            padding_source = []
            yielded = False
            source_rows_seen = 0
            prepared_rows_seen = 0
            window_rows = []
            window_ordinal = 0

            def _flush_window():
                # Permute only the full chunks, so a partial chunk always emits last.
                nonlocal window_rows, window_ordinal, yielded
                if not window_rows:
                    return
                order = sorted(
                    range(len(window_rows)),
                    key=lambda i: (
                        _lazy_window_sort_key(window_rows[i], max_seq_length),
                        i,
                    ),
                )
                chunks = [
                    [window_rows[i] for i in order[start:start + global_batch_size]]
                    for start in range(0, len(order), global_batch_size)
                ]
                full = len(chunks)
                if chunks and len(chunks[-1]) < global_batch_size:
                    full -= 1
                emit = list(_window_batch_permutation(
                    window_seed, epoch, window_ordinal, full,
                )) + list(range(full, len(chunks)))
                window_ordinal += 1
                window_rows = []
                for chunk_index in emit:
                    # Release each chunk as emitted to stay within the window.
                    chunk = chunks[chunk_index]
                    chunks[chunk_index] = None
                    local_items = _rank_slice_distributed_batch(
                        chunk,
                        batch_size,
                        comm_group=comm_group,
                        pad_source=padding_source,
                        pad_mode=distributed_pad_mode,
                    )
                    chunk = None
                    yielded = True
                    yield _yield_value(local_items)
                    local_items = None

            def _tokenized_rows(source):
                if prepared_view is not None:
                    return prepared_view._iter_tokenized_rows(
                        source, state=state,
                    )
                return _iter_lazy_tokenized_text_rows(
                    source,
                    tokenizer,
                    dataset_text_field=dataset_text_field,
                    formatting_func=formatting_func,
                    append_eos=append_eos,
                    completion_only_loss=completion_only_loss,
                    assistant_only_loss=assistant_only_loss,
                    max_seq_length=max_seq_length,
                    response_mask_fn=response_mask_fn,
                    state=state,
                )

            def _exactly_one_prepared_row_per_source():
                nonlocal source_rows_seen
                for item in pass_source:
                    source_rows_seen += 1
                    if source_rows_seen > expected_rows_per_pass:
                        raise ValueError(
                            "Unsloth MLX: epoch training requires exactly one "
                            "trainable text row per declared source row. Use "
                            "max_steps when the source exceeds its declared length."
                        )
                    prepared = _tokenized_rows((item,))
                    missing = object()
                    first = next(prepared, missing)
                    extra = next(prepared, missing)
                    _close_mlx_owned_iterator(prepared)
                    if first is missing or extra is not missing:
                        raise ValueError(
                            "Unsloth MLX: epoch training requires exactly one "
                            "trainable text row per declared source row. Use "
                            "max_steps when rows expand or are filtered."
                        )
                    yield first

            def _stoppable(source):
                # Checked before each pull, so a stop costs no extra blocking read, and again after it.
                iterator = iter(source)
                while True:
                    if should_stop():
                        return
                    try:
                        source_item = next(iterator)
                    except StopIteration:
                        return
                    if should_stop():
                        return
                    yield source_item

            pass_source = (
                _stoppable(current_iterator)
                if should_stop is not None else current_iterator
            )
            row_iterator = (
                _exactly_one_prepared_row_per_source()
                if expected_rows_per_pass is not None
                else _tokenized_rows(pass_source)
            )
            rows_pending = iter(row_iterator)
            while True:
                if should_stop is not None and should_stop():
                    return
                try:
                    row = next(rows_pending)
                except StopIteration:
                    break
                prepared_rows_seen += 1
                if (
                    expected_rows_per_pass is not None
                    and (
                        source_rows_seen != prepared_rows_seen
                        or source_rows_seen > expected_rows_per_pass
                    )
                ):
                    raise ValueError(
                        "Unsloth MLX: epoch training requires exactly one "
                        "trainable text row per declared source row. Use "
                        "max_steps when rows expand or are filtered."
                    )
                if needs_padding_source and len(padding_source) < global_batch_size:
                    padding_source.append(row)
                pending.append(row)
                if len(pending) < global_batch_size:
                    continue
                if length_window > 1:
                    window_rows.extend(pending)
                    pending = []
                    if len(window_rows) >= length_window * global_batch_size and (
                        expected_rows_per_pass is None
                        or prepared_rows_seen < expected_rows_per_pass
                    ):
                        yield from _flush_window()
                    continue
                if (
                    expected_rows_per_pass is not None
                    and prepared_rows_seen == expected_rows_per_pass
                ):
                    deferred_final = pending
                    pending = []
                    continue
                local_items = _rank_slice_distributed_batch(
                    pending,
                    batch_size,
                    comm_group=comm_group,
                    pad_source=padding_source,
                    pad_mode=distributed_pad_mode,
                )
                yielded = True
                yield _yield_value(local_items)
                pending = []

            if should_stop is not None and should_stop():
                return  # cooperative stop: skip pass-end flush and validation
            if expected_rows_per_pass is not None and (
                source_rows_seen != expected_rows_per_pass
                or prepared_rows_seen != expected_rows_per_pass
            ):
                raise ValueError(
                    "Unsloth MLX: the streaming text source's declared length "
                    "does not match one trainable row per source row. Use "
                    "max_steps for filtered or expanding streams."
                )

            if length_window > 1:
                window_rows.extend(pending)
                pending = []
                yield from _flush_window()

            if deferred_final is not None:
                local_items = _rank_slice_distributed_batch(
                    deferred_final,
                    batch_size,
                    comm_group=comm_group,
                    pad_source=padding_source,
                    pad_mode=distributed_pad_mode,
                )
                yielded = True
                yield _yield_value(local_items)

            if pending:
                local_items = _rank_slice_distributed_batch(
                    pending,
                    batch_size,
                    comm_group=comm_group,
                    pad_source=padding_source,
                    pad_mode=distributed_pad_mode,
                )
                yielded = True
                yield _yield_value(local_items)

            exhausted_iterator = current_iterator
            current_iterator = None
            _close_mlx_owned_iterator(exhausted_iterator)
            if not yielded:
                raise ValueError(
                    "Unsloth MLX: streaming text source produced no trainable rows."
                )
            if not repeat:
                return
            if replayable is False:
                raise _exhaustion_error()
            epoch += 1
            _set_epoch(epoch)
            if cached_next_iterator is not None:
                current_iterator = cached_next_iterator
                cached_next_iterator = None
                del exhausted_iterator
                continue
            try:
                candidate = iter(source_dataset)
            except Exception as exc:
                if replayable is True:
                    raise RuntimeError(
                        "Unsloth MLX: replayable streaming text source failed to "
                        f"create an iterator for epoch {epoch}: {exc}"
                    ) from exc
                raise _exhaustion_error() from exc
            if candidate is exhausted_iterator:
                raise _exhaustion_error()
            current_iterator = candidate
            replayable = True
            del exhausted_iterator
    finally:
        active_iterator = current_iterator
        current_iterator = None
        replay_iterator = cached_next_iterator
        cached_next_iterator = None
        cleanup_iterators = (
            (active_iterator,)
            if replay_iterator is active_iterator
            else (active_iterator, replay_iterator)
        )
        # Suppress close errors here so they cannot replace an in-flight failure.
        for iterator in cleanup_iterators:
            try:
                _close_mlx_owned_iterator(iterator)
            except Exception:
                pass


def _pad_dispatched_text_batch(
    batch,
    target_size,
    *,
    pad_id,
    pad_mode,
    cycle_source=None,
):
    input_ids, lengths, labels = batch
    row_count = int(input_ids.shape[0])
    if row_count >= target_size:
        return input_ids[:target_size], lengths[:target_size], (
            None if labels is None else labels[:target_size]
        )
    if row_count == 0:
        raise ValueError("Unsloth MLX: cannot dispatch an empty text batch.")
    if pad_mode not in ("cycle", "empty"):
        raise ValueError(f"Unsupported distributed pad mode: {pad_mode!r}.")

    missing = target_size - row_count
    if pad_mode == "empty":
        padded_ids = mx.full(
            (missing, int(input_ids.shape[1])), int(pad_id), dtype=input_ids.dtype,
        )
        padded_lengths = mx.zeros(
            (missing, int(lengths.shape[1])), dtype=lengths.dtype,
        )
        padded_labels = (
            None
            if labels is None
            else mx.full(
                (missing, int(labels.shape[1])), -100, dtype=labels.dtype,
            )
        )
    else:
        source_ids, source_lengths, source_labels = cycle_source or batch
        if (labels is None) != (source_labels is None):
            raise ValueError(
                "Unsloth MLX: streaming text labels changed within one pass."
            )
        source_rows = int(source_ids.shape[0])
        indices = mx.array(
            [index % source_rows for index in range(missing)], dtype=mx.int32,
        )
        padded_ids = mx.take(source_ids, indices, axis=0)
        padded_lengths = mx.take(source_lengths, indices, axis=0)
        padded_labels = (
            None
            if source_labels is None
            else mx.take(source_labels, indices, axis=0)
        )

    width = max(int(input_ids.shape[1]), int(padded_ids.shape[1]))

    def _pad_width(value, fill):
        missing_width = width - int(value.shape[1])
        if missing_width <= 0:
            return value
        padding = mx.full(
            (int(value.shape[0]), missing_width), fill, dtype=value.dtype,
        )
        return mx.concatenate((value, padding), axis=1)

    input_ids = _pad_width(input_ids, int(pad_id))
    padded_ids = _pad_width(padded_ids, int(pad_id))
    if labels is not None:
        labels = _pad_width(labels, -100)
        padded_labels = _pad_width(padded_labels, -100)
    return (
        mx.concatenate((input_ids, padded_ids), axis=0),
        mx.concatenate((lengths, padded_lengths), axis=0),
        None
        if labels is None
        else mx.concatenate((labels, padded_labels), axis=0),
    )


def _iterate_dispatched_lazy_text_training_batches(
    dataset,
    tokenizer,
    batch_size,
    max_seq_length,
    *,
    comm_group,
    distributed_pad_mode="cycle",
    **kwargs,
):
    """Rank 0 alone reads the global unsharded stream and dispatches batches to all DDP ranks."""
    rank, world_size = _distributed_rank_size(comm_group)
    target_size = int(batch_size) * world_size
    if target_size <= 0:
        raise ValueError("batch_size must be positive for distributed batching.")
    if distributed_pad_mode not in ("cycle", "empty"):
        raise ValueError(
            f"Unsupported distributed pad mode: {distributed_pad_mode!r}."
        )

    owner_iterator = None
    owner_contract_error = None
    owner_tokenizer = tokenizer
    if rank == 0:
        try:
            if isinstance(dataset, _MLXIterableTokenizedDatasetView):
                owner_tokenizer = dataset._tokenizer
            source_distribution = getattr(
                _mlx_lazy_text_source(dataset), "_distributed", None,
            )
            if int(getattr(source_distribution, "world_size", 1)) > 1:
                owner_contract_error = ValueError(
                    "Unsloth MLX: distributed lazy text dispatch requires the "
                    "global unsharded Hugging Face iterable. Pass the source "
                    "before split_dataset_by_node(); MLX owns rank partitioning."
                )
        except BaseException as exc:
            # Defer even interrupts: peers block in the collective below until rank 0 broadcasts failure.
            owner_contract_error = exc
        owner_iterator = _iterate_lazy_text_training_batches(
            dataset,
            owner_tokenizer,
            target_size,
            max_seq_length,
            comm_group=None,
            distributed_pad_mode=distributed_pad_mode,
            include_epoch=True,
            **kwargs,
        )
    cycle_source = None
    cycle_epoch = None
    try:
        while True:
            owner_error = None
            epoch = 0
            rows = 0
            width = 0
            has_labels = 0
            status = 0
            # Drop the previous fetch before pulling, so two batches are never held alongside the window.
            owner_batch = input_ids = lengths = labels = None
            if rank == 0:
                try:
                    if owner_contract_error is not None:
                        raise owner_contract_error
                    owner_batch, epoch = next(owner_iterator)
                    if cycle_epoch != epoch:
                        cycle_epoch = epoch
                        cycle_source = owner_batch
                    owner_batch = _pad_dispatched_text_batch(
                        owner_batch,
                        target_size,
                        pad_id=_mlx_text_pad_id(owner_tokenizer),
                        pad_mode=distributed_pad_mode,
                        cycle_source=cycle_source,
                    )
                    input_ids, lengths, labels = owner_batch
                    rows = int(input_ids.shape[0])
                    width = int(input_ids.shape[1])
                    has_labels = int(labels is not None)
                    status = 1
                except StopIteration:
                    pass
                except BaseException as exc:
                    # Catch interrupts too: peers enter the all_sum below and would hang if rank 0 unwound past it.
                    owner_error = exc
                    status = -1

            metadata = mx.array(
                [status, rows, width, has_labels]
                if rank == 0 else [0, 0, 0, 0],
                dtype=mx.int32,
            )
            metadata = mx.distributed.all_sum(metadata, group=comm_group)
            mx.eval(metadata)
            status, rows, width, has_labels = (
                int(value) for value in metadata.tolist()
            )
            if status < 0:
                if owner_error is not None:
                    raise owner_error
                raise RuntimeError(
                    "Unsloth MLX: rank 0 failed while reading the global "
                    "streaming text source before batch dispatch."
                )
            if status == 0:
                return
            if rows != target_size or width <= 0:
                raise RuntimeError(
                    "Unsloth MLX: rank-0 streaming text dispatch produced "
                    f"invalid global batch shape ({rows}, {width})."
                )

            if rank != 0:
                input_ids = mx.zeros((rows, width), dtype=mx.int32)
                lengths = mx.zeros((rows, 2), dtype=mx.int32)
                labels = (
                    mx.zeros((rows, width), dtype=mx.int64)
                    if has_labels else None
                )
            input_ids = mx.distributed.all_sum(input_ids, group=comm_group)
            lengths = mx.distributed.all_sum(lengths, group=comm_group)
            if has_labels:
                labels = mx.distributed.all_sum(labels, group=comm_group)
                mx.eval(input_ids, lengths, labels)
            else:
                mx.eval(input_ids, lengths)
            yield (
                input_ids[rank:target_size:world_size],
                lengths[rank:target_size:world_size],
                None
                if labels is None
                else labels[rank:target_size:world_size],
            )
    finally:
        _close_mlx_owned_iterator(owner_iterator)


def _iterate_ordered_text_training_batches(dataset, tokenizer, batch_size,
                                           max_seq_length, seed=42,
                                           dataset_text_field="text",
                                           formatting_func=None,
                                           dataset_order="default",
                                           append_eos=True,
                                           comm_group=None):
    base_seed = _normalize_seed(seed)
    global_batch_size = _distributed_global_batch_size(batch_size, comm_group)

    def _yield_local_batch(chunk, pad_source):
        local_items = _rank_slice_distributed_batch(
            chunk,
            batch_size,
            comm_group=comm_group,
            pad_source=pad_source,
        )
        if local_items:
            return _make_text_batch_from_items(
                local_items,
                tokenizer,
                max_seq_length,
            )
        return None

    if hasattr(dataset, "__len__"):
        tokenized = list(_iter_tokenized_text_rows(
            dataset,
            tokenizer,
            dataset_text_field=dataset_text_field,
            formatting_func=formatting_func,
            append_eos=append_eos,
            max_seq_length=max_seq_length,
        ))
        if not tokenized:
            raise ValueError(
                "Unsloth MLX: streaming dataset produced no trainable text rows."
            )
        epoch = 0
        while True:
            indices = list(range(len(tokenized)))
            if dataset_order == "torch_randperm":
                order = _torch_randperm_order(len(tokenized), base_seed + epoch)
            elif dataset_order == "sequential":
                order = indices
            elif dataset_order in (None, "default"):
                indices = sorted(indices, key=lambda i: len(tokenized[i][0]))
                chunks = [
                    indices[i : i + global_batch_size]
                    for i in range(0, len(indices), global_batch_size)
                ]
                rng = np.random.default_rng(base_seed + epoch)
                for chunk_idx in rng.permutation(len(chunks)):
                    batch = _yield_local_batch(
                        [tokenized[i] for i in chunks[chunk_idx]],
                        tokenized,
                    )
                    if batch is not None:
                        yield batch
                epoch += 1
                continue
            else:
                raise ValueError(f"Unsupported MLX dataset_order: {dataset_order!r}")
            for start in range(0, len(order), global_batch_size):
                chunk = order[start : start + global_batch_size]
                batch = _yield_local_batch(
                    [tokenized[i] for i in chunk],
                    tokenized,
                )
                if batch is not None:
                    yield batch
            epoch += 1
        return

    if dataset_order == "torch_randperm":
        raise ValueError(
            "Unsloth MLX: dataset_order='torch_randperm' requires a sized "
            "streaming dataset so each epoch can be replayed deterministically."
        )
    if dataset_order not in (None, "default", "sequential"):
        raise ValueError(f"Unsupported MLX dataset_order: {dataset_order!r}")

    while True:
        pending = []
        yielded = False
        for row in _iter_tokenized_text_rows(
            dataset,
            tokenizer,
            dataset_text_field=dataset_text_field,
            formatting_func=formatting_func,
            append_eos=append_eos,
            max_seq_length=max_seq_length,
        ):
            pending.append(row)
            if len(pending) >= global_batch_size:
                batch = _yield_local_batch(pending, pending)
                if batch is not None:
                    yielded = True
                    yield batch
                pending = []
        if pending:
            batch = _yield_local_batch(pending, pending)
            if batch is not None:
                yielded = True
                yield batch
        if not yielded:
            raise ValueError(
                "Unsloth MLX: streaming dataset produced no trainable text rows. "
                "If resuming, use a replayable iterable rather than a one-shot iterator."
            )


def iterate_training_batches(dataset, tokenizer, batch_size, max_seq_length,
                             seed=42, dataset_text_field="text",
                             formatting_func=None, chat_template=None,
                             model_name=None, model_type=None,
                             append_eos=True, completion_only_loss=None,
                             assistant_only_loss=False, dataset_order="default",
                             comm_group=None, require_replayable=False,
                             response_mask_fn=None, repeat=True,
                             distributed_pad_mode="cycle",
                             expected_rows_per_pass=None,
                             length_window_batches=1,
                             prefetch_batches=0,
                             prefetch_skip_batches=0,
                             prefetch_control=None,
                             width_policy=None, on_skipped=None):
    """Yields (batch, lengths, labels)."""
    from mlx_lm.tuner.trainer import iterate_batches

    if _is_mlx_lazy_text_source(dataset):
        tokenizer = normalize_mlx_chat_template(
            tokenizer,
            chat_template=chat_template,
            model_name=model_name,
            model_type=model_type,
            is_vlm=False,
            strict=False,
        )
        lazy_batch_kwargs = dict(
            dataset_text_field=dataset_text_field,
            formatting_func=formatting_func,
            dataset_order=dataset_order,
            append_eos=append_eos,
            completion_only_loss=completion_only_loss,
            assistant_only_loss=assistant_only_loss,
            response_mask_fn=response_mask_fn,
            require_replayable=require_replayable,
            repeat=repeat,
            expected_rows_per_pass=expected_rows_per_pass,
            length_window_batches=length_window_batches,
            window_seed=seed,
            width_policy=width_policy,
        )
        prefetch_depth = _validate_streaming_prefetch(prefetch_batches)
        if prefetch_depth and _distributed_rank_size(comm_group)[1] == 1:
            prefetcher = _LazyTextPrefetcher(
                None,
                prefetch_depth,
                skip_batches=prefetch_skip_batches,
                on_skipped=on_skipped,
            )
            prefetcher._make_iterator = (
                lambda pf=prefetcher: _iterate_lazy_text_training_batches(
                    dataset, tokenizer, batch_size, max_seq_length,
                    comm_group=None, distributed_pad_mode=distributed_pad_mode,
                    yield_host_staged=True, reject_mlx_valued=True,
                    should_stop=pf._stop.is_set,
                    **lazy_batch_kwargs,
                )
            )
            if prefetch_control is not None:
                prefetch_control["prefetcher"] = prefetcher
            try:
                yield from prefetcher
            finally:
                prefetcher.close()
            return
        if _distributed_rank_size(comm_group)[1] > 1:
            yield from _iterate_dispatched_lazy_text_training_batches(
                dataset,
                tokenizer,
                batch_size,
                max_seq_length,
                comm_group=comm_group,
                distributed_pad_mode=distributed_pad_mode,
                **lazy_batch_kwargs,
            )
        else:
            yield from _iterate_lazy_text_training_batches(
                dataset,
                tokenizer,
                batch_size,
                max_seq_length,
                comm_group=comm_group,
                distributed_pad_mode=distributed_pad_mode,
                **lazy_batch_kwargs,
            )
        return

    dataset = _ensure_reiterable_text_dataset(dataset)
    tokenized, saw_pretokenized = _prepare_pretokenized_text_dataset(
        dataset,
        tokenizer=tokenizer,
        completion_only_loss=completion_only_loss,
        assistant_only_loss=assistant_only_loss,
    )
    if saw_pretokenized:
        yield from _iterate_tokenized_text_batches(
            tokenized,
            batch_size,
            max_seq_length,
            seed=seed,
            loop=True,
            pad_id=_mlx_text_pad_id(tokenizer),
        )
        return
    if assistant_only_loss:
        _validate_mlx_text_assistant_only_dataset(dataset)

    # Normalize once and keep the returned tokenizer: plain-text data with completion_only_loss=None
    # falls through the labeled block, so never normalize twice.
    tokenizer = normalize_mlx_chat_template(
        tokenizer,
        chat_template=chat_template,
        model_name=model_name,
        model_type=model_type,
        is_vlm=False,
        strict=False,
    )

    if completion_only_loss is not False or assistant_only_loss:
        tokenized = _prepare_labeled_text_dataset(
            dataset,
            tokenizer,
            dataset_text_field=dataset_text_field,
            formatting_func=formatting_func,
            append_eos=append_eos,
            completion_only_loss=completion_only_loss,
            assistant_only_loss=assistant_only_loss,
        )
        if tokenized:
            yield from _iterate_labeled_text_batches(
                tokenized,
                batch_size,
                max_seq_length,
                seed=seed,
                loop=True,
                pad_id=_mlx_text_pad_id(tokenizer),
            )
            return
        if assistant_only_loss:
            raise ValueError(
                "Unsloth MLX: assistant_only_loss=True produced no "
                "assistant-labeled text rows."
            )
        if completion_only_loss is True:
            raise ValueError(
                "Unsloth MLX: text completion_only_loss=True requires "
                "prompt/completion rows for streaming text training."
            )
        if _prompt_completion_formatter_conflict(
            dataset, formatting_func, completion_only_loss
        ):
            raise ValueError(
                "Unsloth MLX: a formatting_func was provided for a prompt/completion "
                "dataset, which drops the completion boundary needed for the default "
                "completion-only loss. Apply your formatting before passing the "
                "dataset, or set completion_only_loss=False."
            )

    if (
        _distributed_rank_size(comm_group)[1] <= 1
        and dataset_order in (None, "default")
    ):
        ds = _prepare_dataset(
            dataset, tokenizer, dataset_text_field, formatting_func,
            chat_template=None,
            model_name=model_name,
            model_type=model_type,
            append_eos=append_eos,
        )

        for batch, lengths_info in iterate_batches(
            ds, batch_size, max_seq_length,
            loop=True,
            seed=seed,
        ):
            max_length = int(mx.max(lengths_info[:, 1]).item())
            batch = batch[:, :max_length]
            yield batch, lengths_info, None
        return

    yield from _iterate_ordered_text_training_batches(
        dataset,
        tokenizer,
        batch_size,
        max_seq_length,
        seed=seed,
        dataset_text_field=dataset_text_field,
        formatting_func=formatting_func,
        dataset_order=dataset_order,
        append_eos=append_eos,
        comm_group=comm_group,
    )


def _inherit_target_permissions(tmp_file, target):
    """Copy the target's mode and group to the temp file, else os.replace may widen 0600 to 0644 or change group."""
    try:
        info = os.stat(str(target))
    except OSError:
        return  # First save, or an unreadable target; the umask default stands.
    try:
        # Group before mode: chown clears the setgid bit on some systems.
        os.chown(str(tmp_file), -1, info.st_gid)
    except (OSError, AttributeError):
        pass  # Not a member of that group, a filesystem without ownership, or Windows (no os.chown).
    try:
        os.chmod(str(tmp_file), info.st_mode & 0o7777)
    except OSError:
        pass


def _save_adapter_artifacts(model, path, tensors, adapter_config=None):
    # mlx-lm reload fails on adapter_config.json without adapters.safetensors beside it.
    if not tensors:
        raise ValueError(
            "Unsloth: _save_adapter_artifacts() requires non-empty "
            "tensors; use save_lora_adapters() or "
            "save_trainable_adapters() at the public entry point."
        )
    _fs_map = dict(getattr(model, "_unsloth_full_state_modules", None) or {})
    if _fs_map:
        _by_name = dict(model.named_modules())
        tensors = dict(tensors)
        for _p in sorted(_fs_map):
            _module = _by_name.get(_p)
            if _module is None:
                raise ValueError(
                    f"Unsloth MLX: full-state module {_p!r} was recorded at "
                    "adapter attach but no longer exists in the model tree; "
                    "refusing to write an artifact that cannot restore it."
                )
            _prefix, _source = _p, _module
            if hasattr(_module, "lora_a"):
                for _inner in ("embedding", "linear"):
                    _in = getattr(_module, _inner, None)
                    if _in is not None and hasattr(_in, "parameters"):
                        _prefix, _source = f"{_p}.{_inner}", _in
                        break
            if isinstance(_source, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
                raise ValueError(
                    f"Unsloth MLX: full-state module {_p!r} was quantized "
                    "after adapter attach; its packed tensors cannot be "
                    "persisted as module state. Keep it unquantized."
                )
            _found = False
            for _tname in ("weight", "bias"):
                _live = getattr(_source, _tname, None)
                if isinstance(_live, mx.array):
                    if "float" not in str(_live.dtype).lower():
                        raise ValueError(
                            f"Unsloth MLX: full-state module {_p!r} holds "
                            f"non-floating {_tname} ({_live.dtype}); keep it "
                            "unquantized to persist it as module state."
                        )
                    tensors.setdefault(f"{_prefix}.{_tname}", _live)
                    _found = True
            if not _found:
                raise ValueError(
                    f"Unsloth MLX: full-state module {_p!r} carries no "
                    "weight/bias arrays to persist (it may have been "
                    "quantized after attach); refusing a partial artifact."
                )
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    # mx.load() arrays stay file-backed, so saving over their source file truncates them mid-read (mlx 0.32.1).
    target = path / "adapters.safetensors"
    mx.eval(*tensors.values())
    tmp_file = target.with_name(f"{target.stem}.tmp{target.suffix}")
    try:
        precreate_private_temp(tmp_file, target)
        mx.save_safetensors(str(tmp_file), tensors)
        _inherit_target_permissions(tmp_file, target)
        os.replace(tmp_file, target)
    except BaseException:
        tmp_file.unlink(missing_ok=True)
        raise

    adapter_config = _enrich_mlx_adapter_config(model, adapter_config or {})
    # After the new weights are in place: an interrupt here loses neither LoRA.
    if _holds_peft_adapter(path):
        _move_aside_lora_adapter(path, "earlier_peft_adapter", keep="adapters.safetensors")
    if adapter_config:
        with open(path / "adapter_config.json", "w", encoding="utf-8") as f:
            json.dump(adapter_config, f, indent=2)


class LoRAPointwiseConv2d(nn.Module):

    @staticmethod
    def supports(module):
        return (type(module) is nn.Conv2d and module.groups == 1
                and module.weight.shape[1:3] == (1, 1))

    @staticmethod
    def from_base(base, r=8, scale=1.0, dropout=0.0):
        if not LoRAPointwiseConv2d.supports(base):
            raise ValueError("LoRA requires a plain, ungrouped 1x1 Conv2d.")
        module = LoRAPointwiseConv2d()
        module.conv = base
        module.scale = scale
        module.dropout = nn.Dropout(dropout)
        width = base.weight.shape[-1]
        bound = 1 / math.sqrt(width)
        module.lora_a = mx.random.uniform(low=-bound, high=bound, shape=(width, r))
        module.lora_b = mx.zeros((r, base.weight.shape[0]))
        return module

    def __call__(self, x):
        y = self.conv(x)
        weight = (self.lora_a @ self.lora_b).T[:, None, None, :].astype(x.dtype)
        delta = mx.conv2d(
            self.dropout(x), weight, self.conv.stride, self.conv.padding,
            self.conv.dilation, self.conv.groups,
        )
        return y + (self.scale * delta).astype(y.dtype)

    def fuse(self):
        conv = copy.deepcopy(self.conv)
        delta = (self.lora_a @ self.lora_b).T[:, None, None, :]
        conv.weight = conv.weight + (self.scale * delta).astype(conv.weight.dtype)
        return conv


# mlx-vlm's, and mlx-lm's from 0.32.1: the same layers and rotation, under different names.
_HADAMARD_PACK_MODULES = (
    "mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35",
    "mlx_lm.models.prism_hadamard_qwen35",
)


def _hadamard_pack_modules():
    modules = (sys.modules.get(name) for name in _HADAMARD_PACK_MODULES)
    return tuple(module for module in modules
                 if isinstance(getattr(module, "HadamardQuantizedLinear", None), type))


def _is_hadamard_packed_linear(module):
    # Exact type: the packed embedding subclasses the linear.
    return any(type(module) is pack.HadamardQuantizedLinear for pack in _hadamard_pack_modules())


def _hadamard_rotate(layer, x, inverse=False):
    pack = sys.modules[type(layer).__module__]
    rotate = getattr(pack, "hadamard_transform", None) or pack.hadamard_rotate
    return rotate(x, layer.block, layer.signs, inverse=inverse)


def _hadamard_dense_weight(layer):
    """The float32 dense weight a Hadamard-packed layer encodes, in the unrotated basis."""
    weight = mx.dequantize(
        layer.weight, layer.scales, layer.biases,
        group_size=layer.group_size, bits=layer.bits, mode=getattr(layer, "mode", "affine"),
    ).astype(mx.float32)
    if layer.block:
        weight = _hadamard_rotate(layer, weight, inverse=True)
    return weight


def _unpack_hadamard_modules(model):
    packs = _hadamard_pack_modules()
    linears = tuple(pack.HadamardQuantizedLinear for pack in packs)
    embeddings = tuple(pack.HadamardQuantizedEmbedding for pack in packs)
    if not packs:
        return False
    dense = []
    for name, module in model.named_modules():
        if not isinstance(module, linears):
            continue
        weight = _hadamard_dense_weight(module).astype(module.scales.dtype)
        rows, width = weight.shape
        if isinstance(module, embeddings):
            layer = nn.Embedding(rows, width)
        else:
            layer = nn.Linear(width, rows, bias=False)
        layer.weight = weight
        dense.append((name, layer))
    if dense:
        model.update_modules(mlx.utils.tree_unflatten(dense))
    return bool(dense)


def _scaled_switch_linear_class(module):
    if type(module).__module__.startswith("mlx_vlm."):
        from mlx_vlm.models.switch_layers import SwitchLinear
        return SwitchLinear
    from mlx_lm.models.switch_layers import SwitchLinear
    return SwitchLinear


def _scaled_quantized_weight_components(module):
    scale_name = getattr(module, "_scale_name", None) or next(
        (key for key in ("weight_scale_2", "weight_global_scale")
         if getattr(module, key, None) is not None),
        None,
    )
    packed = getattr(module, "weight", None)
    if scale_name is None or getattr(module, "scales", None) is None or getattr(packed, "dtype", None) != mx.uint32:
        return None
    base_weight = mx.dequantize(
        packed, module.scales, getattr(module, "biases", None),
        module.group_size, module.bits, module.mode, dtype=mx.float32,
    )
    scale = getattr(module, scale_name).astype(mx.float32)
    if scale.size > 1:
        scale = scale.reshape(*base_weight.shape[:-2], -1, 1)
    weight = base_weight / scale if scale_name == "weight_global_scale" else base_weight * scale
    pre = getattr(module, "pre_quant_scale", None)
    if pre is not None:
        pre = pre.astype(mx.float32)
        pre = pre.reshape(*pre.shape[:-1], 1, pre.shape[-1]) if pre.ndim > 1 else pre
        weight = weight * pre
    return base_weight, weight, scale_name, scale, pre


def _packed_only_experts():
    """mlx-vlm can only build Mistral 5 experts packed: a dense copy could not be loaded again."""
    return getattr(sys.modules.get("mlx_vlm.models.mistral5.language"), "PackedExperts", ())


def _packed_only_modules(model):
    packed = _packed_only_experts()
    return {id(experts[name]) for _, experts in model.named_modules() if isinstance(experts, packed) for name in ("fc1", "fc2")}


def _dense_quantized_modules_mlx_lm_skips(model):
    """Dequantize the global-scale NVFP4, mlx-vlm switch and latent attention layers that mlx-lm's dequantize_model skips."""
    vlm_switch = getattr(sys.modules.get("mlx_vlm.models.switch_layers"), "QuantizedSwitchLinear", None)
    vlm_switch = vlm_switch if isinstance(vlm_switch, type) else ()
    mla = sys.modules.get("mlx_lm.models.mla")
    latent = getattr(mla, "QuantizedMultiLinear", ())
    kept = _packed_only_modules(model)
    dense = []
    for name, module in model.named_modules():
        if id(module) in kept:
            continue
        components = _scaled_quantized_weight_components(module)
        if components is not None:
            weight = components[1].astype(mx.bfloat16)
        elif isinstance(module, (vlm_switch, latent)) and getattr(module.weight, "dtype", None) == mx.uint32:
            weight = mx.dequantize(module.weight, module.scales, getattr(module, "biases", None),
                                   module.group_size, module.bits, module.mode)
        else:
            continue
        bias = getattr(module, "bias", None)
        if hasattr(module, "num_embeddings"):
            layer = nn.Embedding(*weight.shape)
        elif isinstance(module, latent):
            layer = mla.MultiLinear(weight.shape[2], weight.shape[1], weight.shape[0])
        elif weight.ndim == 3:
            switch_cls = _scaled_switch_linear_class(module)
            layer = switch_cls(weight.shape[2], weight.shape[1], weight.shape[0], bias=bias is not None)
        else:
            layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
        layer.weight = weight
        if bias is not None:
            layer.bias = bias
        dense.append((name, layer))
    if dense:
        model.update_modules(mlx.utils.tree_unflatten(dense))
    return bool(dense)


# Pack-only keys; with the layers unpacked the tree is plain mlx-vlm Qwen3.5.
_HADAMARD_PACK_CONFIG_KEYS = frozenset({
    "schema_version", "base_model_type", "tensor_namespace", "gdn_activation_layout",
    "modules", "requires_runtime", "hadamard_config", "components",
})


def _dense_hadamard_pack_config(config):
    config = {k: v for k, v in config.items() if k not in _HADAMARD_PACK_CONFIG_KEYS}
    config["model_type"] = "qwen3_5"
    # The pack ships no `architectures`; GGUF conversion dispatches on it.
    config["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    return config


class LoRAHadamardLinear(nn.Module):
    """The base rotates its own input: the adapter reads the unrotated activation, fuse rotates back."""

    @staticmethod
    def supports(module):
        return _is_hadamard_packed_linear(module)

    @staticmethod
    def from_base(linear, r=8, dropout=0.0, scale=20.0):
        if not LoRAHadamardLinear.supports(linear):
            raise ValueError("LoRA requires a HadamardQuantizedLinear.")
        output_dims, packed_dims = linear.weight.shape
        input_dims = packed_dims * 32 // linear.bits
        module = LoRAHadamardLinear()
        module.linear = linear
        module.dropout = nn.Dropout(p=dropout)
        module.scale = scale
        bound = 1 / math.sqrt(input_dims)
        module.lora_a = mx.random.uniform(low=-bound, high=bound, shape=(input_dims, r))
        module.lora_b = mx.zeros((r, output_dims))
        return module

    def __call__(self, x):
        y = self.linear(x)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(x.dtype)

    def fuse(self, dequantize=False):
        if not dequantize:
            raise ValueError(
                "Unsloth: merging LoRA back into 2-bit Hadamard-packed weights discards the adapter. "
                "Save with save_method='merged_16bit', or keep the LoRA adapter."
            )
        linear = self.linear
        weight = _hadamard_dense_weight(linear) + (self.scale * self.lora_b.T) @ self.lora_a.T
        output_dims, input_dims = weight.shape
        fused = nn.Linear(input_dims, output_dims, bias=False)
        fused.weight = weight.astype(linear.scales.dtype)
        return fused


def _vlm_nvfp4_types():
    mod = sys.modules.get("mlx_vlm.quantization.nvfp4")
    if mod is None:
        return ()
    return tuple(
        t for t in (
            getattr(mod, "ScaledQuantizedLinear", None),
            getattr(mod, "ScaledQuantizedSwitchLinear", None),
        )
        if isinstance(t, type)
    )


_NVFP4_MAX = 6.0 * 448.0


def _fuse_scaled_quantized(linear, delta, dequantize):
    base_weight, effective_weight, scale_name, scale, pre = _scaled_quantized_weight_components(linear)
    bias = getattr(linear, "bias", None)
    delta = delta.astype(mx.float32)
    if dequantize:
        weight = (effective_weight + delta).astype(mx.bfloat16)
    else:
        ws2 = scale_name == "weight_scale_2"
        # Grow the global scale only where the merge passes NVFP4's 6 * 448 (or it is 0); else keep it bit-exact.
        target = base_weight * (scale if ws2 else 1 / scale) + (delta / pre if pre is not None else delta)
        need = mx.abs(target).max(axis=-1, keepdims=True) / _NVFP4_MAX
        need = need.max() if scale.size == 1 else need.max(axis=-2, keepdims=True) if scale.shape[-2] == 1 else need
        stored = getattr(linear, scale_name)
        grow = need > (scale if ws2 else 1 / scale)
        new_scale = mx.where(grow, need if ws2 else 1 / mx.where(grow, need, 1), scale).astype(stored.dtype)
        used = new_scale.astype(mx.float32)
        weight = mx.where(used > 0, target / mx.where(used > 0, used, 1), 0) if ws2 else target * used
        global_scale = new_scale.reshape(stored.shape)
    is_switch = weight.ndim == 3
    layer = (
        _scaled_switch_linear_class(linear)(weight.shape[2], weight.shape[1], weight.shape[0], bias=bias is not None)
        if is_switch
        else nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    )
    layer.weight = weight
    if bias is not None:
        layer.bias = bias
    if dequantize:
        return layer
    quantized = (
        layer.to_quantized(group_size=linear.group_size, bits=linear.bits, mode=linear.mode)
        if is_switch
        else nn.QuantizedLinear.from_linear(layer, linear.group_size, linear.bits, mode=linear.mode)
    )
    pre_quant_scale = getattr(linear, "pre_quant_scale", None)
    extra = (pre_quant_scale,) if pre_quant_scale is not None else ()
    return type(linear)(quantized, global_scale, scale_name, *extra)


class LoRAScaledQuantizedLinear(nn.Module):
    @staticmethod
    def supports(module):
        types = _vlm_nvfp4_types()
        return (
            len(types) == 2
            and isinstance(module, types[0])
            and not isinstance(module, types[1])
            and not getattr(module, "_quantize_activations", False)
        )

    @staticmethod
    def from_base(linear, r=8, dropout=0.0, scale=20.0):
        if not LoRAScaledQuantizedLinear.supports(linear):
            raise ValueError("LoRA requires a non-activation-quantized ScaledQuantizedLinear.")
        output_dims = linear.weight.shape[0]
        input_dims = linear.scales.shape[-1] * linear.group_size
        module = LoRAScaledQuantizedLinear()
        module.linear = linear
        module.dropout = nn.Dropout(p=dropout)
        module.scale = scale
        bound = 1 / math.sqrt(input_dims)
        module.lora_a = mx.random.uniform(low=-bound, high=bound, shape=(input_dims, r))
        module.lora_b = mx.zeros((r, output_dims))
        return module

    def __call__(self, x):
        y = self.linear(x)
        z = (self.dropout(x) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(x.dtype)

    def fuse(self, dequantize=False):
        delta = (self.scale * self.lora_b.T) @ self.lora_a.T
        return _fuse_scaled_quantized(self.linear, delta, dequantize)


class LoRAScaledQuantizedSwitchLinear(nn.Module):
    @staticmethod
    def supports(module):
        types = _vlm_nvfp4_types()
        return (
            len(types) == 2
            and isinstance(module, types[1])
            and not getattr(module, "_quantize_activations", False)
        )

    @staticmethod
    def from_base(linear, r=8, dropout=0.0, scale=20.0):
        if not LoRAScaledQuantizedSwitchLinear.supports(linear):
            raise ValueError("LoRA requires a non-activation-quantized ScaledQuantizedSwitchLinear.")
        input_dims = linear.input_dims
        output_dims = linear.output_dims
        num_experts = linear.num_experts
        module = LoRAScaledQuantizedSwitchLinear()
        module.linear = linear
        module.dropout = nn.Dropout(p=dropout)
        module.scale = scale
        module.num_experts = num_experts
        bound = 1 / math.sqrt(input_dims)
        module.lora_a = mx.random.uniform(low=-bound, high=bound, shape=(num_experts, r, input_dims))
        module.lora_b = mx.zeros((num_experts, output_dims, r))
        return module

    def __call__(self, x, indices, sorted_indices=False):
        y = self.linear(x, indices, sorted_indices=sorted_indices)
        z = mx.gather_mm(
            self.dropout(x),
            self.lora_a.swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        z = mx.gather_mm(
            z,
            self.lora_b.swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )
        return y + (self.scale * z).astype(x.dtype)

    def fuse(self, dequantize=False):
        delta = (self.scale * self.lora_b) @ self.lora_a
        return _fuse_scaled_quantized(self.linear, delta, dequantize)


def _extract_mlx_lora_parameters(model):
    rank, scale, dropout = 8, 1.0, 0.0
    for _, m in iter_mlx_lora_modules(model):
        a_tensor = m.lora_a
        a_shape = tuple(getattr(a_tensor, "shape", ()))
        # Switch LoRA layouts vary across mlx-lm versions, but lora_b's last axis is always rank.
        b_tensor = getattr(m, "lora_b", None)
        b_shape = tuple(getattr(b_tensor, "shape", ())) if b_tensor is not None else ()
        if hasattr(m, "num_experts") and len(b_shape) >= 3:
            rank = int(b_shape[-1])
        elif len(a_shape) >= 3:
            rank = int(a_shape[-2])
        elif len(a_shape) >= 2:
            rank = int(a_shape[-1])
        scale = getattr(m, "scale", 1.0)

        dropout = _read_mlx_lora_dropout(m)
        break
    return rank, scale, dropout


def iter_mlx_lora_modules(model):
    """mlx-lm reload only recreates wrappers with lowercase lora_a / lora_b."""
    for module_name, module in model.named_modules():
        if hasattr(module, "lora_a") and hasattr(module, "lora_b"):
            yield module_name, module


def is_mlx_dora_module(module):
    """Class-name gated: a LoRA wrapper with an unrelated ``m`` is not DoRA."""
    return hasattr(module, "m") and type(module).__name__.startswith("DoRA")


def collect_mlx_lora_adapter_tensors(model):
    """Anchored on modules so that names like router.lora_gate.weight are not exported."""
    parameters = dict(mlx.utils.tree_flatten(model.parameters()))
    adapter_keys = set()
    for module_name, module in iter_mlx_lora_modules(model):
        prefix = f"{module_name}." if module_name else ""
        adapter_keys.add(f"{prefix}lora_a")
        adapter_keys.add(f"{prefix}lora_b")
        adapter_keys.add(f"{prefix}lora_a.weight")
        adapter_keys.add(f"{prefix}lora_b.weight")
        if is_mlx_dora_module(module):
            adapter_keys.add(f"{prefix}m")
    return {name: value for name, value in parameters.items() if name in adapter_keys}


# Reload-leaked wrapped base tensors, dropped from adapter saves; .linear.bias and .bias stay trainable.
_LORA_WRAPPED_BASE_SUFFIXES = (
    ".weight",
    ".scales",
    ".biases",
    ".linear.weight",
    ".linear.scales",
    ".linear.biases",
    ".linear.weight_scale_2",
    ".linear.weight_global_scale",
    ".linear.pre_quant_scale",
    ".embedding.weight",
    ".embedding.scales",
    ".embedding.biases",
)

# A root-level LoRA wrapper has an empty module prefix, so suffix matching alone cannot work.
_ROOT_LORA_WRAPPED_BASE_KEYS = frozenset({
    "weight", "scales", "biases",
    "linear.weight", "linear.scales", "linear.biases",
    "linear.weight_scale_2", "linear.weight_global_scale", "linear.pre_quant_scale",
    "embedding.weight", "embedding.scales", "embedding.biases",
})


def _is_base_tensor_inside_lora_module(
    key, lora_module_prefixes, has_root_lora_module=False,
):
    matches_prefix = lora_module_prefixes and any(
        key.startswith(p) for p in lora_module_prefixes
    )
    if matches_prefix:
        return key.endswith(_LORA_WRAPPED_BASE_SUFFIXES)
    if has_root_lora_module:
        return key in _ROOT_LORA_WRAPPED_BASE_KEYS
    return False


def save_trainable_adapters(model, path, adapter_config=None):
    """Save trainable parameters plus all LoRA tensors, frozen or not, without wrapped base weights."""
    refuse_released_vision(model, "saving", whole_model=False)
    _reject_mixed_lora_dora(model)
    trainable = dict(mlx.utils.tree_flatten(model.trainable_parameters()))
    adapter_tensors = collect_mlx_lora_adapter_tensors(model)
    _lora_module_names = [name for name, _ in iter_mlx_lora_modules(model)]
    lora_module_prefixes = tuple(f"{name}." for name in _lora_module_names if name)
    has_root_lora_module = any(name == "" for name in _lora_module_names)

    tensors = dict(adapter_tensors)
    for key, value in trainable.items():
        if key in adapter_tensors:
            continue
        if _is_base_tensor_inside_lora_module(
            key, lora_module_prefixes, has_root_lora_module,
        ):
            continue
        tensors[key] = value

    if not tensors:
        raise ValueError(
            "Unsloth: save_trainable_adapters() found no trainable or LoRA "
            "parameters to save. The model may be fully frozen without LoRA."
        )
    _save_adapter_artifacts(model, path, tensors, adapter_config=adapter_config)


def save_optimizer_state(optimizer, path):
    import os
    os.makedirs(path, exist_ok=True)
    flat = dict(mlx.utils.tree_flatten(optimizer.state))
    target = f"{path}/optimizer_state.safetensors"
    # The state may be file-backed by the target: evaluate it and write beside the target, then replace.
    if flat:
        mx.eval(*flat.values())
    # mx.save_safetensors appends .safetensors to any path lacking it, so the temp name must end in it.
    tmp_target = f"{path}/optimizer_state.tmp.safetensors"
    try:
        precreate_private_temp(tmp_target, target)
        if hasattr(optimizer, "group_size") and hasattr(optimizer, "bits"):
            metadata = {
                "quantized_moment_group_size" : str(optimizer.group_size),
                "quantized_moment_bits"       : str(optimizer.bits),
            }
            try:
                mx.save_safetensors(tmp_target, flat, metadata = metadata)
            except TypeError:
                # backend without metadata support
                mx.save_safetensors(tmp_target, flat)
        else:
            mx.save_safetensors(tmp_target, flat)
        _inherit_target_permissions(tmp_target, target)
        os.replace(tmp_target, target)
    except BaseException:
        try:
            os.remove(tmp_target)
        except OSError:
            pass
        raise


def load_optimizer_state(optimizer, path):
    from .optimizers_quantized import (
        state_has_quantized_moments,
        unpack_quantized_moments,
    )

    state_path = f"{path}/optimizer_state.safetensors"
    # Loading twice would keep two copies of a multi-GB checkpoint live; the torch shim returns a bare dict.
    metadata = {}
    try:
        loaded = mx.load(state_path, return_metadata=True)
    except TypeError:
        loaded = mx.load(state_path)
    if isinstance(loaded, tuple) and len(loaded) == 2:
        flat, metadata = loaded
    else:
        flat = loaded
    state = mlx.utils.tree_unflatten(list(flat.items()))

    if state_has_quantized_moments(state):
        saved_group = int((metadata or {}).get(
            "quantized_moment_group_size", getattr(optimizer, "group_size", 64),
        ))
        saved_bits = int((metadata or {}).get(
            "quantized_moment_bits", getattr(optimizer, "bits", 8),
        ))
        if not hasattr(optimizer, "group_size"):
            # Resuming an 8-bit checkpoint into a plain optimizer.
            state = unpack_quantized_moments(state, saved_group, saved_bits)
        elif (optimizer.group_size, optimizer.bits) != (saved_group, saved_bits):
            print(
                f"Unsloth: optimizer checkpoint packs its first moment with "
                f"group_size={saved_group}, bits={saved_bits}; adopting those over "
                f"group_size={optimizer.group_size}, bits={optimizer.bits}."
            )
            optimizer.group_size, optimizer.bits = saved_group, saved_bits

    optimizer.state = state


def save_trainer_state(trainer_state, path):
    import json
    import os
    os.makedirs(path, exist_ok=True)
    with open(f"{path}/trainer_state.json", "w") as f:
        json.dump(trainer_state, f, indent=2)


def load_trainer_state(path):
    import json
    with open(f"{path}/trainer_state.json", "r") as f:
        return json.load(f)


def _reject_mixed_lora_dora(model):
    has_dora = has_plain = False
    for _name, _module in model.named_modules():
        if hasattr(_module, "lora_a") and hasattr(_module, "lora_b"):
            if type(_module).__name__.startswith("DoRA"):
                has_dora = True
            else:
                has_plain = True
    if has_dora and has_plain:
        raise ValueError(
            "Unsloth MLX: this model mixes plain-LoRA and DoRA wrappers; the "
            "adapter format records one fine_tune_type, so a mixed save would "
            "reload every module as DoRA."
        )


def _lora_module_types(model):
    from mlx_lm.tuner.dora import DoRALinear
    from mlx_lm.tuner.lora import LoRALinear

    wrapped = {}
    for name, module in model.named_modules():
        if not (hasattr(module, "lora_a") and hasattr(module, "lora_b")):
            continue
        base_linear = getattr(module, "linear", None)
        module_type = type(module)
        if getattr(module_type, "_unsloth_mlx_qat_active", False):
            module_type = module_type.__base__  # QAT forward subclass, see mlx/qat.py
        if (
            module_type is LoRALinear or module_type is DoRALinear
        ) and type(base_linear) in (nn.Linear, nn.QuantizedLinear):
            wrapped[name] = "linear"
        else:
            _base = (
                base_linear if base_linear is not None
                else getattr(module, "embedding", None)
            )
            wrapped[name] = f"unsupported:{type(module).__name__}" + (
                f" wrapping {type(_base).__name__}" if _base is not None else ""
            )
    in_stack = re.compile(r"^model\.layers\.\d+\.")
    # mlx-vlm text decoder; the PEFT converter maps it to the model family's transformers path or refuses it.
    vlm_text_stack = re.compile(r"^language_model\.model\.layers\.\d+\.")
    unsupported = {
        n: t.split(":", 1)[1]
        for n, t in wrapped.items() if t.startswith("unsupported:")
    }
    supported = {
        n: t for n, t in wrapped.items() if not t.startswith("unsupported:")
    }
    mirrored_layout = supported and not unsupported and all(
        in_stack.match(name) or name == "lm_head" for name in supported
    )
    if not mirrored_layout:
        supported = {
            n: t for n, t in supported.items()
            if in_stack.match(n) or vlm_text_stack.match(n)
        }
    return supported, unsupported


def save_lora_adapters(model, path, adapter_config=None, adapter_format="mlx"):
    """adapter_format is mlx or peft (HF layout); vLLM cannot load per-module rank/alpha."""
    refuse_released_vision(model, "saving", whole_model=False)
    if adapter_format not in ("mlx", "peft"):
        raise ValueError(
            f"Unsloth MLX: adapter_format={adapter_format!r}; expected "
            "'mlx' or 'peft'."
        )
    if adapter_format == "peft":
        module_types, unsupported = _lora_module_types(model)
        if unsupported:
            preview = "; ".join(
                f"{n} ({t})" for n, t in list(unsupported.items())[:5]
            )
            raise ValueError(
                "Unsloth MLX: this model carries LoRA wrappers that plain "
                f"PEFT format cannot represent ({preview}); PEFT export is "
                "not possible for it."
            )
        from unsloth_zoo.mlx.peft_interop import _OUTPUT_HEAD_LEAF_NAMES, _leaf_in
        _fs_map = dict(getattr(model, "_unsloth_full_state_modules", None) or {})
        _named = dict(model.named_modules())
        _m2s_emb = sorted(
            p for p, o in _fs_map.items()
            if o == "modules_to_save"
            and (
                isinstance(
                    _named.get(p), (nn.Embedding, nn.QuantizedEmbedding)
                )
                or _leaf_in(p, _OUTPUT_HEAD_LEAF_NAMES)
            )
        )
        if _m2s_emb and _model_ties_output_to_embedding(model):
            from unsloth_zoo.mlx.peft_interop import _TIED_FULL_STATE_REASON
            raise ValueError(
                f"Unsloth MLX: {_m2s_emb} carry {_TIED_FULL_STATE_REASON}."
            )
        _dropouts = set()
        for _name, _module in model.named_modules():
            if _name in module_types:
                _dropouts.add(round(_get_mlx_dropout_probability(
                    getattr(_module, "dropout", None)
                ), 6))
        if len(_dropouts) > 1:
            raise ValueError(
                "Unsloth MLX: modules carry different lora_dropout values "
                f"({sorted(_dropouts)}); PEFT format has no per-module "
                "dropout. Unify dropout before exporting."
            )
    _reject_mixed_lora_dora(model)
    adapter_tensors = collect_mlx_lora_adapter_tensors(model)
    if not adapter_tensors:
        raise ValueError(
            "Unsloth: no MLX LoRA adapter tensors were found to save. "
            "The model may have no LoRA layers, or adapters may have been "
            "merged. Use save_trainable_adapters() to checkpoint non-LoRA "
            "trainable state instead."
        )
    if adapter_format == "mlx":
        _save_adapter_artifacts(
            model, path, adapter_tensors, adapter_config=adapter_config
        )
        return
    import tempfile
    from unsloth_zoo.mlx.peft_interop import convert_mlx_dir_to_peft
    scratch = tempfile.mkdtemp(prefix="unsloth_mlx_adapter_")
    scratch_dir = os.path.join(scratch, "mlx")
    try:
        _save_adapter_artifacts(
            model, scratch_dir, adapter_tensors, adapter_config=adapter_config
        )
        convert_mlx_dir_to_peft(
            scratch_dir, path, module_types=module_types,
            model_type=(
                _config_get(getattr(model, "config", None), "model_type")
                or getattr(model, "model_type", None)
            ),
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _model_ties_output_to_embedding(model, by_name=None):
    flag = getattr(
        getattr(model, "args", None), "tie_word_embeddings", None,
    )
    if flag is None:
        config = getattr(model, "_config", None)
        if isinstance(config, dict):
            text_config = config.get("text_config")
            for scope in (
                text_config if isinstance(text_config, dict) else {},
                config,
            ):
                if "tie_word_embeddings" in scope:
                    flag = bool(scope["tie_word_embeddings"])
                    break
    if flag is True:
        return True
    if by_name is None:
        by_name = dict(model.named_modules())
    # No head module means tied, even if declared False; bare 'output' counts only at root (attention reuses it).
    return not any(
        name in ("lm_head", "output", "embed_out")
        or name.endswith(".lm_head")
        or name.endswith(".embed_out")
        for name in by_name
    )


def _full_state_base_module(module):
    if hasattr(module, "lora_a"):
        for inner in ("embedding", "linear"):
            candidate = getattr(module, inner, None)
            if candidate is not None and hasattr(candidate, "parameters"):
                return candidate
    return module


def _full_state_key_candidates(path):
    keys = []
    for prefix in (path, f"{path}.embedding", f"{path}.linear"):
        for tname in ("weight", "bias"):
            keys.append(f"{prefix}.{tname}")
    return keys


def _mark_full_state_modules(model, fs_map, adapter_weights_file,
                             expected_shapes=None, trainable_paths=None):
    fs_map = dict(fs_map or {})
    if not fs_map:
        return
    from unsloth_zoo.mlx.peft_interop import _validate_full_state_origins
    _validate_full_state_origins(fs_map)
    import mlx.nn as nn
    from unsloth_zoo.mlx.peft_interop import (
        _OUTPUT_HEAD_LEAF_NAMES, _TIED_FULL_STATE_REASON, _leaf_in,
    )
    by_name = dict(model.named_modules())
    params = dict(mlx.utils.tree_flatten(model.parameters()))
    expected_shapes = expected_shapes or {}
    problems = []
    saved_shapes = {}
    saved_dtypes = {}
    try:
        from safetensors import safe_open
        with safe_open(adapter_weights_file, framework="numpy") as f:
            keys = set(f.keys())
            for p in fs_map:
                for key in _full_state_key_candidates(p):
                    if key in keys:
                        # Metadata-only: works for dtypes numpy cannot hold (bf16).
                        sl = f.get_slice(key)
                        saved_shapes[key] = tuple(sl.get_shape())
                        saved_dtypes[key] = str(sl.get_dtype())
    except Exception as exc:
        raise ValueError(
            "Unsloth MLX: adapter_config lists full_state_modules but the "
            f"weights file could not be inspected ({exc!r})."
        ) from exc
    tied_routing = None
    for p, origin in sorted(fs_map.items()):
        module = by_name.get(p)
        if module is None:
            problems.append(f"{p} (module missing from the live tree)")
            continue
        _headish = _leaf_in(p, _OUTPUT_HEAD_LEAF_NAMES)
        if _headish or (
            origin == "modules_to_save"
            and isinstance(module, (nn.Embedding, nn.QuantizedEmbedding))
        ):
            if tied_routing is None:
                tied_routing = _model_ties_output_to_embedding(model, by_name)
            if tied_routing:
                problems.append(f"{p} ({_TIED_FULL_STATE_REASON})")
                continue
        found = False
        for key in _full_state_key_candidates(p):
            if key not in saved_shapes:
                if key in params:
                    problems.append(f"{key} (live tensor missing from the artifact)")
                continue
            found = True
            if not saved_dtypes.get(key, "").upper().startswith(("F", "BF")):
                problems.append(
                    f"{key} (non-floating dtype {saved_dtypes[key]}; "
                    "quantized or corrupted full-module state cannot "
                    "restore)"
                )
                continue
            live = params.get(key)
            live_shape = tuple(getattr(live, "shape", ()) or ())
            if live_shape != saved_shapes[key]:
                problems.append(
                    f"{key} (saved {saved_shapes[key]} vs live {live_shape})"
                )
                continue
            expected = expected_shapes.get(key)
            if expected is not None and saved_shapes[key] != expected:
                problems.append(
                    f"{key} (saved {saved_shapes[key]} vs base "
                    f"{expected}; resized vocabularies are not supported "
                    "yet)"
                )
        if not found:
            problems.append(f"{p} (no saved weight/bias tensors)")
    if problems:
        preview = "; ".join(problems[:5])
        if len(problems) > 5:
            preview += f"; ... (+{len(problems) - 5} more)"
        raise ValueError(
            f"Unsloth MLX: {len(problems)} full-state entr(ies) failed to "
            f"restore on reload ({preview}). Refusing a partial adapter."
        )
    from .loader import _has_float16_parameters, _restore_float16_full_module
    _trainable_at_save = frozenset(trainable_paths or ())
    _float16_model = _has_float16_parameters(model)
    for p, origin in fs_map.items():
        module = by_name[p]
        target = module if origin == "modules_to_save" else _full_state_base_module(module)
        trainable = origin == "modules_to_save" or p in _trainable_at_save
        _restore_float16_full_module(target, _float16_model, trainable)
        if trainable:
            target.unfreeze()
        else:
            target.freeze()
    _cpt_keys = getattr(model, "_unsloth_cpt_full_module_weight_keys", None)
    if _cpt_keys:
        _m2s = frozenset(
            path for path, origin in fs_map.items()
            if origin == "modules_to_save"
        )

        from unsloth_zoo.mlx.peft_interop import _full_state_owner
        model._unsloth_cpt_full_module_weight_keys = {
            key for key in _cpt_keys
            if _full_state_owner(key.rsplit(".", 1)[0], _m2s) is None
        }
    model._unsloth_full_state_modules = fs_map


def _infer_snapshot_commit(path):
    if not path:
        return None
    parts = os.path.normpath(str(path)).split(os.sep)
    try:
        index = parts.index("snapshots")
    except ValueError:
        return None
    if index + 1 >= len(parts):
        return None
    return parts[index + 1] or None


def _effective_mlx_quantization_map(model):
    from .loader import _mlx_quantized_module_types
    quantized_types = _mlx_quantized_module_types()

    quantized = {}
    config = getattr(model, "_config", None)
    if isinstance(config, dict):
        quantized.update(_quantization_config_to_path_map(
            config.get("quantization") or config.get("quantization_config")
        ))
    quantized.update(_quantization_config_to_path_map(
        getattr(model, "_unsloth_quantization_config", None)
    ))
    for name, module in model.named_modules():
        if not name:
            continue
        # isinstance, because training-time subclasses such as NEFTune's _NEFTuneEmbed must still match.
        if not isinstance(module, quantized_types):
            continue
        name = _canonical_mlx_quantization_path(name)
        entry = {}
        for key in ("bits", "group_size", "mode"):
            if hasattr(module, key):
                value = getattr(module, key)
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    pass
                entry[key] = value
        quantized[name] = entry
    return quantized


def _quantization_config_to_path_map(config):
    if not isinstance(config, dict):
        return {}
    defaults = {
        key: config.get(key)
        for key in ("bits", "group_size", "mode")
        if config.get(key) is not None
    }
    if defaults and "mode" not in defaults:
        defaults["mode"] = "affine"
    reserved = {
        "bits", "group_size", "mode", "quant_method", "skip_vision",
        "skip_projector", "skip_lm_head",
    }
    quantized = {}
    for name, value in config.items():
        if name in reserved or not isinstance(value, dict):
            continue
        entry = dict(defaults)
        entry.update(value)
        if "bits" not in entry or "group_size" not in entry:
            continue
        if "mode" not in entry:
            entry["mode"] = "affine"
        quantized[_canonical_mlx_quantization_path(str(name))] = {
            key: int(item) if key in ("bits", "group_size") else item
            for key, item in entry.items()
            if key in ("bits", "group_size", "mode")
        }
    return quantized


def _canonical_mlx_quantization_path(path):
    for suffix in (".linear", ".embedding"):
        if path.endswith(suffix):
            return path[:-len(suffix)]
    return path


def _strip_mlx_quantization_metadata(config):
    if not isinstance(config, dict):
        return config
    stripped = {}
    for key, value in config.items():
        if key in {"quantization", "quantization_config"}:
            continue
        if isinstance(value, dict):
            value = _strip_mlx_quantization_metadata(value)
        stripped[key] = value
    return stripped


def _get_mlx_config_quantization(model):
    config = getattr(model, "_config", None)
    if not isinstance(config, dict):
        return None
    return config.get("quantization") or config.get("quantization_config")


def _get_mlx_dropout_probability(drop):
    if drop is None:
        return 0.0
    # MLX nn.Dropout stores keep-prob as _p_1; shims may also set a stale .p, so use .p only if _p_1 is not numeric.
    p1 = getattr(drop, "_p_1", None)
    if p1 is not None:
        try:
            return float(1.0 - float(p1))
        except (TypeError, ValueError):
            pass
    p = getattr(drop, "p", None)
    if p is not None:
        try:
            return float(p)
        except (TypeError, ValueError):
            pass
    return 0.0


def _read_mlx_lora_dropout(module):
    """Read configured adapter dropout while a preference run has it disabled."""
    drop = getattr(module, "dropout", None)
    original = getattr(
        drop, "_unsloth_preference_original_probability", None,
    )
    if original is not None:
        return float(original)
    return _get_mlx_dropout_probability(drop)


def _coerce_mlx_lora_scale(scale, default=1.0):
    if scale is None:
        return float(default)

    try:
        return float(scale)
    except Exception:
        pass

    if hasattr(scale, "item"):
        try:
            return float(scale.item())
        except Exception:
            pass

    # LoRASwitchLinear per-expert mx.array: first broadcast value = alpha/r.
    try:
        flat = scale.reshape((-1,))
        first = flat[0]
        if hasattr(first, "item"):
            return float(first.item())
        return float(first)
    except Exception:
        return float(default)


def _infer_mlx_lora_rank(module):
    lora_a = getattr(module, "lora_a", None)
    lora_b = getattr(module, "lora_b", None)

    # mlx-lm sometimes wraps tensors in nn.Linear layers.
    is_layer = False
    if lora_a is not None and not hasattr(lora_a, "shape") and hasattr(lora_a, "weight"):
        lora_a = lora_a.weight
        is_layer = True
    if lora_b is not None and not hasattr(lora_b, "shape") and hasattr(lora_b, "weight"):
        lora_b = lora_b.weight
        is_layer = True

    lora_a_shape = tuple(lora_a.shape) if lora_a is not None and hasattr(lora_a, "shape") else ()
    lora_b_shape = tuple(lora_b.shape) if lora_b is not None and hasattr(lora_b, "shape") else ()
    if not lora_a_shape or not lora_b_shape:
        return None

    # MoE/switch: lora_a (..., rank, in_dims); lora_b (..., out_dims, rank).
    if len(lora_a_shape) >= 3:
        if len(lora_b_shape) != len(lora_a_shape):
            return None
        rank = lora_a_shape[-2]
        if lora_b_shape[-1] != rank:
            return None
        if lora_a_shape[:-2] != lora_b_shape[:-2]:
            return None
        return int(rank)

    # mlx-lm < 0.28.3 flattened experts into lora_a's leading dimension.
    if len(lora_a_shape) == 2 and len(lora_b_shape) == 3:
        experts, _, rank = lora_b_shape
        return int(rank) if lora_a_shape[0] == experts * rank else None

    if len(lora_a_shape) < 2 or len(lora_b_shape) < 2:
        return None

    # mlx-lm layer convention: lora_a (rank, in), lora_b (out, rank).
    if is_layer:
        if lora_a_shape[0] == lora_b_shape[-1]:
            return int(lora_a_shape[0])
        return None

    # 2. Raw array: lora_a (in, rank), lora_b (rank, out)
    if lora_a_shape[-1] == lora_b_shape[0]:
        return int(lora_a_shape[-1])

    return None


def _sync_mlx_lora_keys(adapter_config, lora_parameters):
    """An empty path list is a valid pin; without one, drop stale keys so mlx-lm falls back to its scan."""
    if "unsloth_mlx_lora_module_paths" in adapter_config:
        lora_parameters["keys"] = list(
            adapter_config.get("unsloth_mlx_lora_module_paths") or []
        )
    else:
        lora_parameters.pop("keys", None)
    return lora_parameters


def _enrich_mlx_adapter_config(model, adapter_config):
    adapter_config = dict(adapter_config or {})
    hf_repo = getattr(model, "_hf_repo", None) or adapter_config.get("base_model_name_or_path")
    if hf_repo:
        adapter_config["base_model_name_or_path"] = hf_repo

    base_revision = getattr(model, "_unsloth_base_revision", None)
    if base_revision is not None:
        adapter_config["base_model_revision"] = base_revision
    else:
        adapter_config.pop("base_model_revision", None)

    base_commit = (
        getattr(model, "_unsloth_base_commit_hash", None)
        or _infer_snapshot_commit(getattr(model, "_src_path", None))
    )
    if base_commit is not None:
        adapter_config["base_model_commit_hash"] = base_commit
    else:
        adapter_config.pop("base_model_commit_hash", None)

    quant_config = getattr(model, "_unsloth_quantization_config", None)
    quant_policy = getattr(model, "_unsloth_quantization_policy", None)
    quant_source = getattr(model, "_unsloth_quantized_source", None)
    config_quantization = _get_mlx_config_quantization(model)
    if quant_config is None and config_quantization is not None:
        quant_config = config_quantization
    if quant_source is None and config_quantization is not None:
        quant_source = "mlx_config"
    if quant_config is not None:
        adapter_config["base_quantization_config"] = quant_config
    else:
        adapter_config.pop("base_quantization_config", None)
    if quant_policy is not None:
        adapter_config["base_quantization_policy"] = quant_policy
    else:
        adapter_config.pop("base_quantization_policy", None)
    if quant_source is not None:
        adapter_config["base_quantized_source"] = quant_source
    else:
        adapter_config.pop("base_quantized_source", None)

    resolved_map = {
        **(getattr(model, "_unsloth_released_quantization_map", None) or {}),
        **_effective_mlx_quantization_map(model),
    }
    if resolved_map:
        adapter_config["base_resolved_quantization_map"] = resolved_map
        adapter_config["base_resolved_quantization_map_supports_switch"] = True
        adapter_config["base_resolved_quantization_map_supports_scaled_nvfp4"] = True
        adapter_config.pop("base_quantization_map", None)
    else:
        adapter_config.pop("base_resolved_quantization_map", None)
        adapter_config.pop("base_resolved_quantization_map_supports_switch", None)
        adapter_config.pop("base_resolved_quantization_map_supports_scaled_nvfp4", None)
        adapter_config.pop("base_quantization_map", None)

    requires_runtime = False
    if quant_source == "runtime":
        requires_runtime = True
    if isinstance(quant_policy, dict) and quant_policy.get("has_callable_predicate"):
        requires_runtime = True
    if resolved_map and quant_source != "mlx_config":
        requires_runtime = True
    adapter_config["requires_unsloth_mlx_runtime_quantization"] = bool(requires_runtime)

    _fs_map = dict(getattr(model, "_unsloth_full_state_modules", None) or {})
    if _fs_map:
        adapter_config["full_state_modules"] = _fs_map
        _by_name = dict(model.named_modules())
        _trainable_fs = []
        for _p in sorted(_fs_map):
            _module = _by_name.get(_p)
            if _module is None:
                continue
            _base = _full_state_base_module(_module)
            if dict(mlx.utils.tree_flatten(_base.trainable_parameters())):
                _trainable_fs.append(_p)
        if _trainable_fs:
            adapter_config["full_state_trainable"] = _trainable_fs
        else:
            adapter_config.pop("full_state_trainable", None)
    else:
        adapter_config.pop("full_state_modules", None)
        adapter_config.pop("full_state_trainable", None)

    if getattr(model, "_unsloth_peft_converted", False):
        adapter_config["unsloth_peft_converted"] = True
    else:
        adapter_config.pop("unsloth_peft_converted", None)

    # Stamping LoRA fields without LoRA modules makes mlx-lm.load_adapters() inject wrappers and breaks reload.
    has_lora_modules = any(True for _ in iter_mlx_lora_modules(model))
    declared_lora_artifact = (
        has_lora_modules
        and adapter_config.get("fine_tune_type") in {"lora", "dora"}
    )
    # With a stale 'full', mlx-lm reload skips LoRA wrapping and drops the tensors.
    if has_lora_modules and adapter_config.get("fine_tune_type") == "full":
        adapter_config["fine_tune_type"] = "lora"
        declared_lora_artifact = True
    # If DoRA were stamped 'lora', mlx-lm load_adapters() would silently drop the m magnitude tensors.
    has_dora_modules = any(
        type(module).__name__.startswith("DoRA")
        for _, module in iter_mlx_lora_modules(model)
    )
    if has_lora_modules or declared_lora_artifact:
        # Re-derive from live modules so stale caller lora_parameters cannot survive.
        _has_explicit_paths_hint = "unsloth_mlx_lora_module_paths" in adapter_config
        if has_lora_modules and not _has_explicit_paths_hint:
            rank, scale, dropout = _extract_mlx_lora_parameters(model)
            adapter_config["lora_parameters"] = {
                "rank": rank,
                "scale": scale,
                "dropout": dropout,
            }
        elif "lora_parameters" not in adapter_config and not _has_explicit_paths_hint:
            rank, scale, dropout = _extract_mlx_lora_parameters(model)
            adapter_config["lora_parameters"] = {
                "rank": rank,
                "scale": scale,
                "dropout": dropout,
            }
        # mlx-vlm reads these at top level; overwrite so stale caller values cannot shadow them.
        if "lora_parameters" in adapter_config:
            lora_parameters = adapter_config["lora_parameters"]
            for key in ("rank", "scale", "dropout"):
                if key in lora_parameters:
                    adapter_config[key] = lora_parameters[key]
        if has_lora_modules:
            _module_ranks, _module_scales = {}, {}
            _maps_reliable = True
            for _name, _module in iter_mlx_lora_modules(model):
                _lora_a = getattr(_module, "lora_a", None)
                _scale = getattr(_module, "scale", None)
                if (
                    _lora_a is None
                    or getattr(_lora_a, "ndim", 0) != 2
                    or _scale is None
                    or not isinstance(_scale, (int, float))
                ):
                    _maps_reliable = False
                    break
                _module_ranks[_name] = int(_lora_a.shape[-1])
                _module_scales[_name] = float(_scale)
            if _maps_reliable and (
                len(set(_module_ranks.values())) > 1
                or len(set(_module_scales.values())) > 1
            ):
                adapter_config["unsloth_mlx_lora_module_ranks"] = _module_ranks
                adapter_config["unsloth_mlx_lora_module_scales"] = _module_scales
                adapter_config["unsloth_mlx_requires_unsloth_loader"] = True
                print(
                    "Unsloth: this adapter uses per-module ranks/scales; "
                    "reloading it needs Unsloth (stock mlx-lm assumes one "
                    "global rank/scale)."
                )
            else:
                for _stale_key in (
                    "unsloth_mlx_lora_module_ranks",
                    "unsloth_mlx_lora_module_scales",
                    "unsloth_mlx_requires_unsloth_loader",
                ):
                    adapter_config.pop(_stale_key, None)
        # mlx-lm.load_adapters() reads num_layers off the config.
        if "num_layers" not in adapter_config:
            try:
                layers = _get_transformer_layers(model)
                if layers and len(layers) > 0:
                    adapter_config["num_layers"] = len(layers)
            except Exception:
                pass
        # A stale 'dora' over plain LoRA makes mlx-lm expect an m tensor and drop every adapter via strict=False.
        adapter_config["fine_tune_type"] = "dora" if has_dora_modules else "lora"
        adapter_config["peft_type"] = "LORA"
    else:
        # Stamp 'full' explicitly: mlx-lm defaults a missing fine_tune_type to 'lora'.
        adapter_config["fine_tune_type"] = "full"
        for _stale in (
            "peft_type", "lora_parameters", "rank", "scale", "dropout",
            "num_layers", "unsloth_mlx_lora_module_paths",
            "unsloth_mlx_lora_module_ranks", "unsloth_mlx_lora_module_scales",
            "unsloth_mlx_requires_unsloth_loader",
        ):
            adapter_config.pop(_stale, None)

    try:
        from .loader import _normalize_mlx_lora_module_paths
        has_explicit_paths = "unsloth_mlx_lora_module_paths" in adapter_config
        raw_explicit_paths = (
            adapter_config.get("unsloth_mlx_lora_module_paths")
            if has_explicit_paths else None
        )
        if has_explicit_paths:
            explicit_paths = _normalize_mlx_lora_module_paths(raw_explicit_paths)
            adapter_config["unsloth_mlx_lora_module_paths"] = explicit_paths
        else:
            explicit_paths = None
        # An empty explicit list pins caller topology but must not suppress rank inference; treat it as no filter.
        explicit_path_set = set(explicit_paths) if explicit_paths else None

        lora_paths = []
        lora_rank = None
        lora_scale = None
        lora_dropout = None
        selected_lora_seen = False
        for name, module in iter_mlx_lora_modules(model):
            lora_paths.append(name)
            inferred_rank = _infer_mlx_lora_rank(module)
            # An unrelated LoRA outside the caller's paths must not supply the rank.
            if explicit_path_set is not None and name not in explicit_path_set:
                continue
            selected_lora_seen = True
            if inferred_rank is None:
                continue
            if lora_rank is None:
                lora_rank = inferred_rank
                lora_scale = _coerce_mlx_lora_scale(
                    getattr(module, "scale", 1.0),
                )
                lora_dropout = _read_mlx_lora_dropout(module)

        if lora_paths and not has_explicit_paths:
            adapter_config["unsloth_mlx_lora_module_paths"] = lora_paths

        # Live modules describe the tensors being saved, so an inferable live rank overrides caller metadata.
        existing_lora_parameters = dict(adapter_config.get("lora_parameters") or {})
        has_caller_lora_metadata = any(
            key in existing_lora_parameters or key in adapter_config
            for key in ("rank", "scale", "dropout")
        )
        # If selected modules exist but no rank could be inferred, caller metadata is stale: do not fall back to it.
        allow_caller_metadata_fallback = not (
            explicit_path_set is not None
            and selected_lora_seen
            and lora_rank is None
        )

        if lora_rank is not None:
            lora_parameters = existing_lora_parameters
            lora_parameters.update({
                "rank": lora_rank,
                "scale": lora_scale,
                "dropout": lora_dropout,
            })
            # Without keys, mlx-lm load_adapters() scans every Linear/Embedding/Switch layer.
            lora_parameters = _sync_mlx_lora_keys(adapter_config, lora_parameters)
            adapter_config["lora_parameters"] = lora_parameters
            adapter_config["rank"] = lora_rank
            adapter_config["scale"] = lora_scale
            adapter_config["dropout"] = lora_dropout
            adapter_config.setdefault("peft_type", "LORA")
            adapter_config.setdefault("fine_tune_type", "lora")
            # mlx-lm load_adapters() reads config.num_layers, so the key must exist; -1 means all layers.
            if "num_layers" not in adapter_config:
                layers = _get_transformer_layers(model)
                try:
                    n_layers = len(layers) if layers is not None else -1
                except TypeError:
                    n_layers = -1
                if n_layers <= 0:
                    n_layers = -1
                adapter_config["num_layers"] = n_layers
        elif has_caller_lora_metadata and allow_caller_metadata_fallback:
            lora_parameters = existing_lora_parameters
            for key in ("rank", "scale", "dropout"):
                if key not in lora_parameters and key in adapter_config:
                    lora_parameters[key] = adapter_config[key]
            inferred_fallbacks = (
                ("rank", lora_rank, None),
                ("scale", lora_scale, 1.0),
                ("dropout", lora_dropout, 0.0),
            )
            for key, inferred_value, default_value in inferred_fallbacks:
                if key in lora_parameters:
                    continue
                if inferred_value is None and default_value is None:
                    # Rank has no safe default; leave it absent.
                    continue
                lora_parameters[key] = (
                    inferred_value if inferred_value is not None else default_value
                )
            if "rank" in lora_parameters:
                lora_parameters = _sync_mlx_lora_keys(adapter_config, lora_parameters)
                adapter_config["lora_parameters"] = lora_parameters
                for key in ("rank", "scale", "dropout"):
                    if key in lora_parameters:
                        adapter_config[key] = lora_parameters[key]
                adapter_config.setdefault("peft_type", "LORA")
                adapter_config.setdefault("fine_tune_type", "lora")
                if "num_layers" not in adapter_config:
                    layers = _get_transformer_layers(model)
                    try:
                        n_layers = len(layers) if layers is not None else -1
                    except TypeError:
                        n_layers = -1
                    if n_layers <= 0:
                        n_layers = -1
                    adapter_config["num_layers"] = n_layers
    except (TypeError, ValueError, AttributeError) as _enrich_exc:
        import warnings as _warnings
        _warnings.warn(
            f"Unsloth MLX: skipped LoRA metadata enrichment "
            f"({_enrich_exc!r}); reloaded adapters may use placeholder "
            f"rank/scale until adapter_config is rewritten.",
            stacklevel=2,
        )
    return adapter_config


def _config_to_plain_python(value):
    import dataclasses

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    elif isinstance(value, dict):
        value = copy.deepcopy(value)
    elif isinstance(value, (list, tuple)):
        return [_config_to_plain_python(item) for item in value]
    else:
        return value

    if isinstance(value, dict):
        return {
            key: _config_to_plain_python(item)
            for key, item in value.items()
        }
    return value


def _get_model_config(model):
    """mlx-lm keeps the raw dict at model._config; mlx-vlm exposes dataclasses at model.config."""
    import dataclasses

    if hasattr(model, "_config") and isinstance(model._config, dict):
        return _config_to_plain_python(model._config)

    if hasattr(model, "config"):
        config = model.config
        if isinstance(config, dict) or (
            dataclasses.is_dataclass(config) and not isinstance(config, type)
        ):
            return _config_to_plain_python(config)
        if hasattr(config, "to_dict"):
            config = config.to_dict()
            if isinstance(config, dict):
                return _config_to_plain_python(config)

    if hasattr(model, "args"):
        if dataclasses.is_dataclass(model.args) and not isinstance(model.args, type):
            return _config_to_plain_python(model.args)

    return {}


def _get_src_path(model):
    return getattr(model, "_src_path", None)


def _save_mlx_config(config, config_path, *, is_vlm=False):
    from .loader import _missing_global_quantization

    config = copy.deepcopy(config)
    # Only the file gets the grid: adapter metadata reads one in the live config as a fully quantized base.
    config.update(_missing_global_quantization(config))
    if is_vlm:
        if "quantization" in config:
            config["quantization_config"] = config["quantization"]
        from mlx_vlm.utils import save_config as save_vlm_config
        save_vlm_config(config, config_path)
    else:
        from mlx_lm.utils import save_config as save_lm_config
        save_lm_config(config, config_path)


def _has_vision_config(config):
    if not isinstance(config, dict):
        return False
    thinker_config = config.get("thinker_config")
    return (
        "vision_config" in config
        or (
            isinstance(thinker_config, dict)
            and "vision_config" in thinker_config
        )
    )


class _MlxVlmSanitizeProxy:
    """Minimal instance shim for mlx-vlm class sanitize methods."""
    def __init__(self, config):
        self.config = config
        self.args = config


def _copy_mlx_vlm_sanitize_weights(weights):
    return {
        key: mx.array(value) if isinstance(value, mx.array) else value
        for key, value in weights.items()
    }


def _call_mlx_vlm_sanitize(cls, config, weights):
    sanitize = getattr(cls, "sanitize", None)
    if sanitize is None:
        return weights

    weights = _copy_mlx_vlm_sanitize_weights(weights)
    params = inspect.signature(sanitize).parameters
    if len(params) == 1:
        return sanitize(weights)
    return sanitize(_MlxVlmSanitizeProxy(config), weights)


def _add_mlx_vlm_sanitize_step(steps, module):
    if module is None or getattr(module, "sanitize", None) is None:
        return
    if all(existing is not module for existing, _ in steps):
        steps.append((module, None))


def _get_mlx_vlm_model_sanitize_pipelines(model):
    if model is None:
        return []

    # A wrapper without its own sanitize still needs pipelines for its submodule sanitizers.
    model_step = [(model, None)] if getattr(model, "sanitize", None) is not None else []
    pipelines = [model_step] if model_step else []

    extra_steps = []
    for attr in ("thinker", "vision_tower", "vision_model", "vision_encoder", "visual"):
        _add_mlx_vlm_sanitize_step(extra_steps, getattr(model, attr, None))

    thinker = getattr(model, "thinker", None)
    for attr in ("vision_tower", "vision_model", "vision_encoder", "visual"):
        _add_mlx_vlm_sanitize_step(extra_steps, getattr(thinker, attr, None))

    for idx in range(len(extra_steps)):
        pipelines.append(model_step + extra_steps[: idx + 1])

    return pipelines


def _get_nested_config(config, *names):
    cur = config
    for name in names:
        cur = getattr(cur, name, None)
        if cur is None:
            return None
    return cur


def _build_mlx_vlm_sanitize_steps(config):
    if not _has_vision_config(config):
        return []

    try:
        from mlx_vlm.utils import get_model_and_args, update_module_configs

        config_copy = copy.deepcopy(config)
        model_module, model_type = get_model_and_args(config_copy)
        config_copy.setdefault("text_config", config_copy.pop("llm_config", {}))
        config_copy.setdefault("vision_config", {})
        config_copy.setdefault("audio_config", {})

        model_config = model_module.ModelConfig.from_dict(config_copy)
        try:
            model_config = update_module_configs(
                model_config,
                model_module,
                config_copy,
                ["text", "vision", "perceiver", "projector", "audio"],
            )
        except Exception:
            pass
    except Exception:
        return []

    steps = []
    if hasattr(model_module, "Model"):
        steps.append((model_module.Model, model_config))

    thinker_config = _get_nested_config(model_config, "thinker_config")
    if thinker_config is not None:
        thinker_cls = getattr(model_module, "Thinker", None)
        if thinker_cls is None:
            try:
                thinker_mod = importlib.import_module(
                    f"mlx_vlm.models.{model_type}.thinker"
                )
                thinker_cls = getattr(thinker_mod, "Thinker", None)
            except Exception:
                thinker_cls = None
        if thinker_cls is not None:
            steps.append((thinker_cls, thinker_config))

    vision_config = (
        _get_nested_config(model_config, "vision_config")
        or _get_nested_config(model_config, "thinker_config", "vision_config")
    )
    if vision_config is not None and hasattr(model_module, "VisionModel"):
        steps.append((model_module.VisionModel, vision_config))

    return [
        (cls, step_config)
        for cls, step_config in steps
        if getattr(cls, "sanitize", None) is not None
    ]


def _build_mlx_vlm_sanitize_pipelines(config, model=None):
    pipelines = _get_mlx_vlm_model_sanitize_pipelines(model)
    class_steps = _build_mlx_vlm_sanitize_steps(config)
    if class_steps:
        pipelines.append(class_steps)
    return pipelines


def _apply_mlx_vlm_sanitizers(steps, weights):
    """Replay a sanitizer pipeline; None if any step raises."""
    sanitized = dict(weights)
    for cls, config in steps:
        try:
            sanitized = _call_mlx_vlm_sanitize(cls, config, sanitized)
        except Exception:
            return None
    return sanitized


def _vlm_gguf_name_candidates(name):
    candidates = []

    def add(value):
        if value not in candidates:
            candidates.append(value)

    # llama.cpp drops unrecognized tensor names, so a missed model. prefix costs the mmproj its projector.
    if name.startswith(
        (
            "audio_tower.",
            "vision_tower.",
            "vision_adapter.",
            "vision_projection.",
            "embed_audio.",
            "embed_vision.",
        )
    ):
        add(f"model.{name}")

    if name.startswith("thinker.vision_tower."):
        suffix = name[len("thinker.vision_tower."):]
        add(f"thinker.visual.{suffix}")
    if name.startswith("model.vision_tower."):
        suffix = name[len("model.vision_tower."):]
        add(f"model.visual.{suffix}")
    if name.startswith("vision_tower."):
        suffix = name[len("vision_tower."):]
        add(f"visual.{suffix}")
        add(f"model.visual.{suffix}")
        add(f"model.language_model.visual.{suffix}")
        add(f"vit.{suffix}")

    # Key-gated sanitizers (Qwen3.5) shift norms only under these pre-fold text-tower names.
    if name.startswith("language_model.model."):
        suffix = name[len("language_model.model."):]
        add(f"model.language_model.{suffix}")
    if name.startswith("language_model.lm_head"):
        add(name[len("language_model."):])

    add(name)
    return candidates


def _vlm_gguf_layout_candidates(name, tensor):
    """Axis moves only, kept separate so the caller knows if one won; with equal-sized axes the shape cannot tell."""
    shape = getattr(tensor, "shape", ())
    if len(shape) == 5:
        return [mx.transpose(tensor, (0, 4, 1, 2, 3))]
    if len(shape) == 4:
        return [mx.transpose(tensor, (0, 3, 1, 2))]
    if len(shape) == 3 and "depthwise_conv1d.weight" in name:
        return [mx.transpose(tensor, (0, 2, 1))]
    return []


def _vlm_gguf_tensor_candidates(name, tensor, norm_offset=1.0):
    candidates = _vlm_gguf_layout_candidates(name, tensor)
    shape = getattr(tensor, "shape", ())

    if norm_offset and len(shape) == 1 and mx.issubdtype(tensor.dtype, mx.floating):
        candidates.append(tensor - norm_offset)

    candidates.append(tensor)
    return candidates


def _has_vlm_gguf_tensor_candidate(name, tensor):
    shape = getattr(tensor, "shape", ())
    if len(shape) in (4, 5) or (
        len(shape) == 3 and "depthwise_conv1d.weight" in name
    ):
        return True
    if len(shape) == 1:
        dtype = getattr(tensor, "dtype", None)
        return dtype is not None and mx.issubdtype(dtype, mx.floating)
    return False


def _has_vlm_gguf_rewrite_candidate(name, tensor):
    if any(candidate_name != name for candidate_name in _vlm_gguf_name_candidates(name)):
        return True
    return _has_vlm_gguf_tensor_candidate(name, tensor)


def _mlx_tensors_identical(actual, expected):
    """Same dtype and same bits, not numeric equality."""
    held = getattr(actual, "dtype", None)
    wanted = getattr(expected, "dtype", None)
    if (held is None) != (wanted is None) or (held is not None and held != wanted):
        return False
    if held is not None and getattr(actual, "shape", None) == getattr(expected, "shape", None):
        try:
            # Flattened first: a scalar cannot be viewed as another-sized type.
            return bool(mx.all(mx.view(mx.reshape(actual, (-1,)), mx.uint8)
                               == mx.view(mx.reshape(expected, (-1,)), mx.uint8)))
        except Exception:
            pass
    return _mlx_arrays_match(actual, expected)


def _mlx_arrays_match(actual, expected):
    shape = getattr(actual, "shape", None)
    if shape != getattr(expected, "shape", None):
        return False
    if actual is expected:
        return True
    if shape is None:
        return actual == expected
    try:
        result = mx.all(actual == expected)
        item = getattr(result, "item", None)
        return bool(item() if callable(item) else result)
    except Exception:
        return False


def _is_mlx_vlm_sanitize_step(value):
    return isinstance(value, tuple) and len(value) == 2


def _normalize_mlx_vlm_sanitize_pipelines(sanitize_steps):
    """Accept a legacy flat step list as well as a list of pipelines."""
    if not sanitize_steps:
        return []
    if all(_is_mlx_vlm_sanitize_step(step) for step in sanitize_steps):
        return [sanitize_steps]
    return sanitize_steps


def _rewrite_mlx_vlm_tensor_for_gguf(name, tensor, sanitize_steps, norm_offset=1.0):
    """Invert mlx-vlm sanitizers to recover HF tensor names/layouts for GGUF."""
    if not _has_vlm_gguf_rewrite_candidate(name, tensor):
        return name, tensor, False

    if len(getattr(tensor, "shape", ())) == 2 and tensor.nbytes > _SAVED_AT_ONCE:
        # Probe with a few rows: a whole table can exceed Metal's largest buffer.
        rows = mx.random.normal((8, tensor.shape[1]), key=mx.random.key(0)).astype(tensor.dtype)
        new_name, _, changed = _rewrite_mlx_vlm_tensor_for_gguf(name, rows, sanitize_steps, norm_offset)
        if changed:
            return new_name, tensor, True

    for candidate_name in _vlm_gguf_name_candidates(name):
        for candidate_tensor in _vlm_gguf_tensor_candidates(
            name, tensor, norm_offset
        ):
            for pipeline in _normalize_mlx_vlm_sanitize_pipelines(sanitize_steps):
                sanitized = _apply_mlx_vlm_sanitizers(
                    pipeline,
                    {candidate_name: candidate_tensor},
                )
                if not sanitized or len(sanitized) != 1:
                    continue
                sanitized_name, sanitized_tensor = next(iter(sanitized.items()))
                if sanitized_name != name:
                    continue
                if not _mlx_arrays_match(sanitized_tensor, tensor):
                    continue
                changed = (
                    candidate_name != name
                    or not _mlx_arrays_match(candidate_tensor, tensor)
                )
                if not changed:
                    continue
                return candidate_name, candidate_tensor, True

    return name, tensor, False


# Distinct from None, which is a real measurement (source unreadable).
_UNMEASURED = object()


_MLX_NORM_OFFSET_TOLERANCE = 1e-6
_MLX_NORM_OFFSET_PROBE = 1.0


def _mlx_norm_offset_probe(weights, fill):
    """Fill 1-D float weights but keep keys, shapes and dtypes, which are all the sanitizer gates read."""
    return {
        key: (
            mx.zeros(value.shape, dtype=value.dtype) + fill
            if value.ndim == 1 and mx.issubdtype(value.dtype, mx.floating)
            else value
        )
        for key, value in weights.items()
    }


def _mlx_constant_1d_value(value):
    if getattr(value, "ndim", None) != 1:
        return None
    if not mx.issubdtype(value.dtype, mx.floating):
        return None
    # mx.min raises on a zero-size array, which would discard every other measured offset.
    if value.shape[0] == 0:
        return None
    low = mx.min(value).item()
    high = mx.max(value).item()
    # Dividing by a zeroed probe gives inf or NaN, and NaN would pass the spread check below as constant.
    if not math.isfinite(low) or not math.isfinite(high):
        return None
    if abs(low - high) > _MLX_NORM_OFFSET_TOLERANCE:
        return None
    return low


def _mlx_sanitize_probe(model, weights):
    """Use a shallow copy: phi4mm caches split LoRA weights on the instance; gemma3_text pops lm_head when tied."""
    from .loader import _qwen4_layout_for_norm_offsets

    probe = copy.copy(model)
    probe._unsloth_measuring_norm_offsets = True
    return probe.sanitize(_qwen4_layout_for_norm_offsets(probe, weights))


def _mlx_sanitizer_norm_offsets(model):
    """Measure constants the sanitizer adds to 1-D float weights; None means unmeasurable, not unshifted."""
    src_path = _get_src_path(model)
    sanitize = getattr(model, "sanitize", None)
    if src_path is None or not callable(sanitize):
        return None

    try:
        weights = {}
        for weight_file in sorted(Path(src_path).glob("*.safetensors")):
            weights.update(mx.load(str(weight_file)))
        if not weights:
            return None
        return _mlx_measure_norm_offsets(
            lambda probe: _mlx_sanitize_probe(model, probe), weights
        )
    except Exception as exc:
        print(f"Unsloth: Could not measure MLX norm offsets ({exc}); continuing.")
        return None


def _mlx_measure_norm_offsets(replay, weights):
    """The additive constants ``replay`` (a sanitizer) applies to ``weights``' 1-D floats."""
    zeroed = replay(_mlx_norm_offset_probe(weights, 0.0))
    candidates = {}
    for key, value in zeroed.items():
        offset = _mlx_constant_1d_value(value)
        if offset is None or abs(offset) <= _MLX_NORM_OFFSET_TOLERANCE:
            continue
        candidates[key] = (value, offset)
    if not candidates:
        return {}

    raised = replay(_mlx_norm_offset_probe(weights, _MLX_NORM_OFFSET_PROBE))

    offsets = {}
    for key, (value, offset) in candidates.items():
        raised_value = raised.get(key)
        if getattr(raised_value, "shape", None) != value.shape:
            continue
        delta = _mlx_constant_1d_value(raised_value - value)
        if delta is None:
            continue
        if abs(delta - _MLX_NORM_OFFSET_PROBE) > _MLX_NORM_OFFSET_TOLERANCE:
            continue
        offsets[key] = offset
    return offsets


def _sync_gguf_nextn_layer_config(config, model):
    if model is None or not isinstance(config, dict):
        return False

    layers = _get_transformer_layers(model)
    if layers is None:
        return False
    try:
        actual_layers = len(layers)
    except Exception:
        return False

    thinker_config = config.get("thinker_config")
    text_configs = [
        config.get("text_config"),
        config.get("language_config"),
        (
            thinker_config.get("text_config")
            if isinstance(thinker_config, dict)
            else None
        ),
    ]
    changed = False
    for text_config in text_configs:
        if not isinstance(text_config, dict):
            continue
        num_hidden_layers = text_config.get("num_hidden_layers")
        if not isinstance(num_hidden_layers, int):
            continue

        actual_nextn = actual_layers - num_hidden_layers
        for key in (
            "num_nextn_predict_layers",
            "mtp_num_hidden_layers",
            "nextn_predict_layers",
        ):
            num_nextn = text_config.get(key)
            if not isinstance(num_nextn, int) or num_nextn <= 0:
                continue
            if actual_layers < num_hidden_layers:
                continue
            if actual_nextn >= num_nextn:
                continue
            if actual_nextn > 0:
                text_config[key] = actual_nextn
            else:
                text_config.pop(key, None)
            changed = True

    return changed


_INKLING2_SOURCE_ATTN = {
    "q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "r_proj": "wr_du", "o_proj": "wo_ud",
    "gate_proj": "gate_attn", "sink_proj": "attn_sink_proj",
    "q_scale": "q_l2_clip.scale", "rel_scale": "rel_l2_clip.scale", "rel_proj": "rel_logits_proj.proj",
}
_INKLING2_SOURCE_NORMS = {
    "input_layernorm": "attn_norm", "post_attention_layernorm": "mlp_norm",
    "q_input_layernorm": "q_input_norm", "k_input_layernorm": "k_input_norm", "v_input_layernorm": "v_input_norm",
}
_INKLING2_SOURCE_SCONV = {"conv.weight": "weight", "static_weight": "static_w", "weight_proj.weight": "weight_proj"}
_INKLING2_SOURCE_VISION = (
    (".layernorm_before.", ".ln_1."), (".layernorm_after.", ".ln_2."), (".mlp.fc1.", ".mlp.c_fc."),
    (".mlp.fc2.", ".mlp.c_proj."),
)


def _inkling2_source_weights(weights):
    """Invert mlx-vlm's inkling2 sanitize; returns {source name: (mlx-vlm name it is stored beside, tensor)}."""
    out, experts = {}, {}
    conv = lambda value: value.transpose(0, 2, 1)
    for key, value in weights.items():
        if key.startswith("language_model.model.layers."):
            layer, sub = key[len("language_model.model.layers."):].split(".", 1)
            base = f"model.llm.layers.{layer}."
            if sub.startswith("mlp.switch_mlp."):
                projection, _, leaf = sub[len("mlp.switch_mlp."):].partition(".")
                if leaf != "weight":
                    raise RuntimeError(f"Unsloth: cannot export the Inkling 2 expert tensor {key} to GGUF.")
                experts.setdefault(layer, {})[projection] = (key, value)
                continue
            if sub.startswith("self_attn."):
                sub = sub[len("self_attn."):]
                stem, dot, leaf = sub.partition(".")
                if stem in ("k_sconv", "v_sconv") and leaf in _INKLING2_SOURCE_SCONV:
                    if leaf == "conv.weight":
                        value = conv(value)
                    sub = f"{stem}.{_INKLING2_SOURCE_SCONV[leaf]}"
                else:
                    sub = _INKLING2_SOURCE_ATTN.get(stem, stem) + dot + leaf
                sub = "attn." + sub
            elif sub in ("attn_sconv.conv.weight", "mlp_sconv.conv.weight"):
                sub, value = sub.replace(".conv.weight", ".weight"), conv(value)
            elif sub in ("mlp.gate_weight", "mlp.e_score_correction_bias"):
                sub = "mlp.gate.weight" if sub == "mlp.gate_weight" else "mlp.gate.bias"
            elif sub in ("attention_input.query", "mlp_input.query"):
                kind = "attn_queries" if sub == "attention_input.query" else "mlp_queries"
                out[f"model.llm.attn_res.{kind}.{int(layer) - (kind == 'attn_queries')}"] = (key, value)
                continue
            else:
                stem, dot, leaf = sub.partition(".")
                sub = _INKLING2_SOURCE_NORMS.get(stem, stem) + dot + leaf
            out[base + sub] = (key, value)
        elif key == "language_model.lm_head.weight":
            out["model.llm.unembed.weight"] = (key, value)
        elif key == "language_model.model.final_input.query":
            out["model.llm.attn_res.output_query"] = (key, value)
        elif key == "language_model.model.message_queries":
            # [attn, k, v, mlp] per core layer -> the source's (attn, mlp) and (k, v) pairs.
            width = value.shape[-1]
            out["model.llm.middle_cycle_cross_pass_queries"] = (key, mx.stack([value[:, 0], value[:, 3]], axis=1).reshape(-1, width))
            out["model.llm.middle_cycle_cross_pass_kv_queries"] = (key, value[:, 1:3].reshape(-1, width))
        elif key.startswith("language_model.model."):
            sub = key[len("language_model.model."):]
            out["model.llm." + ("embed.weight" if sub == "embed_tokens.weight" else sub)] = (key, value)
        elif key.startswith("vision_tower."):
            sub = key[len("vision_tower."):]
            if sub.startswith("pre_layernorm."):
                sub = "ln_pre." + sub[len("pre_layernorm."):]
            for old, new in _INKLING2_SOURCE_VISION:
                sub = sub.replace(old, new)
            for index in ("1", "2"):
                if sub.endswith(f".lambda_{index}"):
                    sub = sub[: -len(f".lambda_{index}")] + f".ls_{index}.gamma"
            out["model.visual." + ("" if sub.startswith(("proj_in.", "proj_out.")) else "backbone.") + sub] = (key, value)
        else:
            out[key] = (key, value)
    for layer, projections in experts.items():
        base = f"model.llm.layers.{layer}.mlp.experts."
        (gate_key, gate), (_, up) = projections["gate_proj"], projections["up_proj"]
        *lead, inter, hidden = gate.shape
        out[base + "w13_weight"] = (gate_key, mx.stack([gate, up], axis=-2).reshape(*lead, 2 * inter, hidden))
        out[base + "w2_weight"] = projections["down_proj"]
    return out


_MLX_GGUF_SOURCE_LAYOUTS = {
    "inkling2": _inkling2_source_weights,
    "inkling2_loop": _inkling2_source_weights,
}


def _restore_mlx_gguf_source_layout(path):
    """Returns the tensor count, or None when the model type is unregistered and the generic passes apply."""
    path = Path(path)
    config_path = path / "config.json"
    if not config_path.exists():
        return None
    restore = _MLX_GGUF_SOURCE_LAYOUTS.get(json.loads(config_path.read_text()).get("model_type"))
    if restore is None:
        return None
    files = sorted(path.glob("*.safetensors"))
    weights, shard_of = {}, {}
    for file in files:
        for name, tensor in mx.load(str(file)).items():
            weights[name], shard_of[name] = tensor, file.name
    shards = {file.name: {} for file in files}
    restored = restore(weights)
    for name, (source, tensor) in restored.items():
        shards[shard_of[source]][name] = tensor
    del weights, restored, tensor
    # Loaded arrays keep their file open, so a shard that a later one still reads can be replaced.
    for file in files:
        tensors, shards[file.name] = shards[file.name], sorted(shards[file.name])
        if tensors:
            with weights_staging(file.parent) as staging:
                tmp_file = Path(staging, file.name)
                mx.save_safetensors(str(tmp_file), tensors, metadata={"format": "mlx"})
                os.replace(tmp_file, file)
        else:
            file.unlink()
        del tensors
    index_path = path / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text())
        index_data["weight_map"] = dict(sorted((name, shard) for shard, tensors in shards.items() for name in tensors))
        index_path.write_text(json.dumps(index_data, indent=4))
    return sum(map(len, shards.values()))


def _mlx_lfm2_conv(name, tensor):
    # LFM2 accepts either order on load, but llama.cpp squeezes axis 1.
    return (name.endswith(".conv.conv.weight") and len(tensor.shape) == 3
            and tensor.shape[1] > 1 and tensor.shape[2] == 1)


def _prepare_mlx_gguf_export_directory(
    path, model=None, replay_sanitizers=True, norm_offsets=_UNMEASURED,
    relaid_out=None,
):
    """replay_sanitizers gates only name/layout inversion; relaid_out collects names whose axes were moved."""
    path = Path(path)
    config_path = path / "config.json"
    if not config_path.exists():
        return 0
    with open(config_path, "r") as f:
        config = json.load(f)
    config_changed = _sync_gguf_nextn_layer_config(config, model)
    sanitize_steps = (
        _build_mlx_vlm_sanitize_pipelines(config, model=model)
        if replay_sanitizers
        else []
    )
    if norm_offsets is _UNMEASURED:
        norm_offsets = _mlx_sanitizer_norm_offsets(model)
    if not sanitize_steps and not norm_offsets:
        if config_changed:
            with open(config_path, "w") as f:
                json.dump(config, f, indent=4)
        return 0

    rewritten = 0
    name_map = {}
    files = sorted(path.glob("*.safetensors"))
    # Left for the MoE pass, which finds them by the model's own names.
    held = (_mlx_experts_to_split(model, files) if sanitize_steps else None) or ()
    for file in files:
        tensors, unread = mx.load(str(file)), mx.load(str(file))
        updated, copied = {}, []
        file_rewritten = 0
        for name in list(tensors):
            tensor = tensors.pop(name)
            if name in held or _NGRAM_PARTS in name:
                updated[name] = tensor
                continue
            original_tensor = tensor
            # An already-converted MLX source measures no shift at load yet still holds shifted norms, so try 1.0.
            offset = 1.0 if not norm_offsets else norm_offsets.get(name, 0.0)
            new_name, tensor, changed = _rewrite_mlx_vlm_tensor_for_gguf(
                name, tensor, sanitize_steps, offset
            )
            if (config.get("model_type") in ("lfm2-vl", "lfm2_vl")
                    and new_name.startswith("model.language_model.") and _mlx_lfm2_conv(new_name, tensor)):
                tensor = tensor.transpose(0, 2, 1)
                changed = True
            # The per-tensor replay cannot observe a checkpoint-wide gate, so apply the measured offset here.
            if (
                norm_offsets
                and offset
                and _mlx_arrays_match(tensor, original_tensor)
            ):
                tensor = tensor - offset
                changed = True
            if new_name in updated:
                raise RuntimeError(
                    f"Unsloth: duplicate tensor name after GGUF rewrite: {new_name}"
                )
            # Equal-sized axes permute unseen, and the later MoE pass would invert the tensor a second time.
            if relaid_out is not None and changed and any(
                _mlx_arrays_match(tensor, candidate)
                for candidate in _vlm_gguf_layout_candidates(name, original_tensor)
            ):
                relaid_out.add(new_name)
            if tensor is original_tensor:
                tensor = unread[name]  # the comparisons above read the other one
                copied.append(name)
            updated[new_name] = tensor
            name_map[name] = new_name
            file_rewritten += int(changed)
        if file_rewritten:
            unread.clear()
            copies = _copied_tensors(file, copied)
            with weights_staging(file.parent) as staging:
                tmp_file = Path(staging, file.name)
                _write_safetensors(tmp_file, updated, {name_map[name]: copy for name, copy in copies.items()})
                os.replace(tmp_file, file)
            rewritten += file_rewritten

    index_path = path / "model.safetensors.index.json"
    if rewritten and index_path.exists():
        with open(index_path, "r") as f:
            index_data = json.load(f)
        weight_map = {}
        for name, shard in index_data.get("weight_map", {}).items():
            new_name = name_map.get(name, name)
            if new_name in weight_map:
                raise RuntimeError(
                    f"Unsloth: duplicate index tensor name after GGUF rewrite: {new_name}"
                )
            weight_map[new_name] = shard
        index_data["weight_map"] = dict(sorted(weight_map.items()))
        with open(index_path, "w") as f:
            json.dump(index_data, f, indent=4)

    if config_changed:
        with open(config_path, "w") as f:
            json.dump(config, f, indent=4)

    return rewritten


# llama.cpp cannot map mlx-lm's stacked SwitchLinear names; try legacy leaf names first, identity last.
_MOE_EXPERT_GROUPS = ("experts", "mlp")
_MOE_EXPERT_LEAF_ALIASES = (
    {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"},
    {"fc1": "up_proj", "fc2": "down_proj"},
    {},
)
_MOE_EXPERT_PARAMS = ("weight", "bias")


def _is_mlx_switch_expert_module(module):
    num_experts = getattr(module, "num_experts", None)
    if not isinstance(num_experts, int):
        return False
    shape = getattr(getattr(module, "weight", None), "shape", None)
    return shape is not None and len(shape) == 3 and shape[0] == num_experts


def _mlx_stacked_expert_tensor_names(model, tensor_names):
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return {}

    stacked = {}
    for path, module in named_modules():
        if not path or not _is_mlx_switch_expert_module(module):
            continue
        # LoRA keeps the base SwitchLinear at ".linear", lengthening the module path.
        while path and f"{path}.weight" not in tensor_names:
            path = path.rsplit(".", 1)[0] if "." in path else ""
        if not path or path.count(".") < 2:
            continue
        for param in _MOE_EXPERT_PARAMS:
            name = f"{path}.{param}"
            if name in tensor_names:
                stacked[name] = module.num_experts
    return stacked


@contextlib.contextmanager
def _mlx_module_state_restored(modules):
    """State inside plain objects that a module merely references is not restored."""
    state = [(module, dict(module) if isinstance(module, dict) else None,
              dict(vars(module))) for module in modules]
    pending, held = [value for _, items, _ in state for value in (items or {}).values()], []
    while pending:
        if isinstance(value := pending.pop(), list) or type(value) is dict:  # a Module is a dict too
            held.append((value, value.copy()))
            pending += value.values() if type(value) is dict else value
    try:
        yield
    finally:
        for value, items in held:
            value.clear()
            (value.update if type(value) is dict else value.extend)(items)
        for module, items, attributes in state:
            if items is not None:
                # Through `dict`: `Module.update` reads a nested parameter tree.
                dict.clear(module)
                dict.update(module, items)
            vars(module).clear()
            vars(module).update(attributes)


class _MlxReplayedSanitizers:
    """Gemma 3 drops lm_head when handed no lm_head.weight, so model modules are restored after each replay."""

    def __init__(self, owners, held):
        self.owners = tuple(owners)
        self.held = tuple(held)

    def sanitize(self, weights):
        with _mlx_module_state_restored(self.held):
            for owner in self.owners:
                weights = owner.sanitize(weights)
                if not isinstance(weights, Mapping):
                    raise TypeError("sanitize did not return a mapping")
            return weights


def _mlx_moe_sanitizers(model):
    owners = []
    for owner in (model, getattr(model, "vision_tower", None),
                  getattr(model, "language_model", None),
                  getattr(model, "text_model", None)):
        if owner is None or getattr(owner, "sanitize", None) is None:
            continue
        if all(existing is not owner for existing in owners):
            owners.append(owner)
    if len(owners) < 2:
        return [_MlxReplayedSanitizers(owners, owners)]
    return [_MlxReplayedSanitizers(owners, owners)] + [
        _MlxReplayedSanitizers([owner], owners) for owner in owners
    ]


def _mlx_moe_sanitized_probe(sanitizer, probe):
    """mlx-vlm's in-place += on norm weights would write through to shared cached markers, so copy 1-D ones."""
    if _mlx_sanitizer_writes_in_place(sanitizer):
        probe = {
            name: mx.array(tensor) if getattr(tensor, "ndim", 0) == 1 else tensor
            for name, tensor in probe.items()
        }
    return sanitizer.sanitize(dict(probe))


def _mlx_augmented_assignment(instruction):
    """Both spellings: 3.11 replaced `INPLACE_*` with `BINARY_OP`, and we support 3.9."""
    return (instruction.opname.startswith("INPLACE_")
            or (instruction.opname == "BINARY_OP"
                and instruction.argrepr.endswith("=")))


def _mlx_sanitizer_writes_in_place(sanitizer):
    """Read from bytecode, since measuring would cost the synchronization this avoids."""
    if getattr(sanitizer, "_writes_in_place", None) is None:
        sanitizer._writes_in_place = any(
            _mlx_augmented_assignment(instruction)
            for code in _mlx_sanitizer_code([sanitizer])
            for instruction in dis.get_instructions(code)
        )
    return sanitizer._writes_in_place


def _mlx_moe_expert_names(name, num_experts, group, leaf_alias, parent=("", "")):
    base, param = name.rsplit(".", 1)
    prefix, _container, leaf = base.rsplit(".", 2)
    replaced, replacement = parent
    if replaced:
        if replaced not in prefix:
            return None
        prefix = prefix.replace(replaced, replacement)
    leaf = leaf_alias.get(leaf, leaf)
    return [f"{prefix}.{group}.{e}.{leaf}.{param}" for e in range(num_experts)]


_GGUF_TEXT_TOWER_NAMESPACE = "language_model.model"
_GGUF_TEXT_TOWER_ON_THE_HUB = (f"{_GGUF_TEXT_TOWER_NAMESPACE}.", "model.language_model.")
_NGRAM_PARTS, _NGRAM_PARTS_ON_THE_HUB = ".ngram_embedding.shards.", ".ngram_embedding.shard_"


def _mlx_moe_dropped_the_gguf_namespace_in_the_tower(name, renamed):
    """llama.cpp's converter strips `language_model.` and looks the rest up under `model.`."""
    return (name.startswith(_GGUF_TEXT_TOWER_NAMESPACE + ".")
            and renamed.startswith("language_model.")
            and not renamed.startswith(_GGUF_TEXT_TOWER_NAMESPACE + "."))


def _mlx_moe_parent_substitutions(renames):
    substitutions = [("", "")]
    for name, renamed in renames.items():
        head = len(os.path.commonprefix([name, renamed]))
        tail = len(os.path.commonprefix([name[::-1], renamed[::-1]]))
        replaced, replacement = name[head:len(name) - tail], renamed[head:len(renamed) - tail]
        if replaced and (replaced, replacement) not in substitutions:
            substitutions.append((replaced, replacement))
    return substitutions


def _mlx_moe_probe_tensor(shape, value):
    return mx.full(tuple(min(dim, 2) for dim in shape), value, dtype=mx.float32)


def _mlx_moe_probe_is_stacked_in_order(stacked, num_experts):
    shape = getattr(stacked, "shape", None)
    if shape is None or len(shape) < 1 or shape[0] != num_experts:
        return False
    try:
        markers = mx.reshape(stacked, (num_experts, -1))[:, 0]
        return bool(
            mx.array_equal(markers, mx.arange(num_experts, dtype=markers.dtype))
        )
    except Exception:
        return False


def _candidate_mlx_moe_unstack_plans(stacked, parents=(("", ""),)):
    for parent in parents:
        for group in _MOE_EXPERT_GROUPS:
            for leaf_alias in _MOE_EXPERT_LEAF_ALIASES:
                plan = {
                    name: _mlx_moe_expert_names(
                        name, num_experts, group, leaf_alias, parent
                    )
                    for name, num_experts in stacked.items()
                }
                if all(names is not None for names in plan.values()):
                    yield plan


def _build_mlx_moe_expert_unstack_plan(model, stacked, staged, parents=(("", ""),)):
    sanitizers = _mlx_moe_sanitizers(model)
    # Sanitizers read non-expert weights too, so replay against the whole checkpoint.
    others = {name: tensor for name, tensor in staged.items() if name not in stacked}
    for plan in _candidate_mlx_moe_unstack_plans(stacked, parents):
        probe = dict(others)
        for name, expert_names in plan.items():
            slice_shape = tuple(staged[name].shape)[1:]
            for expert, expert_name in enumerate(expert_names):
                probe[expert_name] = _mlx_moe_probe_tensor(slice_shape, expert)
        if len(probe) != len(others) + sum(len(v) for v in plan.values()):
            continue
        for sanitizer in sanitizers:
            try:
                sanitized = _mlx_moe_sanitized_probe(sanitizer, probe)
            except Exception:
                continue
            if all(
                _mlx_moe_probe_is_stacked_in_order(sanitized.get(name), stacked[name])
                for name in plan
            ):
                return plan
    return None


# From the sanitizer's constant pool, not a table, so unanticipated architectures work.
_MOE_VOCABULARY_DEPTH = 5
_MOE_VOCABULARY_UBIQUITY = 0.5
_MOE_VOCABULARY_CALLS = 2


def _mlx_sanitizer_own_functions(found, package, mentioned):
    def owned(value):
        return (inspect.isfunction(value)
                and (getattr(value, "__module__", "") or "").split(".")[0] == package)

    if isinstance(found, types.ModuleType) and "sanitize" in mentioned:
        helper = vars(found).get("sanitize")
        return [helper] if owned(helper) else []
    if isinstance(found, type):
        return [value for name, value in vars(found).items()
                if name in mentioned and owned(value)]
    return [found] if owned(found) else []


def _mlx_sanitizer_code(sanitizers):
    """Stays in the model's own package: walking into mlx or numpy would add a vocabulary of everything."""
    reached, walked = [], set()

    def walk(function, calls):
        code = getattr(function, "__code__", None)
        if code is None or code in walked:
            return
        walked.add(code)
        reached.append(code)
        if calls >= _MOE_VOCABULARY_CALLS:
            return
        package = (getattr(function, "__module__", "") or "").split(".")[0]
        namespace = getattr(function, "__globals__", None) or {}
        # Before Python 3.12 (PEP 709) a comprehension has its own code object, hiding names from co_names.
        names, mentioned, pending = [], set(), [code]
        while pending:
            current = pending.pop(0)
            for name in current.co_names:
                if name not in mentioned:
                    mentioned.add(name)
                    names.append(name)
            pending.extend(const for const in current.co_consts
                           if hasattr(const, "co_consts"))
        for name in names:
            for called in _mlx_sanitizer_own_functions(
                namespace.get(name), package, mentioned
            ):
                walk(called, calls + 1)

    for sanitizer in sanitizers:
        for owner in getattr(sanitizer, "owners", (sanitizer,)):
            walk(getattr(type(owner), "sanitize", None), 0)
    return reached


def _mlx_sanitizer_constants(codes, keep):
    found = []

    def collect(obj, depth):
        if depth > _MOE_VOCABULARY_DEPTH:
            return
        if keep(obj):
            found.append(obj)
        if isinstance(obj, (tuple, list, frozenset)):
            for item in obj:
                collect(item, depth + 1)
        elif hasattr(obj, "co_consts"):
            for item in obj.co_consts:
                collect(item, depth + 1)

    for code in codes:
        collect(code, 0)
    return found


def _mlx_sanitizer_vocabulary(sanitizers):
    found = _mlx_sanitizer_constants(
        _mlx_sanitizer_code(sanitizers), lambda obj: isinstance(obj, str))
    return sorted({f for f in found if len(f) > 1 and not f.isspace()})


def _mlx_sanitizer_fusion_groups(sanitizers):
    """Each tuple of names a sanitizer holds is one fuser's inputs in concatenation order."""
    def named(obj):
        return (isinstance(obj, tuple) and 1 < len(obj) <= _MOE_SPLIT_PARTS
                and len(set(obj)) == len(obj)
                and all(isinstance(item, str) and len(item) > 1 for item in obj))

    found = {}
    for code in _mlx_sanitizer_code(sanitizers):
        groups = _mlx_sanitizer_constants([code], named)
        if not groups:
            continue
        fragments = {f for f in _mlx_sanitizer_constants(
            [code], lambda obj: isinstance(obj, str))
            if len(f) > 1 and not f.isspace()}
        for group in groups:
            found.setdefault(tuple(group), set()).update(fragments)
    return [(group, sorted(fragments)) for group, fragments in sorted(found.items())]


def _mlx_moe_rename_candidates(vocabulary, names, ubiquity=_MOE_VOCABULARY_UBIQUITY):
    """A ubiquity of 1 offers every fragment, which is right once names is already narrowed."""
    limit = max(1, int(len(names) * ubiquity))
    for replaced in vocabulary:
        carried = [name for name in names if replaced in name]
        if not carried:
            continue
        # A fragment on most tensors is skipped unless every carrier starts with it, as in a relocated namespace.
        relocation = len(carried) > limit
        if relocation and not all(name.startswith(replaced) for name in carried):
            continue
        # A relocation moves a namespace, so only its own components reordered are offered.
        components = sorted(part for part in replaced.split(".") if part)
        for replacement in vocabulary:
            if replacement == replaced:
                continue
            if relocation and sorted(
                part for part in replacement.split(".") if part
            ) != components:
                continue
            yield replaced, replacement
        # Deletion: mlx-lm appends `.weight` to a name carried bare.
        yield replaced, ""


def _mlx_moe_renamed(names, replaced, replacement):
    renamed = {}
    for name in names:
        if replaced in name:
            candidate = name.replace(replaced, replacement)
            if candidate != name:
                renamed[name] = candidate
    return renamed if len(set(renamed.values())) == len(renamed) else {}


# Tensor n is marked base + n * spread; two unlike probes tell a constant offset from a scale or swap.
_MOE_PROBE_MARKERS = ((3.0, 1.0), (5.0, 7.0))

def _mlx_moe_replay_marker(shape, value):
    """1-D markers stay whole, since a truncated corner would read a shift as a constant."""
    if len(shape) == 1:
        return mx.full(shape, value, dtype=mx.float32)
    shape = tuple(min(dim, 2) for dim in shape)
    size = 1
    for dim in shape:
        size *= dim
    return mx.reshape(mx.arange(size, dtype=mx.float32), shape) + value


def _mlx_moe_constant_offset(sanitized, marker):
    # Identity settles almost every tensor; the comparison below costs a sync each.
    if sanitized is marker:
        return 0.0
    if sanitized is None or tuple(getattr(sanitized, "shape", ())) != tuple(marker.shape):
        return None
    try:
        difference = mx.reshape(sanitized.astype(mx.float32) - marker, (-1,))
        if not bool(mx.all(difference == difference[0])):
            return None
        constant = float(difference[0])
        # Only a full-width probe proves a constant, so wider ones must be untouched.
        if constant and len(marker.shape) != 1:
            return None
        return constant
    except Exception:
        return None


# Axis moves as (source, destination), HF to MLX, e.g. Kimi Linear's KDA convolutions.
_MOE_TENSOR_LAYOUTS = ((2, 1), (1, 0), (2, 0))


def _mlx_moe_replay_match(sanitized, marker):
    """Returns (added constant, axis move), or None when neither explains the change."""
    if sanitized is marker:
        return 0.0, None
    if sanitized is None:
        return None
    constant = _mlx_moe_constant_offset(sanitized, marker)
    if constant is not None:
        return constant, None
    shape = tuple(getattr(sanitized, "shape", ()))
    if sorted(shape) != sorted(tuple(marker.shape)):
        return None
    for source, destination in _MOE_TENSOR_LAYOUTS:
        if max(source, destination) >= len(marker.shape):
            continue
        if _mlx_arrays_match(sanitized, mx.moveaxis(marker, source, destination)):
            return 0.0, (source, destination)
    return None


def _mlx_moe_replayed_corrections(sanitizers, proposal, staged, markers=None, required=()):
    markers = {} if markers is None else markers
    for sanitizer in sanitizers:
        corrections, replays = {}, []
        for base, spread in _MOE_PROBE_MARKERS:
            probe = {}
            # A distinct value per tensor, so a swap of two same-shaped ones shows.
            for position, (name, proposed) in enumerate(proposal.items()):
                shape, value = tuple(staged[name].shape), base + position * spread
                if (shape, value) not in markers:
                    markers[shape, value] = _mlx_moe_replay_marker(shape, value)
                probe[proposed] = markers[shape, value]
            try:
                sanitized = _mlx_moe_sanitized_probe(sanitizer, probe)
            except Exception:
                replays = []
                break
            if not required <= set(sanitized):
                replays = []
                break
            replays.append((probe, sanitized))
        if not replays:
            continue
        for name, proposed in proposal.items():
            found = {
                _mlx_moe_replay_match(sanitized.get(name), probe[proposed])
                for probe, sanitized in replays
            }
            if len(found) == 1 and None not in found:
                corrections[name] = found.pop()
        if corrections:
            return corrections
    return {}


def _completed_mlx_moe_rename_candidate(candidate, corrections, unproven, vocabulary, replay):
    for replaced, replacement in _mlx_moe_rename_candidates(
        vocabulary, [candidate[name] for name in unproven], ubiquity=1
    ):
        repaired = dict(candidate)
        fixed = _mlx_moe_renamed(
            [candidate[name] for name in unproven], replaced, replacement
        )
        if not fixed:
            continue
        for name in unproven:
            repaired[name] = fixed.get(candidate[name], candidate[name])
        # Restoring a name to the one already saved proves nothing.
        if any(repaired[name] == name for name in unproven):
            continue
        if len(set(repaired.values())) != len(repaired):
            continue
        repaired_corrections = replay(repaired, unproven)
        if unproven <= set(repaired_corrections):
            return repaired, repaired_corrections
    return candidate, corrections


# Parts per merge; widening costs a vocabulary factor per part.
_MOE_MERGE_PARTS = 2
_MOE_MERGE_PROBE_WIDTHS = (2, None)
_MOE_MERGE_ROUNDS = 4
# A group of one is carried through under its restored name rather than merged.
_MOE_MERGE_KEPT = ((None,), 0, False)


def _mlx_moe_moved_shape(shape, layout):
    if layout is None:
        return tuple(shape)
    return tuple(mx.moveaxis(mx.zeros(tuple(shape)), layout[1], layout[0]).shape)


def _mlx_moe_group_recipe(parts, recipe):
    return (parts,) + (recipe if len(parts) > 1 else _MOE_MERGE_KEPT)


def _mlx_moe_merged(parts, recipe):
    """A share means the sanitizer fused several tensors into one part, so the result is one slice of it."""
    _, layouts, axis, flattened, *share = recipe
    merged = mx.concatenate(
        [
            part if layout is None else mx.moveaxis(part, layout[1], layout[0])
            for part, layout in zip(parts, layouts)
        ],
        axis=axis,
    )
    if flattened:
        shape = tuple(merged.shape)
        leading = 1
        for dim in shape[: axis + 1]:
            leading *= dim
        merged = mx.reshape(merged, (leading,) + shape[axis + 1 :])
    if share and share[0] is not None:
        index, count = share[0]
        merged = mx.split(merged, count, axis=axis)[index]
    return merged


def _mlx_moe_merge_recipes(shapes):
    ranks = {len(shape) for shape in shapes}
    if len(ranks) != 1:
        return
    rank = ranks.pop()
    choices = [None] + [layout for layout in _MOE_TENSOR_LAYOUTS if max(layout) < rank]
    for layouts in itertools.product(choices, repeat=len(shapes)):
        moved = [
            _mlx_moe_moved_shape(shape, layout)
            for shape, layout in zip(shapes, layouts)
        ]
        for axis in range(rank):
            if any(
                shape[:axis] + shape[axis + 1 :]
                != moved[0][:axis] + moved[0][axis + 1 :]
                for shape in moved
            ):
                continue
            # A reshape hides the difference between a merge and its flattening, so flatter first.
            for flattened in (True, False):
                if flattened and (axis == 0 or axis + 1 == rank):
                    continue
                yield layouts, axis, flattened


def _mlx_moe_merge_groups(staged, substitutions):
    """Parts follow substitution order: checkpoint order could collect a layer's parts the other way round."""
    groups = {}
    for name in staged:
        for rank, (replaced, replacement) in enumerate(substitutions):
            # First match only: `up_proj` sits inside `gate_up_proj`, splitting a group in two.
            if replaced in name:
                target = name.replace(replaced, replacement)
                if target != name:
                    groups.setdefault(target, []).append((rank, name))
                break
    return {
        target: [name for _, name in sorted(parts)] for target, parts in groups.items()
    }


def _mlx_moe_merge_arrivals(staged, vocabulary):
    arrivals = {}
    for replaced, replacement in _mlx_moe_rename_candidates(vocabulary, list(staged)):
        for name, target in _mlx_moe_renamed(staged, replaced, replacement).items():
            if target not in staged:
                arrivals.setdefault(name, {}).setdefault(target, (replaced, replacement))
    return arrivals


def _proved_mlx_moe_merge_recipe(sanitizer, staged, groups, recipes, width,
                                 native=False):
    """Yields (recipe, None) when proved, or (None, name) for a tensor the sanitizer wanted and did not find."""
    merged_parts = {part for parts in groups.values() for part in parts}
    others, floor_probe = {}, {}
    for position, (name, tensor) in enumerate(staged.items()):
        dtype = getattr(tensor, "dtype", mx.float32) if native else mx.float32
        marker = mx.full(tuple(tensor.shape), float(position), dtype=dtype)
        floor_probe[name] = marker
        if name not in merged_parts:
            others[name] = marker
    # The floor: a sanitizer can drop a sibling once the fused tensor is present.
    try:
        # `floor_probe` shares markers with `others`; the probe helper shields them from a sanitizer's in-place `+=`.
        floor = _mlx_moe_sanitized_probe(sanitizer, floor_probe)
    except Exception:
        return
    kept = {name: floor[name] for name in others if name in floor}

    for recipe in recipes:
        probe, expected, seed = {}, {}, 0
        try:
            for target, parts in groups.items():
                markers = []
                for part in parts:
                    shape = tuple(staged[part].shape)
                    if width is not None:
                        shape = shape[:-1] + (min(shape[-1], width),)
                    size = 1
                    for dim in shape:
                        size *= dim
                    marker = mx.reshape(
                        mx.arange(seed, seed + size, dtype=mx.float32), shape
                    )
                    if native:
                        marker = marker.astype(staged[part].dtype)
                    markers.append(marker)
                    expected[part] = marker
                    seed += size
                probe[target] = _mlx_moe_merged(
                    markers, _mlx_moe_group_recipe(parts, recipe)
                )
        except Exception:
            # A truncated probe only fits recipes leaving the last axis alone.
            continue
        probe.update(others)
        try:
            sanitized = _mlx_moe_sanitized_probe(sanitizer, probe)
        except KeyError as missing:
            yield None, missing.args[0] if missing.args else None
            continue
        except Exception:
            continue
        if any(
            not _mlx_arrays_match(sanitized.get(name), value)
            for name, value in kept.items()
        ):
            continue
        # A group at a time: comparing materializes both sides.
        proved = True
        for target, parts in groups.items():
            for part in parts:
                proved = proved and _mlx_arrays_match(
                    sanitized.pop(part, None), expected.pop(part)
                )
            probe.pop(target, None)
            if not proved:
                break
        if proved:
            yield recipe, None
            return


def _confirmed_mlx_moe_merge_recipe(sanitizers, staged, groups, recipes):
    """(first natively confirmed recipe, a tensor name some replay wanted)."""
    wanted = None
    for width in _MOE_MERGE_PROBE_WIDTHS:
        for sanitizer in sanitizers:
            for recipe, missing in _proved_mlx_moe_merge_recipe(
                sanitizer, staged, groups, recipes, width
            ):
                if recipe is None:
                    wanted = wanted or missing
                    continue
                # A float32 corner can support a recipe the tensor contradicts: confirm natively.
                if any(
                    confirmed is not None
                    for confirmed, _ in _proved_mlx_moe_merge_recipe(
                        sanitizer, staged, groups, [recipe], None, native=True
                    )
                ):
                    return recipe, wanted
    return None, wanted


def _mlx_moe_restored_module(name):
    return name.removesuffix(".weight").rsplit(".", 1)[0]


def _completed_mlx_moe_merge_plan(sanitizers, staged, arrivals, groups, substitutions,
                                  recipe):
    """mlx-vlm 0.7.8 expert helpers skip a missing sibling, so siblings join the plan only while replay proves it."""
    modules = {_mlx_moe_restored_module(target) for target in groups}
    claimed = {part for parts in groups.values() for part in parts}
    tried = set(substitutions)
    for name in staged:
        if name in claimed:
            continue
        for target, companion in arrivals.get(name, {}).items():
            if companion in tried or _mlx_moe_restored_module(target) not in modules:
                continue
            tried.add(companion)
            extended = _mlx_moe_merge_groups(staged, substitutions + [companion])
            if (any(extended.get(t) != parts for t, parts in groups.items())
                    or set(extended) & set(staged)):
                continue
            if _confirmed_mlx_moe_merge_recipe(
                sanitizers, staged, extended, [recipe]
            )[0] is not None:
                groups, substitutions = extended, substitutions + [companion]
                claimed = {part for parts in groups.values() for part in parts}
    bare = {target.removesuffix(".weight"): parts for target, parts in groups.items()}
    if (bare.keys() != groups.keys() and len(bare) == len(groups)
            and not set(bare) & set(staged)
            and _confirmed_mlx_moe_merge_recipe(
                sanitizers, staged, bare, [recipe])[0] is not None):
        groups = bare
    return {merged: _mlx_moe_group_recipe(group, recipe)
            for merged, group in groups.items()}


def _proved_mlx_moe_merge_plan(sanitizers, staged, arrivals, target, substitutions,
                               attempted):
    count = len(substitutions)
    for _ in range(_MOE_MERGE_ROUNDS):
        groups = _mlx_moe_merge_groups(staged, substitutions)
        parts = groups.get(target)
        if not parts or len(parts) != count or set(groups) & set(staged):
            return None
        shapes = [tuple(staged[part].shape) for part in parts]
        # A recipe is an arrangement, not a size, so groups agree on rank and not extent.
        ranks = {len(shape) for shape in shapes}
        if any(
            {len(staged[part].shape) for part in group} != ranks
            for group in groups.values()
            if len(group) > 1
        ):
            return None
        grouping = tuple(sorted((t, tuple(g)) for t, g in groups.items()))
        if grouping in attempted:
            return None
        attempted.add(grouping)
        recipe, wanted = _confirmed_mlx_moe_merge_recipe(
            sanitizers, staged, groups, list(_mlx_moe_merge_recipes(shapes)))
        if recipe is not None:
            return _completed_mlx_moe_merge_plan(
                sanitizers, staged, arrivals, groups, substitutions, recipe)
        # A sanitizer popping a sibling throws naming what it wanted: read the companion off it.
        claimed = {part for group in groups.values() for part in group}
        companion = next(
            (
                arrivals[name][wanted]
                for name in staged
                if wanted in arrivals.get(name, ()) and name not in claimed
            ),
            None,
        )
        if companion is None or companion in substitutions:
            return None
        substitutions = substitutions + [companion]
    return None


def _build_mlx_moe_merge_plan(model, staged, sanitizers=None):
    """Recovers tensors a sanitizer split, such as GraniteMoE's fused gate/up projection."""
    owned = _mlx_moe_sanitizers(model)
    vocabulary = _mlx_sanitizer_vocabulary(owned)
    if not vocabulary:
        return {}
    # The vocabulary stays the model's own: a wrapped sanitizer has no fragments.
    sanitizers = sanitizers or owned
    arrivals = _mlx_moe_merge_arrivals(staged, vocabulary)
    collected = {}
    for name, targets in arrivals.items():
        for target in targets:
            collected.setdefault(target, []).append(name)

    attempted = set()
    for target, sources in collected.items():
        for chosen in itertools.permutations(sources, _MOE_MERGE_PARTS):
            if len({len(staged[name].shape) for name in chosen}) != 1:
                continue
            substitutions = [arrivals[name][target] for name in chosen]
            if len({replaced for replaced, _ in substitutions}) != len(chosen):
                continue
            plan = _proved_mlx_moe_merge_plan(
                sanitizers, staged, arrivals, target, substitutions, attempted
            )
            if plan:
                return plan
    return {}


class _MlxRelabelledSanitizer:

    def __init__(self, inner, renames):
        self.inner, self.renames = inner, renames
        self.owners = getattr(inner, "owners", (inner,))

    def sanitize(self, weights):
        return {self.renames.get(name, name): tensor
                for name, tensor in self.inner.sanitize(weights).items()}


def _build_mlx_moe_renamed_merge_plan(model, staged, renames):
    """Covers splits that also relocate (Qwen3-VL-MoE): a merge is one substitution away only once renamed."""
    if not renames:
        return {}
    renamed = {renames.get(name, name): tensor for name, tensor in staged.items()}
    if len(renamed) != len(staged):
        return {}
    merges = _build_mlx_moe_merge_plan(
        model, renamed,
        [_MlxRelabelledSanitizer(sanitizer, renames)
         for sanitizer in _mlx_moe_sanitizers(model)],
    )
    staged_names = {proved: name for name, proved in renames.items()}
    restored = {}
    for target, (parts, *recipe) in merges.items():
        parts = [staged_names.get(part, part) for part in parts]
        # A group no rename touched was already covered by the first search.
        if all(part not in renames for part in parts):
            continue
        restored[target] = (parts, *recipe)
    return restored


def _mlx_moe_expert_stacks(staged):
    """DBRX builds expert names with f-strings, so a run of indices identifies the group, not a fragment."""
    runs = {}
    for name in staged:
        components = name.split(".")
        for position, component in enumerate(components):
            if component.isdigit() and str(int(component)) == component:
                key = (".".join(components[:position]),
                       ".".join(components[position + 1:]))
                runs.setdefault(key, {})[int(component)] = name
    return {key: [found[index] for index in range(len(found))]
            for key, found in runs.items()
            if len(found) > 1 and sorted(found) == list(range(len(found)))}


def _mlx_moe_stack_recipes(rank, count):
    """Parts all share one layout, so the search is layouts times axes, not layouts to the expert count."""
    choices = [None] + [layout for layout in _MOE_TENSOR_LAYOUTS
                        if max(layout) < rank]
    for layout in choices:
        for axis in range(rank):
            for flattened in (True, False):
                if flattened and (axis == 0 or axis + 1 == rank):
                    continue
                yield (layout,) * count, axis, flattened


def _proved_mlx_moe_expert_stack(sanitizers, staged, heads, tail, fragment,
                                 recipes):
    stripped = fragment.strip(".")
    if not stripped or "." in stripped:
        return None
    # DBRX's converter reads the fused name only without the `.weight` mlx-lm appends.
    for trimmed in (False, True):
        groups = {}
        for head, parts in heads.items():
            target = ".".join(filter(None, (head, stripped, tail)))
            if trimmed:
                if not target.endswith(".weight"):
                    break
                target = target[: -len(".weight")]
            groups[target] = parts
        if len(groups) != len(heads):
            continue
        # A group cannot rebuild its own part, and the floor holds the parts out.
        if any(target in parts for target, parts in groups.items()):
            continue
        for width in _MOE_MERGE_PROBE_WIDTHS:
            for sanitizer in sanitizers:
                for recipe, _ in _proved_mlx_moe_merge_recipe(
                    sanitizer, staged, groups, recipes, width
                ):
                    if recipe is None or not any(
                        confirmed is not None
                        for confirmed, _ in _proved_mlx_moe_merge_recipe(
                            sanitizer, staged, groups, [recipe], None, native=True
                        )
                    ):
                        continue
                    return {target: (parts, *recipe)
                            for target, parts in groups.items()}
    return None


def _build_mlx_moe_expert_stack_plan(model, staged):
    sanitizers = _mlx_moe_sanitizers(model)
    vocabulary = _mlx_sanitizer_vocabulary(sanitizers)
    if not vocabulary:
        return {}
    # Grouping by the tail separates a run of expert indices from one of layer indices.
    by_tail = {}
    for (head, tail), parts in _mlx_moe_expert_stacks(staged).items():
        by_tail.setdefault(tail, {})[head] = parts

    plan = {}
    for tail, heads in sorted(by_tail.items()):
        ranks = {len(staged[part].shape) for parts in heads.values() for part in parts}
        counts = {len(parts) for parts in heads.values()}
        if len(ranks) != 1 or len(counts) != 1:
            continue
        recipes = list(_mlx_moe_stack_recipes(ranks.pop(), counts.pop()))
        for fragment in vocabulary:
            proved = _proved_mlx_moe_expert_stack(
                sanitizers, staged, heads, tail, fragment, recipes
            )
            if proved:
                plan.update(proved)
                break
    return plan


# How many tensors one staged tensor splits back into; longer is a name table.
_MOE_SPLIT_PARTS = 4


def _mlx_moe_split_recipes(rank, count):
    """Tries both directions of each axis move, since a split applies the move to the parts it hands over."""
    moves = [layout for layout in _MOE_TENSOR_LAYOUTS if max(layout) < rank]
    # Moved layouts first, identity last: where both replay the moved one is right.
    for layout in moves + [(after, before) for before, after in moves] + [None]:
        for axis in range(rank):
            yield (layout,), axis


def _proved_mlx_moe_name_split(sanitizer, staged, source, proposals, recipes):
    others = {name: mx.full(tuple(tensor.shape), float(position), dtype=mx.float32)
              for position, (name, tensor) in enumerate(staged.items())
              if name != source}
    try:
        floor = sanitizer.sanitize(dict(others))
    except Exception:
        return None
    kept = {name: floor[name] for name in others if name in floor}

    shape = tuple(staged[source].shape)
    for layouts, axis in recipes:
        for targets in proposals:
            if shape[axis] % len(targets):
                continue
            part = shape[:axis] + (shape[axis] // len(targets),) + shape[axis + 1:]
            size, seed, markers = 1, 0, []
            for dim in part:
                size *= dim
            for _ in targets:
                markers.append(mx.reshape(
                    mx.arange(seed, seed + size, dtype=mx.float32), part))
                seed += size
            try:
                expected = mx.concatenate(markers, axis=axis)
                layout = layouts[0]
                probe = dict(others)
                for name, marker in zip(targets, markers):
                    probe[name] = (marker if layout is None
                                   else mx.moveaxis(marker, layout[0], layout[1]))
                sanitized = sanitizer.sanitize(probe)
            except Exception:
                continue
            if not _mlx_arrays_match(sanitized.get(source), expected):
                continue
            if any(not _mlx_arrays_match(sanitized.get(name), value)
                   for name, value in kept.items()):
                continue
            return targets, layouts, axis
    return None


def _build_mlx_moe_name_split_plan(model, staged, claimed):
    """Recovers tensors a sanitizer fused into one, as glm5_next does with a layer's three KDA convolutions."""
    sanitizers = _mlx_moe_sanitizers(model)
    groups = _mlx_sanitizer_fusion_groups(sanitizers)
    if not groups:
        return {}

    plan = {}
    for source in sorted(staged):
        if source in claimed or _kept_for_the_gguf_converter(source):
            continue
        rank = len(staged[source].shape)
        proposals = []
        for group, fragments in groups:
            for replaced in fragments:
                if replaced not in source or replaced in group:
                    continue
                targets = [source.replace(replaced, name) for name in group]
                if len(set(targets)) != len(targets) or any(
                    name == source or name in staged for name in targets
                ):
                    continue
                if targets not in proposals:
                    proposals.append(targets)
        if not proposals:
            continue
        recipes = list(_mlx_moe_split_recipes(rank, len(proposals[0])))
        for sanitizer in sanitizers:
            proved = _proved_mlx_moe_name_split(
                sanitizer, staged, source, proposals, recipes)
            if proved is None:
                continue
            targets, layouts, axis = proved
            for index, name in enumerate(targets):
                plan[name] = ([source], layouts, axis, False, (index, len(targets)))
            break
    return plan


def _mlx_moe_merge_placement(files, merges):
    """Rewriting a shard drops its parts, so each merge goes to the first shard holding any of its parts."""
    owned, owner, anchors = {}, {}, {}
    if merges:
        consumed = {part for parts, *_ in merges.values() for part in parts}
        for file in files:
            for name in mx.load(str(file)):
                if name in consumed:
                    owner[name] = file
        for target, recipe in merges.items():
            anchor = min(recipe[0], key=lambda part: files.index(owner[part]))
            owned.setdefault(owner[anchor], {})[target] = recipe
            anchors[target] = anchor
    return owned, owner, anchors


def _mlx_moe_written_order(files, plan, merges, owned):
    """Read-back order depends only on names, so one-byte files stand in for the checkpoint."""
    consumed = {part for parts, *_ in merges.values() for part in parts}
    order = []
    with tempfile.TemporaryDirectory() as directory:
        probe = Path(directory) / "order.safetensors"
        for file in files:
            names = []
            for name in mx.load(str(file)):
                if name not in consumed:
                    names.extend(plan.get(name) or (name,))
            names.extend(owned.get(file, ()))
            if not names:
                continue
            mx.save_safetensors(
                str(probe), {name: mx.zeros((1,), dtype=mx.uint8) for name in names}
            )
            order.extend(mx.load(str(probe)))
    return order


def _mlx_moe_shard_merges(file, tensors, owner, owned):
    """A function rather than a block, so the loaded shards are released on return."""
    built, loaded = {}, {}
    for target, recipe in owned.items():
        parts = recipe[0]
        values = {}
        for part_file in {owner[part] for part in parts}:
            if part_file == file:
                shard = tensors
            else:
                # Cached: one shard can anchor a merge per layer, a descriptor apiece if reopened.
                shard = loaded.get(part_file)
                if shard is None:
                    shard = loaded[part_file] = mx.load(str(part_file))
            values.update({part: shard[part] for part in parts
                           if owner[part] == part_file})
        built[target] = _mlx_moe_merged([values[part] for part in parts], recipe)
    return built


def _mlx_moe_rewritten_checkpoint(staged, plan, offsets, layouts, merges):
    """Returns None if two names collide: they would land in different shards and the index picks by position."""
    consumed = {part for parts, *_ in merges.values() for part in parts}
    written = {
        target: _mlx_moe_merged([staged[part] for part in recipe[0]], recipe)
        for target, recipe in merges.items()
    }
    for name, tensor in staged.items():
        if name in consumed:
            continue
        offset = offsets.get(name)
        if offset:
            tensor = (tensor - offset).astype(tensor.dtype)
        layout = layouts.get(name)
        if layout:
            tensor = mx.moveaxis(tensor, layout[1], layout[0])
        expert_names = plan.get(name) or (name,)
        values = ((tensor,) if len(expert_names) == 1
                  else [tensor[expert] for expert in range(len(expert_names))])
        for expert_name, value in zip(expert_names, values):
            if expert_name in written:
                return None
            written[expert_name] = value
    return written


def _confirmed_mlx_moe_rewrite(sanitizers, files, plan, offsets, layouts, merges,
                               restored=(), owned=None):
    """Compares all tensors at once, not markers, which bfloat16 cannot tell apart."""
    claimed = set(plan) | set(offsets) | set(layouts)
    claimed.update(part for parts, *_ in merges.values() for part in parts)
    order = _mlx_moe_written_order(files, plan, merges, owned or {})
    for sanitizer in sanitizers:
        floor = _mlx_moe_floor_names(sanitizer, files, claimed)
        if floor is None:
            continue
        # Which written names each staged tensor accounts for, to release both early.
        produced, required = {}, floor - set(restored)
        for file in files:
            for name in mx.load(str(file)):
                produced[name] = tuple(plan.get(name) or (name,))
        for parts, *_ in merges.values():
            for part in parts[:-1]:
                produced[part] = ()
        for target, (parts, *_) in merges.items():
            produced[parts[-1]] = (target,)
        # Replayed in both orders, since sanitize may depend on the order of names.
        forwards = _replayed_mlx_moe_rewrite(
            sanitizer, files, plan, offsets, layouts, merges, produced, required,
            order, reverse=False)
        if forwards is _MOE_REWRITE_COLLIDES:
            return False
        if forwards is None:
            continue
        # Compared as the second replay produces it, holding one residue not both.
        if _replayed_mlx_moe_rewrite(
            sanitizer, files, plan, offsets, layouts, merges, produced, required,
            order, reverse=True, mirrored=forwards
        ) is not None:
            return True
    return False


def _mlx_moe_floor_names(sanitizer, files, claimed):
    required = set()
    try:
        floor = sanitizer.sanitize(_mlx_staged_checkpoint(files))
        for file in files:
            for name, tensor in mx.load(str(file)).items():
                if name in claimed or _mlx_tensors_identical(
                    floor.pop(name, None), tensor
                ):
                    required.add(name)
                tensor = None
    except Exception:
        return None
    return required


_MOE_REWRITE_COLLIDES = object()


def _replayed_mlx_moe_rewrite(sanitizer, files, plan, offsets, layouts, merges,
                              produced, required, order, reverse, mirrored=None):
    """None means failure; run one replay at a time, since each holds every shard."""
    try:
        written = _mlx_moe_rewritten_checkpoint(
            _mlx_staged_checkpoint(files), plan, offsets, layouts, merges)
        if written is None:
            return _MOE_REWRITE_COLLIDES
        # Read-back order follows the rewritten names, not the staged order.
        written = {name: written[name] for name in
                   (reversed(order) if reverse else order) if name in written}
        out = sanitizer.sanitize(dict(written))
        # One at a time, dropped from every mapping holding it.
        unaccounted = {}
        for file in files:
            for name, tensor in mx.load(str(file)).items():
                replayed = out.pop(name, None)
                if name in required:
                    if not _mlx_tensors_identical(replayed, tensor):
                        return None
                elif not _kept_mlx_moe_residue(unaccounted, mirrored, name,
                                               _mlx_tensor_held(replayed)):
                    return None
                tensor = replayed = None
                for written_name in produced[name]:
                    written.pop(written_name, None)
        for name in list(out):
            if not _kept_mlx_moe_residue(unaccounted, mirrored, name,
                                         _mlx_tensor_held(out.pop(name))):
                return None
        # Leftovers: a name the other replay produced and this one did not.
        if mirrored:
            return None
    except Exception:
        return None
    return unaccounted


def _kept_mlx_moe_residue(unaccounted, mirrored, name, tensor):
    if mirrored is None:
        unaccounted[name] = tensor
        return True
    if name not in mirrored:
        return False
    return _mlx_tensors_identical(mirrored.pop(name), tensor)


def _mlx_tensor_held(tensor):
    """A copy owning its memory, since a replay's output can be a view of a shard."""
    if tensor is None:
        return None
    held = mx.array(tensor)
    mx.eval(held)
    return held


def _build_mlx_moe_rename_plan(model, staged, split_plan, exclude=()):
    sanitizers = _mlx_moe_sanitizers(model)
    vocabulary = _mlx_sanitizer_vocabulary(sanitizers)
    if not vocabulary:
        return {}, {}, {}

    # A relocated MoE block renames experts and router together.
    claimed = {}
    for name, expert_names in (split_plan or {}).items():
        for expert_name in expert_names:
            claimed[expert_name] = mx.zeros(
                tuple(staged[name].shape)[1:], dtype=staged[name].dtype
            )

    markers = {}

    def replay(proposal, required=frozenset()):
        probe = dict(proposal)
        probe.update((name, name) for name in claimed)
        return _mlx_moe_replayed_corrections(
            sanitizers, probe, {**staged, **claimed}, markers, required
        )

    claimed_names = frozenset(claimed)

    def produced_once(proposal):
        """Two tensors given the same produced name would reach the replay as a single probe entry."""
        produced = proposal.values()
        return len(set(produced)) == len(proposal) and claimed_names.isdisjoint(produced)

    # Stacked expert tensors are recovered by splitting, so hold them out here.
    held = set(split_plan or {}) | set(exclude)
    open_names = [name for name in staged if name not in held]
    proposal = {name: name for name in open_names}
    # The floor: whatever the sanitizer reproduces from the checkpoint must survive.
    corrections = replay(proposal)
    baseline = set(corrections)
    for replaced, replacement in _mlx_moe_rename_candidates(vocabulary, open_names):
        renamed = _mlx_moe_renamed(proposal.values(), replaced, replacement)
        if not renamed:
            continue
        candidate = {
            name: renamed.get(proposed, proposed)
            for name, proposed in proposal.items()
        }
        recovered = {name for name, p in candidate.items() if p != name}
        # Recovered names may be refined, never dropped: mapping one back passes by vacancy.
        if not produced_once(candidate):
            continue
        if not recovered >= {name for name, p in proposal.items() if p != name}:
            continue
        candidate_corrections = replay(candidate, baseline - recovered)
        # One relocation can move two ways at once (Kimi Linear), so complete on what missed.
        unproven = (baseline | recovered) - set(candidate_corrections)
        if unproven and unproven <= recovered:
            candidate, candidate_corrections = _completed_mlx_moe_rename_candidate(
                candidate, candidate_corrections, unproven, vocabulary, replay
            )
            if not produced_once(candidate):
                continue
            recovered = {name for name, p in candidate.items() if p != name}
        # `recovered` stops a name the sanitizer drops being renamed on no evidence.
        if set(candidate_corrections) >= baseline | recovered:
            proposal, corrections = candidate, candidate_corrections
    # Where several spellings replay alike, prefer the loaded checkpoint's namespace.
    restored = {name: _GGUF_TEXT_TOWER_NAMESPACE + renamed[len("language_model"):]
                for name, renamed in proposal.items()
                if _mlx_moe_dropped_the_gguf_namespace_in_the_tower(name, renamed)}
    if restored:
        candidate = {**proposal, **restored}
        recovered = {name for name, p in candidate.items() if p != name}
        candidate_corrections = replay(candidate, set(corrections) - recovered)
        # Against what the search settled on: the floor is met by construction.
        if (produced_once(candidate)
                and set(candidate_corrections) >= set(corrections) | recovered):
            proposal, corrections = candidate, candidate_corrections
    constants = {name: constant for name, (constant, _) in corrections.items() if constant}
    layouts = {name: layout for name, (_, layout) in corrections.items() if layout}
    renames = {name: p for name, p in proposal.items() if p != name}
    return renames, constants, layouts


# Projections llama.cpp maps under `model.layers.{bid}.`; deliberately wider than one architecture needs.
_GGUF_MAPPED_LAYER_LEAVES = frozenset((
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
))


def _kept_for_the_gguf_converter(name):
    """Errs towards keeping, as dropping a name the converter reads breaks exports."""
    parts = name.split(".")
    return (len(parts) > 4 and parts[0] == "model" and parts[1] == "layers"
            and parts[2].isdigit()
            and ".".join(parts[3:-1]) in _GGUF_MAPPED_LAYER_LEAVES)


def _mlx_staged_checkpoint(files):
    staged = {}
    for file in files:
        staged.update(mx.load(str(file)))
    return staged


def _mlx_staged_tensor_stubs(files):
    # Planning never reads a value, so stand-ins let each shard close again.
    staged = {}
    for file in files:
        for name, tensor in mx.load(str(file)).items():
            staged[name] = mx.zeros(tensor.shape, dtype=tensor.dtype)
    return staged


def _mlx_experts_to_split(model, files):
    staged = _mlx_staged_tensor_stubs(files)
    stacked = _mlx_stacked_expert_tensor_names(model, staged)
    return _build_mlx_moe_expert_unstack_plan(
        model, stacked, staged, [_GGUF_TEXT_TOWER_ON_THE_HUB]) if stacked else None


def _plan_mlx_moe_gguf_rewrite(model, files, source_norm_offsets=None,
                               source_layouts=()):
    staged = _mlx_staged_tensor_stubs(files)
    stacked = _mlx_stacked_expert_tensor_names(model, staged)
    # A block relocation shows as ordinary renames on its router and shared experts.
    parents = _mlx_moe_parent_substitutions(
        _build_mlx_moe_rename_plan(model, staged, None, exclude=stacked)[0]
    )
    # The pass before named everything else the Hub's way, so no rename marks where experts go.
    parents = [*parents, *({_GGUF_TEXT_TOWER_ON_THE_HUB} - set(parents))]
    # Architectures llama.cpp already maps stacked (Llama 4) have no names to recover.
    split = (
        _build_mlx_moe_expert_unstack_plan(model, stacked, staged, parents)
        if stacked
        else None
    )
    # Split tensors have no staged counterpart to rename: rebuild first, then exclude.
    merges = _build_mlx_moe_expert_stack_plan(model, staged)
    merges.update(_build_mlx_moe_merge_plan(model, staged))
    consumed = {part for parts, *_ in merges.values() for part in parts}
    renames, offsets, layouts = _build_mlx_moe_rename_plan(
        model, staged, split, exclude=consumed
    )
    for name in staged:
        if _NGRAM_PARTS in name:
            renames[name] = renames.get(name, name).replace(_NGRAM_PARTS, _NGRAM_PARTS_ON_THE_HUB).replace(
                *_GGUF_TEXT_TOWER_ON_THE_HUB)
    # Splitting plus relocating needs the relocation proved first.
    late = _build_mlx_moe_renamed_merge_plan(model, staged, renames)
    # A part enters its merge as the checkpoint holds it, so drop its own rename.
    for parts, *_ in late.values():
        for part in parts:
            renames.pop(part, None)
            offsets.pop(part, None)
            layouts.pop(part, None)
    merges.update(late)
    # A fused tensor has no staged counterpart, so drop its rename: parts carry it now.
    fused = _build_mlx_moe_name_split_plan(
        model, staged,
        set(merges) | {part for parts, *_ in merges.values() for part in parts}
        | set(split or {}))
    for parts, *_ in fused.values():
        for part in parts:
            renames.pop(part, None)
            offsets.pop(part, None)
            layouts.pop(part, None)
    merges.update(fused)
    plan = dict(split or {})
    # A rename is a one-name split, so the rewrite below needs no second path.
    plan.update((name, [renamed]) for name, renamed in renames.items())
    # Never subtract twice from what the source measurement already covered.
    offsets = {
        name: constant
        for name, constant in offsets.items()
        if name not in (source_norm_offsets or {})
    }
    # Nor move an axis the pass before this one already moved back.
    layouts = {name: layout for name, layout in layouts.items()
               if name not in (source_layouts or ())}
    if getattr(model, "model_type", None) in ("lfm2", "lfm2_moe", "lfm2-vl", "lfm2_vl"):
        layouts.update((name, (1, 2)) for name, tensor in staged.items() if _mlx_lfm2_conv(name, tensor))
    # Never take away a name the converter already reads.
    plan = {name: names for name, names in plan.items()
            if not _kept_for_the_gguf_converter(name)}
    merges = {target: recipe for target, recipe in merges.items()
              if not any(_kept_for_the_gguf_converter(part) for part in recipe[0])}
    return plan, offsets, layouts, merges


def _prepare_moe_gguf_export_directory(
    path, model=None, source_norm_offsets=_UNMEASURED, source_layouts=()
):
    path = Path(path)
    files = sorted(path.glob("*.safetensors"))
    if source_norm_offsets is _UNMEASURED:
        source_norm_offsets = _mlx_sanitizer_norm_offsets(model)
    plan, offsets, layouts, merges = _plan_mlx_moe_gguf_rewrite(
        model, files, source_norm_offsets, source_layouts
    )
    if not plan and not merges and not offsets and not layouts:
        return 0

    owned, owner, anchors = _mlx_moe_merge_placement(files, merges)
    if not _confirmed_mlx_moe_rewrite(
        _mlx_moe_sanitizers(model), files, plan, offsets, layouts, merges,
        source_norm_offsets or {}, owned,
    ):
        return 0

    name_map = {}
    consumed = {part: target for target, (parts, *_) in merges.items() for part in parts}
    # A split's anchor collects its targets; otherwise the index loses all but one.
    for target, anchor in sorted(anchors.items()):
        name_map[anchor] = name_map.get(anchor, ()) + (target,)
    for target, anchor in sorted(anchors.items()):
        for part in merges[target][0]:
            if part != anchor and part not in name_map:
                name_map[part] = ()

    for file in files:
        tensors = mx.load(str(file))
        if file not in owned and not any(
            name in plan or name in offsets or name in layouts or name in consumed
            for name in tensors
        ):
            continue
        updated = _mlx_moe_shard_merges(file, tensors, owner, owned.get(file, {}))
        for name, tensor in tensors.items():
            if name in consumed:
                continue
            offset = offsets.get(name)
            if offset:
                tensor = (tensor - offset).astype(tensor.dtype)
            layout = layouts.get(name)
            if layout:
                tensor = mx.moveaxis(tensor, layout[1], layout[0])
            expert_names = plan.get(name)
            if expert_names is None:
                updated[name] = tensor
                if offset or layout:
                    name_map[name] = (name,)
                continue
            if len(expert_names) == 1:
                updated[expert_names[0]] = tensor
            else:
                for expert, expert_name in enumerate(expert_names):
                    updated[expert_name] = tensor[expert]
            name_map[name] = expert_names
        held = {id(value): name for name, value in tensors.items()}
        kept = {name: held[id(value)] for name, value in updated.items() if id(value) in held}
        copies = _copied_tensors(file, kept.values())
        tensors.clear()
        with weights_staging(file.parent) as staging:
            tmp_file = Path(staging, file.name)
            _write_safetensors(tmp_file, updated, {name: copies[source] for name, source in kept.items()})
            os.replace(tmp_file, file)

    index_path = path / "model.safetensors.index.json"
    if name_map and index_path.exists():
        with open(index_path, "r") as f:
            index_data = json.load(f)
        weight_map = {}
        for name, shard in index_data.get("weight_map", {}).items():
            for expert_name in name_map.get(name, (name,)):
                weight_map[expert_name] = shard
        index_data["weight_map"] = dict(sorted(weight_map.items()))
        with open(index_path, "w") as f:
            json.dump(index_data, f, indent=4)

    # Some repos hold fewer parts per table than their config says, and the converter counts them.
    parts = len({name.partition(_NGRAM_PARTS_ON_THE_HUB)[2] for names in name_map.values() for name in names
                 if _NGRAM_PARTS_ON_THE_HUB in name})
    config_path = path / "config.json"
    if parts and config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        text = config.get("text_config") or config
        if text.get("split_ngram_parts") not in (None, parts):
            text["split_ngram_parts"] = parts
            config_path.write_text(json.dumps(config, indent=4), encoding="utf-8")

    return len(name_map)


_CORE_SAVE_FILENAMES = {
    "config.json",
    "model.safetensors.index.json",
    "README.md",
    ".gitattributes",
}
_MODEL_WEIGHT_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".gguf",
    ".h5",
    ".msgpack",
    ".onnx",
    ".pt",
    ".pth",
)
_MODEL_SIDECAR_SUFFIXES = (".json", ".jinja", ".model", ".txt", ".py")
# A copied GPTQ/AWQ or ModelOpt descriptor would make this MLX export look packed.
_PACKED_QUANT_SIDECARS = frozenset({"quantize_config.json", "quant_config.json", "hf_quant_config.json"})


def _asset_link_stays_in_the_model(file, source):
    from unsloth_zoo.llama_cpp import asset_link_stays_in_the_model
    return asset_link_stays_in_the_model(file, source)


@contextlib.contextmanager
def _detached_detokenizer(processor):
    """transformers deep-copies processor attributes to serialize, and the naive detokenizer cannot be copied."""
    detokenizer = vars(processor).pop("detokenizer", None) if hasattr(processor, "__dict__") else None
    try:
        yield
    finally:
        if detokenizer is not None:
            processor.detokenizer = detokenizer


def _save_tokenizer(tokenizer, path):
    with _detached_detokenizer(tokenizer):
        tokenizer.save_pretrained(str(path))


def _save_vlm_processor_assets(processor, path, sources=(), adapter_format="mlx"):
    path = Path(path)
    source_dir = next((source for source in reversed(sources) if source is not None), None)
    before = {} if _holds_whole_model(path) else _own_text_files(source_dir, path)
    failures = []
    saved = set()
    asset_names = set()
    recovered = []

    def valid_asset(file):
        try:
            if not file.is_file():
                return False
            if file.suffix == ".json":
                json.loads(file.read_text())
            return True
        except (OSError, ValueError):
            return False

    def copy_assets(source, overwrite=False, source_only=False, complete=True):
        for file in Path(source).rglob("*"):
            relative = file.relative_to(source)
            if not file.is_file() or file.suffix in _MODEL_WEIGHT_SUFFIXES:
                continue
            if any(part.startswith(".") for part in relative.parts):
                continue
            if file.resolve().is_relative_to(path.resolve()):
                continue
            if not _asset_link_stays_in_the_model(file, source):
                failures.append(f"{relative}: symlink leaves the model directory")
                continue
            if file.name in _CORE_SAVE_FILENAMES or file.name == "adapter_config.json":
                continue
            if file.name.startswith(("model-", "pytorch_model")):
                continue
            if source_only and file.suffix not in _MODEL_SIDECAR_SUFFIXES and file.name not in asset_names:
                continue
            if not complete and file.suffix != ".json":
                continue
            target = path / relative
            if relative in saved or (
                not overwrite and target.suffix == ".json" and valid_asset(target)
            ):
                continue
            try:
                if file.suffix == ".json":
                    json.loads(file.read_text())
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, target)
                saved.add(relative)
                if source_only:
                    recovered.append(str(relative))
            except Exception as error:
                failures.append(f"{relative}: {error}")

    def save_component(component, overwrite=True):
        vocab_files = getattr(component, "vocab_files_names", None)
        if isinstance(vocab_files, dict):
            asset_names.update(Path(name).name for name in vocab_files.values() if isinstance(name, str))
        save = getattr(component, "save_pretrained", None)
        if not callable(save):
            return False
        success = True
        try:
            with tempfile.TemporaryDirectory() as staging:
                try:
                    with _detached_detokenizer(component):
                        save(staging)
                except Exception as error:
                    failures.append(f"{type(component).__name__}: {error}")
                    success = False
                # Only JSON can be validated after an interrupted writer.
                copy_assets(staging, overwrite=overwrite, complete=success)
        except Exception as error:
            failures.append(f"{type(component).__name__}: {error}")
            success = False
        return success

    native_saved = save_component(processor, overwrite=True)
    if not native_saved:
        if not failures:
            failures.append(f"{type(processor).__name__} has no save_pretrained")
    # Some processors' save methods omit components or are entirely no-ops.
    names = ("tokenizer", "image_processor", "feature_extractor")
    names += tuple(getattr(processor, "attributes", ()) or ())
    seen = {id(processor)}
    for name in names:
        component = getattr(processor, name, None)
        if component is not None and id(component) not in seen:
            seen.add(id(component))
            save_component(component)

    # A clean legacy save omits processor_config.json on purpose; only a failed one is rebuilt.
    if (not native_saved and Path("processor_config.json") not in saved
            and callable(getattr(processor, "to_dict", None))):
        def serialize_component(value):
            to_dict = getattr(value, "to_dict", None)
            if callable(to_dict):
                return to_dict()
            raise TypeError(f"{type(value).__name__} has no JSON serialization")

        try:
            payload = json.dumps(processor.to_dict(), default=serialize_component, indent=2)
            (path / "processor_config.json").write_text(payload, encoding="utf-8")
            saved.add(Path("processor_config.json"))
        except Exception as error:
            failures.append(f"processor_config.json: {error}")

    if native_saved:
        _drop_unchanged_text_files(source_dir, path, before)
    for source in sources:
        if source is None:
            continue
        try:
            copy_assets(Path(source), source_only=True)
        except Exception as error:
            failures.append(f"processor source: {error}")
    try:
        _settle_adapter_config(path, sources, adapter_format)
    except Exception as error:
        failures.append(f"config.json: {error}")
    if failures:
        print("Unsloth: Adapter saved; processor assets recovered where available: "
              + "; ".join(dict.fromkeys(failures)))
        if recovered:
            print("Unsloth: copied processor source assets: " + ", ".join(recovered))


# A load or a GGUF conversion reads these, and not every tokenizer writes them.
_OWN_TEXT_FILES = ("generation_config.json", "special_tokens_map.json", "chat_template.jinja", "tokenizer.model")


def _own_text_files(src_path, path):
    if not src_path or not os.path.isdir(src_path) or not os.path.isdir(path) or os.path.samefile(src_path, path):
        return {}
    names = (*_OWN_TEXT_FILES, *(f"{file.parent.name}/{file.name}" for file in path.glob("additional_chat_templates/*.jinja")))
    return {
        name: (st.st_mtime_ns, st.st_size, st.st_ino)
        for name in names if (path / name).is_file() for st in [(path / name).stat()]
    }


def _remove_earlier_file(file):
    try:
        file.unlink(missing_ok=True)
        return True
    except OSError as error:
        print(f"Unsloth: Warning: could not remove {file} from an earlier save: {error}")
        return False


def _holds_whole_model(folder):
    return os.path.isdir(folder) and any(
        name.endswith((".safetensors", ".gguf", ".npz", ".h5", ".msgpack", ".onnx", ".index.json"))
        or name.startswith(("pytorch_model", "consolidated"))
        for name in os.listdir(folder)
        if not name.startswith(("adapter", "optimizer_state.")) and not name.endswith("_adapters.safetensors")
        and name not in ("mtp_head.safetensors", "reference.safetensors")
    )


def _is_model_config(file):
    if not file.exists():
        return True  # a dead link
    try:
        text = file.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return False
    try:
        config = json.loads(text)
    except ValueError:
        return not text.strip() or '"model_type"' in text or '"architectures"' in text
    return isinstance(config, dict) and "model_type" in config


def _drop_unchanged_text_files(src_path, path, before):
    """A reused folder keeps no stop tokens, chat template or vocabulary of the model saved there before."""
    after = _own_text_files(src_path, path)
    return [name for name, stamp in before.items() if after.get(name) == stamp and _remove_earlier_file(path / name)]


def _save_tokenizer_and_sidecars(tokenizer, src_path, path, adapter=False):
    before = {} if adapter and _holds_whole_model(path) else _own_text_files(src_path, path)
    _save_tokenizer(tokenizer, path)
    dropped = _drop_unchanged_text_files(src_path, path, before)
    if src_path is not None:
        _copy_source_sidecars(src_path, path, names=dropped if adapter else None)


def _settle_adapter_config(folder, sources, adapter_format, add=True):
    """config.json beside a LoRA: the base model's in the MLX format, none in the PEFT format, since Transformers 5 would look for a whole model there."""
    folder = Path(folder)
    target = folder / "config.json"
    if os.path.lexists(target):
        if _holds_whole_model(folder) or not _is_model_config(target):
            return
    elif not add:
        return
    if adapter_format == "peft":
        _remove_earlier_file(target)
        return
    for source in sources:
        if source is None:
            continue
        config = Path(source) / "config.json"
        if config.is_file() and _asset_link_stays_in_the_model(config, source):
            data = config.read_bytes()
            json.loads(data)
            # Removed first: it may be a link into another model's folder.
            if not (target.is_file() and target.read_bytes() == data) and _remove_earlier_file(target):
                shutil.copyfile(config, target)
            return


def _copy_source_sidecars(src_path, path, names=None):
    copied = 0
    src_path = Path(src_path)
    path = Path(path)
    if not src_path.is_dir():
        return copied
    for source in src_path.iterdir():
        if not source.is_file():
            continue
        name = source.name
        if names is not None and name not in names:
            continue
        if name in _CORE_SAVE_FILENAMES or name == "adapter_config.json":
            continue
        if name in _PACKED_QUANT_SIDECARS:
            continue
        if name.startswith("model-") or name.startswith("pytorch_model"):
            continue
        suffix = source.suffix
        if suffix in _MODEL_WEIGHT_SUFFIXES:
            continue
        if suffix not in _MODEL_SIDECAR_SUFFIXES:
            continue
        if not _asset_link_stays_in_the_model(source, src_path):
            print(f"Unsloth: skipped {name}: symlink leaves the model directory")
            continue
        target = path / name
        if target.exists():
            continue
        shutil.copy2(source, target)
        copied += 1
    return copied

# Keep in sync with saving_utils._merge_rounding_mode; MLX installs ship without torch.
_MLX_MERGE_ROUNDING_MODES = ("auto", "nearest", "stochastic")
_MLX_MERGE_KEEP = 0.98
_MLX_MERGE_SAMPLE_ROWS = 256
_MLX_SR_SEED = 0x2B7E1516


def _mlx_merge_rounding_mode():
    mode = os.environ.get("UNSLOTH_MERGE_ROUNDING", "auto").strip().lower()
    if mode in ("sr", "stochastic_rounding"): mode = "stochastic"
    if mode in ("rtn", "round_to_nearest", ""): mode = "nearest"
    if mode not in _MLX_MERGE_ROUNDING_MODES:
        warnings.warn(
            f"Unsloth: UNSLOTH_MERGE_ROUNDING={mode!r} is not one of {_MLX_MERGE_ROUNDING_MODES}; "
            "using round to nearest.", stacklevel = 2,
        )
        return "nearest"
    return mode


def _mlx_stochastic_round(w, dtype, key):
    """Unbiased (E[out] == w) float32 -> bf16/fp16 rounding, seeded by `key` so a merge is reproducible."""
    import zlib
    rng = mx.random.key(zlib.crc32(str(key).encode("utf-8")) ^ _MLX_SR_SEED)
    if dtype == mx.bfloat16:
        noise = mx.random.randint(0, 1 << 16, w.shape, dtype = mx.uint32, key = rng)
        y = mx.view((mx.view(w, mx.uint32) + noise) & 0xFFFF0000, mx.float32)
        return mx.where(mx.isfinite(w), y, w).astype(dtype)
    r = w.astype(dtype)
    err = w - r.astype(mx.float32)
    bits = mx.view(r, mx.uint16).astype(mx.int32)
    sign, mag = bits & 0x8000, bits & 0x7FFF
    neighbour = mx.where((err > 0) != (sign != 0), mag + 1, mag - 1) | sign
    neighbour = mx.where(mag == 0, mx.where(err < 0, 0x8001, 0x0001), neighbour)
    neighbour = mx.view(neighbour.astype(mx.uint16), dtype)
    p = mx.abs(err) / mx.abs(neighbour.astype(mx.float32) - r.astype(mx.float32))
    return mx.where(mx.random.uniform(shape = w.shape, key = rng) < p, neighbour, r)


def _mlx_round_merged_weight(w, dtype, key, base):
    """float32 `w` in `dtype`; `base` is the weight without the LoRA, float32."""
    mode = _mlx_merge_rounding_mode()
    if dtype not in (mx.bfloat16, mx.float16) or mode == "nearest":
        return w.astype(dtype)
    if mode == "stochastic":
        return _mlx_stochastic_round(w, dtype, key)
    step = max(1, w.size // w.shape[-1] // _MLX_MERGE_SAMPLE_ROWS)
    old, want = (x.reshape(-1, x.shape[-1])[::step] for x in (base, w))
    change = want - old
    kept = mx.sum((want.astype(dtype).astype(mx.float32) - old) * change)
    # Unchanged rows (tokens never seen): the sample may miss the rows the LoRA is in.
    keeps = mx.all(mx.any(change != 0, axis = -1)) & (kept >= _MLX_MERGE_KEEP * mx.sum(change * change))
    # Stays lazy: reading `keeps` here would hold every layer's float32 merge until the save.
    return mx.where(keeps, w.astype(dtype), _mlx_stochastic_round(w, dtype, key))


def _merge_on_quantized_grid(base, delta, magnitude, key):
    """Rounds base + `delta` stochastically on the base's grid; groups that move too far or are nan are requantized."""
    import copy
    import zlib
    bits, size = base.bits, base.group_size
    seed = zlib.crc32(str(key).encode("utf-8")) ^ _MLX_SR_SEED
    # Blocks of about a million weights, chained one after the other, bound peak memory.
    block, parts = max(1, 2 ** 20 // delta.shape[-1]), []
    for start in range(0, delta.size // delta.shape[-1], block):
        packed, scales, biases, change = (
            x.reshape(-1, x.shape[-1])[start:start + block] for x in (base.weight, base.scales, base.biases, delta))
        if parts:
            packed = mx.depends(packed, parts[-1])
        old = mx.dequantize(packed, scales, biases, size, bits, dtype = mx.float32)
        new = old + change
        if magnitude is not None:
            new = (magnitude[start:start + block] / mx.linalg.norm(new, axis = 1))[:, None] * new
        steps = (new - old).reshape(*scales.shape, size) / scales[..., None].astype(mx.float32)
        keep = mx.mean(steps * steps, axis = -1) <= 1 / 9
        one = mx.ones(scales.shape, dtype = mx.float16)
        codes = mx.dequantize(packed, one, mx.zeros_like(one), size, bits).reshape(steps.shape)
        noise = mx.random.uniform(shape = steps.shape, key = mx.random.key(seed + start))
        codes = mx.clip(codes + mx.floor(steps + noise), 0, 2 ** bits - 1).astype(mx.uint64)
        # MLX packs eight codes into `bits` bytes, the first code lowest.
        words = codes.reshape(*scales.shape, -1, 8) << (bits * mx.arange(8, dtype = mx.uint64))
        words = mx.view(mx.sum(words, axis = -1, keepdims = True), mx.uint8)[..., :bits]
        words = mx.view(mx.contiguous(words).reshape(*scales.shape, -1), mx.uint32)
        again = mx.quantize(new.astype(scales.dtype), size, bits)
        words = mx.where(keep[..., None], words, again[0].reshape(words.shape))
        parts.append((words.reshape(packed.shape), mx.where(keep, scales, again[1]), mx.where(keep, biases, again[2])))

    fused = copy.copy(base)
    for name, part in zip(("weight", "scales", "biases"), zip(*parts)):
        fused[name] = mx.concatenate(part).reshape(base[name].shape)
    return fused


def _fuse_mlx_lora_float32(module, dequantize, key):
    """Fuse in float32 and round once, as mlx-lm's fuse rounds repeatedly; None leaves the module to its own fuse."""
    try:
        from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
        from mlx_lm.tuner.dora import DoRAEmbedding, DoRALinear
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
    except Exception:
        return None
    kind = type(module)
    if kind not in (LoRALinear, LoRASwitchLinear, LoRAEmbedding, DoRALinear, DoRAEmbedding):
        return None
    base = module.embedding if kind in (LoRAEmbedding, DoRAEmbedding) else module.linear
    dense_types = {LoRALinear: nn.Linear, DoRALinear: nn.Linear, LoRASwitchLinear: SwitchLinear,
                   LoRAEmbedding: nn.Embedding, DoRAEmbedding: nn.Embedding}
    quant_types = {LoRALinear: nn.QuantizedLinear, DoRALinear: nn.QuantizedLinear,
                   LoRASwitchLinear: QuantizedSwitchLinear, LoRAEmbedding: nn.QuantizedEmbedding}
    if type(base) is dense_types[kind]:
        weight = base.weight
        if not mx.issubdtype(weight.dtype, mx.floating):
            return None
        out_dtype, weight = weight.dtype, weight.astype(mx.float32)
    elif type(base) is quant_types.get(kind):
        args = dict(group_size = base.group_size, bits = base.bits, mode = getattr(base, "mode", "affine"))
        if not dequantize and (args["mode"] != "affine" or _mlx_merge_rounding_mode() == "nearest"):
            return None
        try:
            # The dtype mlx-lm's fuse writes (the scales dtype, else bf16), taken lazily.
            out_dtype = mx.dequantize(base.weight, base.scales, base.get("biases"), **args).dtype
            weight = mx.dequantize(base.weight, base.scales, base.get("biases"), dtype = mx.float32, **args)
        except (TypeError, ValueError):
            return None
    else:
        return None

    from .attention import _stock_runs_nax, _tf32_enabled
    stream = mx.cpu if mx.default_device() == mx.gpu and _tf32_enabled() and _stock_runs_nax() else None
    lora_a = module.lora_a.astype(mx.float32)
    lora_b = module.lora_b.astype(mx.float32)
    scale = float(module.scale)
    if kind is LoRASwitchLinear:
        num_experts, output_dims, input_dims = weight.shape
        delta = mx.matmul(scale * lora_b, lora_a.reshape(num_experts, -1, input_dims), stream = stream)
        fused = SwitchLinear(input_dims, output_dims, num_experts, bias = "bias" in base)
    elif kind in (LoRAEmbedding, DoRAEmbedding):
        delta = mx.matmul(scale * lora_a, lora_b, stream = stream)
        fused = nn.Embedding(*weight.shape)
    else:
        delta = mx.matmul(scale * lora_b.T, lora_a.T, stream = stream)
        output_dims, input_dims = weight.shape
        fused = nn.Linear(input_dims, output_dims, bias = "bias" in base)
    magnitude = module.m.astype(mx.float32) if kind in (DoRALinear, DoRAEmbedding) else None
    if not dequantize and type(base) is not dense_types[kind]:
        return _merge_on_quantized_grid(base, delta, magnitude, key)
    before, weight = weight, weight + delta
    if magnitude is not None:
        weight = (magnitude / mx.linalg.norm(weight, axis = 1))[:, None] * weight
    fused.weight = _mlx_round_merged_weight(weight, out_dtype, key, before)
    if "bias" in base and not isinstance(fused, nn.Embedding):
        fused.bias = base.bias
    return fused


def _fuse_mlx_module(module, dequantize, key=None):
    """A fuse without a dequantize flag (ExtendedLmHead) is called as is; save_merged_model dequantizes afterwards."""
    fused = _fuse_mlx_lora_float32(module, dequantize, key)
    if fused is not None:
        return fused
    fuse = module.fuse
    try:
        parameters = inspect.signature(fuse).parameters
    except (TypeError, ValueError):
        # C extensions can hide their signature; assume the current spelling.
        return fuse(dequantize=dequantize)

    if "dequantize" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    ):
        return fuse(dequantize=dequantize)
    return fuse()

def _model_has_quantized_module(model):
    import mlx.nn as nn

    quantized_types = [nn.QuantizedLinear, nn.QuantizedEmbedding]
    try:
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear
        quantized_types.append(QuantizedSwitchLinear)
    except Exception:
        pass
    quantized_types = tuple(t for t in quantized_types if isinstance(t, type))

    def _is_quantized(module):
        if isinstance(module, quantized_types):
            return True
        # Catches MLA's QuantizedMultiLinear and distributed Quantized*Linear, which match no type above.
        if type(module).__name__.startswith("Quantized"):
            return True
        # mlx.nn QQLinear matches no check above; it has a packed uint32 weight only after eval().
        if hasattr(module, "bits") and hasattr(module, "group_size"):
            weight = getattr(module, "weight", None)
            return weight is not None and weight.dtype == mx.uint32
        return False

    return any(_is_quantized(module) for _, module in model.named_modules())


# Must match the loader's runtime-quantization defaults.
_MERGED_SAVE_QUANT_BITS = 4
_MERGED_SAVE_QUANT_GROUP_SIZE = 64
_MERGED_SAVE_QUANT_MODE = "affine"


def _merged_save_cast_dtypes():
    try:
        from mlx_lm.convert import MODEL_CONVERSION_DTYPES
        return tuple(MODEL_CONVERSION_DTYPES)
    except Exception:
        return ("float16", "bfloat16", "float32")


def _merged_save_cast_dtype(config):
    """mlx-lm reads only torch_dtype, but transformers >= 4.56 writes dtype, so both are checked."""
    if not isinstance(config, dict):
        return None
    candidates = [config.get("torch_dtype"), config.get("dtype")]
    for nested_key in ("text_config", "thinker_config"):
        nested = config.get(nested_key)
        if isinstance(nested, dict):
            candidates += [nested.get("torch_dtype"), nested.get("dtype")]
    allowed = _merged_save_cast_dtypes()
    for name in candidates:
        if isinstance(name, str) and name in allowed:
            return getattr(mx, name, None)
    return None


def _cast_merged_model_to_config_dtype(model, config):
    """Cast before quantizing, as mlx_lm.convert does, so float32 scales and norms do not reach a 4-bit file."""
    from mlx.utils import tree_map_with_path
    from .loader import _cast_dtype

    dtype = _merged_save_cast_dtype(config)
    if dtype is None:
        return model
    cast_dtype = _cast_dtype(model, dtype)
    model.update(tree_map_with_path(
        lambda k, v: v if v.dtype == cast_dtype(k, v) else v.astype(cast_dtype(k, v)), model.parameters(),
    ))
    return model


def _quantize_merged_model_for_save(model):
    """Uses the loader's predicate, not a bare nn.quantize, so embeddings and lm_head are skipped."""
    from mlx_lm.utils import quantize_model
    from .loader import _MLXQuantizationSpec, _compose_mlx_quant_predicate

    spec = _MLXQuantizationSpec(
        enabled=True,
        bits=_MERGED_SAVE_QUANT_BITS,
        group_size=_MERGED_SAVE_QUANT_GROUP_SIZE,
        mode=_MERGED_SAVE_QUANT_MODE,
        source="merged_4bit_save",
    )
    predicate = _compose_mlx_quant_predicate(model, spec, is_vlm=False)
    config = _get_model_config(model) or {}
    # A stale grid breaks the reload (KeyError) or is copied over tensors that do not use it.
    config = _strip_mlx_quantization_metadata(config)
    model = _cast_merged_model_to_config_dtype(model, config)
    model, updated_config = quantize_model(
        model,
        config,
        group_size=_MERGED_SAVE_QUANT_GROUP_SIZE,
        bits=_MERGED_SAVE_QUANT_BITS,
        mode=_MERGED_SAVE_QUANT_MODE,
        quant_predicate=predicate,
    )
    if not _model_has_quantized_module(model):
        # quantize_model() writes the grid from its arguments even when it converted no layer.
        model._config = _strip_mlx_quantization_metadata(updated_config)
        print(
            "Unsloth: save_method='merged_4bit' could not quantize any layer of "
            "this model (no layer is compatible with "
            f"group_size={_MERGED_SAVE_QUANT_GROUP_SIZE}), so it is saved at "
            "full precision, without quantization metadata."
        )
        return model
    model._config = updated_config
    print(
        f"Unsloth: quantizing the merged model to "
        f"{_MERGED_SAVE_QUANT_BITS}-bit "
        f"(group_size={_MERGED_SAVE_QUANT_GROUP_SIZE}, "
        f"mode={_MERGED_SAVE_QUANT_MODE!r}) for save_method='merged_4bit'."
    )
    return model


_ABSENT = object()


def live_state(model):
    """`model.state` minus unread modules, unless the model itself holds arrays: a copy would lose their updates."""
    unread = getattr(model, "_unsloth_unread_modules", ())
    if not unread or any(isinstance(value, mx.array) for value in model.values()):
        return model.state
    return {name: child for name, child in model.state.items() if name not in unread}


def _array_names(tree, names=None):
    """The keys on the way to each array of `tree`, in the order MLX walks it, as one flat list."""
    names = [] if names is None else names
    for key, value in tree.items() if isinstance(tree, dict) else enumerate(tree):
        if isinstance(value, mx.array):
            names.append(key)
        elif isinstance(value, (dict, list, tuple)) and value:
            names.append((key,))
            _array_names(value, names)
            names.append(None)
    return names


def compile_step(step, model, inputs, outputs):
    """MLX writes `outputs` by position, so each set of array names needs its own trace."""
    # The positions Qwen-like models keep from their last forward or generation: dropped, so that they cost no trace.
    kept = [(module, name) for _, module in (model.named_modules() if isinstance(model, nn.Module) else ())
            for name in ("_position_ids", "_rope_deltas") if hasattr(module, name)]
    changes = []  # what each trace that did so added or dropped

    def forget():
        for module, name in kept:
            if getattr(module, name, None) is not None:
                setattr(module, name, None)

    @functools.wraps(step)
    def traced(*args, **kwargs):
        before = _array_names(outputs)
        try:
            result = step(*args, **kwargs)
        finally:
            forget()
        after = _array_names(outputs)
        if after != before:
            changes.append(sorted({str(name) for name in {*before} ^ {*after}}))
        return result

    def build():  # MLX keeps its traces by function, so each set of names needs its own
        return mx.compile(functools.wraps(step)(lambda *args, **kwargs: traced(*args, **kwargs)), inputs=inputs, outputs=outputs)

    forget()
    compiled = {hash(tuple(_array_names(inputs))): build()}

    @functools.wraps(step)
    def call(*args, **kwargs):
        forget()
        names, seen = hash(tuple(_array_names(inputs))), len(changes)
        if names not in compiled:
            compiled[names] = build()
        try:
            return compiled[names](*args, **kwargs)
        finally:
            if len(changes) > seen:
                del compiled[names]
                if len(changes) == 3:
                    warnings.warn(f"Unsloth: the training step adds or drops {', '.join(changes[-1]) or 'arrays'} in the "
                                  "model's state, so MLX compiles it again every time.", RuntimeWarning, stacklevel=2)
    return call


def refuse_released_vision(model, action, *, whole_model=True) -> None:
    adapter_state = getattr(model, "_unsloth_released_adapter_state", False)
    if getattr(model, "_unsloth_vision_released", False) and (whole_model or adapter_state):
        what = "vision weights and the adapter state trained on them" if adapter_state else "vision weights"
        raise ValueError(
            f"Unsloth: this model's {what} were released for text-only use; "
            f"{action} needs the model loaded without drop_vision_weights."
        )
    if whole_model and getattr(model, "_unsloth_batch_rows", None) is not None:
        model._unsloth_batch_rows.put_back()
    if whole_model and (getattr(model, "_unsloth_unread_modules", ()) or getattr(model, "_unsloth_unread_tables", ())):
        from .loader import read_unread_weights
        tables = getattr(model, "_unsloth_unread_tables", ())
        read_unread_weights(model)
        if tables:
            model._unsloth_tables_read_to_save = tables - getattr(model, "_unsloth_unread_tables", frozenset())


_SAVED_AT_ONCE = 128 << 20  # bytes


def _write_safetensors(path, tensors, blocks=None, form="mlx"):
    """Empties `tensors`, evaluating a few at a time. `blocks`: name to a function that yields its rows or bytes in pieces."""
    names = {mx.bool_: "BOOL", mx.float16: "F16", mx.bfloat16: "BF16", mx.float32: "F32", mx.uint8: "U8", mx.uint16: "U16",
             mx.uint32: "U32", mx.uint64: "U64", mx.int8: "I8", mx.int16: "I16", mx.int32: "I32", mx.int64: "I64", mx.complex64: "C64"}
    header, end, batch, blocks = {"__metadata__": {"format": form}}, 0, [], blocks or {}
    for name, value in tensors.items():
        header[name] = {"dtype": names[value.dtype], "shape": list(value.shape), "data_offsets": [end, end := end + value.nbytes]}
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)

    def write(value):
        if value.size:
            # Not flat: a dimension is an int32, and one tensor can be over 2 GB.
            stream.write(np.asarray(mx.contiguous(value if value.ndim else value.reshape(1)).view(mx.uint8)))

    def flush():
        mx.eval(batch)
        for value in batch:
            write(value)
        batch.clear()

    with open(path, "wb") as stream:
        stream.write(len(text).to_bytes(8, "little") + text)
        for name in list(tensors):
            value = tensors.pop(name)
            if name in blocks:
                flush()
                del value
                for part in blocks[name]():
                    stream.write(part) if isinstance(part, (bytes, bytearray, memoryview)) else write(part)
                continue
            batch.append(value)
            if sum(held.nbytes for held in batch) >= _SAVED_AT_ONCE:
                del value
                flush()
        flush()
        if stream.tell() != 8 + len(text) + end:
            raise RuntimeError(f"Unsloth: {path} was not written completely.")


def _quantized_rows(module):
    def rows():
        weight, scales, biases = (module.get(name) for name in ("weight", "scales", "biases"))
        step = max(1, _SAVED_AT_ONCE // (2 * module.dims))
        for start in range(0, weight.shape[0], step):
            part = mx.dequantize(weight[start:start + step], scales[start:start + step],
                                 None if biases is None else biases[start:start + step], module.group_size, module.bits, module.mode)
            mx.eval(part)
            yield part
    return rows


def _copied_tensors(path, names):
    with open(path, "rb") as stream:
        start = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(start))

    def copy(entry):
        def parts():
            begin, end = entry["data_offsets"]
            with open(path, "rb") as stream:
                stream.seek(8 + start + begin)
                while begin < end:
                    part = stream.read(min(end - begin, 16 << 20))
                    if not part:
                        raise RuntimeError(f"Unsloth: {path} ended early.")
                    begin += len(part)
                    yield part
        return parts
    return {name: copy(header[name]) for name in names}


def _base_layout(model, blocks, trained):
    from .hub_names import base_layout, source_shapes, transformers_shapes

    parameters, shapes, layout, why = dict(mlx.utils.tree_flatten(model.parameters())), {}, None, ""
    try:
        folder = Path(_get_src_path(model))
        base = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if base.get("model_type") != (_get_model_config(model) or {}).get("model_type"):
            return None  # the text half of a multimodal model: its own class reads MLX's names
        owners = [model]
        vlm = type(model).__module__.startswith("mlx_vlm.")
        if vlm:
            towers = ("vision_tower", "vision_model", "vision_encoder", "visual", "language_model", "audio_tower", "audio_model")
            owners += [getattr(model, name, None) for name in towers]
        owners = [owner for owner in owners if callable(getattr(owner, "sanitize", None))]
        shapes = getattr(model, "_unsloth_base_shapes", None) or source_shapes(folder, vlm=vlm)
        sanitize = _MlxReplayedSanitizers(owners, list(model.modules())).sanitize
        layout = base_layout(shapes, sanitize, parameters, trained)
        if not layout and any(name.endswith((".scales", ".qweight")) for name in shapes):  # packed: its shapes say nothing
            shapes = transformers_shapes(base, vlm=vlm)
            layout = base_layout(shapes, sanitize, parameters, trained)
    except Exception as error:
        why = f" ({type(error).__name__}: {error})"
    moved = {piece[0] for pieces in (layout or {}).values() for piece in pieces if piece[1:4] != (None, None, None)}
    if layout and not moved and all(source == pieces[0][0] for source, pieces in layout.items()):
        return None
    if not layout or not moved.isdisjoint(blocks):
        if any(shapes.get(name) != tuple(value.shape) for name, value in parameters.items()):
            print(f"Unsloth: The merged model keeps MLX's tensor names: MLX can load it, but transformers and vLLM may not{why}.")
        return None
    return layout, shapes


def _mac_free_with_purgeable(path):
    """macOS deletes caches and snapshots by itself when a program needs the room; disk_usage leaves them out. 0: unknown."""
    if sys.platform != "darwin":
        return 0
    import subprocess
    script = (
        "ObjC.import('Foundation'); function run(args) { const value = Ref(); $.NSURL.fileURLWithPath(args[0])"
        ".getResourceValueForKeyError(value, 'NSURLVolumeAvailableCapacityForImportantUsageKey', null); return ObjC.unwrap(value[0]) }"
    )
    command = ["/usr/bin/osascript", "-l", "JavaScript", "-e", script, os.path.realpath(path)]
    try:
        return int(float(subprocess.run(command, capture_output=True, text=True, timeout=20).stdout))
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def _check_disk_for_merge(path, size, replaced):
    print(f"Unsloth: Writing {size / 1e9:.2f} GB of weights to {path}.")
    if os.environ.get("UNSLOTH_DISK_PREFLIGHT", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    try:
        free = shutil.disk_usage(path).free
        # Written over in place, so their space comes back.
        free_after = free + sum((path / name).stat().st_size for name in replaced if (path / name).is_file())
    except OSError:
        return
    if free <= 0 or free_after >= size:  # a drive without usable numbers reports 0
        return
    free_after += max(0, _mac_free_with_purgeable(path) - free)
    if free_after < size:
        raise RuntimeError(
            f"Unsloth: Not enough disk space for the merged model in {path}: it needs {size / 1e9:.1f} GB, and "
            f"{free_after / 1e9:.1f} GB are free. No weights were written. Save the LoRA adapter (save_method = 'lora') "
            "or to a larger disk. UNSLOTH_DISK_PREFLIGHT=0 skips this check."
        )


def _save_model_files(path, model, blocks=None, layout=None, *, gpt_oss=False):
    """mlx-lm's save_model, computing a few layers at a time instead of a 5 GB file. Takes the arrays out of `model`."""
    from mlx_lm.utils import get_total_parameters, make_shards

    path, weights = Path(path), dict(mlx.utils.tree_flatten(model.parameters()))
    if gpt_oss:
        from .hub_names import restore_gpt_oss_experts
        restore_gpt_oss_experts(weights)
    elif layout:
        from .hub_names import to_base
        weights = to_base(weights, *layout)
        blocks = {name: blocks[pieces[0][0]] for name, pieces in layout[0].items() if pieces[0][0] in (blocks or {})}
    size, count = sum(value.nbytes for value in weights.values()), get_total_parameters(model)
    shards, weight_map = make_shards(weights), {}
    files = [f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors" for i in range(len(shards))] if len(shards) > 1 else ["model.safetensors"]
    _check_disk_for_merge(path, size, () if getattr(model, "_unsloth_unread_tables", ()) else files)
    model.update(mlx.utils.tree_map(lambda _: mx.array([]), model.parameters()))
    weights.clear()
    # A table still read from the checkpoint may be read from the very file this writes: that one is replaced at the end.
    unread, replaced = bool(getattr(model, "_unsloth_unread_tables", ())), {}
    try:
        current = set(json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"].values())
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        current = set()
    # Shards of older exports stay in the folder, so the index's files come first.
    earlier = sorted([*path.glob("model.safetensors"), *path.glob("model-*-of-*.safetensors")],
                     key=lambda file: (file.name not in current, file.name))
    for index, shard in enumerate(shards):
        file = files[index]
        weight_map.update(dict.fromkeys(shard, file))
        target = path / file
        if unread and target.exists():
            replaced[target] = target = target.with_name(f"{target.stem}.tmp{target.suffix}")
            precreate_private_temp(target, path / file)
        elif earlier and not target.exists():
            # Set mode and group before writing, so the weights never land in a default-permission file.
            precreate_private_temp(target, earlier[0])
            _inherit_target_permissions(target, earlier[0])
            keep_mode(target, earlier[0], add=stat.S_IWUSR)
        try:
            _write_safetensors(target, shard, blocks, **({"form": "pt"} if layout or gpt_oss else {}))
        except BaseException:
            for tmp_file in replaced.values():
                tmp_file.unlink(missing_ok=True)
            raise
    for target, tmp_file in replaced.items():
        _inherit_target_permissions(tmp_file, target)
        os.replace(tmp_file, target)
    index = {"metadata": {"total_size": size, "total_parameters": count}, "weight_map": dict(sorted(weight_map.items()))}
    (path / "model.safetensors.index.json").write_text(json.dumps(index, indent=4))
    return set(weight_map.values())


_LORA_ADAPTER_FILES = (
    "adapter_config.json", "adapters.safetensors", "adapter_model.safetensors", "adapter_model.bin",
    "unsloth_base_precision.json", "unsloth_gguf.json", "frozen_tables.json", "mtp_head.safetensors", "mtp_head.json",
    "unsloth_lora_init.json",
)


_PEFT_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def _holds_peft_adapter(directory):
    return any((Path(directory) / name).is_file() for name in _PEFT_WEIGHT_FILES)


def _adapter_format_in(files):
    """MLX wins when both are present: an earlier version wrote MLX files into a PEFT LoRA's folder."""
    if "adapters.safetensors" in files:
        return "mlx"
    return None if set(files).isdisjoint(_PEFT_WEIGHT_FILES) else "peft"


def _move_aside_lora_adapter(directory, folder_name="lora_adapter_before_merge", keep=None):
    """Move an earlier adapter aside rather than delete it: it may be the only copy."""
    if not (directory / "adapter_config.json").is_file() and not _holds_peft_adapter(directory):
        return
    target, suffix = directory / folder_name, 1
    while os.path.lexists(target):
        suffix += 1
        target = directory / f"{folder_name}_{suffix}"
    target.mkdir(mode=0o700)
    moved = [directory / name for name in _LORA_ADAPTER_FILES if name != keep and (directory / name).is_file()]
    # Resolve the entire chain before moving any of its targets.
    links = {p: p.resolve(strict=True) for p in moved if p.is_symlink()}
    for source, dest in links.items():
        if dest.parent == directory.resolve() and directory / dest.name in moved:
            link = dest.name
        else:
            link = dest if source.readlink().is_absolute() else os.path.relpath(dest, target.resolve())
        (target / source.name).symlink_to(link)
    for source in moved:
        if source in links:
            source.unlink()
        else:
            os.replace(source, target / source.name)
    print(f"Unsloth: Moved the earlier LoRA adapter to {target}.")


def _remove_earlier_weights(directory, keep):
    from .push_files import MLX_WEIGHT

    for name in os.listdir(directory):
        if name in keep or not (name == "hf_quant_config.json" or MLX_WEIGHT.fullmatch(name)):
            continue
        _remove_earlier_file(directory / name)


def save_merged_model(model, tokenizer, path, dequantize=False,
                      quantize_unquantized=False, base_names=False):
    """quantize_unquantized is only set by merged_4bit, never inferred from dequantize=False."""
    from . import repack

    refuse_released_vision(model, "saving")
    with repack.conversion_lock:
        repack.restore_model(model, include_shared=True)
        model.eval()
        try:
            with _mlx_module_state_restored(list(model.modules()) if isinstance(model, nn.Module) else ()):
                _write_merged_model(model, tokenizer, path, dequantize, quantize_unquantized, base_names)
        finally:
            if getattr(model, "_unsloth_tables_read_to_save", ()) or getattr(model, "_unsloth_unread_tables", ()):
                from .batch_rows import forget_ngram_tables
                forget_ngram_tables(model, path)
            mx.clear_cache()


def _fold_key_multiplier(model, config):
    """mlx-lm <= 0.32.2 ignores Falcon-H1's key_multiplier, so a merged model carries it in its keys."""
    attention = [layer.self_attn for layer in model.layers]
    for module in attention:
        # mxfp4, nvfp4 and fp8 scales are packed codes.
        scales = module.k_proj.get("scales", module.k_proj.weight)
        if getattr(module, "key_multiplier", None) is None or not mx.issubdtype(scales.dtype, mx.floating):
            return config
    for module in attention:
        keys = module.k_proj
        names = ("scales", "biases", "bias") if "scales" in keys else ("weight", "bias")
        keys.update({name: keys[name] * module.key_multiplier for name in names if name in keys})
    return {**config, "key_multiplier": 1.0}


def _write_merged_model(model, tokenizer, path, dequantize, quantize_unquantized, base_names=False):
    from mlx_lm.utils import create_model_card, dequantize_model
    from mlx.utils import tree_unflatten

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    # Fuse LoRA weights into base model (mlx-lm pattern)
    packed_only = _packed_only_modules(model)
    fused_linears = [
        (n, _fuse_mlx_module(m, dequantize and id(m) not in packed_only, key=n))
        for n, m in model.named_modules()
        if hasattr(m, "fuse")
    ]
    if base_names:
        trained = {name for name, _ in mlx.utils.tree_flatten(model.trainable_parameters())}
        trained.update(f"{name}.weight" for name, _ in fused_linears)
    if fused_linears:
        model.update_modules(tree_unflatten(fused_linears))

    blocks = {}
    if getattr(model, "_unsloth_unread_tables", ()):
        from .batch_rows import rows_to_save
        blocks = rows_to_save(model, dequantize)
    if dequantize:
        unpacked = _unpack_hadamard_modules(model)
        _dense_quantized_modules_mlx_lm_skips(model)
        blocks = {f"{name}.weight": _quantized_rows(module) for name, module in model.named_modules()
                  if type(module) is nn.QuantizedEmbedding and 2 * module.num_embeddings * module.dims > _SAVED_AT_ONCE
                  and module.scales.dtype in (mx.float16, mx.bfloat16)} | blocks
        model = dequantize_model(model)
        # Rewrite what is saved: it may resolve from `model.config` or `model.args`.
        cfg = _get_model_config(model)
        if isinstance(cfg, dict):
            model._config = _strip_mlx_quantization_metadata(cfg)
            if unpacked:
                model._config = _dense_hadamard_pack_config(model._config)
    elif quantize_unquantized and not _model_has_quantized_module(model):
        # Never write a full-precision merged_4bit save in silence.
        if _is_vlm_model(model) or _has_vision_config(_get_model_config(model)):
            print(
                "Unsloth: save_method='merged_4bit' on an unquantized VLM is "
                "not supported yet — saving at full precision instead. Load "
                "the VLM quantized (the default) to get a 4-bit merge."
            )
            # A surviving grid would label this full-precision artifact 4-bit.
            cfg = _get_model_config(model)
            if isinstance(cfg, dict):
                model._config = _strip_mlx_quantization_metadata(cfg)
        else:
            model = _quantize_merged_model_for_save(model)

    # Float32 masters of float16 full modules save at the checkpoint's float16.
    for _, m in model.named_modules():
        if (dtype := getattr(m, "_unsloth_full_module_dtype", None)) is not None:
            m.update(mlx.utils.tree_map(lambda v, d=dtype: v.astype(d) if v.dtype == mx.float32 else v, m.parameters()))

    config = _get_model_config(model)
    if (config or {}).get("model_type") == "falcon_h1":
        config = _fold_key_multiplier(model, config)
    gpt_oss = (config or {}).get("model_type") == "gpt_oss"
    options = {}
    if (base_names or gpt_oss) and not _model_has_quantized_module(model):
        if gpt_oss:
            options["gpt_oss"] = True
        elif layout := _base_layout(model, blocks, trained):
            options["layout"] = layout
    written = _save_model_files(path, model, blocks, **options)

    if config:
        is_vlm = _is_vlm_model(model) or _has_vision_config(config)
        _save_mlx_config(
            config,
            path / "config.json",
            is_vlm=is_vlm,
        )

    src_path = _get_src_path(model)
    _save_tokenizer_and_sidecars(tokenizer, src_path, path)
    # copy_model: never retry a local link the sidecar copy refused.
    from unsloth_zoo.llama_cpp import preserve_sentencepiece_tokenizer_assets
    preserve_sentencepiece_tokenizer_assets(tokenizer, path, copy_model=not (src_path and os.path.isdir(src_path)))

    hf_repo = getattr(model, "_hf_repo", None)
    try:
        create_model_card(path, hf_repo)
    except Exception:
        readme = path / "README.md"
        if not readme.exists():
            readme.write_text("---\nlibrary_name: mlx\ntags:\n- mlx\n- unsloth\n---\n")

    if written:
        _move_aside_lora_adapter(path)
        _remove_earlier_weights(path, written)
    print(f"Unsloth: Merged model saved to {path}")


def _ensure_hub_repo_visibility(api, repo_id, private):
    """private=None skips the update; if it fails, False soft-fails and True raises only if confirmed non-private."""
    _create_repo_kwargs = {"repo_id": repo_id, "exist_ok": True}
    if private is not None:
        _create_repo_kwargs["private"] = bool(private)
    api.create_repo(**_create_repo_kwargs)

    if private is None:
        return

    try:
        api.update_repo_settings(
            repo_id=repo_id,
            private=bool(private),
            repo_type="model",
        )
        return
    except Exception as exc:
        if not bool(private):
            print(f"Unsloth: Could not update repo visibility ({exc}); continuing.")
            return

        try:
            info = api.repo_info(repo_id=repo_id, repo_type="model")
            if bool(getattr(info, "private", False)):
                return
        except Exception:
            pass

        raise RuntimeError(
            "Unsloth: private=True was requested but the Hub "
            f"repo {repo_id!r} visibility could not be confirmed "
            "private (likely token lacks `write:repo_settings` or "
            "the repo is owned by another user). Refusing to upload "
            "to avoid publishing artifacts to an existing public "
            "repository."
        ) from exc


# Must match push_to_hub_merged's defaults.
_LORA_DEFAULT_COMMIT_MESSAGE = "Trained with Unsloth"
_LORA_DEFAULT_COMMIT_DESCRIPTION = "Upload LoRA adapters trained with Unsloth 2x faster"


def _push_lora_adapters_to_hub(
    save_directory,
    repo_id=None,
    token=None,
    private=None,
    tags=None,
    commit_message=None,
    commit_description=None,
    create_pr=False,
    revision=None,
    adapter_format="mlx",
):
    """No save_model fallback: it would overwrite adapters.safetensors with a full model."""
    from huggingface_hub import HfApi

    save_directory = Path(save_directory)
    if repo_id is None:
        repo_id = save_directory.name

    # Capture intent before backfilling defaults; upload_large_folder cannot keep commit metadata.
    _caller_wants_commit_metadata = bool(
        create_pr
        or commit_message not in (None, _LORA_DEFAULT_COMMIT_MESSAGE)
        or commit_description not in (None, _LORA_DEFAULT_COMMIT_DESCRIPTION)
    )

    if commit_message is None:
        commit_message = _LORA_DEFAULT_COMMIT_MESSAGE
    if "Unsloth" not in commit_message:
        commit_message = (commit_message + " (Trained with Unsloth)").lstrip()
    if commit_description is None:
        commit_description = _LORA_DEFAULT_COMMIT_DESCRIPTION
    elif "Unsloth 2x faster" not in commit_description:
        commit_description += " (Trained with Unsloth 2x faster)"

    api = HfApi(token=token)
    _ensure_hub_repo_visibility(api, repo_id, private)

    from unsloth_zoo.hub_card import add_tags_to_hub_model_card, prepare_mlx_card
    keep_card = prepare_mlx_card(api, repo_id, revision, save_directory, tags, adapter_format)

    # Allow-list: never push stale merged-model artifacts or GGUF exports to the adapter repo.
    weights, stale = "adapters.safetensors", "adapter_model.safetensors"
    if adapter_format == "peft":
        weights, stale = stale, weights
    _lora_allow_patterns = [
        weights,
        "adapter_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "chat_template.jinja",
        "chat_template.json",
        "preprocessor_config.json",
        "processor_config.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "spiece.model",
        "generation_config.json",
        ".gitattributes",
    ]
    if adapter_format != "peft":
        _lora_allow_patterns.append("config.json")
    if keep_card is False:
        _lora_allow_patterns.append("README.md")

    commit = None
    try:
        commit = api.upload_folder(
            folder_path=str(save_directory),
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
            commit_description=commit_description,
            create_pr=create_pr,
            revision=revision,
            allow_patterns=_lora_allow_patterns,
            # PEFT files do not load beside MLX weights. MLX files load beside PEFT weights, so those stay.
            **({"delete_patterns": [stale]} if adapter_format == "peft" else {}),
        )
    except (AttributeError, TypeError) as exc:
        if _caller_wants_commit_metadata:
            raise RuntimeError(
                "Unsloth: upload_folder() failed but commit metadata or "
                "create_pr=True was requested; upload_large_folder() "
                "cannot preserve commit_message, commit_description, or "
                "create a PR. Upgrade huggingface_hub or retry without "
                "those kwargs."
            ) from exc
        api.upload_large_folder(
            folder_path=str(save_directory),
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            allow_patterns=_lora_allow_patterns,
        )
    if keep_card:
        add_tags_to_hub_model_card(api, repo_id, tags, revision, create_pr, commit)
    print(f"Unsloth: Pushed LoRA adapters to https://huggingface.co/{repo_id}")


def _save_peft_adapter_into(model, save_directory):
    """The PEFT writer needs a fresh folder; save_directory may already hold an earlier save."""
    from .loader import _mlx_save_lora_adapters

    folder = Path(save_directory)
    if (folder / "adapters.safetensors").exists():
        raise ValueError(
            f"Unsloth MLX: {str(folder)!r} already holds an adapter in the MLX format, and a folder with both formats "
            "does not load. Choose another folder for adapter_format='peft'."
        )
    with tempfile.TemporaryDirectory(prefix="unsloth_peft_adapter_") as scratch:
        staged = Path(scratch) / "adapter"
        _mlx_save_lora_adapters(model, str(staged), adapter_format="peft")
        folder.mkdir(parents=True, exist_ok=True)
        # Both files arrive before either replaces the earlier adapter: a disk can fill up halfway.
        # Weights first: an interrupt between the two must keep the new weights.
        files = sorted(staged.iterdir(), key=lambda file: file.name == "adapter_config.json")
        parts = {folder / f"{file.name}.tmp": file for file in files}
        weights, *_, config = parts
        try:
            for part, file in parts.items():
                precreate_private_temp(part, folder / file.name)
                shutil.copyfile(file, part)
            for part, file in parts.items():
                target = folder / file.name
                _inherit_target_permissions(part, target)
                os.replace(part, target)
        except BaseException:
            # The new weights are in place: another rank or scale needs the new config too.
            if config.exists() and not weights.exists():
                target = folder / parts[config].name
                _inherit_target_permissions(config, target)
                os.replace(config, target)
            raise
        finally:
            for part in parts:
                part.unlink(missing_ok=True)


def _hub_adapter_format(repo_id, token=None, revision=None):
    from huggingface_hub import HfApi
    from huggingface_hub.utils import RepositoryNotFoundError, RevisionNotFoundError
    try:
        api = HfApi(token=token)
        owner = "" if "/" in repo_id else f"{api.whoami()['name']}/"
        return _adapter_format_in(api.list_repo_files(owner + repo_id, revision=revision))
    except (RepositoryNotFoundError, RevisionNotFoundError):
        return None
    except Exception as error:
        print(f"Unsloth: Could not check whether {repo_id} holds a LoRA already: {error}")
        return None


def _save_adapter_in_the_format_there(model, folder, save_mlx, peft_repo=None):
    folder = Path(folder)
    here = _adapter_format_in(os.listdir(folder)) if folder.is_dir() else None
    place = {"peft": str(folder), "mlx": None}.get(here, peft_repo)
    if place is not None:
        try:
            _save_peft_adapter_into(model, folder)
        except Exception as error:
            print(f"Unsloth: {place} holds a PEFT LoRA, but this LoRA is saved in the MLX format: {error}")
        else:
            print(
                f"Unsloth: Saved the LoRA in the PEFT format, because {place} holds a PEFT LoRA. "
                "For the MLX format use model.save_pretrained(..., adapter_format = 'mlx')."
            )
            return "peft"
    save_mlx()
    return "mlx"


_CUDA_SAVE_METHODS = ("fp8", "mxfp4", "nvfp4", "mxfp8", "lora_server")


def mlx_save_method(value, is_name=False):
    """"lora", "merged_16bit" or "merged_4bit"; else ValueError. is_name: only whether it names a method anywhere."""
    name = str(value).lower().replace(" ", "_")
    if name in ("merged_4bit_forced", "forced_merged_4bit"):  # what CUDA wants for "merged_4bit"
        name = "merged_4bit"
    known = name in ("lora", "merged_16bit", "merged_4bit")
    if is_name:
        return known or name in _CUDA_SAVE_METHODS
    if not known:
        raise ValueError(
            f"Unsloth: Unknown save_method {value!r}. "
            f"Use 'lora', 'merged_16bit', or 'merged_4bit'."
        )
    return name


def check_adapter_format(adapter_format, method):
    if adapter_format not in (None, "mlx", "peft"):
        raise ValueError(f"Unsloth MLX: adapter_format={adapter_format!r}; expected 'mlx' or 'peft'.")
    if adapter_format == "peft" and method != "lora":
        warnings.warn(f"Unsloth: adapter_format='peft' has no effect with save_method={method!r}, which saves no adapter.")


def save_pretrained_merged(
    model,
    tokenizer,
    save_directory,
    save_method="lora",
    push_to_hub=False,
    token=None,
    private=None,
    tags=None,
    repo_id=None,
    commit_message=None,
    commit_description=None,
    create_pr=False,
    revision=None,
    adapter_format=None,
):
    """save_method: lora, merged_16bit (dequantized) or merged_4bit (unquantized VLMs save at full precision).
    adapter_format: "mlx" or "peft". Default: PEFT if the folder holds a PEFT LoRA, or no LoRA and the Hub repo holds one; else MLX."""
    method = mlx_save_method(save_method or "lora")
    check_adapter_format(adapter_format, method)

    if method == "lora":
        adapter_tensors = collect_mlx_lora_adapter_tensors(model)
        if not adapter_tensors:
            raise ValueError(
                "Unsloth: save_method='lora' but the model has no LoRA "
                "layers — there's nothing to save. Use 'merged_16bit' instead."
            )
        # Exclude base weights wrapped by LoRA modules: a reload can leave them trainable.
        trainable = dict(mlx.utils.tree_flatten(model.trainable_parameters()))
        adapter_keys = set(adapter_tensors)
        lora_module_prefixes = tuple(
            f"{name}." for name, _ in iter_mlx_lora_modules(model) if name
        )
        # Non-base trainable params under a LoRA module (e.g. q_proj.bias) are user state and must be saved.
        has_root_lora_module = any(
            name == "" for name, _ in iter_mlx_lora_modules(model)
        )
        has_non_lora_trainable = any(
            key not in adapter_keys
            and not _is_base_tensor_inside_lora_module(
                key, lora_module_prefixes, has_root_lora_module,
            )
            for key in trainable
        )
        save_mlx = partial(save_trainable_adapters if has_non_lora_trainable else save_lora_adapters, model, save_directory)
        here = there = None
        repo = repo_id or Path(save_directory).name
        if push_to_hub and adapter_format != "peft":
            there = _hub_adapter_format(repo, token, revision)
        if adapter_format == "peft":
            _save_peft_adapter_into(model, save_directory)
        elif adapter_format == "mlx":
            save_mlx()
        else:
            here = _adapter_format_in(os.listdir(save_directory)) if os.path.isdir(save_directory) else None
            adapter_format = _save_adapter_in_the_format_there(
                model, save_directory, save_mlx, repo if there == "peft" else None,
            )
        try:
            src_path = _get_src_path(model)
            sources = (getattr(model, "_config_src_path", None), src_path)
            _settle_adapter_config(save_directory, sources, adapter_format, add=False)
            _save_tokenizer_and_sidecars(tokenizer, src_path, Path(save_directory), adapter=True)
        except Exception:
            pass
    else:
        save_merged_model(
            model, tokenizer, save_directory,
            dequantize=(method == "merged_16bit"),
            quantize_unquantized=(method == "merged_4bit"),
            base_names=(method == "merged_16bit"),
        )

    if push_to_hub:
        if method == "lora" and here and there and here != there:
            # The folder and the repo each keep their format.
            with tempfile.TemporaryDirectory() as fresh:
                save_pretrained_merged(
                    model, tokenizer, fresh, "lora", push_to_hub=True, token=token, private=private, tags=tags, repo_id=repo,
                    commit_message=commit_message, commit_description=commit_description, create_pr=create_pr, revision=revision,
                )
        elif method == "lora":
            # push_to_hub_merged would save a merged model here and overwrite adapters.safetensors.
            _push_lora_adapters_to_hub(
                save_directory,
                repo_id=repo_id,
                token=token,
                private=private,
                tags=tags,
                commit_message=commit_message,
                commit_description=commit_description,
                create_pr=create_pr,
                revision=revision,
                adapter_format=adapter_format,
            )
            if there == "peft" and adapter_format == "mlx":
                print(
                    f"Unsloth: The weights of the PEFT LoRA in {repo} were left there, but adapter_config.json is now that of "
                    "the new LoRA in the MLX format, so PEFT cannot load this repo. The commit before holds the earlier LoRA."
                )
        else:
            push_to_hub_merged(
                model, tokenizer, save_directory,
                repo_id=repo_id,
                token=token, private=private, tags=tags,
                commit_message=commit_message or "Trained with Unsloth",
                commit_description=commit_description or (
                    "Upload model trained with Unsloth 2x faster"
                ),
                create_pr=create_pr,
                revision=revision,
            )


def _is_trusted_local_llama_cpp_dir(llama_cpp_folder):
    """pip install runs the checkout's build backend, so only managed or operator-named checkouts qualify."""
    from unsloth_zoo.llama_cpp import UNSLOTH_HOME

    def _canonical(path):
        # realpath makes a symlinked home (or macOS /tmp) compare equal; normcase handles Windows paths.
        return os.path.normcase(os.path.realpath(path))

    def _contains(parent, child):
        parent = _canonical(parent)
        # The trailing separator stops ~/.unsloth-evil matching ~/.unsloth; join keeps a root parent as /.
        return child == parent or child.startswith(os.path.join(parent, ""))

    try:
        real_folder = _canonical(llama_cpp_folder)
        if _contains(UNSLOTH_HOME, real_folder): return True
        # LLAMA_CPP_DEFAULT_DIR uses the variable verbatim while Studio strips it, so trust both spellings.
        raw = os.environ.get("UNSLOTH_LLAMA_CPP_PATH") or ""
        for operator_path in (raw, raw.strip()):
            if operator_path and _contains(operator_path, real_folder): return True
    except Exception:
        # Untrusted on any error; the index fallback still installs gguf.
        pass
    return False


def _install_llama_cpp_macos(llama_cpp_folder=None):
    import subprocess
    if llama_cpp_folder is None:
        # Use the managed checkout so nothing is built or installed from the working directory.
        from unsloth_zoo.llama_cpp import LLAMA_CPP_DEFAULT_DIR
        llama_cpp_folder = LLAMA_CPP_DEFAULT_DIR

    def _clone():
        # Always unslothai/llama.cpp: the prebuilt release's source, else its default branch.
        from unsloth_zoo.llama_cpp import _install_fork_release_source, LLAMA_CPP_FORK_GIT_URL
        if _install_fork_release_source(llama_cpp_folder) is not None: return
        print("Unsloth: Cloning llama.cpp...")
        subprocess.run(
            ["git", "clone", LLAMA_CPP_FORK_GIT_URL, llama_cpp_folder],
            check=True,
        )

    if not os.path.exists(llama_cpp_folder):
        _clone()
    elif not os.path.isfile(os.path.join(llama_cpp_folder, "CMakeLists.txt")):
        # Only delete our own prebuilt install in a managed location, never a user's own directory.
        from unsloth_zoo.llama_cpp import _is_safe_to_delete, UNSLOTH_PREBUILT_INFO_FILENAME
        is_prebuilt_install = os.path.isfile(
            os.path.join(llama_cpp_folder, UNSLOTH_PREBUILT_INFO_FILENAME)
        )
        if not (is_prebuilt_install and _is_safe_to_delete(llama_cpp_folder)):
            raise RuntimeError(
                f"Unsloth: '{llama_cpp_folder}' exists but is not a llama.cpp source "
                f"tree, and is not a recognised Unsloth prebuilt install in a managed "
                f"location, so it will not be removed.\n"
                f"Please point the build at a fresh directory or manually remove it."
            )
        print("Unsloth: Existing prebuilt llama.cpp install is not a source tree; re-cloning for the source build...")
        shutil.rmtree(llama_cpp_folder, ignore_errors=True)
        _clone()

    # Install gguf from the checkout only when it is trusted: pip runs its build code.
    gguf_py_dir = os.path.join(llama_cpp_folder, "gguf-py")
    if os.path.exists(gguf_py_dir) and _is_trusted_local_llama_cpp_dir(llama_cpp_folder):
        subprocess.run(
            [sys.executable, "-m", "pip", "install", gguf_py_dir,
             "protobuf", "sentencepiece"],
            check=True, capture_output=True,
        )
    else:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "gguf",
             "protobuf", "sentencepiece"],
            check=True, capture_output=True,
        )

    build_dir = os.path.join(llama_cpp_folder, "build")
    print("Unsloth: Building llama.cpp with cmake...")

    def _run_build_step(cmd, description):
        # CalledProcessError would hide the captured build log, so put it in the RuntimeError.
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            details = ""
            if exc.stdout: details += f"\n--- stdout ---\n{exc.stdout}"
            if exc.stderr: details += f"\n--- stderr ---\n{exc.stderr}"
            raise RuntimeError(
                f"Unsloth: {description} failed (exit {exc.returncode}).{details}"
            ) from exc

    import psutil
    n_jobs = psutil.cpu_count() or 4
    targets = ["llama-quantize", "llama-cli", "llama-gguf-split"]
    target_args = []
    for t in targets:
        target_args += ["--target", t]

    # The web UI is off unless opted in; a build that keeps it retries once without it.
    from unsloth_zoo.llama_cpp import (
        _llama_cpp_no_ui_flags, _llama_cpp_no_ui_reason,
        _llama_cpp_no_ui_requested, _is_llama_cpp_ui_failure, _llama_cpp_no_ui_notice,
    )
    no_ui_flags = _llama_cpp_no_ui_flags(llama_cpp_folder)
    no_ui = _llama_cpp_no_ui_requested()
    if no_ui: _llama_cpp_no_ui_notice(_llama_cpp_no_ui_reason(), no_ui_flags)
    while True:
        try:
            if no_ui and os.path.exists(build_dir):
                shutil.rmtree(build_dir)
            _run_build_step(
                ["cmake", llama_cpp_folder, "-B", build_dir,
                 # Single-config generators ignore --config Release at build time, leaving unoptimized binaries.
                 "-DCMAKE_BUILD_TYPE=Release",
                 "-DBUILD_SHARED_LIBS=OFF", "-DGGML_METAL=ON",
                 *(no_ui_flags if no_ui else ())],
                "llama.cpp cmake configure",
            )
            _run_build_step(
                ["cmake", "--build", build_dir, "--config", "Release",
                 f"-j{n_jobs}", "--clean-first"] + target_args,
                "llama.cpp cmake build",
            )
            break
        except RuntimeError as e:
            if no_ui or not _is_llama_cpp_ui_failure(str(e)): raise
            no_ui = True
            _llama_cpp_no_ui_notice("llama.cpp web UI asset download failed; retrying the build once without it", no_ui_flags)

    bin_dir = os.path.join(build_dir, "bin")
    if os.path.exists(bin_dir):
        import glob as globmod
        for binary in globmod.glob(os.path.join(bin_dir, "llama-*")):
            shutil.copy(binary, llama_cpp_folder)

    print("Unsloth: llama.cpp installed successfully.")


# Repackaging suffixes: the imatrix is published against the base model, so these are peeled repeatedly.
_REPACKAGED_MODEL_SUFFIX = re.compile(
    r"-(?:\d+-?bit|int\d+|bf16|fp16|f16|fp8|mxfp4|float16|float32|mlx|awq|gptq|hqq|bnb|unsloth)$",
    re.IGNORECASE,
)


def _exported_gguf_files(save_directory, imatrix_source=None):
    """Excludes a caller's imatrix inside save_directory, which would be published as a model."""
    files = sorted(Path(save_directory).glob("*.gguf"))
    if imatrix_source is None:
        return files
    return [f for f in files if not _is_same_file(f, imatrix_source)]


def _is_same_file(a, b):
    """samefile handles case-insensitive mounts, APFS NFD names and symlinks, which string equality misses."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        a, b = os.path.abspath(str(a)), os.path.abspath(str(b))
        norm = lambda p: unicodedata.normalize("NFC", os.path.normcase(p))
        return norm(a) == norm(b)


def _gguf_file_stem(model):
    # A stem of "", "." or ".." would write files beside save_directory or mangle the name.
    stem = str(getattr(model, "_hf_repo", None) or "").rstrip("/").split("/")[-1]
    return "model" if stem in ("", ".", "..") else stem


def _gguf_imatrix_repo_candidates(model):
    repos = []
    sources = (
        getattr(model, "_hf_repo", None),
        # Text models keep their config as a dict in _config; VLMs expose an object as .config.
        _config_get(getattr(model, "_config", None), "_name_or_path"),
        _config_get(getattr(model, "config", None), "_name_or_path"),
    )
    for raw in sources:
        name = str(raw or "").strip()
        if not name or os.path.isdir(name):
            continue
        if name.endswith("-GGUF"):
            stems = [name]
        else:
            stem = name.split("/")[-1]
            stems = [stem]
            while True:
                stripped = _REPACKAGED_MODEL_SUFFIX.sub("", stems[-1])
                if stripped == stems[-1] or not stripped:
                    break
                stems.append(stripped)
            stems = [f"unsloth/{s}-GGUF" for s in stems]
        for repo in stems:
            if repo not in repos:
                repos.append(repo)
    return repos


_GGUF_SHARD_SUFFIX = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


def _gguf_shard_family(first_file, produced_files):
    """Shards share first_file's stem; a projector has its own, and name patterns could misfire on model names."""
    def shard_stem(path):
        name = os.path.basename(path)
        match = _GGUF_SHARD_SUFFIX.search(name)
        return name[: match.start()] if match else None

    stem = shard_stem(first_file)
    if stem is None:
        return [first_file]
    return [f for f in produced_files if shard_stem(f) == stem]


_MMPROJ_SUFFIX = re.compile(r"-mmproj(-\d{5}-of-\d{5})?\.gguf$", re.IGNORECASE)


def _prefix_mmproj_names(files):
    """X-mmproj.gguf -> mmproj-X.gguf: LM Studio only pairs a projector whose name starts with mmproj."""
    renamed = []
    for path in files:
        head, name = os.path.split(path)
        if _MMPROJ_SUFFIX.search(name) and os.path.isfile(path):
            dst = os.path.join(head, "mmproj-" + _MMPROJ_SUFFIX.sub(r"\1.gguf", name))
            os.replace(path, dst)
            path = dst
        renamed.append(path)
    return renamed


_GGUF_FULL_PRECISION_TYPES = ("bf16", "f16", "f32")
_GGUF_QUANT_ALIASES = {
    "not_quantized": "bf16",
    "fast_quantized": "q8_0",
    "quantized": "q4_k_m",
    None: "q8_0",
}


def _normalize_gguf_quantization_methods(quantization_method):
    """Returns (unique lower-case types, whether a list was passed); BF16 and bf16 name the same file."""
    is_list = isinstance(quantization_method, (list, tuple))
    methods = list(quantization_method) if is_list else [quantization_method]
    if not methods:
        raise ValueError("Unsloth: quantization_method was an empty list.")
    resolved = []
    for method in methods:
        if method is not None:
            if not isinstance(method, str):
                raise TypeError(
                    "Unsloth: quantization_method must be a string or a list/tuple of "
                    f"strings - got {type(method).__name__}."
                )
            method = method.strip().lower()
            if not method:
                raise ValueError("Unsloth: quantization_method contained an empty name.")
        resolved.append(_GGUF_QUANT_ALIASES.get(method, method))
    return list(dict.fromkeys(resolved)), is_list


def save_pretrained_gguf(
    model,
    tokenizer,
    save_directory,
    quantization_method="fast_quantized",
    first_conversion=None,
    token=None,
    imatrix_file=None,
):
    """Save as GGUF. imatrix_file: None = off, a path, or True = download upstream unsloth/<base>-GGUF imatrix."""
    from unsloth_zoo.llama_cpp import (
        convert_to_gguf,
        quantize_gguf,
        quant_requires_imatrix,
        resolve_imatrix_file,
        check_llama_cpp,
        install_llama_cpp,
        LLAMA_CPP_DEFAULT_DIR,
        _download_convert_hf_to_gguf,
        _converter_dir_is_incomplete,
        internal_scripts_dir_pin,
        converter_remote_code_guard,
        loaded_remote_code,
    )

    # Normalize once so every later comparison agrees, or "Q4_K_M" could lose its imatrix.
    quant_types, is_list = _normalize_gguf_quantization_methods(quantization_method)
    if first_conversion is not None:
        if not isinstance(first_conversion, str):
            raise TypeError(
                "Unsloth: first_conversion must be a string such as 'bf16' - got "
                f"{type(first_conversion).__name__}."
            )
        first_conversion = first_conversion.strip().lower()

    # Captured before imatrix_file can be cleared: the path must not be reported or uploaded as an output.
    imatrix_source = None
    if isinstance(imatrix_file, (str, os.PathLike)):
        imatrix_source = os.path.expanduser(os.fspath(imatrix_file))

    # Checked before the merge: llama-quantize would only refuse these after it.
    needs_imatrix = [q for q in quant_types if quant_requires_imatrix(q)]
    if needs_imatrix and not imatrix_file:
        raise RuntimeError(
            f"Unsloth: '{needs_imatrix[0]}' cannot be quantized without an importance matrix. "
            "Pass imatrix_file=True to fetch the upstream Unsloth imatrix, or "
            "imatrix_file='/path/to/imatrix.(dat|gguf)' to use your own."
        )

    save_directory = Path(save_directory)
    save_directory.mkdir(parents=True, exist_ok=True)

    model_dtype = "bf16"

    if first_conversion is None:
        if len(quant_types) == 1 and quant_types[0] in _GGUF_FULL_PRECISION_TYPES:
            first_conversion = quant_types[0]
        elif "f32" in quant_types:
            # bf16/f16 are exact in f32; f16 is never promoted (it clips bf16's range).
            first_conversion = "f32"
        else:
            first_conversion = "bf16"

    # A scalar full-precision request keeps the pre-list contract (no quantize pass).
    if not is_list and quant_types[0] in _GGUF_FULL_PRECISION_TYPES:
        to_quantize = []
    else:
        to_quantize = [q for q in quant_types if q != first_conversion]

    if imatrix_file and not any(q not in _GGUF_FULL_PRECISION_TYPES for q in to_quantize):
        warnings.warn(
            f"Unsloth: ignoring imatrix_file -- '{', '.join(quant_types)}' is written without "
            "quantizing, so llama-quantize never uses it."
        )
        imatrix_file = None

    # An imatrix named like an output would be overwritten, so refuse, even if imatrix_file was cleared above.
    if imatrix_source is not None:
        base = save_directory / _gguf_file_stem(model)
        for out in (f"{base}.{t.upper()}.gguf" for t in dict.fromkeys([first_conversion, *quant_types])):
            if _is_same_file(imatrix_source, out):
                raise RuntimeError(
                    f"Unsloth: imatrix_file '{imatrix_source}' is also where this export writes "
                    f"'{os.path.basename(out)}', so the export would overwrite it.\n"
                    "Move the imatrix outside save_directory, or rename it."
                )

    try:
        import torch  # noqa: F401
    except ImportError:
        raise ImportError(
            "Unsloth: GGUF export requires PyTorch.\n"
            "Install via: pip install torch\n"
            "torch is only needed for GGUF export, not for training."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Before the merge so a bad path fails early; outside save_directory so it is not taken for an export.
        imatrix = resolve_imatrix_file(
            imatrix_file,
            dest_dir=os.path.join(tmp_dir, "imatrix"),
            repo_candidates=_gguf_imatrix_repo_candidates(model),
            token=token,
        )

        # llama.cpp takes general.name from the folder name, so merge under the save folder's name.
        tmp_path = Path(tmp_dir) / "merged" / (os.path.basename(os.path.abspath(save_directory)) or "model")
        is_vlm_model = _is_vlm_model(model)
        print("Unsloth: Merging LoRA weights and saving to 16-bit...")
        save_merged_model(model, tokenizer, tmp_path, dequantize=True)
        rewritten = _restore_mlx_gguf_source_layout(tmp_path)
        if rewritten is None:
            # Measured once so both passes subtract against the same answer.
            norm_offsets = _mlx_sanitizer_norm_offsets(model)
            relaid_out = set()
            rewritten = _prepare_mlx_gguf_export_directory(
                tmp_path, model=model, replay_sanitizers=is_vlm_model,
                norm_offsets=norm_offsets, relaid_out=relaid_out,
            )
            # Must run after the norm pass, whose offsets are keyed by the saved names.
            rewritten += _prepare_moe_gguf_export_directory(
                tmp_path, model=model, source_norm_offsets=norm_offsets,
                source_layouts=relaid_out,
            )
        if rewritten:
            print(
                f"Unsloth: Rewrote {rewritten} MLX tensors "
                "for llama.cpp GGUF export."
            )

        # mlx-vlm's save_config strips architectures, so restore it from the original HF config.
        _config_path = tmp_path / "config.json"
        if _config_path.exists():
            _cfg = json.loads(_config_path.read_text())
            _changed = False
            if "architectures" not in _cfg:
                _orig_cfg_path = getattr(tokenizer, "name_or_path", None)
                if _orig_cfg_path:
                    _orig_cfg_file = os.path.join(_orig_cfg_path, "config.json")
                    if os.path.exists(_orig_cfg_file):
                        _orig_cfg = json.load(open(_orig_cfg_file))
                        if "architectures" in _orig_cfg:
                            _cfg["architectures"] = _orig_cfg["architectures"]
                            _changed = True
            if _changed:
                _config_path.write_text(json.dumps(_cfg, indent=2))

        llama_cpp_folder = LLAMA_CPP_DEFAULT_DIR
        try:
            quantizer_location, converter_location = check_llama_cpp(llama_cpp_folder)
        except Exception:
            print("Unsloth: Installing llama.cpp (this only happens once)...")
            try:
                # gpu_support=False: GGUF export only needs the CPU llama-quantize.
                quantizer_location, converter_location = install_llama_cpp(
                    llama_cpp_folder,
                    gpu_support = False,
                )
            except RuntimeError as exc:
                # Shared suffix of the apt-get errors from do_we_need_sudo and install_package, which macOS cannot satisfy.
                if (
                    sys.platform != "darwin"
                    or "Is this NOT a Linux / Mac based computer?" not in str(exc)
                ):
                    raise
                _install_llama_cpp_macos(llama_cpp_folder)
                quantizer_location, converter_location = check_llama_cpp(llama_cpp_folder)
        llama_cpp_folder = os.path.dirname(converter_location)

        # Always use the wrapper so UNSLOTH_LLAMA_CPP_SCRIPTS_DIR is honored even with a cached converter.
        converter = os.path.join(llama_cpp_folder, "unsloth_convert_hf_to_gguf.py")
        supported_text_archs = None
        supported_vision_archs = None
        # A pin would outrank the converter tag and stop the staged resolver repairing an incomplete install.
        _pin_is_safe = (
            not os.environ.get("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "").strip()
            and not _converter_dir_is_incomplete(llama_cpp_folder)
        )
        _pin = (
            internal_scripts_dir_pin(llama_cpp_folder) if _pin_is_safe
            else contextlib.nullcontext()
        )
        with _LLAMA_CPP_PATCHER_ENV_LOCK, _pin:
            result = _download_convert_hf_to_gguf()
        if isinstance(result, tuple) and len(result) >= 3:
            converter, supported_text_archs, supported_vision_archs = result[:3]
        elif isinstance(result, str):
            converter = result

        output_base = str(save_directory / _gguf_file_stem(model))

        print(f"Unsloth: Converting to GGUF format...")
        kwargs = dict(
            model_name=output_base,
            input_folder=str(tmp_path),
            model_dtype=model_dtype,
            quantization_type=first_conversion,
            converter_location=converter,
            is_vlm=is_vlm_model,
            is_gpt_oss=False,
            print_output=True,
        )
        if supported_text_archs is not None:
            kwargs["supported_text_archs"] = supported_text_archs
            kwargs["supported_vision_archs"] = supported_vision_archs
        gguf_py_dir = os.path.join(llama_cpp_folder, "gguf-py")
        has_local_gguf = os.path.isdir(gguf_py_dir)
        original_pythonpath = os.environ.get("PYTHONPATH")
        if has_local_gguf:
            os.environ["PYTHONPATH"] = (
                gguf_py_dir
                if not original_pythonpath
                else gguf_py_dir + os.pathsep + original_pythonpath
            )
        # Only a load that approved remote code lets the converter import auto_map code.
        try:
            with converter_remote_code_guard(loaded_remote_code(model, tokenizer)):
                produced_files, has_mmproj = convert_to_gguf(**kwargs)
        finally:
            if has_local_gguf:
                if original_pythonpath is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = original_pythonpath

        final_ggufs = []
        if to_quantize:
            if not produced_files:
                raise RuntimeError(
                    "Unsloth: the GGUF converter reported no output file to quantize."
                )
            # Use the reported file, not the --outfile name: past --split-max-size the converter writes shards.
            base_gguf = produced_files[0]
            base_files = _gguf_shard_family(base_gguf, produced_files)
            final_ggufs = []
            for quant_type in to_quantize:
                final_gguf = f"{output_base}.{quant_type.upper()}.gguf"
                print(f"Unsloth: Quantizing to {quant_type}...")
                quantize_gguf(
                    input_gguf=base_gguf,
                    output_gguf=final_gguf,
                    quant_type=quant_type,
                    quantizer_location=quantizer_location,
                    print_output=True,
                    imatrix=None if quant_type in _GGUF_FULL_PRECISION_TYPES else imatrix,
                )
                final_ggufs.append(final_gguf)
            # The intermediate, every shard of it, is scratch unless it was itself requested.
            if first_conversion not in quant_types:
                for stale in base_files:
                    if stale in final_ggufs or not os.path.exists(stale):
                        continue
                    os.remove(stale)
                    print(f"Unsloth: Removed intermediate {Path(stale).name}")

    if has_mmproj:
        text_files = _gguf_shard_family(produced_files[0], produced_files)
        produced_files = text_files + _prefix_mmproj_names([f for f in produced_files if f not in text_files])

    # Only files this export wrote, not an earlier export's; push_to_hub_gguf publishes this list.
    written = {os.path.abspath(f) for f in (*produced_files, *final_ggufs) if os.path.isfile(f)}
    gguf_files = [
        f for f in _exported_gguf_files(save_directory, imatrix_source)
        if os.path.abspath(f) in written
    ]
    for f in gguf_files:
        size_gb = f.stat().st_size / (1024**3)
        print(f"Unsloth: Saved {f.name} ({size_gb:.2f} GB)")
    print(f"Unsloth: GGUF export complete -> {save_directory}")
    return {"gguf_files": [str(f) for f in gguf_files]}


_PUSH_MERGED_DEFAULT_COMMIT_MESSAGE = "Trained with Unsloth"
_PUSH_MERGED_DEFAULT_COMMIT_DESCRIPTION = "Upload model trained with Unsloth 2x faster"


def _saved_in_mlx_bits(folder):
    try:
        return bool(json.loads((folder / "config.json").read_text(encoding="utf-8")).get("quantization"))
    except (OSError, ValueError, AttributeError):
        return False


def push_to_hub_merged(
    model,
    tokenizer,
    save_directory,
    repo_id=None,
    token=None,
    private=None,
    tags=None,
    commit_message=_PUSH_MERGED_DEFAULT_COMMIT_MESSAGE,
    commit_description=_PUSH_MERGED_DEFAULT_COMMIT_DESCRIPTION,
    create_pr=False,
    revision=None,
    _always_save=False,
    save_method=None,
):
    """Push the merged model to the Hub; repo_id defaults to the save_directory name. An existing save_directory goes
    up as it is, unless it holds another format than save_method."""
    from huggingface_hub import HfApi

    save_directory = Path(save_directory)
    save = _always_save or not (save_directory / "model.safetensors.index.json").exists()
    if not save and save_method is not None:
        save = (save_method == "merged_4bit") != _saved_in_mlx_bits(save_directory)
    if save and save_method is None and _model_has_quantized_module(model):
        print("Unsloth: Merging to 16 bit for the upload. save_method = 'merged_4bit' uploads the 4-bit model instead.")

    def _stamps():
        out = {}
        for root, _dirs, files in os.walk(save_directory):
            for name in files:
                path = os.path.join(root, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                out[os.path.relpath(path, save_directory).replace(os.sep, "/")] = (st.st_mtime_ns, st.st_size)
        return out

    before_save = _stamps() if _always_save else None
    if save:
        four_bit = save_method == "merged_4bit"
        save_merged_model(
            model, tokenizer, save_directory, dequantize=not four_bit, quantize_unquantized=four_bit, base_names=not four_bit,
        )

    if repo_id is None:
        repo_id = save_directory.name

    # Capture intent before backfilling defaults; Unsloth's own defaults do not count as a custom request.
    _caller_wants_commit_metadata = bool(
        create_pr
        or commit_message not in (None, _PUSH_MERGED_DEFAULT_COMMIT_MESSAGE)
        or commit_description not in (None, _PUSH_MERGED_DEFAULT_COMMIT_DESCRIPTION)
    )

    # Match the GPU path's commit suffix.
    if commit_message is None:
        commit_message = ""
    if "Unsloth" not in commit_message:
        commit_message = (commit_message + " (Trained with Unsloth)").lstrip()
    if commit_description is None:
        commit_description = "Upload model trained with Unsloth 2x faster"
    elif "Unsloth 2x faster" not in commit_description:
        commit_description += " (Trained with Unsloth 2x faster)"

    api = HfApi(token=token)
    _ensure_hub_repo_visibility(api, repo_id, private)

    from unsloth_zoo.hub_card import add_tags_to_hub_model_card, prepare_mlx_card
    from unsloth_zoo.mlx.push_files import (
        files_not_to_push, forget_earlier_upload, merged_weight_files, remove_stale_remote_files,
    )
    keep_card = prepare_mlx_card(api, repo_id, revision, save_directory, tags)

    weight_files, index = merged_weight_files(save_directory)
    upload_filter = {} if keep_card is False else {"ignore_patterns": ["README.md"]}
    if before_save is not None:
        import glob
        # Keep top-level sidecars: _copy_source_sidecars skips existing targets, so they can be old copies.
        upload_filter["allow_patterns"] = sorted(
            glob.escape(rel) for rel, stamp in _stamps().items()
            if rel in weight_files or before_save.get(rel) != stamp
            or ("/" not in rel and os.path.splitext(rel)[1] in _MODEL_SIDECAR_SUFFIXES)
        )

    upload_filter["ignore_patterns"] = [
        *upload_filter.get("ignore_patterns", ()), *files_not_to_push(save_directory, weight_files),
    ]
    upload = dict(folder_path=str(save_directory), repo_id=repo_id, repo_type="model", revision=revision, **upload_filter)
    commit = None
    use_folder = _caller_wants_commit_metadata or not hasattr(api, "upload_large_folder")
    if not use_folder:
        try:
            forget_earlier_upload(save_directory)
        except OSError:
            use_folder = True
        else:
            try:
                api.upload_large_folder(**upload)
            except (AttributeError, TypeError):
                use_folder = True
    if use_folder:
        try:
            commit = api.upload_folder(
                **upload, commit_message=commit_message, commit_description=commit_description, create_pr=create_pr,
            )
        except (AttributeError, TypeError) as exc:
            if not _caller_wants_commit_metadata:
                raise
            raise RuntimeError(
                "Unsloth: upload_folder() failed but commit metadata or create_pr=True was requested; "
                "upload_large_folder() cannot preserve commit_message, commit_description, or create a PR. "
                "Upgrade huggingface_hub or retry without those kwargs."
            ) from exc
    if keep_card:
        add_tags_to_hub_model_card(api, repo_id, tags, revision, create_pr, commit)
    print(f"Unsloth: Pushed to https://huggingface.co/{repo_id}")

    if weight_files:
        # upload_folder opens no pull request when nothing changed, so the deletions need their own.
        pull_request = getattr(commit, "pr_revision", None)
        remove_stale_remote_files(
            api, repo_id, weight_files, index, pull_request or revision, create_pr=bool(create_pr and not pull_request),
        )


def push_to_hub_gguf(
    model,
    tokenizer,
    save_directory,
    repo_id,
    quantization_method="fast_quantized",
    token=None,
    private=None,
    first_conversion=None,
    imatrix_file=None,
):
    """Export to GGUF and push to the Hub; export arguments pass through to save_pretrained_gguf."""
    from huggingface_hub import HfApi

    save_directory = Path(save_directory)

    result = save_pretrained_gguf(
        model,
        tokenizer,
        save_directory,
        quantization_method=quantization_method,
        first_conversion=first_conversion,
        token=token,
        imatrix_file=imatrix_file,
    )
    reported = result.get("gguf_files") if isinstance(result, dict) else None

    api = HfApi(token=token)
    # Fail loudly so a private=True request never leaks GGUF shards publicly.
    _ensure_hub_repo_visibility(api, repo_id, private)

    gguf_files = _exported_gguf_files(
        save_directory,
        os.path.expanduser(os.fspath(imatrix_file))
        if isinstance(imatrix_file, (str, os.PathLike)) else None,
    )
    if reported is not None:
        # An empty manifest means this export wrote nothing; never fall back to other GGUFs in the folder.
        if not reported:
            raise RuntimeError(
                f"Unsloth: the GGUF export reported no files in {save_directory}, so nothing was pushed to {repo_id}."
            )
        reported = {os.path.abspath(f) for f in reported}
        gguf_files = [f for f in gguf_files if os.path.abspath(f) in reported]
    for gguf_file in gguf_files:
        api.upload_file(
            path_or_fileobj=str(gguf_file),
            path_in_repo=gguf_file.name,
            repo_id=repo_id,
        )

    print(f"Unsloth: GGUF pushed to https://huggingface.co/{repo_id}")



def detect_adapter_format(path):
    from unsloth_zoo.mlx.peft_interop import detect_adapter_format as _impl
    return _impl(path)


def normalize_peft_adapter_config(cfg, adapter_dir=None):
    from unsloth_zoo.mlx.peft_interop import normalize_peft_adapter_config as _impl
    return _impl(cfg, adapter_dir=adapter_dir)


def attach_and_bind_peft_adapter(model, adapter_dir, cfg):
    """Attach PEFT LoRA onto a live MLX model; all-or-nothing, never partially applied."""
    from unsloth_zoo.mlx.peft_interop import (
        PEFT_WEIGHTS_FILE,
        _EMBEDDING_LEAF_NAMES,
        _OUTPUT_HEAD_LEAF_NAMES,
        _TIED_FULL_STATE_REASON,
        _effective_scale,
        _tied_head_fold_error,
        _leaf_in,
        _raise_rejected,
        _reject_dora_dropout,
        group_peft_lora_pairs,
        peft_spellings,
        rename_to_mlx_tree,
    )
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRALinear

    if not cfg.get("_unsloth_peft_import"):
        from unsloth_zoo.mlx.peft_interop import normalize_peft_adapter_config
        cfg = normalize_peft_adapter_config(dict(cfg), adapter_dir=adapter_dir)
    _reject_dora_dropout(cfg)
    use_dora = bool(cfg.get("use_dora"))
    if use_dora:
        from mlx_lm.tuner.dora import DoRALinear

    tensors = dict(mx.load(os.path.join(adapter_dir, PEFT_WEIGHTS_FILE)))
    pairs, full_state, rejected = group_peft_lora_pairs(tensors, cfg)
    if rejected:
        _raise_rejected(rejected, f"{adapter_dir!r}")
    if not pairs:
        raise ValueError(
            f"Unsloth MLX: {adapter_dir!r} has no LoRA tensor pairs."
        )
    by_name = dict(model.named_modules())
    pairs, peft_paths = rename_to_mlx_tree(pairs, by_name, adapter_dir)
    full_state, full_state_paths = rename_to_mlx_tree(full_state, by_name)
    renamed = any(mlx != name for mlx, name in (peft_paths | full_state_paths).items())
    linear_types = (nn.Linear, nn.QuantizedLinear)
    dropout = float(cfg.get("lora_dropout") or 0.0)
    unmatched = []
    module_scales = {}
    module_ranks = {}
    staged = []
    emb_types = tuple(
        t for t in (nn.Embedding, nn.QuantizedEmbedding) if t is not None
    )
    tied_embeddings = _model_ties_output_to_embedding(model, by_name)
    for path in sorted(pairs):
        a, b = pairs[path]["A"], pairs[path]["B"]
        rank = int(a.shape[0])
        if int(b.shape[1]) != rank:
            unmatched.append(f"{path} (lora_A rank {rank} != lora_B rank {int(b.shape[1])})")
            continue
        module = by_name.get(path)
        # Exact types only: Linear subclasses misbehave inside LoRALinear.
        if module is None or type(module) not in linear_types:
            found = type(module).__name__ if module is not None else "no module"
            unmatched.append(
                f"{path} ({found}; the base model's MLX module tree names "
                "this weight differently, lacks it, or wraps it in an "
                "unsupported linear variant)"
            )
            continue
        # alpha_pattern is written for the names in the adapter file.
        scale = _effective_scale(cfg, peft_paths[path], pairs[path].get("file_rank", rank))
        mag = pairs[path].get("M")
        if use_dora and mag is None:
            unmatched.append(f"{path} (use_dora set but magnitude missing)")
            continue
        if not use_dora and mag is not None:
            unmatched.append(f"{path} (magnitude present without use_dora)")
            continue
        if use_dora:
            wrapped = DoRALinear.from_base(
                module, r=rank, dropout=dropout, scale=scale
            )
        else:
            wrapped = LoRALinear.from_base(
                module, r=rank, dropout=dropout, scale=scale
            )
        lora_a, lora_b = a.T, b.T
        if wrapped.lora_a.shape != lora_a.shape:
            unmatched.append(
                f"{path} (adapter in-dim {lora_a.shape[0]} != module in-dim "
                f"{wrapped.lora_a.shape[0]})"
            )
            continue
        if wrapped.lora_b.shape != lora_b.shape:
            unmatched.append(
                f"{path} (adapter out-dim {lora_b.shape[1]} != module "
                f"out-dim {wrapped.lora_b.shape[1]})"
            )
            continue
        wrapped.lora_a = lora_a
        wrapped.lora_b = lora_b
        if use_dora:
            if getattr(mag, "ndim", 0) != 1 or mag.shape != wrapped.m.shape:
                unmatched.append(
                    f"{path} (magnitude shape {tuple(mag.shape)} != module "
                    f"out-dim {wrapped.m.shape[0]})"
                )
                continue
            wrapped.m = mag
        staged.append((path, wrapped))
        module_scales[path] = scale
        module_ranks[path] = rank
    applied_full_state = {}
    fs_plan = []
    for path, entries in sorted(full_state.items()):
        origin = entries["__origin__"]
        module = by_name.get(path)
        if (
            origin == "embedding_auto"
            and tied_embeddings
            and _leaf_in(path, _OUTPUT_HEAD_LEAF_NAMES)
        ):
            emb_candidates = [
                m for n, m in by_name.items()
                if _leaf_in(n, _EMBEDDING_LEAF_NAMES)
                and isinstance(m, emb_types)
            ]
            if len(emb_candidates) > 1:
                unmatched.append(
                    f"{path} (multiple embedding modules; the tied "
                    "output-head duplicate cannot be attributed)"
                )
                continue
            emb_module = emb_candidates[0] if emb_candidates else None
            emb_weight = getattr(emb_module, "weight", None)
            for _ep, _ev in full_state.items():
                if _leaf_in(_ep, _EMBEDDING_LEAF_NAMES):
                    emb_weight = _ev.get("weight", emb_weight)
                    break

            def _equal(live, snap):
                return bool(mx.array_equal(live, snap.astype(live.dtype)))

            _err = _tied_head_fold_error(path, entries, emb_weight, _equal)
            if _err:
                unmatched.append(_err)
            continue
        if module is None:
            if tied_embeddings and _leaf_in(path, _OUTPUT_HEAD_LEAF_NAMES):
                unmatched.append(
                    f"{path} (this model ties its embeddings and has no "
                    "output-head module, so peft modules_to_save on the "
                    "head has no MLX counterpart)"
                )
            else:
                unmatched.append(f"{path} (full-state target missing)")
            continue
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            unmatched.append(
                f"{path} (a quantized base cannot verify or accept a "
                "full-module snapshot; exclude the module from "
                "quantization to import it)"
            )
            continue
        if (
            origin == "modules_to_save"
            and tied_embeddings
            and (
                isinstance(module, emb_types)
                or _leaf_in(path, _OUTPUT_HEAD_LEAF_NAMES)
            )
        ):
            unmatched.append(f"{path} ({_TIED_FULL_STATE_REASON})")
            continue
        for tname, tensor in entries.items():
            if tname == "__origin__":
                continue
            live = getattr(module, tname, None)
            if live is None or tuple(live.shape) != tuple(tensor.shape):
                unmatched.append(
                    f"{path}.{tname} (full-state shape mismatch; resized "
                    "vocabularies are not supported yet)"
                )
                continue
            if "float" not in str(tensor.dtype).lower():
                unmatched.append(
                    f"{path}.{tname} (non-floating snapshot dtype "
                    f"{tensor.dtype}; packed or quantized state cannot "
                    "restore as module state)"
                )
                continue
            # modules_to_save trains in float32, so a float16 model must not round its snapshot.
            keep32 = (
                origin == "modules_to_save" and live.dtype == mx.float16
                and not is_mlx_norm_parameter_path(f"{path}.{tname}")
            )
            tensor = tensor.astype(mx.float32 if keep32 else live.dtype)
            if bool(mx.array_equal(live, tensor)):
                continue
            fs_plan.append((module, tname, tensor))
            applied_full_state[path] = origin
        if origin == "modules_to_save" and path not in applied_full_state:
            applied_full_state[path] = origin
    # peft replaces the ENTIRE module, so a truncated snapshot keeps base state.
    from mlx.utils import tree_flatten as _tree_flatten
    for _name in sorted(set(cfg.get("modules_to_save") or [])):
        for _parent_path, _parent in by_name.items():
            # Raw endswith, matching peft's selection (["head"] wraps lm_head).
            if not any(p.endswith(_name) for p in (peft_spellings(_parent_path) if renamed else (_parent_path,))):
                continue
            for _k, _v in _tree_flatten(_parent.parameters()):
                _tname = _k.rsplit(".", 1)[-1]
                _sub = (
                    _parent_path if "." not in _k
                    else f"{_parent_path}.{_k[: -len(_tname) - 1]}"
                )
                if _tname not in (full_state.get(_sub) or {}):
                    unmatched.append(
                        f"{_sub}.{_tname} (modules_to_save snapshot for "
                        f"{_name!r} lacks this tensor; peft snapshots are "
                        "full module state)"
                    )
    if unmatched:
        preview = "; ".join(unmatched[:5])
        if len(unmatched) > 5:
            preview += f"; ... (+{len(unmatched) - 5} more)"
        raise ValueError(
            f"Unsloth MLX: {len(unmatched)} PEFT adapter entr(ies) do not "
            f"map onto the loaded MLX model ({preview}). Refusing a "
            "partial import."
        )
    from .loader import _has_float16_parameters, _restore_float16_full_module
    float16_model = _has_float16_parameters(model)
    model.freeze()
    for module, tname, tensor in fs_plan:
        setattr(module, tname, tensor)
    from mlx.utils import tree_unflatten
    model.update_modules(tree_unflatten(
        [(path, wrapped) for path, wrapped in staged]
    ))
    model.train(bool(getattr(model, "training", False)))
    for path, origin in applied_full_state.items():
        if origin == "modules_to_save":
            # Not norms: the trainer upcasts those, and here they would run the whole decoder in float32.
            if not is_mlx_norm_parameter_path(f"{path}.weight"):
                _restore_float16_full_module(by_name[path], float16_model)
            by_name[path].unfreeze()
    model._unsloth_full_state_modules = dict(applied_full_state)
    model._unsloth_peft_converted = True
    mx.eval(model.parameters())
    model._unsloth_lora_module_scales = dict(module_scales)
    model._unsloth_lora_module_ranks = dict(module_ranks)
    return len(staged)
