# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import functools
import hashlib
import inspect
import itertools
import math
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import NamedTuple

import mlx.core as mx
from . import nax
from .nax import _source_probe_key


_BATCH_DECODE = ContextVar("batch_decode", default = None)
_NATIVE_SDPA = mx.fast.scaled_dot_product_attention
_FUSED_NATIVE_SDPA = None
_GUARDED_SDPA = None
_FUSED_GUARDED_SDPA = None


_TREE_PIPELINES = set()
_TREE_WARMUP = ContextVar("tree_warmup", default = None)
_TREE_WARMUP_LOCK = Lock()


def _tree_pipeline_ready(probe, key, signature):
    if (probe, signature) in _TREE_PIPELINES:
        return True
    if (pending := _TREE_WARMUP.get()) is not None:
        pending.setdefault((probe, key), set()).add(signature)
    return False


@contextmanager
def warm_tree_attention():
    pending = {}
    token = _TREE_WARMUP.set(pending)
    try:
        yield
    finally:
        _TREE_WARMUP.reset(token)
    with _TREE_WARMUP_LOCK:
        for (probe, key), requests in pending.items():
            signatures = tuple(sorted(s for s in requests if (probe, s) not in _TREE_PIPELINES))
            if signatures and nax.kernel_probe_passed(key, __name__, probe.__name__, lambda: True, args = (signatures,)):
                try:
                    probe(signatures, compare = False)
                except (RuntimeError, ValueError):
                    continue
                _TREE_PIPELINES.update((probe, s) for s in signatures)


def _register_sdpa_guard(guard, stock):
    global _GUARDED_SDPA
    if (stock is _NATIVE_SDPA and type(stock) is type(mx.add)) or stock is _FUSED_NATIVE_SDPA:
        _GUARDED_SDPA = (guard, stock)


def _unmasked_rows_dispatch(current):
    for pair in (_GUARDED_SDPA, _FUSED_GUARDED_SDPA):
        if pair is not None and current is pair[0]:
            return pair[1]
    return None


def _result_dtype(queries, q_keys, q_values):
    # `mx.quantized_matmul` widens to float32 when either cache disagrees with the queries.
    same = queries.dtype == q_keys[1].dtype == q_values[1].dtype
    return queries.dtype if same else mx.float32


def _row_bytes(q_cache, group_size, dtype):
    # Dequantized plus packed bytes; a prefix view is compacted first, and contiguity is not visible from the arrays, so compaction is always charged.
    packed = sum(part.shape[-1] * part.dtype.size for part in q_cache)
    return q_cache[1].shape[-1] * group_size * dtype.size + packed


def dequantizing_is_smaller(queries, q_keys, q_values, group_size):
    """Scores cost `HQ * L` per cached token, the copy `HKV` rows; the depth cancels."""
    dtype = _result_dtype(queries, q_keys, q_values)
    HQ, L = queries.shape[-3], queries.shape[-2]
    HKV = q_keys[0].shape[-3]
    scores = HQ * L * dtype.size
    copy = HKV * (_row_bytes(q_keys, group_size, dtype) + _row_bytes(q_values, group_size, dtype))
    padding = forced_padding_row_bytes(q_keys[1].shape[-1] * group_size, q_values[1].shape[-1] * group_size, HKV,
                                       dtype.size, q_keys[0].shape[-2])
    return scores > copy + padding


# Shapes mlx fuses (has_fused_kernel and use_fallback, mlx 0.32.5); elsewhere a copy would add cost.
_FUSED_FULL_HEAD_DIMS = frozenset((64, 72, 80, 96, 128))
_FUSED_VECTOR_HEAD_DIMS = frozenset((64, 96, 128, 256))
_SPLIT_VECTOR_HEAD_DIMS = frozenset((64, 96, 128, 192, 256))
_SPLIT_MIN_QUERIES = 1024
# On NAX, half-precision head_dim 256 also fuses from this many queries once batch x heads fills the machine.
_HALF_D256_MIN_QUERIES, _HALF_D256_MIN_HEADS = 512, 8
_D512_MIN_QUERY_BLOCKS = 1024
# mlx also fuses square causal head_dim 256 prefill this long; on NAX the split covers it.
_SQUARE_D256_MIN_QUERIES = 2048


def _atoi(value):
    match = re.match(r"\s*[+-]?\d+", value)
    return int(match.group()) if match else 0


def mlx_setting(name, default):
    # mlx 0.32.5 reads its settings through mx.config, which caches `default` on first read: pass mlx's own.
    if hasattr(mx, "config"):
        return mx.config.get(name, default)
    return _atoi(os.environ.get(name, str(default)))


def _tf32_enabled():
    return mlx_setting("MLX_ENABLE_TF32", 1) != 0


def _stock_runs_nax():
    # mlx picks its NAX kernels from the hardware; `UNSLOTH_MLX_NAX=0` turns off only Unsloth's own routes.
    from . import nax

    return nax.nax_available() or (os.environ.get("UNSLOTH_MLX_NAX") == "0" and nax._nax_gpu()
                                   and nax._stock_nax_kernels())


def _full_kernel_exists(queries, q_keys, head_dim, value_dim, dtype, mask):
    B, HQ, L = queries.shape[0], queries.shape[-3], queries.shape[-2]
    S = q_keys[0].shape[-2]
    causal = isinstance(mask, str) and mask == "causal"
    if causal and L > S:
        return False
    nax = (causal or isinstance(mask, mx.array)) and (_tf32_enabled() or dtype != mx.float32) and _stock_runs_nax()
    if head_dim == value_dim == 256:
        if nax and (L >= _SPLIT_MIN_QUERIES or dtype in (mx.bfloat16, mx.float16) and L >= _HALF_D256_MIN_QUERIES
                    and B * HQ >= _HALF_D256_MIN_HEADS):
            return True
        return dtype != mx.float32 and causal and L >= _SQUARE_D256_MIN_QUERIES and L == S
    if head_dim == value_dim == 512:
        return nax and L >= _SPLIT_MIN_QUERIES and B * HQ * -(-L // 32) >= _D512_MIN_QUERY_BLOCKS
    return ((head_dim == value_dim and head_dim in _FUSED_FULL_HEAD_DIMS)
            or (head_dim, value_dim) == (96, 64))


@functools.lru_cache(maxsize=4)
def _mlx_version(version):
    return tuple(map(int, version.split(".")[:2]))


def _early_split_keys(batch, kv_heads):
    if _mlx_version(mx.__version__) < (0, 34) or not batch or (kv_heads == 1 and not _stock_runs_nax()):
        return math.inf
    return max(128, -(-1024 // (batch * kv_heads)))


def _vector_kernel_exists(queries, q_keys, head_dim, value_dim, dtype, mask, sinks=None):
    L, S, HKV = queries.shape[-2], q_keys[0].shape[-2], q_keys[0].shape[-3]
    gqa = queries.shape[-3] // HKV
    if L > S:
        return False
    split = L * gqa > 32
    if not split and head_dim == value_dim == 192 and _mlx_version(mx.__version__) >= (0, 34):
        split = (L * gqa > 8 and (nax._gpu_generation() or 15) < 15
                 or L > 1 and L * gqa >= 16 and S >= _early_split_keys(queries.shape[0], HKV))
    if split:
        return (sinks is None and L * gqa <= 128 and head_dim == value_dim and head_dim in _SPLIT_VECTOR_HEAD_DIMS
                and S >= 128 and not isinstance(mask, mx.array)
                and (HKV > 1 or _stock_runs_nax() and (_tf32_enabled() or dtype != mx.float32)))
    if head_dim == value_dim == 512:
        modern = _mlx_version(mx.__version__) >= (0, 34)
        min_keys = mlx_setting("MLX_SDPA_D512_MIN_KL", -1 if modern else 1024)
        if min_keys == 0:
            return True
        half = dtype in (mx.bfloat16, mx.float16)
        if modern and min_keys < 0:
            min_keys = 512 if half else 1024
        if L != 1 or S < min_keys:
            return False
        masked = isinstance(mask, mx.array)
        if not modern or not half:
            return gqa == 8 and not masked
        return 4 <= gqa <= 8 or 9 <= gqa <= 20 and (queries.shape[0] * HKV > 1 or masked and S < 1536)
    return ((head_dim == value_dim and head_dim in _FUSED_VECTOR_HEAD_DIMS)
            or (head_dim, value_dim) in ((192, 128), (96, 64)))


def _mask_reaches_fused_heads(mask, shape):
    # mlx right-aligns masks to [B, HQ, L, S], runtimes read a 3-D mask's axis 0 as batch: fuse unambiguous ones only.
    lead = mask.shape[:-2]
    return (len(lead) == 1 and lead[0] == 1) or (len(lead) == 2 and lead[0] in (1, shape[0]) and lead[1] in (1, shape[1]))


def fused_kernel_exists(queries, q_keys, q_values, group_size, mask=None):
    """Whether mlx will really fuse this call."""
    dtype = _result_dtype(queries, q_keys, q_values)
    if isinstance(mask, mx.array) and mask.ndim > 2 and not _mask_reaches_fused_heads(mask, queries.shape):
        return False
    if isinstance(mask, mx.array) and mx.issubdtype(mask.dtype, mx.floating):
        # The fused kernel rejects such a mask; the runtime widens the scores instead.
        if mx.result_type(mask.dtype, dtype) != dtype:
            return False
    head_dim = q_keys[1].shape[-1] * group_size
    value_dim = q_values[1].shape[-1] * group_size
    if queries.shape[-2] > 8:
        return _full_kernel_exists(queries, q_keys, head_dim, value_dim, dtype, mask)
    return _vector_kernel_exists(queries, q_keys, head_dim, value_dim, dtype, mask)


# mlx builds full `[B, HQ, L, S]` scores for these causal calls; below the floors that is small and faster.
_FORCED_MIN_QUERIES = 16
_FORCED_MIN_KEYS = 8192


def _forced_widths(head_dim, value_dim):
    """The (head_dim, value_dim) a forced call runs at, or None. Zero padding leaves the attention exact."""
    if head_dim == value_dim == 256:
        return 256, 256
    if (head_dim, value_dim) == (192, 128):
        # No 192/128 kernel past 8 queries; NAX runs 256 faster than 192, elsewhere the reverse.
        return (256, 256) if _stock_runs_nax() else (192, 192)
    return None


def _forces_fused(queries, n_keys, head_dim, value_dim, dtype, mask):
    return (_forced_widths(head_dim, value_dim) is not None and isinstance(mask, str) and mask == "causal"
            and _FORCED_MIN_QUERIES <= queries.shape[-2] <= n_keys and n_keys >= _FORCED_MIN_KEYS
            and dtype != mx.float32 and mx.metal.is_available() and mx.default_device() == mx.gpu)


def forced_padding_row_bytes(head_dim, value_dim, kv_heads, dtype_size, n_keys):
    """Bytes per cached token a forced call over `n_keys` holds in its padded copies of K and V."""
    widths = _forced_widths(head_dim, value_dim)
    if widths is None or dtype_size == 4 or n_keys < _FORCED_MIN_KEYS:
        return 0
    copied = (widths[0] if widths[0] != head_dim else 0) + (widths[1] if widths[1] != value_dim else 0)
    return kv_heads * copied * dtype_size


def _pad_width(x, width):
    return x if x.shape[-1] == width else mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, width - x.shape[-1])])


def _blocks_d512_scores(queries, n_keys, head_dim, value_dim, dtype, mask):
    # mlx's use_blocked_d512: off NAX these calls hold about 256 queries' scores, not all of them.
    return (head_dim == value_dim == 512 and isinstance(mask, str) and mask == "causal"
            and _SPLIT_MIN_QUERIES <= queries.shape[-2] <= n_keys and dtype != mx.float32
            and not _stock_runs_nax() and mx.metal.is_available() and mx.default_device() == mx.gpu)


def runtime_fuses(queries, q_keys, q_values, group_size, mask=None):
    """Whether a loaded model's call avoids building full scores: mlx's own route or a forced one."""
    route = (queries, q_keys[0].shape[-2], q_keys[1].shape[-1] * group_size, q_values[1].shape[-1] * group_size,
             _result_dtype(queries, q_keys, q_values), mask)
    return (fused_kernel_exists(queries, q_keys, q_values, group_size, mask)
            or _forces_fused(*route) or _blocks_d512_scores(*route))


def fused_sdpa_over(stock):
    """Wrap `mx.fast.scaled_dot_product_attention`; training keeps mlx's own dispatch."""
    @functools.wraps(stock)
    def sdpa(q, k, v, *, scale, mask=None, sinks=None, **kwargs):
        from .utils import mlx_training_patches_active

        decode = _BATCH_DECODE.get() if type(k) is _BatchArray else None
        if decode is not None and not kwargs and sinks is None and (stock is _NATIVE_SDPA or _unmasked_rows_dispatch(stock) is _NATIVE_SDPA):
            out = decode(q, k, v, scale, mask)
            if out is not None:
                return out
        window = None
        if isinstance(mask, WindowMask):
            original, window = mask
            if not (native_window_supported(q, k, v) and not kwargs and sinks is None
                    and not mlx_training_patches_active()):
                window = None
            # The model slices only array masks to the queries it keeps, so a descriptor arrives untrimmed.
            mask = original
            if isinstance(mask, mx.array) and mask.shape[-2] != q.shape[-2]:
                mask = mask[..., -q.shape[-2]:, :]
        elif (isinstance(mask, mx.array) and mask.dtype == mx.bool_
                and mask.shape == (q.shape[-2], k.shape[-2]) and sinks is None and not kwargs
                and native_window_supported(q, k, v, (128, 256)) and not mlx_training_patches_active()):
            tag = mask._unsloth_window if isinstance(mask, _VerifyWindowMask) else None
            window = tag[0] if tag is not None and mask.shape == (tag[2], tag[1] + tag[2]) and mask.shape[1] > tag[0] else _band_window(mask)
        if window is not None:
            try:
                return stock(q, k, v, scale=scale, mask="causal", window_size=window, force_fused=True)
            except ValueError:   # mlx has no fused windowed backward
                pass
        if (not kwargs and (isinstance(mask, _VerifyWindowMask) or (isinstance(mask, str) and mask == "causal"))
                and q.ndim == 4 and 2 <= q.shape[-2] <= _SPLIT_VERIFY_MAX_ROWS):
            out = _split_verify_sdpa(q, k, v, scale, mask, sinks)
            if out is not None:
                return out
        if (sinks is None and not kwargs and q.dtype == k.dtype == v.dtype
                and _forces_fused(q, k.shape[-2], k.shape[-1], v.shape[-1], q.dtype, mask)
                and not mlx_training_patches_active()):
            head_dim, value_dim = _forced_widths(k.shape[-1], v.shape[-1])
            out = stock(_pad_width(q, head_dim), _pad_width(k, head_dim), _pad_width(v, value_dim), scale=scale,
                        mask=mask, force_fused=True)
            return out if value_dim == v.shape[-1] else out[..., :v.shape[-1]]
        return stock(q, k, v, scale=scale, mask=mask, sinks=sinks, **kwargs)
    return sdpa


class WindowMask(NamedTuple):
    """An internally built mask retained alongside its native causal-window equivalent."""
    original: mx.array | str
    window: int


def native_window_available():
    """Whether this runtime and device can run native-window attention."""
    return (os.environ.get("UNSLOTH_MLX_NATIVE_WINDOW", "1") != "0"
            and "window_size" in (mx.fast.scaled_dot_product_attention.__doc__ or "")
            and mx.metal.is_available() and mx.default_device() == mx.gpu)


def native_window_supported(q, k, v, head_dims=(256,)):
    return (native_window_available() and q.dtype == k.dtype == v.dtype
            and q.dtype in (mx.bfloat16, mx.float16) and q.ndim == k.ndim == v.ndim == 4
            and _SPLIT_MIN_QUERIES <= q.shape[-2] <= k.shape[-2]
            and q.shape[-1] == k.shape[-1] == v.shape[-1] and q.shape[-1] in head_dims)


def _band_window(mask):
    try:
        mx.eval(mask)   # refuses a traced mask, whose buffer cannot be read
        with memoryview(mask) as view:
            # A proper band ends at the final key and starts after the first.
            if view[-1, 0] or not view[-1, -1]:
                return None
        N, K = mask.shape
        rows, cols = mx.arange(K - N, K)[:, None], mx.arange(K)[None]
        window = mask[-1].astype(mx.int32).sum()
        same = mx.array_equal(mask, (rows >= cols) & (rows < cols + window))
        mx.eval(window, same)
    except ValueError:   # a mask traced inside a function transformation
        return None
    return window.item() if same.item() else None


def install_fused_attention():
    """Route eligible calls of every runtime onto the fused kernel, idempotently."""
    from .inference import install_split_verify_masks

    global _FUSED_NATIVE_SDPA, _FUSED_GUARDED_SDPA
    stock = mx.fast.scaled_dot_product_attention
    if not getattr(stock, _FUSED_PATCH_FLAG, False):
        patched = fused_sdpa_over(stock)
        setattr(patched, _FUSED_PATCH_FLAG, True)
        if stock is _NATIVE_SDPA and type(stock) is type(mx.add):
            _FUSED_NATIVE_SDPA = patched
        elif _GUARDED_SDPA is not None and stock is _GUARDED_SDPA[0]:
            _FUSED_GUARDED_SDPA = (patched, fused_sdpa_over(_GUARDED_SDPA[1]))
        mx.fast.scaled_dot_product_attention = patched
    install_split_verify_masks()


def dequantized_sdpa(queries, q_keys, q_values, scale, mask=None, group_size=64, bits=8):
    """Fused SDPA over one dequantized copy; an emptied row averages as in the unfused path, since mlx masks with a finite minimum rather than -inf."""
    dtype = _result_dtype(queries, q_keys, q_values)
    keys = mx.dequantize(*q_keys, group_size=group_size, bits=bits).astype(dtype)
    values = mx.dequantize(*q_values, group_size=group_size, bits=bits).astype(dtype)
    return mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask=mask)


def quantized_sdpa_over(unfused):
    """Wrap a runtime's `quantized_scaled_dot_product_attention`; it still answers below the tie."""
    # mlx-vlm 0.8.4 added `sinks` together with casting its result to the query dtype.
    to_query_dtype = "sinks" in inspect.signature(unfused).parameters

    @functools.wraps(unfused)
    def quantized_sdpa(queries, q_keys, q_values, scale, mask=None, group_size=64, bits=8,
                       **kwargs):
        # Delegate arguments this wrapper predates; mlx-vlm 0.8.4 always passes `sinks`, so None still fuses.
        if (set(kwargs) <= {"sinks"} and kwargs.get("sinks") is None
                and runtime_fuses(queries, q_keys, q_values, group_size, mask)
                and dequantizing_is_smaller(queries, q_keys, q_values, group_size)):
            out = dequantized_sdpa(queries, q_keys, q_values, scale, mask, group_size=group_size, bits=bits)
            return out.astype(queries.dtype) if to_query_dtype and out.dtype != queries.dtype else out
        return unfused(queries, q_keys, q_values, scale, mask, group_size=group_size, bits=bits,
                       **kwargs)
    return quantized_sdpa


_PATCH_FLAG = "_unsloth_quantized_attention_patch"
_FUSED_PATCH_FLAG = "_unsloth_fused_attention_patch"

_PATCH_TARGETS = ("mlx_lm.models.base", "mlx_vlm.models.base")


def install_quantized_attention():
    """Wrap the imported runtimes' quantized attention, idempotently; returns the paths patched."""
    import sys

    if hasattr(mx.fast, "quantized_scaled_dot_product_attention"):
        return ()

    patched = []
    for module_path in _PATCH_TARGETS:
        module = sys.modules.get(module_path)
        if module is None or getattr(module, _PATCH_FLAG, False):
            continue
        unfused = getattr(module, "quantized_scaled_dot_product_attention", None)
        if unfused is None:
            continue
        module.quantized_scaled_dot_product_attention = quantized_sdpa_over(unfused)
        setattr(module, _PATCH_FLAG, True)
        patched.append(module_path)
    return tuple(patched)


def _indexed_attention_training_over(original):
    @functools.wraps(original)
    def attention(*args, **kwargs):
        from .utils import mlx_training_patches_active
        if mlx_training_patches_active():
            return None
        return original(*args, **kwargs)
    return attention


def _qsa_attention_training_over(original):
    import inspect
    backend = original.__globals__
    signature = inspect.signature(original)

    # *args pass-through: the wrapper outlives training, so newer mlx-vlm kwargs must reach `original`.
    @functools.wraps(original)
    def attention(*args, **kwargs):
        from .utils import mlx_training_patches_active
        if mlx_training_patches_active():
            call = signature.bind(*args, **kwargs)
            call.apply_defaults()
            a = call.arguments
            q, k, v = a["queries"], a["keys"], a["values"]
            plan = backend["select_qsa_execution_plan"](
                q, k, v, a["block_indices"], a["query_ends"],
                block_size=a["block_size"], causal=a["causal"],
                allow_sparse_decode=a.get("allow_sparse_decode", False))
            if plan is backend["QSAExecutionPlan"].INDEXED_SPARSE_PREFILL:
                # The fused path ignores `mask`; its selection owns the sparse mask.
                sparse_mask = a["mask_factory"]()
                output = backend["scaled_dot_product_attention"](
                    q, k, v, cache=a["cache"], scale=a["scale"], mask=sparse_mask)
                return mx.where(mx.any(sparse_mask, axis=-1, keepdims=True), output, 0)
        return original(*args, **kwargs)
    return attention


def _banded_mask_training_over(original):
    """Inkling's Metal mask kernel has no VJP; training adds the transpose of its non-Metal branch's gather."""
    @functools.wraps(original)
    def banded_additive_mask(rel, proj, q_offset, S, sliding, rel_extent, left_padding=None, shape_ref=None):
        from .utils import mlx_training_patches_active
        if not mlx_training_patches_active():
            return original(rel, proj, q_offset, S, sliding, rel_extent,
                            left_padding=left_padding, shape_ref=shape_ref)
        q_offset, S, sliding, rel_extent = int(q_offset), int(S), int(sliding), int(rel_extent)
        has_padding, has_ref = left_padding is not None, shape_ref is not None

        def unpack(rest):
            return (rest[0] if has_padding else None), (rest[-1] if has_ref else None)

        @mx.custom_function
        def mask(rel, proj, *rest):
            padding, ref = unpack(rest)
            return original(rel, proj, q_offset, S, sliding, rel_extent, left_padding=padding, shape_ref=ref)

        @mask.vjp
        def mask_vjp(primals, cotangent, output):
            rel, proj, *rest = primals
            padding, _ = unpack(rest)
            dist = mx.arange(proj.shape[1])
            key = mx.arange(rel.shape[1])[:, None] + q_offset - dist
            read = (key >= 0) & (dist < rel_extent)
            if sliding > 0:
                read = read & (dist < sliding)
            if padding is not None:
                cotangent = mx.where((mx.arange(S) >= padding[:, None])[:, None, None], cotangent, 0)
            index = mx.broadcast_to(mx.clip(key, 0, S - 1), (*cotangent.shape[:3], key.shape[-1]))
            grad = mx.where(read, mx.take_along_axis(cotangent, index, axis=-1), 0)
            grad = grad.astype(mx.float32).transpose(0, 2, 1, 3)
            d_rel = grad @ proj.astype(mx.float32).T
            d_proj = rel.reshape(-1, rel.shape[-1]).astype(mx.float32).T @ grad.reshape(-1, grad.shape[-1])
            return (d_rel.astype(rel.dtype), d_proj.astype(proj.dtype), *map(mx.zeros_like, rest))

        return mask(rel, proj, *(a for a in (left_padding, shape_ref) if a is not None))
    return banded_additive_mask


def _training_wrapper(original, wrap):
    # The inference routes' source contracts read the marker to see through the wrapper.
    wrapped = wrap(original)
    wrapped._unsloth_sparse_attention_original = original
    return wrapped


def install_sparse_attention_training():
    """Route loaded custom attention kernels through differentiable training paths."""
    import sys

    targets = (
        ("mlx_vlm.models.sparse_attention", "indexed_sparse_attention",
         _indexed_attention_training_over),
        ("mlx_vlm.models.qwen4_exp.qsa_kernel", "dispatch_qsa_attention",
         _qsa_attention_training_over),
        ("mlx_vlm.models.inkling.language", "banded_additive_mask",
         _banded_mask_training_over),
    )
    for module_path, name, wrap in targets:
        module = sys.modules.get(module_path)
        original = getattr(module, name, None)
        if original is None:
            continue
        if getattr(original, "_unsloth_sparse_attention_original", None) is not None:
            wrapped = original
            original = wrapped._unsloth_sparse_attention_original
        else:
            wrapped = _training_wrapper(original, wrap)
        for path, consumer in list(sys.modules.items()):
            if path.startswith("mlx_vlm.") and consumer is not None:
                for alias, value in list(vars(consumer).items()):
                    if value is original:
                        setattr(consumer, alias, wrapped)


# QSA block selection.
_SELECT_HEADER = """
#include <metal_simdgroup>
using namespace metal;

// mlx-vlm's sum(maximum(head_scores, 0), heads) / sqrt(d): maximum keeps NaN, col_reduce_small
// uses up to 8 partial accumulators (stride 8) then sums lanes 0..7, the divide is IEEE.
inline float qsa_block_score(const device float* scores, size_t head_stride, uint heads, float divisor) {
    float total = 0.0f;
    if (heads <= 8) {
        for (uint h = 0; h < heads; ++h) {
            const float v = scores[h * head_stride];
            total = (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + total;
        }
    } else {
        for (uint lane = 0; lane < 8; ++lane) {
            float part = 0.0f;
            for (uint h = lane; h < heads; h += 8) {
                const float v = scores[h * head_stride];
                part = (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + part;
            }
            total = lane == 0 ? part : part + total;
        }
    }
    return metal::precise::divide(total, divisor);
}

// Block scores are +0, positive or NaN; MLX's sort puts NaN above +inf.
inline uint qsa_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}
"""

# One threadgroup per query row: radix select finds the top-k threshold; ties keep the highest-index blocks.
_SELECT_SOURCE = """
    constexpr uint NSG = TG / 32;
    constexpr uint G = 32;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint nb = uint(dims[0]);
    const uint L = uint(dims[1]);
    const uint b = row / L;
    const uint c = metal::min(uint(metal::max(complete[row], 0)), nb);
    device int* picks = out + size_t(row) * TOPK;

    if (c <= TOPK) {
        for (uint i = tid; i < TOPK; i += TG) {
            picks[i] = i < TOPK - c ? -1 : int(i - (TOPK - c));
        }
        return;
    }

    threadgroup atomic_uint hist[2][256];
    threadgroup uint decided[2];
    threadgroup uint sg_ties[G][NSG];
    threadgroup uint sg_hits[G][NSG];
    device uint* keys = scratch + size_t(row) * nb;
    const device float* row_scores = scores + (size_t(b) * H * L + (row - b * L)) * nb;
    const size_t head_stride = size_t(L) * nb;
    const float div = divisor[0];

    for (uint i = tid; i < 256; i += TG) {
        atomic_store_explicit(&hist[0][i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prefix = 0;
    uint remaining = TOPK;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        threadgroup atomic_uint* h = hist[pass & 1];
        // The other histogram was last read before the previous pass's final barrier.
        for (uint i = tid; i < 256; i += TG) {
            atomic_store_explicit(&hist[(pass + 1) & 1][i], 0u, memory_order_relaxed);
        }
        for (uint e = tid; e < c; e += TG) {
            uint key;
            if (pass == 0) {
                key = qsa_order_key(qsa_block_score(row_scores + e, head_stride, H, div));
                keys[e] = key;
            } else {
                key = keys[e];
            }
            if (pass == 0 || (key >> (shift + 8)) == prefix) {
                atomic_fetch_add_explicit(&h[(key >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            // Lane l owns digits 8l..8l+7: find the digit where the count above reaches `remaining`.
            uint counts[8];
            uint owned = 0;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = atomic_load_explicit(&h[8 * lane + j], memory_order_relaxed);
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8 * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    const uint threshold = prefix;
    const uint skip = atomic_load_explicit(&hist[1][threshold & 255u], memory_order_relaxed) - remaining;
    uint tie_carry = 0;
    uint pick_carry = 0;
    for (uint g0 = 0; g0 < c; g0 += G * TG) {
        const uint chunks = metal::min(G, (c - g0 + TG - 1) / TG);
        uint hits = 0;
        if (skip) {
            uint ties = 0;
            for (uint j = 0; j < chunks; ++j) {
                const uint e = g0 + j * TG + tid;
                const uint tie = uint(e < c && keys[e] == threshold);
                ties |= tie << j;
                const uint simd_ties = simd_sum(tie);
                if (lane == 0) {
                    sg_ties[j][sg] = simd_ties;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0; j < chunks; ++j) {
                const uint e = g0 + j * TG + tid;
                const uint v = lane < NSG ? sg_ties[j][lane] : 0u;
                const uint tie = (ties >> j) & 1u;
                const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
                const uint rank = tie_carry + before + simd_prefix_exclusive_sum(tie);
                hits |= uint(e < c && (keys[e] > threshold || (tie && rank >= skip))) << j;
                tie_carry += simd_sum(v);
            }
        } else {
            if (g0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint j = 0; j < chunks; ++j) {
                const uint e = g0 + j * TG + tid;
                hits |= uint(e < c && keys[e] >= threshold) << j;
            }
        }
        for (uint j = 0; j < chunks; ++j) {
            const uint simd_hits = simd_sum((hits >> j) & 1u);
            if (lane == 0) {
                sg_hits[j][sg] = simd_hits;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < chunks; ++j) {
            const uint v = lane < NSG ? sg_hits[j][lane] : 0u;
            const uint hit = (hits >> j) & 1u;
            const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint rank = pick_carry + before + simd_prefix_exclusive_sum(hit);
            if (hit) {
                picks[rank] = int(g0 + j * TG + tid);
            }
            pick_carry += simd_sum(v);
        }
    }
"""


_SELECT_OWN_SOURCE = _SELECT_SOURCE.replace(
    "const uint nb = uint(dims[0]);", "const uint nb = uint(dims[0]) + uint(dims[2]);").replace(
    "key = qsa_order_key(qsa_block_score(row_scores + e, head_stride, H, div));",
    """key = qsa_order_key(e < uint(dims[0]) ? qsa_block_score(row_scores + e, head_stride, H, div)
                                     : qsa_block_score(own + (size_t(row - b * L) * H) * dims[2] + (e - uint(dims[0])),
                                                       size_t(dims[2]), H, div));""").replace(
    "const device float* row_scores = scores + (size_t(b) * H * L + (row - b * L)) * nb;",
    "const device float* row_scores = scores + (size_t(b) * H * L + (row - b * L)) * uint(dims[0]);").replace(
    "const size_t head_stride = size_t(L) * nb;", "const size_t head_stride = size_t(L) * uint(dims[0]);")
assert _SELECT_OWN_SOURCE.count("dims[2]") == 3 and _SELECT_OWN_SOURCE.count("dims[0]") == 5


@functools.cache
def _select_kernel(own = False):
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name = "unsloth_qsa_select_blocks" + "_own" * own, input_names = ["scores", "complete", "divisor", "dims", *["own"] * own],
        output_names = ["out", "scratch"], header = _SELECT_HEADER, source = _SELECT_OWN_SOURCE if own else _SELECT_SOURCE,
    )


@functools.cache
def _select_threads():
    # M1/M2 GPUs (g13/g14) cap a pipeline at 896 threads or fewer; the picks do not depend on the size.
    info = mx.device_info(mx.gpu) if hasattr(mx, "device_info") else mx.metal.device_info()
    family = re.match(r"applegpu_g(\d+)", str(info.get("architecture", "")))
    return 1024 if family is not None and int(family.group(1)) >= 15 else 512


@functools.cache
def _divisor(head_dim):
    # The float32 MLX makes of the Python float in `scores / math.sqrt(head_dim)`.
    return mx.array([math.sqrt(head_dim)], dtype = mx.float32)


@functools.lru_cache(maxsize = 128)
def _select_dims(nb, length, extra):
    return mx.array([nb, length, extra], dtype = mx.int32)


_SELECT_MAX_HEADS = 31  # MLX col_reduce_small uses 8 partial accumulators for H < 32; H >= 32 switches to col_reduce_looped


def select_blocks(scores, complete, topk, head_dim, own = None):
    """Returns [B, L, topk] int32 picks: -1 per missing pick first, then ascending; `own` is [L, H, 1, extra]."""
    B, H, L, nb = scores.shape
    if not 1 <= H <= _SELECT_MAX_HEADS:
        raise ValueError(f"Unsloth: QSA block selection supports 1..{_SELECT_MAX_HEADS} heads, got {H}")
    if topk < 1:
        raise ValueError(f"Unsloth: QSA block selection needs topk >= 1, got {topk}")
    extra = 0 if own is None else own.shape[-1]
    if own is not None and (B != 1 or own.shape != (L, H, 1, extra)):
        raise ValueError(f"Unsloth: QSA path block scores {own.shape} do not fit {scores.shape}")
    threads = _select_threads()
    out, _ = (_select_kernel() if own is None else _select_kernel(True))(
        inputs = [scores, mx.contiguous(complete.astype(mx.int32)), _divisor(head_dim),
                  _select_dims(nb, L, extra), *([] if own is None else [own])],
        template = [("H", H), ("TOPK", topk), ("TG", threads)],
        grid = (threads, B * L, 1), threadgroup = (threads, 1, 1),
        output_shapes = [(B, L, topk), (B * L, max(nb + extra, 1))], output_dtypes = [mx.int32, mx.uint32],
    )
    return out


_SELECT_KEYS_SOURCE = _SELECT_SOURCE.replace(
    """    device uint* keys = scratch + size_t(row) * nb;
    const device float* row_scores = scores + (size_t(b) * H * L + (row - b * L)) * nb;
    const size_t head_stride = size_t(L) * nb;
    const float div = divisor[0];""",
    "    (void)b;\n    const device uint* keys = order_keys + size_t(row) * nb;",
).replace(
    """            uint key;
            if (pass == 0) {
                key = qsa_order_key(qsa_block_score(row_scores + e, head_stride, H, div));
                keys[e] = key;
            } else {
                key = keys[e];
            }""",
    "            const uint key = keys[e];",
)
assert "order_keys" in _SELECT_KEYS_SOURCE and "row_scores" not in _SELECT_KEYS_SOURCE and "scratch" not in _SELECT_KEYS_SOURCE

# 12/10/10-bit digits on long index rows; keeping the first digit's candidates lets the last digit usually skip device reads. Ranking still uses the original block order.
_SELECT_LONG_KEYS_SOURCE = _SELECT_KEYS_SOURCE[:_SELECT_KEYS_SOURCE.index("    threadgroup atomic_uint hist")] + """
    const device uint* keys = order_keys + size_t(row) * nb;
    threadgroup uint sg_ties[G][NSG], sg_hits[G][NSG];
    threadgroup atomic_uint hist[4096], size;
    threadgroup uint candidates[TG], totals[NSG], decided[3];
    uint prefix = 0, remaining = TOPK, skip = 0;
    if (tid == 0) atomic_store_explicit(&size, 0u, memory_order_relaxed);
    for (uint pass = 0; pass < 3; ++pass) {
        const uint digits = pass == 0 ? 4 : 1;
        const uint shift = 20 - 10 * pass;
        const uint mask = digits * TG - 1;
        for (uint i = tid; i <= mask; i += TG) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = pass == 2 ? atomic_load_explicit(&size, memory_order_relaxed) : c;
        const bool compact = pass == 2 && count <= TG;
        for (uint i = tid; i < (compact ? count : c); i += TG) {
            const uint key = compact ? candidates[i] : keys[i];
            if (pass == 0 || (key >> (shift + 10)) == prefix) {
                atomic_fetch_add_explicit(&hist[(key >> shift) & mask], 1u, memory_order_relaxed);
                if (pass == 1) {
                    const uint slot = atomic_fetch_add_explicit(&size, 1u, memory_order_relaxed);
                    if (slot < TG) candidates[slot] = key;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint high = mask - tid * digits;
        uint counts[4], owned = 0;
        for (uint j = 0; j < digits; ++j) {
            counts[j] = atomic_load_explicit(&hist[high - j], memory_order_relaxed);
            owned += counts[j];
        }
        const uint total = simd_sum(owned);
        if (lane == 0) totals[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint above = simd_shuffle(simd_prefix_exclusive_sum(totals[lane]), sg) + simd_prefix_exclusive_sum(owned);
        if (above < remaining && remaining <= above + owned) {
            for (uint j = 0; j < digits; ++j) {
                if (above + counts[j] >= remaining) {
                    decided[0] = (prefix << 10) | (high - j);
                    decided[1] = remaining - above;
                    decided[2] = counts[j] - decided[1];
                    break;
                }
                above += counts[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
        skip = decided[2];
    }
    const uint threshold = prefix;
""" + _SELECT_KEYS_SOURCE[_SELECT_KEYS_SOURCE.index("    uint tie_carry"):]

_INDEX_KEYS_NAX_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
using namespace metal;

inline uint qsa_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}
"""

_INDEX_KEYS_NAX_SOURCE = """
    constexpr int KS = D + 8;
    constexpr int VEC4_PER_ROW = D / 4;
    const int L = dims[0];
    const int P = dims[1];
    const int b = int(threadgroup_position_in_grid.z);
    const int sm_tg = int(threadgroup_position_in_grid.y) * 64;
    const int sn_tg = int(threadgroup_position_in_grid.x) * 64;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup int tg_max_c[4];
    int my_c = (tid < 64 && sm_tg + int(tid) < L) ? complete[size_t(b) * L + sm_tg + int(tid)] : 0;
    my_c = simd_max(my_c);
    if (lane == 0) tg_max_c[sg] = my_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sn_tg >= metal::max(tg_max_c[0], tg_max_c[1])) return;

    threadgroup T Ks[64 * KS];
    for (int idx = int(tid); idx < 64 * VEC4_PER_ROW; idx += 128) {
        const int r = idx / VEC4_PER_ROW;
        const int c = (idx % VEC4_PER_ROW) * 4;
        *(threadgroup vec<T, 4>*)(Ks + r * KS + c) =
            *(const device vec<T, 4>*)(k + (size_t(b) * P + min(sn_tg + r, P - 1)) * D + c);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sm = sm_tg + int(sg >> 1) * 32;
    const int sn = sn_tg + int(sg & 1) * 32;
    const int sn_local = int(sg & 1) * 32;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    float acc[2][16];
    for (short a = 0; a < 2; ++a) for (short e = 0; e < 16; ++e) acc[a][e] = 0.0f;

    int qrow[2][2];
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i)
            qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, L - 1);

    constexpr int NL = H < 8 ? H : 8;
    for (int lan = 0; lan < NL; ++lan) {
        float part[2][16];
        if (H > 8) {
            for (short a = 0; a < 2; ++a) for (short e = 0; e < 16; ++e) part[a][e] = 0.0f;
        }
        for (int h = lan; h < H; h += 8) {
            auto ct_a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
            auto c0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
            auto c1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
            for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
            const device T* qh = q + (size_t(b) * H + h) * L * D;
            const device T* a00 = qh + size_t(qrow[0][0]) * D + fn;
            const device T* a01 = qh + size_t(qrow[0][1]) * D + fn;
            const device T* a10 = qh + size_t(qrow[1][0]) * D + fn;
            const device T* a11 = qh + size_t(qrow[1][1]) * D + fn;
            for (short kk = 0; kk < D; kk += 16) {
                const vec<T, 4> va00 = *(const device vec<T, 4>*)(a00 + kk);
                const vec<T, 4> va01 = *(const device vec<T, 4>*)(a01 + kk);
                const vec<T, 4> va10 = *(const device vec<T, 4>*)(a10 + kk);
                const vec<T, 4> va11 = *(const device vec<T, 4>*)(a11 + kk);
                for (short j = 0; j < 4; ++j) {
                    ct_a0[j] = va00[j]; ct_a0[4 + j] = va01[j];
                    ct_a1[j] = va10[j]; ct_a1[4 + j] = va11[j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        const vec<T, 4> vb = *(const threadgroup vec<T, 4>*)(Ks + (sn_local + tn * 16 + fm + i * 8) * KS + kk + fn);
                        for (short j = 0; j < 4; ++j) ct_b[tn * 8 + i * 4 + j] = vb[j];
                    }
                }
                op.run(ct_a0, ct_b, c0);
                op.run(ct_a1, ct_b, c1);
            }
            for (short e = 0; e < 16; ++e) {
                const float s0 = float(c0[e]), s1 = float(c1[e]);
                const float r0 = metal::isnan(s0) ? s0 : (s0 > 0.0f ? s0 : 0.0f);
                const float r1 = metal::isnan(s1) ? s1 : (s1 > 0.0f ? s1 : 0.0f);
                if (H > 8) { part[0][e] = r0 + part[0][e]; part[1][e] = r1 + part[1][e]; }
                else { acc[0][e] = r0 + acc[0][e]; acc[1][e] = r1 + acc[1][e]; }
            }
        }
        if (H > 8) {
            for (short e = 0; e < 16; ++e) {
                acc[0][e] = lan == 0 ? part[0][e] : part[0][e] + acc[0][e];
                acc[1][e] = lan == 0 ? part[1][e] : part[1][e] + acc[1][e];
            }
        }
    }

    const float div = divisor[0];
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            const int row = sm + tm * 16 + fm + i * 8;
            if (row >= L) continue;
            device uint* out_row = order_keys + (size_t(b) * L + row) * P;
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int col = sn + tn * 16 + fn + j;
                    if (col < P) {
                        out_row[col] = qsa_order_key(metal::precise::divide(acc[tm][tn * 8 + i * 4 + j], div));
                    }
                }
            }
        }
    }
"""

INDEX_SCORES_PROBE_KEY = _source_probe_key("qsa_index_scores", __file__)
_INDEX_KEYS_MAX_ELEMS = 1 << 25


@functools.cache
def _select_keys_kernel(wide = False):
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name = "unsloth_qsa_select_keys", input_names = ["order_keys", "complete", "dims"],
        output_names = ["out"], header = _SELECT_HEADER,
        source = _SELECT_LONG_KEYS_SOURCE if wide else _SELECT_KEYS_SOURCE,
    )


@functools.cache
def _index_keys_kernel():
    from . import nax
    if not nax.nax_available():
        return None
    return mx.fast.metal_kernel(
        name = "unsloth_qsa_index_keys_nax",
        input_names = ["q", "k", "complete", "divisor", "dims"],
        output_names = ["order_keys"],
        header = _INDEX_KEYS_NAX_HEADER,
        source = _INDEX_KEYS_NAX_SOURCE,
    )


_INDEX_KEYS_MAX_DIM = 240  # 64 * (D + 8) * 2 B <= 32 KB threadgroup memory


def score_and_select_shape_supported(n_heads, head_dim, rows, topk, dtype):
    """Whether `score_and_select_blocks` covers this prefill indexer geometry and dtype."""
    from . import nax
    return (nax.nax_available() and 1 <= n_heads <= _SELECT_MAX_HEADS
            and 16 <= head_dim <= _INDEX_KEYS_MAX_DIM and head_dim % 16 == 0
            and rows >= PREFILL_MIN_ROWS and topk >= 1
            and dtype in (mx.bfloat16, mx.float16))


def score_and_select_supported(query, pooled_keys, topk):
    """Whether `score_and_select_blocks` covers this prefill indexer call (tensor-unit GPUs)."""
    return (isinstance(query, mx.array) and isinstance(pooled_keys, mx.array)
            and query.ndim == 4 and pooled_keys.ndim == 4
            and query.shape[0] == pooled_keys.shape[0] and pooled_keys.shape[1] == 1
            and query.shape[3] == pooled_keys.shape[3]
            and pooled_keys.shape[2] > topk
            and pooled_keys.dtype == query.dtype
            and score_and_select_shape_supported(query.shape[1], query.shape[3], query.shape[2], topk, query.dtype))


def _index_order_keys(query, pooled_keys, complete, head_dim):
    B, H, L, D = query.shape
    if not 1 <= H <= _SELECT_MAX_HEADS:
        raise ValueError(f"Unsloth: QSA block selection supports 1..{_SELECT_MAX_HEADS} heads, got {H}")
    P = pooled_keys.shape[2]
    return _index_keys_kernel()(
        inputs = [mx.contiguous(query), mx.contiguous(pooled_keys), mx.contiguous(complete.astype(mx.int32)),
                  _divisor(head_dim), mx.array([L, P], dtype = mx.int32)],
        template = [("T", query.dtype), ("H", H), ("D", D)],
        grid = (128 * -(-P // 64), -(-L // 64), B), threadgroup = (128, 1, 1),
        output_shapes = [(B, L, P)], output_dtypes = [mx.uint32],
    )[0]


def score_and_select_blocks(query, pooled_keys, complete, topk, head_dim):
    """Fused QSA indexer scoring and top-k selection on [B, H, L, 128] queries and [B, 1, P, 128] pooled keys."""
    B, H, L, _ = query.shape
    P = pooled_keys.shape[2]
    if not 1 <= H <= _SELECT_MAX_HEADS:
        raise ValueError(f"Unsloth: QSA block selection supports 1..{_SELECT_MAX_HEADS} heads, got {H}")
    if topk < 1:
        raise ValueError(f"Unsloth: QSA block selection needs topk >= 1, got {topk}")
    threads = _select_threads()
    select = _select_keys_kernel(threads == 1024 and P >= 6144)
    step = max(64, _INDEX_KEYS_MAX_ELEMS // max(B * P, 1))
    chunks = []
    for start in range(0, L, step):
        stop = min(start + step, L)
        q_chunk = query[:, :, start:stop, :] if step < L else query
        c_chunk = complete[:, start:stop] if step < L else complete
        keys = _index_order_keys(q_chunk, pooled_keys, c_chunk, head_dim)
        rows = stop - start
        picks = select(
            inputs = [keys, mx.contiguous(c_chunk.astype(mx.int32)), mx.array([P, rows, 0], dtype = mx.int32)],
            template = [("TOPK", topk), ("TG", threads)],
            grid = (threads, B * rows, 1), threadgroup = (threads, 1, 1),
            output_shapes = [(B, rows, topk)], output_dtypes = [mx.int32],
        )[0]
        chunks.append(picks)
    return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis = 1)


def probe_index_scores():
    """Verify fused indexer scoring + radix select against fp32 scores on a non-multiple-of-tile geometry."""
    B, H, L, P, D, topk = 1, 4, 97, 600, 128, 512
    q = mx.random.normal((B, H, L, D), key = mx.random.key(31)).astype(mx.bfloat16)
    k = mx.random.normal((B, 1, P, D), key = mx.random.key(32)).astype(mx.bfloat16)
    complete = mx.concatenate([mx.full((B, 10), 100, mx.int32), mx.arange(513, 513 + L - 10, dtype = mx.int32)[None]], axis = 1)
    ref_scores = q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)
    ref_sum = mx.sum(mx.maximum(ref_scores, 0.0), axis = 1) / math.sqrt(D)
    got_keys = _index_order_keys(q, k, complete, D)
    got_sum = got_keys.view(mx.float32)
    valid = mx.arange(P, dtype = mx.int32)[None, None] < complete[..., None]
    diff = mx.where(valid, mx.abs(got_sum - ref_sum), 0.0).max().item()
    assert diff <= 1e-2, f"fused QSA indexer scores drifted by {diff}"
    got_picks = score_and_select_blocks(q, k, complete, topk, D)
    ref_picks = select_blocks(ref_scores, complete, topk, D)
    # Rows with complete <= topk must match exactly; every sparse row must share >= 95% of selected blocks.
    assert mx.array_equal(got_picks[:, :10], ref_picks[:, :10]).item(), "trivial prefix picks differed"
    per_row = mx.mean((mx.sort(got_picks[:, 10:], axis = -1) == mx.sort(ref_picks[:, 10:], axis = -1)).astype(mx.float32), axis = -1)
    assert per_row.min().item() >= 0.95, f"fused QSA indexer min-row overlap {per_row.min().item():.4f} < 0.95"


# Reductions over a fragment row: its lanes differ in bits 0 and 3 in both kernels' layouts.
_ROW_REDUCE = """
template <typename T>
inline T row_max(T x) {
  x = metal::max(x, simd_shuffle_xor(x, ushort(1)));
  return metal::max(x, simd_shuffle_xor(x, ushort(8)));
}

template <typename T>
inline T row_sum(T x) {
  x += simd_shuffle_xor(x, ushort(1));
  return x + simd_shuffle_xor(x, ushort(8));
}
"""

# Tensor-unit QSA prefill attention over the selected blocks (inexact: fp32 sums in another order).
_PREFILL_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define UNROLL _Pragma("clang loop unroll(full)")

""" + _ROW_REDUCE[1:]

# Tensor-unit QSA prefill attention in 16x32x32 matmuls with packed half2 PV; picks may be unsorted.
_PREFILL_SOURCE = """
    constexpr int DH = D / 2;
    constexpr int TDH = DH / 16;
    constexpr int NO = DH / 32;
    constexpr int BS = 1 << BS_LOG2;
    constexpr int SB = 32 / BS;
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const short fcol = 2 * fn;

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const int bi = int(threadgroup_position_in_grid.z);
    const int kL = params[0];
    const int L = params[1];
    const int KV = params[2];
    const float scale2 = scale[0] * 1.44269504089f;

    const int qe = query_ends[size_t(bi) * L + tq];
    const int complete = qe >> BS_LOG2;
    const int ntail = qe - (complete << BS_LOG2);
    const int nsel = complete > 0 ? TOPK : 0;
    const int U = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (U + SB - 1) / SB;

    const bool r0_ok = fm < GQA;
    const bool r1_ok = fm + 8 < GQA;
    const int h0 = (bi * KV + kvh) * GQA + (r0_ok ? fm : 0);
    const int h1 = (bi * KV + kvh) * GQA + (r1_ok ? fm + 8 : 0);
    const device T* qp0 = (const device T*)q + (size_t(h0) * L + tq) * D + dh * DH + fcol;
    const device T* qp1 = (const device T*)q + (size_t(h1) * L + tq) * D + dh * DH + fcol;
    const device T* kb = (const device T*)k + size_t(bi * KV + kvh) * kL * D + dh * DH + fcol;
    const device T* vb = (const device T*)v + size_t(bi * KV + kvh) * kL * D + dh * DH + fcol;
    const device int* blk = sel + (size_t(bi) * L + tq) * TOPK;

    threadgroup float xchg[2][256];

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      of0[i] = 0.0f;
      if (NO > 1) of1[i] = 0.0f;
      if (NO > 2) of2[i] = 0.0f;
      if (NO > 3) of3[i] = 0.0f;
    }
    float max_s[2] = {-INFINITY, -INFINITY};
    float sum_s[2] = {0.0f, 0.0f};

    int nrow_b[4];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short r = 0; r < 4; ++r) {
        const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> BS_LOG2);
        if (u < nsel) {
          const int b = blk[u];
          nrow_b[r] = uint(b) < uint(complete) ? b : 0;
        } else {
          nrow_b[r] = u < U ? complete : 0;
        }
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + ((16 * f + fn) >> BS_LOG2);
        if (u < nsel) {
          const int b = blk[u];
          ncol_n[f] = uint(b) < uint(complete) ? BS : 0;
        } else {
          ncol_n[f] = u < U ? ntail : 0;
        }
      }
    };
    if (nsteps > 0) fetch(0);

    for (int step = 0; step < nsteps; ++step) {
      uint krow[4];
      UNROLL for (short r = 0; r < 4; ++r) {
        const int k_in_blk = (16 * (r >> 1) + fm + 8 * (r & 1)) & (BS - 1);
        krow[r] = uint(min(nrow_b[r] * BS + k_in_blk, kL - 1));
      }
      int nvis[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        nvis[f] = ncol_n[f];
      }
      if (step + 1 < nsteps) fetch((step + 1) * SB);
      if (!simd_any(nvis[0] > 0 || nvis[1] > 0)) continue;

      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
      UNROLL for (short jj = 0; jj < NO; ++jj) {
        const vec<T, 8> qa = r0_ok ? *(const device vec<T, 8>*)(qp0 + 32 * jj) : vec<T, 8>(0);
        const vec<T, 8> qb = r1_ok ? *(const device vec<T, 8>*)(qp1 + 32 * jj) : vec<T, 8>(0);
        const vec<T, 8> a0 = *(const device vec<T, 8>*)(kb + size_t(krow[0]) * D + 32 * jj);
        const vec<T, 8> a1 = *(const device vec<T, 8>*)(kb + size_t(krow[1]) * D + 32 * jj);
        const vec<T, 8> a2 = *(const device vec<T, 8>*)(kb + size_t(krow[2]) * D + 32 * jj);
        const vec<T, 8> a3 = *(const device vec<T, 8>*)(kb + size_t(krow[3]) * D + 32 * jj);
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j]; qa_ct[4 + j] = qb[j]; qa_ct[8 + j] = qa[4 + j]; qa_ct[12 + j] = qb[4 + j];
          kb_ct[j] = a0[j]; kb_ct[4 + j] = a1[j]; kb_ct[8 + j] = a2[j]; kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j]; kb_ct[20 + j] = a1[4 + j]; kb_ct[24 + j] = a2[4 + j]; kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }

      vec<float, 8> s[2];
      UNROLL for (short i = 0; i < 8; ++i) { s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }
      UNROLL for (short f = 0; f < 2; ++f) {
        threadgroup float* mine = xchg[dh] + lane * 8;
        const threadgroup float* peer = xchg[1 - dh] + lane * 8;
        UNROLL for (short i = 0; i < 8; ++i) mine[i] = s[f][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short i = 0; i < 8; ++i) s[f][i] += peer[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      float factor[2];
      UNROLL for (short i = 0; i < 2; ++i) {
        float smax = -INFINITY;
        UNROLL for (short f = 0; f < 2; ++f) {
          const int col_in_blk = (16 * f + fn) & (BS - 1);
          UNROLL for (short j = 0; j < 4; ++j) {
            const float x = (col_in_blk + j) < nvis[f] ? s[f][4 * i + j] * scale2 : -INFINITY;
            s[f][4 * i + j] = x;
            smax = metal::max(smax, x);
          }
        }
        const float mnew = metal::max(max_s[i], row_max(smax));
        const float mref = mnew == -INFINITY ? 0.0f : mnew;
        factor[i] = (max_s[i] == -INFINITY || max_s[i] == mref) ? 1.0f : fast::exp2(max_s[i] - mref);
        max_s[i] = mnew;
        float psum = 0.0f;
        UNROLL for (short f = 0; f < 2; ++f) {
          UNROLL for (short j = 0; j < 4; ++j) {
            const float p = fast::exp2(s[f][4 * i + j] - mref);
            s[f][4 * i + j] = p;
            psum += p;
          }
        }
        sum_s[i] = sum_s[i] * factor[i] + row_sum(psum);
      }

      if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        UNROLL for (short h = 0; h < 2; ++h) {
          UNROLL for (short j = 0; j < 4; ++j) {
            of0[8 * h + j] *= factor[0]; of0[8 * h + 4 + j] *= factor[1];
            if (NO > 1) { of1[8 * h + j] *= factor[0]; of1[8 * h + 4 + j] *= factor[1]; }
            if (NO > 2) { of2[8 * h + j] *= factor[0]; of2[8 * h + 4 + j] *= factor[1]; }
            if (NO > 3) { of3[8 * h + j] *= factor[0]; of3[8 * h + 4 + j] *= factor[1]; }
          }
        }
      }

      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short i = 0; i < 8; ++i) {
          const half hi = half(s[f][i]);
          pa_ct[i] = hi;
          pa_ct[8 + i] = half(s[f][i] - float(hi));
        }
        UNROLL for (short id = 0; id < TDH; id += 2) {
          const vec<T, 8> ra = *(const device vec<T, 8>*)(vb + size_t(krow[2 * f]) * D + 16 * id);
          const vec<T, 8> rb = *(const device vec<T, 8>*)(vb + size_t(krow[2 * f + 1]) * D + 16 * id);
          UNROLL for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j]; vb_ct[4 + j] = rb[j]; vb_ct[8 + j] = ra[4 + j]; vb_ct[12 + j] = rb[4 + j];
            vb_ct[16 + j] = ra[j]; vb_ct[20 + j] = rb[j]; vb_ct[24 + j] = ra[4 + j]; vb_ct[28 + j] = rb[4 + j];
          }
          if (id == 0) pv_op.run(pa_ct, vb_ct, of0);
          else if (id == 2 && NO > 1) pv_op.run(pa_ct, vb_ct, of1);
          else if (id == 4 && NO > 2) pv_op.run(pa_ct, vb_ct, of2);
          else if (NO > 3) pv_op.run(pa_ct, vb_ct, of3);
        }
      }
    }

    UNROLL for (short i = 0; i < 2; ++i) {
      if ((i == 0 && !r0_ok) || (i == 1 && !r1_ok)) continue;
      const float rr = sum_s[i] == 0.0f ? 0.0f : 1.0f / sum_s[i];
      const int oh = i == 0 ? h0 : h1;
      device T* orow = (device T*)out + (size_t(oh) * L + tq) * D + dh * DH + fcol;
      UNROLL for (short jj = 0; jj < NO; ++jj) {
        vec<T, 8> w;
        UNROLL for (short j = 0; j < 4; ++j) {
          float e0, e1;
          if (jj == 0) { e0 = of0[4 * i + j]; e1 = of0[8 + 4 * i + j]; }
          else if (jj == 1) { e0 = of1[4 * i + j]; e1 = of1[8 + 4 * i + j]; }
          else if (jj == 2) { e0 = of2[4 * i + j]; e1 = of2[8 + 4 * i + j]; }
          else { e0 = of3[4 * i + j]; e1 = of3[8 + 4 * i + j]; }
          w[j] = T(e0 * rr);
          w[4 + j] = T(e1 * rr);
        }
        *(device vec<T, 8>*)(orow + 32 * jj) = w;
      }
    }"""

# A stored probe result stands for its key, so the query-head counts probed (each compiles its own GQA) are part of it.
_PROBED_HEADS = (24, 16)
_PROBED_GROUPS = repr(_PROBED_HEADS)
PREFILL_PROBE_KEY = _source_probe_key("qsa_prefill", __file__)
GROUPED_PREFILL_PROBE_KEY = _source_probe_key("qsa_prefill_grouped", __file__)
PREFILL_MIN_ROWS = 64  # fewer rows run faster on the native kernel at long contexts
GROUPED_PREFILL_MAX_KEYS = 12288  # past it, neighbouring rows share too few blocks
GROUPED_PREFILL_MATCHING = 0.85  # its half-precision weights move more outputs by one bf16 step
_PREFILL_BLOCK_SIZES = (4, 8, 16, 32)
_SIMD_PREFILL_BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64)


@functools.cache
def _prefill_kernel():
    return mx.fast.metal_kernel(
        name = "unsloth_qsa_prefill", input_names = ["q", "k", "v", "sel", "query_ends", "params", "scale"],
        output_names = ["out"], header = _PREFILL_HEADER, source = _PREFILL_SOURCE,
    )


def fast_prefill_supported(queries, keys, block_indices, block_size, values = None):
    """Whether `fast_prefill_attention` covers this indexed prefill call."""
    B, H, L, D = queries.shape
    KV = keys.shape[1]
    return (B >= 1 and KV >= 1 and H % KV == 0 and 1 <= H // KV <= 16
            and 64 <= D <= 256 and D % 64 == 0 and block_size in _PREFILL_BLOCK_SIZES
            and block_indices.shape[-1] >= 1 and L >= PREFILL_MIN_ROWS
            and queries.dtype == mx.bfloat16 and keys.dtype == mx.bfloat16
            and (values is None or values.dtype == mx.bfloat16))


def fast_prefill_attention(queries, keys, values, block_indices, query_ends, scale, block_size = 4):
    """Indexed QSA prefill attention on the tensor units, for `fast_prefill_supported` calls."""
    B, H, L, D = queries.shape
    KV = keys.shape[1]
    gqa = H // KV
    return _prefill_kernel()(
        inputs = [queries, keys, values, block_indices.astype(mx.int32),
                  query_ends.astype(mx.int32), mx.array([keys.shape[2], L, KV], dtype = mx.int32),
                  mx.array([scale], dtype = mx.float32)],
        template = [("T", queries.dtype), ("D", D), ("GQA", gqa), ("TOPK", block_indices.shape[-1]),
                    ("BS_LOG2", block_size.bit_length() - 1)],
        grid = (64 * L, KV, B), threadgroup = (64, 1, 1),
        output_shapes = [(B, H, L, D)], output_dtypes = [queries.dtype],
    )[0]


# Indexed prefill attention for four prompt rows at once: neighbouring rows mostly select the same blocks, so eight
# heads of four rows score the union of their blocks as one 32-row product, each row masked to its own.
_GROUPED_PREFILL_ROWS = 4
_GROUPED_LISTS_SOURCE = r"""
    // lists: the union of a group's blocks, ascending, as block << 4 | a bit for each row that takes it.
    const int WORDS = (params[0] + 31) / 32;   // eight blocks of four keys each
    threadgroup atomic_uint marks[MAX_KEYS / 32];
    threadgroup uint totals[8];
    const int t = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup;
    const int group = threadgroup_position_in_grid.x, batch = threadgroup_position_in_grid.y;
    const int L = params[1], CAP = params[3];
    for (int w = t; w < WORDS; w += 256) atomic_store_explicit(marks + w, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < 4; ++r) {
        const int row = group * 4 + r;
        if (row >= L) break;
        const int seen = clamp(query_ends[size_t(batch) * L + row], 0, params[0]), complete = seen >> 2;
        const device int* picks = sel + (size_t(batch) * L + row) * TOPK;
        if (complete > 0) for (int i = t; i < TOPK; i += 256)
            if (uint(picks[i]) < uint(complete))
                atomic_fetch_or_explicit(marks + picks[i] / 8, 1u << (picks[i] % 8 * 4 + r), memory_order_relaxed);
        if (t == 0 && (seen & 3)) atomic_fetch_or_explicit(marks + complete / 8, 1u << (complete % 8 * 4 + r), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint* list = lists + (size_t(batch) * ((L + 3) / 4) + group) * CAP;
    uint base = 0;
    for (int w = 0; w < WORDS; w += 256) {
        const uint word = w + t < WORDS ? atomic_load_explicit(marks + w + t, memory_order_relaxed) : 0u;
        const uint any = (word | word >> 1 | word >> 2 | word >> 3) & 0x11111111u, n = popcount(any);
        const uint sum = simd_sum(n);
        uint at = base + simd_prefix_exclusive_sum(n);
        if (thread_index_in_simdgroup == 0) totals[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 8; ++i) { if (i < sg) at += totals[i]; base += totals[i]; }
        for (int b = 0; b < 8; ++b) {
            const uint rows = word >> (4 * b) & 15u;
            if (rows) list[at++] = uint((w + t) * 8 + b) << 4 | rows;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) counts[size_t(batch) * ((L + 3) / 4) + group] = base;
"""
_GROUPED_PREFILL_SOURCE = r"""
    // Each simdgroup scores 16 tokens of the list and holds 32 output dimensions in cooperative tensors.
    using namespace mpp::tensor_ops;
    constexpr int SG = D / 32, STEP = 16 * SG;
    constexpr auto add = matmul2d_descriptor::mode::multiply_accumulate;
    matmul2d<matmul2d_descriptor(16, 32, 16, false, true, true, add), execution_simdgroup> score;
    matmul2d<matmul2d_descriptor(16, 32, 16, true, false, true, add), execution_simdgroup> blend;
    threadgroup half weights[STEP][32];
    threadgroup float4 shared[SG][8];
    const int sg = simdgroup_index_in_threadgroup;
    const int group = threadgroup_position_in_grid.x, kv = threadgroup_position_in_grid.y, batch = threadgroup_position_in_grid.z;
    const int keys = params[0], L = params[1], KV = params[2], CAP = params[3];
    const short2 at = mlx::steel::BaseNAXFrag::get_coord();
    const size_t cell = size_t(batch) * ((L + 3) / 4) + group;
    const int entries = counts[cell];
    const device uint* list = lists + cell * CAP;
    const device T* kb = k + size_t(batch * KV + kv) * keys * D;
    const device T* vb = v + size_t(batch * KV + kv) * keys * D;
    const device T* queries = q + (size_t(batch * KV + kv) * ((L + 3) / 4) + group) * (32 * D);
    const float to_log2 = scale[0] * 1.44269504089f;
    // Columns x..x+3 of half f are heads of prompt row (x >> 3) + 2 f.
    int ends[2];
    for (int f = 0; f < 2; ++f) {
        const int row = group * 4 + 2 * f + (at.x >> 3);
        ends[f] = row < L ? clamp(query_ends[size_t(batch) * L + row], 0, keys) : 0;
    }
    const auto query_of = [&](int c) { return tensor((device T*)queries + c, extents<int, 16, 32>(), array<int, 2>{1, D}); };
    const auto weight_of = [&](int p) { return tensor(weights[16 * p], extents<int, 32, 16>(), array<int, 2>{1, 32}); };
    auto kf = score.template get_left_input_cooperative_tensor<T, T, float>();
    auto vf = blend.template get_left_input_cooperative_tensor<T, half, float>();
    #define OUT blend.template get_destination_cooperative_tensor<decltype(vf), decltype(weight_of(0)), float>()
    auto o0 = OUT, o1 = OUT;
    #undef OUT
    for (int e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; }
    float4 top[2] = {float4(-INFINITY), float4(-INFINITY)}, total[2] = {float4(0.0f), float4(0.0f)};
    const auto down = [&](float4 x, bool most) __attribute__((always_inline)) {
        for (int b = 2; b < 32; b = b == 4 ? 16 : 2 * b) { const float4 z = simd_shuffle_xor(x, ushort(b)); x = most ? metal::max(x, z) : x + z; }
        return x;
    };
    for (int first = 0; first < entries; first += STEP / 4) {
        uint entry[2];
        int token[2];
        for (int i = 0; i < 2; ++i) {
            const int e = first + sg * 4 + (at.y >> 2) + 2 * i;
            entry[i] = e < entries ? list[e] : 0u;
            token[i] = min(int(entry[i] >> 4) * 4 + (at.y & 3), keys - 1);
        }
        auto s = score.template get_destination_cooperative_tensor<decltype(kf), decltype(query_of(0)), float>();
        for (int e = 0; e < 16; ++e) s[e] = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int c = 0; c < D; c += 16) {
            for (int i = 0; i < 2; ++i) {
                const vec<T, 4> x = *(const device vec<T, 4>*)(kb + size_t(token[i]) * D + c + at.x);
                for (int j = 0; j < 4; ++j) kf[4 * i + j] = x[j];
            }
            auto right = query_of(c);
            score.run(kf, right, s);
        }
        for (int f = 0; f < 2; ++f) {
            const int bit = 2 * f + (at.x >> 3);
            float4 m = float4(-INFINITY);
            for (int i = 0; i < 2; ++i) {
                const bool sees = (entry[i] >> bit & 1u) && int(entry[i] >> 4) * 4 + (at.y & 3) < ends[f];
                float4 x;
                for (int j = 0; j < 4; ++j) { x[j] = sees ? s[8 * f + 4 * i + j] * to_log2 : -INFINITY; s[8 * f + 4 * i + j] = x[j]; }
                m = metal::max(m, x);
            }
            m = down(m, true);
            if (at.y == 0) shared[sg][4 * f + (at.x >> 2)] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 high[2];
        for (int f = 0; f < 2; ++f) {
            high[f] = top[f];
            for (int g = 0; g < SG; ++g) high[f] = metal::max(high[f], shared[g][4 * f + (at.x >> 2)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int f = 0; f < 2; ++f) {
            const float4 ref = select(high[f], float4(0.0f), high[f] == -INFINITY);
            const float4 shrink = select(fast::exp2(top[f] - ref), float4(1.0f), top[f] == ref || top[f] == -INFINITY);
            top[f] = high[f];
            float4 sum = 0.0f;
            for (int i = 0; i < 2; ++i) {
                const half4 w = half4(fast::exp2(float4(s[8 * f + 4 * i], s[8 * f + 4 * i + 1], s[8 * f + 4 * i + 2], s[8 * f + 4 * i + 3]) - ref));
                sum += float4(w);   // of the rounded weights, so rounding only reweights the average
                *(threadgroup half4*)(weights[sg * 16 + at.y + 8 * i] + 16 * f + at.x) = w;
            }
            sum = down(sum, false);
            if (at.y == 0) shared[sg][4 * f + (at.x >> 2)] = sum;
            for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) { o0[8 * f + 4 * i + j] *= shrink[j]; o1[8 * f + 4 * i + j] *= shrink[j]; }
            total[f] *= shrink;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int f = 0; f < 2; ++f) for (int g = 0; g < SG; ++g) total[f] += shared[g][4 * f + (at.x >> 2)];
        _Pragma("clang loop unroll(full)")
        for (int p = 0; p < SG; ++p) {
            auto right = weight_of(p);
            int from[2];
            for (int i = 0; i < 2; ++i) {
                const int e = first + p * 4 + (at.y >> 2) + 2 * i;
                from[i] = min(int((e < entries ? list[e] : 0u) >> 4) * 4 + (at.y & 3), keys - 1);
            }
            for (int d = 0; d < 2; ++d) {
                for (int i = 0; i < 2; ++i) {
                    const vec<T, 4> x = *(const device vec<T, 4>*)(vb + size_t(from[i]) * D + sg * 32 + 16 * d + at.x);
                    for (int j = 0; j < 4; ++j) vf[4 * i + j] = x[j];
                }
                if (d == 0) blend.run(vf, right, o0); else blend.run(vf, right, o1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // o0 and o1 hold dimensions y, y + 8 of their sixteen by query rows 16 f + x..x+3.
    for (int f = 0; f < 2; ++f) {
        const int row = group * 4 + 2 * f + (at.x >> 3);
        if (row >= L) continue;
        const float4 r = select(1.0f / total[f], float4(0.0f), total[f] == 0.0f);
        for (int j = 0; j < 4; ++j) {
            device T* to = answer + (size_t((batch * KV + kv) * 8 + (at.x & 7) + j) * L + row) * D + sg * 32 + at.y;
            for (int i = 0; i < 2; ++i) { to[8 * i] = T(o0[8 * f + 4 * i + j] * r[j]); to[16 + 8 * i] = T(o1[8 * f + 4 * i + j] * r[j]); }
        }
    }
"""


@functools.cache
def _grouped_prefill_kernels():
    return (mx.fast.metal_kernel(
        name = "unsloth_qsa_prefill_lists", input_names = ["sel", "query_ends", "params"], output_names = ["lists", "counts"],
        source = _GROUPED_LISTS_SOURCE), mx.fast.metal_kernel(
        name = "unsloth_qsa_prefill_grouped",
        input_names = ["q", "k", "v", "lists", "counts", "query_ends", "params", "scale"], output_names = ["answer"],
        header = nax._mlx_kernel_header("steel/gemm/nax.h"), source = _GROUPED_PREFILL_SOURCE))


def grouped_prefill_supported(queries, keys, block_indices, block_size, values = None):
    """Whether `grouped_prefill_attention` covers this indexed prefill call and is the faster kernel for it."""
    return (fast_prefill_supported(queries, keys, block_indices, block_size, values) and queries.shape[3] == 256
            and queries.shape[1] == 8 * keys.shape[1] and block_size == 4 and keys.shape[2] <= GROUPED_PREFILL_MAX_KEYS
            and nax._mlx_kernel_header("steel/gemm/nax.h") is not None)


def grouped_prefill_attention(queries, keys, values, block_indices, query_ends, scale, block_size = 4):
    """`fast_prefill_attention` over groups of prompt rows, for `grouped_prefill_supported` calls."""
    B, H, L, D = queries.shape
    KV, N, topk = keys.shape[1], keys.shape[2], block_indices.shape[-1]
    groups, blocks = -(-L // _GROUPED_PREFILL_ROWS), -(-N // block_size)
    cap = min(blocks, _GROUPED_PREFILL_ROWS * (topk + 1))
    ends = query_ends.astype(mx.int32)
    params = mx.array([N, L, KV, cap], dtype = mx.int32)
    lists, counts = _grouped_prefill_kernels()[0](
        inputs = [block_indices.astype(mx.int32), ends, params],
        template = [("TOPK", topk), ("MAX_KEYS", GROUPED_PREFILL_MAX_KEYS)],
        grid = (256 * groups, B, 1), threadgroup = (256, 1, 1),
        output_shapes = [(B, groups, cap), (B, groups)], output_dtypes = [mx.uint32] * 2)
    rows = queries.reshape(B, KV, H // KV, L, D).transpose(0, 1, 3, 2, 4)
    rows = mx.pad(rows, [(0, 0), (0, 0), (0, -L % _GROUPED_PREFILL_ROWS), (0, 0), (0, 0)])
    return _grouped_prefill_kernels()[1](
        inputs = [rows, keys, values, lists, counts, ends, params, mx.array([scale], dtype = mx.float32)],
        template = [("T", queries.dtype), ("D", D)], grid = (D * groups, KV, B), threadgroup = (D, 1, 1),
        output_shapes = [(B, H, L, D)], output_dtypes = [queries.dtype])[0]


# The same prefill on simdgroup matrices, for GPUs without tensor units: MLX's steel flash attention
# (steel/attn/kernels/steel_attention.h and mma.h, Copyright © 2024-25 Apple Inc., MIT) over gathered keys.
# When PAIR (GQA <= 8), simdgroup 0 owns query 2t and simdgroup 1 owns query 2t + 1 over their merged blocks.
_SIMD_PREFILL_SOURCE = """
    constexpr int BK = 64;
    constexpr int BS = 1 << BS_LOG2;
    constexpr int SB = BK / BS;
    constexpr int DC = 32;
    const ushort tid = thread_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short sg = simdgroup_index_in_threadgroup;
    const int tq0 = PAIR ? 2 * int(threadgroup_position_in_grid.x) : int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const int bi = int(threadgroup_position_in_grid.z);
    const int kL = params[0];
    const int L = params[1];
    const int KV = params[2];
    const int tq1 = PAIR ? tq0 + 1 : tq0;
    const bool has1 = PAIR && tq1 < L;
    const float scale2 = scale[0] * 1.44269504089f;
    threadgroup T qs[16 * DC];
    threadgroup T ts[BK * DC];
    threadgroup int rows[BK];
    threadgroup uchar vis[2][BK];
    threadgroup int ublk[SB];
    threadgroup uchar uvis0[SB];
    threadgroup uchar uvis1[SB];
    threadgroup int ucount;

    const short qid = lane >> 2;
    const short fm = (qid & 4) + ((lane >> 1) & 3);
    const short fn = (qid & 2) * 2 + (lane & 1) * 2;
    const short qrow = sg * 8 + fm;

    int qe0 = 0, c0 = 0, nt0 = 0, i0 = TOPK + 1, last0 = -1, b0 = 0x7fffffff, v0 = 0;
    int qe1 = 0, c1 = 0, nt1 = 0, i1 = TOPK + 1, last1 = -1, b1 = 0x7fffffff, v1 = 0;
    const device int* blk0 = sel + (size_t(bi) * L + tq0) * TOPK;
    const device int* blk1 = sel + (size_t(bi) * L + (has1 ? tq1 : tq0)) * TOPK;
    auto pull = [&](const device int* blk, int c, int nt, thread int& idx, thread int& last, thread int& ob, thread int& ov) {
      while (idx < TOPK) {
        const int b = blk[idx++];
        if (uint(b) < uint(c) && b != last) { last = b; ob = b; ov = BS; return; }
      }
      if (idx == TOPK && nt > 0) { idx = TOPK + 1; ob = c; ov = nt; return; }
      ob = 0x7fffffff; ov = 0;
    };
    if (tid == 0) {
      qe0 = query_ends[size_t(bi) * L + tq0]; c0 = qe0 >> BS_LOG2; nt0 = qe0 - (c0 << BS_LOG2); i0 = max(0, TOPK - c0);
      pull(blk0, c0, nt0, i0, last0, b0, v0);
      if (has1) {
        qe1 = query_ends[size_t(bi) * L + tq1]; c1 = qe1 >> BS_LOG2; nt1 = qe1 - (c1 << BS_LOG2); i1 = max(0, TOPK - c1);
        pull(blk1, c1, nt1, i1, last1, b1, v1);
      }
    }

    const int kv_global = bi * KV + kvh;
    const device T* qh0 = (const device T*)q + size_t(kv_global * GQA) * L * D + size_t(tq0) * D;
    const device T* qh1 = (const device T*)q + size_t(kv_global * GQA) * L * D + size_t(has1 ? tq1 : tq0) * D;
    const device T* kh = (const device T*)k + size_t(kv_global) * kL * D;
    const device T* vh = (const device T*)v + size_t(kv_global) * kL * D;

    simdgroup_matrix<float, 8, 8> o[D / 8];
    UNROLL for (short d = 0; d < D / 8; d++) o[d] = simdgroup_matrix<float, 8, 8>(0);
    float m = -INFINITY;
    float l = 0.0f;

    for (;;) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        int cnt = 0;
        for (int u = 0; u < SB; ++u) {
          if (!PAIR) {
            if (v0 == 0) { ublk[u] = -1; uvis0[u] = 0; uvis1[u] = 0; }
            else { ublk[u] = b0; uvis0[u] = uchar(v0); uvis1[u] = uchar(v0); cnt++; pull(blk0, c0, nt0, i0, last0, b0, v0); }
          } else {
            if (v0 == 0 && v1 == 0) { ublk[u] = -1; uvis0[u] = 0; uvis1[u] = 0; }
            else if (b0 < b1) { ublk[u] = b0; uvis0[u] = uchar(v0); uvis1[u] = 0; cnt++; pull(blk0, c0, nt0, i0, last0, b0, v0); }
            else if (b1 < b0) { ublk[u] = b1; uvis0[u] = 0; uvis1[u] = uchar(v1); cnt++; pull(blk1, c1, nt1, i1, last1, b1, v1); }
            else { ublk[u] = b0; uvis0[u] = uchar(v0); uvis1[u] = uchar(v1); cnt++; pull(blk0, c0, nt0, i0, last0, b0, v0); pull(blk1, c1, nt1, i1, last1, b1, v1); }
          }
        }
        ucount = cnt;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ucount == 0) break;
      {
        const int u = tid >> BS_LOG2, j = tid & (BS - 1);
        const int b = ublk[u];
        const int r = b >= 0 ? (b << BS_LOG2) + j : -1;
        rows[tid] = (r >= 0 && r < kL) ? r : -1;
        vis[0][tid] = (r >= 0 && r < kL && j < int(uvis0[u])) ? 1 : 0;
        vis[1][tid] = (r >= 0 && r < kL && j < int(uvis1[u])) ? 1 : 0;
      }

      simdgroup_matrix<float, 8, 8> sc[BK / 8];
      UNROLL for (short j = 0; j < BK / 8; j++) sc[j] = simdgroup_matrix<float, 8, 8>(0);
      for (short c = 0; c < D; c += DC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < BK * DC / 8; i += 64) {
          const int r = i / (DC / 8), cc = (i % (DC / 8)) * 8;
          *(threadgroup vec<T, 8>*)(ts + r * DC + cc) =
              *(const device vec<T, 8>*)(kh + size_t(max(rows[r], 0)) * D + c + cc);
        }
        for (int i = tid; i < 16 * DC / 8; i += 64) {
          const int r = i / (DC / 8), cc = (i % (DC / 8)) * 8;
          vec<T, 8> qv(0);
          if (!PAIR) {
            if (r < GQA) qv = *(const device vec<T, 8>*)(qh0 + size_t(r) * L * D + c + cc);
          } else if (r < 8) {
            if (r < GQA) qv = *(const device vec<T, 8>*)(qh0 + size_t(r) * L * D + c + cc);
          } else if (has1 && (r - 8) < GQA) {
            qv = *(const device vec<T, 8>*)(qh1 + size_t(r - 8) * L * D + c + cc);
          }
          *(threadgroup vec<T, 8>*)(qs + r * DC + cc) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short kk = 0; kk < DC; kk += 8) {
          simdgroup_matrix<float, 8, 8> a;
          a.thread_elements()[0] = float(qs[qrow * DC + kk + fn]);
          a.thread_elements()[1] = float(qs[qrow * DC + kk + fn + 1]);
          UNROLL for (short j = 0; j < BK / 8; j++) {
            simdgroup_matrix<float, 8, 8> b;
            b.thread_elements()[0] = float(ts[(8 * j + fn) * DC + kk + fm]);
            b.thread_elements()[1] = float(ts[(8 * j + fn + 1) * DC + kk + fm]);
            simdgroup_multiply_accumulate(sc[j], a, b, sc[j]);
          }
        }
      }

      const short vsel = PAIR ? sg : 0;
      float smax = -INFINITY;
      UNROLL for (short j = 0; j < BK / 8; j++) {
        UNROLL for (short e = 0; e < 2; e++) {
          const float x = vis[vsel][8 * j + fn + e] ? sc[j].thread_elements()[e] * scale2 : -INFINITY;
          sc[j].thread_elements()[e] = x;
          smax = metal::max(smax, x);
        }
      }
      const float mnew = metal::max(m, row_max(smax));
      const float mref = mnew == -INFINITY ? 0.0f : mnew;
      const float factor = (m == -INFINITY || m == mref) ? 1.0f : fast::exp2(m - mref);
      m = mnew;
      float psum = 0.0f;
      UNROLL for (short j = 0; j < BK / 8; j++) {
        UNROLL for (short e = 0; e < 2; e++) {
          const float p = fast::exp2(sc[j].thread_elements()[e] - mref);
          sc[j].thread_elements()[e] = p;
          psum += p;
        }
      }
      l = l * factor + row_sum(psum);
      if (simd_any(factor != 1.0f)) {
        UNROLL for (short d = 0; d < D / 8; d++) {
          o[d].thread_elements()[0] *= factor;
          o[d].thread_elements()[1] *= factor;
        }
      }

      UNROLL for (short c = 0; c < D; c += DC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < BK * DC / 8; i += 64) {
          const int r = i / (DC / 8), cc = (i % (DC / 8)) * 8;
          *(threadgroup vec<T, 8>*)(ts + r * DC + cc) =
              *(const device vec<T, 8>*)(vh + size_t(max(rows[r], 0)) * D + c + cc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short dd = 0; dd < DC; dd += 8) {
          UNROLL for (short j = 0; j < BK / 8; j++) {
            simdgroup_matrix<float, 8, 8> b;
            b.thread_elements()[0] = float(ts[(8 * j + fm) * DC + dd + fn]);
            b.thread_elements()[1] = float(ts[(8 * j + fm) * DC + dd + fn + 1]);
            simdgroup_multiply_accumulate(o[(c + dd) / 8], sc[j], b, o[(c + dd) / 8]);
          }
        }
      }
    }

    const bool out_ok = PAIR ? (fm < GQA && (sg == 0 || has1)) : (qrow < GQA);
    if (out_ok) {
      const float rr = l == 0.0f ? 0.0f : 1.0f / l;
      const int oh = PAIR ? (kv_global * GQA + fm) : (kv_global * GQA + qrow);
      const int ot = (PAIR && sg == 1) ? tq1 : tq0;
      device T* orow = (device T*)out + (size_t(oh) * L + ot) * D + fn;
      UNROLL for (short d = 0; d < D / 8; d++) {
        vec<T, 2> w;
        w[0] = T(o[d].thread_elements()[0] * rr);
        w[1] = T(o[d].thread_elements()[1] * rr);
        *(device vec<T, 2>*)(orow + 8 * d) = w;
      }
    }"""

_SIMD_PREFILL_HEADER = '\n#define UNROLL _Pragma("clang loop unroll(full)")\n' + _ROW_REDUCE
SIMD_PREFILL_PROBE_KEY = _source_probe_key("qsa_simd_prefill", __file__)


@functools.cache
def _simd_prefill_kernel():
    return mx.fast.metal_kernel(
        name = "unsloth_qsa_simd_prefill", input_names = ["q", "k", "v", "sel", "query_ends", "params", "scale"],
        output_names = ["out"], header = _SIMD_PREFILL_HEADER, source = _SIMD_PREFILL_SOURCE,
    )


def simd_prefill_supported(queries, keys, block_indices, block_size, values = None):
    """Whether `simd_prefill_attention` covers this indexed prefill call."""
    B, H, L, D = queries.shape
    KV = keys.shape[1]
    return (B >= 1 and KV >= 1 and 32 <= D <= 256 and D % 32 == 0 and block_size in _SIMD_PREFILL_BLOCK_SIZES
            and H % KV == 0 and 1 <= H // KV <= 16 and block_indices.shape[-1] >= 1 and L >= PREFILL_MIN_ROWS
            and queries.dtype in (mx.bfloat16, mx.float16) and keys.dtype == queries.dtype
            and (values is None or values.dtype == queries.dtype))


def simd_prefill_attention(queries, keys, values, block_indices, query_ends, scale, block_size = 4):
    """Indexed QSA prefill attention on simdgroup matrices, for `simd_prefill_supported` calls."""
    B, H, L, D = queries.shape
    KV = keys.shape[1]
    gqa = H // KV
    pair = gqa <= 8
    groups = (L + 1) // 2 if pair else L
    return _simd_prefill_kernel()(
        inputs = [queries, keys, values, mx.sort(block_indices.astype(mx.int32), axis = -1),
                  query_ends.astype(mx.int32), mx.array([keys.shape[2], L, KV], dtype = mx.int32),
                  mx.array([scale], dtype = mx.float32)],
        template = [("T", queries.dtype), ("D", D), ("GQA", gqa), ("TOPK", block_indices.shape[-1]),
                    ("PAIR", pair), ("BS_LOG2", block_size.bit_length() - 1)],
        grid = (64 * groups, KV, B), threadgroup = (64, 1, 1),
        output_shapes = [(B, H, L, D)], output_dtypes = [queries.dtype],
    )[0]


# One simdgroup per (SPLIT_BLOCKS picks, row, KV head), fp32 online softmax; splits merge in order.
_SPLIT_SOURCE = """
    constexpr int D = D_SIZE;
    constexpr int BK = 32;
    const ushort lane = thread_index_in_simdgroup;
    const int split = threadgroup_position_in_grid.x;
    const int r = threadgroup_position_in_grid.y;
    const int kvh = threadgroup_position_in_grid.z;
    const int L = queries_shape[2];
    const int H = queries_shape[1];
    const int past = tree_past[0];
    const int kL = keys_shape[2];
    const float scale2 = scale[0] * 1.44269504089f;
    threadgroup T qs[8 * DC];
    threadgroup T ts[BK * DC];
    threadgroup int rows[BK];

    // MLX's 8x8 fragment layout (steel/attn/mma.h): this lane holds row fm, columns fn and fn + 1.
    const short qid = lane >> 2;
    const short fm = (qid & 4) + ((lane >> 1) & 3);
    const short fn = (qid & 2) * 2 + (lane & 1) * 2;

    const int qe = query_ends[r];
    const int complete = qe >> 2;
    const int ntail = qe - (complete << 2);
    auto blk = sel + size_t(r) * TOPK;
    const int A = tree_rows_shape[1];
    auto path = tree_rows + size_t(r) * A;
    const int u0 = split * SPLIT_BLOCKS;
    const int NK = 4 * (min(u0 + SPLIT_BLOCKS, TOPK + 1) - u0);   // the picks, then the partial tail as one more block
    const device T* qh = queries + (size_t(kvh * GQA) * L + r) * D;
    const device T* kh = keys + kvh * keys_strides[1];
    const device T* vh = values + kvh * values_strides[1];
    const int ks = keys_strides[2], kd = keys_strides[3], vs = values_strides[2], vd = values_strides[3];
    // Vector loads need every row aligned, which a sliced view's offset or row stride can break.
    const bool qvec = (reinterpret_cast<ulong>(qh) & (alignof(vec<T, 8>) - 1)) == 0;
    const bool kvec = kd == 1 && ks % 8 == 0 && (reinterpret_cast<ulong>(kh) & (alignof(vec<T, 8>) - 1)) == 0;
    const bool vvec = vd == 1 && vs % 8 == 0 && (reinterpret_cast<ulong>(vh) & (alignof(vec<T, 8>) - 1)) == 0;

    simdgroup_matrix<float, 8, 8> o[D / 8];
    UNROLL for (short d = 0; d < D / 8; d++) o[d] = simdgroup_matrix<float, 8, 8>(0);
    float m = -INFINITY;
    float l = 0.0f;

    for (int t0 = 0; t0 < NK; t0 += BK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        const int slot = t0 + lane, u = u0 + (slot >> 2), j = slot & 3;
        int pos = -1;
        if (slot < NK) {
          if (u < TOPK) {
            const int b = blk[u];
            if (b >= 0 && b < complete) pos = 4 * b + j;
          } else if (j < ntail) {
            pos = 4 * complete + j;
          }
        }
        if (pos >= past) pos = pos - past < A ? past + path[pos - past] : -1;
        rows[lane] = pos < kL ? pos : -1;
      }

      simdgroup_matrix<float, 8, 8> sc[BK / 8];
      UNROLL for (short j = 0; j < BK / 8; j++) sc[j] = simdgroup_matrix<float, 8, 8>(0);
      for (short c = 0; c < D; c += DC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int i = lane; i < BK * DC / 8; i += 32) {
          const int rr = i / (DC / 8), cc = (i % (DC / 8)) * 8;
          const device T* src = kh + size_t(max(rows[rr], 0)) * ks + size_t(c + cc) * kd;
          vec<T, 8> x;
          if (kvec) {
            x = *(const device vec<T, 8>*)src;
          } else {
            UNROLL for (short e = 0; e < 8; e++) x[e] = src[e * kd];
          }
          *(threadgroup vec<T, 8>*)(ts + rr * DC + cc) = x;
        }
        UNROLL for (int i = lane; i < DC; i += 32) {
          const int rr = i / (DC / 8), cc = (i % (DC / 8)) * 8;
          vec<T, 8> x(0);
          if (rr < GQA) {
            const device T* src = qh + size_t(rr) * L * D + c + cc;
            if (qvec) {
              x = *(const device vec<T, 8>*)src;
            } else {
              UNROLL for (short e = 0; e < 8; e++) x[e] = src[e];
            }
          }
          *(threadgroup vec<T, 8>*)(qs + rr * DC + cc) = x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short kk = 0; kk < DC; kk += 8) {
          simdgroup_matrix<float, 8, 8> a;
          a.thread_elements()[0] = float(qs[fm * DC + kk + fn]);
          a.thread_elements()[1] = float(qs[fm * DC + kk + fn + 1]);
          UNROLL for (short j = 0; j < BK / 8; j++) {
            simdgroup_matrix<float, 8, 8> b;  // b[r][n] = K[key 8j + n][dim kk + r]
            b.thread_elements()[0] = float(ts[(8 * j + fn) * DC + kk + fm]);
            b.thread_elements()[1] = float(ts[(8 * j + fn + 1) * DC + kk + fm]);
            simdgroup_multiply_accumulate(sc[j], a, b, sc[j]);
          }
        }
      }

      float smax = -INFINITY;
      UNROLL for (short j = 0; j < BK / 8; j++) {
        UNROLL for (short e = 0; e < 2; e++) {
          const float x = rows[8 * j + fn + e] >= 0 ? sc[j].thread_elements()[e] * scale2 : -INFINITY;
          sc[j].thread_elements()[e] = x;
          smax = metal::max(smax, x);
        }
      }
      const float mnew = metal::max(m, row_max(smax));
      const float mref = mnew == -INFINITY ? 0.0f : mnew;
      const float factor = fast::exp2(m - mref);
      m = mnew;
      float psum = 0.0f;
      UNROLL for (short j = 0; j < BK / 8; j++) {
        UNROLL for (short e = 0; e < 2; e++) {
          const float p = fast::exp2(sc[j].thread_elements()[e] - mref);
          sc[j].thread_elements()[e] = p;
          psum += p;
        }
      }
      l = l * factor + row_sum(psum);
      UNROLL for (short d = 0; d < D / 8; d++) {
        o[d].thread_elements()[0] *= factor;
        o[d].thread_elements()[1] *= factor;
      }

      UNROLL for (short c = 0; c < D; c += DC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int i = lane; i < BK * DC / 8; i += 32) {
          const int rr = i / (DC / 8), cc = (i % (DC / 8)) * 8;
          const device T* src = vh + size_t(max(rows[rr], 0)) * vs + size_t(c + cc) * vd;
          vec<T, 8> x;
          if (vvec) {
            x = *(const device vec<T, 8>*)src;
          } else {
            UNROLL for (short e = 0; e < 8; e++) x[e] = src[e * vd];
          }
          *(threadgroup vec<T, 8>*)(ts + rr * DC + cc) = x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (short dd = 0; dd < DC; dd += 8) {
          UNROLL for (short j = 0; j < BK / 8; j++) {
            simdgroup_matrix<float, 8, 8> b;  // b[r][n] = V[key 8j + r][dim dd + n]
            b.thread_elements()[0] = float(ts[(8 * j + fm) * DC + dd + fn]);
            b.thread_elements()[1] = float(ts[(8 * j + fm) * DC + dd + fn + 1]);
            simdgroup_multiply_accumulate(o[(c + dd) / 8], sc[j], b, o[(c + dd) / 8]);
          }
        }
      }
    }

    if (fm < GQA) {
      const size_t at = (size_t(split) * L + r) * H + kvh * GQA + fm;
      device float* orow = part_o + at * D + fn;
      UNROLL for (short d = 0; d < D / 8; d++) {
        orow[8 * d] = o[d].thread_elements()[0];
        orow[8 * d + 1] = o[d].thread_elements()[1];
      }
      if (fn == 0) {
        part_m[at] = m;
        part_l[at] = l;
      }
    }"""

_SPLIT_MERGE_SOURCE = """
    const int d = thread_position_in_threadgroup.x;
    const int at = threadgroup_position_in_grid.y;   // row * heads + head
    const int L = part_m_shape[1], H = part_m_shape[2];
    const int stride = L * H;
    float M = -INFINITY;
    for (int s = 0; s < SPLITS; s++) M = metal::max(M, part_m[s * stride + at]);
    const float mref = M == -INFINITY ? 0.0f : M;
    float den = 0.0f, num = 0.0f;
    for (int s = 0; s < SPLITS; s++) {
      const float w = fast::exp2(part_m[s * stride + at] - mref);
      den += part_l[s * stride + at] * w;
      num += part_o[size_t(s * stride + at) * D_SIZE + d] * w;
    }
    const int r = at / H, head = at - r * H;
    out[(size_t(head) * L + r) * D_SIZE + d] = static_cast<T>(den == 0.0f ? 0.0f : num / den);"""

# Each value times MLX's sigmoid of its gate, which sits after it in `gate`.
_SPLIT_MERGE_GATED_SOURCE = _SPLIT_MERGE_SOURCE.replace("out[(size_t(head) * L + r) * D_SIZE + d] =", """const size_t row = size_t(at) * D_SIZE;
    const T g = gate[2 * row + D_SIZE + d];
    const auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
    out[row + d] = static_cast<T>(g < 0 ? y : 1 - y) *""")

SPLIT_BLOCKS = 16  # enough simdgroups to hide latency at 3 to 8 rows, few enough partials to merge


@functools.cache
def _split_kernels():
    if not mx.metal.is_available():
        return None
    return (mx.fast.metal_kernel(
                name = "unsloth_qsa_split", input_names = ["queries", "keys", "values", "sel", "query_ends", "tree_rows",
                                                          "tree_past", "scale"],
                output_names = ["part_o", "part_m", "part_l"], header = _SIMD_PREFILL_HEADER, source = _SPLIT_SOURCE,
                ensure_row_contiguous = False),
            mx.fast.metal_kernel(
                name = "unsloth_qsa_split_merge", input_names = ["part_o", "part_m", "part_l"], output_names = ["out"],
                source = _SPLIT_MERGE_SOURCE),
            mx.fast.metal_kernel(
                name = "unsloth_qsa_split_merge_gated", input_names = ["part_o", "part_m", "part_l", "gate"], output_names = ["out"],
                source = _SPLIT_MERGE_GATED_SOURCE))


def split_attention_supported(queries, keys, values, block_size):
    """Whether `split_attention` covers this indexed QSA call."""
    B, H, L, D = queries.shape
    KV = keys.shape[1]
    return (B == 1 and block_size == 4 and D % 32 == 0 and D <= 256 and H % KV == 0 and H // KV <= 8
            and values.shape[1] == KV and keys.shape[-1] == values.shape[-1] == D
            and queries.dtype in (mx.bfloat16, mx.float16) and keys.dtype == values.dtype == queries.dtype)


_NAX_SPLIT_SOURCE = r"""
    constexpr int DH = D / 2;
    constexpr int NO = DH / 32;
    constexpr int BS = 4;
    constexpr int STEP_BLOCKS = 8;
    const ushort dh = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const short fcol = 2 * fn;

    const int L = queries_shape[2];
    const int H = queries_shape[1];
    const int g = int(threadgroup_position_in_grid.x);
    const int kvh = g % KV_HEADS;
    const int rem = g / KV_HEADS;
    const int r = rem % L;
    const int split = rem / L;
    const int past = tree_past[0];
    const int kL = keys_shape[2];
    const float scale2 = scale[0] * 1.44269504089f;

    const int qe = query_ends[r];
    const int complete = qe >> 2;
    const int ntail = qe - (complete << 2);
    const int nsel = complete > 0 ? TOPK : 0;
    const int U_total = nsel + (ntail > 0 ? 1 : 0);
    const int u0_split = split * SPLIT_BLOCKS;
    const int u1_split = (split == SPLITS - 1) ? U_total : min(u0_split + SPLIT_BLOCKS, U_total);
    const int nsteps = u1_split > u0_split ? (u1_split - u0_split + STEP_BLOCKS - 1) / STEP_BLOCKS : 0;

    const bool r_ok = fm < GQA;
    const int h = kvh * GQA + (r_ok ? fm : 0);
    const device T* qp = (const device T*)queries + (size_t(h) * L + r) * D + dh * DH + fcol;
    const int ks = keys_strides[2], kd = keys_strides[3];
    const int vs = values_strides[2], vd = values_strides[3];
    const device T* kb = (const device T*)keys + size_t(kvh) * keys_strides[1] + (dh * DH + fcol) * kd;
    const device T* vb = (const device T*)values + size_t(kvh) * values_strides[1] + (dh * DH + fcol) * vd;
    const bool qvec = (reinterpret_cast<ulong>(qp) & (alignof(vec<T, 8>) - 1)) == 0;
    const bool kvec = kd == 1 && ks % 8 == 0 && (reinterpret_cast<ulong>(kb) & (alignof(vec<T, 8>) - 1)) == 0;
    const bool vvec = vd == 1 && vs % 8 == 0 && (reinterpret_cast<ulong>(vb) & (alignof(vec<T, 8>) - 1)) == 0;
    auto blk = sel + size_t(r) * TOPK;
    const int A = tree_rows_shape[1];
    auto path = tree_rows + size_t(r) * A;

    threadgroup float xchg[2][32 * 8];

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, T, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, T, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
    // Registers held between products bound this kernel, so a lane keeps only its 8 sums a column block, and each step
    // looks its own blocks up and reads the queries again.
    float sums[NO][8];
    UNROLL for (short jj = 0; jj < NO; ++jj) UNROLL for (short i = 0; i < 8; ++i) sums[jj][i] = 0.0f;
    float max_s = -INFINITY;
    float sum_s = 0.0f;

    auto load_vec8 = [](const device T* ptr, int stride_d, bool aligned) -> vec<T, 8> {
      if (aligned) return *(const device vec<T, 8>*)ptr;
      vec<T, 8> out;
      UNROLL for (short e = 0; e < 8; ++e) out[e] = ptr[e * stride_d];
      return out;
    };

    int nrow_b[4];
    int nrow_n[4];
    int ncol_b[2];
    int ncol_n[2];
    auto fetch = [&](int u0) {
      UNROLL for (short rr = 0; rr < 4; ++rr) {
        const int u = u0 + ((16 * (rr >> 1) + fm + 8 * (rr & 1)) >> 2);
        if (u < u1_split) {
          if (u < nsel) {
            const int b = blk[u];
            const bool valid = uint(b) < uint(complete);
            nrow_b[rr] = valid ? b : 0;
            nrow_n[rr] = valid ? BS : 0;
          } else {
            nrow_b[rr] = complete;
            nrow_n[rr] = ntail;
          }
        } else {
          nrow_b[rr] = 0;
          nrow_n[rr] = 0;
        }
      }
      UNROLL for (short f = 0; f < 2; ++f) {
        const int u = u0 + ((16 * f + fn) >> 2);
        if (u < u1_split) {
          if (u < nsel) {
            const int b = blk[u];
            const bool valid = uint(b) < uint(complete);
            ncol_b[f] = valid ? b : 0;
            ncol_n[f] = valid ? BS : 0;
          } else {
            ncol_b[f] = complete;
            ncol_n[f] = ntail;
          }
        } else {
          ncol_b[f] = 0;
          ncol_n[f] = 0;
        }
      }
    };
    const int tail_lim = min(past, kL);

    for (int step = 0; step < nsteps; ++step) {
      fetch(u0_split + step * STEP_BLOCKS);
      uint krow[4];
      bool rvalid[4];
      UNROLL for (short rr = 0; rr < 4; ++rr) {
        const int k_in_blk = (16 * (rr >> 1) + fm + 8 * (rr & 1)) & 3;
        int pos = nrow_b[rr] * BS + k_in_blk;
        if (pos >= past) pos = (pos - past < A) ? past + path[pos - past] : kL;
        rvalid[rr] = k_in_blk < nrow_n[rr] && pos >= 0 && pos < kL;
        krow[rr] = rvalid[rr] ? uint(pos) : 0u;
      }
      uint col_mask[2];
      UNROLL for (short f = 0; f < 2; ++f) {
        const int n = ncol_n[f];
        const long base = long(ncol_b[f]) * BS;
        if (n <= 0) {
          col_mask[f] = 0u;
        } else if (base >= 0 && base + n <= tail_lim) {
          col_mask[f] = (1u << uint(n)) - 1u;
        } else {
          uint m = 0u;
          UNROLL for (short j = 0; j < 4; ++j) {
            if (j < n) {
              long pos = base + j;
              if (pos >= past) pos = (pos - past < A) ? long(past) + path[pos - past] : long(kL);
              if (pos >= 0 && pos < kL) m |= (1u << uint(j));
            }
          }
          col_mask[f] = m;
        }
      }
      if (!simd_any((col_mask[0] | col_mask[1]) != 0u)) continue;

      auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
      UNROLL for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
      UNROLL for (short jj = 0; jj < NO; ++jj) {
        const vec<T, 8> qa = r_ok ? load_vec8(qp + 32 * jj, 1, qvec) : vec<T, 8>(0);
        const vec<T, 8> a0 = load_vec8(kb + size_t(krow[0]) * ks + 32 * jj * kd, kd, kvec);
        const vec<T, 8> a1 = load_vec8(kb + size_t(krow[1]) * ks + 32 * jj * kd, kd, kvec);
        const vec<T, 8> a2 = load_vec8(kb + size_t(krow[2]) * ks + 32 * jj * kd, kd, kvec);
        const vec<T, 8> a3 = load_vec8(kb + size_t(krow[3]) * ks + 32 * jj * kd, kd, kvec);
        UNROLL for (short j = 0; j < 4; ++j) {
          qa_ct[j] = qa[j]; qa_ct[4 + j] = T(0); qa_ct[8 + j] = qa[4 + j]; qa_ct[12 + j] = T(0);
          kb_ct[j] = a0[j]; kb_ct[4 + j] = a1[j]; kb_ct[8 + j] = a2[j]; kb_ct[12 + j] = a3[j];
          kb_ct[16 + j] = a0[4 + j]; kb_ct[20 + j] = a1[4 + j]; kb_ct[24 + j] = a2[4 + j]; kb_ct[28 + j] = a3[4 + j];
        }
        qk_op.run(qa_ct, kb_ct, s_ct);
      }

      threadgroup float* mine = xchg[dh] + lane * 8;
      const threadgroup float* peer = xchg[1 - dh] + lane * 8;
      UNROLL for (short i = 0; i < 4; ++i) { mine[i] = s_ct[i]; mine[4 + i] = s_ct[8 + i]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float s[2][4];
      UNROLL for (short i = 0; i < 4; ++i) { s[0][i] = s_ct[i] + peer[i]; s[1][i] = s_ct[8 + i] + peer[4 + i]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float smax = -INFINITY;
      UNROLL for (short f = 0; f < 2; ++f) {
        const uint m = col_mask[f];
        UNROLL for (short j = 0; j < 4; ++j) {
          const float x = ((m >> uint(j)) & 1u) ? s[f][j] * scale2 : -INFINITY;
          s[f][j] = x;
          smax = metal::max(smax, x);
        }
      }
      const float mnew = metal::max(max_s, row_max(smax));
      const float mref = mnew == -INFINITY ? 0.0f : mnew;
      const float factor = (max_s == -INFINITY || max_s == mref) ? 1.0f : fast::exp2(max_s - mref);
      max_s = mnew;
      float psum = 0.0f;
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const float p = fast::exp2(s[f][j] - mref);
          s[f][j] = p;
          psum += p;
        }
      }
      sum_s = sum_s * factor + row_sum(psum);

      // The rounded weights fill the product's rows 0 to 7, what the rounding left its rows 8 to 15.
      half w[2][8];
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short i = 0; i < 4; ++i) {
          w[f][i] = half(s[f][i]);
          w[f][4 + i] = half(s[f][i] - float(w[f][i]));
        }
      }
      UNROLL for (short jj = 0; jj < NO; ++jj) {
        auto o_ct = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
        UNROLL for (short i = 0; i < 4; ++i) {
          o_ct[i] = sums[jj][i] * factor; o_ct[4 + i] = 0.0f; o_ct[8 + i] = sums[jj][4 + i] * factor; o_ct[12 + i] = 0.0f;
        }
        const vec<T, 8> va0 = rvalid[0] ? load_vec8(vb + size_t(krow[0]) * vs + 32 * jj * vd, vd, vvec) : vec<T, 8>(0);
        const vec<T, 8> va1 = rvalid[1] ? load_vec8(vb + size_t(krow[1]) * vs + 32 * jj * vd, vd, vvec) : vec<T, 8>(0);
        const vec<T, 8> va2 = rvalid[2] ? load_vec8(vb + size_t(krow[2]) * vs + 32 * jj * vd, vd, vvec) : vec<T, 8>(0);
        const vec<T, 8> va3 = rvalid[3] ? load_vec8(vb + size_t(krow[3]) * vs + 32 * jj * vd, vd, vvec) : vec<T, 8>(0);
        UNROLL for (short j = 0; j < 4; ++j) {
          pa_ct[j] = w[0][j]; pa_ct[4 + j] = w[0][4 + j]; pa_ct[8 + j] = w[1][j]; pa_ct[12 + j] = w[1][4 + j];
          vb_ct[j] = va0[j]; vb_ct[4 + j] = va1[j]; vb_ct[8 + j] = va0[4 + j]; vb_ct[12 + j] = va1[4 + j];
          vb_ct[16 + j] = va2[j]; vb_ct[20 + j] = va3[j]; vb_ct[24 + j] = va2[4 + j]; vb_ct[28 + j] = va3[4 + j];
        }
        pv_op.run(pa_ct, vb_ct, o_ct);
        UNROLL for (short i = 0; i < 4; ++i) { sums[jj][i] = o_ct[i] + o_ct[4 + i]; sums[jj][4 + i] = o_ct[8 + i] + o_ct[12 + i]; }
      }
    }

    if (r_ok) {
      const size_t at = (size_t(split) * L + r) * H + h;
      device float* orow = part_o + at * D + dh * DH + fcol;
      UNROLL for (short jj = 0; jj < NO; ++jj) {
        UNROLL for (short j = 0; j < 4; ++j) {
          const float e0 = sums[jj][j], e1 = sums[jj][4 + j];
          orow[32 * jj + j] = e0;
          orow[32 * jj + 4 + j] = e1;
        }
      }
      if (dh == 0 && fn == 0) {
        part_m[at] = max_s;
        part_l[at] = sum_s;
      }
    }
"""


@functools.cache
def _nax_split_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name = "unsloth_qsa_nax_split",
        input_names = ["queries", "keys", "values", "sel", "query_ends", "tree_rows", "tree_past", "scale"],
        output_names = ["part_o", "part_m", "part_l"],
        header = _PREFILL_HEADER,
        source = _NAX_SPLIT_SOURCE,
        ensure_row_contiguous = False,
    )


def _split_attention_uses_nax(head_dim, dtype, *, nax_ok = None):
    from . import nax
    if head_dim not in (64, 128, 256) or dtype != mx.bfloat16:
        return False
    return nax.nax_available() if nax_ok is None else (bool(nax_ok) and nax._nax_gpu() and nax._stock_nax_kernels())


def split_attention(queries, keys, values, block_indices, query_ends, scale, rows = None, past = None, ascending = False, *, use_nax = None, gate = None):
    """With `rows` and `past`, key position p >= past reads past + rows[row, p - past]; `ascending`: sorted picks.
    With `gate` ([1, L, 2 * H * D] from the query projection), returns the gated rows as [1, L, H * D]."""
    _, H, L, D = queries.shape
    topk, kv = block_indices.shape[-1], keys.shape[1]
    if rows is None:
        rows, past = mx.zeros((L, L), mx.int32), mx.array([keys.shape[2]], mx.int32)
    sel = mx.contiguous(block_indices.astype(mx.int32) if ascending else mx.sort(block_indices.astype(mx.int32), axis = -1))
    qends = mx.contiguous(query_ends.astype(mx.int32))
    trows = mx.contiguous(rows.astype(mx.int32))
    scale_arr = mx.array([scale], dtype = mx.float32)
    first, merge, gated = _split_kernels()
    if _split_attention_uses_nax(D, queries.dtype, nax_ok = use_nax) and (nax_k := _nax_split_kernel()) is not None:
        split_blocks = 32
        splits = max(1, (topk + split_blocks - 1) // split_blocks)
        o, m, l = nax_k(
            inputs = [mx.contiguous(queries), keys, values, sel, qends, trows, past, scale_arr],
            template = [("T", queries.dtype), ("D", D), ("GQA", H // kv), ("TOPK", topk),
                        ("SPLIT_BLOCKS", split_blocks), ("SPLITS", splits), ("KV_HEADS", kv)],
            grid = (64 * splits * L * kv, 1, 1), threadgroup = (64, 1, 1),
            output_shapes = [(splits, L, H, D), (splits, L, H), (splits, L, H)], output_dtypes = [mx.float32] * 3)
    else:
        splits = -(-(topk + 1) // SPLIT_BLOCKS)
        # Wider staging halves the barriers but costs occupancy on short blocks.
        dc = 64 if L >= 8 and D % 64 == 0 else 32
        o, m, l = first(
            inputs = [mx.contiguous(queries), keys, values, sel, qends, trows, past, scale_arr],
            template = [("T", queries.dtype), ("D_SIZE", D), ("GQA", H // kv), ("TOPK", topk), ("SPLIT_BLOCKS", SPLIT_BLOCKS), ("DC", dc)],
            grid = (32 * splits, L, kv), threadgroup = (32, 1, 1),
            output_shapes = [(splits, L, H, D), (splits, L, H), (splits, L, H)], output_dtypes = [mx.float32] * 3)
    kernel, extra, shape = (merge, [], queries.shape) if gate is None else (gated, [gate], (1, L, H * D))
    return kernel(inputs = [o, m, l, *extra], template = [("T", queries.dtype), ("D_SIZE", D), ("SPLITS", splits)], grid = (D, L * H, 1),
                  threadgroup = (D, 1, 1), output_shapes = [shape], output_dtypes = [queries.dtype])[0]


# One threadgroup per (8 rows, prefix split, KV head); padded rows keep a fragment's lanes on distinct banks.
_TREE_SPLIT_SOURCE = """
    constexpr int D = D_SIZE;
    constexpr int BK = 16;
    constexpr int KS = D + 8;
    const ushort lane = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int r = threadgroup_position_in_grid.y * threads_per_threadgroup.y + sg;
    const int nthreads = threads_per_threadgroup.y * 32;
    const int KV = keys_shape[1];
    const int kvh = threadgroup_position_in_grid.z % KV;
    const int split = threadgroup_position_in_grid.z / KV;
    const int L = queries_shape[2], H = queries_shape[1];
    const int P = keys_shape[2] - L;
    const float scale2 = scale[0] * 1.44269504089f;
    threadgroup T kt[BK * KS];
    threadgroup T vt[BK * KS];
    const short qid = lane >> 2;
    const short fm = (qid & 4) + ((lane >> 1) & 3);
    const short fn = (qid & 2) * 2 + (lane & 1) * 2;
    const bool live = r < L;

    T qa[D / 8][2];
    {
        const device T* qp = queries + (kvh * GQA + min(int(fm), GQA - 1)) * queries_strides[1] + min(r, L - 1) * queries_strides[2];
        UNROLL for (short d = 0; d < D / 8; d++) {
            qa[d][0] = fm < GQA ? qp[(8 * d + fn) * queries_strides[3]] : T(0);
            qa[d][1] = fm < GQA ? qp[(8 * d + fn + 1) * queries_strides[3]] : T(0);
        }
    }
    simdgroup_matrix<float, 8, 8> o[D / 8];
    UNROLL for (short d = 0; d < D / 8; d++) o[d] = simdgroup_matrix<float, 8, 8>(0);
    float m = -INFINITY, l = 0.0f;
    const device T* kh = keys + kvh * keys_strides[1];
    const device T* vh = values + kvh * values_strides[1];
    const int ks = keys_strides[2], kd = keys_strides[3], vs = values_strides[2], vd = values_strides[3];
    // Vector loads need every row aligned, which a sliced view's offset or row stride can break.
    const bool kvec = kd == 1 && ks % 8 == 0 && (reinterpret_cast<ulong>(kh) & (alignof(vec<T, 8>) - 1)) == 0;
    const bool vvec = vd == 1 && vs % 8 == 0 && (reinterpret_cast<ulong>(vh) & (alignof(vec<T, 8>) - 1)) == 0;
    const int k0 = split * SPLIT_KEYS, k1 = min(k0 + SPLIT_KEYS, P);
    for (int t0 = k0; t0 < k1; t0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = (sg * 32 + lane) * 8; e < BK * D; e += nthreads * 8) {
            const int t = e / D, c = e % D;
            const size_t key = min(t0 + t, P - 1);
            vec<T, 8> x, y;
            if (kvec) {
                x = *(const device vec<T, 8>*)(kh + key * ks + c);
            } else {
                UNROLL for (short i = 0; i < 8; i++) x[i] = kh[key * ks + (c + i) * kd];
            }
            if (vvec) {
                y = *(const device vec<T, 8>*)(vh + key * vs + c);
            } else {
                UNROLL for (short i = 0; i < 8; i++) y[i] = vh[key * vs + (c + i) * vd];
            }
            *(threadgroup vec<T, 8>*)(kt + t * KS + c) = x;
            *(threadgroup vec<T, 8>*)(vt + t * KS + c) = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!live) continue;
        simdgroup_matrix<float, 8, 8> sc[BK / 8];
        UNROLL for (short j = 0; j < BK / 8; j++) sc[j] = simdgroup_matrix<float, 8, 8>(0);
        UNROLL for (short d = 0; d < D / 8; d++) {
            simdgroup_matrix<float, 8, 8> a;
            a.thread_elements()[0] = float(qa[d][0]);
            a.thread_elements()[1] = float(qa[d][1]);
            UNROLL for (short j = 0; j < BK / 8; j++) {
                simdgroup_matrix<float, 8, 8> b;  // b[r][n] = K[key 8j + n][dim 8d + r]
                b.thread_elements()[0] = float(kt[(8 * j + fn) * KS + 8 * d + fm]);
                b.thread_elements()[1] = float(kt[(8 * j + fn + 1) * KS + 8 * d + fm]);
                simdgroup_multiply_accumulate(sc[j], a, b, sc[j]);
            }
        }
        float smax = -INFINITY;
        UNROLL for (short j = 0; j < BK / 8; j++) {
            UNROLL for (short e = 0; e < 2; e++) {
                const float x = t0 + 8 * j + fn + e < k1 ? sc[j].thread_elements()[e] * scale2 : -INFINITY;
                sc[j].thread_elements()[e] = x;
                smax = metal::max(smax, x);
            }
        }
        const float mnew = metal::max(m, row_max(smax));
        const float factor = fast::exp2(m - mnew);
        m = mnew;
        float psum = 0.0f;
        UNROLL for (short j = 0; j < BK / 8; j++) {
            UNROLL for (short e = 0; e < 2; e++) {
                const float p = fast::exp2(sc[j].thread_elements()[e] - mnew);
                sc[j].thread_elements()[e] = p;
                psum += p;
            }
        }
        l = l * factor + row_sum(psum);
        UNROLL for (short d = 0; d < D / 8; d++) {
            o[d].thread_elements()[0] *= factor;
            o[d].thread_elements()[1] *= factor;
            UNROLL for (short j = 0; j < BK / 8; j++) {
                simdgroup_matrix<float, 8, 8> b;  // b[r][n] = V[key 8j + r][dim 8d + n]
                b.thread_elements()[0] = float(vt[(8 * j + fm) * KS + 8 * d + fn]);
                b.thread_elements()[1] = float(vt[(8 * j + fm) * KS + 8 * d + fn + 1]);
                simdgroup_multiply_accumulate(o[d], sc[j], b, o[d]);
            }
        }
    }
    if (live && fm < GQA) {
        const size_t at = (size_t(split) * L + r) * H + kvh * GQA + fm;
        device float* orow = part_o + at * D + fn;
        UNROLL for (short d = 0; d < D / 8; d++) {
            orow[8 * d] = o[d].thread_elements()[0];
            orow[8 * d + 1] = o[d].thread_elements()[1];
        }
        if (fn == 0) {
            part_m[at] = m;
            part_l[at] = l;
        }
    }"""

# One threadgroup per (row, head), one thread per dim: the row's path keys, then prefix splits in order.
_TREE_MERGE_SOURCE = """
    const int d = thread_position_in_threadgroup.x;
    const int at = threadgroup_position_in_grid.y;   // row * H + head
    const int splits = part_m_shape[0], L = part_m_shape[1], H = part_m_shape[2];
    const int r = at / H, head = at - r * H, A = path_shape[1];
    const int P = keys_shape[2] - L, n = depth[r] + 1;
    const float scale2 = scale[0] * 1.44269504089f;
    const int sg = d / 32, lane = d % 32;
    threadgroup float dots[TAIL][D_SIZE / 32];
    const device T* kh = keys + head / (H / keys_shape[1]) * keys_strides[1];
    const device T* vh = values + head / (H / keys_shape[1]) * values_strides[1];
    const float qd = float(queries[head * queries_strides[1] + r * queries_strides[2] + d * queries_strides[3]]);
    float vt[TAIL];
    for (int t = 0; t < TAIL; t++) {
        const size_t key = P + path[r * A + min(t, n - 1)];
        const float x = t < n ? qd * float(kh[key * keys_strides[2] + d * keys_strides[3]]) : 0.0f;
        vt[t] = t < n ? float(vh[key * values_strides[2] + d * values_strides[3]]) : 0.0f;
        const float s = simd_sum(x);
        if (lane == 0) dots[t][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY, sc[TAIL];
    for (int t = 0; t < TAIL; t++) {
        float s = 0.0f;
        for (int g = 0; g < D_SIZE / 32; g++) s += dots[t][g];
        sc[t] = t < n ? s * scale2 : -INFINITY;
        M = metal::max(M, sc[t]);
    }
    const int stride = L * H;
    for (int s = 0; s < splits; s++) M = metal::max(M, part_m[s * stride + at]);
    float den = 0.0f, num = 0.0f;
    for (int s = 0; s < splits; s++) {
        const float w = fast::exp2(part_m[s * stride + at] - M);
        den += part_l[s * stride + at] * w;
        num += part_o[size_t(s * stride + at) * D_SIZE + d] * w;
    }
    for (int t = 0; t < TAIL; t++) {
        const float w = t < n ? fast::exp2(sc[t] - M) : 0.0f;
        den += w;
        num += w * vt[t];
    }
    out[size_t(at) * D_SIZE + d] = static_cast<T>(num / den);"""

TREE_SPLIT_KEYS = 64
TREE_MAX_ROWS = 16
TREE_MAX_PREFIX = 4096   # its fp32 partials grow with the prefix; past it MLX's attention serves


@functools.cache
def _tree_kernels():
    if not mx.metal.is_available():
        return None
    return (mx.fast.metal_kernel(
                name = "unsloth_tree_split", input_names = ["queries", "keys", "values", "scale"],
                output_names = ["part_o", "part_m", "part_l"], header = _SIMD_PREFILL_HEADER, source = _TREE_SPLIT_SOURCE,
                ensure_row_contiguous = False),
            mx.fast.metal_kernel(
                name = "unsloth_tree_merge", input_names = ["part_o", "part_m", "part_l", "queries", "keys", "values",
                                                            "depth", "path", "scale"],
                output_names = ["out"], source = _TREE_MERGE_SOURCE, ensure_row_contiguous = False))


def tree_attention_supported(queries, keys, values, path):
    """Whether `tree_attention` covers these `[1, H, L, D]` queries over `[1, KV, N, D]` keys and values."""
    if not all(isinstance(x, mx.array) and x.ndim == 4 for x in (queries, keys, values)):
        return False
    B, H, L, D = queries.shape
    KV = keys.shape[1]
    return (B == 1 and 1 <= L <= TREE_MAX_ROWS and L <= keys.shape[2] <= TREE_MAX_PREFIX + L and D % 32 == 0 and 32 <= D <= 256
            and KV > 0 and H % KV == 0 and H // KV <= 8 and keys.shape == values.shape and keys.shape[:1] == (1,)
            and keys.shape[-1] == D and queries.dtype in (mx.bfloat16, mx.float16)
            and keys.dtype == values.dtype == queries.dtype and path.ndim == 2 and path.shape[0] == L)


def tree_attention(queries, keys, values, scale, depth, path):
    """Row r attends the prefix and block rows path[r, : depth[r] + 1]; its bits never depend on other rows."""
    _, H, L, D = queries.shape
    kv = keys.shape[1]
    splits = max(1, -(-(keys.shape[2] - L) // TREE_SPLIT_KEYS))
    first, merge = _tree_kernels()
    scale = mx.array([scale], dtype = mx.float32)
    o, m, l = first(
        inputs = [queries, keys, values, scale],
        template = [("T", queries.dtype), ("D_SIZE", D), ("GQA", H // kv), ("SPLIT_KEYS", TREE_SPLIT_KEYS)],
        # 8 rows per threadgroup: some GPUs (M1 class) cap this pipeline below 512 threads.
        grid = (32, -(-L // 8) * 8, kv * splits), threadgroup = (32, 8, 1),
        output_shapes = [(splits, L, H, D), (splits, L, H), (splits, L, H)], output_dtypes = [mx.float32] * 3)
    out = merge(
        inputs = [o, m, l, queries, keys, values, mx.contiguous(depth.astype(mx.int32)), mx.contiguous(path.astype(mx.int32)), scale],
        template = [("T", queries.dtype), ("D_SIZE", D), ("TAIL", L)], grid = (D, L * H, 1), threadgroup = (D, 1, 1),
        output_shapes = [(1, L, H, D)], output_dtypes = [queries.dtype])[0]
    return out.transpose(0, 2, 1, 3)


def _fp32_tree(queries, keys, values, scale, paths):
    """fp32 attention of each tree row over the prefix and its path, on the CPU."""
    with mx.stream(mx.cpu):
        _, H, L, _ = queries.shape
        P, rows = keys.shape[2] - L, []
        for r, path in enumerate(paths):
            order = mx.concatenate([mx.arange(P), P + mx.array(path)])
            k, v = (mx.repeat(x[0][:, order].astype(mx.float32), H // keys.shape[1], axis = 0) for x in (keys, values))
            rows.append(mx.softmax(queries[0, :, r : r + 1].astype(mx.float32) @ k.transpose(0, 2, 1) * scale, axis = -1) @ v)
        return mx.concatenate(rows, axis = 1).astype(queries.dtype)[None]


def tree_attention_matches(dtype, heads, kv_heads, dim):
    parents = [-1, 0, 1, 1, 0, 4, 5, 2, 7, 8, 9, 10, 11, 12, 13, 3]
    depth, paths = [], []
    for parent in parents:
        depth.append(0 if parent < 0 else depth[parent] + 1)
        paths.append(([] if parent < 0 else paths[parent]) + [len(paths)])
    same = lambda x, y: mx.array_equal(x.view(mx.uint16), y.view(mx.uint16)).item()
    table = lambda ps: mx.array([p + [0] * (len(ps) - len(p)) for p in ps], mx.int32)
    for prefix, rows, peak in ((0, 3, 1), (37, 5, 8), (TREE_SPLIT_KEYS * 2 + 7, 16, 1), (TREE_SPLIT_KEYS * 5, 8, 8)):
        key = mx.random.key(prefix + rows)
        held = mx.random.normal((2, 1, kv_heads, prefix + rows + 9, dim), key = key).astype(dtype)
        keys, values = held[0, :, :, : prefix + rows], held[1, :, :, : prefix + rows]
        if prefix % 2:   # keys off their buffer's alignment, values strided along their rows: the scalar loads
            keys = mx.pad(keys, [(0, 0), (0, 0), (0, 0), (1, 0)])[..., 1:]
            values = mx.swapaxes(mx.contiguous(mx.swapaxes(values, 2, 3)), 2, 3)
        # The block's query rows as the verify lays them out, [1, L, H, D] read through a transpose.
        queries = (mx.random.normal((1, rows, heads, dim), key = mx.random.split(key)[1]) * peak).astype(dtype).transpose(0, 2, 1, 3)
        out = tree_attention(queries, keys, values, dim ** -0.5, mx.array(depth[:rows], mx.int32), table(paths[:rows]))
        if not mx.all(mx.isfinite(out)).item() or not rounding_close(out, _fp32_tree(queries, keys, values, dim ** -0.5, paths[:rows])):
            return False
        for r, path in enumerate(paths[:rows]):
            alone = [mx.concatenate([x[:, :, :prefix], mx.take(x, prefix + mx.array(path), axis = 2)], axis = 2) for x in (keys, values)]
            chain = tree_attention(queries[:, :, path], *alone, dim ** -0.5, mx.arange(len(path), dtype = mx.int32),
                                   table([list(range(i + 1)) for i in range(len(path))]))
            if not same(chain[:, :, -1], out[:, :, r]):
                return False
    return True


def probe_fast_prefill():
    """Check the tensor-unit kernel against fp32 attention."""
    _probe_prefill(fast_prefill_attention)


def probe_simd_prefill():
    """Check the simdgroup kernel against fp32 attention."""
    _probe_prefill(simd_prefill_attention)


def _fp32_prefill(queries, keys, values, picks, ends, scale, block_size = 4):
    """Runs on the CPU since some GPUs run fp32 matmuls at reduced precision."""
    with mx.stream(mx.cpu):
        B, H, L, _ = queries.shape
        kL, nb = keys.shape[2], (keys.shape[2] + block_size - 1) // block_size
        token = mx.arange(kL)
        outs = []
        for b in range(B):
            complete, end = ends[b, :, None] // block_size, ends[b, :, None]
            p = mx.where((picks[b] >= 0) & (picks[b] < complete), picks[b], nb)
            blocks = mx.put_along_axis(mx.zeros((L, nb + 1), mx.bool_), p, mx.array(True), axis = -1)
            visible = mx.take(blocks, token // block_size, axis = 1) | ((token // block_size == complete) & (token < end))
            k, v = (mx.repeat(x[b].astype(mx.float32), H // keys.shape[1], axis = 0) for x in (keys, values))
            s = mx.where(visible, queries[b].astype(mx.float32) @ k.transpose(0, 2, 1) * scale, -mx.inf)
            m = mx.max(s, axis = -1, keepdims = True)
            w = mx.where(visible, mx.exp(s - mx.where(m == -mx.inf, 0, m)), 0)
            total = w.sum(-1, keepdims = True)
            outs.append(((w @ v) / mx.where(total == 0, 1, total)).astype(queries.dtype))
        return mx.stack(outs, axis = 0)


def _probe_cases():
    """Shuffled picks, -1 picks, tail blocks and rows with no visible key, as (q, k, v, picks, ends)."""
    for L, N in ((64, 4101), (96, 1501), (64, 63)):
        q = mx.random.normal((1, 24, L, 256), key = mx.random.key(N + L)).astype(mx.bfloat16)
        k, v = (mx.random.normal((1, 2, N, 256), key = mx.random.key(N + i)).astype(mx.bfloat16) for i in (0, 1))
        ends = mx.arange(N - L + 1, N + 1, dtype = mx.int32)[None]
        complete = ends // 4
        blocks = max(N // 4, 512)
        scores = mx.random.uniform(shape = (1, L, blocks), key = mx.random.key(3))
        scores = mx.where(mx.arange(blocks)[None, None] < complete[..., None], scores, -mx.inf)
        picks = mx.argpartition(scores, kth = -512, axis = -1)[..., -512:].astype(mx.int32)
        drop = (mx.random.uniform(shape = picks.shape, key = mx.random.key(5)) < 0.05) | (ends[..., None] == 4)
        picks = mx.where((picks < complete[..., None]) & ~drop, picks, -1)
        shuffle = mx.argsort(mx.random.uniform(shape = picks.shape, key = mx.random.key(4)), axis = -1)
        yield q, k, v, mx.take_along_axis(picks, shuffle, axis = -1), ends


def rounding_close(got, want, matching = 0.99):
    """Allows for fp32 summation order and the tensor units' rounding of P's last bits."""
    error = mx.abs(got.astype(mx.float32) - want.astype(mx.float32)).max().item()
    return error <= 0.02 * mx.abs(want.astype(mx.float32)).max().item() and mx.mean(got == want).item() >= matching


def _assert_rounding_close(got, want, case, matching = 0.99):
    assert rounding_close(got, want, matching), (case, mx.abs(got.astype(mx.float32) - want.astype(mx.float32)).max().item())


def probe_grouped_prefill():
    """Check the grouped tensor-unit kernel against fp32 attention."""
    _probe_prefill(grouped_prefill_attention, (16,), GROUPED_PREFILL_MATCHING)


def _probe_prefill(attend, head_counts = _PROBED_HEADS, matching = 0.99):
    for q, k, v, picks, ends in _probe_cases():
        for heads in (q[:, :h] for h in head_counts):
            _assert_rounding_close(attend(heads, k, v, picks, ends, 256 ** -0.5),
                                   _fp32_prefill(heads, k, v, picks, ends, 256 ** -0.5), heads.shape[1:3] + k.shape[2:3], matching)


# Each row's bits are independent of its block: keys are split from the first key and merged in order.
_INVARIANT_SOURCE = """
    constexpr int NS = S / 32;
    constexpr int DP = D / NS >= (FM < 16 ? 16 : 8) ? NS : D / 16;   // matmul2d needs a 16-wide side
    constexpr int PD = D / DP;
    constexpr int RS = FM / NS;
    threadgroup float sp[FM * S];

    const uint s = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const int h = threadgroup_position_in_grid.x;
    const int b = threadgroup_position_in_grid.y;
    const int L = q_shape[2];
    const int N = k_shape[2];
    const int Hkv = k_shape[1];
    const int splits = (N + S - 1) / S;
    const int rows = L * G;
    const int frags = (rows + FM - 1) / FM;
    const int split = threadgroup_position_in_grid.z / frags;
    const int f0 = threadgroup_position_in_grid.z % frags * FM;
    const int k0 = split * S;
    int bound = 0;
    for (int f = f0; f < min(f0 + FM, rows); ++f) bound = max(bound, _invariant_bound(N - L + depth[f % L]));
    if (k0 >= bound) return;

    constexpr auto qk_desc = matmul2d_descriptor(FM, 32, D, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(FM, PD, S, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    auto qt = tensor((device T*)(q + b * q_strides[0] + h * G * q_strides[1]), dextents<int, 2>{D, rows}, array<int, 2>{1, D});
    auto kt = tensor((device T*)(k + b * k_strides[0] + h * k_strides[1]), dextents<int, 2>{D, N}, array<int, 2>{1, int(k_strides[2])});
    auto vt = tensor((device T*)(v + b * v_strides[0] + h * v_strides[1]), dextents<int, 2>{D, N}, array<int, 2>{1, int(v_strides[2])});
    auto st = tensor(sp, dextents<int, 2>{S, FM}, array<int, 2>{1, S});
    auto qf = qt.slice(0, f0);
    auto kf = kt.slice(0, k0 + int(s) * 32);
    auto sc = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qf)>, metal::remove_addrspace_t<decltype(kf)>, float>();
    _Pragma("unroll") for (int i = 0; i < sc.get_capacity(); ++i) if (sc.is_valid_element(i)) sc[i] = 0.0f;
    qk_op.run(qf, kf, sc);
    sc.store(tensor(sp + s * 32, dextents<int, 2>{32, FM}, array<int, 2>{1, S}));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup s owns rows s * RS..; lane takes keys lane + 32j. The softmax overwrites the scores with P.
    _Pragma("unroll") for (int i = 0; i < RS; ++i) {
        const int r = int(s) * RS + i, f = f0 + r;
        const int visible = f < rows ? _invariant_bound(N - L + depth[f % L]) - k0 : 0;
        threadgroup float* row = sp + r * S;
        float x[S / 32], m = -INFINITY, e = 0.0f;
        _Pragma("unroll") for (int j = 0; j < S / 32; ++j) {
            x[j] = j * 32 + lane < visible ? row[j * 32 + lane] * scale : -INFINITY;
            m = max(m, x[j]);
        }
        m = simd_max(m);
        _Pragma("unroll") for (int j = 0; j < S / 32; ++j) {
            x[j] = x[j] == -INFINITY ? 0.0f : fast::exp(x[j] - m);
            e += x[j];
            row[j * 32 + lane] = x[j];
        }
        e = simd_sum(e);
        if (lane == 0 && f < rows) {
            const ulong slot = (ulong((b * Hkv + h) * rows + f)) * splits + split;
            stats[slot * 2] = m;
            stats[slot * 2 + 1] = e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(s) < DP) {
        auto pf = st.slice(0, 0);
        auto vf = vt.slice(int(s) * PD, k0);
        auto o = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pf)>, metal::remove_addrspace_t<decltype(vf)>, float>();
        _Pragma("unroll") for (int i = 0; i < o.get_capacity(); ++i) if (o.is_valid_element(i)) o[i] = 0.0f;
        pv_op.run(pf, vf, o);
        const ulong base = (ulong((b * Hkv + h) * rows + f0)) * splits + split;
        o.store(tensor(partials + base * D + s * PD, dextents<int, 2>{PD, min(FM, rows - f0)}, array<int, 2>{1, splits * D}));
    }
"""
_INVARIANT_TREE_SOURCE = (_INVARIANT_SOURCE
    .replace("const int L = q_shape[2];", "constexpr int L = TREE_ROWS;")
    .replace("""    int bound = 0;
    for (int f = f0; f < min(f0 + FM, rows); ++f) bound = max(bound, _invariant_bound(N - L + depth[f % L]));
    if (k0 >= bound) return;""", """    const bool full = k0 + S <= _invariant_bound(N - L);
    if (!full) {
        int bound = 0;
        for (int f = f0; f < f0 + FM; ++f) bound = max(bound, _invariant_bound(N - L + depth[f % L]));
        if (k0 >= bound) return;
    }""")
    .replace("f < rows ? _invariant_bound(N - L + depth[f % L]) - k0 : 0",
             "full ? S : _invariant_bound(N - L + depth[f % L]) - k0"))

# Scaling by 2^15 keeps weights down to 2^-29 normal; unscaled partial sums near 2^113 can then overflow FP32.
_INVARIANT_HALF_SOURCE = (_INVARIANT_SOURCE
    .replace("threadgroup float sp[FM * S];", "threadgroup float sp[FM * S];\n    threadgroup half weights[FM * S];")
    .replace("tensor(sp,", "tensor(weights,")
    .replace("row[j * 32 + lane] = x[j];", "weights[r * S + j * 32 + lane] = half(x[j] * 0x1p15f);")
    .replace("pv_op.run(pf, vf, o);", """pv_op.run(pf, vf, o);
        _Pragma("unroll") for (int i = 0; i < o.get_capacity(); ++i) if (o.is_valid_element(i)) o[i] *= 0x1p-15f;"""))

# Each SIMD group owns its score rows and reads them before reusing their storage for half weights.
_INVARIANT_HALF_WIDE_SOURCE = (_INVARIANT_HALF_SOURCE
    .replace("threadgroup half weights[FM * S];", "threadgroup half* weights = (threadgroup half*)sp;")
    .replace("tensor(weights, dextents<int, 2>{S, FM}, array<int, 2>{1, S}",
             "tensor(weights, dextents<int, 2>{S, FM}, array<int, 2>{1, 2 * S}")
    .replace("weights[r * S +", "weights[2 * r * S +"))

# Rows are head-major, (b, KV head, query head of its group, position): `out`'s own row order.
_INVARIANT_REDUCE = """
    const int d = thread_position_in_threadgroup.x;
    const int row = threadgroup_position_in_grid.y;
    const int splits = (N + S - 1) / S;
    const int used = (_invariant_bound(N - L + depth[row % L]) + S - 1) / S;
    const ulong base = ulong(row) * splits;
    float M = tail_stats[row * 2];
    for (int s = 0; s < used; ++s) M = max(M, stats[(base + s) * 2]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < used; ++s) {
        const float ms = stats[(base + s) * 2];
        const float w = ms == M ? 1.0f : fast::exp(ms - M);
        num += w * partials[(base + s) * D + d];
        den += w * stats[(base + s) * 2 + 1];
    }
    const float ms = tail_stats[row * 2];
    const float w = ms == M ? 1.0f : fast::exp(ms - M);
    num += w * tail[ulong(row) * D + d];
    den += w * tail_stats[row * 2 + 1];
    out[ulong(row) * D + d] = T(num / den);
"""
_INVARIANT_TREE_REDUCE = (_INVARIANT_REDUCE
    .replace("    float num = 0.0f, den = 0.0f;", "    float4 num = 0.0f;\n    float den = 0.0f;")
    .replace("partials[(base + s) * D + d]", "((const device float4*)partials)[(base + s) * (D / 4) + d]")
    .replace("tail[ulong(row) * D + d]", "((const device float4*)tail)[ulong(row) * (D / 4) + d]")
    .replace("out[ulong(row) * D + d] = T(num / den);",
             "((device vec<T, 4>*)out)[ulong(row) * (D / 4) + d] = vec<T, 4>(num / den);"))

# Row r's key at depth d is block row path[r * A + d] when TREE; keys are summed in position order.
_INVARIANT_TAIL = """
    constexpr int QK = D / 32;
    const int h = threadgroup_position_in_grid.x;
    const int r = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const ushort lane = thread_index_in_simdgroup;
    const int L = q_shape[2], N = k_shape[2], H = q_shape[1];
    const int P = N - L, last = P + depth[r], A = path_shape[1];
    const device T* qp = q + b * q_strides[0] + h * q_strides[1] + r * q_strides[2] + lane * QK * q_strides[3];
    const device T* kp = k + b * k_strides[0] + (h / G) * k_strides[1] + lane * QK * k_strides[3];
    const device T* vp = v + b * v_strides[0] + (h / G) * v_strides[1] + lane * QK * v_strides[3];
    float qr[QK], o[QK], m = numeric_limits<float>::lowest(), e = 0.0f;
    for (int j = 0; j < QK; ++j) {
        qr[j] = float(scale) * qp[j * q_strides[3]];
        o[j] = 0.0f;
    }
    for (int i = _invariant_bound(last); i <= last; ++i) {
        const int key = TREE && i >= P ? P + path[r * A + i - P] : i;
        float score = 0.0f;
        for (int j = 0; j < QK; ++j) score += qr[j] * float(kp[key * k_strides[2] + j * k_strides[3]]);
        score = simd_sum(score);
        const float top = max(m, score);
        const float factor = fast::exp(m - top), weight = fast::exp(score - top);
        m = top;
        e = e * factor + weight;
        for (int j = 0; j < QK; ++j) o[j] = o[j] * factor + weight * float(vp[key * v_strides[2] + j * v_strides[3]]);
    }
    const ulong row = (ulong(b) * H + h) * L + r;
    for (int j = 0; j < QK; ++j) tail[row * D + lane * QK + j] = o[j];
    if (lane == 0) {
        tail_stats[row * 2] = m;
        tail_stats[row * 2 + 1] = e;
    }
"""
_INVARIANT_HEADER = """
    inline int _invariant_bound(int position) { return max(position - 15, 0) / 32 * 32; }
"""
INVARIANT_KEYS = 256
INVARIANT_PROBE_KEY = "invariant_attention:" + hashlib.sha256(
    (_INVARIANT_SOURCE + _INVARIANT_TAIL + _INVARIANT_HEADER + _INVARIANT_REDUCE
     + _INVARIANT_TREE_SOURCE + _INVARIANT_TREE_REDUCE + str(INVARIANT_KEYS)).encode()).hexdigest()[:12]
INVARIANT_HALF_PROBE_KEY = "invariant_attention_half_gdn:" + hashlib.sha256(
    (_INVARIANT_HALF_SOURCE + _INVARIANT_HALF_WIDE_SOURCE + _INVARIANT_TAIL + _INVARIANT_HEADER
     + _INVARIANT_REDUCE + str(INVARIANT_KEYS)).encode()).hexdigest()[:12]

# Cache length is common to all rows; row b starts at first[b] and reads k_shape[2] - pads[b] keys.
_BATCH_SOURCE = (_INVARIANT_SOURCE
    .replace("const int N = k_shape[2];", "const int start = first[b], N = k_shape[2] - pads[b];")
    .replace("splits = (N +", "splits = (k_shape[2] +")
    .replace("h * k_strides[1]", "h * k_strides[1] + start * k_strides[2]")
    .replace("h * v_strides[1]", "h * v_strides[1] + start * v_strides[2]"))
_BATCH_TAIL = (_INVARIANT_TAIL
    .replace("N = k_shape[2], H = q_shape[1]", "H = q_shape[1], start = first[b]")
    .replace("P = N - L", "P = k_shape[2] - pads[b] - L")
    .replace("k_strides[1] + lane", "k_strides[1] + start * k_strides[2] + lane")
    .replace("v_strides[1] + lane", "v_strides[1] + start * v_strides[2] + lane"))
_BATCH_REDUCE = _INVARIANT_REDUCE.replace(
    "const int used = (_invariant_bound(N - L",
    "const int b = row / (threadgroups_per_grid.y / pads_shape[0]);\n    const int used = (_invariant_bound(N - pads[b] - L")
BATCH_PROBE_KEY = "batch_attention:" + hashlib.sha256(
    (_BATCH_SOURCE + _BATCH_TAIL + _BATCH_REDUCE + INVARIANT_PROBE_KEY).encode()).hexdigest()[:12]


@functools.cache
def _invariant_kernels(half_weights = False, wide = False, tree_rows = 0, *, batch = False):
    from .nax import _QMM_HEADER
    source = _INVARIANT_HALF_WIDE_SOURCE if wide else _INVARIANT_HALF_SOURCE if half_weights else _INVARIANT_SOURCE
    suffix = "_batch" if batch else ""
    extra = ["pads", "first"] if batch else []
    reduce = _BATCH_REDUCE if batch else _INVARIANT_REDUCE
    if tree_rows:
        source = _INVARIANT_TREE_SOURCE.replace("TREE_ROWS", str(tree_rows))
        reduce = _INVARIANT_TREE_REDUCE
    elif batch:
        source = _BATCH_SOURCE
    variant = f"_tree{tree_rows}" if tree_rows else suffix
    return (mx.fast.metal_kernel(name = "unsloth_invariant_attention" + "_half" * half_weights + "_wide" * wide + variant,
                                 input_names = ["q", "k", "v", "scale", "depth", *extra],
                                 output_names = ["partials", "stats"], header = _QMM_HEADER + _INVARIANT_HEADER,
                                 source = source, ensure_row_contiguous = False),
            mx.fast.metal_kernel(name = "unsloth_invariant_attention_tail" + suffix, input_names = ["q", "k", "v", "scale", "depth", "path", *extra],
                                 output_names = ["tail", "tail_stats"], header = _INVARIANT_HEADER, source = _BATCH_TAIL if batch else _INVARIANT_TAIL,
                                 ensure_row_contiguous = False),
            mx.fast.metal_kernel(name = "unsloth_invariant_attention_reduce" + ("_tree" if tree_rows else suffix),
                                 input_names = ["partials", "stats", "tail", "tail_stats", "depth", *extra[:1], "L", "N"],
                                 output_names = ["out"], header = _INVARIANT_HEADER, source = reduce))


def invariant_attention_available():
    """Whether `invariant_attention` runs here: on tensor units only where NAX is on, else on any Apple GPU."""
    from . import nax
    return nax.nax_available() if nax._nax_gpu() else mx.metal.is_available() and nax._gpu_generation() is not None


@functools.cache
def _invariant_frag():
    # Simdgroup matrices pay for every tile row, and a one-token step's 6-8 query heads fill 8.
    from .nax import nax_available
    return 16 if nax_available() else 8


def invariant_attention_supported(queries, keys, values):
    """Whether `invariant_attention` covers these `[B, H, L, D]` arrays; keys and values must have unit feature stride."""
    return (all(isinstance(x, mx.array) and x.ndim == 4 for x in (queries, keys, values))
            and queries.dtype in (mx.bfloat16, mx.float16) and queries.dtype == keys.dtype == values.dtype
            and keys.shape == values.shape and queries.shape[0] == keys.shape[0]
            and queries.shape[3] == keys.shape[3] and keys.shape[3] in (64, 128, 256)
            and keys.shape[1] > 0 and queries.shape[1] % keys.shape[1] == 0 and 1 <= queries.shape[2] <= keys.shape[2])


@functools.lru_cache(maxsize = None)
def _invariant_depths(rows):
    depths = mx.arange(rows, dtype = mx.int32)
    mx.eval(depths)
    return depths


_INVARIANT_NO_PATH = mx.zeros((1, 1), mx.int32)


@functools.lru_cache(maxsize = 64)
def _invariant_pads(pads):
    pads = mx.array(pads, mx.int32)
    mx.eval(pads)
    return pads


def invariant_attention(queries, keys, values, scale, depth = None, path = None, *, half_weights = False, tree_rows = None,
                        pads = None, lag = None):
    """Each row's bits equal its one-row call's; with `depth` and `path`, a row sees the prefix and its path."""
    B, H, L, D = queries.shape
    kv_heads, N = keys.shape[1], keys.shape[2]
    extra = ()
    if pads is not None:
        if depth is not None or tree_rows or half_weights or len(pads) != B or (lag is not None and len(lag) != B):
            raise ValueError("Expected one padding count per batch row for plain attention")
        starts = tuple(p - by for p, by in zip(pads, lag)) if lag else pads
        start, stop = min(starts), min(lag) if lag else 0
        if start < 0 or stop < 0 or max(pads) > N - L:
            raise ValueError("Batch attention span outside the cache")
        trim = start + stop
        if trim:
            N -= trim
            keys, values = keys[:, :, start:start + N], values[:, :, start:start + N]
        extra = (_invariant_pads(tuple(p - trim for p in pads)), _invariant_pads(tuple(p - start for p in starts)))
    G, frag = H // kv_heads, _invariant_frag()
    tree = depth is not None
    if half_weights and tree and L == 16 and frag == 16:
        frag = 32
    rows, splits = L * G, -(-N // INVARIANT_KEYS)
    if tree_rows is None:
        tree_rows = 0
        if (tree and path is not None and frag == 8 and not half_weights and rows % frag == 0
                and type(scale) is float and depth.shape == (L,) and depth.dtype == mx.int32
                and queries.dtype == keys.dtype == values.dtype):
            signature = (str(queries.dtype).rsplit(".", 1)[-1], L, D, G)
            if _tree_pipeline_ready(probe_invariant_tree, INVARIANT_PROBE_KEY, signature):
                tree_rows = L
    if extra:
        first, tail, second = _invariant_kernels(batch = True)
    elif tree_rows:
        first, tail, second = _invariant_kernels(tree_rows = tree_rows)
    else:
        first, tail, second = _invariant_kernels(True, True) if frag == 32 else _invariant_kernels(half_weights)
    depth = depth if tree else _invariant_depths(L)
    partials, stats = first(
        inputs = [mx.contiguous(queries), keys, values, scale, depth, *extra],
        template = [("T", queries.dtype), ("D", D), ("G", G), ("FM", frag), ("S", INVARIANT_KEYS)],
        grid = (INVARIANT_KEYS * kv_heads, B, splits * -(-rows // frag)), threadgroup = (INVARIANT_KEYS, 1, 1),
        output_shapes = [(B * kv_heads * rows * splits * D,), (B * kv_heads * rows * splits * 2,)],
        output_dtypes = [mx.float32, mx.float32])
    tails, tail_stats = tail(
        inputs = [queries, keys, values, scale, depth, mx.contiguous(path) if tree else _INVARIANT_NO_PATH, *extra],
        template = [("T", queries.dtype), ("D", D), ("G", G), ("TREE", tree)],
        grid = (32 * H, L, B), threadgroup = (32, 1, 1),
        output_shapes = [(B * H * L * D,), (B * H * L * 2,)], output_dtypes = [mx.float32, mx.float32])
    features = D // 4 if tree_rows else D
    return second(inputs = [partials, stats, tails, tail_stats, depth, *extra[:1], L, N], template = [("T", queries.dtype), ("D", D), ("S", INVARIANT_KEYS)],
                  grid = (features, B * kv_heads * rows, 1), threadgroup = (features, 1, 1),
                  output_shapes = [queries.shape], output_dtypes = [queries.dtype])[0]


def probe_invariant_tree(signatures, *, compare = True):
    for dtype, rows, dim, group in signatures:
        dtype = getattr(mx, dtype)
        q = mx.ones((1, group, rows, dim), dtype)
        k = mx.ones((1, 1, 2 * INVARIANT_KEYS + rows + 17, dim), dtype)
        # The kernels index values and path as dense arrays.
        v = mx.contiguous(mx.broadcast_to(mx.arange(k.shape[2]).astype(dtype)[None, None, :, None], k.shape))
        depth = mx.arange(rows, dtype = mx.int32)
        path = mx.contiguous(mx.broadcast_to(depth, (rows, rows)))
        args = q, k, v, dim ** -0.5, depth, path
        out = invariant_attention(*args, tree_rows = rows)
        mx.eval(out)
        if compare:
            base = invariant_attention(*args, tree_rows = 0)
            assert mx.array_equal(out.view(mx.uint16), base.view(mx.uint16)).item()


invariant_half_attention = functools.partial(invariant_attention, half_weights = True)


# DFlash drafter attention: rows read the held window, then `valid` block keys and a sink per query head.
_DRAFT_TAIL = """
    constexpr int QK = D / 32;
    const int h = threadgroup_position_in_grid.x;
    const int r = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const ushort lane = thread_index_in_simdgroup;
    const int L = q_shape[2], N = k_shape[2], H = q_shape[1];
    const device T* qp = q + b * q_strides[0] + h * q_strides[1] + r * q_strides[2] + lane * QK * q_strides[3];
    const device T* kp = k + b * k_strides[0] + (h / G) * k_strides[1] + lane * QK * k_strides[3];
    const device T* vp = v + b * v_strides[0] + (h / G) * v_strides[1] + lane * QK * v_strides[3];
    float qr[QK], o[QK], m = SINK ? float(sinks[h]) : numeric_limits<float>::lowest(), e = SINK ? 1.0f : 0.0f;
    for (int j = 0; j < QK; ++j) {
        qr[j] = float(scale) * qp[j * q_strides[3]];
        o[j] = 0.0f;
    }
    for (int i = 0; i < N; ++i) {
        if (!valid[i]) continue;
        float score = 0.0f;
        for (int j = 0; j < QK; ++j) score += qr[j] * float(kp[i * k_strides[2] + j * k_strides[3]]);
        score = simd_sum(score);
        const float top = max(m, score);
        const float factor = fast::exp(m - top), weight = fast::exp(score - top);
        m = top;
        e = e * factor + weight;
        for (int j = 0; j < QK; ++j) o[j] = o[j] * factor + weight * float(vp[i * v_strides[2] + j * v_strides[3]]);
    }
    const ulong row = (ulong(b) * H + h) * L + r;
    for (int j = 0; j < QK; ++j) tail[row * D + lane * QK + j] = o[j];
    if (lane == 0) {
        tail_stats[row * 2] = m;
        tail_stats[row * 2 + 1] = e;
    }
"""
# A row's depth then names the end of the window: every split is whole but the last.
_DRAFT_HEADER = """
    inline int _invariant_bound(int position) { return position; }
"""
DRAFT_PROBE_KEY = "draft_attention:" + hashlib.sha256(
    (_INVARIANT_SOURCE + _DRAFT_TAIL + _DRAFT_HEADER + _INVARIANT_REDUCE + str(INVARIANT_KEYS)).encode()).hexdigest()[:12]


@functools.cache
def _draft_kernels():
    from .nax import _QMM_HEADER
    return (mx.fast.metal_kernel(name = "unsloth_draft_attention", input_names = ["q", "k", "v", "scale", "depth"],
                                 output_names = ["partials", "stats"], header = _QMM_HEADER + _DRAFT_HEADER,
                                 source = _INVARIANT_SOURCE, ensure_row_contiguous = False),
            mx.fast.metal_kernel(name = "unsloth_draft_attention_tail", input_names = ["q", "k", "v", "scale", "sinks", "valid"],
                                 output_names = ["tail", "tail_stats"], source = _DRAFT_TAIL, ensure_row_contiguous = False),
            mx.fast.metal_kernel(name = "unsloth_draft_attention_reduce",
                                 input_names = ["partials", "stats", "tail", "tail_stats", "depth", "L", "N"],
                                 output_names = ["out"], header = _DRAFT_HEADER, source = _INVARIANT_REDUCE))


@functools.lru_cache(maxsize = None)
def _draft_depths(rows):
    depths = mx.full((rows,), rows, mx.int32)
    mx.eval(depths)
    return depths


def draft_attention_supported(queries, keys, values, block_keys, block_values):
    return (invariant_attention_supported(queries, keys, values) and keys.shape[0] == 1 and mx.default_device() == mx.gpu
            and block_keys.shape[1:2] == keys.shape[1:2] and block_keys.shape[3] == keys.shape[3]
            and block_keys.dtype == block_values.dtype == keys.dtype and block_keys.shape == block_values.shape)


def draft_attention(queries, keys, values, block_keys, block_values, valid, sinks, scale):
    """Non-causal attention over a held window and a block's `valid` keys; close to stock's, not its bits."""
    B, H, L, D = queries.shape
    kv_heads, N = keys.shape[1], keys.shape[2]
    G, frag = H // kv_heads, _invariant_frag()
    rows, splits = L * G, -(-N // INVARIANT_KEYS)
    first, tail, second = _draft_kernels()
    depth = _draft_depths(L)
    queries = mx.contiguous(queries)
    partials, stats = first(
        inputs = [queries, keys, values, scale, depth],
        template = [("T", queries.dtype), ("D", D), ("G", G), ("FM", frag), ("S", INVARIANT_KEYS)],
        grid = (INVARIANT_KEYS * kv_heads, B, splits * -(-rows // frag)), threadgroup = (INVARIANT_KEYS, 1, 1),
        output_shapes = [(B * kv_heads * rows * splits * D,), (B * kv_heads * rows * splits * 2,)],
        output_dtypes = [mx.float32, mx.float32])
    tails, tail_stats = tail(
        inputs = [queries, block_keys, block_values, scale, _INVARIANT_NO_PATH if sinks is None else sinks.astype(mx.float32), valid],
        template = [("T", queries.dtype), ("D", D), ("G", G), ("SINK", sinks is not None)],
        grid = (32 * H, L, B), threadgroup = (32, 1, 1),
        output_shapes = [(B * H * L * D,), (B * H * L * 2,)], output_dtypes = [mx.float32, mx.float32])
    return second(inputs = [partials, stats, tails, tail_stats, depth, L, N], template = [("T", queries.dtype), ("D", D), ("S", INVARIANT_KEYS)],
                  grid = (D, B * kv_heads * rows, 1), threadgroup = (D, 1, 1),
                  output_shapes = [queries.shape], output_dtypes = [queries.dtype])[0]


def probe_draft_attention():
    """Within 2% of stock attention's largest output, at window ends on both sides of a key split."""
    H, KV, D, L = 32, 8, 128, 8
    for dtype in (mx.bfloat16, mx.float16):
        k, v = (mx.random.normal((1, KV, 1024, D), key = mx.random.key(i)).astype(dtype) for i in (1, 2))
        block_k, block_v = (mx.random.normal((1, KV, 12, D), key = mx.random.key(i)).astype(dtype) for i in (3, 4))
        q = mx.random.normal((1, H, L, D), key = mx.random.key(5)).astype(dtype)
        valid = mx.arange(12) < 10
        for n, sinks in [(n, sinks) for n in (1, 255, 256, 257, 1024) for sinks in (None, mx.random.normal((H,), key = mx.random.key(6)).astype(dtype))]:
            got = draft_attention(q, k[:, :, :n], v[:, :, :n], block_k, block_v, valid, sinks, D ** -0.5)
            mask = mx.concatenate([mx.ones((n,), mx.bool_), valid])
            want = mx.fast.scaled_dot_product_attention(q, mx.concatenate([k[:, :, :n], block_k], axis = 2), mx.concatenate([v[:, :, :n], block_v], axis = 2),
                                                        scale = D ** -0.5, mask = mask[None, None, None], sinks = sinks)
            error = mx.abs((got - want).astype(mx.float32)).max().item()
            assert error <= 0.02 * mx.abs(want.astype(mx.float32)).max().item(), (n, error)


# Ring slot c lies (c - written) mod N past the oldest key; `lo` is where a row's sliding window starts.
_DRAFT_CAUSAL_SOURCE = _INVARIANT_SOURCE.replace(
    "x[j] = j * 32 + lane < visible ?",
    "x[j] = j * 32 + lane < visible && (k0 + j * 32 + lane + N - written) % N >= lo[f % L] ?")
_DRAFT_CAUSAL_TAIL = _DRAFT_TAIL.replace(
    "if (!valid[i]) continue;", "if (!valid[i] || qpos[r] < kpos[i] || qpos[r] - kpos[i] >= W) continue;")
assert _DRAFT_CAUSAL_SOURCE != _INVARIANT_SOURCE and _DRAFT_CAUSAL_TAIL != _DRAFT_TAIL
DRAFT_CAUSAL_PROBE_KEY = "draft_causal_attention:" + hashlib.sha256(
    (_DRAFT_CAUSAL_SOURCE + _DRAFT_CAUSAL_TAIL + _DRAFT_HEADER + _INVARIANT_REDUCE + str(INVARIANT_KEYS)).encode()).hexdigest()[:12]


@functools.cache
def _draft_causal_kernels():
    from .nax import _QMM_HEADER
    return (mx.fast.metal_kernel(name = "unsloth_draft_causal_attention", input_names = ["q", "k", "v", "scale", "depth", "lo", "written"],
                                 output_names = ["partials", "stats"], header = _QMM_HEADER + _DRAFT_HEADER,
                                 source = _DRAFT_CAUSAL_SOURCE, ensure_row_contiguous = False),
            mx.fast.metal_kernel(name = "unsloth_draft_causal_attention_tail",
                                 input_names = ["q", "k", "v", "scale", "sinks", "valid", "qpos", "kpos"],
                                 output_names = ["tail", "tail_stats"], source = _DRAFT_CAUSAL_TAIL, ensure_row_contiguous = False),
            _draft_kernels()[2])


def draft_causal_attention(queries, keys, values, written, oldest, block_keys, block_values, valid, block_positions, position,
                           window, sinks, scale):
    """Ring slot c holds position oldest + (c - written) mod N; keys count when behind by less than `window`."""
    B, H, L, D = queries.shape
    kv_heads, N = keys.shape[1], keys.shape[2]
    G, frag = H // kv_heads, _invariant_frag()
    rows, splits = L * G, -(-N // INVARIANT_KEYS)
    first, tail, second = _draft_causal_kernels()
    depth = _draft_depths(L)
    queries = mx.contiguous(queries)
    qpos = (position + mx.arange(L)).astype(mx.int32)
    partials, stats = first(
        inputs = [queries, keys, values, scale, depth, qpos - (window - 1 + oldest), written],
        template = [("T", queries.dtype), ("D", D), ("G", G), ("FM", frag), ("S", INVARIANT_KEYS)],
        grid = (INVARIANT_KEYS * kv_heads, B, splits * -(-rows // frag)), threadgroup = (INVARIANT_KEYS, 1, 1),
        output_shapes = [(B * kv_heads * rows * splits * D,), (B * kv_heads * rows * splits * 2,)],
        output_dtypes = [mx.float32, mx.float32])
    tails, tail_stats = tail(
        inputs = [queries, block_keys, block_values, scale, _INVARIANT_NO_PATH if sinks is None else sinks.astype(mx.float32), valid,
                  qpos, block_positions.astype(mx.int32)],
        template = [("T", queries.dtype), ("D", D), ("G", G), ("SINK", sinks is not None), ("W", window)],
        grid = (32 * H, L, B), threadgroup = (32, 1, 1),
        output_shapes = [(B * H * L * D,), (B * H * L * 2,)], output_dtypes = [mx.float32, mx.float32])
    return second(inputs = [partials, stats, tails, tail_stats, depth, L, N], template = [("T", queries.dtype), ("D", D), ("S", INVARIANT_KEYS)],
                  grid = (D, B * kv_heads * rows, 1), threadgroup = (D, 1, 1),
                  output_shapes = [queries.shape], output_dtypes = [queries.dtype])[0]


def probe_draft_causal_attention():
    H, KV, D, L, W = 16, 2, 128, 8, 600
    for dtype in (mx.bfloat16, mx.float16):
        k, v = (mx.random.normal((1, KV, W - 1, D), key = mx.random.key(i)).astype(dtype) for i in (1, 2))
        block_k, block_v = (mx.random.normal((1, KV, L + 3, D), key = mx.random.key(i)).astype(dtype) for i in (3, 4))
        q = mx.random.normal((1, H, L, D), key = mx.random.key(5)).astype(dtype)
        valid = mx.concatenate([mx.ones((L,), mx.bool_), mx.array([True, False, True])])
        sinks = mx.random.normal((H,), key = mx.random.key(6)).astype(dtype)
        for n, written, sink, ahead in ((1, 1, None, 3), (255, 100, sinks, 3), (257, 257, None, 3), (W - 1, 0, sinks, 3),
                                        (W - 1, 300, None, 3), (W - 1, 0, None, 300)):
            offset = 5000
            position = offset + ahead
            slots = mx.arange(n)
            at = mx.concatenate([offset - n + (slots + n - written) % n, position + mx.arange(L), offset + mx.arange(3)])
            got = draft_causal_attention(q, k[:, :, :n], v[:, :, :n], written, offset - n, block_k, block_v, valid,
                                         at[n:], mx.array(position, mx.int32), W, sink, D ** -0.5)
            behind = position + mx.arange(L)[:, None] - at[None]
            mask = (behind >= 0) & (behind < W) & mx.concatenate([mx.ones((n,), mx.bool_), valid])[None]
            want = mx.fast.scaled_dot_product_attention(q, mx.concatenate([k[:, :, :n], block_k], axis = 2), mx.concatenate([v[:, :, :n], block_v], axis = 2),
                                                        scale = D ** -0.5, mask = mask[None, None], sinks = sink)
            error = mx.abs((got - want).astype(mx.float32)).max().item()
            assert error <= 0.02 * mx.abs(want.astype(mx.float32)).max().item(), (n, written, error)


def probe_invariant_half_attention():
    probe_invariant_attention(invariant_half_attention, itertools.product(((24, 4, 256), (16, 2, 256)), (mx.bfloat16, mx.float16)),
                              wide_tree = True)


def probe_batch_attention():
    for (H, KV, D), dtype in (((24, 4, 256), mx.bfloat16), ((16, 2, 256), mx.float16),
                              ((32, 8, 128), mx.bfloat16), ((16, 4, 64), mx.bfloat16)):
        q, k3, v3 = (mx.random.normal((3, heads, n, D), key = mx.random.key(n + heads)).astype(dtype) for heads, n in ((H, 5), (KV, 600), (KV, 601)))
        for L, pads, lag in ((1, (300, 0, 37), None), (1, (300, 0, 37), (200, 0, 12)), (1, (300, 100, 137), (200, 50, 12)), (5, (1, 38, 595), None)):
            got = invariant_attention(q[:, :, :L], k3, v3[:, :, 1:], D ** -0.5, pads = pads, lag = lag)
            for i, pad in enumerate(pads):
                by = lag[i] if lag else 0
                one = invariant_attention(q[i:i + 1, :, :L], k3[i:i + 1, :, pad - by : 600 - by], v3[i:i + 1, :, pad - by + 1 : 601 - by], D ** -0.5)
                assert mx.array_equal(one.view(mx.uint16), got[i:i + 1].view(mx.uint16)).item(), (H, KV, D, L, pads, lag, i)


def probe_invariant_attention(invariant_attention = invariant_attention, cases = (
    ((24, 4, 256), mx.bfloat16), ((16, 2, 256), mx.float16), ((32, 8, 128), mx.bfloat16), ((16, 4, 64), mx.bfloat16), ((12, 12, 128), mx.bfloat16)),
    *, wide_tree = False):
    for (H, KV, D), dtype in cases:
        k, v = (mx.random.normal((1, KV, 1024, D), key = mx.random.key(D + i)).astype(dtype) for i in (0, 1))
        for prefix, L in ((0, 1), (254, 5), (511, 17), (760, 2), (1007, 17)):
            q = mx.random.normal((1, H, L, D), key = mx.random.key(prefix + L)).astype(dtype)
            n = prefix + L
            got = invariant_attention(q, k[:, :, :n], v[:, :, :n], D ** -0.5)
            for i in range(L):
                row = invariant_attention(q[:, :, i:i + 1], k[:, :, :prefix + i + 1], v[:, :, :prefix + i + 1], D ** -0.5)
                assert mx.array_equal(row.view(mx.uint16), got[:, :, i:i + 1].view(mx.uint16)).item(), (H, KV, D, prefix, i)
            with mx.stream(mx.cpu):
                kf, vf = (mx.repeat(x[0, :, :n].astype(mx.float32), H // KV, axis = 0) for x in (k, v))
                s = q[0].astype(mx.float32) @ kf.transpose(0, 2, 1) * D ** -0.5
                s = mx.where(mx.arange(n)[None] <= prefix + mx.arange(L)[:, None], s, -mx.inf)
                want = mx.softmax(s, axis = -1) @ vf
            error = mx.abs(got[0].astype(mx.float32) - want).max().item()
            assert error <= 0.02 * mx.abs(want).max().item(), (H, KV, D, prefix, L, error)
        # A tree's rows, across a tile and a split boundary: each its own path's chain, whatever its block holds.
        parents = [-1, 0, 1, 1, 3, 0, 5, 6]
        if wide_tree:
            parents.extend([4, 5, 7, 9, 8, 0, 13, 6])
        depth, paths = [], []
        for parent in parents:
            depth.append(0 if parent < 0 else depth[parent] + 1)
            paths.append(([] if parent < 0 else paths[parent]) + [len(paths)])
        A = max(depth) + 1
        table = mx.array([path + [0] * (A - len(path)) for path in paths], mx.int32)
        for prefix in (0, 40, 250, 1000):
            q = mx.random.normal((1, H, len(parents), D), key = mx.random.key(prefix + 7)).astype(dtype)
            n = prefix + len(parents)
            got = invariant_attention(q, k[:, :, :n], v[:, :, :n], D ** -0.5, mx.array(depth, mx.int32), table)
            for row, path in enumerate(paths):
                order = mx.array(list(range(prefix)) + [prefix + i for i in path])
                one = invariant_attention(q[:, :, row:row + 1], k[:, :, order], v[:, :, order], D ** -0.5)
                assert mx.array_equal(one.view(mx.uint16), got[:, :, row:row + 1].view(mx.uint16)).item(), (H, KV, D, prefix, row)


# Transcribed from mlx steel_attention.h and steel_attention_nax.h (Copyright © 2024-26 Apple Inc., MIT).
# (steel_attention_nax.h) from mlx (Copyright © 2024-26 Apple Inc., MIT) for an additive mask, with each mask read
# replaced by the value inkling's mask builder writes, so no [B, H, L, S] mask is stored and every reduction is mlx's.
_RELATIVE_COMMON = r"""
template <typename T, int D_REL, int REL_EXTENT, int SLIDING, bool HAS_PAD, typename P>
METAL_FUNC float relative_logit(thread const float* rv, T sink, P proj,
                                int row, int col, int qL, int qoff, int kL, int pad, T pad_value) {
  const int S = kL - 1;
  T val = T(0);
  if (row < qL && col < kL) {
    if (col == S) {
      val = sink;
    } else if (HAS_PAD && col < pad) {
      val = pad_value;
    } else {
      const int dist = (row + qoff) - col;
      if (dist < 0 || (SLIDING > 0 && dist >= SLIDING)) {
        val = (T)(-1e30f);
      } else if (dist < REL_EXTENT) {
        float acc = 0.0f;
        for (int d = 0; d < D_REL; ++d)
          acc += rv[d] * (float)proj[(size_t)dist * D_REL + d];
        val = (T)acc;
      }
    }
  }
  return static_cast<float>(val);
}
"""

_RELATIVE_PROLOGUE = r"""
  using namespace mlx::steel;
  typedef float AccumType;
  const uint simd_lane_id = thread_index_in_simdgroup;
  const uint simd_group_id = simdgroup_index_in_threadgroup;
  const uint3 tid = threadgroup_position_in_grid;
  const int qL = geo[0], kL = geo[1], gqa_factor = geo[2], NK = geo[3], NQ_aligned = geo[4], NK_aligned = geo[5];
  const int qL_rem = geo[6], kL_rem = geo[7], H = geo[8], qoff = geo[9];
  const int pad_b = HAS_PAD ? pad[tid.z] : 0;
  // Only a visible key clears earlier masked sums. Always keep the sink block.
  const int row_lo = int(tid.x) * BQ + qoff, row_hi = min(int(tid.x) * BQ + BQ, qL) - 1 + qoff;
  const bool banded = pad_b <= row_lo && row_hi < kL - 1;
  const int kb_lo = banded && SLIDING > 0 ? max(0, row_lo - SLIDING + 1) / BK : 0;
  const int kb_hi = banded ? row_hi / BK + 1 : NK;

  ulong3 tidl{tid.x, tid.y, tid.z};
  const device T* Q = q + tidl.z * q_strides[0] + tidl.y * q_strides[1] + tidl.x * BQ * q_strides[2];
  ulong kv_head_idx = int(tid.y) / gqa_factor;
  const device T* K = k + tidl.z * k_strides[0] + kv_head_idx * k_strides[1];
  const device T* V = v + tidl.z * v_strides[0] + kv_head_idx * v_strides[1];
  const int64_t O_str = int64_t(H) * BV;
  device T* O = out + tidl.z * (int64_t(qL) * O_str) + tidl.y * BV + tidl.x * BQ * O_str;
"""


def _relative_rows(count, first, jump):
    return f"""
  float rv[{count}][D_REL];
  T sink_v[{count}];
  for (short i = 0; i < {count}; ++i) {{
    const int r = {first} + i * {jump};
    const size_t qrow = r < qL ? r : 0;
    const size_t base = tid.z * rel_strides[0] + qrow * rel_strides[1] + tid.y * rel_strides[2];
    for (short d = 0; d < D_REL; ++d) rv[i][d] = (float)rel[base + d * rel_strides[3]];
    sink_v[i] = sink[tid.z * sink_strides[0] + tid.y * sink_strides[1] + qrow * sink_strides[2]];
  }}
"""


_RELATIVE_STEEL_SOURCE = _RELATIVE_PROLOGUE + r"""
  constexpr short padQ = 16 / sizeof(T);
  constexpr short padK = 16 / sizeof(T);
  constexpr short padV = 16 / sizeof(T);
  constexpr short LDQ_tgp = BD + padQ;
  constexpr short LDK_tgp = BK + padK;
  constexpr short LDV_tgp = BV + padV;
  constexpr short tgp_mem_0 = (BK + padK) * (BD);
  constexpr short tgp_mem_1 = BK * (BV + padV);
  constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;
  constexpr short kThreads = WM * WN * 32;
  threadgroup T Q_smem[BQ * (BD + padQ)];
  threadgroup T KV_smem[tgp_mem_s];
  threadgroup T* Qs = Q_smem;
  threadgroup T* Ks = KV_smem;
  threadgroup T* Vs = KV_smem;

  using QBlockLoader = BlockLoaderT<T, BQ, BD, LDQ_tgp, 1, 1, kThreads>;
  using KBlockLoader = BlockLoaderT<T, BK, BD, 1, LDK_tgp, 0, kThreads>;
  using VBlockLoader = BlockLoaderT<T, BK, BV, LDV_tgp, 1, 0, kThreads>;
  QBlockLoader loader_q(Q, q_strides[2], Qs, simd_group_id, simd_lane_id);
  KBlockLoader loader_k(K, k_strides[2], Ks, simd_group_id, simd_lane_id);
  VBlockLoader loader_v(V, v_strides[2], Vs, simd_group_id, simd_lane_id);

  const AccumType scale = scale_in * M_LOG2E_F;

  constexpr short kFragSize = 8;
  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  constexpr int TQ = BQ / (WM * kFragSize);
  constexpr int TK = BK / kFragSize;
  constexpr int TDh = BD / kFragSize / WN;
  constexpr int BDh = BD / WN;
  constexpr int TVh = BV / (kFragSize * WN);
  constexpr int BVh = BV / WN;

  MMATile<AccumType, TQ, 1, MMAFrag_acc_t> Qtile;
  MMATile<AccumType, 1, TK, MMAFrag_acc_t> Ktile;
  MMATile<AccumType, TQ, TK, MMAFrag_acc_t> Stile;
  MMATile<AccumType, 1, 1, MMAFrag_acc_t> Vtile;
  MMATile<AccumType, TQ, TVh, MMAFrag_acc_t> Otile;
  Otile.clear();

  const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short row_group = simd_group_id / WN;
  const short d_half = simd_group_id % WN;
  const short tm = kFragSize * TQ * row_group;
  const short Qs_offset = (tm + sm) * LDQ_tgp + d_half * BDh + sn;
  const short Ks_offset = d_half * BDh * LDK_tgp + sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + d_half * BVh + sn;
  constexpr short Qs_tile_stride = kFragSize;
  constexpr short Ks_tile_stride = kFragSize * LDK_tgp;

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool last_q = !ALIGNED_Q && int(tid.x) == NQ_aligned;
  if (last_q) {
    loader_q.load_safe(short2(BD, qL_rem));
  } else {
    loader_q.load_unsafe();
  }

  constexpr short kRowsPT = decltype(Stile)::kRowsPerThread;
  AccumType max_score[kRowsPT];
  AccumType sum_score[kRowsPT] = {0};
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }
""" + _relative_rows("TQ", "int(tid.x) * BQ + tm + sm", "kFragSize") + r"""
  for (int kb = 0; kb < NK; kb++) {
    if (kb < kb_lo || (kb >= kb_hi && kb < NK - 1)) {
      loader_k.next();
      loader_v.next();
      continue;
    }
    const bool last_k = !ALIGNED_K && kb == NK_aligned;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last_k) {
      loader_k.load_safe(short2(BD, kL_rem));
    } else {
      loader_k.load_unsafe();
    }

    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDh; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      Qtile.template load<T, 1, 1, LDQ_tgp, 1>(&Qs[Qs_offset + dd * Qs_tile_stride]);
      Ktile.template load<T, 1, 1, LDK_tgp, 1>(&Ks[Ks_offset + dd * Ks_tile_stride]);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(Stile, Qtile, Ktile, Stile);
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale;
    }

    using stile_t = decltype(Stile);
    if (last_k) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < stile_t::kTileRows; i++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < stile_t::kTileCols; j++) {
          short col_pos = sn + (j * stile_t::kFragCols);
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
            if ((col_pos + jj) >= kL_rem) {
              Stile.frag_at(i, j)[jj] = Limits<AccumType>::finite_min;
            }
          }
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < stile_t::kTileRows; i++) {
      const int row_pos = tid.x * BQ + tm + sm + (i * stile_t::kFragRows);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < stile_t::kTileCols; j++) {
        const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::MMAFrag_t::kElemsPerFrag; jj++) {
          Stile.frag_at(i, j)[jj] += M_LOG2E_F * relative_logit<T, D_REL, REL_EXTENT, SLIDING, HAS_PAD>(
              rv[i], sink_v[i], proj, row_pos, col_pos + jj, qL, qoff, kL, pad_b, pad_value);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (last_k) {
      loader_v.load_safe(short2(BV, kL_rem));
    } else {
      loader_v.load_unsafe();
    }

    AccumType new_max[kRowsPT];
    AccumType factor[kRowsPT];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = new_max[i];
    }
    AccumType sum_score_tmp[kRowsPT] = {0};
    Stile.template row_reduce<SumOp>(sum_score_tmp);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i] + sum_score_tmp[i];
    }
    Otile.template row_bin_op<MulOp>(factor);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TVh; id++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          if constexpr (BD >= 128) {
            simdgroup_barrier(mem_flags::mem_none);
          }
          const short kk = ik * kFragSize;
          const short dd = id * kFragSize;
          Vtile.template load<T, 1, 1, LDV_tgp, 1>(&Vs[Vs_offset + kk * LDV_tgp + dd]);
          if constexpr (BD >= 128) {
            simdgroup_barrier(mem_flags::mem_none);
          }
          MMAFrag_acc_t::mma(Otile.frag_at(iq, id), Stile.frag_at(iq, ik), Vtile.frag_at(0, 0), Otile.frag_at(iq, id));
        }
      }
    }
    loader_k.next();
    loader_v.next();
  }

  Otile.template row_bin_op<DivOp>(sum_score);
  threadgroup_barrier(mem_flags::mem_none);

  O += (tm + sm) * O_str + d_half * BVh + sn;
  if (last_q) {
    auto dst_tile_dims = short2(BVh - sn, qL_rem - (tm + sm));
    if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0)
      return;
    Otile.template store_safe<T, 1, 1>(O, O_str, dst_tile_dims);
  } else {
    Otile.template store<T, 1, 1>(O, O_str);
  }
"""

_RELATIVE_NAX_SOURCE = _RELATIVE_PROLOGUE + r"""
  const metal::uniform<float> scale2 = make_uniform(scale_in) * make_uniform(1.44269504089f);
  constexpr short kU = 16;
  constexpr int TQ = BQ / (WM * WN * kU);
  constexpr int TD = BD / kU;
  constexpr int TV = BV / kU;
  constexpr short TK = BK / kU;
  using otile_t = NAXTile<AccumType, TQ, TV>;
  otile_t Otile;
  Otile.clear();

  const short tm = kU * TQ * simd_group_id;
  Q += tm * int(q_strides[2]);
  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  constexpr short kRowsPT = otile_t::kRowsPerThread;
  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  const bool is_last_q = int(tid.x) == NQ_aligned;
  const short lim_rows_q = qL_rem - tm;
  const short lim_rows_k = kL_rem;
""" + _relative_rows("kRowsPT", "int(tid.x) * BQ + tm + sm", "otile_t::kFragRowsJump") + r"""
  for (int kb = 0; kb < NK; kb++) {
    if (kb < kb_lo || (kb >= kb_hi && kb < NK - 1)) {
      K += BK * int(k_strides[2]);
      V += BK * int(v_strides[2]);
      continue;
    }
    const int is_last_k = (kb == NK_aligned);
    using stile_t = NAXTile<AccumType, TQ, TK>;
    stile_t Stile;
    Stile.clear();

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
        for (short id = 0; id < TD; id++) {
          NAXTile<T, 1, 1> Qtile;
          NAXTile<T, 2, 1> Ktile;
          const int Q_load_off = iq * kU * int(q_strides[2]) + id * kU;
          const int K_load_off = ik * kU * int(k_strides[2]) + id * kU;
          if (!ALIGNED_Q && is_last_q) {
            Qtile.load_rows(Q + Q_load_off, int(q_strides[2]), lim_rows_q - iq * kU);
          } else {
            Qtile.load(Q + Q_load_off, int(q_strides[2]));
          }
          if (!ALIGNED_K && is_last_k) {
            Ktile.load_rows(K + K_load_off, int(k_strides[2]), lim_rows_k - ik * kU);
          } else {
            Ktile.load(K + K_load_off, int(k_strides[2]));
          }
          stile_t::NAXFrag_t::mma(
              Stile.frag_at(iq, ik), Stile.frag_at(iq, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
              Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= float(scale2);
    }

    if (!ALIGNED_K && is_last_k) {
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const short col_pos = ik * kU + sn;
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = ((col_pos + jj) < kL_rem) ? fg[loc] : Limits<AccumType>::finite_min;
            }
          }
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& fg = Stile.frag_at(iq, ik);
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          const int row = int(tid.x) * BQ + tm + iq * kU + sm + ii * stile_t::kFragRowsJump;
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            fg[ii * stile_t::kFragThrCols + jj] += M_LOG2E_F * relative_logit<T, D_REL, REL_EXTENT, SLIDING, HAS_PAD>(
                rv[iq * stile_t::kFragThrRows + ii], sink_v[iq * stile_t::kFragThrRows + ii], proj,
                row, kb * BK + ik * kU + sn + jj, qL, qoff, kL, pad_b, pad_value);
          }
        }
      }
    }

    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }
    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }
    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);
    simdgroup_barrier(mem_flags::mem_none);

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TV; id += 2) {
        if constexpr (BV == 128) {
          if (id == 4) {
            threadgroup_barrier(mem_flags::mem_none);
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;
          const int V_load_off = ik * kU * int(v_strides[2]) + id * kU;
          if (!ALIGNED_K && is_last_k) {
            Vtile.load_rows(V + V_load_off, int(v_strides[2]), lim_rows_k - ik * kU);
          } else {
            Vtile.load(V + V_load_off, int(v_strides[2]));
          }
          otile_t::NAXFrag_t::mma(
              Otile.frag_at(iq, id), Otile.frag_at(iq, id + 1), Stile.frag_at(iq, ik), metal::false_type{},
              Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
        }
      }
    }
    K += BK * int(k_strides[2]);
    V += BK * int(v_strides[2]);
  }

  threadgroup_barrier(mem_flags::mem_none);
  metal::vec<AccumType, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = 1.f / sum_score[i];
  }
  Otile.template row_bin_op<MulOp>(rcp);

  O += tm * int(O_str);
  if (!ALIGNED_Q && is_last_q) {
    if (lim_rows_q <= 0)
      return;
    Otile.store_rows(O, int(O_str), lim_rows_q);
  } else {
    Otile.store(O, int(O_str));
  }
"""

class _RelativeFamily(NamedTuple):
    reference: str  # the installed mlx header whose kernel the body transcribes
    entry: str
    source: str
    pin: str  # sha256 prefix of that header with its includes inlined; changed headers stay on stock


_RELATIVE_FAMILIES = {
    "steel": _RelativeFamily("steel/attn/kernels/steel_attention.h", "attention", _RELATIVE_STEEL_SOURCE,
                             "0286a619def8d4e2"),
    "nax": _RelativeFamily("steel/attn/kernels/steel_attention_nax.h", "attention_nax", _RELATIVE_NAX_SOURCE,
                           "8bd82e3c7c3b892a"),
}
# mlx serves 8 query rows or fewer with its vector kernels, which are not transcribed.
_RELATIVE_MIN_ROWS = 9
_RELATIVE_HEAD_DIMS = frozenset((64, 96, 128))  # full-attention widths both families instantiate
_RELATIVE_MAX_D_REL = 32  # the per-thread relative rows held in registers
# mlx binds an input under this many elements as constant memory, which its kernel and library names record.
_MLX_CONSTANT_ELEMENTS = 8


class RelativeRoute(NamedTuple):
    family: str
    dtype: mx.Dtype
    block_q: int
    block_k: int
    head_dim: int
    d_rel: int
    extent: int
    sliding: int
    align_q: bool
    align_k: bool
    padded: bool
    constant: tuple  # names of the kernel inputs mlx binds as constant memory


@functools.cache
def _relative_kernel(family):
    from .nax import _mlx_kernel_header

    reference, entry, source, pin = _RELATIVE_FAMILIES[family]
    full, header = _mlx_kernel_header(reference), _mlx_kernel_header(reference, entry)
    if not (full and header) or hashlib.sha256(full.encode()).hexdigest()[:16] != pin:
        return None
    return mx.fast.metal_kernel(
        name = f"unsloth_relative_attention_{family}",
        input_names = ["q", "k", "v", "rel", "proj", "sink", "pad", "pad_value", "geo", "scale_in"],
        output_names = ["out"], header = header + _RELATIVE_COMMON, source = source,
    )


def relative_attention_route(queries, keys, values, rel, proj, sinks, sliding, extent, left_padding):
    """Returns the dispatch class or None; `keys` and `values` hold the zero sink row last."""
    B, H, L, D = queries.shape
    S, dtype, d_rel, kv_heads = keys.shape[2], queries.dtype, rel.shape[3], keys.shape[1]
    # FP32's kernel follows MLX_ENABLE_TF32, which mx.config can change between graph building and evaluation.
    if not (L >= _RELATIVE_MIN_ROWS and D in _RELATIVE_HEAD_DIMS and dtype == mx.bfloat16
            and keys.shape == values.shape == (B, kv_heads, S, D) and H % kv_heads == 0
            and keys.dtype == values.dtype == rel.dtype == proj.dtype == sinks.dtype == dtype
            and d_rel <= _RELATIVE_MAX_D_REL and (left_padding is None or left_padding.dtype == mx.int32)):
        return None
    nax = _stock_runs_nax()
    block_q, block_k = (64, 32) if nax else (32, 32 if D < 128 else 16)
    # mlx compiles a library per template, input dtype and constant-memory input; the rest follow from the fields above.
    operands = {"q": queries, "k": keys, "v": values, "rel": rel, "proj": proj, "sink": sinks, "pad": left_padding}
    constant = tuple(name for name, a in operands.items() if a is not None and a.size < _MLX_CONSTANT_ELEMENTS)
    return RelativeRoute("nax" if nax else "steel", dtype, block_q, block_k, D, d_rel, extent, sliding,
                         L % block_q == 0, S % block_k == 0, left_padding is not None, constant)


def _relative_probe_geometry(route, batch):
    bq, bk = route.block_q, route.block_k
    # Whole key blocks follow the first query block; an unaligned query tail spans both register-row halves.
    rows = max(2 * bq, bq + 2 * bk) + (0 if route.align_q else bq // 2 + 9)
    keys = (-(-(max(route.extent, route.sliding) + bk + rows + 1) // bk) * bk
            + (0 if route.align_k else bk // 2 + 3))
    offset = keys - 1 - rows
    # `pad` keeps its memory space; one padding edge falls mid way through the first key block, the next inside the query rows.
    n = _MLX_CONSTANT_ELEMENTS if route.padded and batch >= _MLX_CONSTANT_ELEMENTS else 2
    padding = tuple(bk // 2 if b % 2 == 0 else offset + rows // 2 + 3 for b in range(n)) if route.padded else ()
    return n, 4, 2, rows, keys, offset, padding


def relative_attention_probe_bytes(route, batch):
    B, H, KV, L, S, _, _ = _relative_probe_geometry(route, batch)
    queries = B * H * L * route.head_dim
    keys = B * KV * S * route.head_dim
    mask = B * H * L * S
    rel, sinks = B * L * H * route.d_rel, B * H * L
    return route.dtype.size * (3 * queries + 2 * keys + 2 * mask + rel + sinks + route.d_rel * route.extent)


def relative_attention_probe(route, batch, proj, scale, reference):
    """Check this build bitwise against stock on blocks and tails a short first call can miss."""
    if _relative_kernel(route.family) is None:
        return None
    B, H, KV, L, S, offset, padding = _relative_probe_geometry(route, batch)
    dtype, D = route.dtype, route.head_dim
    keys = mx.random.split(mx.random.key(0), 5)
    q = mx.random.normal((B, H, L, D), key = keys[0]).astype(dtype)
    k, v = (mx.concatenate([mx.random.normal((B, KV, S - 1, D), key = key).astype(dtype),
                            mx.zeros((B, KV, 1, D), dtype)], axis = 2) for key in keys[1:3])
    rel = (0.3 * mx.random.normal((B, L, H, route.d_rel), key = keys[3])).astype(dtype)
    sinks = mx.random.normal((B, H, L, 1), key = keys[4]).astype(dtype)
    pad = mx.array(padding, mx.int32) if route.padded else None
    if relative_attention_route(q, k, v, rel, proj, sinks, route.sliding, route.extent, pad) != route:
        return False
    out = relative_attention(route, q, k, v, rel, proj, sinks, pad, scale, offset)
    expected = reference(q, k, v, rel, proj, sinks, offset, pad)
    return mx.array_equal(out.view(mx.uint16), expected.view(mx.uint16)).item()


def relative_attention(route, queries, keys, values, rel, proj, sinks, left_padding, scale, offset):
    """Call only with a route from `relative_attention_route`; `sinks` is the mask's last column."""
    kernel = _relative_kernel(route.family)
    if kernel is None:
        return None
    B, H, L, _ = queries.shape
    S, bq, bk = keys.shape[2], route.block_q, route.block_k
    geo = mx.array([L, S, H // keys.shape[1], -(-S // bk), L // bq, S // bk, L % bq, S % bk, H, offset], mx.int32)
    return kernel(
        # Without padding the kernel never reads `pad`, so `geo` fills that slot.
        inputs = [queries, keys, values, rel, mx.contiguous(proj.T), sinks, left_padding if route.padded else geo,
                  mx.array(-1e30, route.dtype), geo, mx.array(scale, mx.float32)],
        template = [("T", route.dtype), ("BQ", bq), ("BK", bk), ("BD", route.head_dim), ("BV", route.head_dim),
                    ("WM", 4), ("WN", 1), ("D_REL", route.d_rel), ("REL_EXTENT", route.extent),
                    ("SLIDING", route.sliding), ("ALIGNED_Q", route.align_q), ("ALIGNED_K", route.align_k),
                    ("HAS_PAD", route.padded)],
        grid = (-(-L // bq) * 32, H * 4, B), threadgroup = (32, 4, 1),
        output_shapes = [(B, L, H, route.head_dim)], output_dtypes = [route.dtype],
    )[0].transpose(0, 2, 1, 3)


# Adapted from MLX Steel `attention_split` and `sdpa_split_reduce` (Copyright © 2024-26 Apple Inc., MIT).
_SPLIT_VERIFY_STEEL_HELPER = r"""
template <typename T, int BQ, int BK, int BD, int WM, int WN, bool ALIGNED_K, bool HAS_WINDOW, bool UNIT_KV, bool HAS_MASK = false>
static void _unsloth_sv_steel_run(
    threadgroup T* KV_smem,
    const device T* q, const constant int* q_shape, const constant int64_t* q_strides,
    const device T* k, const constant int* k_shape, const constant int64_t* k_strides,
    const device T* v, const constant int* v_shape, const constant int64_t* v_strides,
    const constant float& scale_in, const constant int& split_blocks, const constant int& win_size,
    device float* partials, device float* sums, device float* maxs,
    uint3 tid, uint3 tpg, uint simd_lane_id, uint simd_group_id,
    const device bool* tree_mask = nullptr) {
  using namespace mlx::steel;
  typedef float AccumType;
  constexpr short kFragSize = 8;
  constexpr int BV = BD;

  const int H = q_shape[1];
#if TREE_ROWS
  constexpr int qL = TREE_ROWS;
#else
  const int qL = q_shape[2];
#endif
  const int kL = k_shape[2];
  const int gqa = H / k_shape[1];
  const int NK = (kL + BK - 1) / BK;
  const int NK_aligned = kL / BK;
  const int kL_rem = kL % BK;
  const int qL_off = kL - qL;
  const int n_rows = gqa * qL;
  const int row_blocks = (n_rows + BQ - 1) / BQ;

  const int split = tid.x / row_blocks;
  const int blocks = tpg.x / row_blocks;
  const int tq = BQ * (tid.x % row_blocks);
  const int kv_head = tid.y;
  const int batch = tid.z;

  constexpr short padK = 16 / sizeof(T);
  constexpr short padV = 16 / sizeof(T);
  constexpr short LDK_tgp = BK + padK;
  constexpr short LDV_tgp = BV + padV;

  threadgroup T* Ks = KV_smem;
  threadgroup T* Vs = KV_smem;

  const int kb_start = split * split_blocks;
  const int kb_end = min(kb_start + split_blocks, NK);

  const device T* K = k + batch * k_strides[0] + kv_head * k_strides[1] +
      int64_t(kb_start) * BK * k_strides[2];
  const device T* V = v + batch * v_strides[0] + kv_head * v_strides[1] +
      int64_t(kb_start) * BK * v_strides[2];

  constexpr short kThreads = WM * WN * 32;
  constexpr short kLoadThreads =
      kThreads >= 256 ? 256 : (kThreads >= 128 ? 128 : kThreads);
  const bool loads =
      kThreads == kLoadThreads || simd_group_id * 32 < kLoadThreads;

  using KBlockLoader = BlockLoaderT<T, BK, BD, 1, LDK_tgp, 0, kLoadThreads>;
  using VBlockLoader = BlockLoaderT<T, BK, BV, LDV_tgp, 1, 0, kLoadThreads>;
  KBlockLoader loader_k(K, k_strides[2], Ks, simd_group_id, simd_lane_id);
  VBlockLoader loader_v(V, v_strides[2], Vs, simd_group_id, simd_lane_id);

  const AccumType scale = scale_in * M_LOG2E_F;

  using MMAFrag_acc_t = BaseMMAFrag<AccumType, kFragSize, kFragSize>;
  using MMAFrag_in_t = BaseMMAFrag<T, kFragSize, kFragSize>;
  constexpr int TK = BK / kFragSize;
  constexpr int TDh = (BD / kFragSize) / WN;
  constexpr int BDh = BD / WN;
  constexpr int TVh = BV / (kFragSize * WN);
  constexpr int BVh = BV / WN;

  MMATile<T, 1, TK, MMAFrag_in_t> Ktile;
  MMATile<AccumType, 1, TK, MMAFrag_acc_t> Stile;
  MMATile<T, 1, 1, MMAFrag_in_t> Vtile;
  MMATile<AccumType, 1, TVh, MMAFrag_acc_t> Otile;
  MMATile<T, 1, 1, MMAFrag_in_t> Qtiles[TDh];
  Otile.clear();

  const short2 simd_coord = MMAFrag_acc_t::get_coord(simd_lane_id);
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  const short row_group = simd_group_id / WN;
  const short d_half = simd_group_id % WN;
  const short tm = kFragSize * row_group;

  const short Ks_offset = d_half * BDh * LDK_tgp + sm * LDK_tgp + sn;
  const short Vs_offset = sm * LDV_tgp + d_half * BVh + sn;
  constexpr short Ks_tile_stride = kFragSize * LDK_tgp;

  const int row = tq + tm + sm;
  const int r = row % qL;
  const int q_pos = qL_off + r;
  const bool row_valid = TREE_ROWS || row < n_rows;
  const device T* q_src = q + batch * q_strides[0] +
      (kv_head * gqa + row / qL) * q_strides[1] +
      r * q_strides[2] + (d_half * BDh + sn) * q_strides[3];
  STEEL_PRAGMA_UNROLL
  for (short dd = 0; dd < TDh; dd++) {
#if TREE_ROWS
    auto qp = q_src + dd * kFragSize * q_strides[3];
    using Frag = typename MMAFrag_in_t::frag_type;
    Qtiles[dd].frag_at(0, 0) = q_strides[3] == 1
        ? Frag(*(const device packed_vec<T, 2>*)qp) : Frag(qp[0], qp[q_strides[3]]);
#else
    if (row_valid) {
      MMAFrag_in_t::load(
          Qtiles[dd].frag_at(0, 0),
          q_src + dd * kFragSize * q_strides[3],
          q_strides[2],
          q_strides[3]);
    } else {
      Qtiles[dd].frag_at(0, 0) = typename MMAFrag_in_t::frag_type(0);
    }
#endif
  }

  constexpr auto neg_inf = Limits<AccumType>::finite_min;
  AccumType max_score = neg_inf;
  AccumType sum_score = 0;

  for (int kb = kb_start; kb < kb_end; kb++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (UNIT_KV) {
      if (loads) {
        if (!ALIGNED_K && kb == NK_aligned) {
          loader_k.load_safe(short2(BD, kL_rem));
        } else {
          loader_k.load_unsafe();
        }
      }
    } else {
      const int row_lim = (!ALIGNED_K && kb == NK_aligned) ? kL_rem : BK;
      for (int idx = int(simd_group_id) * 32 + int(simd_lane_id); idx < BK * BD; idx += kThreads) {
        const int kr = idx / BD, kd = idx % BD;
        Ks[kd * LDK_tgp + kr] = kr < row_lim ? K[int64_t(kr) * k_strides[2] + int64_t(kd) * k_strides[3]] : T(0);
      }
    }

#if TREE_ROWS
    bool2 visible[TK];
    const device bool* mask_row = tree_mask + (int64_t(batch) * qL + r) * kL;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < TK; ++j) {
      const int column = kb * BK + sn + j * kFragSize;
      visible[j] = column + 1 < kL
          ? bool2(*(const device packed_uchar2*)(mask_row + column))
          : bool2(column < kL && mask_row[column], false);
    }
#endif
    Stile.clear();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_UNROLL
    for (short dd = 0; dd < TDh; dd++) {
      simdgroup_barrier(mem_flags::mem_none);
      Ktile.template load<T, 1, 1, LDK_tgp, 1>(&Ks[Ks_offset + dd * Ks_tile_stride]);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(Stile, Qtiles[dd], Ktile, Stile);
    }

    if constexpr (WN == 2) {
      constexpr int s_xchg_stride = decltype(Stile)::kElemsPerTile * 32;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup AccumType* s_xchg = reinterpret_cast<threadgroup AccumType*>(KV_smem);
      threadgroup AccumType* slot = s_xchg + (row_group * WN + d_half) * s_xchg_stride;
      const short base = short(simd_lane_id) * decltype(Stile)::kElemsPerTile;
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        slot[base + ii] = Stile.elems()[ii];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const threadgroup AccumType* peer = s_xchg + (row_group * WN + 1 - d_half) * s_xchg_stride;
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
        Stile.elems()[ii] += peer[base + ii];
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < decltype(Stile)::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= scale;
    }

#if TREE_ROWS
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < TK; ++j) {
      Stile.frag_at(0, j) = select(float2(neg_inf), Stile.frag_at(0, j), visible[j]);
    }
#else
    using stile_t = decltype(Stile);
    if (!ALIGNED_K && kb == NK_aligned) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < stile_t::kTileCols; j++) {
        short col_pos = sn + (j * stile_t::kFragCols);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
          if ((col_pos + jj) >= kL_rem) {
            Stile.frag_at(0, j)[jj] = neg_inf;
          }
        }
      }
    }

    if (HAS_MASK || (kb + 1) * BK > qL_off + 1) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < stile_t::kTileCols; j++) {
        const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
          const int column = col_pos + jj;
          const bool masked = HAS_MASK ? (column >= kL || !tree_mask[(int64_t(batch) * qL + r) * kL + column]) : q_pos < column;
          if (masked) {
            Stile.frag_at(0, j)[jj] = neg_inf;
          }
        }
      }
    }

    if (HAS_WINDOW && kb * BK < qL_off + qL - win_size) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < stile_t::kTileCols; j++) {
        const int col_pos = kb * BK + sn + (j * stile_t::kFragCols);
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
          if (q_pos - (col_pos + jj) >= win_size) {
            Stile.frag_at(0, j)[jj] = neg_inf;
          }
        }
      }
    }

#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (UNIT_KV) {
      if (loads) {
        if (!ALIGNED_K && kb == NK_aligned) {
          loader_v.load_safe(short2(BV, kL_rem));
        } else {
          loader_v.load_unsafe();
        }
      }
    } else {
      const int row_lim = (!ALIGNED_K && kb == NK_aligned) ? kL_rem : BK;
      for (int idx = int(simd_group_id) * 32 + int(simd_lane_id); idx < BK * BV; idx += kThreads) {
        const int vr = idx / BV, vd = idx % BV;
        Vs[vr * LDV_tgp + vd] = vr < row_lim ? V[int64_t(vr) * v_strides[2] + int64_t(vd) * v_strides[3]] : T(0);
      }
    }

    AccumType new_max = max_score;
    Stile.template row_reduce<MaxOp>(&new_max);
    Stile.template row_bin_op<ExpSubOp>(&new_max);
    AccumType factor = fast::exp2(max_score - new_max);
    max_score = new_max;

    AccumType sum_score_tmp = 0;
    Stile.template row_reduce<SumOp>(&sum_score_tmp);
    sum_score = sum_score * factor + sum_score_tmp;
    if (!TREE_ROWS || kb != kb_start) Otile.template row_bin_op<MulOp>(&factor);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TVh; id++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        simdgroup_barrier(mem_flags::mem_none);
        Vtile.template load<T, 1, 1, LDV_tgp, 1>(&Vs[Vs_offset + ik * kFragSize * LDV_tgp + id * kFragSize]);
        simdgroup_barrier(mem_flags::mem_none);
        MMAFrag_acc_t::mma(Otile.frag_at(0, id), Stile.frag_at(0, ik), Vtile.frag_at(0, 0), Otile.frag_at(0, id));
      }
    }

    if constexpr (UNIT_KV) {
      loader_k.next();
      loader_v.next();
    } else {
      K += int64_t(BK) * k_strides[2];
      V += int64_t(BK) * v_strides[2];
    }
  }

  // Empty rows return zero. MLX 0.33 zeros fully masked boolean rows; 0.32.5's fallback averages V without sinks.
  AccumType keep = (max_score == neg_inf) ? AccumType(0) : AccumType(1);
  sum_score *= keep;
  Otile.template row_bin_op<MulOp>(&keep);

  if (!row_valid) {
    return;
  }

  const int64_t idx = (int64_t(batch) * H + kv_head * gqa) * qL + row;
  if (d_half == 0 && sn == 0) {
    sums[idx * blocks + split] = sum_score;
    maxs[idx * blocks + split] = max_score * M_LN2_F;
  }

  device float* O = partials + (idx * blocks + split) * BD + d_half * BVh + sn;
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TVh; id++) {
#if TREE_ROWS
    *(device packed_float2*)(O + id * kFragSize) = packed_float2(Otile.frag_at(0, id));
#else
    STEEL_PRAGMA_UNROLL
    for (short jj = 0; jj < 2; jj++) {
      O[id * kFragSize + jj] = Otile.frag_at(0, id)[jj];
    }
#endif
  }
}

// Kept noinline outside the UNIT_KV=true hot loop so strided loads do not inflate unit-stride register pressure.
template <typename T, int BQ, int BK, int BD, int WM, int WN, bool ALIGNED_K, bool HAS_WINDOW, bool HAS_MASK = false>
__attribute__((noinline)) static void _unsloth_sv_steel_strided(
    threadgroup T* KV_smem,
    const device T* q, const constant int* q_shape, const constant int64_t* q_strides,
    const device T* k, const constant int* k_shape, const constant int64_t* k_strides,
    const device T* v, const constant int* v_shape, const constant int64_t* v_strides,
    const constant float& scale_in, const constant int& split_blocks, const constant int& win_size,
    device float* partials, device float* sums, device float* maxs,
    uint3 tid, uint3 tpg, uint simd_lane_id, uint simd_group_id,
    const device bool* tree_mask = nullptr) {
  _unsloth_sv_steel_run<T, BQ, BK, BD, WM, WN, ALIGNED_K, HAS_WINDOW, false, HAS_MASK>(
      KV_smem, q, q_shape, q_strides, k, k_shape, k_strides, v, v_shape, v_strides,
      scale_in, split_blocks, win_size, partials, sums, maxs, tid, tpg, simd_lane_id, simd_group_id, tree_mask);
}
"""

_SPLIT_VERIFY_STEEL_SOURCE = r"""
  constexpr short padK = 16 / sizeof(T);
  constexpr short padV = 16 / sizeof(T);
  constexpr short tgp_mem_0 = (BK + padK) * BD;
  constexpr short tgp_mem_1 = BK * (BD + padV);
  constexpr short tgp_mem_s = tgp_mem_0 > tgp_mem_1 ? tgp_mem_0 : tgp_mem_1;
  threadgroup T KV_smem[tgp_mem_s];
  if (k_strides[3] != 1 || v_strides[3] != 1) {
    _unsloth_sv_steel_strided<T, BQ, BK, BD, WM, WN, ALIGNED_K, HAS_WINDOW@MASK_TEMPLATE@>(
        KV_smem, q, q_shape, q_strides, k, k_shape, k_strides, v, v_shape, v_strides,
        scale_in, split_blocks, win_size, partials, sums, maxs,
        threadgroup_position_in_grid, threadgroups_per_grid,
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup@MASK_INPUT@);
    return;
  }
  _unsloth_sv_steel_run<T, BQ, BK, BD, WM, WN, ALIGNED_K, HAS_WINDOW, true@MASK_TEMPLATE@>(
      KV_smem, q, q_shape, q_strides, k, k_shape, k_strides, v, v_shape, v_strides,
      scale_in, split_blocks, win_size, partials, sums, maxs,
      threadgroup_position_in_grid, threadgroups_per_grid,
      thread_index_in_simdgroup, simdgroup_index_in_threadgroup@MASK_INPUT@);
"""

_SPLIT_VERIFY_REDUCE_SOURCE = r"""
  constexpr int BN = 32;
  constexpr int elem_per_thread = D / BN;
  const uint simd_lid = thread_index_in_simdgroup;
  const uint3 tid = threadgroup_position_in_grid;
  const uint3 tpg = threadgroups_per_grid;

  typedef float U;

  const int q_seq_idx = tid.x;
  const int head_idx = tid.y;
  const int batch_idx = tid.z;
  const int64_t row = (int64_t(batch_idx) * tpg.y + head_idx) * tpg.x + q_seq_idx;
  const device float* pp = partials + row * blocks * D + simd_lid * elem_per_thread;
  const device float* sp = sums + row * blocks;
  const device float* mp = maxs + row * blocks;
  device T* op = out + row * D + simd_lid * elem_per_thread;

  U max_score = HAS_SINKS ? static_cast<U>(sinks[head_idx]) : -metal::numeric_limits<U>::max();
  for (int b = simd_lid; b < blocks; b += BN) {
    max_score = max(max_score, mp[b]);
  }
  max_score = simd_max(max_score);

  U sum_exp_score = 0;
  for (int b = simd_lid; b < blocks; b += BN) {
    sum_exp_score += fast::exp(mp[b] - max_score) * sp[b];
  }
  sum_exp_score = simd_sum(sum_exp_score);
  if (HAS_SINKS) {
    sum_exp_score += fast::exp(static_cast<U>(sinks[head_idx]) - max_score);
  }

  U o[elem_per_thread] = {0};
  for (int b = 0; b < blocks; b++) {
    U factor = fast::exp(mp[b] - max_score);
    for (int i = 0; i < elem_per_thread; i++) {
      o[i] += factor * pp[i];
    }
    pp += D;
  }

  U inv = sum_exp_score == 0 ? 0 : 1 / sum_exp_score;
  for (int i = 0; i < elem_per_thread; i++) {
    op[i] = static_cast<T>(o[i] * inv);
  }
"""

# Probabilities are half: rounding them to bfloat raises the output error.
_SPLIT_TREE_NAX_SOURCE = r"""
  using namespace mlx::steel;
  using namespace mpp::tensor_ops;
  constexpr int BK = 32, BQ = 16;
  constexpr float NONE = -metal::numeric_limits<float>::max();
  const int H = q_shape[1], qL = FULL_ROWS ? BQ : q_shape[2], kL = k_shape[2], gqa = H / k_shape[1];
  const int n_rows = gqa * qL, row_blocks = (n_rows + BQ - 1) / BQ;
  const int index = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
  const int split = index / row_blocks, row0 = BQ * (index % row_blocks);
  if (split >= blocks) return;
  const int kv_head = threadgroup_position_in_grid.y, batch = threadgroup_position_in_grid.z;

  constexpr auto score_desc = matmul2d_descriptor(BQ, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto value_desc = matmul2d_descriptor(BQ, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<score_desc, execution_simdgroup> score_op;
  matmul2d<value_desc, execution_simdgroup> value_op;
  auto rows_of = [&](const device T* a, int64_t stride, int from) {
    return tensor((device T*)a + from * stride, extents<int, D, BK>(), array<int, 2>{1, int(stride)});
  };
  const device T* K = k + batch * k_strides[0] + kv_head * k_strides[1];
  const device T* V = v + batch * v_strides[0] + kv_head * v_strides[1];
  auto keys = rows_of(K, k_strides[2], 0);
  auto Q = score_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto S = score_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(Q)>, metal::remove_addrspace_t<decltype(keys)>, float>();
  auto P = value_op.template get_left_input_cooperative_tensor<half, T, float>();
  auto O = value_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(P)>, metal::remove_addrspace_t<decltype(keys)>, float>();

  const device T* q_head = q + batch * q_strides[0] + kv_head * gqa * q_strides[1];
  STEEL_PRAGMA_UNROLL
  for (ushort e = 0; e < Q.get_capacity(); e += 4) {
    const auto at = Q.get_multidimensional_index(e);
    const int row = row0 + at[1];
    vec<T, 4> x(0);
    if (FULL_ROWS || row < n_rows) {
      const device T* loc = q_head + (row / qL) * q_strides[1] + (row % qL) * q_strides[2] + at[0] * q_strides[3];
      if (q_strides[3] == 1) x = *(const device packed_vec<T, 4>*)loc;
      else {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) x[j] = loc[j * q_strides[3]];
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 4; j++) Q[e + j] = x[j];
  }
  STEEL_PRAGMA_UNROLL
  for (ushort e = 0; e < O.get_capacity(); e++) O[e] = 0;

  const short2 coord = BaseNAXFrag::get_coord();
  const int rows[2] = {row0 + coord.y, row0 + coord.y + 8};
  const float scale2 = scale * M_LOG2E_F;
  float2 max_score = NONE, sum_score = 0;
  const int end = min((split + 1) * split_blocks * BK, kL);
  for (int from = split * split_blocks * BK; from < end; from += BK) {
    // The last block starts early and masks the columns the one before it took.
    const int at = min(from, kL - BK);
    auto ks = rows_of(K, k_strides[2], at);
    auto read_mask = [&](short t, short r) {
      const int column = at + 16 * t + coord.x;
      return uchar4(*(const device packed_uchar4*)(tree_mask + (int64_t(batch) * qL + rows[r] % qL) * kL + column));
    };
    uchar4 visible[BK / 16][2];
    if constexpr (FULL_ROWS) {
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < BK / 16; t++) {
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; r++) visible[t][r] = read_mask(t, r);
      }
    }
    score_op.run(Q, ks, S);
    NAXTile<float, 1, BK / 16> s;
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < BK / 16; t++) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        const int column = at + 16 * t + coord.x;
        const bool4 seen = FULL_ROWS ? bool4(visible[t][r]) : rows[r] < n_rows ? bool4(read_mask(t, r)) : bool4(false);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++)
          s.frag_at(0, t)[4 * r + j] = seen[j] && column + j >= from ? S[8 * t + 4 * r + j] * scale2 : NONE;
      }
    }
    float2 new_max = max_score, part = 0;
    s.template row_reduce<MaxOp>(new_max);
    s.template row_bin_op<ExpSubOp>(new_max);
    s.template row_reduce<SumOp>(part);
    const float2 factor = fast::exp2(max_score - new_max);
    sum_score = sum_score * factor + part;
    max_score = new_max;
    if ((!FULL_ROWS || from > split * split_blocks * BK) && simd_any(any(factor != 1.0f))) {
      STEEL_PRAGMA_UNROLL
      for (ushort e = 0; e < O.get_capacity(); e++) O[e] *= factor[int(O.get_multidimensional_index(e)[1]) != coord.y];
    }
    STEEL_PRAGMA_UNROLL
    for (short e = 0; e < BK / 2; e++) P[e] = half(s.frag_at(0, e / 8)[e % 8]);
    auto vs = rows_of(V, v_strides[2], at);
    value_op.run(P, vs, O);
  }

  // Empty rows return zero.
  const int64_t first = (int64_t(batch) * H + kv_head * gqa) * qL;
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < 2; r++) {
    if (coord.x == 0 && rows[r] < n_rows) {
      const int64_t idx = (first + rows[r]) * blocks + split;
      sums[idx] = max_score[r] == NONE ? 0 : sum_score[r];
      maxs[idx] = max_score[r] * M_LN2_F;
    }
  }
  STEEL_PRAGMA_UNROLL
  for (ushort e = 0; e < O.get_capacity(); e += 4) {
    const auto at = O.get_multidimensional_index(e);
    if (!FULL_ROWS && row0 + int(at[1]) >= n_rows) continue;
    float4 out;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 4; j++) out[j] = O[e + j];
    const int64_t offset = ((first + row0 + at[1]) * blocks + split) * D + at[0];
    *(device float4*)(partials + offset) = max_score[int(at[1]) != coord.y] == NONE ? float4(0) : out;
  }
"""

# Trust boundary: the tag holds only while writes go through bound methods; unbound mx.array calls and NumPy buffer writes are out of scope.
class _VerifyWindowMask(mx.array):
    def __init__(self, arr, window, offset, rows):
        super().__init__(arr)
        self._unsloth_window = (window, offset, rows)

    def __setitem__(self, key, value):
        self._unsloth_window = None
        return super().__setitem__(key, value)


def _bind_array_inplace(cls, wrap, *, include_setitem = False):
    for op in dir(mx.array):
        if (include_setitem and op == "__setitem__") or (
                op.startswith("__i") and op.endswith("__") and op not in _NON_INPLACE_I_DUNDERS):
            parent = getattr(mx.array, op, None)
            if callable(parent):
                setattr(cls, op, wrap(parent))


def _mask_inplace(parent):
    def _inplace(self, other):
        self._unsloth_window = None
        return parent(self, other)
    return _inplace


_NON_INPLACE_I_DUNDERS = frozenset(("__init__", "__init_subclass__", "__index__", "__int__", "__invert__", "__iter__"))
_bind_array_inplace(_VerifyWindowMask, _mask_inplace)


class _BatchArray(mx.array):
    __slots__ = ()

    def __getitem__(self, key):
        out = super().__getitem__(key)
        if (isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis and type(key[1]) is slice
                and all(v is None or type(v) is int for v in (key[1].start, key[1].stop, key[1].step))
                and self.ndim and key[1].indices(self.shape[-1]) == (0, self.shape[-1], 1)
                and (decode := _BATCH_DECODE.get()) is not None and id(self) in decode.masks):
            out.__class__ = _BatchArray
            decode.masks[id(out)] = (out, *decode.masks[id(self)][1:])
        return out


def _array_write(write):
    def invalidate(self, *args):
        self.__class__ = mx.array
        return write(self, *args)
    return invalidate


_bind_array_inplace(_BatchArray, _array_write, include_setitem = True)


_SPLIT_VERIFY_HEAD_DIMS = frozenset((64, 128, 256))
_SPLIT_VERIFY_MAX_ROWS = 16
_SPLIT_VERIFY_FULL_MIN_KEYS = 256
_SPLIT_VERIFY_SHORT_MQA_MAX_KEYS = 1024
SPLIT_VERIFY_PROBE_KEY = "split_verify_steel:" + hashlib.sha256(
    (_SPLIT_VERIFY_STEEL_HELPER + _SPLIT_VERIFY_STEEL_SOURCE + _SPLIT_VERIFY_REDUCE_SOURCE).encode()).hexdigest()[:12]


@functools.cache
def _split_verify_kernels(masked = False, tree_rows = 0):
    from .nax import _mlx_kernel_header

    if not mx.metal.is_available():
        return None
    header = _mlx_kernel_header("steel/attn/kernels/steel_attention.h", "attention")
    if not header:
        return None
    source = _SPLIT_VERIFY_STEEL_SOURCE.replace("@MASK_TEMPLATE@", ", true" if masked else "")
    source = source.replace("@MASK_INPUT@", ", tree_mask" if masked else "")
    return (
        mx.fast.metal_kernel(
            name = "unsloth_split_verify_attention_steel" + (f"_tree{tree_rows}" if tree_rows else ""),
            input_names = ["q", "k", "v", "scale_in", "split_blocks", "win_size"] + (["tree_mask"] if masked else []),
            output_names = ["partials", "sums", "maxs"],
            header = header + f"\n#define TREE_ROWS {tree_rows}\n" + _SPLIT_VERIFY_STEEL_HELPER, source = source,
            ensure_row_contiguous = False,
        ),
        mx.fast.metal_kernel(
            name = "unsloth_split_verify_attention_reduce",
            input_names = ["partials", "sums", "maxs", "sinks", "blocks"],
            output_names = ["out"], source = _SPLIT_VERIFY_REDUCE_SOURCE,
        ),
    )


# Measured on NAX: fewer rows or keys, other head widths and FP16 (1.5 times the error) do better on the Steel kernel.
_SPLIT_TREE_NAX_MIN_ROWS, _SPLIT_TREE_NAX_MIN_KEYS, _SPLIT_TREE_NAX_HEAD_DIM = 8, 2048, 128
_SPLIT_TREE_NAX_BLOCKS, _SPLIT_TREE_NAX_SIMDGROUPS = 8, 8
SPLIT_TREE_NAX_PROBE_KEY = "split_tree_nax:" + hashlib.sha256(
    (_SPLIT_TREE_NAX_SOURCE + _SPLIT_VERIFY_REDUCE_SOURCE).encode()).hexdigest()[:12]


@functools.cache
def _split_tree_nax_kernel():
    from .nax import _mlx_kernel_header

    header = _mlx_kernel_header("steel/attn/kernels/steel_attention_nax.h", "attention_nax")
    return header and mx.fast.metal_kernel(
        name = "unsloth_split_tree_attention_nax",
        input_names = ["q", "k", "v", "scale", "split_blocks", "blocks", "tree_mask"],
        output_names = ["partials", "sums", "maxs"], header = header, source = _SPLIT_TREE_NAX_SOURCE,
        ensure_row_contiguous = False,
    )


_SPLIT_VERIFY_PROBE = None
_SPLIT_VERIFY_PROBE_LOCK = Lock()


def split_verify_attention_available():
    """Whether Steel split-K attention can build on the current Metal device."""
    return mx.metal.is_available() and mx.default_device() == mx.gpu and _split_verify_kernels() is not None


def split_verify_attention_ready():
    global _SPLIT_VERIFY_PROBE
    if _SPLIT_VERIFY_PROBE is None:
        if not mlx_setting("MLX_METAL_RUNTIME_COMPILE", 1):
            return False
        with _SPLIT_VERIFY_PROBE_LOCK:
            if _SPLIT_VERIFY_PROBE is None:
                _SPLIT_VERIFY_PROBE = nax.kernel_probe_passed(
                    SPLIT_VERIFY_PROBE_KEY, __name__, "probe_split_verify_steel", lambda: True,
                )
    return _SPLIT_VERIFY_PROBE


_SPLIT_TREE_PROBES = {}


def split_tree_attention_ready(rows = 8):
    if (os.environ.get("UNSLOTH_MLX_SPLIT_VERIFY_ATTENTION", "1") == "0"
            or not mlx_setting("MLX_METAL_RUNTIME_COMPILE", 1)
            or not split_verify_attention_available() or not split_verify_attention_ready()):
        return False
    key, probe = (":tree", "probe_split_tree_attention") if rows <= 8 else (":tree16", "probe_wide_split_tree_attention")
    if key not in _SPLIT_TREE_PROBES:
        with _SPLIT_VERIFY_PROBE_LOCK:
            if key not in _SPLIT_TREE_PROBES:
                _SPLIT_TREE_PROBES[key] = nax.kernel_probe_passed(SPLIT_VERIFY_PROBE_KEY + key, __name__, probe, lambda: True)
                if nax.nax_available() and ":nax" not in _SPLIT_TREE_PROBES:
                    _SPLIT_TREE_PROBES[":nax"] = nax.kernel_probe_passed(
                        SPLIT_TREE_NAX_PROBE_KEY, __name__, "probe_split_tree_nax", lambda: _split_tree_nax_kernel() is not None)
    return _SPLIT_TREE_PROBES[key]


def _split_tree_nax_serves(dtype, dim, rows, keys):
    return (dtype == mx.bfloat16 and dim == _SPLIT_TREE_NAX_HEAD_DIM
            and rows >= _SPLIT_TREE_NAX_MIN_ROWS and keys >= _SPLIT_TREE_NAX_MIN_KEYS
            and _SPLIT_TREE_PROBES.get(":nax", False) and nax.nax_available())


def split_batch_pays(batch, dtype, dim, rows, keys):
    return (rows > 8 or batch * rows <= 16 or not nax.nax_available() or _split_tree_nax_serves(dtype, dim, rows, keys))


def probe_wide_split_tree_attention():
    probe_split_tree_attention(_SPLIT_VERIFY_MAX_ROWS)


def probe_split_tree_nax():
    for rows, length in ((8, 2055), (16, 2080)):
        q, k, v = [mx.random.normal(shape, key = key).astype(mx.bfloat16)
                   for shape, key in zip(((2, 32, rows, 128), *[(2, 2, length, 128)] * 2), mx.random.split(mx.random.key(rows), 3))]
        mask = mx.arange(length)[None] <= mx.arange(rows)[:, None] + length - rows
        mask = mx.stack([mask, mask[::-1]])
        got = _split_tree_nax(q, k, v, 128 ** -0.5, mask).astype(mx.float32)
        with mx.stream(mx.cpu):
            ref = _NATIVE_SDPA(*(x.astype(mx.float32) for x in (q, k, v)), scale = 128 ** -0.5, mask = mask[:, None])
        assert mx.allclose(got, ref, atol = 0.002, rtol = 0.012).item(), rows


def probe_split_tree_attention(rows = 8):
    for dtype in (mx.bfloat16, mx.float16):
        shapes = ((2, 32, rows, 128), (2, 2, 271 + rows, 128), (2, 2, 271 + rows, 128))
        q, k, v = [mx.random.normal(shape, key = key).astype(dtype)
                   for shape, key in zip(shapes, mx.random.split(mx.random.key(99), 3))]
        prefix = mx.arange(271)[None] > mx.arange(rows)[:, None] + 235
        mask = mx.concatenate([prefix, mx.eye(rows, dtype = mx.bool_) | (mx.arange(rows)[None] == 0)], axis = -1)
        mask = mx.stack([mask, mask[::-1]])
        scale = 128 ** -0.5
        got = split_verify_attention(q, k, v, scale, mask = mask)
        with mx.stream(mx.cpu):
            ref = _NATIVE_SDPA(q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), scale = scale, mask = mask[:, None])
        assert mx.allclose(got.astype(mx.float32), ref, atol = 0.008, rtol = 0.012).item(), dtype


def _needs_full_causal_split(queries, keys, sinks):
    rows, head_dim = queries.shape[-2:]
    kv_heads, key_count = keys.shape[1:3]
    if rows > 8:
        return key_count >= _SPLIT_VERIFY_FULL_MIN_KEYS
    # Stock wins on long sinkless D=256 MQA once each KV head spans more than two 32-row tiles.
    if (sinks is None
            and head_dim == 256
            and kv_heads == 1
            and rows * queries.shape[1] > 64
            and key_count > _SPLIT_VERIFY_SHORT_MQA_MAX_KEYS):
        return False
    return not _vector_kernel_exists(
        queries, (keys,), head_dim, head_dim, queries.dtype, "causal", sinks,
    )


def split_verify_attention_supported(queries, keys, values, *, window_size = -1, sinks = None):
    """Whether `split_verify_attention` covers these `[B, H, L, D]` arrays."""
    if not all(isinstance(x, mx.array) and x.ndim == 4 for x in (queries, keys, values)):
        return False
    B, H, L, D = queries.shape
    HKV, S = keys.shape[1], keys.shape[2]
    return (B >= 1 and 2 <= L <= min(_SPLIT_VERIFY_MAX_ROWS, S) and D in _SPLIT_VERIFY_HEAD_DIMS and D % 32 == 0
            and keys.shape == values.shape and keys.shape[0] == B and keys.shape[3] == D
            and H >= HKV > 0 and H % HKV == 0
            and queries.dtype in (mx.bfloat16, mx.float16) and queries.dtype == keys.dtype == values.dtype
            and (window_size == -1 or (type(window_size) is int and window_size > 0))
            and (sinks is None or (isinstance(sinks, mx.array) and sinks.ndim == 1 and sinks.shape[0] == H
                                   and sinks.dtype == queries.dtype))
            and split_verify_attention_available())


def _split_verify_row_groups(rows):
    return 4 if rows > 16 else (2 if rows > 8 else 1)


def _split_verify_tiles(q_shape, k_shape, window_size):
    B, H, qL, D = q_shape
    HKV, kL = k_shape[1:3]
    min_k = max(0, kL - qL - window_size + 1) if window_size > 0 else 0
    n_rows = H // HKV * qL
    bk = 16 if D == 256 else 32
    wm = _split_verify_row_groups(n_rows)
    bq = wm * 8
    row_blocks = (n_rows + bq - 1) // bq
    key_tiles = (kL - min_k + bk - 1) // bk
    blocks = max(1, min(key_tiles, 32, -(-128 // (B * HKV * row_blocks))))
    split_blocks = (key_tiles + blocks - 1) // blocks
    blocks = (key_tiles + split_blocks - 1) // split_blocks
    return min_k, bk, wm, row_blocks, split_blocks, blocks


def _split_verify_reduce(outputs, queries, sinks, blocks):
    B, H, qL, D = queries.shape
    return _split_verify_kernels()[1](
        inputs = [*outputs, outputs[0] if sinks is None else sinks.astype(mx.float32), blocks],
        template = [("T", queries.dtype), ("D", D), ("HAS_SINKS", sinks is not None)],
        grid = (qL * 32, H, B), threadgroup = (32, 1, 1),
        output_shapes = [(B, H, qL, D)], output_dtypes = [queries.dtype],
    )[0]


def _split_mask(mask, batch, rows, keys):
    # Both kernels index a full plane per request, including for a shared tree mask.
    if mask.shape != (batch, rows, keys):
        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask.squeeze(1)
        mask = mx.broadcast_to(mask, (batch, rows, keys))
    return mx.contiguous(mask)


def _split_tree_nax(queries, keys, values, scale, mask):
    B, H, qL, D = queries.shape
    HKV, kL = keys.shape[1:3]
    row_blocks, key_blocks = -(-(H // HKV * qL) // 16), -(-kL // 32)
    split_blocks = -(-key_blocks // min(_SPLIT_TREE_NAX_BLOCKS, key_blocks))
    blocks = -(-key_blocks // split_blocks)
    threads, cells = 32 * _SPLIT_TREE_NAX_SIMDGROUPS, B * H * qL * blocks
    outputs = _split_tree_nax_kernel()(
        inputs = [queries, keys, values, float(scale), split_blocks, blocks, _split_mask(mask, B, qL, kL)],
        template = [("T", queries.dtype), ("D", D), ("FULL_ROWS", qL == 16)],
        grid = (-(-row_blocks * blocks // _SPLIT_TREE_NAX_SIMDGROUPS) * threads, HKV, B), threadgroup = (threads, 1, 1),
        output_shapes = [(cells * D,), (cells,), (cells,)], output_dtypes = [mx.float32] * 3,
    )
    return _split_verify_reduce(outputs, queries, None, blocks)


def split_tree_attention(queries, keys, values, scale, mask):
    """`split_verify_attention` under each request's boolean mask over a cache's own rows: the NAX kernel needs unit feature strides."""
    if _split_tree_nax_serves(queries.dtype, keys.shape[3], queries.shape[2], keys.shape[2]):
        return _split_tree_nax(queries, keys, values, scale, mask)
    rows = _split_tree_steel_rows(queries, keys, mask) if queries.dtype == keys.dtype == values.dtype else 0
    return split_verify_attention(queries, keys, values, scale, mask = mask, tree_rows = rows)


def probe_split_tree_steel(signatures, *, compare = True):
    for dtype, rows, dim, wm in signatures:
        dtype = getattr(mx, dtype)
        heads = math.lcm(wm * 8, rows) // rows
        bk = 16 if dim == 256 else 32
        q = mx.ones((1, heads, rows, dim), dtype)
        for length in (2 * bk, 2 * bk + 1):
            k = mx.ones((1, 1, length, dim), dtype)
            v = mx.broadcast_to(mx.arange(length).astype(dtype)[None, None, :, None], k.shape)
            mask = mx.arange(length)[None] <= length - rows + mx.arange(rows)[:, None]
            out = split_verify_attention(q, k, v, dim ** -0.5, mask = mask, tree_rows = rows)
            mx.eval(out)
            if compare:
                base = split_verify_attention(q, k, v, dim ** -0.5, mask = mask)
                assert mx.array_equal(out.view(mx.uint16), base.view(mx.uint16)).item()


def _split_tree_steel_rows(queries, keys, mask):
    batch, heads, rows, dim = queries.shape
    mask_shape = (rows, keys.shape[2])
    if (mask is None or mask.dtype != mx.bool_ or mask.size < 8 or nax.nax_available()
            or (mask.shape != (batch, *mask_shape) and (batch != 1 or mask.shape != mask_shape))):
        return 0
    grouped_rows = heads // keys.shape[1] * rows
    wm = _split_verify_row_groups(grouped_rows)
    if grouped_rows % (8 * wm):
        return 0
    signature = (str(queries.dtype).rsplit(".", 1)[-1], rows, dim, wm)
    return rows if _tree_pipeline_ready(probe_split_tree_steel, SPLIT_VERIFY_PROBE_KEY, signature) else 0


def split_verify_attention(queries, keys, values, scale, *, window_size = -1, sinks = None, mask = None, tree_rows = 0):
    """Fused split-K multi-row causal or causal-sliding-window attention."""
    if mask is not None:
        window_size = -1
    first = _split_verify_kernels(mask is not None, tree_rows)[0]
    B, H, qL, D = queries.shape
    HKV = keys.shape[1]
    min_k, bk, wm, row_blocks, split_blocks, blocks = _split_verify_tiles(queries.shape, keys.shape, window_size)
    if min_k:
        keys, values = keys[:, :, min_k:, :], values[:, :, min_k:, :]
    kL = keys.shape[2]
    has_window = window_size > 0 and kL > window_size
    bq, wn = wm * 8, (1 if D == 64 else 2)
    inputs = [queries, keys, values, float(scale), split_blocks, window_size if has_window else 0]
    if mask is not None:
        inputs.append(_split_mask(mask, B, qL, kL))
    outputs = first(
        inputs = inputs,
        template = [("T", queries.dtype), ("BQ", bq), ("BK", bk), ("BD", D), ("WM", wm), ("WN", wn),
                    ("ALIGNED_K", kL % bk == 0), ("HAS_WINDOW", has_window)],
        grid = (blocks * row_blocks * 32, HKV * wm, B * wn), threadgroup = (32, wm, wn),
        output_shapes = [(B * H * qL * blocks * D,), (B * H * qL * blocks,), (B * H * qL * blocks,)],
        output_dtypes = [mx.float32, mx.float32, mx.float32],
    )
    return _split_verify_reduce(outputs, queries, sinks, blocks)


def _split_verify_sdpa(q, k, v, scale, mask, sinks):
    from .inference import _transformed
    from .utils import mlx_training_patches_active

    if (os.environ.get("UNSLOTH_MLX_SPLIT_VERIFY_ATTENTION", "1") == "0"
            or not mlx_setting("MLX_METAL_RUNTIME_COMPILE", 1)
            or mlx_training_patches_active()):
        return None
    tagged = isinstance(mask, _VerifyWindowMask)
    window = -1
    if tagged:
        if mask._unsloth_window is None:
            return None
        window, offset, rows = mask._unsloth_window
        if (q.ndim != 4 or k.ndim != 4 or q.shape[-2] != rows
                or k.shape[-2] != offset + rows or k.shape[-2] <= window):
            return None
    if (not split_verify_attention_supported(q, k, v, window_size = window, sinks = sinks)
            or (not tagged and not _needs_full_causal_split(q, k, sinks))
            or _split_verify_tiles(q.shape, k.shape, window)[-1] == 1
            or _transformed(q, k, v, {"scale": scale, "mask": mask, "sinks": sinks}, check_untraced_grad = False)
            or not split_verify_attention_ready()):
        return None
    return split_verify_attention(q, k, v, scale, window_size = window, sinks = sinks)


def probe_split_verify_steel():
    """Subprocess probe: compile and check sliding-window and causal split verify kernels against FP32."""
    for dtype in (mx.bfloat16, mx.float16):
        for D, H, HKV in ((64, 16, 4), (128, 32, 2), (256, 16, 2)):
            scale = D ** -0.5
            k = mx.random.normal((1, HKV, 140, D), key = mx.random.key(D + 1)).astype(dtype)
            v = mx.random.normal((1, HKV, 140, D), key = mx.random.key(D + 2)).astype(dtype)
            q = mx.random.normal((1, H, 12, D), key = mx.random.key(D + 3)).astype(dtype)
            sinks = mx.random.normal((H,), key = mx.random.key(D + 4)).astype(dtype)
            for win, sink in ((64, None), (-1, sinks)):
                got = split_verify_attention(q, k, v, scale, window_size = win, sinks = sink)
                with mx.stream(mx.cpu):
                    kf, vf = (mx.repeat(x.astype(mx.float32), H // HKV, axis = 1) for x in (k, v))
                    s = (q.astype(mx.float32) @ kf.swapaxes(-1, -2)) * scale
                    r, c = (mx.arange(12) + 128)[:, None], mx.arange(140)[None, :]
                    mask = (c <= r) & ((r - c) < win) if win > 0 else (c <= r)
                    s = mx.where(mask, s, -mx.inf)
                    if sink is not None:
                        s = mx.concatenate([s, mx.broadcast_to(sink.astype(mx.float32)[None, :, None, None], (1, H, 12, 1))], axis = -1)
                        want = mx.softmax(s, axis = -1)[..., :-1] @ vf
                    else:
                        want = mx.softmax(s, axis = -1) @ vf
                err = mx.abs(got.astype(mx.float32) - want).max().item()
                assert err <= 0.02 * mx.abs(want).max().item(), (dtype, D, win, err)
                if D == 128 and win == 64:
                    kt, vt = (mx.contiguous(x.swapaxes(-1, -2)).swapaxes(-1, -2) for x in (k, v))
                    got_s = split_verify_attention(q, kt, vt, scale, window_size = win)
                    err_s = mx.abs(got_s.astype(mx.float32) - want).max().item()
                    assert err_s <= 0.02 * mx.abs(want).max().item(), (dtype, "strided", err_s)


_BANDED_MASK_T1_TG = 256
_BANDED_MASK_T1_H_TILE = 4
_BANDED_MASK_T1_MAX_D_REL = 32
_BANDED_MASK_T1_SOURCE = r"""
  const int B = rel_shape[0];
  const int H = rel_shape[2];
  const int S = geo[0];
  const int q_offset = geo[1];
  const int S1 = S + 1;
  const uint bh_blk = threadgroup_position_in_grid.z;
  const int h_blocks = (H + H_TILE - 1) / H_TILE;
  const int b = (int)bh_blk / h_blocks;
  const int h0 = ((int)bh_blk % h_blocks) * H_TILE;
  const int h_cnt = min((int)H_TILE, H - h0);
  const int lid = (int)thread_position_in_threadgroup.x;
  const int64_t j_tg_lo = (int64_t)threadgroup_position_in_grid.x * TG;
  const int64_t j_tg_hi = min(j_tg_lo + (int64_t)TG - 1, (int64_t)S - 1);
  const int active_extent = (SLIDING > 0 && SLIDING < REL_EXTENT) ? (int)SLIDING : (int)REL_EXTENT;
  const int band_lo = max(0, q_offset - active_extent + 1);
  const bool touches_band = (j_tg_lo <= (int64_t)q_offset) && (j_tg_hi >= (int64_t)band_lo);

  threadgroup float r_smem[H_TILE * D_REL];
  if (touches_band) {
    for (int idx = lid; idx < h_cnt * D_REL; idx += TG) {
      int lh = idx / D_REL;
      int d = idx % D_REL;
      int64_t rbase = (int64_t)b * rel_strides[0] + (int64_t)(h0 + lh) * rel_strides[2]
                      + (int64_t)d * rel_strides[3];
      r_smem[idx] = (float)rel[rbase];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int64_t j64 = j_tg_lo + lid;
  if (j64 >= (int64_t)S1) return;
  const int j = (int)j64;
  const int pad_b = HAS_PAD ? pad[(int64_t)b * pad_strides[0]] : 0;
  const size_t base_bh = (size_t)b * H + (size_t)h0;

  if (j == S) {
    for (int lh = 0; lh < h_cnt; ++lh) {
      out[(base_bh + lh) * (size_t)S1 + (size_t)j] =
          sink[(int64_t)b * sink_strides[0] + (int64_t)(h0 + lh) * sink_strides[1]];
    }
  } else if (HAS_PAD && j < pad_b) {
    const T v = (T)(-1e30f);
    for (int lh = 0; lh < h_cnt; ++lh) out[(base_bh + lh) * (size_t)S1 + (size_t)j] = v;
  } else {
    const int dist = q_offset - j;
    if (dist < 0 || (SLIDING > 0 && dist >= (int)SLIDING)) {
      const T v = (T)(-1e30f);
      for (int lh = 0; lh < h_cnt; ++lh) out[(base_bh + lh) * (size_t)S1 + (size_t)j] = v;
    } else if (dist < (int)REL_EXTENT) {
      float pv[D_REL];
      const int64_t p_s0 = proj_strides[0];
      const int64_t p_col = (int64_t)dist * proj_strides[1];
      for (uint d = 0; d < D_REL; ++d) {
        pv[d] = (float)proj[(int64_t)d * p_s0 + p_col];
      }
      for (int lh = 0; lh < h_cnt; ++lh) {
        float acc = 0.0f;
        const threadgroup float* rp = r_smem + lh * D_REL;
        for (uint d = 0; d < D_REL; ++d) acc += rp[d] * pv[d];
        out[(base_bh + lh) * (size_t)S1 + (size_t)j] = (T)acc;
      }
    } else {
      const T v = (T)0;
      for (int lh = 0; lh < h_cnt; ++lh) out[(base_bh + lh) * (size_t)S1 + (size_t)j] = v;
    }
  }
"""


@functools.cache
def _banded_mask_t1_kernel():
    return mx.fast.metal_kernel(
        name = "unsloth_banded_mask_t1",
        input_names = ["rel", "proj", "sink", "pad", "geo"],
        output_names = ["out"],
        source = _BANDED_MASK_T1_SOURCE,
        ensure_row_contiguous = False,
    )


def banded_mask_with_sink(rel, proj, sinks, offset, size, sliding, extent, left_padding):
    B, _, H, d_rel = rel.shape
    tg, h_tile = _BANDED_MASK_T1_TG, _BANDED_MASK_T1_H_TILE
    geo = mx.array([size, offset], mx.int32)
    padded = left_padding is not None
    return _banded_mask_t1_kernel()(
        inputs = [rel, proj, sinks, left_padding if padded else geo, geo],
        template = [("T", rel.dtype), ("D_REL", d_rel), ("REL_EXTENT", extent), ("SLIDING", sliding),
                    ("HAS_PAD", padded), ("TG", tg), ("H_TILE", h_tile)],
        grid = (((size + 1 + tg - 1) // tg) * tg, 1, B * ((H + h_tile - 1) // h_tile)),
        threadgroup = (tg, 1, 1),
        output_shapes = [(B, H, 1, size + 1)],
        output_dtypes = [rel.dtype],
    )[0]
