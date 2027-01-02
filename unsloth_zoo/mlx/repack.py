# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


from __future__ import annotations

import ast
import copy
import functools
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import re
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from types import FunctionType, SimpleNamespace
from typing import NamedTuple
from weakref import WeakValueDictionary, ref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from . import matmul, nax
from .generate import _PACKED_DECODE_BYTES

# Lock order: conversion, projection dtype, projection storage, publication.
conversion_lock = RLock()
STOCK_FIELDS = ("weight", "scales", "biases")
_tiles = WeakValueDictionary()


def holds_layouts(fn):
    @functools.wraps(fn)
    def held(*args, **kwargs):
        with conversion_lock:
            return fn(*args, **kwargs)

    return held


def track_tile(tile):
    _tiles[id(tile)] = tile


def has_tiles():
    # A replayed model.state write can drop every tracked tile while packed modules stay live.
    return bool(_tiles or _live)


def stock_dtypes(metadata):
    import mlx.core as mx

    return mx.uint32, metadata, metadata


def _restore(module):
    if isinstance(module, RepackedProjection):
        module._to_stock()


class RepackedProjection:
    __slots__ = ()

    def __contains__(self, name):
        return name in STOCK_FIELDS or dict.__contains__(self, name)

    def __getitem__(self, name):
        if name in STOCK_FIELDS and (borrow := getattr(self, "borrow", None)) is not None:
            return borrow((name,))[0]
        return dict.__getitem__(self, name)

    def get(self, name, default = None):
        return self[name] if name in STOCK_FIELDS else dict.get(self, name, default)

    def __setitem__(self, name, value):
        with conversion_lock:
            _restore(self)
            dict.__setitem__(self, name, value)

    def __delitem__(self, name):
        with conversion_lock:
            _restore(self)
            dict.__delitem__(self, name)

    def pop(self, name, *default):
        if name in STOCK_FIELDS or name == getattr(self, "_repacked_key", None):
            with conversion_lock:
                _restore(self)
                return dict.pop(self, name, *default)
        return dict.pop(self, name, *default)

    def popitem(self):
        with conversion_lock:
            _restore(self)
            return dict.popitem(self)

    def clear(self):
        with conversion_lock:
            _restore(self)
            dict.clear(self)

    def setdefault(self, name, default = None):
        if name not in self:
            self[name] = default
        return self[name]

    def __ior__(self, other):
        for name, value in dict(other).items():
            self[name] = value
        return self


class FrozenFields(set):
    def __init__(self, module, key):
        super().__init__(module._no_grad)
        self.module = ref(module)
        self.key = key

    def update(self, keys):
        keys = tuple(keys)
        super().update(keys, STOCK_FIELDS if self.key in keys else ())

    def clear(self):
        with conversion_lock:
            module = self.module()
            _restore(module)
            set.clear(module._no_grad)

    def difference_update(self, keys):
        keys = tuple(keys)
        if not any(k in (*STOCK_FIELDS, self.key) for k in keys):
            return super().difference_update(keys)
        with conversion_lock:
            module = self.module()
            _restore(module)
            fields = STOCK_FIELDS if self.key in keys else ()
            set.difference_update(module._no_grad, (*keys, *fields))


def validate_tile(name, tile, value):
    import mlx.core as mx

    if not isinstance(value, mx.array) or (value.dtype, value.shape) != (tile.dtype, tile.shape):
        raise ValueError(f"{name} must stay a {tile.dtype} array of shape {tile.shape}")
    track_tile(value)


def copy_projection(projection, memo, omit):
    clone = dict.__new__(type(projection))
    if memo is not None:
        memo[id(projection)] = clone
    dup = (lambda value: value) if memo is None else (lambda value: copy.deepcopy(value, memo))
    vars(clone).update({k: dup(v) for k, v in vars(projection).items() if k not in omit and k != "_no_grad"})
    dict.update(clone, {k: dup(v) for k, v in dict.items(projection) if k not in omit})
    vars(clone)["_no_grad"] = projection._no_grad
    vars(clone)["_no_grad"] = FrozenFields(clone, projection._repacked_key)
    track_tile(dict.__getitem__(clone, projection._repacked_key))
    return clone


def restore_draft(model):
    with conversion_lock:
        if has_tiles() and hasattr(model, "named_modules"):
            for _, module in model.named_modules():
                if vars(module).get("_unsloth_repacked_draft"):
                    _restore(module)


def restore_model(model, *, include_shared=False):
    with conversion_lock:
        if has_tiles() and hasattr(model, "named_modules"):
            draft = vars(model).get("_unsloth_repacked_draft_owner", False)
            for _, module in model.named_modules():
                if include_shared or not draft or not vars(module).get("_unsloth_repacked_target"):
                    _restore(module)
            if not draft:
                drafters = inference._fast_verify_state(model).get("_unsloth_repacked_drafters", [])
                while drafters:
                    if (packed := drafters[-1]()) is not None:
                        restore_draft(packed)
                    drafters.pop()

_SMALL_ROWS_COMMON = """
    constexpr int WORDS = GS * BITS / 32, BLOCK = 32 * (WORDS + 1);
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int K = x_shape[1], G = K / GS, N = w_shape[0];
"""

# Stock qmv_fast's lanes and arithmetic, four rows per simdgroup.
_SMALL_ROWS_QMV = """
    constexpr int VPT = get_pack_factor<BITS, 32>() * (BITS == 2 ? 1 : 2), SPAN = 32 * VPT;
    const uint n0 = (threadgroup_position_in_grid.x * NSG + sg) * 4;
    const device uint* tile = w + ulong(n0 / 32) * G * BLOCK;
    const uint start = lane * VPT, code = n0 % 32 * WORDS * 4 + start % GS * BITS / 8;
    const device T* xs = x + start;
    float result[4] = {};
    _Pragma("unroll 2") for (int k = 0; k < K; k += SPAN) {
        const device uint* block = tile + (k + start) / GS * BLOCK;
        const device T* coeff = (const device T*)(block + 32 * WORDS) + n0 % 32;
        const device uchar* codes = (const device uchar*)block + code;
        float xt[VPT];
        const float sum = load_vector<T, float, VPT, BITS>(xs + k, xt);
        _Pragma("unroll") for (int r = 0; r < 4; ++r)
            result[r] += qdot<float, VPT, BITS>(codes + r * WORDS * 4, xt, coeff[r], coeff[32 + r], sum);
    }
    _Pragma("unroll") for (int r = 0; r < 4; ++r) {
        const float total = simd_sum(result[r]);
        if (lane == 0) y[n0 + r] = T(total);
    }
"""

# Stock qmv_wide's lanes and arithmetic: eight lanes share a row, each takes every eighth group.
_SMALL_ROWS_WIDE = """
    constexpr int CHUNKS = (M + CH - 1) / CH;
    const uint tg = threadgroup_position_in_grid.x, v0 = tg % CHUNKS * CH;
    const uint k_lane = lane % 8, n = (tg / CHUNKS * NSG + sg) * 4 + lane / 8;
    const device uint* block = w + ulong(n / 32) * G * BLOCK + n % 32 * WORDS;
    const device T* coeff = (const device T*)(w + ulong(n / 32) * G * BLOCK + 32 * WORDS) + n % 32;
    const device T* xs = x + ulong(v0) * K;
    float result[CH] = {};
    for (int g = k_lane; g < G; g += 8) {
        const float s = coeff[g * BLOCK * 2], b = coeff[g * BLOCK * 2 + 32];
        uint raw[WORDS];
        if constexpr (WORDS % 2 == 0) {
            _Pragma("unroll") for (int i = 0; i < WORDS; i += 2) {
                const uint2 pair = *(const device uint2*)(block + g * BLOCK + i);
                raw[i] = pair.x;
                raw[i + 1] = pair.y;
            }
        } else {
            _Pragma("unroll") for (int i = 0; i < WORDS; ++i) raw[i] = block[g * BLOCK + i];
        }
DECODE    }
    _Pragma("unroll") for (int v = 0; v < CH; ++v) {
        result[v] += simd_shuffle_down(result[v], 4);
        result[v] += simd_shuffle_down(result[v], 2);
        result[v] += simd_shuffle_down(result[v], 1);
        if (k_lane == 0 && v0 + v < M) y[ulong(v0 + v) * N + n] = T(result[v]);
    }
"""

_SMALL_ROWS_CHUNK = """        {
            float dq[8];
CODES            _Pragma("unroll") for (int v = 0; v < CH; ++v) {
                const vec<T, 8> xc = *(const device vec<T, 8>*)(xs + ulong(min(v, M - 1 - int(v0))) * K + g * GS + OFFSET);
                float acc = 0;
                _Pragma("unroll") for (int j = 0; j < 8; ++j) acc += float(xc[j]) * dq[j];
                result[v] += acc;
            }
        }
"""


def _small_rows_code(bits, j):
    i, o = divmod(j * bits, 32)
    q = f"(raw[{i}] >> {o})" if o else f"raw[{i}]"
    if o + bits > 32:
        q = f"({q} | (raw[{i + 1}] << {32 - o}))"
    return f"float({q} & {(1 << bits) - 1}u)"


def _small_rows_wide_source(bits, group_size=64):
    # Unrolled here so every code word index is a constant and `raw` stays in registers.
    chunks = "".join(
        _SMALL_ROWS_CHUNK.replace("OFFSET", str(8 * c)).replace(
            "CODES", "".join(f"            dq[{j}] = {_small_rows_code(bits, 8 * c + j)} * s + b;\n" for j in range(8))
        )
        for c in range(group_size // 8)
    )
    return _SMALL_ROWS_WIDE.replace("DECODE", chunks)


@cache
def _small_rows_kernel(dtype, bits, m, nsg, ch, group_size=64):
    header = nax._mlx_kernel_header("quantized.h", "qmv_quad_impl")
    header += matmul._LANE_TYPE.format("T", matmul._LANE_METAL_TYPES[dtype]) + "".join(
        matmul._LANE_CONSTANT.format(key, value, "constant int")
        for key, value in dict(BITS=bits, GS=group_size, M=m, NSG=nsg, CH=ch).items()
    )
    return mx.fast.metal_kernel(
        name=f"affine_rows_{matmul._LANE_METAL_TYPES[dtype]}_{bits}_{m}_{nsg}_{ch}_{group_size}",
        input_names=["x", "w"],
        output_names=["y"],
        header=header,
        source=_SMALL_ROWS_COMMON + (_SMALL_ROWS_QMV if m == 1 else _small_rows_wide_source(bits, group_size)),
    )


def qmv_fast_supported(k, bits):
    return k % (256 if bits == 6 else 512) == 0


def small_rows(x, w, bits, nsg=8, ch=None, *, group_size=64):
    """`x [M, K] @ W.T` for packed `w` from `matmul.lane_pack`; `ch` input rows share one weight pass."""
    m, n = x.shape[0], w.shape[0]
    if m == 1 and not qmv_fast_supported(x.shape[1], bits):
        raise ValueError("one row needs stock qmv_fast's input alignment")
    ch = min(m, ch or (m if m <= 6 else 4))
    return _small_rows_kernel(x.dtype, bits, m, nsg, ch, group_size)(
        inputs=[x, w],
        grid=(8 * n * -(-m // ch), 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )[0]


_FEW_ROWS_BITS = (3, 4, 5, 6, 8)
_FEW_ROWS_MAX = 16
_FEW_ROWS = ("few_rows",)
# MLX affine_qmv_nax on the packed tile layout; packed_vec loads let x start off a 16-byte boundary.
_FEW_ROWS_SOURCE = """
    using namespace mlx::steel;
    using Frag = BaseNAXFrag;
    constexpr int BK = 128, WK = 8, BN = 32, LINE = GS * BITS / 32, RECORD = 32 * LINE + 32;
    constexpr short TK = BK / 16, TN = BN / 16;
    constexpr uint MASK = (1 << BITS) - 1;
    const int M = FULL_ROWS ? 16 : x_shape[0], K = x_shape[1], G = K / GS, tile = threadgroup_position_in_grid.x;
    const uint simd = simdgroup_index_in_threadgroup;
    const short2 coord = Frag::get_coord();
    const short row = coord.y;
    const int column = 8 * coord.x;
    const device T* xr = x + row * long(K) + column;
    const bool present[2] = {row < M, row + 8 < M};
    NAXTile<float, 1, TN> sums;
    sums.clear();
    for (int k = simd * BK; k < K; k += WK * BK) {
        vec<T, 4> xs[2][TK];
        STEEL_PRAGMA_UNROLL for (short r = 0; r < 2; r++) STEEL_PRAGMA_UNROLL for (short f = 0; f < TK; f++)
            xs[r][f] = present[r] ? vec<T, 4>(*(const device packed_vec<T, 4>*)(xr + r * 8 * long(K) + k + 4 * f)) : vec<T, 4>(0);
        const int at = k + column;
        const device uint* block = w + (long(tile) * G + at / GS) * RECORD;
        const device T* meta = (const device T*)(block + 32 * LINE) + row;
        const device uint* codes = block + row * LINE + at % GS / 32 * BITS;
        uint q[TN][2][BITS];
        float s[TN][2], z[TN][2];
        STEEL_PRAGMA_UNROLL for (short t = 0; t < TN; t++) STEEL_PRAGMA_UNROLL for (short r = 0; r < 2; r++) {
            const int out = 16 * t + 8 * r;
            if constexpr (BITS % 4 == 0) {
                STEEL_PRAGMA_UNROLL for (short l = 0; l < BITS; l += 4) {
                    const uint4 v = *(const device uint4*)(codes + out * LINE + l);
                    STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; i++) q[t][r][l + i] = v[i];
                }
            } else {
                STEEL_PRAGMA_UNROLL for (short l = 0; l < BITS; l++) q[t][r][l] = codes[out * LINE + l];
            }
            s[t][r] = float(meta[out]);
            z[t][r] = float(meta[32 + out]);
        }
        STEEL_PRAGMA_UNROLL for (short f = 0; f < TK; f++) {
            typename Frag::template dtype_frag_t<T> a, b[TN];
            STEEL_PRAGMA_UNROLL for (short r = 0; r < 2; r++) STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++)
                a[4 * r + j] = xs[r][f][j];
            const short bit = 4 * f * BITS, word = bit / 32, shift = bit % 32;
            STEEL_PRAGMA_UNROLL for (short t = 0; t < TN; t++) STEEL_PRAGMA_UNROLL for (short r = 0; r < 2; r++) {
                uint v = q[t][r][word] >> shift;
                if (shift + 4 * BITS > 32) v |= q[t][r][word + 1] << (32 - shift);
                STEEL_PRAGMA_UNROLL for (short j = 0; j < 4; j++)
                    b[t][4 * r + j] = static_cast<T>(s[t][r] * float((v >> (BITS * j)) & MASK) + z[t][r]);
            }
            Frag::mma(sums.frag_at(0, 0), sums.frag_at(0, 1), a, metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
        }
    }
    threadgroup float parts[(WK - 1) * 16 * BN];
    if (simd > 0) sums.template store<float, BN, 1>(parts + (simd - 1) * 16 * BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        for (int i = 0; i < WK - 1; i++) {
            NAXTile<float, 1, TN> part;
            part.template load<float, BN, 1>(parts + i * 16 * BN);
            STEEL_PRAGMA_UNROLL for (short j = 0; j < sums.kNumFrags; j++) sums.val_frags[j] += part.val_frags[j];
        }
        sums.store_rows(y + tile * BN, w_shape[0], M);
    }
"""
_FEW_ROWS_PROBE_KEY = "repack_few_rows:" + hashlib.sha256(_FEW_ROWS_SOURCE.encode()).hexdigest()[:12]


@cache
def _few_rows_kernel():
    return mx.fast.metal_kernel(
        name="unsloth_packed_few_rows",
        input_names=["w", "x"],
        output_names=["y"],
        header=nax._mlx_kernel_header("steel/gemm/nax.h"),
        source=_FEW_ROWS_SOURCE,
    )


def few_rows_supported(rows, bits, group_size, n=None, k=None, *, nax_on=None):
    """Whether `_few_rows_kernel` serves packed Fast Verify calls of this shape and width."""
    return (
        (4 if bits == 4 else 5) <= rows <= _FEW_ROWS_MAX
        and bits in _FEW_ROWS_BITS
        and group_size in matmul._LANE_GROUP_SIZES
        and (n is None or (n >= 256 and n % 32 == 0))
        and (k is None or (k >= 1024 and k % 128 == 0))
        and (nax.nax_available() if nax_on is None else bool(nax_on))
    )


def few_rows(x, tile, bits, *, group_size=64):
    """`x [M, K] @ W.T` for 1..16 rows on packed `tile` with MLX's `affine_qmv_nax` arithmetic."""
    rows, n = x.shape[0], tile.shape[0]
    matmul.record_packed_launch(_few_rows_kernel, rows, bits, group_size)
    return _few_rows_kernel()(
        inputs=[tile, x],
        template=[("T", x.dtype), ("GS", group_size), ("BITS", bits), ("FULL_ROWS", rows == _FEW_ROWS_MAX)],
        grid=(8 * n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[x.dtype],
    )[0]


def probe_few_rows():
    for bits in _FEW_ROWS_BITS:
        dtypes = (mx.bfloat16, mx.float16) if bits in (4, 8) else (mx.bfloat16,)
        groups = (32, 64, 128) if bits == 4 else (64,)
        for dtype in dtypes:
            for gs in groups:
                w = mx.quantize(mx.random.normal((512, 1024), key=mx.random.key(bits * 13 + gs)).astype(dtype),
                                group_size=gs, bits=bits)
                tile = matmul.lane_pack(*w, gs, bits=bits)
                x = mx.random.normal((_FEW_ROWS_MAX, 1024), key=mx.random.key(0)).astype(dtype)
                for m in (4 if bits == 4 else 6, 8, _FEW_ROWS_MAX):
                    assert _same_bits(
                        few_rows(x[:m], tile, bits, group_size=gs),
                        mx.quantized_matmul(x[:m], *w, transpose=True, group_size=gs, bits=bits),
                    ), (bits, dtype, gs, m)


def _few_rows_ready():
    return nax.nax_available() and nax.kernel_probe_passed(_FEW_ROWS_PROBE_KEY, __name__, "probe_few_rows")


def _sample_few_rows(source):
    n = source[0].shape[0]
    if n <= 512:
        return source
    blocks = (np.linspace(0, n // 32 - 1, 16, dtype=np.int32) * 32)[:, None]
    rows = mx.array((blocks + np.arange(32, dtype=np.int32)).reshape(-1))
    return tuple(mx.take(a, rows, axis=0) for a in source)


def _few_rows_check_exprs(source, packed, bits, group_size, x):
    sample = _sample_few_rows(source)
    n = sample[0].shape[0]
    tile = packed if sample is source else matmul.lane_pack(*sample, group_size, bits=bits)
    # Stock affine_qmv_nax starts at N=512; repeat narrow matrices to compare the same per-tile arithmetic.
    ref_src = tuple(mx.concatenate([a] * -(-512 // n), axis=0) for a in sample) if n < 512 else sample
    ref = lambda m: mx.quantized_matmul(x[:m], *ref_src, transpose=True, group_size=group_size, bits=bits)[:, :n]
    full = few_rows(x[:_FEW_ROWS_MAX], tile, bits, group_size=group_size)
    first = 4 if bits == 4 else 6
    exprs = [
        _equal_bits(full, ref(_FEW_ROWS_MAX)),
        _equal_bits(few_rows(x[:8], tile, bits, group_size=group_size), ref(8)),
        _equal_bits(few_rows(x[:first], tile, bits, group_size=group_size), ref(first)),
    ]
    if first > 4:
        exprs.append(_equal_bits(few_rows(x[:5], tile, bits, group_size=group_size), full[:5]))
    return exprs


def _few_rows_matches_stock(source, packed, bits, group_size, x):
    return all(_settled_batch(_few_rows_check_exprs(source, packed, bits, group_size, x)))

# Each group record holds the codes, then 32 scales, then 32 biases.
_RECORD_ADDRESS = """
inline const device uint* record_at(const device uint* w, uint n, uint g, uint groups) {
    return w + (ulong(n / TILE) * groups + g) * TILE * (WORDS + 1);
}
inline const device uint* record_codes(const device uint* w, uint n, uint g, uint groups) {
    return record_at(w,n,g,groups) + n % TILE * WORDS;
}
inline const device ushort* record_scales(const device uint* w, uint n, uint g, uint groups) {
    return (const device ushort*)(record_at(w,n,g,groups) + TILE * WORDS) + n % TILE;
}
"""


_RECORD_QMV = """
    constexpr int PK = get_pack_factor<BITS, 32>();
    constexpr int BYTES = get_bytes_per_pack<BITS, 32>();
    constexpr int V = PK * (BITS <= 2 ? 1 : 2), STEP = 32 * V;
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint n0 = threadgroup_position_in_grid.y * NSG * OUTPUTS + simdgroup_index_in_threadgroup * OUTPUTS;
    const uint start = lane * V;
    const device T* a = x + ulong(row) * K + start;
    float acc[OUTPUTS] = {};
    for (uint k = 0; k < K; k += STEP) {
        const uint input = k + start, g = input / GS, off = input % GS * BYTES / PK;
        float xs[V];
        const float sum = load_vector<T, float, V, BITS>(a + k, xs);
        const device ushort* coeff = record_scales(w,n0,g,G);
        const ushort4 scales = *(const device ushort4*)coeff, biases = *(const device ushort4*)(coeff + TILE);
        _Pragma("unroll") for (int c = 0; c < OUTPUTS; ++c) {
            const device uchar* codes = (const device uchar*)record_codes(w,n0+c,g,G) + off;
            const float s = float(as_type<T>(scales[c])), b = float(as_type<T>(biases[c]));
            acc[c] += qdot<float, V, BITS>(codes,xs,s,b,sum);
        }
    }
    _Pragma("unroll") for (int c = 0; c < OUTPUTS; ++c) {
        const float v = simd_sum(acc[c]);
        if (lane == 0) y[ulong(row) * N + n0 + c] = T(v);
    }
"""


_RECORD_META = """
        _Pragma("unroll") for (int j = 0; j < COLUMNS_PER_LANE / 4; ++j) {
            const device ushort* coeff = record_scales(w,n0+c0+16*j,g,G);
            const ushort4 scales = *(const device ushort4*)coeff, biases = *(const device ushort4*)(coeff + TILE);
            _Pragma("unroll") for (int h = 0; h < 4; ++h) {
                sc[4*j+h] = float(as_type<T>(scales[h]));
                bi[4*j+h] = float(as_type<T>(biases[h]));
            }
        }
"""


def _record_header(dtype, n, k, bits, out=None, *, group_size=64, **constants):
    ty = matmul._LANE_TYPE.format("T", matmul._LANE_METAL_TYPES[dtype])
    if out is not None:
        ty += matmul._LANE_TYPE.format("Y", matmul._LANE_METAL_TYPES[out])
    if k is not None:
        constants = dict(N=n, K=k, G=k // group_size, **constants)
    constants.update(BITS=bits, TILE=32, GS=group_size, WORDS=group_size * bits // 32)
    return (
        ty
        + "".join(
            matmul._LANE_CONSTANT.format(key, val, "constant int")
            for key, val in constants.items()
        )
        + _RECORD_ADDRESS
    )


def record_pack(stock, bits, *, group_size=64):
    return matmul.lane_pack(*stock, group_size, bits=bits)


@cache
def _exact_kernel(n, k, dtype, bits, sg, group_size=64):
    helpers = nax._mlx_kernel_header("quantized.h", "qouter")
    return mx.fast.metal_kernel(
        name=f"compact_affine_qmv_{n}_{k}_{bits}_{sg}_{group_size}",
        input_names=["x", "w"],
        output_names=["y"],
        source=_RECORD_QMV,
        header=helpers + _record_header(dtype, n, k, bits, group_size=group_size, NSG=sg, OUTPUTS=4),
    )


def record_qmv(x, w, n, bits, sg=2, *, group_size=64):
    m, k = x.shape
    kernel = _exact_kernel(n, k, x.dtype, bits, sg, group_size)
    return kernel(
        inputs=[x, w],
        grid=(32 * m, n // 4, 1),
        threadgroup=(32, sg, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )[0]


def _spread_code(bits):
    if bits == 3:
        return """
                uint v=uint(code)&0xffffffu;
                v=((v&0xfff000u)<<4)|(v&0x000fffu);
                v=((v&0x0fc00fc0u)<<2)|(v&0x003f003fu);
                staged[index / 8]=((v&0x38383838u)<<1)|(v&0x07070707u);
"""
    assert bits in (5, 6)
    two = (1 << (2 * bits)) - 1
    one = (1 << bits) - 1
    return f"""
                uint2 v=uint2(uint(code), uint(code >> {4 * bits})) & {(1 << (4 * bits)) - 1}u;
                v=((v&{two << (2 * bits)}u)<<{16 - 2 * bits})|(v&{two}u);
                v=((v&{(one << bits) * 65537}u)<<{8 - bits})|(v&{one * 65537}u);
                ((threadgroup uint2*)staged)[index / 8]=v;
"""


# Every simdgroup refines a share of each flagged output, since one alone would hold the threadgroup.
_INLINE_GUARD = """
    // The flagged outputs, their shares and their count, in the partial sums' storage once those are read.
    threadgroup uint* guard_items = storage;
    threadgroup float2* guard_parts = (threadgroup float2*)(storage + EL * 32);
    threadgroup uint& guard_count = storage[EL * 32 + 64 * NSG];
    if (sg == 0) {
        // Other lanes may still be reading their partial sums from the words these writes reuse.
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint pending = 0u;
        _Pragma("unroll") for (int j=0; j<EL; ++j) {
            const uint row = r0 + 8 * (j/4 % RH);
            // An all-zero weight row sums to an exact zero; refining every one serializes the threadgroup.
            if (row < rows && magnitudes[j] > 0 && abs(accum[j]) <= 0x1p-14f * magnitudes[j])
                pending |= 1u << j;
        }
        const uint own = popcount(pending), first = simd_prefix_exclusive_sum(own);
        uint i = first;
        for (uint left = pending; left; left &= left - 1u) guard_items[i++] = lane << 8 | ctz(left);
        if (lane == 31) guard_count = first + own;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint flagged = guard_count;
    for (uint base = 0; base < flagged; base += 32) {
        const uint chunk = min(flagged - base, 32u);
        for (uint i = 0; i < chunk; ++i) {
            const uint item = guard_items[base + i], owner = item >> 8, j = item & 0xffu;
            const uint row = ((owner >> 1) & 3) + 4 * ((owner >> 4) & 1) + 8 * (j/4 % RH);
            const uint col = 4 * (owner & 1) + 8 * ((owner >> 3) & 1) + (j & 3) + 16 * (j/(4*RH));
            const float2 part = refine_part(x + ulong(m0+row)*K, w, n0+col, sg * 32 + lane, NSG * 32, G);
            if (lane == 0) guard_parts[i * NSG + sg] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (uint i = 0; i < chunk; ++i) {
                const uint item = guard_items[base + i];
                if (lane == item >> 8) {
                    float high = 0.0f, low = 0.0f;
                    for (uint s = 0; s < NSG; ++s) {
                        const float2 part = guard_parts[i * NSG + s];
                        const float next = high + part.x, change = next - high;
                        low += ((high - (next - change)) + (part.x - change)) + part.y;
                        high = next;
                    }
                    const int j = int(item & 0xffu);
                    _Pragma("unroll") for (int e = 0; e < EL; ++e) if (e == j) accum[e] = high + low;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg) return;
"""
_GUARD_WORDS = "EL * 32 + 64 * NSG + 1"

# One simdgroup's share of a column's dot product: every `stride`-th unit of 32 inputs from t.
_REFINE_PART = """
inline float2 refine_part(const device T* input, const device uint* w, uint n, uint t, uint stride, uint G) {
    constexpr uint UNITS = GS / 32;
    const uint lane = t % 32;
    float high[2] = {0.0f, 0.0f}, low[2] = {0.0f, 0.0f};
    for (uint u = t; u < G * UNITS; u += stride) {
        const uint g = u / UNITS, i0 = u % UNITS * 32;
        const device uint* codes = record_codes(w, n, g, G) + i0 * BITS / 32;
        const device ushort* coeff = record_scales(w, n, g, G);
        const float sc=float(as_type<T>(coeff[0])), bi=float(as_type<T>(coeff[TILE]));
        uint words[BITS];
        _Pragma("unroll") for (uint i = 0; i < BITS; ++i) words[i] = codes[i];
        const device T* in = input + g * GS + i0;
        _Pragma("unroll") for (uint i = 0; i < 32; ++i) {
            const uint bit = i * BITS, shift = bit & 31u;
            uint code = words[bit >> 5] >> shift;
            if (shift + BITS > 32) code |= words[(bit >> 5) + 1] << (32 - shift);
            const float a = float(in[i]);
            const float q = sc * float(code & ((1u << BITS) - 1));
            const float weight = q + bi, weight_change = weight - q;
            const float weight_low = (q - (weight - weight_change)) + (bi - weight_change);
            const float p = a * weight, next = high[i & 1] + p, change = next - high[i & 1];
            low[i & 1] += ((high[i & 1] - (next - change)) + (p - change)) + fma(a, weight, -p) + a * weight_low;
            high[i & 1] = next;
        }
    }
    float next = high[0] + high[1], change = next - high[0];
    float lo = ((high[0] - (next - change)) + (high[1] - change)) + low[0] + low[1], hi = next;
    for (ushort delta = 16; delta > 0; delta /= 2) {
        const float a = simd_shuffle_down(hi, delta), b = simd_shuffle_down(lo, delta);
        if (lane + delta < 32) {
            const float sum = hi + a, moved = sum - hi;
            lo += ((hi - (sum - moved)) + (a - moved)) + b;
            hi = sum;
        }
    }
    return float2(simd_shuffle(hi, 0), simd_shuffle(lo, 0));
}
"""


def _inline_refinement():
    source = matmul._LANE_CODE_RECHECK
    body = source[
        source.index("        float high") : source.index(
            "        if (lane == 0) y[index]"
        )
    ]
    start = body.index("            const device uint* codes")
    end = body.index("            _Pragma", start)
    body = body.replace("i < 64", "i < GS").replace("g * 64", "g * GS")
    body = (
        body[:start]
        + """
            const device uint* codes = record_codes(w, n, g, G);
            const device ushort* coeff = record_scales(w, n, g, G);
            const float sc=float(as_type<T>(coeff[0])), bi=float(as_type<T>(coeff[TILE]));
"""
        + body[end:]
    )
    return (
        "inline float refine_record(const device T* input, const device uint* w, uint n, uint lane, uint G) {\n"
        + body
        + "    return simd_shuffle(high+low, 0);\n}\n"
    )


# Right operand element NC / 2 * s + 4 * j + i is column r0 + 8 * j, input 16 * s + c0 + i.
LANE_CODES = """
        _Pragma("unroll") for (int j = 0; j < NC / 8; ++j) {
            const device uint* codes = record_codes(w, n0 + r0 + 8 * j, g, G);
            _Pragma("unroll") for (int s = 0; s < GS / 16; ++s) {
                constexpr uint M = (1u << BITS) - 1;
                const uint start = (16 * s + c0) * BITS, e = NC / 2 * s + 4 * j;
                uint v;
                if constexpr (BITS == 6 && GS > 32) {
                    const device uchar* bytes = (const device uchar*)codes + start / 8;
                    v = uint(bytes[0]) | uint(bytes[1]) << 8 | uint(bytes[2]) << 16;
                } else if constexpr (BITS == 5 || BITS == 6) {
                    const device ushort* words = (const device ushort*)codes + start / 16;
                    v = as_type<uint>(*(const device packed_ushort2*)words) >> (start & 15);
                } else {
                    // The second word can be the following column's codes or the record's scales.
                    v = uint((ulong(codes[start / 32]) | ulong(codes[start / 32 + 1]) << 32) >> start % 32);
                }
                // Half 1024 + q, less 1024 and the centre: two exact codes a conversion.
                const half2 lo = as_type<half2>((v & M) | (v >> BITS & M) << 16 | 0x64006400u) - half2(OFFSET);
                const half2 hi = as_type<half2>((v >> 2 * BITS & M) | (v >> 3 * BITS & M) << 16 | 0x64006400u) - half2(OFFSET);
                bs[e] = lo.x; bs[e + 1] = lo.y; bs[e + 2] = hi.x; bs[e + 3] = hi.y;
            }
        }
"""


def _lane_loaded(source, center):
    start = source.index("        simdgroup_barrier(mem_flags::mem_threadgroup);\n        const device uint* src")
    end = source.index("        auto aa = a.slice", start)
    source = source[:start] + LANE_CODES.replace("OFFSET", f"{1024 + center}.0h") + source[end:]
    first = source.index("    auto staged = storage")
    last = source.index("{1, GS});\n", first) + len("{1, GS});\n")
    source = source[:first] + source[last:]
    return source.replace(
        "TG_WORDS * NSG > PART_WORDS ? TG_WORDS * NSG : PART_WORDS", "PART_WORDS > 0 ? PART_WORDS : 1"
    ).replace(
        "auto bs = b.template slice<GS, NC>(0, 0);",
        "auto bs = op.template get_right_input_cooperative_tensor<T, half, float>();",
    )


@cache
def _half_codebooks(bits):
    return mx.fast.metal_kernel(
        name=f"compact_affine_half_codebooks_{bits}",
        input_names=["scales", "biases"],
        output_names=["exact"],
        compile_options={"math_mode": "safe"},
        source=f"""
    const uint i = thread_position_in_grid.x;
    if (i >= scales_shape[0] * scales_shape[1]) return;
    const float s = float(scales[i]), b = float(biases[i]);
    const float largest = max(abs(b), abs(fma(s, {float((1 << bits) - 1)}f, b)));
    int exponent;
    frexp(largest, exponent);
    // The coarsest half-precision spacing across the codebook must divide both coefficients.
    const float unit = ldexp(1.0f, max(exponent - 11, -24));
    const float ds = s / unit, db = b / unit;
    exact[i] = largest <= 65504.0f && float(half(s)) == s && float(half(b)) == b
        && ds == trunc(ds) && db == trunc(db);
""",
    )


def _half_codebooks_expr(scales, biases, bits):
    exact, = _half_codebooks(bits)(
        inputs=[scales, biases],
        grid=(scales.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[scales.shape],
        output_dtypes=[mx.bool_],
    )
    return mx.all(exact)


def half_codebooks_exact(scales, biases, bits):
    return _half_codebooks_expr(scales, biases, bits).item()


def _half_accumulation(source):
    decode = LANE_CODES.replace("OFFSET", "1024.0h")
    half = decode.replace(
        "const device uint* codes = record_codes(w, n0 + r0 + 8 * j, g, G);",
        """
            const uint n = n0 + r0 + 8 * j;
            const device uint* codes = record_codes(w, n, g, G);
            const device ushort* coeff = record_scales(w, n, g, G);
            const half2 scale = half2(half(as_type<T>(coeff[0])));
            const half2 bias = half2(half(as_type<T>(coeff[TILE])));
""",
    ).replace(
        "                bs[e] = lo.x; bs[e + 1] = lo.y; bs[e + 2] = hi.x; bs[e + 3] = hi.y;",
        """
                const half2 w0 = fma(lo, scale, bias), w1 = fma(hi, scale, bias);
                bs[e] = w0.x; bs[e + 1] = w0.y; bs[e + 2] = w1.x; bs[e + 3] = w1.y;""",
    )
    source = source.replace(decode, half).replace(
        "matmul2d_descriptor(MR, NC, GS, false, true, false)",
        "matmul2d_descriptor(MR, NC, GS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate)",
    ).replace(
        "    float accum[EL] = {};",
        '    _Pragma("unroll") for (uint i = 0; i < p.get_capacity(); ++i) p[i] = 0.0f;',
    )
    start = source.index("        // Fold in FP32")
    end = source.index("    float magnitudes", start)
    return source[:start] + """
    }
    float accum[EL];
    _Pragma("unroll") for (int j = 0; j < EL; ++j) {
        const int h = j / 4 % RH, e = (j & 3) + 4 * h + 8 * (j / (4 * RH));
        accum[j] = p[e];
    }
""" + source[end:]


def _split_register_fragment(source, expand):
    start = source.index('        _Pragma("unroll") for (int j = 0; j < NC / 8; ++j)')
    run = "        op.run(aa, bs, p);"
    stop = source.index(run, start) + len(run)
    fragment = (
        source[start:stop]
        .replace("s < GS / 16", "s < FK / 16")
        .replace("(16 * s + c0) * BITS", "(f * FK + 16 * s + c0) * BITS")
        .replace("int(g * GS), 0", "int(g * GS + f * FK), 0")
    )
    reset = ""
    if expand != "half":
        reset = '        _Pragma("unroll") for (uint i = 0; i < p.get_capacity(); ++i) p[i] = 0.0f;\n'
    loop = '        _Pragma("unroll") for (uint f = 0; f < GS / FK; ++f) {\n' + fragment + "\n        }"

    descriptor = source.index("    constexpr auto desc = matmul2d_descriptor(MR, NC, GS")
    after_descriptor = source.index("\n", descriptor) + 1
    fragment_descriptor = (
        "    constexpr int FK = 64;\n"
        "    constexpr auto desc = matmul2d_descriptor("
        "MR, NC, FK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
    )
    prefix = source[:descriptor] + fragment_descriptor + source[after_descriptor:start]
    return prefix + reset + loop + source[stop:]


@cache
def _wide_kernel(mr, ns, dtype, bits, sg, split, expand, guard, groups, nc, k, group_size=64, *, full=False):
    source = matmul._LANE_GUARDED_CODE_TILE if guard else matmul._LANE_CODE_TILE
    source = source.replace("    constexpr int G = K / GS, ST", "    constexpr int ST")
    start = source.index("        const device uint* src = w ")
    end = source.index(";", start)
    source = (
        source[:start]
        + "        const device uint* src = record_codes(w,n0+col,g,G) + offset*WORDS"
        + source[end:]
    )
    # Avoid a name collision with the number of words in a quantization group.
    source = source.replace(
        "constexpr uint WORDS = PER_LANE", "constexpr uint LANE_WORDS = PER_LANE"
    )
    source = source.replace("offset*WORDS", "offset*LANE_WORDS").replace(
        "pack[WORDS]", "pack[LANE_WORDS]"
    )
    source = source.replace("j < WORDS;", "j < LANE_WORDS;").replace("if constexpr (WORDS %", "if constexpr (LANE_WORDS %")
    start = source.index(
        '        _Pragma("unroll") for (int j = 0; j < COLUMNS_PER_LANE;'
    )
    end = source.index('        _Pragma("unroll") for (int h', start)
    source = source[:start] + _RECORD_META + source[end:]
    if split in ("contiguous", "buffered", "grid"):
        source = source.replace(
            "uint g = sg; g < RG; g += NSG",
            "uint g = sg*RG/NSG; g < (sg+1)*RG/NSG; ++g",
        )
    if split == "grid":
        assert not guard
        source = source.replace(
            "const uint m0 = threadgroup_position_in_grid.z * MR;",
            "const uint k_part = threadgroup_position_in_grid.z % 2, m0 = threadgroup_position_in_grid.z / 2 * MR;",
        ).replace(
            "uint g = sg*RG/NSG; g < (sg+1)*RG/NSG",
            "uint g = (k_part*NSG+sg)*RG/(2*NSG); g < (k_part*NSG+sg+1)*RG/(2*NSG)",
        ).replace(
            "y[ulong(m0 + row) * N + n0 + col]",
            "y[(ulong(k_part) * x_shape[0] + m0 + row) * N + n0 + col]",
        )
    start = source.index("                uint lo = 0, hi = 0;")
    end = source.index("\n            }", start)
    unpack = _spread_code(bits) if bits != 2 else None
    if expand not in ("spread", "half"):
        assert bits in (5, 6)
        center = 1 << (bits - 1)
        store = "((threadgroup uint2*)staged)[index / 8]=v;"
        unpack = unpack.replace(
            store,
            f"((threadgroup uint2*)staged)[index / 8]=((v|0x80808080u)-{center * 0x01010101}u)^0x80808080u;",
        )
        source = source.replace(
            "using SW = metal::conditional_t<ST == 4, uint4b_format, uchar>;",
            "using SW = signed char;",
        )
        source = source.replace("(threadgroup uchar*)staged", "(threadgroup SW*)staged")
        c = source.index('        _Pragma("unroll") for (int h = 0; h < RH; ++h)')
        source = (
            source[:c]
            + f"""
    _Pragma("unroll") for (int j=0; j<COLUMNS_PER_LANE; ++j) bi[j]=fma(sc[j],{center}.0f,bi[j]);
"""
            + source[c:]
        )
        start = source.index("                uint lo = 0, hi = 0;")
        end = source.index("\n            }", start)
    if unpack is not None:
        source = source[:start] + unpack + source[end:]
    if expand == "compensated":
        source = source.replace(
            "float accum[EL] = {};", "float accum[EL] = {}, correction[EL] = {};"
        )
        source = source.replace(
            "accum[j] = fma(sc[c], p[e], fma(bi[c], sum[h], accum[j]));",
            """
            const float dot=sc[c]*p[e], bias=bi[c]*sum[h];
            const float weight=dot+bias, br=weight-dot;
            const float delta=(dot-(weight-br))+(bias-br)+fma(sc[c],p[e],-dot)+fma(bi[c],sum[h],-bias);
            const float next=accum[j]+weight, added=next-accum[j];
            correction[j]+=((accum[j]-(next-added))+(weight-added))+delta;
            accum[j]=next;
""",
        )
        source = source.replace(
            "    if constexpr (NSG > 1) {",
            "    for (int j=0; j<EL; ++j) accum[j]+=correction[j];\n    if constexpr (NSG > 1) {",
        )
    if split == "buffered":
        source = (source.replace("TG_WORDS * NSG", "2 * TG_WORDS * NSG")
                  .replace("    auto staged = storage + sg * TG_WORDS;\n", "")
                  .replace("*)staged, dextents", "*)storage, dextents", 1)
                  .replace("        simdgroup_barrier(mem_flags::mem_threadgroup);",
                           "        auto staged = storage + (2 * sg + (g & 1)) * TG_WORDS;", 1))
        source = source.replace("dextents<int, 2>{GS, NC}", "dextents<int, 2>{GS, NC * NSG * 2}")
        source = source.replace("        op.run(aa, bs, p);",
                                "        auto tile = b.template slice<GS, NC>(0, (2 * sg + (g & 1)) * NC);\n"
                                "        op.run(aa, tile, p);")
    if guard:
        # Every simdgroup stays for the refinement; only the first one adds up the partial sums and stores them.
        assert source.count("        if (sg) return;\n") == 1
        source = source.replace("        if (sg) return;\n", "        if (sg == 0)\n")
        words = "(NSG - 1) * NC * MR"
        assert f"PART_WORDS = {words};" in source
        source = source.replace(f"PART_WORDS = {words};", f"PART_WORDS = {words} > {_GUARD_WORDS} ? {words} : {_GUARD_WORDS};")
        i = source.rindex('    _Pragma("unroll") for (int j')
        tail = matmul._LANE_CODE_TILE
        j = tail.rindex('    _Pragma("unroll") for (int j')
        threshold = (
            _INLINE_GUARD.replace("0x1p-14f", "0x1p-12f")
            if guard == "strict"
            else _INLINE_GUARD
        )
        source = source[:i] + threshold + tail[j:]
    if full:
        source = source.replace("min(uint(MR), uint(x_shape[0]) - m0)", "uint(MR)")
        source = source.replace("threadgroup_position_in_grid.z * MR", "0u")
    if split != "buffered":
        source = _lane_loaded(source, 0 if expand in ("spread", "half") else 1 << (bits - 1))
    if expand == "half":
        source = _half_accumulation(source)
    if group_size > 64 and split != "buffered":
        source = _split_register_fragment(source, expand)
    h = _record_header(
        dtype,
        None,
        None,
        bits,
        mx.float32 if split == "grid" else dtype,
        group_size=group_size,
        MR=mr,
        NC=nc,
        NSG=sg,
    )
    if guard:
        h += _REFINE_PART
    parts, prelude, inputs, outputs = matmul._lane_parts(ns or (0,), nc, names=("w",))
    if prelude is None:
        prelude = """
    const uint n0 = threadgroup_position_in_grid.y * NC;
    const uint N = threadgroups_per_grid.y * NC;
"""
    limit = "G" if groups is None else str(groups)
    dimensions = f"constexpr int K = {k}, G = K / GS, RG = {limit};\n"
    signature = "_".join(map(str, ns))
    name = f"compact_affine_lane_{mr}_{signature}_{k}_{bits}_{group_size}_{nc}_{sg}_{split}_{expand}_{guard or 'raw'}"
    if full:
        name += "_full"
    if groups is not None:
        name += f"_g{groups}"
    options = {"math_mode": "safe"} if expand == "compensated" else None
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", *inputs] if expand == "half" else ["x", *inputs, "sums"],
        output_names=outputs,
        header=nax._QMM_HEADER + h + parts,
        source=matmul._LANE_PREAMBLE + dimensions + prelude + source,
        **({"compile_options": options} if options else {}),
    )


def record_lane_many(
    x, ws, ns, bits, sg, split, expand, guard, columns=32, *, prepared=None, groups=None, group_size=64
):
    m, k = x.shape
    mr = 8 if m <= 8 else 16
    kernel = _wide_kernel(
        mr,
        tuple(ns) if len(ns) > 1 else (),
        x.dtype,
        bits,
        sg,
        split,
        expand,
        guard,
        groups,
        columns,
        k,
        group_size,
        # Wider codes leave a shared full tile no faster; an interleaved one still drops its bounds' cost.
        full=m == mr and (m == 8 or bits <= 3 or split == "interleave"),
    )
    inputs = [x, *ws]
    if expand != "half" and prepared is None:
        prepared = matmul._lane_sums_launch(m, k, group_size, x.dtype)(inputs=[x])[0]
    if expand != "half":
        inputs.append(prepared)
    partitions = 2 if split == "grid" else 1
    shape = (partitions, m) if partitions > 1 else (m,)
    output_dtype = mx.float32 if partitions > 1 else x.dtype
    outputs = kernel(
        inputs=inputs,
        grid=(32 * sg, sum(ns) // columns, partitions * ((m + mr - 1) // mr)),
        threadgroup=(32 * sg, 1, 1),
        output_shapes=[(*shape, width) for width in ns],
        output_dtypes=[output_dtype] * len(ns),
    )
    return [mx.sum(y, axis=0).astype(x.dtype) for y in outputs] if partitions > 1 else outputs


LOW = """
    const uint lane = thread_index_in_simdgroup, k_lane = lane % LK;
    constexpr uint Outputs=32/LK;
    const uint sg=simdgroup_index_in_threadgroup, col=lane/LK;
    const uint n=threadgroup_position_in_grid.y*Outputs+col;
    threadgroup float partials[NSG*M*Outputs], bounds[NSG*M*Outputs];
    float result[M] = {}, magnitude[M] = {};
    for (uint g=sg*LK+k_lane; g<G; g+=NSG*LK) {
        const device ushort* coeff = record_scales(w,n,g,G);
        const float scale = float(as_type<T>(coeff[0])), bias = float(as_type<T>(coeff[TILE]));
        const device uchar* codes = (const device uchar*)record_codes(w,n,g,G);
        _Pragma("unroll") for (int c = 0; c < GS / 8; ++c) {
            float decoded[8];
            dequantize<float, 8, BITS>(codes + c*BITS, scale, bias, decoded);
            _Pragma("unroll") for (int v = 0; v < M; ++v) {
                const device T* row = x + ulong(v)*K + GS*g + c*8;
                float acc = 0;
                _Pragma("unroll") for (int i = 0; i < 8; ++i) acc += float(row[i]) * decoded[i];
                result[v] += acc;
                magnitude[v] += abs(acc);
            }
        }
    }
    _Pragma("unroll") for (int v=0; v<M; ++v) {
        _Pragma("unroll") for (int hop=LK/2; hop; hop>>=1) {
            result[v] += simd_shuffle_down(result[v], ushort(hop));
            magnitude[v] += simd_shuffle_down(magnitude[v], ushort(hop));
        }
        if (k_lane == 0) {
            const uint i=(sg*M+v)*Outputs+col;
            partials[i]=result[v];
            bounds[i]=magnitude[v];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    uint pending = 0u;
    _Pragma("unroll") for (uint v=0; v<M; ++v) {
        float sum=0.0f, bound=0.0f;
        _Pragma("unroll") for (uint i=0; i<NSG; ++i) {
            sum += partials[(i*M+v)*Outputs+col];
            bound += bounds[(i*M+v)*Outputs+col];
        }
        result[v] = sum;
        if (k_lane == 0 && bound > 0 && abs(sum) <= 0x1p-12f * bound)
            pending |= 1u << v;
    }
    while (simd_any(pending != 0)) {
        const uint leader = simd_min(pending != 0 ? lane : 32u);
        const uint v = ctz(simd_shuffle(pending, ushort(leader)));
        const uint column = simd_shuffle(n, ushort(leader));
        const float value = refine_record(x + ulong(v)*K, w, column, lane, G);
        if (lane == leader) {
            result[v] = value;
            pending &= pending-1u;
        }
    }
    if (k_lane == 0)
        _Pragma("unroll") for (uint v=0; v<M; ++v)
            y[ulong(v)*N+n]=T(result[v]);
"""


@cache
def _low_kernel(m, dtype, bits, sg, lanes, group_size=64):
    h = nax._mlx_kernel_header("quantized.h", "qmv_impl")
    h += _record_header(dtype, None, None, bits, group_size=group_size, NSG=sg, LK=lanes, M=m) + _inline_refinement()
    return mx.fast.metal_kernel(
        name=f"compact_affine_low_{m}_{bits}_{sg}_{lanes}_{group_size}",
        input_names=["x", "w"],
        output_names=["y"],
        header=h,
        source=(
            "const uint K = x_shape[1], G = K / GS;\n"
            f"const uint N = threadgroups_per_grid.y * {32 // lanes};\n" + LOW
        ),
    )


def record_low(x, w, n, bits, sg=4, lanes=1, *, group_size=64):
    m = x.shape[0]
    rows = 32 // lanes
    assert m in (2, 3, 4) and n % rows == 0
    fn = _low_kernel(m, x.dtype, bits, sg, lanes, group_size)
    return fn(
        inputs=[x, w],
        grid=(32, n // rows * sg, 1),
        threadgroup=(32, sg, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )[0]


_INDEXED = """
    const uint row = threadgroup_position_in_grid.y;
    const uint candidate = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint n = ids[row * ids_shape[1] + candidate];
    const device T* a = x + ulong(row) * K + lane;
    const uint bit = lane * BITS, shift = bit % 32;
    float total = 0.0f;
    for (uint g = 0; g < G; ++g) {
        const device uint* codes = record_codes(w, n, g, G);
        const device ushort* coeff = record_scales(w, n, g, G);
        const float s = float(as_type<T>(coeff[0])), b = float(as_type<T>(coeff[TILE]));
        _Pragma("unroll") for (uint step = 0; step < GS / 32; ++step) {
            const uint at = step * BITS + bit / 32;
            uint word = codes[at] >> shift;
            if (shift + BITS > 32) word |= codes[at + 1] << (32 - shift);
            const uint q = word & ((1u << BITS) - 1u);
            total += float(a[g * GS + step * 32]) * (s * float(q) + b);
        }
    }
    total = simd_sum(total);
    if (lane == 0) out[row * ids_shape[1] + candidate] = T(total);
"""


@cache
def _indexed_kernel(n, k, dtype, bits, group_size=64):
    return mx.fast.metal_kernel(
        name=f"compact_affine_indexed_{n}_{k}_{bits}_{group_size}",
        header=_record_header(dtype, n, k, bits, group_size=group_size),
        source=_INDEXED,
        input_names=["x", "w", "ids"],
        output_names=["out"],
    )


def _record_indexed(x, w, n, bits, ids, *, group_size=64):
    m, k = x.shape
    fn = _indexed_kernel(n, k, x.dtype, bits, group_size)
    return fn(
        inputs=[x, w, ids],
        grid=(32 * ids.shape[1], m, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[ids.shape],
        output_dtypes=[x.dtype],
    )[0]


def record_shortlist(x, w, n, bits, runs, *, group_size=64):
    m, k = x.shape
    w = w.reshape(n, -1)
    prepared = matmul._lane_sums_launch(m, k, group_size, x.dtype)(inputs=[x])[0]
    parts = []
    for lo, hi in ((0, n),) if runs is None else runs[0]:
        assert lo % 32 == hi % 32 == 0
        simdgroups, columns = 8, 32
        # Use the stock staged reader's group reduction order at the shortlist boundary.
        if bits in (5, 6) and matmul._lane_staged_codes(hi - lo, k, group_size, bits, x.dtype):
            _, columns, simdgroups = matmul._lane_code_geometry(m, bits)
        parts.append(
            record_lane_many(
                x,
                (w[lo:hi],),
                (hi - lo,),
                bits,
                simdgroups,
                "interleave",
                "spread",
                False,
                columns,
                prepared=prepared,
                groups=k // (2 * group_size),
                group_size=group_size,
            )[0]
        )
    ids = matmul.radix_shortlist(
        parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    )
    if runs is not None:
        ids = mx.take(runs[1], ids)
    return ids, _record_indexed(x, w, n, bits, ids, group_size=group_size)


PREFILL_LOADER = """
template <typename F, short Outputs, short Inputs, short LD, short Reduction,
          short Threads, short Group, short Bits>
struct CompactBlockLoader {
    static_assert(Inputs == 64 && 2 * Outputs == Threads, "one half row of a group per thread");
    MLX_MTL_CONST uint MASK = (1u << Bits) - 1;
    MLX_MTL_CONST int REC = TILE * (WORDS + 1);
    const device uint* tile;
    threadgroup F* dst;
    int row, k, width;
    bool live;
    uint raw[Bits];
    ushort scale = 0, bias = 0;

    CompactBlockLoader(const device uchar* w, const device F*, const device F*, int K,
                       threadgroup F* d, uint sg, uint lane, uint n0, int N) thread {
        const uint t = 32 * sg + lane, n = n0 + t / 2;
        live = int(n) < N;
        width = K;
        k = t % 2 * 32;
        row = n % TILE;
        tile = (const device uint*)w + ulong(n / TILE) * (K / Group) * REC;
        dst = d + t / 2 * LD + t % 2 * 32;
        fetch();
    }
    // The next group's words are requested before the current tile's matmul.
    void fetch() thread {
        if (!live || k >= width) return;
        const device uint* block = tile + (k / Group) * REC;
        const device uint* src = block + row * WORDS + (k % Group) * Bits / 32;
        _Pragma("unroll") for (int i = 0; i < Bits; ++i) raw[i] = src[i];
        const device ushort* coeff = (const device ushort*)(block + TILE * WORDS) + row;
        scale = coeff[0];
        bias = coeff[TILE];
    }
    void load_unsafe() thread {
        const float s = float(as_type<F>(scale)), b = float(as_type<F>(bias));
        _Pragma("unroll") for (int c = 0; c < 4; ++c) {
            const int start = c * 8 * Bits, i = start / 32;
            ulong word = raw[i];
            if (i + 1 < Bits) word |= ulong(raw[i + 1]) << 32;
            word >>= start % 32;
            vec<F, 8> v;
            _Pragma("unroll") for (int j = 0; j < 8; ++j)
                v[j] = F(float(uint(word >> (j * Bits)) & MASK) * s + b);
            *(threadgroup vec<F, 8>*)(dst + 8 * c) = v;
        }
        k += Inputs;
        fetch();
    }
    // Rows past N only reach output columns that are never stored.
    void load_safe(short2) thread {
        if (live) load_unsafe();
    }
    void next() thread {}
};
"""


# MIT License
#
# Copyright © 2023 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Exact full-K staged prefill over repacked tiles, adapted from MLX bff10220c.
_STAGED_QMM_HEADERS = ("steel/utils.h", "steel/gemm/nax.h", "quantized_utils.h", "quantized_nax.h")
_REPACKED_STAGED_HEADER = r"""
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short tgp_size,
    short group_size,
    short bits>
struct UnslothQuantizedBlockLoaderStaged {
  MLX_MTL_CONST short pack_factor = get_pack_factor<bits, 8>();
  MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads = (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short n_words = n_reads * bytes_per_pack / 4;
  MLX_MTL_CONST short n_vals = n_reads * pack_factor;
  MLX_MTL_CONST short n_groups = (n_vals + group_size - 1) / group_size;

  static_assert(
      BCOLS_PACKED * BROWS >= tgp_size &&
          n_words * 4 == n_reads * bytes_per_pack,
      "Every thread loads whole words");
  static_assert(n_vals <= BCOLS, "A thread's values must lie in one row");
  static_assert(n_vals % group_size == 0 || group_size % n_vals == 0,
                "A thread reads whole groups or a fraction of one group");

  const short thread_idx;
  const short bi;
  const short bj;
  const device uint8_t* src;
  const device T* scales;
  const device T* biases;
  uint32_t raw[n_words];
  T scale[n_groups];
  T bias[n_groups];

  UnslothQuantizedBlockLoaderStaged(
      const device uint8_t* src_,
      const device T* scales_,
      const device T* biases_,
      const int src_ld,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        src(src_ + bi / 32 * (src_ld / group_size) * (32 * group_size * bits / 8 + 64 * int(sizeof(T))) + bi % 32 * (group_size * bits / 8)),
        scales((const device T*)(src_ + bi / 32 * (src_ld / group_size) * (32 * group_size * bits / 8 + 64 * int(sizeof(T))) + 32 * group_size * bits / 8) + bi % 32),
        biases(scales + 32) {}

  void fetch(const int k) thread {
    // One address a thread: at 3, 5 and 6 bits an address a word costs a division a word.
    constexpr int words = group_size * bits / 32;
    const int at = k + bj * pack_factor, g = at / group_size, first = at % group_size * bits / 32;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) {
      raw[i] = ((const device uint32_t*)(src + (g + i / words) * (32 * group_size * bits / 8 + 64 * int(sizeof(T)))))[first + i % words];
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_groups; i++) {
      scale[i] = scales[(g + i) * (32 * group_size * bits / 8 + 64 * int(sizeof(T))) / int(sizeof(T))];
      bias[i] = biases[(g + i) * (32 * group_size * bits / 8 + 64 * int(sizeof(T))) / int(sizeof(T))];
    }
  }

  void store(threadgroup T* dst) const thread {
    static_assert(n_vals % 8 == 0, "8-value stores");
    T v[n_vals];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 8) {
      const float s = float(scale[i / group_size]), b = float(bias[i / group_size]);
      if constexpr (bits == 4) {
        const uint word = raw[i / 8];
        const float4 lo = float4(as_type<uchar4>(word & 0x0f0f0f0fu)) * s + b;
        const float4 hi = float4(as_type<uchar4>(word & 0xf0f0f0f0u)) * (s / 16.0f) + b;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          v[i + j * 2] = T(lo[j]);
          v[i + j * 2 + 1] = T(hi[j]);
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 8; j++) {
          const short bit = (i + j) * bits, index = bit / 32, shift = bit % 32;
          uint q = raw[index] >> shift;
          if (shift + bits > 32) q |= raw[index + 1] << (32 - shift);
          v[i + j] = T(s * (q & ((1u << bits) - 1)) + b);
        }
      }
    }
    dst += bi * dst_ld + bj * pack_factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 8) {
      *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
    }
  }
};

template <
    typename T,
    int group_size,
    int bits,
    typename U = T,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int SM = 16>
METAL_FUNC void unsloth_qmm_t_nax_staged_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device U* y,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const int k_end,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK == 64 && BN == 64, "64-column tiles");
  static_assert(SM > 0 && SM % 16 == 0 && BM % SM == 0, "Whole row fragments");
  static_assert(
      sizeof(T) == 2, "Two tiles fit threadgroup memory for 16-bit T");

  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int tile_size = BN * BK_padded;

  using loader_w_t = UnslothQuantizedBlockLoaderStaged<
      T,
      BN,
      BK,
      BK_padded,
      (BM / SM) * SIMD_SIZE,
      group_size,
      bits>;
  using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;

  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  loader_w_t loader_w(
      (const device uint8_t*)w + ulong(y_col / 32) * K_g * (32 * group_size * bits / 8 + 64 * int(sizeof(T))),
      scales + y_col * K_g,
      biases + y_col * K_g,
      K,
      simd_gid,
      simd_lid);

  const int tile_rows = min(BM, M - y_row);
  constexpr int TM = SM / 16;
  const int sm = SM * int(simd_gid);
  const int rows = min(SM, tile_rows - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const device T* x0[TM];
  const device T* x1[TM];
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < TM; m++) {
    const int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
    const int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
    x0[m] = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
    x1[m] = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;
  }

  NAXTile<float, TM, BN / 16> Dtile;
  Dtile.clear();
  vec<T, 4> a_cur[BK / 16][TM][2];
  vec<T, 4> a_next[BK / 16][TM][2];

  loader_w.fetch(0);
  loader_w.store(Ws);
  if (rows > 0) {
    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < BK / 16; s++) {
      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < TM; m++) {
        a_cur[s][m][0] = *(const device vec<T, 4>*)(x0[m] + s * 16);
        a_cur[s][m][1] = *(const device vec<T, 4>*)(x1[m] + s * 16);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0, it = 0; k < k_end; k += BK, it++) {
    const bool more = k + BK < k_end;
    if (more) {
      loader_w.fetch(k + BK);
    }
    if (rows > 0) {
      const int kn = more ? k + BK : k;
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_next[s][m][0] = *(const device vec<T, 4>*)(x0[m] + kn + s * 16);
          a_next[s][m][1] = *(const device vec<T, 4>*)(x1[m] + kn + s * 16);
        }
      }
      const threadgroup T* ws =
          Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BN / 16; j += 2) {
          const threadgroup T* p0 = ws + (j * 16) * BK_padded + s * 16;
          const threadgroup T* p1 = p0 + 16 * BK_padded;
          frag_t b0;
          frag_t b1;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const vec<T, 4> u0 =
                *(const threadgroup vec<T, 4>*)(p0 + h * 8 * BK_padded);
            const vec<T, 4> u1 =
                *(const threadgroup vec<T, 4>*)(p1 + h * 8 * BK_padded);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < TM; m++) {
            frag_t a;
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              a[c] = a_cur[s][m][0][c];
              a[4 + c] = a_cur[s][m][1][c];
            }
            BaseNAXFrag::mma(
                Dtile.frag_at(m, j),
                Dtile.frag_at(m, j + 1),
                a,
                metal::bool_constant<false>{},
                b0,
                b1,
                metal::bool_constant<true>{});
          }
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_cur[s][m][0] = a_next[s][m][0];
          a_cur[s][m][1] = a_next[s][m][1];
        }
      }
    }
    if (more) {
      loader_w.store(Ws + ((it + 1) & 1) * tile_size);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (rows <= 0) {
    return;
  }
  y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }
}

"""
_REPACKED_STAGED_SOURCE = """
threadgroup T Ws[2 * 64 * (64 + 16 / sizeof(T))];
unsloth_qmm_t_nax_staged_impl<T, GS, BITS, T, 64, 64, 64, 16>(
    w, (const device T*)w, (const device T*)w, x, y, Ws, K, N, M, K, pos,
    simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

_REPACKED_STAGED_SWIGLU_STORE = """  const int64_t base_off = (y_row + sm) * static_cast<int64_t>(N) + y_col;
  y += base_off;
  gate += base_off;
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < TM; ++m) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < BN / 16; ++j) {
      thread auto& fr = Dtile.frag_at(m, j);
      const int c = j * 16 + int(sc.x);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; ++i) {
        const int r = m * 16 + int(sc.y) + i * 8;
        if (r < rows) {
          const vec<T, 4> gv = *(const device vec<T, 4>*)(gate + r * static_cast<int64_t>(N) + c);
          STEEL_PRAGMA_UNROLL
          for (short k = 0; k < 4; ++k) {
            const T g = gv[k], u = static_cast<T>(fr[i * 4 + k]);
            const auto y_sig = 1 / (1 + metal::precise::exp(metal::abs(g)));
            const T sig = (g < 0) ? y_sig : 1 - y_sig;
            fr[i * 4 + k] = float((g * sig) * u);
          }
        }
      }
    }
  }
  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }"""


def _repacked_staged_header(swiglu = False):
    if not swiglu:
        return _REPACKED_STAGED_HEADER
    pos = _REPACKED_STAGED_HEADER.index("METAL_FUNC void unsloth_qmm_t_nax_staged_impl(")
    old_store = """  y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }"""
    body = (_REPACKED_STAGED_HEADER[pos:]
            .replace("    device U* y,\n    threadgroup T* Ws,",
                     "    const device T* gate,\n    device U* y,\n    threadgroup T* Ws,", 1)
            .replace(old_store, _REPACKED_STAGED_SWIGLU_STORE, 1))
    return _REPACKED_STAGED_HEADER[:pos] + body


def _repacked_staged_source(batched = False, swiglu = False):
    if not batched:
        # Consecutive column tiles reuse the same activation rows.
        body = _REPACKED_STAGED_SOURCE.replace("x, y, Ws,", "x, gate, y, Ws,", 1) if swiglu else _REPACKED_STAGED_SOURCE
        return ("""uint tile = threadgroup_position_in_grid.x, cols = N / 64;
uint3 pos = uint3(tile % cols, tile / cols, 0);
""" + body)
    return ("uint3 pos = threadgroup_position_in_grid;\n" + _REPACKED_STAGED_SOURCE
            .replace("x, y, Ws,", "x + ulong(pos.z) * M * K, y + ulong(pos.z) * M * N, Ws,")
            .replace("64, 64, 64, 16", "BM, 64, 64, BM / 2"))


@functools.cache
def _repacked_staged_kernel(batched = False, swiglu = False):
    try:
        headers = [nax._mlx_kernel_header(p) for p in _STAGED_QMM_HEADERS]
        if not all(headers):
            return None
        inputs = ["w", "x", "gate", "K", "N", "M"] if swiglu else ["w", "x", "K", "N", "M"]
        return mx.fast.metal_kernel(name = "unsloth_staged_qmm_packed" + "_batched" * batched + "_swiglu" * swiglu,
                                    output_names = ["y"], input_names = inputs,
                                    header = "".join(headers) + _repacked_staged_header(swiglu),
                                    source = _repacked_staged_source(batched, swiglu))
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


_REPACKED_STAGED_VERIFIED = {}
_SPLIT_BUDGET = []
_REPACK_PROBE_KEY = "repack:" + hashlib.sha256(
    (matmul.LANE_PACKED_PROBE_KEY + repr(_STAGED_QMM_HEADERS) + _REPACKED_STAGED_HEADER
     + _repacked_staged_header(True) + _repacked_staged_source(False)
     + _repacked_staged_source(False, True) + inspect.getsource(matmul.probe_lane_packed)).encode()).hexdigest()[:12]


def repacked_staged_supported(N, K, group_size, bits, mode = "affine"):
    return (mode == "affine" and bits in matmul._LANE_BITS and group_size in matmul._LANE_GROUP_SIZES
            and 2048 <= N <= 32768 and 2048 <= K <= 32768
            and N * K <= 1 << 28 and N % 64 == K % 64 == K % group_size == 0)


def _repacked_staged_allowed(rows, n, k, group_size, bits, dtype, *specialization):
    return matmul.record_packed_launch(_repacked_staged_kernel, dtype, group_size, bits, *specialization,
                                       verdicts = inference._packing_cache(_REPACKED_STAGED_VERIFIED),
                                       keys = ((rows, n, k, group_size, bits, dtype),))


def repacked_staged_qmm(x, tile, group_size, bits, *, gate = None, record = True):
    (M, K), N = x.shape, tile.shape[0]
    spec = ("swiglu",) if gate is not None else ()
    if record and not _repacked_staged_allowed(M, N, K, group_size, bits, x.dtype, *spec):
        return None
    kernel = _repacked_staged_kernel(False, True) if gate is not None else _repacked_staged_kernel(False)
    inputs = ([tile, x, gate, mx.array(K, mx.int32), mx.array(N, mx.int32), mx.array(M, mx.int32)]
              if gate is not None else [tile, x, mx.array(K, mx.int32), mx.array(N, mx.int32), mx.array(M, mx.int32)])
    out = kernel(
        inputs = inputs,
        template = [("T", x.dtype), ("GS", group_size), ("BITS", bits)],
        grid = (128 * (N // 64) * -(-M // 64), 1, 1), threadgroup = (128, 1, 1),
        output_shapes = [(M, N)], output_dtypes = [x.dtype])[0]
    return inference._maybe_submit_prefill(out, tile.nbytes) if record else out


def _float_qmm(probe):
    # Probes read stock's float qmm routes; an opt-in MLX_ENABLE_INT8_QMM at probe time would be cached as one.
    @functools.wraps(probe)
    def run():
        with mx.config.scoped_update(MLX_ENABLE_INT8_QMM = 0):
            return probe()
    return run


@_float_qmm
def _stock_split_budget():
    """Probed threadgroup budget of stock's NAX split-K route; None keeps split-K shapes off the packed reader."""
    if _SPLIT_BUDGET:
        return _SPLIT_BUDGET[0]
    from .attention import _stock_runs_nax

    if not _stock_runs_nax() or _repacked_staged_kernel(False) is None:
        return None
    k = 2048
    x = mx.random.normal((64, k), key = mx.random.key(k)).astype(mx.bfloat16)

    def split(tiles):
        weights = mx.quantize(mx.random.normal((64 * tiles, k), key = mx.random.key(tiles)).astype(mx.bfloat16),
                              group_size = 64, bits = 4)
        native = mx.quantized_matmul(x, *weights, transpose = True, group_size = 64, bits = 4)
        unsplit = repacked_staged_qmm(x, matmul.lane_pack(*weights, 64), 64, 4, record = False)
        return not matmul._settled_equal(native, unsplit)

    try:
        low, high = 0, 129   # stock splits `low` tiles (none at 0) and not `high` (a 2-way split caps tiles at 128)
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if split(middle) else (low, middle)
    except (RuntimeError, ValueError) as error:   # inside a function transformation, which cannot evaluate
        matmul._unless_failed_buffer(error)
        return None
    _SPLIT_BUDGET.append(2 * low)
    return 2 * low


def _native_qmm_splits(M, N, K, group_size):
    # A negative count denotes the NAX split kernel, which has no packed reader.
    if nax.stock_qmm_mirrored():
        tiles = (N // 64) * -(-M // (32 if M <= 32 else 64))
        align = max(64, group_size)
        if N % 64 == K % 64 == 0 and tiles * 2 <= 256 and K % (2 * align) == 0:
            budget = _stock_split_budget()
            if budget is None:
                return -1
            # Stock grants 6 per GPU core at K = 2048 and proportionally more for longer K, at most 256.
            budget = min(256, budget * max(K, 2048) // 2048)
            tiles = N // 64 * -(-M // 64)
            splits = 1
            while splits < 4 and tiles * splits * 2 <= budget and K % (splits * 2 * align) == 0 and K // (splits * 2) >= 256:
                splits *= 2
            return -splits if splits > 1 else 1
    return _native_simd_qmm_splits(M, N, K, group_size)


def _native_simd_qmm_splits(M, N, K, group_size):
    align = max(group_size, 32)
    split = min(max(1, 512 // (-(-N // 32) * -(-M // 32))), K // align)
    while split > 1 and K % (split * align):
        split -= 1
    return split


def native_qmm_staged(M, N, K, group_size):
    """Whether the pinned MLX dispatch uses a single 64-row NAX tile per output block."""
    return (nax.stock_qmm_mirrored() and M > 32 and nax.nax_available()
            and repacked_staged_supported(N, K, group_size, 4, "affine")
            and _native_qmm_splits(M, N, K, group_size) == 1
            and _repacked_staged_kernel(False) is not None)


@cache
def _record_prefill_kernel(dtype, bits, bm, aligned, group_size=64):
    shared = "".join(nax._mlx_kernel_header(f) for f in _STAGED_QMM_HEADERS)
    begin = shared.index("METAL_FUNC void qmm_t_nax_tgp_impl(")
    begin = shared.rindex("template <", 0, begin)
    end = shared.index("\n}\n", begin) + 3
    fun = shared[begin:end].replace("qmm_t_nax_tgp_impl(", "compact_qmm(")
    split_capable = "const int k_end," in fun
    output_type = "T," if split_capable else ""
    reduction_end = "K," if split_capable else ""
    fun = fun.replace("QuantizedBlockLoader<", "CompactBlockLoader<")
    fun = fun.replace(
        "  wl += y_col * K_w;\n  scales += y_col * K_g;\n  biases += y_col * K_g;\n", ""
    )
    fun = fun.replace(
        "K, Ws, simd_gid, simd_lid);", "K, Ws, simd_gid, simd_lid, y_col, N);"
    )
    for v in "KNM":
        fun = fun.replace(f"const constant int& {v}", f"const int {v}")
    source = f"""
    const int M = x_shape[0], K = x_shape[1], N = w_shape[0] / (K / GS * (WORDS + 1));
    // Row tile major over a 1-D grid: a 2-D grid of the same tiles ran slower at thousands of rows.
    const int tiles = (N + 63) / 64, tg = threadgroup_position_in_grid.x;
    threadgroup T Ws[64 * (64 + 16 / sizeof(T))];
    compact_qmm<T,GS,BITS,{str(aligned).lower()},{output_type}{bm},64,64,2,2>(
        w, (const device T*)w, (const device T*)w, x, y, Ws, K, N, M, {reduction_end}
        uint3(tg % tiles, tg / tiles, 0), thread_index_in_threadgroup,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
    return mx.fast.metal_kernel(
        name=f"compact_affine_prefill_{matmul._LANE_METAL_TYPES[dtype]}_{bits}_{bm}_{aligned:d}_{group_size}",
        header=shared + _record_header(dtype, None, None, bits, group_size=group_size) + PREFILL_LOADER + fun,
        source=source,
        input_names=["x", "w"],
        output_names=["y"],
    )


def _narrow_prefill(x, tile, k, group_size, bits, encoding, borrow):
    m, n = x.shape[0], tile.shape[0]
    if (n > 8192 or m <= matmul.LANE_QMM_MAX_ROWS or n % 64 != 0 or k % 64 != 0
            or x.dtype != encoding or x.dtype not in (mx.bfloat16, mx.float16)
            or not nax.nax_available() or not nax.stock_qmm_mirrored()):
        return None
    if inference._packing_cache(_REPACKED_STAGED_VERIFIED).get((m, n, k, group_size, bits, x.dtype)) is False:
        return None
    parts = _native_qmm_splits(m, n, k, group_size)
    if parts == -1:
        return None
    shape_key = (n, k, group_size, x.dtype, bits)
    key = (*shape_key, abs(parts) > 1)
    verdicts = inference._packing_cache(_REPACKED_QMM_VERIFIED)
    if verdicts.get(shape_key) is False or (verified := verdicts.get(key)) is False:
        return None
    if verified is None:
        routed = sliced_qmm(x, tile, k, group_size, bits, encoding)
        if routed is None:
            return None
        stock = borrow()
        ref = lambda v: mx.quantized_matmul(v, *stock, transpose = True, group_size = group_size, bits = bits)
        shifted = mx.concatenate((mx.zeros((1,), x.dtype), x.reshape(-1)))[1:].reshape(m, k)
        alt = sliced_qmm(shifted, tile, k, group_size, bits, encoding)
        if alt is None:
            return None
        equal = _equal_bits(routed, ref(x)) & _equal_bits(alt, ref(shifted))
        inference._staged_ready()
        try:
            verified = inference._settled(bool(equal.item()))
        except (RuntimeError, ValueError) as error:
            matmul._unless_failed_buffer(error)
            return None
        verdicts[key] = verified
        return routed if verified else None
    out = sliced_qmm(x, tile, k, group_size, bits, encoding)
    return None if out is None else inference._maybe_submit_prefill(out, tile.nbytes)


def record_prefill(x, w, n, bits, *, group_size=64):
    m, k = x.shape
    assert k % 64 == k % group_size == 0 and n % 32 == 0 and w.size == n * (k * bits // 32 + k // group_size)
    if (y := _narrow_prefill(x, w.reshape(n, -1), k, group_size, bits, x.dtype,
                             lambda: record_unpack(w, n, k, x.dtype, bits, group_size=group_size))) is not None:
        return y
    bm = 32 if m <= 32 else 64
    return _record_prefill_kernel(x.dtype, bits, bm, n % 64 == 0, group_size)(
        inputs=[x, w.reshape(-1)],
        grid=(128 * -(-n // 64) * -(-m // bm), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )[0]


def record_unpack(w, n, k, dtype, bits, *, group_size=64):
    return matmul.lane_unpack(w.reshape(n, -1), group_size, dtype, bits=bits)

_serving_verified = set()


# Adapt only the addressing in MLX's affine QMV and 32x32x32 split-K loaders.
_PREFILL_WIDE = (
    ("const device uint8_t* wrow = (const device uint8_t*)w + row * in_vec_size_w;",
     "const device uint8_t* wrow = (const device uint8_t*)w + ulong(row / 32) * in_vec_size_g * (32 * group_size * bits / 8 + 64 * int(sizeof(T)));"),
    ("  const device T* srow = scales + row * in_vec_size_g;\n  const device T* brow = biases + row * in_vec_size_g;", ""),
    ("U scale = srow[g];\n    U bias = brow[g];",
     """const device uint8_t* tile = wrow + ulong(g) * (32 * group_size * bits / 8 + 64 * int(sizeof(T)));
    const device T* meta = (const device T*)(tile + 32 * group_size * bits / 8) + row % 32;
    U scale = meta[0], bias = meta[32];"""),
    ("wrow + k0 * bits / 8", "tile + (row % 32) * (group_size * bits / 8) + sc * bits"),
    ("x + min(vec0 + v, M - 1) * in_vec_size", "x + ulong(min(vec0 + v, M - 1)) * in_vec_size"),
    ("y[(vec0 + v) * out_vec_size + out_row]", "y[ulong(vec0 + v) * out_vec_size + out_row]"),
)
_PREFILL_SPLIT = (
    ("""src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(scales_ + bi * src_ld / group_size),
        biases(biases_ + bi * src_ld / group_size) {}""",
     """src(src_ + bi * (group_size * bits / 8) + bj * bytes_per_pack),
        scales((const device T*)(src_ + 32 * group_size * bits / 8) + bi),
        biases(scales + 32) {}"""),
    ("src += tile_stride;", "src += group_step_cnt == group_steps - 1 ? (32 * group_size * bits / 8 + 64 * int(sizeof(T))) - (group_steps - 1) * tile_stride : tile_stride;"),
    ("scales++;\n          biases++;", "scales += (32 * group_size * bits / 8 + 64 * int(sizeof(T))) / int(sizeof(T));\n          biases += (32 * group_size * bits / 8 + 64 * int(sizeof(T))) / int(sizeof(T));"),
    ("wl += y_col * K_w;\n  scales += y_col * K_g;\n  biases += y_col * K_g;",
     "wl += ulong(y_col / 32) * K_g * (32 * group_size * bits / 8 + 64 * int(sizeof(T)));"),
)
_PREFILL_WIDE_CALL = """
    int K = x_shape[1], M = x_shape[0], N = w_shape[0];
    qmv_wide_impl<T, GS, BITS, VECS, 8>(w, (const device T*)w, (const device T*)w, x, y, K, N, M,
        threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
# MLX flattens row-contiguous x, including when it copies a noncontiguous last matrix.
_PREFILL_FLATTEN = """
    int K = x_shape[x_ndim - 1], Tm = x_shape[x_ndim - 2];
    bool flat = x_strides[x_ndim - 1] != 1 || x_strides[x_ndim - 2] != K;
    if (!flat) {
        flat = true;
        size_t stride = size_t(K) * Tm;
        for (int d = x_ndim - 3; d >= 0; --d) {
            if (x_shape[d] > 1 && x_strides[d] != stride) flat = false;
            stride *= x_shape[d];
        }
    }
"""
_PREFILL_BATCH_WIDE = _PREFILL_FLATTEN + """
    int N = w_shape[0], M = rows_shape[0];
    const int TILES = (Tm + BLOCK - 1) / BLOCK;
    const int WIDTH = TOTAL ? (M + VECS - 1) / VECS : M / Tm * TILES;
    uint3 pos = threadgroup_position_in_grid;
    if (flat) {
        if (!TOTAL || pos.x * VECS >= M) return;
        qmv_wide_impl<T, GS, BITS, VECS, 8>(w, (const device T*)w, (const device T*)w, rows, y, K, N, M,
            pos, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
    } else if (LOCAL) {
        for (uint index = pos.x; index < uint(M / Tm * TILES); index += WIDTH) {
            if constexpr (SINGLE) {
""" + matmul._PACKED_NATIVE_QMV.replace("int row = threadgroup_position_in_grid.x, K = x_shape[1], N = w_shape[0];",
                                       "int row = index;").replace("x + ulong(row)", "rows + ulong(row)").replace("const device E*", "const device T*") \
    .replace("                if (MAGNITUDE) { s = abs(s); b = abs(b) + OFFSET * s; }", "") + """
            } else {
                int batch = index / TILES;
                pos.x = index % TILES;
                qmv_wide_impl<T, GS, BITS, BLOCK, 8>(w, (const device T*)w, (const device T*)w,
                    rows + ulong(batch) * Tm * K, y + ulong(batch) * Tm * N, K, N, Tm,
                    pos, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            }
        }
    }
"""
_PREFILL_SPLIT_CALL = """
    threadgroup T Xs[32 * (32 + 16 / sizeof(T))], Ws[32 * (32 + 16 / sizeof(T))];
    int part = threadgroup_position_in_grid.z, span = x_shape[1] / SPLITS;
    int K = x_shape[1], M = x_shape[0], N = w_shape[0];
    w += ulong(part) * (span / GS) * (GS * BITS + 16 * int(sizeof(T)));
    qmm_t_impl<T, GS, BITS, true, float, 32, 32, 32>(w, (const device T*)w, (const device T*)w, x + part * span,
        y + ulong(part) * M * N, Xs, Ws, K, N, M, span, threadgroup_position_in_grid,
        thread_index_in_threadgroup, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""


_RESIDENT_PREFILL_WIDE = """
    uint lane = thread_index_in_simdgroup;
    uint partition = simdgroup_index_in_threadgroup;
    uint base = threadgroup_position_in_grid.x * 32;
    if (original_strides[2] != 1 || original_strides[1] != K || original_strides[0] == K) {
        float result[M] = {};
        bool unsafe = false;
        for (uint g = partition; g < K / 64; g += 8) {
            auto block = tile + ((base / 32) * (K / 64) + g) * 288;
            auto meta = (const device T*)(block + 256);
            float s = meta[lane], b = meta[32 + lane];
            unsafe |= s != 0.0f && !(abs(s) >= 0x1p-100f && abs(s) <= 0x1p100f);
            uint4 codes[2] = {((const device uint4*)block)[lane * 2], ((const device uint4*)block)[lane * 2 + 1]};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint code = codes[j / 4][j % 4];
                float w[8], power = s * 16777216.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    half2 h = as_type<half2>((code >> (4 * i)) & 0x000f000fu);
                    w[i] = float(h.x) * power + b;
                    w[i + 4] = float(h.y) * power + b;
                }
                #pragma unroll
                for (int v = 0; v < M; ++v) {
                    auto values = x + v * K + g * 64 + j * 8;
                    float acc = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc += float(values[i]) * w[i];
                    result[v] += acc;
                }
            }
        }

        // Rescaling must stay in range. Recompute with the stock nibble decoder otherwise.
        if (simd_any(unsafe)) {
            for (int v = 0; v < M; ++v) result[v] = 0;
            for (uint g = partition; g < K / 64; g += 8) {
                auto block = tile + ((base / 32) * (K / 64) + g) * 288;
                auto meta = (const device T*)(block + 256);
                float s = meta[lane], b = meta[32 + lane];
                uint4 codes[2] = {((const device uint4*)block)[lane * 2], ((const device uint4*)block)[lane * 2 + 1]};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint code = codes[j / 4][j % 4];
                    float w[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        w[i] = float((code >> (8 * (i / 2))) & ((i % 2) ? 240u : 15u))
                             * ((i % 2) ? s / 16.0f : s) + b;
                    }
                    #pragma unroll
                    for (int v = 0; v < M; ++v) {
                        auto values = x + v * K + g * 64 + j * 8;
                        float acc = 0;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc += float(values[i]) * w[i];
                        result[v] += acc;
                    }
                }
            }
        }

        // Transpose the partials back to the stock QMV lane order before reducing.
        threadgroup float part[M][8][32];
        for (int v = 0; v < M; ++v) part[v][partition][lane] = result[v];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint outcol = partition * 4 + lane / 8, l = lane % 8;
        for (int v = 0; v < M; ++v) {
            float a = part[v][l][outcol];
            a += simd_shuffle_down(a, 4);
            a += simd_shuffle_down(a, 2);
            a += simd_shuffle_down(a, 1);
            if (l == 0) y[v * N + base + outcol] = T(a);
        }
    } else {
        // Gaps between matrices select stock's one-row QMV for each request.
        uint col = base + partition * 4;
        for (uint row = 0; row < M; ++row) {
            float result[4] = {};
            for (int k = 0; k < K; k += 512) {
                int g = (k + lane * 16) / 64;
                auto block = tile + ((ulong(col / 32) * (K / 64) + g) * 288);
                auto meta = (const device T*)(block + 256) + col % 32;
                float values[16];
                float sum = load_vector<T, float, 16, 4>(x + row * K + k + lane * 16, values);
                for (int r = 0; r < 4; ++r) {
                    auto codes = (const device uint8_t*)(block + ((col + r) % 32) * 8 + (lane % 4) * 2);
                    float s = meta[r], b = meta[32 + r];
                    result[r] += qdot<float, 16, 4>(codes, values, s, b, sum);
                }
            }
            for (int r = 0; r < 4; ++r) {
                float value = simd_sum(result[r]);
                if (lane == 0) y[row * N + col + r] = T(value);
            }
        }
    }
"""


@functools.cache
def _prefill_header(wide):
    paths = (("quantized.h", "qvm_impl"),) if wide else (
        ("steel/gemm/loader.h", None), ("steel/gemm/mma.h", None), ("quantized.h", "qmm_n_impl"))
    headers = [nax._mlx_kernel_header(path, stop) for path, stop in paths]
    if not all(headers):
        return None
    body = headers[-1]
    if not wide:
        start = body.find("struct QuantizedBlockLoader")
        end = body.find("\n};", start)
        if start < 0 or end < 0:
            return None
        loader = body[start:end]
        for old, new in _PREFILL_SPLIT[:-1]:
            if loader.count(old) != 1:
                return None
            loader = loader.replace(old, new)
        body = body[:start] + loader + body[end:]
    for old, new in (_PREFILL_WIDE if wide else _PREFILL_SPLIT[-1:]):
        if body.count(old) != 1:
            return None
        body = body.replace(old, new)
    entry = "qmv_wide_impl" if wide else "qmm_t_impl"
    start = body.find(f"METAL_FUNC void {entry}(")
    end = body.find(") {", start)
    if start < 0 or end < 0:
        return None
    return "".join(headers[:-1]) + body[:start] + body[start:end].replace("const constant int&", "int") + body[end:]


@functools.cache
def _prefill_kernel(wide):
    header = _prefill_header(wide)
    return header and mx.fast.metal_kernel(name = "unsloth_packed_qmv_wide" if wide else "unsloth_packed_qmm_splitk",
                                           input_names = ["x", "w"], output_names = ["y"], header = header,
                                           source = _PREFILL_WIDE_CALL if wide else _PREFILL_SPLIT_CALL)


_VECTOR_LIMITS = []


def _wide_product(x, tile, bits = 4, group_size = 64):
    vecs = _vectors(x.shape[0])
    return _prefill_kernel(True)(inputs = [x, tile], template = [("T", x.dtype), ("BITS", bits), ("GS", group_size), ("VECS", vecs)],
                         grid = (32 * -(-x.shape[0] // vecs), tile.shape[0] // 4, 1), threadgroup = (32, 2, 1),
                         output_shapes = [(x.shape[0], tile.shape[0])], output_dtypes = [x.dtype])[0]


@_float_qmm
def _stock_vector_limits():
    """K is an odd number of groups of 64, so stock takes neither qmv_nax nor its NAX split."""
    if _VECTOR_LIMITS:
        return _VECTOR_LIMITS[0]
    from .attention import _stock_runs_nax

    if not _stock_runs_nax() or not _prefill_kernel(True):
        return None
    limits = []
    try:
        for size in (1984, 4032, 4160):
            weights = mx.quantize(mx.random.uniform(shape = (size, size), key = mx.random.key(size)).astype(mx.bfloat16),
                                  group_size = 64, bits = 4)
            tile, x = matmul.lane_pack(*weights, 64), mx.random.normal((64, size), key = mx.random.key(1)).astype(mx.bfloat16)
            stock = lambda rows: mx.quantized_matmul(x[:rows], *weights, transpose = True, group_size = 64, bits = 4)
            limit = next((rows for rows in range(2, 65) if not _same(_wide_product(x[:rows], tile), stock(rows))), None)
            if limit is None or limit == 2:   # the copy must match stock's qmv_wide where stock runs it
                _VECTOR_LIMITS.append(None)
                return None
            limits.append(limit)
    except (RuntimeError, ValueError) as error:   # inside a function transformation, which cannot evaluate
        matmul._unless_failed_buffer(error)
        return None
    _VECTOR_LIMITS.append(tuple(limits))
    return _VECTOR_LIMITS[0]


def _vector_limit(n, k):
    limits = _stock_vector_limits()
    if limits is None:
        return None
    dims = max(n, k)
    return limits[0] if dims <= 2048 else limits[1] if dims <= 4096 else limits[2]


def _prefill_route(rows, n, k, bits = 4, group_size = 64):
    limit = _vector_limit(n, k)
    if limit is None or _stock_split_budget() is None:
        return -1
    # MLX_ENABLE_INT8_QMM is read per launch, and stock then runs int8 kernels the mirrored routes do not model.
    return _stock_route(rows, n, k, limit, bits, group_size, nax.stock_qmm_mirrored())


@functools.cache
def _stock_route(rows, n, k, limit, bits = 4, group_size = 64, mirrored = True):
    if mirrored:
        # Offsets can select either qmv_wide or qmv_nax (from 4 rows at 4 bits, 6 at others) for the same shape.
        if (4 if bits == 4 else 6) <= rows <= 16 and n >= 512 and k >= 1024 and n % 32 == k % 128 == 0:
            return -1
        if 8 <= rows < limit and rows * n >= 16384 and n % 64 == k % 128 == 0 and n // 32 <= 256:
            return -1
    if rows < limit:
        return 0
    return _native_qmm_splits(rows, n, k, group_size)


def _prefill_product(x, tile, parts, bits, *, record = True, group_size = 64):
    rows, _ = x.shape
    n = tile.shape[0]
    if parts < 0:
        return None
    if parts == 1:
        return repacked_staged_qmm(x, tile, group_size, bits, record = record)
    if parts == 0:
        matmul.record_packed_launch(_prefill_kernel, True, _vectors(rows), bits)
        return _wide_product(x, tile, bits, group_size)
    matmul.record_packed_launch(_prefill_kernel, False, parts, bits)
    y, = _prefill_kernel(False)(inputs = [x, tile], template = [("T", x.dtype), ("BITS", bits), ("GS", group_size), ("SPLITS", parts)],
                         grid = (32 * (n // 32), 2 * -(-rows // 32), 2 * parts), threadgroup = (32, 2, 2),
                         output_shapes = [(parts, rows, n)], output_dtypes = [mx.float32])
    return _sum_parts(y, x)


@functools.cache
def _batch_wide_kernel():
    return mx.fast.metal_kernel(name = "unsloth_packed_batched_qmv", input_names = ["x", "rows", "w"],
                                output_names = ["y"], header = _prefill_header(True), source = _PREFILL_BATCH_WIDE,
                                ensure_row_contiguous = False)


def _vectors(rows):
    tiles = (rows + 4) // 5
    return -(-rows // tiles)


@functools.cache
def _resident_wide_kernel(n, k, rows):
    return mx.fast.metal_kernel(name = f"unsloth_resident_wide_{n}_{k}_{rows}",
                                input_names = ["original", "x", "tile"], output_names = ["y"],
                                ensure_row_contiguous = False, source = _RESIDENT_PREFILL_WIDE,
                                header = nax._mlx_kernel_header("quantized.h", "qouter"))


def _resident_wide(x, tile, n, k):
    rows = x.shape[0]
    matmul.record_packed_launch(_resident_wide_kernel, rows)
    y, = _resident_wide_kernel(n, k, rows)(inputs = [x, mx.contiguous(x), tile],
        template = [("T", x.dtype), ("M", rows), ("N", n), ("K", k)],
        grid = (8 * n, 1, 1), threadgroup = (256, 1, 1),
        output_shapes = [(rows, 1, n)], output_dtypes = [x.dtype])
    return y


def _batch_wide(x, flat, tile, total, local, bits, group_size = 64):
    rows, _ = flat.shape
    n, t = tile.shape[0], x.shape[-2]
    vecs, block = _vectors(rows), _vectors(t)
    tiles = -(-t // block)
    width = -(-rows // vecs) if total else rows // t * tiles
    matmul.record_packed_launch(_batch_wide_kernel, total, local, t == 1, vecs, block, bits)
    return _batch_wide_kernel()(inputs = [x, flat, tile], template = [
        ("T", x.dtype), ("BITS", bits), ("GS", group_size), ("TOTAL", total), ("LOCAL", local), ("SINGLE", t == 1),
        ("VECS", vecs), ("BLOCK", block)],
        grid = (32 * width, n // 4, 1), threadgroup = (32, 2, 1),
        output_shapes = [(rows, n)], output_dtypes = [x.dtype])[0]


_LAYOUT_SOURCE = _PREFILL_FLATTEN + "y[0] = flat;"


@functools.cache
def _layout_kernel():
    return mx.fast.metal_kernel(name = "unsloth_packed_row_layout", input_names = ["x"], output_names = ["y"],
                                source = _LAYOUT_SOURCE, ensure_row_contiguous = False)


def repacked_batched_qmm(x, tile, rows, *, record = True, bits = 4, group_size = 64):
    (total, k), n = x.shape, tile.shape[0]
    bm = 64
    if record and not _repacked_staged_allowed(rows, n, k, group_size, bits, x.dtype, bm):
        return None
    return _repacked_staged_kernel(True)(
        inputs = [tile, x, mx.array(k, mx.int32), mx.array(n, mx.int32), mx.array(rows, mx.int32)],
        template = [("T", x.dtype), ("GS", group_size), ("BITS", bits), ("BM", bm)],
        grid = (64 * (n // 64), -(-rows // bm), total // rows), threadgroup = (64, 1, 1),
        output_shapes = [(total, n)], output_dtypes = [x.dtype])[0]


def _batched_product(x, flat, tile, n, k, bits, group_size = 64):
    rows, t = flat.shape[0], x.shape[-2]
    # At local heights 4–16, row-gapped Fast Verify batches match stock's batched qmv_wide bitwise. Matrix copies take the flat route.
    parts, wide_local = _prefill_route(rows, n, k, bits, group_size), t < _vector_limit(n, k)
    if parts == 0 and wide_local:
        return _batch_wide(x, flat, tile, True, True, bits, group_size)
    if parts == 1 and t > 32:
        return _prefill_product(flat, tile, 1, bits, group_size = group_size)
    wide = _batch_wide(x, flat, tile, parts == 0, wide_local, bits, group_size) if parts == 0 or wide_local else None
    total = wide if parts == 0 else _prefill_product(flat, tile, parts, bits, group_size = group_size)
    if total is None:
        return None
    local = wide if wide_local else repacked_batched_qmm(flat, tile, t, bits = bits, group_size = group_size)
    if local is None:
        return None
    matmul.record_packed_launch(_layout_kernel, parts, wide_local, t <= 32)
    layout, = _layout_kernel()(inputs = [x], grid = (1, 1, 1), threadgroup = (1, 1, 1),
                               output_shapes = [()], output_dtypes = [mx.bool_])
    return mx.where(layout, total, local)


@mx.compile
def _sum_parts(parts, x):
    acc = mx.array(0, parts.dtype)
    for term in parts:
        acc = acc + term
    return acc.astype(x.dtype)


_BATCH_QMM_ROWS = (32, 33)


@functools.cache
def _prefill_probe_key():
    headers = (_prefill_header(True), _prefill_header(False))
    if all(headers) and all(_repacked_staged_kernel(batched) is not None for batched in (False, True)):
        return "repack_short_prefill:" + hashlib.sha256(
            ("".join(headers) + _PREFILL_WIDE_CALL + _PREFILL_SPLIT_CALL + _PREFILL_BATCH_WIDE + _RESIDENT_PREFILL_WIDE + _LAYOUT_SOURCE
             + repr(_STAGED_QMM_HEADERS) + _REPACKED_STAGED_HEADER + _repacked_staged_source(False) + _repacked_staged_source(True)
             + repr(_BATCH_QMM_ROWS) + inspect.getsource(_stock_vector_limits)
             + inspect.getsource(_stock_split_budget)).encode()).hexdigest()


def _same(got, expected):
    return matmul._settled_equal(got, expected)


def _equal_bits(got, expected, view = mx.uint16):
    return mx.array_equal(got.view(view), expected.view(view))


def _settled_batch(checks):
    if not checks:
        return []
    mx.eval(*checks)
    results = [bool(c.item()) for c in checks]
    if not all(results):
        mx.synchronize()
    return results


def _matches_batched_qmm(x, tile, stock, bits = 4, group_size = 64):
    rows, k = x.shape
    checks = []
    for t in _BATCH_QMM_ROWS:
        if t < _vector_limit(tile.shape[0], k):
            continue
        if t > rows:
            return False
        batch = mx.stack((x[:t], -x[:t]))
        expected = mx.quantized_matmul(batch, *(a[None] for a in stock), transpose = True, group_size = group_size, bits = bits)
        result = repacked_batched_qmm(batch.reshape(-1, k), tile, t, record = False, bits = bits, group_size = group_size).reshape(expected.shape)
        checks.append(_equal_bits(result, expected))
    return all(_settled_batch(checks))


def probe_prefill():
    for dtype in (mx.bfloat16, mx.float16):
        for n, k in ((5120, 6144), (8256, 2048)):
            weights = mx.quantize(mx.random.uniform(shape = (n, k), key = mx.random.key(n)).astype(dtype),
                                  group_size = 64, bits = 4)
            tile = matmul.lane_pack(*weights, 64)
            x = mx.random.normal((max(_BATCH_QMM_ROWS), k), key = mx.random.key(k)).astype(dtype)
            assert _matches_batched_qmm(x, tile, weights), (dtype, n, k)
            for rows in (2, 3, 4, 5, 8, 9, 10, 11, 16, 17, 32):
                parts = _prefill_route(rows, n, k)
                if parts >= 0:
                    assert _same(_prefill_product(x[:rows], tile, parts, 4), mx.quantized_matmul(
                        x[:rows], *weights, transpose = True, group_size = 64, bits = 4)), (dtype, n, k, rows)

            for batch in (2, 3, 4):
                if _prefill_route(batch, n, k) < 0:
                    continue
                samples = x[:batch * 2].reshape(batch, 2, k)
                for inputs in (samples[:, :1], mx.contiguous(samples[:, :1])):
                    assert _same(_prefill_project(inputs, tile, 4), mx.quantized_matmul(
                        inputs, *weights, transpose = True, group_size = 64, bits = 4)), (dtype, n, k, batch)


_verified = {}
_checked_until = {}
_batched_verified = {}


def _probe_available():
    if not nax.stock_qmm_mirrored() or not nax.nax_available():
        return False
    key = _prefill_probe_key()
    return key is not None and nax.kernel_probe_passed(key, __name__, "probe_prefill")


def prefill_key(module, dtype):
    return (*module.logical_shape, dtype, module.bits, module.group_size)


def prefill_prepare(module, x, stock):
    bits, group_size = module.bits, module.group_size
    shape = prefill_key(module, x.dtype)
    previous = _verified.get(shape)
    checked = _checked_until.get(shape, 1) if previous is not None else 1
    n, k = module.logical_shape
    if (x.shape[0] <= checked or not _probe_available() or _vector_limit(n, k) is None
            or _stock_split_budget() is None):
        return
    tile = module.repacked
    verified = set(previous or ())
    staged_ok = repacked_staged_supported(n, k, group_size, bits)
    candidates = []
    for rows in range(checked + 1, x.shape[0] + 1):
        parts = _prefill_route(rows, n, k, bits, group_size)
        if parts >= 0 and (parts != 1 or staged_ok):
            candidates.append((rows, parts))
    # Bound temporary output buffers per batch so wide heads do not raise peak memory.
    max_chunk_bytes = 128 << 20
    index = 0
    while index < len(candidates):
        grouped, flat, chunk_bytes = [], [], 0
        while index < len(candidates):
            rows, parts = candidates[index]
            est = rows * n * 2 * (4 if parts == 1 else 2)
            if grouped and (len(grouped) >= 8 or chunk_bytes + est > max_chunk_bytes):
                break
            index += 1
            got = _prefill_product(x[:rows], tile, parts, bits, record = False, group_size = group_size)
            if got is None:
                continue
            expected = mx.quantized_matmul(x[:rows], *stock, transpose = True, group_size = group_size, bits = bits)
            row_checks = [_equal_bits(got, expected)]
            if parts == 1:  # an unaligned activation can select the unstaged stock kernel for the same shape
                shifted = mx.concatenate((mx.zeros((1,), x.dtype), x[:rows].reshape(-1)))[1:].reshape(rows, k)
                shifted_got = _prefill_product(shifted, tile, parts, bits, record = False, group_size = group_size)
                if shifted_got is None:
                    continue
                row_checks.append(_equal_bits(shifted_got, mx.quantized_matmul(
                    shifted, *stock, transpose = True, group_size = group_size, bits = bits)))
            if rows in (2, 3, 4, 8):
                compiled = _compiled_project((n, k), bits, group_size)(x[:rows, None], tile)
                if compiled is None:
                    continue
                row_checks.append(_equal_bits(compiled.reshape(expected.shape), expected))
            grouped.append((rows, len(flat), len(row_checks)))
            flat.extend(row_checks)
            chunk_bytes += est
        results = _settled_batch(flat)
        for rows, offset, count in grouped:
            if all(results[offset:offset + count]):
                verified.add(rows)
    _verified[shape] = frozenset(verified)
    _checked_until[shape] = x.shape[0]
    if previous is not None:
        return
    if repacked_staged_supported(n, k, group_size, bits):
        _batched_verified[shape] = _matches_batched_qmm(x, tile, stock, bits, group_size)


def prefill_ready(module, x):
    n, k = module.logical_shape
    rows, local = x.size // k, x.shape[-2]
    shape = prefill_key(module, x.dtype)
    if rows < 2 or not nax.nax_available() or not nax.stock_qmm_mirrored():
        return False
    parts = _prefill_route(rows, n, k, module.bits, module.group_size)
    verified = rows in _verified.get(shape, ()) or (rows != local and local <= 32 and shape in _verified
               and parts == 1 and native_qmm_staged(rows, n, k, module.group_size))
    if not verified:
        return False
    return rows == local or local < _vector_limit(n, k) or _batched_verified.get(shape, False)


def _prefill_project(x, tile, bits, group_size = 64):
    n, k = tile.shape[0], x.shape[-1]
    source = mx.stop_gradient(x)
    attach = repacked_input_derivative(group_size, bits = bits)
    # The resident reader decodes 4-bit codes.
    if (bits == 4 and group_size == 64 and x.ndim == 3 and x.shape[1] == 1 and 2 <= x.shape[0] <= 4 and x.dtype == mx.bfloat16
            and n % 32 == 0 and k % 512 == 0 and _prefill_route(x.shape[0], n, k) == 0):
        return attach(x, _resident_wide(source, tile, n, k), tile)
    flat = mx.contiguous(source.reshape(-1, k))
    y = (_prefill_product(flat, tile, _prefill_route(flat.shape[0], n, k, bits, group_size), bits, group_size = group_size) if flat.shape[0] == x.shape[-2] else
         _batched_product(source, flat, tile, n, k, bits, group_size))
    return None if y is None else attach(x, y.reshape(*x.shape[:-1], n), tile)


@functools.lru_cache(maxsize = 128)
def _compiled_project(shape, bits = 4, group_size = 64):
    # MLX searches a function's traces by shape and stream. Keep different projections in separate caches.
    return mx.compile(lambda x, tile: _prefill_project(x, tile, bits, group_size))


def prefill_project(module, x):
    tile, bits, group_size = module.repacked, module.bits, module.group_size
    rows = x.size // x.shape[-1]
    if rows != x.shape[-2] and rows <= 8:
        matmul.record_packed_launch(_compiled_project, x.shape)
        return _compiled_project((tile.shape[0], x.shape[-1]), bits, group_size)(x, tile)
    return _prefill_project(x, tile, bits, group_size)


_SLICE_LOADER = """
template <typename T, typename E, int BN, int BK, int LD, int THREADS, int GS, int BITS>
struct SlicedAffineLoader {
    MLX_MTL_CONST int PACK = get_pack_factor<BITS, 8>();
    MLX_MTL_CONST int BYTES = get_bytes_per_pack<BITS>();
    MLX_MTL_CONST int CB = GS * BITS / 8, BLOCK = 32 * CB + 64 * sizeof(E);
    MLX_MTL_CONST int PACKS = BK / PACK, READS = BN * PACKS < THREADS ? 1 : BN * PACKS / THREADS;
    const int row, col;
    const device uchar* src;
    threadgroup T* dst;
    int k = 0;

    SlicedAffineLoader(const device uchar* src, const device T*, const device T*, int weight_k,
                       threadgroup T* dst, uint simd, uint lane) thread
        : row((simd * 32 + lane) * READS / PACKS), col((simd * 32 + lane) * READS % PACKS),
          src(src + ulong(row / 32) * (weight_k / GS) * BLOCK), dst(dst) {}

    void load_safe(short2 bounds) const thread {
        if (row >= BN) return;
        auto dst_row = dst + row * LD + col * PACK;
        if (row >= bounds.y) {
            for (int i = 0; i < READS * PACK; ++i) dst_row[i] = T(0);
            return;
        }
        #pragma unroll
        for (int i = 0; i < READS; ++i) {
            int j = k + (col + i) * PACK;
            auto block = src + ulong(j / GS) * BLOCK;
            auto meta = (const device E*)(block + 32 * CB) + row % 32;
            auto codes = block + row % 32 * CB + (j % GS) / PACK * BYTES;
            dequantize<T, PACK, BITS>(codes, T(meta[0]), T(meta[32]), dst_row + i * PACK);
        }
    }

    void load_unsafe() const thread { load_safe(short2(BK, BN)); }
    void next() thread { k += BK; }
};
"""


def _kernel_function(header, name):
    start = header.index(f"METAL_FUNC void {name}(")
    body = header.index(") {", start)
    end = header.index("\n}", body) + 2
    return header[header.rindex("\ntemplate <", 0, start):start] + header[start:body].replace(
        "const constant int&", "const int").replace("constant int&", "const int").replace(name, "sliced_qmm").replace(
        "uint3 tid", "int weight_k, uint3 tid") + header[body:end]


@functools.cache
def _sliced_qmm_kernel(kind):
    staged = kind == "staged"
    if staged:
        headers = _STAGED_QMM_HEADERS
        body = _REPACKED_STAGED_HEADER
        entry = "unsloth_qmm_t_nax_staged_impl"
        code = body[:body.index("\ntemplate <", body.index("struct UnslothQuantizedBlockLoaderStaged"))]
        body = _kernel_function(body, entry).replace("* K_g *", "* (weight_k / group_size) *").replace(
            "      K,\n      simd_gid,", "      weight_k,\n      simd_gid,")
    else:
        header, entry = (("quantized_nax.h", "qmm_t_nax_tgp_impl") if kind == "nax"
                         else ("quantized.h", "qmm_t_impl"))
        headers = (("steel/utils.h", "steel/gemm/nax.h", "quantized_utils.h", header) if kind == "nax"
                   else ("steel/gemm/loader.h", "steel/gemm/mma.h", header))
        body = _kernel_function(nax._mlx_kernel_header(header), entry)
        start = body.index("using loader_w_t")
        end = body.index(";", start)
        body = (body[:start] + "using loader_w_t = SlicedAffineLoader<T, E, BN, BK, BK_padded, WM * WN * SIMD_SIZE, "
                "group_size, bits>" + body[end:])
        body = body.replace("template <", "template <typename E, ", 1)
        body = body.replace("wl += y_col * K_w;", "wl += ulong(y_col / 32) * (weight_k / group_size) * "
                             "(32 * group_size * bits / 8 + 64 * sizeof(E));").replace(
            "loader_w(wl, scales, biases, K,", "loader_w(wl, scales, biases, weight_k,")
        code = _SLICE_LOADER
    prefix = "".join(nax._mlx_kernel_header(name) for name in headers)
    args = ("<T, GS, BITS, U, 64, 64, 64, 16>" if staged else
            "<E, T, GS, BITS, ALIGNED, U, BM, BK, BN>")
    sources = "xs, ws" if kind == "simd" else "ws"
    threads = "" if staged else "thread_index_in_threadgroup, "
    input_scratch = "threadgroup T xs[BM * (BK + 16 / sizeof(T))];" if kind == "simd" else ""
    source = f"""
    {input_scratch}
    threadgroup T ws[{2 if staged else 1} * BN * (BK + 16 / sizeof(T))];
    uint3 pos = threadgroup_position_in_grid;
    const int M = x_shape[0], PARTS = int(threadgroups_per_grid.z), SPAN = K / PARTS;
    constexpr int BLOCK = 32 * GS * BITS / 8 + 64 * sizeof(E);
    const auto codes = (const device uint*)((const device uchar*)w + ulong((WK - K + pos.z * SPAN) / GS) * BLOCK);
    sliced_qmm{args}(codes, (const device T*)codes, (const device T*)codes, x + pos.z * SPAN,
        y + ulong(pos.z) * M * N, {sources}, K, N, M, SPAN, WK, pos, {threads}
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
    return mx.fast.metal_kernel(name = f"unsloth_packed_qmm_slice_{kind}", input_names = ["x", "w"],
                                output_names = ["y"], header = prefix + code + body, source = source)


@functools.cache
def _sliced_qmv_kernel(quad):
    prefix = _prefill_header(True)
    if quad:
        body = _kernel_function(prefix, "qmv_quad_impl")
        start, end = body.index("  w += out_row"), body.index("  x += tid.x")
        body = body[:start] + body[end:]
        start, end = body.index("    auto wl ="), body.index("      result[row]", body.index("    auto wl ="))
        body = body[:start] + """
    const int n = row * quads_per_simd + out_row;
    if (n < out_vec_size) {
      constexpr int CB = group_size * bits / 8, BLOCK = 32 * CB + 64 * sizeof(E);
      const int k = quad_lid * values_per_thread;
      auto block = (const device uchar*)w + (ulong(n / 32) * (weight_k / group_size) + k / group_size) * BLOCK;
      auto meta = (const device E*)(block + 32 * CB) + n % 32;
      auto wl = block + n % 32 * CB + k % group_size * bits / 8;
      U s = meta[0], b = meta[32];
""" + body[end:]
        call = ("<E, T, GS, BITS, K>(codes, (const device T*)codes, (const device T*)codes, x, y, K, N, WK, "
                "threadgroup_position_in_grid, quadgroup_index_in_threadgroup, thread_index_in_quadgroup);")
    else:
        body = _kernel_function(prefix, "qmv_wide_impl").replace(
            "* in_vec_size_g * (32 * group_size", "* (weight_k / group_size) * (32 * group_size").replace(
            "64 * int(sizeof(T))", "64 * int(sizeof(E))").replace("const device T* meta", "const device E* meta").replace(
            "(const device T*)(tile +", "(const device E*)(tile +")
        call = ("<E, T, GS, BITS, VECS, 8>(codes, (const device T*)codes, (const device T*)codes, x, y, K, N, M, WK, "
                "threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);")
    body = body.replace("template <", "template <typename E, ", 1)
    source = """
    constexpr int BLOCK = 32 * GS * BITS / 8 + 64 * sizeof(E);
    const auto codes = (const device uint*)((const device uchar*)w + ulong((WK - K) / GS) * BLOCK);
    sliced_qmm""" + call
    return mx.fast.metal_kernel(name = "unsloth_packed_qmv_slice_" + ("quad" if quad else "wide"),
                                input_names = ["x", "w"], output_names = ["y"], header = prefix + body, source = source)


def _sliced_qmv(x, tile, weight_k, group_size, bits, encoding):
    m, k = x.shape
    n = tile.shape[0]
    quad = k in (64, 128) and bits in (2, 4, 8)
    vecs = _vectors(m)
    y, = _sliced_qmv_kernel(quad)(inputs = [x, tile], template = [
        ("T", x.dtype), ("E", encoding), ("GS", group_size), ("BITS", bits), ("WK", weight_k),
        ("K", k), ("N", n), ("M", m), ("VECS", vecs)],
        grid = (32 * m, -(-n // 64), 1) if quad else (32 * -(-m // vecs), n // 4, 1),
        threadgroup = (32, 1 if quad else 2, 1), output_shapes = [(m, n)], output_dtypes = [x.dtype])
    return y


def sliced_qmm(x, tile, weight_k, group_size, bits, encoding):
    from .attention import _stock_runs_nax, _tf32_enabled

    m, k = x.shape
    n = tile.shape[0]
    nax_device = _stock_runs_nax()
    tensor = nax_device and k % 64 == 0 and (x.dtype != mx.float32 or _tf32_enabled())
    if m == 32 and nax_device:
        limit = _vector_limit(n, k)
        if limit is None:
            return None
        early = (tensor and m * n >= 16384 and n % 64 == 0 and k % (2 * max(64, group_size)) == 0)
        if m < limit and not early:
            return _sliced_qmv(x, tile, weight_k, group_size, bits, encoding)
    parts = _native_qmm_splits(m, n, k, group_size) if tensor else _native_simd_qmm_splits(m, n, k, group_size)
    if tensor and parts == -1:
        return None
    if tensor and (parts < 0 or parts == 1):
        kind = "staged" if n % 64 == 0 and x.dtype == encoding else "nax"
        bm, bk, bn, parts = (64 if kind == "staged" or m > 32 else 32), 64, 64, abs(parts)
    else:
        kind, bm, bk, bn = "simd", 32, 32, 32
    out = x.dtype if parts == 1 else mx.float32
    threads = (128, 1, 1) if kind == "staged" else (32, 2, 2)
    matmul.record_packed_launch(_sliced_qmm_kernel, kind, x.dtype, encoding, out, group_size, bits, weight_k, k, n, bm, bk, bn)
    y, = _sliced_qmm_kernel(kind)(inputs = [x, tile], template = [
        ("T", x.dtype), ("E", encoding), ("U", out), ("GS", group_size), ("BITS", bits), ("WK", weight_k),
        ("K", k), ("N", n), ("BM", bm), ("BK", bk), ("BN", bn), ("ALIGNED", n % bn == 0)],
        grid = (threads[0] * -(-n // bn), threads[1] * -(-m // bm), threads[2] * parts),
        threadgroup = threads, output_shapes = [(m, n) if parts == 1 else (parts, m, n)], output_dtypes = [out])
    return y if parts == 1 else _sum_parts(y, x)

def _verify_operand(projection):
    # Let the installed verifier perform its own eligibility, launch, split and bias operations.
    with read_repacked(projection) as p:
        if p is None:
            return projection
        source = capture_source(p)
        tile, = source.arrays
        n, groups, _, _ = _tile_format(tile.shape, source.group_size, source.bits)
        k = groups * source.group_size
        view = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
        meta = SimpleNamespace(dtype = source.dtype, shape = (n, groups))
        vars(view).update(weight = SimpleNamespace(shape = (n, k * source.bits // 32), tile = tile),
                          scales = meta, biases = meta, bits = source.bits, group_size = source.group_size, mode = source.mode)
        if "bias" in p:
            dict.__setitem__(view, "bias", p["bias"])
        return view


def _address_tile(source):
    start = source.index("    int in_vec_size_w")
    end = source.index("    const device T* x", start)
    suffix = "_base" if "ws_base" in source[start:end] else ""
    scratch = "\n".join(line for line in source[start:end].splitlines() if line.lstrip().startswith("threadgroup "))
    return (source[:start] + scratch + f"""
    constexpr int CB = GS * BITS / 8, BYTES = 32 * CB + 64 * sizeof(T);
    auto group = ((ulong(out_row / 32) * (K_SIZE / GS)) + simd_lid / SCALE_STEP_PER_THREAD);
    auto block = (const device uint8_t*)w + group * BYTES;
    const device uint8_t* ws{suffix} = block + (out_row % 32) * CB
                                      + (simd_lid % SCALE_STEP_PER_THREAD) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc{suffix} = (const device T*)(block + 32 * CB) + out_row % 32;
    const device T* bs{suffix} = sc{suffix} + 32;
""" + source[end:].replace("scales_base", "sc_base").replace("biases_base", "bs_base")
            .replace("row * in_vec_size_w", "row * CB").replace("row * in_vec_size_g", "row")
            .replace("ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR", "ws += BLOCK_SIZE / GS * BYTES")
            .replace("+= BLOCK_SIZE / GS;", "+= BLOCK_SIZE / GS * (BYTES / sizeof(T));"))


@functools.cache
def _verify_kernel(source, header, sizes, tiled, streamed):
    inputs, branches, start = ["x"], [], 0
    bn = 2 if streamed else 8
    for i, (size, packed) in enumerate(zip(sizes, tiled)):
        names = ("w",) if packed else ("w", "scales", "biases")
        inputs.extend(f"{name}{i}" for name in names)
        body = _address_tile(source) if packed else source
        # Every native fused boundary is a whole output tile. The stores keep the concatenated stride.
        body = body.replace("= threadgroup_position_in_grid.y;", f"= threadgroup_position_in_grid.y - {start // bn};")
        body = body.replace("int n = out_row + row;", f"int n = {start} + out_row + row;")
        for name in names:
            body = re.sub(rf"\b{name}\b", f"{name}{i}", body)
        start += size
        branches.append(f"if (threadgroup_position_in_grid.y < {start // bn}) {{\n{body}\nreturn;\n}}")
    return mx.fast.metal_kernel(name = "unsloth_packed_verify_" + "_".join(map(str, sizes)),
                                input_names = inputs, output_names = ["y"], header = header, source = "\n".join(branches))


def _verify_factory(source, verifier, streamed):
    def factory(bits, group_size, dtype, verify_t, k, outputs):
        header = verifier._target_verify_qlinear_header(bits, group_size, 1 if streamed else 4)
        sizes = outputs if isinstance(outputs, tuple) else (outputs,)
        def launch(*, inputs, **kwargs):
            args, tiled = [inputs[0]], []
            for weight, scales, biases in zip(inputs[1::3], inputs[2::3], inputs[3::3]):
                packed = isinstance(weight, SimpleNamespace)
                tiled.append(packed)
                args.extend((weight.tile,) if packed else (weight, scales, biases))
            if any(tiled):
                matmul.record_packed_launch(_verify_kernel, source, sizes, tuple(tiled), streamed, dtype, verify_t, k, group_size, bits)
            return _verify_kernel(source, header, sizes, tuple(tiled), streamed)(inputs = args, **kwargs)
        return launch
    return factory


_VERIFY_INSTALL_LOCK = RLock()
_VERIFY_BINDINGS = {}
_ADAPTED_VERIFY = {}


def _install_verify_route(native, route, *bindings):
    route._unsloth_exact_route_of = native
    for module, name in bindings:
        _VERIFY_BINDINGS[id(vars(module)), name] = native, route, route.__code__
        setattr(module, name, route)


def _adapt_verify(native, variants):
    adapted = FunctionType(native.__code__, {**native.__globals__, **variants}, native.__name__, native.__defaults__)
    _ADAPTED_VERIFY[adapted] = native.__code__
    return adapted


def _verify_modules():
    try:
        from mlx_vlm.models import quantized_verifier as verifier
        from mlx_vlm.speculative.ops import linear as ops
    except ModuleNotFoundError as error:
        return error.name == "mlx_vlm"
    return verifier, ops


def _verify_compatible(verifier, ops):
    return (ops._target_verify_optimized_affine_linear is verifier.optimized_affine_linear
            and ops._target_verify_quantized_linears is verifier.optimized_affine_linears
            and inference._resolved_bindings(inference._EXACT_VERIFY_CONTRACT, report = False) is not None
            and _verify_source_digest(verifier) in _NATIVE_DIGESTS
            and inference._resolved_bindings(_ONE_ROW_CONTRACT, report = False) is not None)


def verify_compatible():
    modules = _verify_modules()
    if isinstance(modules, bool):
        return modules
    with _VERIFY_INSTALL_LOCK:
        return _verify_compatible(*modules)


def install_verify():
    modules = _verify_modules()
    if isinstance(modules, bool):
        return modules
    with _VERIFY_INSTALL_LOCK:
        return _install_verify(*modules)


_ARGMAX_SOURCE_DIGEST = "189c20360aa98634"


@functools.cache
def _argmax_kernel(source, header, label, masked):
    return mx.fast.metal_kernel(name = "unsloth_packed_qargmax_" + label,
                                input_names = ["x", "w", *(("mask",) if masked else ())],
                                output_names = ["tile_values", "tile_indices"], header = header, source = _address_tile(source))


def _argmax_factory(source, verifier, label, streamed, masked):
    def factory(bits, group_size, dtype, verify_t, k, n):
        header = verifier._target_verify_qlinear_header(bits, group_size, 1 if streamed else 4)
        def launch(*, inputs, **kwargs):
            x, weight, _, _, *mask = inputs
            matmul.record_packed_launch(_argmax_kernel, label, masked, dtype, verify_t, k, n, group_size, bits)
            return _argmax_kernel(source, header, label, masked)(inputs = [x, weight.tile, *mask], **kwargs)
        return launch
    return factory


def install_verify_argmax():
    from mlx_vlm.models import quantized_verifier as verifier
    from mlx_vlm.speculative.ops import linear as ops
    with _VERIFY_INSTALL_LOCK:
        return _install_argmax(verifier, ops)


@functools.cache
def _install_argmax(verifier, ops):
    if not _install_verify(verifier, ops) or inference._resolved_bindings(
            {verifier.__name__: {"optimized_affine_argmax": "5f1bdca647804da0"}}, report = False) is None:
        return False
    native = verifier.optimized_affine_argmax
    if ops._target_verify_optimized_affine_argmax is not native:
        return False
    variants, sources = {}, {}
    for mask in ("", "masked_"):
        for suffix in ("", "_streamed", "_token_tiled"):
            label = mask + "qargmax" + suffix
            key = "_TARGET_VERIFY_" + label.upper() + "_SOURCE"
            source = sources[key] = getattr(verifier, key, "")
            variants[f"_target_verify_{label}_kernel"] = _argmax_factory(source, verifier, label, suffix == "_streamed", bool(mask))
    if hashlib.sha256("".join(sources[k] for k in sorted(sources)).encode()).hexdigest()[:16] != _ARGMAX_SOURCE_DIGEST:
        return False
    adapted = _adapt_verify(native, variants)

    def argmax(linear, x, token_mask = None):
        operand = _verify_operand(linear)
        call = adapted if operand is not linear else native
        return call(operand, x, token_mask = token_mask)

    _install_verify_route(native, argmax, (verifier, "optimized_affine_argmax"), (ops, "_target_verify_optimized_affine_argmax"))
    return True


@functools.cache
def _install_verify(verifier, ops):
    if not _verify_compatible(verifier, ops):
        return False
    single, group = verifier.optimized_affine_linear, verifier.optimized_affine_linears
    eligible = verifier._can_optimized_affine_linear
    variants = {}
    for kind in ("", "_streamed", "_token_tiled"):
        source = getattr(verifier, "_TARGET_VERIFY_QMV" + kind.upper() + "_SOURCE")
        variants[f"_target_verify_qmv{kind}_kernel"] = _verify_factory(source, verifier, kind == "_streamed")
        if kind != "_token_tiled":
            variants[f"_target_verify_fused_qmv{kind}_kernel"] = variants[f"_target_verify_qmv{kind}_kernel"]
    # Wrappers keep the native parameter names: callers may pass them by keyword.
    def project(native, many):
        adapted = _adapt_verify(native, variants)
        def project_many(linears, x):
            if any(simd_record(p) for p in linears):
                return None
            if any(isinstance(v, RepackedLinear) for v in linears):
                operands = tuple(_verify_operand(v) for v in linears)
                if any(a is b for a, b in zip(operands, linears)):
                    return None
                return adapted(operands, x)
            return native(linears, x)
        def project_one(linear, x):
            if simd_record(linear):
                return linear(x)   # declining here would gather the three stock fields
            return adapted(_verify_operand(linear), x) if isinstance(linear, RepackedLinear) else native(linear, x)
        return project_many if many else project_one

    def can_project(linear, x):
        return not simd_record(linear) and eligible(_verify_operand(linear), x)
    _install_verify_route(eligible, can_project, (verifier, "_can_optimized_affine_linear"))
    _install_verify_route(single, project(single, False), (verifier, "optimized_affine_linear"),
                          (ops, "_target_verify_optimized_affine_linear"))
    _install_verify_route(group, project(group, True), (verifier, "optimized_affine_linears"),
                          (ops, "_target_verify_quantized_linears"))
    decode = ops._decode_quantized_linears_fused
    _install_verify_route(decode, _one_row_group(decode), (ops, "_decode_quantized_linears_fused"))
    return True


# mlx-vlm's one-row GDN decode concatenates the four projections' stock arrays and caches them on the first.
_ONE_ROW_CONTRACT = {"mlx_vlm.speculative.ops.linear": {"_decode_quantized_linears_fused": "526ee30566d3b88f"}}


def _fusable(linears, x):
    first = linears[0]
    return (x.ndim == 3 and x.shape[1] == 1 and len(linears) == 4 and all(isinstance(p, nn.QuantizedLinear) for p in linears)
            and all(p.bits == first.bits and p.group_size == first.group_size and p.mode == first.mode
                    and (p.dtype == x.dtype if isinstance(p, RepackedLinear) else
                         p.biases is not None and p.scales.dtype == x.dtype and p.biases.dtype == x.dtype)
                    and "bias" not in p for p in linears))


def _one_row_group(native):
    def fused(linears, x):
        if any(isinstance(p, RepackedRecordLinear) for p in linears):
            if x.ndim == 3 and x.shape[1] == 1:
                if isinstance(linears[0], nn.Module):
                    dict.pop(linears[0], ONE_ROW_CACHE, None)   # built while every member was stock
                return tuple(p(x) for p in linears)
            return None
        # With a packed member: the native gates on logical metadata, then each member's one-row product (the fused bits).
        if not any(isinstance(p, RepackedLinear) for p in linears):
            return native(linears, x)
        if isinstance(linears[0], nn.Module):
            dict.pop(linears[0], ONE_ROW_CACHE, None)   # built while every member was stock
        with ExitStack() as locks:
            for _, p in sorted({id(p): p for p in linears if isinstance(p, RepackedLinear)}.items()):
                locks.enter_context(read_repacked(p))
            with publication_lock:
                if not _fusable(linears, x):
                    return None
            return tuple(RepackedLinear._one_row(p, x) for p in linears)
    return fused


def verify_matches(stock, repacked, x):
    """Whether the verifier's single and grouped launches read `packed` with `stock`'s native bits on rows of x."""
    try:
        from mlx_vlm.models import quantized_verifier as verifier
    except ModuleNotFoundError as error:
        return error.name == "mlx_vlm"
    singles = [(verifier.optimized_affine_linear, stock, repacked, t) for t in (2, 6, 9)]
    groups = [(verifier.optimized_affine_linears, (stock, stock), (repacked, repacked), t) for t in (2, 6)]
    checks = []
    for launch, a, b, t in singles + groups:
        expected, got = launch(a, x[None, :t]), launch(b, x[None, :t])
        pairs = zip(expected, got) if isinstance(expected, tuple) and isinstance(got, tuple) else ((expected, got),)
        for u, v in pairs:
            if (u is None) != (v is None):
                return False
            if u is not None:
                if u.dtype != v.dtype or u.shape != v.shape:
                    return False
                checks.append(_equal_bits(u, v))
    if checks:
        mx.eval(*checks)
        return all(c.item() for c in checks)
    return True


def _verify_source_digest(v):
    sources = [getattr(v, "_TARGET_VERIFY_QMV" + kind + "_SOURCE") for kind in ("", "_STREAMED", "_TOKEN_TILED")]
    sources.extend(v._target_verify_qlinear_header(4, 64, n) for n in (1, 4))
    sources.append(v._target_verify_fused_qmv_source(sources[0], (32, 64, 96, 128)))
    return hashlib.sha256("".join(sources).encode()).hexdigest()


# Native header and the loader's promoted-partial-sums header.
_NATIVE_DIGESTS = {"bde809f33b0c80205b7198ed21f6bd31027814c8d4ccbb88e39dda3157a33963",
                   "5bcca55312f78645f476aba5b892e7be6af7f4dcc5b4cf768cb382ea546fbbc7",
                   "8e382080c7399c284353d3255e4a2d152781016a92ef792184f55864b5a6e58e",
                   "bef8e12805f3508eb828cd364a5d4625c9b20aa9a1abab361464957b6e2dfeb8"}

@functools.cache
def _repacked_dequantize_slice_kernel():
    source = """
    constexpr uint STEP = 8 % BITS ? 8 : 8 / BITS;
    constexpr uint CB = GS * BITS / 8, BLOCK = 32 * CB + 64 * sizeof(E);
    const uint n = thread_position_in_grid.y + ROW;
    const uint col = COL / STEP * STEP + thread_position_in_grid.x * STEP;
    const auto block = (const device uchar*)w + (ulong(n / 32) * WG + col / GS) * BLOCK;
    const auto meta = (const device E*)(block + 32 * CB) + n % 32;
    T scale = meta[0], bias = meta[32];
    const auto codes = block + n % 32 * CB + col % GS * BITS / 8;
    for (uint i = 0; i < STEP; ++i) {
        const uint j = col + i - COL;
        if (j >= K) continue;
        const uint byte = i * BITS / 8, shift = i * BITS % 8;
        uint q = uint(codes[byte]) >> shift;
        if (shift + BITS > 8) q |= uint(codes[byte + 1]) << (8 - shift);
        uchar d = q & ((1u << BITS) - 1);
        out[ulong(n - ROW) * K + j] = scale * d + bias;
    }
"""
    return mx.fast.metal_kernel(name = "unsloth_packed_dequantize_slice", input_names = ["w"],
                                output_names = ["out"], source = source)


def repacked_dequantize_slice(tile, group_size, bits, encoding, dtype, rows, columns):
    n, k = rows.stop - rows.start, columns.stop - columns.start
    groups = tile.size * tile.itemsize // (tile.shape[0] * (group_size * bits // 8 + 4))
    step = 8 if 8 % bits else 8 // bits
    packs = -(-(k + columns.start % step) // step)
    return _repacked_dequantize_slice_kernel()(
        inputs = [tile], template = [("E", encoding), ("T", dtype), ("GS", group_size), ("BITS", bits),
                                     ("WG", groups), ("ROW", rows.start), ("COL", columns.start), ("K", k)],
        grid = (packs, n, 1), threadgroup = (min(256, packs), 1, 1),
        output_shapes = [(n, k)], output_dtypes = [dtype])[0]

@functools.cache
def repacked_input_derivative(group_size, split = False, *, vjp_only = False, bits = 4, simd = False):
    @mx.custom_function
    def attach(x, output, tile):
        return output

    def stock(x, tile, encoding):
        arrays = matmul.simd_record_unpack(tile, bits, group_size) if simd else matmul.lane_unpack(tile, group_size, encoding, bits = bits)
        y = mx.quantized_matmul(x, *arrays, transpose = True,
                                group_size = group_size, bits = bits)
        if not split:
            return y
        # Differentiate the full input projection; bias and concatenation remain outside the matmul.
        flat = y.reshape(-1, y.shape[-1])
        return tuple(flat[i:i + matmul.LANE_QMM_MAX_ROWS] for i in range(0, flat.shape[0], matmul.LANE_QMM_MAX_ROWS))

    @attach.vjp
    def vjp(primals, dy, output):
        x, _, tile = primals
        dx, = mx.vjp(lambda v: stock(v, tile, x.dtype), [x], dy if split else [dy])[1]
        zeros = tuple(mx.zeros_like(y) for y in output) if split else mx.zeros_like(output)
        return dx, zeros, mx.zeros_like(tile)

    @attach.jvp
    def jvp(primals, tangents):
        if vjp_only:
            raise ValueError("jvp is unavailable for the packed staged and Int8 prefill readers")
        x, _, tile = primals
        projected = mx.jvp(lambda v: stock(v, tile, x.dtype), [x], [tangents[0]])[1]
        return tuple(projected) if split else projected[0]

    return attach


@functools.cache
def repacked_swiglu_derivative(group_size, *, bits = 4):
    @mx.custom_function
    def attach(x, gate, output, tile):
        return output

    def stock(x, gate, tile):
        arrays = matmul.lane_unpack(tile, group_size, x.dtype, bits = bits)
        return nn.silu(gate) * mx.quantized_matmul(x, *arrays, transpose = True, group_size = group_size, bits = bits)

    @attach.vjp
    def vjp(primals, dy, output):
        x, gate, _, tile = primals
        dx, dg = mx.vjp(lambda v, g: stock(v, g, tile), [x, gate], [dy])[1]
        return dx, dg, mx.zeros_like(output), mx.zeros_like(tile)

    @attach.jvp
    def jvp(primals, tangents):
        x, gate, _, tile = primals
        return mx.jvp(lambda v, g: stock(v, g, tile), [x, gate], [tangents[0], tangents[1]])[1][0]

    return attach


def repacked_swiglu_up(up, x, gate):
    if (not isinstance(up, RepackedLinear) or simd_record(up) or "__call__" in vars(up)
            or type(up) not in (RepackedLinear, RepackedRecordLinear)
            or not isinstance(x, mx.array) or not isinstance(gate, mx.array) or x.ndim < 2):
        return None
    if isinstance(up, RepackedRecordLinear) and (observer := _RECORD_INPUT_OBSERVER.get()) is not None and type(x) is mx.array:
        observer((up,), x)
    with read_repacked(up) as up:
        if (up is None or "bias" in up or _scoped_singletons(up, x)
                or vars(up).get("_unsloth_repacked_nax_call") is not None
                or not up._direct(x) or mx.quantized_matmul is not _native_qmm
                or (up.__dict__.get("_unsloth_dense_qmm_scopes") and up._dense_bindings is not None
                    and inference._dense_prefill_serves())):
            return None
        n, k = up.logical_shape
        rows = x.size // k
        if (rows <= 1 or gate.dtype != x.dtype or gate.shape != (*x.shape[:-1], n)
                or prefill_ready(up, x) or not repacked_qmm_ready(up, x)):
            return None
        exact = _exact_forward(nn.QuantizedLinear.__call__, False)
        if exact is None or not inference._bindings_intact(exact[1]):
            return None
        flat_x = mx.contiguous(mx.stop_gradient(x).reshape(rows, k))
        flat_g = mx.contiguous(mx.stop_gradient(gate).reshape(rows, n))
        tile = up.repacked.reshape(n, -1)
        y = repacked_staged_qmm(flat_x, tile, up.group_size, up.bits, gate = flat_g)
        if y is None:
            return None
        return repacked_swiglu_derivative(up.group_size, bits = up.bits)(x, gate, y.reshape(*x.shape[:-1], n), tile)


@functools.cache
def repacked_one_row(group_size, native_encoding = None, bits = 4):
    @mx.compile
    def product(x, tile):
        primal = mx.stop_gradient(x)
        if native_encoding is None:
            weight = tile if tile.ndim == 2 else tile.reshape(tile.shape[0], -1)
            y = matmul.qmv_rows(primal, weight, None, None, group_size, bits, record = False)
        else:
            y = matmul._packed_native_qmv(primal, tile, native_encoding, None, bits, group_size)
        return repacked_input_derivative(group_size, bits = bits)(x, y, tile)

    if native_encoding is not None:
        return product

    def project(x, tile):
        if not matmul._packed_qmv_allowed("inline", x, tile.shape[0], group_size, bits):
            matmul.record_packed_launch(matmul._packed_native_qmv_kernel, x.dtype, *((bits,) if bits != 4 else ()))
            return repacked_one_row(group_size, x.dtype, bits)(x, tile)
        return product(x, tile)

    return project


def _repacked_qmm_probe_rows(N):
    # Enough output tiles to take the non-split MLX QMM dispatch.
    tiles = -(-N // 32)
    return 32 * -(-512 // tiles)




def _repacked_qmm_staged_start(N, K, group_size):
    limit = max(33, _repacked_qmm_probe_rows(N))
    if native_qmm_staged(limit, N, K, group_size):
        # The split ceiling is nonincreasing in row-tile count.
        return next(rows for rows in range(33, limit + 1, 32) if _native_qmm_splits(rows, N, K, group_size) == 1)
    return None


def _repacked_int8_qmm(flat, tile, group_size, bits, *, record = True, check_finite = False, bounded = False):
    if not nax._int8_dtype_ok(flat.dtype):
        return None
    weight = tile.reshape(tile.shape[0], -1)
    key = ("dense", weight.shape[0], flat.shape[-1], group_size, bits, flat.dtype)
    if record and not matmul.record_packed_launch(nax._int8_qmm, flat.dtype, group_size, *((bits,) if bits != 4 else ()),
                                           verdicts = inference._packing_cache(inference._NAX_INT8_QMM_VERIFIED),
                                           keys = (key,)):
        return None
    return nax._int8_qmm(flat, weight, None, None, group_size, bits, nax._INT8_QMM_SIMDGROUPS[bits],
                         check_finite = check_finite, bounded = bounded)


@functools.cache
def repacked_prefill_qmm(reader, group_size, *, record = True, bits = 4, check_finite = False, bounded = False):
    """A packed prefill product, or None if its stock runtime verdict declined it."""
    def project(x, tile):
        if reader == "int8" and x.ndim >= 3 and x.shape[-2] == 1:
            return None
        flat = mx.stop_gradient(x).reshape(-1, x.shape[-1])
        if reader == "int8":
            y = inference._checked_int8_result(_repacked_int8_qmm(flat, tile, group_size, bits, record = record,
                                                      check_finite = check_finite, bounded = bounded))
        else:
            y = repacked_staged_qmm(flat, tile.reshape(tile.shape[0], -1), group_size, bits, record = record)
        if y is None:
            return None
        return repacked_input_derivative(group_size, vjp_only = reader != "qmm", bits = bits)(
            x, y.reshape(*x.shape[:-1], -1), tile)

    return project

def repacked_small_m_qmm(flat, tile, group_size, bits, prepared = None):
    product = matmul.lane_packed_qmms(flat, [tile], group_size, bits = bits,
                                      **({} if prepared is None else {"prepared": prepared}))
    return None if product is None else product[0]

def lane_repacked_ready(module, x, owner, verdicts):
    shape_key = inference._lane_ready_key(module, x)
    sig = owner._lane_signature(x.dtype)
    ready = module.__dict__.get("_unsloth_lane_qmm_ready", {}).get(shape_key)
    if ready is not None:
        return ready[1] == sig
    K = x.shape[-1]
    M = x.size // K
    N, width = owner.logical_shape
    if (not 1 <= M <= matmul.LANE_QMM_MAX_ROWS or K != width
            or not matmul.lane_qmm_supported(N, K, owner.group_size, owner.bits, owner.mode)):
        return False
    key = inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, M, N, K, owner.group_size, owner.bits, x.dtype, True)
    if verdicts.get(key) is not True:
        return False
    module.__dict__.setdefault("_unsloth_lane_qmm_ready", {})[shape_key] = (M, sig)
    return True

def _int8_bounded_expr(stock, dtype):
    if dtype != mx.bfloat16:
        return None
    limit = nax._INT8_BF16_OPERAND_LIMIT
    return mx.all((mx.abs(stock[1]) <= limit) & (mx.abs(stock[2]) <= limit))


def _int8_sample_inputs(k, group_size, bits, dtype, session):
    key = (k, group_size, bits, dtype)
    if session is not None and key in session.int8_inputs:
        return session.int8_inputs[key]
    x = mx.random.normal((_PREFILL_SAMPLE_ROWS, k), key = mx.random.key(k)).astype(dtype)
    rowwise = nax._int8_rowwise_default(False, bits, group_size)
    rows, rounded, abs_rounded, quant_ok = inference._nax_int8_quantized_sample(x, group_size, bits, rowwise = rowwise)
    mx.eval(x, rows, rounded, abs_rounded, quant_ok)
    entry = x, rows, rounded, abs_rounded, bool(quant_ok.item())
    if session is not None:
        session.int8_inputs[key] = entry
    return entry


def _int8_check_exprs(tile, stock, n, k, group_size, bits, dtype, mode, session):
    if (not nax.int8_prefill_dense_min_rows(n, k, bits, group_size) or not nax.int8_qmm_supported(n, k, group_size, bits, mode)
            or not nax._int8_dtype_ok(dtype)
            or not nax.kernel_probe_passed(nax.INT8_QMM_PROBE_KEY, nax.__name__, "probe_int8_qmm")):
        return None
    x, rows, rounded, abs_rounded, quant_ok = _int8_sample_inputs(k, group_size, bits, dtype, session)
    if not quant_ok:
        return None
    inference._staged_ready()
    expected = nax.int8_qmm(x, *stock, bits, fallback = False)
    routed = repacked_prefill_qmm("int8", group_size, record = False, bits = bits)(x, tile)
    if routed is None or expected is None:
        return None
    return (
        _equal_bits(routed, expected),
        inference._nax_int8_qmm_agree_expr(dtype, rows, rounded, abs_rounded, *stock, group_size, bits, routed),
        _int8_bounded_expr(stock, dtype),
    )


def prepare_repacked_int8(module, stock):
    n, k = module.logical_shape
    group_size, bits, dtype = module.group_size, module.bits, module.dtype
    state = vars(module)
    state["_unsloth_repacked_int8_ready"] = None
    tile = module.repacked
    try:
        exprs = _int8_check_exprs(tile, stock, n, k, group_size, bits, dtype, module.mode, _REPACK_SESSION.get())
        if exprs is None:
            return
        eq_expr, agree_expr, bounded_expr = exprs
        mx.eval(*(e for e in exprs if e is not None))
        if eq_expr.item() and agree_expr.item():
            state["_unsloth_repacked_int8_ready"] = ref(tile), False if bounded_expr is None else bool(bounded_expr.item())
        else:
            mx.synchronize()
    except (RuntimeError, ValueError) as error:
        matmul._unless_failed_buffer(error)


def repacked_int8_ready(owner):
    state = vars(owner)
    if "_unsloth_repacked_int8_ready" not in state:
        return True
    ready = state["_unsloth_repacked_int8_ready"]
    return ready is not None and ready[0]() is owner.repacked

def verified_repacked_prefill(module, M, N, K, dtype):
    return (getattr(module, "_unsloth_repacked_prefill_covered", False) and M >= inference._DENSE_QMM_MIN_ROWS
            and inference._packing_cache(_REPACKED_QMM_VERIFIED).get((N, K, module.group_size, dtype, module.bits)) is True
            and native_qmm_staged(M, N, K, module.group_size))

_REPACKED_QMM_VERIFIED = {}


def repacked_qmm_ready(module, x, stock = None):
    """Whether the call can read the packed tile, compared bit for bit with MLX on first use per key."""
    N, K = module.logical_shape
    if (x.ndim < 2 or x.shape[-1] != K or not K or x.dtype != module.dtype
            or x.dtype not in (mx.bfloat16, mx.float16)):
        return False
    M = x.size // K
    if (M != x.shape[-2] and x.shape[-2] <= 32) or not native_qmm_staged(M, N, K, module.group_size):
        return False
    key = (N, K, module.group_size, x.dtype, module.bits)
    verdicts = inference._packing_cache(_REPACKED_QMM_VERIFIED) if stock is None else _REPACKED_QMM_VERIFIED
    verified = verdicts.get(key)
    if verified is None:
        flat = x.reshape(M, K)
        routed = repacked_staged_qmm(flat, module.repacked, module.group_size, module.bits, record = stock is None)
        if routed is None:
            return False
        arrays = module.borrow() if stock is None else stock
        native = lambda value: mx.quantized_matmul(value, *arrays, transpose = True,
                                                  group_size = module.group_size, bits = module.bits)
        equal = mx.array_equal(routed.view(mx.uint16), native(flat).view(mx.uint16))
        # An unaligned slice can select the unstaged stock kernel for the same shape.
        shifted = mx.concatenate((mx.zeros((1,), flat.dtype), flat.reshape(-1)))[1:].reshape(M, K)
        alternate = repacked_staged_qmm(shifted, module.repacked, module.group_size, module.bits, record = False)
        equal = equal & mx.array_equal(alternate.view(mx.uint16), native(shifted).view(mx.uint16))
        inference._staged_ready()
        try:
            verified = inference._settled(bool(equal.item()))
        except (RuntimeError, ValueError) as error:
            matmul._unless_failed_buffer(error)
            return False
        verdicts[key] = verified
        if not verified:
            inference.logger.warning("the staged kernel differs from the quantized matmul for packed %s; those calls read a "
                           "transient stock weight", key)
    return verified

def holds_repacked(model, modules = None):
    if not has_tiles():
        return False
    if modules is None:
        language = getattr(model, "language_model", None)
        language = model if language is None else language
        modules = language.named_modules() if hasattr(language, "named_modules") else ()
    return any(isinstance(module, RepackedProjection) for _, module in modules)

_RECORD_INPUT_OBSERVER = ContextVar("repack_record_input_observer", default = None)


def record_input_signatures(native, languages):
    from mlx_vlm.models.cache import make_prompt_cache

    inputs = {}

    def observe(projections, x):
        for module in projections:
            if isinstance(module, RepackedRecordLinear):
                inputs.setdefault(id(module), set()).add((x.shape[-1], x.dtype))

    try:
        # Read projection input metadata on a fresh forward. No generation cache is shared.
        with inference.native_lane_projections():
            tokens = mx.zeros((1, matmul._LANE_TENSOR_ROWS), mx.int32)
            if native is not None:
                class InputProbe(native):
                    def _linear(self, projection, x):
                        observe((projection,), x)
                        return super()._linear(projection, x)

                    def _linears(self, projections, x):
                        observe(projections, x)
                        return super()._linears(projections, x)

                probe = InputProbe()
                for language in languages:
                    probe(language, tokens, cache = make_prompt_cache(language))
            else:
                token = _RECORD_INPUT_OBSERVER.set(observe)
                try:
                    for language in languages:
                        language(tokens, cache = make_prompt_cache(language))
                finally:
                    _RECORD_INPUT_OBSERVER.reset(token)
    except (RuntimeError, ValueError, TypeError) as error:
        matmul._unless_failed_buffer(error)
        return {}
    return inputs

def record_head_shape(head, record):
    if not head.training and "bias" not in head and inference._sparse_head_supported(head, *record.shape):
        return record.shape
    return None

_FIELDS = STOCK_FIELDS
_PREFILL_SAMPLE_ROWS = 64
_CHECK_BLOCK_BYTES = 128 << 20  # bounds the dense copies a full-matrix check holds at once
ONE_ROW_CACHE = "_fused_decode_linears"
_DECODE_SUBMIT_BYTES = 1 << 30  # Queue a prefix while the host builds the rest of a bandwidth-bound decode step.
_HALF = (mx.float16, mx.bfloat16)
_live = WeakValueDictionary()
_live_epoch = [0]
publication_lock = RLock()
_active_dtype_casts = 0
_no_stock = ContextVar("repack_admission", default = False)


class _NeedsStock(Exception):
    pass


class _NullContext:
    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


class _RepackedReader:
    __slots__ = ("_p", "_lock")

    def __init__(self, p):
        self._p = p
        self._lock = p._storage_lock

    def __enter__(self):
        self._lock.__enter__()
        p = self._p
        return p if isinstance(p, RepackedLinear) else None

    def __exit__(self, *args):
        return self._lock.__exit__(*args)


_NO_REPACKED = _NullContext()


def read_repacked(p):
    if _live and isinstance(p, RepackedLinear):
        return _RepackedReader(p)
    return _NO_REPACKED


def source_arrays(p):
    with publication_lock:
        if isinstance(p, RepackedAffineProjection):
            return (dict.__getitem__(p, p._repacked_key),)
        if isinstance(p, RepackedProjection):
            return tuple(dict.get(p, name) for name in _FIELDS)
        return tuple(p.get(name) for name in _FIELDS)


def same_source(p, arrays):
    current = source_arrays(p)
    return len(current) == len(arrays) and all(a is b for a, b in zip(current, arrays))


class WeightSource(NamedTuple):
    arrays: tuple
    group_size: int
    bits: int
    mode: str
    encoding: mx.Dtype | None = None
    dtype: mx.Dtype | None = None
    simd: bool = False

    def borrow(self, fields = _FIELDS):
        if self.encoding is None:
            return tuple(self.arrays[_FIELDS.index(name)] for name in fields)
        if self.simd:
            values = matmul.simd_record_unpack(self.arrays[0], self.bits, self.group_size)
            return tuple(values[_FIELDS.index(name)] for name in fields)
        values = matmul.lane_unpack(self.arrays[0], self.group_size, self.encoding, fields, bits = self.bits)
        if self.dtype == self.encoding:
            return values
        return tuple(a if name == "weight" else a.astype(self.dtype) for name, a in zip(fields, values))


def capture_source(p):
    if isinstance(p, RepackedAffineProjection):
        return WeightSource((dict.__getitem__(p, p._repacked_key),), p.group_size, p.bits, p.mode,
                            p._encoded_dtype, p.dtype, simd_record(p))
    return WeightSource(tuple(p.get(name) for name in _FIELDS), getattr(p, "group_size", 0),
                        getattr(p, "bits", 0), getattr(p, "mode", ""))


_native_cast = getattr(nn.Module, "set_dtype", None)
# Packed readers replace the QMM op, including wrappers installed before import.
_native_qmm = mx.quantized_matmul
_native_lane = matmul.lane_qmm


@functools.wraps(_native_cast)
def _set_dtype(module, dtype, predicate = lambda d: mx.issubdtype(d, mx.floating)):
    global _active_dtype_casts
    with publication_lock:
        _active_dtype_casts += 1
    try:
        if has_tiles():
            restore_modules(module.named_modules(), select=predicate)
        if not _live or not _cast_repacked(module, dtype, predicate):
            return _native_cast(module, dtype, predicate)
    finally:
        with publication_lock:
            _active_dtype_casts -= 1


def _cast_repacked(module, dtype, predicate):
    from mlx.utils import tree_map

    def fields(p):
        bias = dict.get(p, "bias")
        return (*stock_dtypes(p.dtype), *((bias.dtype,) if bias is not None else ()))

    select = predicate if predicate is not None else lambda _: True
    while True:
        sources = {}

        def snapshot(value):
            if isinstance(value, RepackedLinear):
                sources[id(value)] = value, fields(value)
            return value

        with publication_lock:
            tree = snapshot(module) if isinstance(module, RepackedLinear) else module.filter_and_map(
                nn.Module.valid_parameter_filter, snapshot,
                is_leaf_fn = lambda m, k, v: isinstance(v, RepackedLinear) or not isinstance(v, (dict, list)))
        if not sources:
            return False
        pending = {}

        def cast(value):
            if id(value) in sources:
                pending[id(value)] = [dtype if select(d) else d for d in sources[id(value)][1]]
                return {}
            return value.astype(dtype) if select(value.dtype) else value

        ordinary = tree_map(cast, tree, is_leaf = lambda value: id(value) in sources)
        with ExitStack() as locks:
            for key in sorted(sources):
                locks.enter_context(sources[key][0]._dtype_lock)
            if any(not isinstance(p, RepackedLinear) or fields(p) != before for p, before in sources.values()):
                continue
            replacements = [(sources[key][0], sources[key][0]._cast_arrays(*selected))
                            for key, selected in pending.items()]
            for p, changes in replacements:
                p._publish_cast(changes)
        module.update(ordinary)
        return True


_STOCK_LINEAR_SCOPES = (
    ("_unsloth_nax_qmm_native", "_unsloth_nax_qmm_scopes"),
    ("_unsloth_dense_qmm_native", "_unsloth_dense_qmm_scopes"),
    ("_unsloth_singleton_native", "_unsloth_singleton_scopes"),
    ("_unsloth_lane_native", "_unsloth_lane_verify_scopes"),
)


def _stock_scope_classes(kind):
    scopes = []
    while kind is not nn.QuantizedLinear:
        for marker, count in _STOCK_LINEAR_SCOPES:
            if vars(kind).get(marker) is kind.__base__:
                scopes.append((kind, marker, count))
                kind = kind.__base__
                break
        else:
            return None
    return scopes


def _stock_linear(projection):
    return _stock_scope_classes(type(projection)) is not None


def _remember_stock_scopes(projection):
    state = vars(projection)
    if scopes := _stock_scope_classes(type(projection)):
        state["_unsloth_repacked_stock_scopes"] = scopes


def _restore_stock_scope(projection, stock):
    state = vars(projection)
    scopes = state.pop("_unsloth_repacked_stock_scopes", ())
    if state.pop("_unsloth_repacked_nax_call", None) is not None:
        dict.__setitem__(projection, "_unsloth_nax_qmm_rows", state.pop("_unsloth_nax_qmm_rows"))
        state.pop("_unsloth_nax_qmm_route", None)
    projection.__class__ = next((kind for kind, _, count in scopes if state.get(count)), stock)


def _scoped_singletons(module, x):
    return (vars(module).get("_unsloth_singleton_scopes") and type(x) is mx.array
            and x.ndim == 3 and x.shape[0] > 1 and x.shape[1] == 1 and not module.training
            and (bindings := inference._resolved_bindings(inference._NAX_QMM_CONTRACT)) is not None
            and inference._bindings_intact(bindings))


def _blocks_match(n, k, got, expected):
    step = max(32, _CHECK_BLOCK_BYTES // (4 * k) // 32 * 32)
    for start in range(0, n, step):
        rows = slice(start, start + step)
        pairs = tuple(zip(got(rows), expected(rows)))
        if any(a is None or b is None for a, b in pairs):
            return False
        eqs = [mx.array_equal(a.view(mx.uint32), b.view(mx.uint32)) for a, b in pairs]
        mx.eval(*eqs)
        if not all(eq.item() for eq in eqs):
            return False
    return True


def _stock_shape(p, arrays):
    # Only the stock leaves survive conversion; the native one-row cache is not a leaf.
    scope_key = "_unsloth_nax_qmm_rows" if type(p) is not nn.QuantizedLinear else None
    keys = [k for k in p if k not in (ONE_ROW_CACHE, scope_key)]
    if (keys not in (list(_FIELDS), [*_FIELDS, "bias"]) or len(arrays) != len(_FIELDS)
            or "bias" in keys and not isinstance(p["bias"], mx.array)
            or not all(isinstance(a, mx.array) and a.ndim == 2 for a in arrays)):
        return None
    w, scales, biases = arrays
    n, groups = scales.shape
    k = groups * p.group_size
    if (biases.dtype != scales.dtype or biases.shape != scales.shape
            or w.dtype != mx.uint32 or w.shape != (n, k * p.bits // 32)):
        return None
    return n, k


def _stock_pack_layout(p, arrays, require_prefill):
    shape = _stock_shape(p, arrays)
    if shape is None or not matmul.lane_packable(*shape, p.group_size, p.bits, p.mode, arrays[1].dtype):
        return None
    n, k = shape
    staged_start = _repacked_qmm_staged_start(n, k, p.group_size) if require_prefill else None
    if require_prefill and staged_start is None:
        return None
    return n, k, staged_start


def _repack_draft_group(parent, names, covered, owners, covers, *, context = None):
    pending = {}
    require_prefill = context is not None
    for name in names:
        projection = parent.get(name)
        if isinstance(projection, RepackedLinear):
            continue
        if not _stock_linear(projection) or id(projection) not in covered:
            return
        if not covers(projection):
            return
        arrays = source_arrays(projection)
        if (any(owners[id(value)] != 1 for value in arrays)
                or projection.training or projection.trainable_parameters()
                or inference.ane.prepared_source(projection)
                or _stock_pack_layout(projection, arrays, False) is None):
            return
        pending[name] = projection, arrays, projection.get("bias")
    if not pending:
        return
    if require_prefill and (len(pending) != len(names)
                            or any(_stock_pack_layout(p, arrays, True) is None for p, arrays, _ in pending.values())
                            or not _probe_available()):
        return
    if (not nax.kernel_probe_passed(matmul.LANE_QMM_PROBE_KEY, matmul.__name__, "probe_lane_qmm", matmul.lane_qmm_available)
            or not install_verify()):
        return
    replacements = {}
    for name, (projection, _, _) in pending.items():
        if require_prefill:
            tile = RepackedLinear.from_stock(projection, require_prefill = True)
        else:
            tile = RepackedLinear.from_stock(projection)
        if tile is None:
            return
        replacements[name] = tile
    if context is not None and not _verify_context(parent, context, replacements):
        return
    with inference._NAX_QMM_LOCK, inference._DENSE_QMM_LOCK, publication_lock:
        # Cast predicates run without this lock and may have changed the sampled stock arrays.
        if _active_dtype_casts or any(not _stock_linear(p) or not same_source(p, arrays) or p.get("bias") is not bias
                                      for p, arrays, bias in pending.values()):
            return
        if require_prefill and any(_runtime_repack_refused(tile) for tile in replacements.values()):
            return
        if len(names) > 1:
            dict.pop(parent["in_proj_qkv"], ONE_ROW_CACHE, None)
        for name, (projection, *_) in pending.items():
            if type(projection) is not nn.QuantizedLinear:
                replacements[name] = replacements[name]._adopt_scoped(projection)
        dict.update(parent, replacements)


class _RepackSession:
    __slots__ = ("stock", "int8_inputs", "tile_exact", "record_exact")

    def __init__(self):
        self.stock = {}
        self.int8_inputs = {}
        self.tile_exact = set()
        self.record_exact = set()


_REPACK_SESSION: ContextVar[_RepackSession | None] = ContextVar("repack_session", default = None)


def _bias_signature(p):
    bias = dict.get(p, "bias")
    return (bias.dtype, bias.shape) if isinstance(bias, mx.array) else None


def _out_of_memory(error):
    return isinstance(error, MemoryError) or any(
        message in str(error).lower()
        for message in ("out of memory", "insufficient memory", "unable to allocate", "failed to allocate",
                        "allocation failed", "std::bad_alloc", "[metal::malloc] resource limit"))


@contextmanager
def _optional_repack():
    inference._PACKING_VERDICTS_ACTIVE[0] += 1
    token = inference._PACKING_VERDICTS.set({})
    session = _REPACK_SESSION.set(_RepackSession())
    try:
        yield
    except (MemoryError, RuntimeError) as error:
        if not _out_of_memory(error):
            raise
        inference.logger.warning("Fast Verify packing stopped at the device memory limit.")
    finally:
        _REPACK_SESSION.reset(session)
        inference._PACKING_VERDICTS.reset(token)
        inference._PACKING_VERDICTS_ACTIVE[0] -= 1


def _has_lora(model):
    return any(("lora_a" in m and "lora_b" in m) or type(m).__name__ == "LoRaLayer" for _, m in model.named_modules())


def _target_repackable(model):
    return (inference._lane_kernel_on()
            and inference._fast_verify_decision(model)
            and not getattr(model, "training", True)
            and os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") != "0"
            and not _has_lora(model))


def _draft_weight_covers(p):
    if p.bits != 4 or p.group_size != 64 or p.mode != "affine" or "bias" in p:
        return False
    weight, scales = p.get("weight"), p.get("scales")
    if (not isinstance(weight, mx.array) or weight.ndim != 2 or not isinstance(scales, mx.array)
            or scales.dtype != mx.bfloat16):
        return False
    n, codes = weight.shape
    k = codes * 8
    return matmul.lane_packable(n, k, p.group_size, p.bits, p.mode, scales.dtype)


@functools.cache
def _context_projection_fields(project):
    if not isinstance(project, FunctionType):
        return None
    try:
        tree = inference._function_ast(project)
    except (OSError, TypeError, SyntaxError):
        return None
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    if len(body) != 1 or not isinstance(body[0], ast.Return) or len(tree.args.args) != 2:
        return None
    args = [arg.arg for arg in tree.args.args]
    value = body[0].value
    fields = set()
    for call in value.elts if isinstance(value, ast.Tuple) else (value,):
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
                or not isinstance(call.func.value, ast.Name) or call.func.value.id != args[0]
                or call.keywords or len(call.args) != 1 or not isinstance(call.args[0], ast.Name)
                or call.args[0].id != args[1]):
            return None
        fields.add(call.func.attr)
    return frozenset(fields) if fields else None


def _register_repacked_draft(model, target):
    vars(model)["_unsloth_repacked_draft_owner"] = True
    state = inference._fast_verify_state(target)
    refs = [item for item in state.get("_unsloth_repacked_drafters", ()) if item() is not None and item() is not model]
    refs.append(ref(model))
    state["_unsloth_repacked_drafters"] = refs


def _repack_draft_simd(model, target):
    if (os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") == "0"
            or _has_lora(model) or _has_lora(target)
            or not nax.kernel_probe_passed(matmul.LANE_QMM_PROBE_KEY, matmul.__name__, "probe_lane_qmm", matmul.lane_qmm_available)
            or not verify_compatible()):
        return
    with conversion_lock, _optional_repack():
        if model.training or not inference.fast_verify_requested(target):
            return
        target_modules = {id(m) for _, m in target.named_modules()}
        owners = Counter(id(v) for _, v in tree_flatten(model.parameters()))
        owners.update(id(v) for _, v in tree_flatten(target.parameters()))
        covered = {id(p) for _, p in model.named_modules() if _stock_linear(p) and id(p) not in target_modules}
        # Rollback can itself run out of memory after the first install.
        _register_repacked_draft(model, target)
        try:
            for layer in model.layers:
                attn = layer.self_attn
                qkv = [p for name in ("q_proj", "k_proj", "v_proj") if id(p := attn.get(name)) in covered]
                if qkv:
                    prepared = []
                    for p in qkv:
                        entry = _prepare_one(p, owners, head=False)
                        if entry is None:
                            prepared = None
                            break
                        prepared.append((p, *entry))
                    if prepared:
                        _install_group(prepared, marker="_unsloth_repacked_draft")
                for parent, names in ((attn, ("o_proj",)), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
                    for name in names:
                        if id(p := parent.get(name)) in covered:
                            _repack_one(p, owners, head=False, marker="_unsloth_repacked_draft")
            if any(vars(m).get("_unsloth_repacked_draft") for _, m in model.named_modules()):
                _warm_simd_prefill((model,))
        except BaseException:
            restore_draft(model)
            raise


def repack_draft(model, target):
    module = sys.modules.get(inference._DFLASH2)
    if (module is None or type(model) is not module.DFlash2DraftModel or not inference.fast_verify_requested(target)
            or getattr(target, "training", True)
            or getattr(target, "_unsloth_mlx_distributed_parallel_mode", None)
            or inference._resolved_bindings(inference._NAX_QMM_CONTRACT) is None):
        return
    if not nax.nax_available():
        _repack_draft_simd(model, target)
        return
    with conversion_lock, _optional_repack():
        if model.training:
            return
        owners = Counter(id(v) for _, v in tree_flatten(model.parameters()))
        covered = {id(p) for _, p in model.named_modules() if type(p) is nn.QuantizedLinear}
        for layer in model.layers:
            attn = layer.self_attn
            project = getattr(getattr(attn, "_project_kv", None), "__func__", None)
            context = _context_projection_fields(project) or ()
            context_projections = tuple(getattr(attn, name, None) for name in context)
            if context_projections and all(isinstance(p, (nn.Linear, nn.QuantizedLinear)) for p in context_projections):
                context_modules = set(map(id, context_projections))
                for name, projection in tuple(attn.items()):
                    if id(projection) in covered:
                        _repack_draft_group(attn, (name,), covered, owners, _draft_weight_covers,
                                    context = project if id(projection) in context_modules else None)
            for name in ("gate_proj", "up_proj", "down_proj"):
                _repack_draft_group(layer.mlp, (name,), covered, owners, _draft_weight_covers)


def _shadow(module):
    clone = nn.Module.__new__(type(module))
    for source, target in ((vars(module), vars(clone)), (module, clone)):
        dict.update(target, ((k, v.copy() if isinstance(v, (dict, list, set)) and not isinstance(v, nn.Module) else v)
                             for k, v in source.items()))
    return clone


def _bitwise(actual, expected):
    return _same(actual, expected)


def _prefill_samples(sample, limit):
    k = sample.shape[-1]
    inputs = mx.tile(sample, (-(-(limit + matmul.LANE_QMM_MAX_ROWS) // len(sample)), 1))
    for count in range(limit + 1):
        yield inputs[:count], None
        yield inputs[None, :count], None
        for rows in range(1, count // 2 + 1):
            batch, rest = divmod(count, rows)
            if not rest:
                flat = inputs[:count].reshape(batch, rows, k)
                yield flat, mx.concatenate((flat, -flat[:, :1]), axis = 1)[:, :rows]
    for rows in range(1, matmul.LANE_QMM_MAX_ROWS + 1):
        batch = max(2, -(-limit // rows))
        flat = inputs[:batch * rows].reshape(batch, rows, k)
        yield flat, mx.concatenate((flat, -flat[:, :1]), axis = 1)[:, :rows]


def _verify_calls(call, reference, samples, *, reference_first = False):
    launches, verified = set(), set()
    token = matmul.packed_launches.set(launches)
    guard = _no_stock.set(True)
    inference._PACKING_VERDICTS_ACTIVE[0] += 1
    verdicts = inference._PACKING_VERDICTS.set({})

    try:
        for inputs, alternate in samples:
            expected = reference(inputs) if reference_first else None
            launches.clear()
            result = call(inputs)
            if not launches:
                return None
            if not launches.issubset(verified):
                if not _matching_outputs(result, reference(inputs) if expected is None else expected):
                    return None
                if alternate is not None and not _matching_outputs(call(alternate), reference(alternate)):
                    return None
                verified.update(launches)
    except _NeedsStock:
        return None
    finally:
        inference._PACKING_VERDICTS.reset(verdicts)
        inference._PACKING_VERDICTS_ACTIVE[0] -= 1
        _no_stock.reset(guard)
        matmul.packed_launches.reset(token)
    return frozenset(verified)


def _matching_outputs(actual, expected):
    actual = actual if isinstance(actual, tuple) else (actual,)
    expected = expected if isinstance(expected, tuple) else (expected,)
    return len(actual) == len(expected) and all(_bitwise(a, b) for a, b in zip(actual, expected))


def _runtime_repack_refused(tile):
    n, k = tile.logical_shape
    gs, bits, dtype = tile.group_size, tile.bits, tile.dtype
    layout = (n, k, gs, bits, dtype)
    family = (n, k, bits, gs, tile.mode, dtype, mx.uint32, dtype, dtype)
    small = (inference._LANE_QMM_ROUTE.tag,)
    return (
        inference._QMV_ROWS_LAYOUTS.get((dtype, gs, bits, (n, k * bits // 32))) is False
        or inference._NAX_INT8_QMM_VERIFIED.get(("dense", *layout)) is False
        or any(v is False and key[1:] == layout for key, v in _REPACKED_STAGED_VERIFIED.copy().items())
        or any(v is False and key[-len(family):] == family for key, v in inference._DENSE_QMM_VERIFIED.copy().items())
        or any(v is False and key[0] in small and key[1:6] == family[:4] + (dtype,)
               for key, v in inference._NAX_QMM_VERIFIED.copy().items())
    )


def _verify_projection(stock, tile, sample, limit):
    if _runtime_repack_refused(tile):
        return False
    key = prefill_key(tile, tile.dtype)
    ready = (_verified.get(key), _batched_verified.get(key))
    key = (*key, ready, os.environ.get("UNSLOTH_MLX_DENSE_PREFILL"))
    if key in _serving_verified:
        return True

    stock = _shadow(stock)
    root = nn.Module()
    root.stock, root.tile = stock, tile
    with inference.nax_quantized_linear(root, False), inference.dense_prefill_linear(root):
        if not _verify_calls(tile, stock, _prefill_samples(sample, limit)):
            return False
        boundary = max(limit + 1, inference._DENSE_QMM_MIN_ROWS + 1)
        long = mx.tile(sample, (-(-boundary // len(sample)), 1))[:boundary]
        if not _verify_calls(tile, stock, ((long, None),)):
            return False
    _serving_verified.add(key)
    return True


def _lane_shadow(module, *, target):
    clone = _shadow(module)
    clone._unsloth_lane_qmm = True
    vars(clone).pop("_unsloth_lane_qmm_ready", None)
    if target:
        clone._unsloth_lane_verify_scopes = 1
    if not isinstance(module, RepackedLinear):
        stock = nn.QuantizedLinear if _stock_linear(module) else type(module)
        clone.__class__ = inference._lane_module_class(stock)
    return clone


def _registered_verifier():
    """The first registered family's verifier forward, for a call that names none: its linears read any projection alike."""
    for family in inference.SPECULATIVE_FAMILIES.values():
        try:
            native = getattr(importlib.import_module(family.module), family.forward, None)
        except ImportError:
            continue
        if native is not None:
            return native
    return None


@contextmanager
def _serving_verifier(native, bindings):
    native = _registered_verifier() if native is None else native
    name = next((name for name, family in inference.SPECULATIVE_FAMILIES.items()
                 if getattr(sys.modules.get(family.module), family.forward, None) is native), None)
    if name is None:
        yield None
        return
    exact = inference._exact_verify_class(native, name, *(getattr(native, method, None) for method in inference._VERIFY_METHODS))
    if exact is None:
        yield None
        return
    verifier = inference._lane_verify_class(exact)()
    verifier._unsloth_lane_bindings = bindings
    state = inference._VERIFY_STATE
    previous = vars(state).copy()
    state.lane, state.serving, state.plain_decode = True, True, False
    try:
        yield verifier
    finally:
        vars(state).clear()
        vars(state).update(previous)


def _verify_samples(sample):
    k = sample.shape[-1]
    for rows in range(1, len(sample) + 1):
        for local in range(1, rows + 1):
            if rows % local == 0:
                yield sample[:rows].reshape(-1, local, k), None


def _verify_verifier(stock, tile, sample, native):
    stock, tile = (_lane_shadow(p, target = True) for p in (stock, tile))
    with _serving_verifier(native, tile._lane_bindings) as verifier:
        if verifier is None:
            return False
        packed_call, stock_call = (functools.partial(verifier._linear, p) for p in (tile, stock))
        if not _verify_calls(packed_call, stock_call, _verify_samples(sample), reference_first = True):
            return False
        inference._VERIFY_STATE.lane = False
        return bool(_verify_calls(packed_call, stock_call, _verify_samples(sample), reference_first = True))


def _verify_context(parent, project, replacements):
    stock, alternate = _shadow(parent), _shadow(parent)
    for name in _context_projection_fields(project):
        p = parent[name]
        if _stock_linear(p) or isinstance(p, RepackedLinear):
            stock[name] = _lane_shadow(p, target = False)
            alternate[name] = _lane_shadow(replacements.get(name, p), target = False)
    q = next(iter(replacements.values()))
    n, k = q.logical_shape
    limit = _repacked_qmm_staged_start(n, k, q.group_size)
    sample = mx.random.normal((limit, k), key = mx.random.key(k)).astype(q.dtype)
    return _verify_calls(functools.partial(project, alternate), functools.partial(project, stock),
                         _prefill_samples(sample, limit), reference_first = True) is not None

def _tile_words(group_size, bits):
    return group_size * bits // 32 + 1


def _tile_view(tile, encoding, logical, group_size = 64, bits = 4):
    # MLX specializes compiled model.state by shape and dtype. Include the metadata format in the sole leaf's shape.
    words = () if encoding == mx.bfloat16 else (_tile_words(group_size, bits),)
    shape = (tile.shape[0], tile.size // (tile.shape[0] * math.prod(words)), *words, *((1,) if logical == mx.float32 else ()))
    return tile if tile.shape == shape else tile.reshape(shape)


@functools.cache
def _exact_forward(native, short):
    # Substitute only the matmul expression in the verified MLX method, retaining its complete epilogue.
    bindings = inference._resolved_bindings(inference._DENSE_QMM_CONTRACT, report = False)
    if bindings is None or native is not nn.QuantizedLinear.__call__ or hasattr(native, "_unsloth_exact_route_of"):
        return None
    body = copy.deepcopy(inference._function_ast(native))
    method = "_short_matmul" if short else "_exact_matmul"
    body.body[0].value = ast.parse(f"self.{method}(x)", mode = "eval").body
    return inference._function_from_ast(native, body), bindings


@functools.lru_cache(maxsize = 128)
def _tile_format(shape, group_size = 64, bits = 4):
    # MLX can replay a captured model.state write without calling a Python setter.
    wide = shape[-1] == 1
    encoding = mx.bfloat16 if len(shape) - wide == 2 else mx.float16
    return shape[0], math.prod(shape[1:]) // _tile_words(group_size, bits), encoding, mx.float32 if wide else encoding


@dataclass(frozen = True, slots = True)
class _ServingState:
    tile: mx.array
    bias: mx.array | None
    dtype: mx.Dtype
    width: int
    native: FunctionType
    routes: tuple
    generation: int


@functools.lru_cache(maxsize = 128)
def _resident_routes(shape, dtype, verified, nax_limits, bits, group_size):
    _, k = shape
    floor, ceiling, after = nax_limits
    one = repacked_one_row(group_size, dtype, bits)
    replay = _compiled_project(shape, bits, group_size) if verified else None
    return (None, *(None if floor <= rows * k <= ceiling or rows * k >= after else
                    one if rows == 1 else replay if rows in verified else None
                    for rows in range(1, 9)))


@functools.cache
def _repacked_small_rows(rows, bits = 4, group_size = 64):
    @mx.compile
    def project(x, tile):
        flat = mx.stop_gradient(x).reshape(rows, x.shape[-1])
        y = small_rows(flat, tile, bits, group_size = group_size).reshape(*x.shape[:-1], tile.shape[0])
        return repacked_input_derivative(group_size, bits = bits)(x, y, tile)
    return project


class RepackedAffineProjection(RepackedProjection):
    __slots__ = ()

    def borrow(self, fields = _FIELDS):
        if _no_stock.get():
            raise _NeedsStock
        with self._storage_lock:
            if not isinstance(self, RepackedAffineProjection):
                return tuple(dict.__getitem__(self, name) for name in fields)
            source = capture_source(self)
            frame = vars(self).get("_call_fields")
            if frame is None:
                return source.borrow(fields)
            if not frame:
                frame.update(zip(_FIELDS, source.borrow()))
            return tuple(frame[name] for name in fields)

    def _to_stock(self, *, evaluate = True):
        with conversion_lock, self._dtype_lock:
            if isinstance(self, RepackedAffineProjection):
                source = self.borrow()
                if evaluate:
                    mx.eval(*source)
                self._publish_stock(source)

    def _set_training_mode(self, mode):
        if mode:
            RepackedAffineProjection._to_stock(self)
        nn.Module._set_training_mode(self, mode)


class RepackedLinear(RepackedAffineProjection, nn.QuantizedLinear):
    _repacked_key = "repacked"

    def __init__(self, tile, dtype, bias = None, *, group_size = 64, bits = 4, _evaluated = False):
        nn.Module.__init__(self)
        self.group_size, self.bits, self.mode = group_size, bits, "affine"
        self._dtype_lock, self._storage_lock = RLock(), RLock()
        packed, tile = tile, _tile_view(tile, dtype, dtype, group_size, bits)
        # _evaluated covers only the source tile, not a reshaped view.
        if not _evaluated or tile is not packed:
            mx.eval(tile)
        dict.__setitem__(self, "repacked", tile)
        track_tile(tile)
        if bias is not None:
            dict.__setitem__(self, "bias", bias)
        vars(self)["_lane_bindings"] = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
        vars(self)["_dense_bindings"] = inference._resolved_bindings(inference._DENSE_QMM_CONTRACT)
        self.eval().freeze()
        self._no_grad = FrozenFields(self, self._repacked_key)
        self._publish_serving()
        _live_epoch[0] += 1
        _live[id(self)] = self

    def _adopt_scoped(self, projection):
        _live_epoch[0] += 1
        # The open scopes hold the projection itself and must unwind it after conversion.
        _remember_stock_scopes(projection)
        state = vars(projection)
        if state.get("_unsloth_nax_qmm_scopes"):
            nax_class = next(kind for kind, marker, _ in state["_unsloth_repacked_stock_scopes"]
                             if marker == "_unsloth_nax_qmm_native")
            state.update(_unsloth_repacked_nax_call = nax_class.__call__,
                         _unsloth_nax_qmm_route = nax_class._unsloth_nax_qmm_route,
                         _unsloth_nax_qmm_rows = dict.__getitem__(projection, "_unsloth_nax_qmm_rows"))
        state.update(vars(self))
        # Stock and packed lane readers share the readiness signature, not the verdict behind it.
        state.pop("_unsloth_lane_qmm_ready", None)
        dict.clear(projection)
        dict.update(projection, self)
        projection._no_grad = FrozenFields(projection, self._repacked_key)
        RepackedLinear._publish_serving(projection)
        projection.__class__ = type(self)
        track_tile(projection.repacked)
        _live[id(projection)] = projection
        return projection

    def _adopt_target(self, projection):
        _live_epoch[0] += 1
        native, state, fields = type(projection), vars(projection).copy(), dict(projection)
        try:
            if native is not nn.QuantizedLinear:
                self._adopt_scoped(projection)
            else:
                vars(projection).update(vars(self))
                vars(projection).pop("_unsloth_lane_qmm_ready", None)
                dict.__setitem__(projection, self._repacked_key, self.repacked)
                for name in _FIELDS:
                    dict.__delitem__(projection, name)
                projection.__class__ = type(self)
                track_tile(projection.repacked)
                projection._no_grad = FrozenFields(projection, self._repacked_key)
                _live[id(projection)] = projection
        except BaseException:
            projection.__class__ = native
            object.__setattr__(projection, "__dict__", state)
            dict.clear(projection)
            dict.update(projection, fields)
            _live.pop(id(projection), None)
            _live_epoch[0] += 1
            raise

    def __copy__(self, memo = None):
        bindings = ("_lane_bindings", "_dense_bindings")
        omit = (*bindings, "_dtype_lock", "_storage_lock", "_resident")
        clone = copy_projection(self, memo, omit)
        vars(clone).update({k: vars(self)[k] for k in bindings}, _dtype_lock = RLock(), _storage_lock = RLock())
        clone._publish_serving()
        _live_epoch[0] += 1
        _live[id(clone)] = clone
        return clone

    def __deepcopy__(self, memo):
        return self.__copy__(memo)

    @classmethod
    def from_stock(cls, p, *, require_prefill = False, verifier = None):
        if (not _stock_linear(p) or p.training or p.trainable_parameters()
                or os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") == "0"):
            return None
        arrays = tuple(p.get(name) for name in _FIELDS)
        layout = _stock_pack_layout(p, arrays, require_prefill)
        if layout is None:
            return None
        n, k, staged_start = layout
        _, scales, _ = arrays
        gs, bits = p.group_size, p.bits
        session = _REPACK_SESSION.get()
        stock_key = (cls, n, k, gs, bits, p.mode, scales.dtype, _bias_signature(p), bool(require_prefill), verifier)
        if session is not None and stock_key in session.stock:
            if not session.stock[stock_key] or inference.ane.prepared_source(p):
                return None
            tile = matmul.lane_pack(*arrays, gs, bits = bits)
            q = cls(tile, scales.dtype, p.get("bias"), group_size = gs, bits = bits)
            if require_prefill:
                q._unsloth_repacked_prefill_covered = True
            return q
        if not nax.kernel_probe_passed(_REPACK_PROBE_KEY, matmul.__name__, "probe_lane_packed"):
            return None
        if inference.ane.prepared_source(p):
            return None
        admitted = False
        try:
            tile = matmul.lane_pack(*arrays, gs, bits = bits)
            if not _blocks_match(n, k, lambda rows: matmul.lane_unpack(tile[rows], gs, scales.dtype, bits = bits),
                                 lambda rows: tuple(a[rows] for a in arrays)):
                return None
            most = matmul.LANE_QMM_MAX_ROWS if require_prefill else 9
            x = mx.random.normal((most, k), key = mx.random.key(k)).astype(scales.dtype)
            if not require_prefill:
                lane_got = matmul.lane_packed_qmms(x[:8], [tile], gs, bits = bits, record = False)[0]
                lane_ref = matmul.lane_packed_reference(x[:8], *arrays, gs, bits)
                one_got = matmul.packed_native_qmv(x[:1], tile, scales.dtype, bits = bits, group_size = gs)
                one_ref = mx.quantized_matmul(x[:1], *arrays, transpose = True, group_size = gs, bits = bits)
                if lane_got is None or lane_ref is None or one_got is None or one_ref is None:
                    return None
                row_eqs = [_equal_bits(lane_got, lane_ref, mx.uint32), _equal_bits(one_got, one_ref, mx.uint32)]
                mx.eval(*row_eqs)
                if not all(eq.item() for eq in row_eqs) or not matmul.qmv_rows_matches(x[:4], *arrays, gs, bits, tile):
                    return None
            sample_rows = max(_PREFILL_SAMPLE_ROWS, (staged_start or 1) - 1)
            wide = mx.random.normal((sample_rows, k), key = mx.random.key(n)).astype(scales.dtype)
            if not _blocks_match(n, k, lambda rows: (matmul.packed_dequantize(tile[rows], gs, scales.dtype, bits = bits),),
                                 lambda rows: (mx.dequantize(*(a[rows] for a in arrays), group_size = gs, bits = bits),)):
                return None
            if n % 64 == 0:
                wide_eqs = []
                if nax.nax_available():
                    check_rows = staged_start or (_repacked_qmm_staged_start(n, k, gs) if repacked_staged_supported(n, k, gs, bits)
                                                  else (sample_rows if k % 64 == 0 and _native_qmm_splits(sample_rows, n, k, gs) == 1 else None))
                    if check_rows is not None:
                        check_x = wide if check_rows <= sample_rows else mx.tile(wide, (-(-check_rows // sample_rows), 1))[:check_rows]
                        st_got = repacked_prefill_qmm("staged", gs, record = False, bits = bits)(check_x, tile)
                        st_ref = mx.quantized_matmul(check_x, *arrays, transpose = True, group_size = gs, bits = bits)
                        if st_got is None or st_ref is None:
                            return None
                        wide_eqs.append(_equal_bits(st_got, st_ref, mx.uint32))
                if nax._int8_dtype_ok(scales.dtype):
                    i8_got = repacked_prefill_qmm("int8", gs, record = False, bits = bits)(wide, tile)
                    i8_ref = nax.int8_qmm(wide, *arrays, bits)
                    if i8_got is None or i8_ref is None:
                        return None
                    wide_eqs.append(_equal_bits(i8_got, i8_ref, mx.uint32))
                if wide_eqs:
                    mx.eval(*wide_eqs)
                    if not all(eq.item() for eq in wide_eqs):
                        return None
            if not install_verify():
                return None
            q = cls(tile, scales.dtype, p.get("bias"), group_size = gs, bits = bits, _evaluated = True)
            if not require_prefill and not verify_matches(p, q, x):
                return None
            probe = wide
            if staged_start is not None and staged_start > sample_rows:
                probe = mx.tile(wide, (-(-staged_start // sample_rows), 1))[:staged_start]
            staged = repacked_qmm_ready(q, probe, arrays)
            if require_prefill and not staged:
                return None
            prefill_prepare(q, wide, arrays)
            if require_prefill:
                q._unsloth_repacked_prefill_covered = True
            q._publish_serving()
            if require_prefill and (not _verify_projection(p, q, wide, staged_start) or not _verify_verifier(p, q, x, verifier)):
                return None
            admitted = True
            return q
        finally:
            if session is not None:
                session.stock[stock_key] = admitted

    def _publish_serving(self):
        state = vars(self)
        tile = dict.__getitem__(self, "repacked")
        n, groups, _, dtype = _tile_format(tile.shape, self.group_size, self.bits)
        k = groups * self.group_size
        previous = state.get("_resident")
        native = nn.QuantizedLinear.__call__
        routes = ()
        if dtype in _HALF and _exact_forward(native, False) is not None:
            limits = (state["_unsloth_nax_qmm_floor"], state["_unsloth_nax_qmm_ceiling"],
                      state["_unsloth_nax_qmm_next"]) if state.get("_unsloth_repacked_nax_call") else (1, 0, math.inf)
            verified = _verified.get((n, k, dtype, self.bits, self.group_size), frozenset())
            routes = _resident_routes((n, k), dtype, verified, limits, self.bits, self.group_size)
        state["_resident"] = _ServingState(tile, dict.get(self, "bias"), dtype, k, native, routes,
                                            0 if previous is None else previous.generation + 1)

    @property
    def logical_shape(self):
        n, groups, _, _ = self._tile_format
        return n, groups * self.group_size

    @property
    def _tile_format(self):
        return _tile_format(dict.__getitem__(self, "repacked").shape, self.group_size, self.bits)

    @property
    def _encoded_dtype(self):
        return self._tile_format[2]

    @property
    def dtype(self):
        return self._tile_format[3]

    def _publish_stock(self, source):
        self._publish_cast(dict(zip(_FIELDS, source)))

    def __setitem__(self, name, value):
        if name != "repacked" and not (name == "bias" and isinstance(value, mx.array)):
            return RepackedProjection.__setitem__(self, name, value)
        with self._storage_lock, publication_lock:
            if name == "repacked" and isinstance(self, RepackedLinear):
                validate_tile(name, dict.__getitem__(self, name), value)
            dict.__setitem__(self, name, value)
            if isinstance(self, RepackedLinear):
                self._publish_serving()

    def __delitem__(self, name):
        if name == "bias":
            self.pop(name)
        else:
            RepackedProjection.__delitem__(self, name)

    def pop(self, name, *default):
        if name == "bias":
            with self._storage_lock, publication_lock:
                result = dict.pop(self, name, *default)
                if isinstance(self, RepackedLinear):
                    self._publish_serving()
                return result
        return RepackedProjection.pop(self, name, *default)

    def _cast_arrays(self, codes, metadata, affine_bias, bias_dtype = None):
        changes = {"bias": self["bias"].astype(bias_dtype)} if bias_dtype is not None else {}
        if simd_record(self) or codes != mx.uint32 or affine_bias != metadata or metadata not in (*_HALF, mx.float32):
            w, s, b = self.borrow()
            # A multi-output node releases the old tile when any stock field is evaluated.
            stock = mx.depends([w.astype(codes), s.astype(metadata), b.astype(affine_bias)], [])
            changes.update(zip(_FIELDS, stock))
        elif metadata != self.dtype:
            tile, encoding = self.repacked, self._encoded_dtype
            if metadata != mx.float32 and metadata != encoding:
                w, s, b = self.borrow()
                tile = matmul.lane_pack(w, s.astype(metadata), b.astype(metadata), self.group_size, bits = self.bits)
                encoding = metadata
            changes["repacked"] = _tile_view(tile, encoding, metadata, self.group_size, self.bits)
        return changes

    def _publish_cast(self, changes):
        with self._storage_lock, publication_lock:
            _live_epoch[0] += 1
            if "weight" in changes or ("repacked" in changes and
                                      _tile_format(changes["repacked"].shape, self.group_size, self.bits)[3] != self.dtype):
                vars(self).pop("_repack_small_rows", None)
                vars(self).pop("_repack_few_rows", None)
                vars(self).pop("_repack_profile", None)
            if "weight" in changes:
                vars(self).pop("_unsloth_lane_qmm_ready", None)
                vars(self).pop("_unsloth_repacked_draft", None)
            if "repacked" in changes:
                track_tile(changes["repacked"])
            dict.update(self, changes)
            if "weight" in changes:
                # MLX traversals of the same model must finish before a cast changes its parameter keys.
                dict.__delitem__(self, "repacked")
                if dict.__contains__(self, "bias"):
                    dict.__setitem__(self, "bias", dict.pop(self, "bias"))  # stock key order, for positional predicates
                _restore_stock_scope(self, vars(self).pop("_unsloth_draft_stock_class", nn.QuantizedLinear))
                vars(self)["_resident"] = None
                self._no_grad = set(self._no_grad)
                self._no_grad.discard("repacked")
                self.freeze(keys = list(_FIELDS))
                _live.pop(id(self), None)
                _live_epoch[0] += 1
            else:
                self._publish_serving()

    def _stock_matmul(self, x):
        w, scales, biases = self.borrow()
        return mx.quantized_matmul(x, w, scales = scales, biases = biases, transpose = True,
                                   group_size = self.group_size, bits = self.bits, mode = self.mode)

    def _short_matmul(self, x):
        y = prefill_project(self, x)
        return self._stock_matmul(x) if y is None else y

    def _exact_matmul(self, x):
        if not x.size:
            matmul.record_packed_launch(RepackedLinear._exact_matmul, 0)
            return mx.broadcast_to(x[..., :1], (*x.shape[:-1], self.logical_shape[0]))
        if x.size != x.shape[-1]:
            y = repacked_prefill_qmm("qmm", self.group_size, bits = self.bits)(x, self.repacked)
            return self._stock_matmul(x) if y is None else y
        inline = nax.nax_available() and os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") != "0"
        tile = dict.__getitem__(self, "repacked")
        if inline:
            matmul.record_packed_launch(repacked_one_row, True)
        return self._submitted(repacked_one_row(self.group_size, bits = self.bits)(x, tile) if inline else self._qmv(x), tile)

    @staticmethod
    def _submitted(y, tile):
        pending = _PACKED_DECODE_BYTES.get()
        if pending is not None:
            pending += tile.nbytes
            if pending >= _DECODE_SUBMIT_BYTES:
                try:
                    inference._submit(y)
                except ValueError as error:
                    if "inside a graph transformation" not in str(error):
                        raise
                pending = 0
            _PACKED_DECODE_BYTES.set(pending)
        return y

    def _qmv(self, x):
        matmul.record_packed_launch(repacked_one_row, False)
        return repacked_one_row(self.group_size, x.dtype, self.bits)(x, self.repacked)

    def _uses_small_rows(self, rows):
        return 1 <= rows <= 8 and bool(vars(self).get("_repack_small_rows", 0) & (1 << rows))

    def _small_row_product(self, x, rows):
        return _repacked_small_rows(rows, self.bits, self.group_size)(x, self.repacked)

    def _small_row_forward(self, x, rows):
        y = self._small_row_product(x, rows)
        if rows <= 4:
            y = self._submitted(y, self.repacked)
        return y + self["bias"] if "bias" in self else y

    def _few_row_forward(self, x):
        n, k = self.logical_shape
        flat = mx.stop_gradient(x).reshape(-1, k)
        y = few_rows(flat, self.repacked, self.bits, group_size = self.group_size)
        y = repacked_input_derivative(self.group_size, bits = self.bits)(x, y.reshape(*x.shape[:-1], n), self.repacked)
        return y + self["bias"] if "bias" in self else y

    def _one_row(self, x):
        """The stock one-row `mx.quantized_matmul` of x, without a bias."""
        with read_repacked(self) as p:
            if p is not None and p._direct(x) and mx.quantized_matmul is _native_qmm:
                one = x.size == x.shape[-1] and p._uses_small_rows(1)
                y = p._small_row_product(x, 1) if one else p._qmv(x)
                return p._submitted(y, dict.__getitem__(p, "repacked"))
            w, scales, biases = p.borrow() if p is not None else tuple(self[name] for name in _FIELDS)
            return mx.quantized_matmul(x, w, scales = scales, biases = biases, transpose = True,
                                       group_size = self.group_size, bits = self.bits, mode = self.mode)

    def _native(self, x):
        native = nn.QuantizedLinear.__call__
        if (isinstance(native, FunctionType) and isinstance(x, mx.array) and x.ndim and self._direct(x)
                and mx.quantized_matmul is _native_qmm):
            trivial = x.size in (0, x.shape[-1])
            short = not trivial and prefill_ready(self, x)
            if trivial or short or repacked_qmm_ready(self, x):
                exact = _exact_forward(native, short)
                if exact is not None and inference._bindings_intact(exact[1]):
                    return exact[0](self, x)
            if vars(self).get("_unsloth_repacked_target") and not vars(self).get("_unsloth_singleton_scopes"):
                rows = x.size // x.shape[-1]
                exact = _exact_forward(native, False)
                if exact is not None and inference._bindings_intact(exact[1]):
                    if 2 <= rows <= 8:
                        if (vars(self).get("_repack_few_rows") and rows >= (4 if self.bits == 4 else 6)
                                and self.logical_shape[0] >= 512
                                and few_rows_supported(rows, self.bits, self.group_size, *self.logical_shape)):
                            return self._few_row_forward(x)
                        return self._small_row_forward(x, rows)
                    if (rows > matmul.LANE_QMM_MAX_ROWS and x.ndim >= 2 and rows == x.shape[-2]
                            and self.logical_shape[0] <= 8192
                            and (y := _narrow_prefill(mx.contiguous(mx.stop_gradient(x).reshape(-1, x.shape[-1])),
                                                      self.repacked, x.shape[-1], self.group_size, self.bits,
                                                      self._encoded_dtype, self.borrow)) is not None):
                        y = repacked_input_derivative(self.group_size, bits = self.bits)(x, y.reshape(*x.shape[:-1], -1), self.repacked)
                        return y + self["bias"] if "bias" in self else y
        return native(self, x)

    def _direct(self, x):
        _, groups, _, dtype = self._tile_format
        return (not simd_record(self) and not self.training and x.ndim and x.dtype == dtype and dtype in _HALF
                and x.shape[-1] == groups * self.group_size
                and not getattr(inference._LANE_STATE, "native", False))

    def _lane_signature(self, dtype):
        n, k = self.logical_shape
        meta = (n, k // self.group_size)
        return (dtype, mx.uint32, (n, k * self.bits // 32), self.dtype, meta, self.dtype, meta, self.group_size, self.bits,
                self.mode)

    def _lane_direct(self, x):
        return matmul.lane_qmm is _native_lane and isinstance(x, mx.array) and self._direct(x)

    def _prefill(self, x):
        if _scoped_singletons(self, x):
            return mx.concatenate([self._prefill(x[row:row + 1]) for row in range(x.shape[0])], axis = 0)
        nax_call = vars(self).get("_unsloth_repacked_nax_call")
        if nax_call is not None:
            return nax_call(self, x)
        if self.__dict__.get("_unsloth_dense_qmm_scopes") and self._dense_bindings is not None:
            return inference._dense_linear(self, x, self._dense_bindings, RepackedLinear._native)
        return self._native(x)

    def __call__(self, x):
        serving = self._resident
        if serving is None:
            return nn.QuantizedLinear.__call__(self, x)
        if type(x) is mx.array and x.dtype == serving.dtype:
            shape = x.shape
            if len(shape) >= 2 and shape[-2] == 1 and shape[-1] == serving.width:
                rows = shape[0] if len(shape) == 3 else x.size // serving.width
                if (rows < len(serving.routes) and (read := serving.routes[rows]) is not None
                        and (rows == 1 or not vars(self).get("_unsloth_singleton_scopes"))
                        and not self._uses_small_rows(rows)
                        and nn.QuantizedLinear.__call__ is serving.native and mx.quantized_matmul is _native_qmm
                        and serving.native.__globals__.get("mx") is mx
                        and not self._training and not vars(self).get("_unsloth_lane_qmm")
                        and not inference._LANE_STATE.__dict__.get("native")
                        and self.mode == "affine"
                        # MLX can change captured model.state without calling a Python setter.
                        and dict.get(self, "repacked") is serving.tile and dict.get(self, "bias") is serving.bias):
                    if rows == 1 and nax.nax_available() and os.environ.get("UNSLOTH_MLX_VERIFY_QMV_ROWS") != "0":
                        read = repacked_one_row(self.group_size, bits = self.bits)
                    if matmul.packed_launches.get() is not None:
                        if rows == 1:
                            matmul.record_packed_launch(repacked_one_row, True)
                        else:
                            matmul.record_packed_launch(_compiled_project, x.shape)
                    y = read(x, serving.tile)
                    if 1 <= rows <= 4:
                        y = RepackedLinear._submitted(y, serving.tile)
                    return y if serving.bias is None else y + serving.bias
        with self._storage_lock:
            if not isinstance(self, RepackedLinear):
                return nn.QuantizedLinear.__call__(self, x)
            state = vars(self)
            if (state.get("_repack_small_rows") and type(x) is mx.array and x.ndim and x.shape[-1]
                    and self._uses_small_rows(rows := x.size // x.shape[-1]) and self._direct(x)
                    and (rows == 1 or not state.get("_unsloth_singleton_scopes"))
                    and mx.quantized_matmul is _native_qmm and nn.QuantizedLinear.__call__ is serving.native):
                return self._small_row_forward(x, rows)
            previous = state.get("_call_fields")
            state["_call_fields"] = {}
            try:
                if self.__dict__.get("_unsloth_lane_qmm") and self._lane_bindings is not None:
                    return inference._lane_linear(self, x, self._lane_bindings, RepackedLinear._prefill,
                                                  packed = self._lane_direct(x))
                return self._prefill(x)
            finally:
                if previous is None:
                    del state["_call_fields"]
                else:
                    state["_call_fields"] = previous

_READY = {}
_CACHE_PATH = Path.home() / ".cache" / "unsloth" / "mlx_repack_calibration"
_logger = logging.getLogger(__name__)
_LOW_SPLIT = (4, 1)
_SMALL_ROWS = ("small_rows",)
_ROW_QMV = ("row_qmv",)
# Measured record mean ratios to stock reach 1.0043, against a 1.0069–1.0113 null p99.
_VERIFY_MEAN_FACTOR = 1.005
_EXACT_KINDS = {("row_qmv_prepared",): "prepared", ("row_qmv_inline",): "inline"}
VERIFY_BANDS = (2, 4, 8, 16, matmul.LANE_QMM_MAX_ROWS)
# 3-bit g64 record launches pay on NAX GPUs from this many elements, wider codes from proportionally more.
_REPACK_MIN_ELEMENTS = 1 << 23
# Stock reads 4- and 8-bit codes as whole aligned words; their tiles pay only on launches this wide and this deep.
_ALIGNED_BITS = (4, 8)
_ALIGNED_MIN_SIDE = 4096
# The verify widths a repacked target serves; every verify width outside repacking.
served_widths = ContextVar("served_widths", default=tuple(range(2, matmul.LANE_QMM_MAX_ROWS + 1)))


class RepackProfile(NamedTuple):
    two: tuple
    low: tuple
    short: tuple
    wide: tuple
    one: int | tuple = 2
    extra: tuple = ()
    exact: tuple = ()

    def route(self, rows):
        if 2 <= rows < len(self.exact) + 2:
            return self.exact[rows - 2]
        if rows == 2:
            return self.two
        return self.low if rows <= 4 else self.short if rows <= 8 else self.wide


def record_supported(n, groups, bits, group_size=64):
    # A record spans 32 outputs, and native-order QMV loads a full SIMD strip.
    strip = 256 if bits == 6 and group_size == 64 else 512
    return (
        bits in (2, 3, 5, 6)
        and n > 0
        and n % 32 == 0
        and groups > 0
        and group_size in matmul._LANE_GROUP_SIZES
        and groups * group_size % strip == 0
        and n * groups * (group_size * bits // 32 + 1) < (1 << 31)
    )


_DEFAULT_INPUTS = {}


@functools.cache
def _fp64_unpack_table(group_size, bits):
    bit = np.arange(group_size, dtype=np.uint32) * bits
    word, shift = bit // 32, bit % 32
    return word, shift, shift + bits > 32


def _fp64(x, source, bits):
    w, scales, biases = source
    group_size = x.shape[-1] // scales.shape[-1]
    words = np.asarray(w).reshape(w.shape[0], -1, group_size * bits // 32)
    s, b = (
        np.asarray(a if a.dtype == mx.float32 else a.astype(mx.float32), dtype=np.float64) for a in (scales, biases)
    )
    word, shift, crosses = _fp64_unpack_table(group_size, bits)
    codes = words[:, :, word] >> shift
    codes[:, :, crosses] |= words[:, :, word[crosses] + 1] << (32 - shift[crosses])
    exact = (codes & ((1 << bits) - 1)) * s[:, :, None] + b[:, :, None]
    cached_in = _DEFAULT_INPUTS.get((x.shape[0], x.shape[1], x.dtype))
    x64 = cached_in[1] if cached_in is not None and x is cached_in[0] else np.asarray(x.astype(mx.float32), dtype=np.float64)
    return x64 @ exact.reshape(w.shape[0], x.shape[1]).T


def _ulp_spacing(magnitude, dtype):
    mantissa, minimum = (10, -14) if dtype == mx.float16 else (7, -126)
    return np.ldexp(1.0, np.maximum(np.frexp(magnitude)[1] - 1, minimum) - mantissa)


def _ulps(y, expected):
    return np.abs(np.asarray(y.astype(mx.float32)) - expected) / _ulp_spacing(np.abs(expected), y.dtype)


def _inputs(k, dtype):
    key = matmul.LANE_QMM_MAX_ROWS, k, dtype
    entry = _DEFAULT_INPUTS.get(key)
    if entry is None:
        x = mx.random.normal((matmul.LANE_QMM_MAX_ROWS, k), key=mx.random.key(0)).astype(dtype)
        entry = x, np.asarray(x.astype(mx.float32), dtype=np.float64)
        _DEFAULT_INPUTS[key] = entry
    return entry[0]


def _sample_indices(n):
    if n > 128:
        blocks = (np.linspace(0, n // 32 - 1, 4, dtype=np.int32) * 32)[:, None]
        return mx.array((blocks + np.arange(32, dtype=np.int32)).reshape(-1))


def _sample(source):
    rows = _sample_indices(source[0].shape[0])
    return source if rows is None else tuple(mx.take(a, rows, axis=0) for a in source)


@contextmanager
def _stock_baselines(source, bits, verifier=None):
    group_size = source[0].shape[1] * 32 // (bits * source[1].shape[1])
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    with _serving_verifier(verifier, bindings) as runner:
        if runner is None:
            yield None, None
            return
        stock = dict.__new__(nn.QuantizedLinear)
        nn.Module.__init__(stock)
        vars(stock).update(bits=bits, group_size=group_size, mode="affine")
        dict.update(stock, zip(STOCK_FIELDS, source))
        stock = _lane_shadow(stock.eval().freeze(), target=True)
        indices = _sample_indices(source[0].shape[0])

        def full(x):
            if len(x) == 1:
                return _stock_one(x, source, bits, group_size)
            inference._VERIFY_STATE.lane_low = inference._lane_exact_width(len(x))
            return runner._linear(stock, x[None]).reshape(len(x), -1)   # indexing would add a copy launch

        def columns(y):
            return y if indices is None else mx.take(y, indices, axis=-1)

        try:
            yield full, lambda x: columns(full(x))
        finally:
            dict.clear(stock)
            vars(stock).clear()
            source = None


def _verify_error_within(peak, mean, stock_mean):
    return peak <= 2 and mean <= _VERIFY_MEAN_FACTOR * stock_mean


def _accurate(output, reference, stock):
    return _accurate_values(np.asarray(output.astype(mx.float32)), output.dtype, reference, stock)


def _accurate_values(output, dtype, reference, stock):
    magnitude = np.abs(reference)
    spacing = _ulp_spacing(magnitude, dtype)
    floor = _ulp_spacing(magnitude.max(axis=-1, keepdims=True), dtype) / 128
    absolute = np.abs(output - reference)
    peak = (absolute / np.maximum(spacing, floor)).max()
    return _verify_error_within(peak, (absolute / spacing).mean(), stock.mean())


def _accurate_ref_bounds(reference, dtype):
    magnitude = np.abs(reference)
    spacing = _ulp_spacing(magnitude, dtype)
    floor = _ulp_spacing(magnitude.max(axis=-1, keepdims=True), dtype) / 128
    return spacing, np.maximum(spacing, floor)


def _accurate_bucket_widths(buckets, stocks_by_m, reference, dtype):
    spacing, denom = _accurate_ref_bounds(reference, dtype)
    for ms, arr in buckets:
        hi = arr.shape[0]
        abs_out = np.abs(arr - reference[:hi])
        row_peaks = (abs_out / denom[:hi]).max(axis=1)
        row_means = (abs_out / spacing[:hi]).mean(axis=1)
        for m in ms:
            peak = row_peaks[:m].max()
            mean = row_means[:m].mean()
            stock_mean = (np.abs(np.asarray(stocks_by_m[m]) - reference[:m]) / spacing[:m]).mean()
            if not _verify_error_within(peak, mean, stock_mean):
                return False
    return True


def _routes(groups, bits, rows, group_size=64):
    if rows <= 4:
        yield _LOW_SPLIT
    narrow = group_size * bits % 64 == 0
    columns = 16 if narrow and bits > 3 and rows <= 8 else 32
    # Prepared lane sums read faster, but can pass the sampled check and still exceed 2 ULP on other rows.
    yield (4, "contiguous", "spread", "inline", columns)
    yield (4, "contiguous", "spread", False, columns)
    yield (4, "buffered", "spread", "inline", columns)
    if groups >= 8:
        yield (8, "interleave", "spread", "inline", 32)
    if groups * group_size >= 1024 and rows > 8:
        yield (8, "grid", "spread", False, 32)
    if bits > 3 and rows > 4:
        # Centering reduces bias cancellation but adds work per group.
        yield (4, "contiguous", "compensated", "inline", 16 if narrow else 32)
    if rows <= 8:
        yield _SMALL_ROWS


def _stock_one(x, source, bits, group_size=64):
    return mx.quantized_matmul(x, *source, transpose=True, group_size=group_size, bits=bits)


def _same_bits(a, b):
    return mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


def record_exact_rows_route(n, k, bits, route, rows, group_size=64):
    # qmv_rows decodes each code once for every row; record QMV decodes it once per row.
    return (route in _EXACT_KINDS and rows <= matmul.QMV_ROWS_MAX
            and matmul.qmv_rows_supported(n, k, group_size, bits, "affine"))


def record_exact_rows(x, records, bits, route, *, group_size=64):
    args = matmul.qmv_rows_args(x, bits, _EXACT_KINDS[route])
    return [matmul.qmv_rows(x, w, None, None, group_size, bits, *args, record=False) for w in records]


def record_project(x, record, n, bits, route, prepared=None, *, group_size=64):
    if route == _FEW_ROWS:
        return few_rows(x, record, bits, group_size=group_size)
    if route == _SMALL_ROWS:
        return small_rows(x, record, bits, group_size=group_size)
    if record_exact_rows_route(n, x.shape[1], bits, route, x.shape[0], group_size):
        return record_exact_rows(x, (record,), bits, route, group_size=group_size)[0]
    if route == _ROW_QMV or route in _EXACT_KINDS:
        return record_qmv(x, record, n, bits, group_size=group_size)
    if len(route) == 2:
        return record_low(x, record, n, bits, *route, group_size=group_size)
    return record_lane_many(
        x, (record,), (n,), bits, *route, prepared=prepared, group_size=group_size
    )[0]


def _project_one(x, record, n, bits, route, group_size=64):
    if route == _SMALL_ROWS:
        return small_rows(x, record, bits, group_size=group_size)
    if route in _EXACT_KINDS:
        return record_exact_rows(x, (record,), bits, route, group_size=group_size)[0]
    return record_qmv(x, record, n, bits, sg=route, group_size=group_size)


def record_project_rows(x, record, n, bits, profile, *, verify=True, prepared=None, group_size=64):
    rows = x.shape[0]
    if rows == 1:
        return _project_one(x, record, n, bits, profile.one, group_size)
    if rows < len(profile.exact) + 2:
        return record_project(x, record, n, bits, profile.route(rows), group_size=group_size)
    if not verify or rows > matmul.LANE_QMM_MAX_ROWS:
        return record_prefill(x, record, n, bits, group_size=group_size)
    if rows <= 16:
        return record_project(x, record, n, bits, profile.route(rows), prepared, group_size=group_size)
    split = profile.extra[rows - 17] if profile.extra else min(16, rows - 2)
    return _wide_rows(x, record, n, bits, profile, split, group_size)


def _wide_rows(x, record, n, bits, profile, split, group_size=64):
    if split == 0:
        return record_project(x, record, n, bits, profile.wide, group_size=group_size)
    return mx.concatenate([
        record_project(part, record, n, bits, profile.route(part.shape[0]), group_size=group_size)
        for part in (x[:split], x[split:])
    ])


def worth_repacking(bits, outputs, k):
    """Whether a verify launch of `outputs` rows of a `k`-deep affine weight reads faster packed (group size 64 on NAX GPUs)."""
    if bits in _ALIGNED_BITS:
        return outputs >= _ALIGNED_MIN_SIDE and k >= _ALIGNED_MIN_SIDE
    return 3 * outputs * k >= bits * _REPACK_MIN_ELEMENTS


def _choose_route(x, reference, sample_stock, packed_sample, bits, widths, grouped=False, group_size=64, deep=False):
    groups = x.shape[1] // group_size
    n_sample = reference.shape[1]
    checks = [
        (
            x[:m],
            reference[:m],
            _ulps(sample_stock(x[:m]), reference[:m]),
        )
        for m in widths
    ]

    def accurate(route):
        return all(
            _accurate(record_project(sample, packed_sample, n_sample, bits, route, group_size=group_size), expect, base)
            for sample, expect, base in checks
        )

    def shared(route):
        return len(route) == 5 and route[1] in ("contiguous", "buffered") and route[2] == "spread"

    def interleaved(route):
        return len(route) == 5 and route[1] == "interleave"

    # The first accurate reader in `_routes` order.
    routes = tuple(_routes(groups, bits, widths[-1], group_size))
    if grouped:
        # Readers that can share a launch across several projections come first.
        routes = (*filter(shared, routes), *(route for route in routes if not shared(route)))
    elif deep:
        # On inputs deeper than the outputs are wide, interleaved readers keep more of the GPU busy.
        routes = (*filter(interleaved, routes), *(route for route in routes if not interleaved(route)))
    strict = tuple((*route[:3], "strict", route[4]) for route in routes if len(route) == 5 and route[3])
    return next((route for route in (*routes, *strict) if accurate(route)), None)


def _refuse(label, reason):
    _logger.debug("Affine calibration %s refused %s", label, reason)


@cache
def _build():
    files = ("inference", "matmul", "nax", "repack")
    sources = hashlib.sha256()
    for name in files:
        sources.update(Path(__file__).with_name(name + ".py").read_bytes())
    device = mx.device_info(mx.gpu)
    return nax._probe_build(), device.get("device_name"), device.get("architecture"), sources.hexdigest()


def _route_config():
    switches = tuple(sorted((key, value) for key, value in os.environ.items()
                            if key.startswith("UNSLOTH_MLX_") and key != "UNSLOTH_MLX_FAST_VERIFY_LOW_ROWS"))
    return (inference._LANE_LOW_ROWS, matmul.LANE_QMM_MAX_ROWS, VERIFY_BANDS,
            _VERIFY_MEAN_FACTOR, _FEW_ROWS_PROBE_KEY,
            matmul.LANE_QMM_PROBE_KEY, matmul._LANE_SIMD_ROWS, matmul._LANE_TENSOR_ROWS,
            tuple(matmul._LANE_TENSOR_SHORT_ROWS), matmul.QMV_ROWS_MAX, matmul.QMV_ROWS_STAGED_MAX,
            matmul._SHORTLIST_K, inference._HEAD_SCAN_BLOCK, inference._HEAD_SCAN_BASE, switches)


def cached(key, calibrate, decode=lambda value: value):
    key = (_route_config(), key)
    if key not in _READY:
        digest = hashlib.sha256(json.dumps((*_build(), key), default=str).encode()).hexdigest()
        path = _CACHE_PATH / digest
        try:
            value = decode(json.loads(path.read_text()))
        except (OSError, ValueError, TypeError):
            value = calibrate()
            _store(path, value)
        _READY[key] = value
    return _READY[key]


def _store(path, value):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            json.dump(value, out)
        temporary.replace(path)
    except OSError:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _decode_profile(value):
    if value is None:
        return None

    def freeze(field):
        return tuple(map(freeze, field)) if isinstance(field, list) else field

    return RepackProfile(*map(freeze, value))


# Ordered from the fastest measured reader to the slowest.
_ONE_ROW_ORDER = (("row_qmv_inline",), 2, 4, 1, 8, _SMALL_ROWS, ("row_qmv_prepared",))


def _one_row(x, reference, sample, packed_sample, n, bits, group_size=64):
    expected = _stock_one(x, sample, bits, group_size)
    stock_error = _ulps(expected, reference)
    n_sample = sample[0].shape[0]
    for route in _ONE_ROW_ORDER:
        if (route == _SMALL_ROWS and not qmv_fast_supported(x.shape[1], bits)
                or route in _EXACT_KINDS and not matmul.qmv_rows_supported(n, x.shape[1], group_size, bits, "affine")):
            continue
        output = _project_one(x, packed_sample, n_sample, bits, route, group_size)
        error = _ulps(output, reference)
        if _same_bits(output, expected) and error.max() <= stock_error.max() and error.mean() <= stock_error.mean():
            return route
    _refuse((bits, n, x.shape[1], x.dtype), "W1 accuracy")
    return None


def _wide_split(x, sample_stock, checked, reference, n_sample, bits, profile, group_size=64):
    rows = len(x)
    candidates = (min(16, rows - 2), rows // 2) if profile.wide == _FEW_ROWS else (0, min(16, rows - 2), rows // 2)
    base = _ulps(sample_stock(x), reference)
    return next((split for split in dict.fromkeys(candidates)
                 if _accurate(_wide_rows(x, checked, n_sample, bits, profile, split, group_size), reference, base)),
                None)


def _profile_few_widths(profile, rows):
    exact_cut = len(profile.exact) + 2
    out = set()
    for m in range(exact_cut, rows + 1):
        if m <= _FEW_ROWS_MAX:
            if profile.route(m) == _FEW_ROWS:
                out.add(m)
        else:
            split = profile.extra[m - 17] if profile.extra else min(16, m - 2)
            if split and profile.route(split) == _FEW_ROWS and profile.route(m - split) == _FEW_ROWS:
                out.add(m)
    return out


def _exact_route(x, sample_stock, checked, n_sample, n, bits, group_size=64):
    expected = sample_stock(x)
    # Prepared inputs first, so records of one launch kind share them.
    return next((route for route in (*_EXACT_KINDS, _ROW_QMV)
                 if (route == _ROW_QMV or record_exact_rows_route(n, x.shape[1], bits, route, len(x), group_size))
                 and _same_bits(record_project(x, checked, n_sample, bits, route, group_size=group_size), expected)), None)


def _calibrate(source, record, n, groups, bits, *, grouped=False, verifier=None, group_size=64):
    with _stock_baselines(source, bits, verifier) as (stock, sample_stock):
        if stock is not None:
            return _calibrate_routes(source, record, n, groups, bits, grouped, sample_stock, group_size, verifier=verifier)


def _stock_prefix_cache(sample_stock, x, source, n, k, bits, group_size):
    """Cache prefix outputs of `sample_stock(x[:m])` across widths sharing a verified lane_qmm runtime key."""
    dtype = x.dtype
    supported = matmul.lane_qmm_supported(n, k, group_size, bits, "affine")
    plans = {}
    by_m = {}
    by_key = {}
    row_cache = {"x": x, "source": source, "group_size": group_size, "bits": bits, "rows": {}}

    def plan_for(fast_verify):
        plan = plans.get(fast_verify)
        if plan is None:
            key_by_m, max_by_key = {}, {}
            if supported:
                for m in range(2, len(x) + 1):
                    if not inference._lane_exact_width(m):
                        rkey = inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, m, n, k, group_size, bits, dtype, False)
                        key_by_m[m] = rkey
                        max_by_key[rkey] = m
            plan = key_by_m, max_by_key
            plans[fast_verify] = plan
        return plan

    def call_stock(m):
        token = inference._NATIVE_ROW_CACHE.set(row_cache)
        try:
            return sample_stock(x[:m])
        finally:
            inference._NATIVE_ROW_CACHE.reset(token)

    def at(m):
        fast_verify = bool(matmul.fast_lane_verify.get())
        mkey = (fast_verify, m)
        if mkey in by_m:
            return by_m[mkey]
        key_by_m, max_by_key = plan_for(fast_verify)
        rkey = key_by_m.get(m)
        if rkey is not None and max_by_key[rkey] > m:
            if rkey not in by_key:
                top = max_by_key[rkey]
                full_out = call_stock(top)
                verdicts = inference._packing_cache(inference._NAX_QMM_VERIFIED)
                if verdicts.get(rkey) is True:
                    by_key[rkey] = full_out
                    by_m[(fast_verify, top)] = full_out
                else:
                    by_key[rkey] = None
            cached_out = by_key[rkey]
            if cached_out is not None:
                out = cached_out[:m]
                by_m[mkey] = out
                return out
        out = call_stock(m)
        by_m[mkey] = out
        return out

    return at


def _calibrate_routes(source, record, n, groups, bits, grouped, sample_stock, group_size=64, *, verifier=None):
    sample = _sample(source)
    packed_sample = record if sample is source else record_pack(sample, bits, group_size=group_size)
    n_sample = sample[0].shape[0]
    k = groups * group_size
    x = _inputs(k, sample[1].dtype)
    reference = _fp64(x, sample, bits)
    stock_at = _stock_prefix_cache(sample_stock, x, source, n, k, bits, group_size)

    def sample_stock(v):
        return stock_at(len(v))

    label = (bits, n, groups * group_size, x.dtype)
    use_few = (few_rows_supported(8, bits, group_size, n, k) and _few_rows_ready()
               and _few_rows_matches_stock(source, record, bits, group_size, x))
    token = matmul.fast_lane_verify.set(True)
    try:
        cutoff = max((m for m in range(2, len(x) + 1) if inference._lane_exact_width(m)), default=1)
        widths = ((2, 2), (3, 4), (5, 8), (9, 16))
        routes = {m: _exact_route(x[:m], sample_stock, packed_sample, n_sample, n, bits, group_size)
                  for m in range(2, cutoff + 1)}
        for band in widths:
            if band[-1] > cutoff:
                if use_few and few_rows_supported(band[0], bits, group_size, n, k):
                    routes[band[-1]] = _FEW_ROWS
                    continue
                approximate = tuple(range(max(cutoff + 1, band[0]), band[-1] + 1))
                routes[band[-1]] = _choose_route(x, reference, sample_stock, packed_sample, bits, approximate, grouped,
                                                 group_size, deep=groups * group_size >= n)
        if any(route is None for route in routes.values()):
            _refuse(label, "accuracy")
            return None
        profile = RepackProfile(*(routes[band[-1]] for band in widths), exact=tuple(routes[m] for m in range(2, cutoff + 1)))
        if profile.short == _FEW_ROWS and profile.wide == _FEW_ROWS:
            extra = {m: m // 2 for m in range(max(17, cutoff + 1), len(x) + 1)}
        else:
            extra = {m: _wide_split(x[:m], sample_stock, packed_sample, reference[:m], n_sample, bits, profile, group_size)
                     for m in range(max(17, cutoff + 1), len(x) + 1)}
        if None in extra.values():
            _refuse(label, "accuracy")
            return None
    finally:
        matmul.fast_lane_verify.reset(token)
    one = _one_row(x[:1], reference[:1], sample, packed_sample, n, bits, group_size)
    if one is None:
        return None
    profile = profile._replace(one=one, extra=tuple(extra.get(m, 0) for m in range(17, len(x) + 1)))
    session = _REPACK_SESSION.get()
    if session is not None:
        session.record_exact.add((group_size, bits, n, groups, x.dtype, profile.one, profile.exact, verifier))
    half = _half_candidate(source, profile, bits, group_size)
    if half is not None:
        token = matmul.fast_lane_verify.set(True)
        try:
            widths = _half_widths(profile, half, len(x))
            accurate, _ = _check_profiles(x, packed_sample, bits, group_size, stock_at, reference, half, widths)
            if accurate:
                return half
        finally:
            matmul.fast_lane_verify.reset(token)
    return profile


def _convert(source, bits, group_size=64):
    record = record_pack(source, bits, group_size=group_size)
    mx.eval(record)
    return record


def _record_bucket_key(m, route, bits):
    if m <= 16 and isinstance(route, tuple) and len(route) == 5:
        mr = 8 if m <= 8 else 16
        full = m == mr and (m == 8 or bits <= 3 or route[1] == "interleave")
        return (route, mr, full)
    return ("direct", m)


def _record_prefix_outputs(widths, x, record, n_sample, bits, routes, group_size):
    groups = {}
    for m in widths:
        groups.setdefault(_record_bucket_key(m, routes.route(m), bits), []).append(m)
    by_m, unique = {}, []
    for ms in groups.values():
        hi = max(ms)
        out = record_project_rows(x[:hi], record, n_sample, bits, routes, group_size=group_size).astype(mx.float32)
        unique.append(out)
        for m in ms:
            by_m[m] = out
    return by_m, unique


def _check_profiles(x, record, bits, group_size, stock_at, reference, profile, widths, half=None):
    widths = tuple(widths)
    exact_cut = len(profile.exact) + 2
    exact_widths = [m for m in widths if m < exact_cut]
    approx_widths = [m for m in widths if m >= exact_cut]
    half_set = set(_half_widths(profile, half, len(x))) if half is not None else set()
    half_approx = [m for m in approx_widths if m in half_set]
    exact, pending = [], []

    for m in exact_widths:
        expected = stock_at(m)
        output = record_project_rows(x[:m], record, reference.shape[1], bits, profile, group_size=group_size)
        equal = mx.array_equal(output.view(mx.uint16), expected.view(mx.uint16))
        exact.append(equal)
        pending.append(equal)

    stock_raw = {m: stock_at(m) for m in approx_widths}
    stock_f32 = {m: stock_raw[m].astype(mx.float32) for m in approx_widths}
    pending.extend(stock_f32.values())
    prof_by_m, prof_u = _record_prefix_outputs(approx_widths, x, record, reference.shape[1], bits, profile, group_size)
    pending.extend(prof_u)
    half_by_m, half_u = (
        _record_prefix_outputs(half_approx, x, record, reference.shape[1], bits, half, group_size)
        if half_approx else ({}, [])
    )
    pending.extend(half_u)

    if pending:
        mx.eval(*pending)
    if not all(equal.item() for equal in exact):
        return False, False
    return _record_approx_accurate(approx_widths, stock_f32, prof_by_m, half_by_m, reference, x.dtype, half is not None)


def _record_approx_accurate(approx_widths, stock_f32, prof_by_m, half_by_m, reference, dtype, check_half):
    spacing, denom = _accurate_ref_bounds(reference, dtype)
    np_cache = {}
    def to_np(arr):
        key = id(arr)
        val = np_cache.get(key)
        if val is None:
            val = np.asarray(arr)
            np_cache[key] = val
        return val

    half_ok = bool(check_half)
    for m in approx_widths:
        target = reference[:m]
        sp, dn = spacing[:m], denom[:m]
        stock_mean = (np.abs(to_np(stock_f32[m]) - target) / sp).mean()
        abs_out = np.abs(to_np(prof_by_m[m])[:m] - target)
        if not _verify_error_within((abs_out / dn).max(), (abs_out / sp).mean(), stock_mean):
            return False, False
        if half_ok and m in half_by_m:
            abs_h = np.abs(to_np(half_by_m[m])[:m] - target)
            half_ok = _verify_error_within((abs_h / dn).max(), (abs_h / sp).mean(), stock_mean)
    return True, half_ok


def _sample_stock_equivalent(sample, n, k, group_size, bits, dtype, verifier, widths):
    if n <= 128:
        return True
    if (n % 32 or not widths or not matmul.lane_qmm_supported(n, k, group_size, bits, "affine")
            or not matmul.lane_qmm_supported(128, k, group_size, bits, "affine")):
        return False
    verdicts = inference._packing_cache(inference._NAX_QMM_VERIFIED)
    token = matmul.fast_lane_verify.set(True)
    try:
        unprimed = []
        for m in widths:
            if (matmul.lane_qmm_geometry(m, n, k, group_size, bits=bits, dtype=dtype, packed=False)
                    != matmul.lane_qmm_geometry(m, 128, k, group_size, bits=bits, dtype=dtype, packed=False)):
                return False
            if verdicts.get(inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, m, n, k, group_size, bits, dtype, False)) is not True:
                return False
            rkey_s = inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, m, 128, k, group_size, bits, dtype, False)
            v_samp = verdicts.get(rkey_s)
            if v_samp is False:
                return False
            if v_samp is None:
                unprimed.append((m, rkey_s))
        if unprimed:
            x = _inputs(k, dtype)
            with _stock_baselines(sample, bits, verifier) as (_, sample_stock):
                if sample_stock is None:
                    return False
                for m, rkey_s in unprimed:
                    if verdicts.get(rkey_s) is None:
                        sample_stock(x[:m])
            for _, rkey_s in unprimed:
                if verdicts.get(rkey_s) is not True:
                    return False
        return True
    finally:
        matmul.fast_lane_verify.reset(token)


def _validate_profile(source, record, profile, bits, verifier, group_size):
    sample = _sample(source)
    checked = record if sample is source else record_pack(sample, bits, group_size=group_size)
    n, groups = source[1].shape
    dtype = source[1].dtype
    k = groups * group_size
    x = _inputs(k, dtype)
    reference = _fp64(x, sample, bits)
    half = _half_candidate(source, profile, bits, group_size)
    session = _REPACK_SESSION.get()
    ekey = (group_size, bits, n, groups, dtype, profile.one, profile.exact, verifier)
    exact_ok = session is not None and ekey in session.record_exact
    approx_widths = range(len(profile.exact) + 2, len(x) + 1)
    few_widths = _profile_few_widths(profile, len(x))
    if few_widths and not (few_rows_supported(8, bits, group_size, n, k) and _few_rows_ready()
                           and _few_rows_matches_stock(source, record, bits, group_size, x)):
        return None
    lane_approx = [m for m in approx_widths if m not in few_widths]
    if exact_ok and not lane_approx:
        return profile
    widths = lane_approx if exact_ok else [*range(1, len(profile.exact) + 2), *lane_approx]
    use_sample = exact_ok and _sample_stock_equivalent(sample, n, k, group_size, bits, dtype, verifier, lane_approx)
    baseline_src = sample if use_sample else source
    baseline_n = baseline_src[1].shape[0]
    token = matmul.fast_lane_verify.set(True)
    try:
        with _stock_baselines(baseline_src, bits, verifier) as (_, stock):
            if stock is not None:
                stock_at = _stock_prefix_cache(stock, x, baseline_src, baseline_n, k, bits, group_size)
                accurate, half_ok = _check_profiles(x, checked, bits, group_size, stock_at,
                                                    reference, profile, widths, half)
                if accurate:
                    if session is not None:
                        session.record_exact.add(ekey)
                    return half if half_ok else profile
    finally:
        matmul.fast_lane_verify.reset(token)


def _half_route(route):
    if (len(route) == 5 and route[1] in ("contiguous", "interleave")
            and route[2] == "spread" and route[3]):
        return (*route[:2], "half", *route[3:])
    return route


def _half_candidate(source, profile, bits, group_size):
    # With 32 codes the coefficient setup and accumulate loop run twice as often as with 64.
    if group_size < 64:
        return None
    candidate = profile._replace(short=_half_route(profile.short), wide=_half_route(profile.wide))
    if candidate != profile and half_codebooks_exact(source[1], source[2], bits):
        return candidate


def _half_widths(profile, half, rows):
    def changes(m):
        if m <= 16:
            return profile.route(m) != half.route(m)
        split = profile.extra[m - 17] if profile.extra else min(16, m - 2)
        return changes(split) or changes(m - split) if split else profile.wide != half.wide

    return tuple(m for m in range(max(5, len(profile.exact) + 2), rows + 1) if changes(m))


def _folded_profile(profile):
    def folded(route):
        return (*route[:2], "spread", *route[3:]) if route[2:3] == ("half",) else route

    return profile._replace(short=folded(profile.short), wide=folded(profile.wide))


def prepare_record(source, bits, *, grouped=False, verifier=None, group_size=64):
    n, groups = source[1].shape
    key = group_size, bits, n, groups, source[1].dtype, grouped, getattr(verifier, "__name__", None)
    record = selected = None

    def calibrate():
        nonlocal record, selected
        record = _convert(source, bits, group_size)
        selected = _calibrate(source, record, n, groups, bits, grouped=grouped, verifier=verifier, group_size=group_size)
        if selected is not None:
            return _folded_profile(selected)

    profile = cached(key, calibrate, _decode_profile)
    if profile is not None:
        if record is None:
            record = _convert(source, bits, group_size)
            selected = _validate_profile(source, record, profile, bits, verifier, group_size)
            if selected is None:
                # The shared profile is checked on these weights; another reader may still be accurate on them.
                selected = _calibrate(source, record, n, groups, bits, grouped=grouped, verifier=verifier,
                                      group_size=group_size)
        if selected is not None:
            return record, selected

def _exclusive(source):
    getrefcount = getattr(sys, "getrefcount", None)
    gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if getrefcount is None or (gil_enabled is not None and not gil_enabled()):
        return False
    return all(getrefcount(source[i]) == 3 for i in range(len(source)))


_SIMD_PROFILE = "simdgroup"


class _RecordSnapshot(NamedTuple):
    weight: mx.array
    shape: tuple
    bits: int
    profile: RepackProfile | str
    bias: mx.array | None = None
    group_size: int = 64
    exact_rows: bool = True

    @property
    def simd(self):
        return self.profile == _SIMD_PROFILE

    def accepts(self, k, dtype):
        return self.shape[1:] == (k, dtype)

    def project(self, x, *, verify=False, prepared=None):
        n, k, dtype = self.shape
        if self.simd:
            m = x.size // k
            if inference._lane_chunked(x) and self.accepts(x.shape[-1], x.dtype):
                flat = x.reshape(m, k)
                step = matmul.LANE_QMM_MAX_ROWS
                return mx.concatenate([self.project(flat[i:i + step]) for i in range(0, m, step)]).reshape(*x.shape[:-1], n)
            if x.shape[-1] != k:
                raise ValueError(f"expected {k} input features, got {x.shape[-1]}")
            if not m:
                return mx.zeros((*x.shape[:-1], n), mx.result_type(dtype, x.dtype))
            flat = mx.stop_gradient(x).reshape(m, k)
            if m <= matmul.LANE_QMM_MAX_ROWS or x.dtype != dtype:
                if prepared is not None:
                    prepared = tuple(map(mx.stop_gradient, prepared))
                sums = None
                if (not self.exact_rows and self.bias is None and self.group_size == 64 and self.bits == 4
                        and x.dtype == mx.bfloat16 and (draft := getattr(inference._LANE_STATE, "draft_mlp_sums", None)) is not None
                        and x is draft[0]):
                    if draft[1] is None:
                        draft[1] = matmul._lane_sums_launch(m, k, 64, x.dtype, paired=True)(inputs=[flat])[0]
                    sums = draft[1]
                out, = matmul.simd_record_products(
                    flat, [self.weight], self.bits, prepared, group_size=self.group_size,
                    exact_rows=self.exact_rows, input_sums=sums,
                )
            else:
                out = inference._maybe_submit_prefill(
                    matmul.simd_record_prefill(flat, self.weight, self.bits, self.group_size), self.weight.nbytes)
            y = repacked_input_derivative(self.group_size, bits=self.bits, simd=True)(x, out.reshape(*x.shape[:-1], n), self.weight)
            return y if self.bias is None else y + self.bias
        if not x.size or not self.accepts(x.shape[-1], x.dtype):
            source = record_unpack(self.weight, n, k, dtype, self.bits, group_size=self.group_size)
            y = mx.quantized_matmul(x, *source, transpose=True, group_size=self.group_size, bits=self.bits)
            return y if self.bias is None else y + self.bias
        flat = mx.stop_gradient(x).reshape(-1, k)
        if prepared is not None:
            prepared = mx.stop_gradient(prepared)
        operands = self.weight, n, self.bits, self.profile
        most = matmul.LANE_QMM_MAX_ROWS
        if verify and len(flat) > most and inference._lane_chunked(x):
            out = mx.concatenate([
                record_project_rows(flat[i:i + most], *operands, group_size=self.group_size) for i in range(0, len(flat), most)
            ])
        else:
            out = record_project_rows(flat, *operands, verify=verify, prepared=prepared, group_size=self.group_size)
        y = repacked_input_derivative(self.group_size, bits=self.bits)(
            x, out.reshape(*x.shape[:-1], n), self.weight.reshape(n, -1)
        )
        return y if self.bias is None else y + self.bias


def simd_record(module):
    return isinstance(module, RepackedRecordLinear) and vars(module).get("_repack_profile") == _SIMD_PROFILE


def read_record(module):
    if not _live or not isinstance(module, RepackedRecordLinear):
        return None
    with publication_lock:
        if isinstance(module, RepackedRecordLinear):
            return _RecordSnapshot(dict.__getitem__(module, module._repacked_key), (*module.logical_shape, module.dtype),
                           module.bits, module._repack_profile, dict.get(module, "bias"), module.group_size,
                           not vars(module).get("_unsloth_repacked_draft", False))
    return None


class RepackedRecordLinear(RepackedLinear):

    def __call__(self, x):
        snapshot = read_record(self)
        if snapshot is None:
            return self(x)
        if (observer := _RECORD_INPUT_OBSERVER.get()) is not None and type(x) is mx.array and x.ndim:
            observer((self,), x)
        if _scoped_singletons(self, x):
            return mx.concatenate([snapshot.project(x[i:i + 1]) for i in range(x.shape[0])], axis=0)
        if snapshot.simd and x.ndim >= 2 and x.shape[-2] >= inference._DENSE_QMM_MIN_ROWS and snapshot.accepts(x.shape[-1], x.dtype):
            with read_repacked(self) as owner:
                if owner is not None and (out := inference._dense_prefill_in_scope(owner, x)) is not None:
                    return out if snapshot.bias is None else out + snapshot.bias
        if not snapshot.simd and x.ndim >= 2 and x.shape[-1] == snapshot.shape[1]:
            rows = x.size // x.shape[-1]
            if (vars(self).get("_unsloth_repacked_nax_call") and x.size >= self._unsloth_nax_qmm_floor
                    or rows > matmul.LANE_QMM_MAX_ROWS and not inference._lane_chunked(x)):
                with read_repacked(self) as owner:
                    return self(x) if owner is None else owner._prefill(x)
        return snapshot.project(x, verify=not getattr(inference._LANE_STATE, "native", False))

    def _native(self, x):
        snapshot = read_record(self)
        if snapshot is None or x.ndim >= 2 and self._direct(x) and (
                prefill_ready(self, x) or repacked_qmm_ready(self, x)):
            return super()._native(x)
        return snapshot.project(x, verify=False)

    def __copy__(self, memo=None):
        with publication_lock:
            clone = super().__copy__(memo)
        clone._to_stock()
        return clone


_REPACK_BATCH_BYTES = 256 << 20


def _plan_batched_member(projection, owners, session, *, grouped, verifier):
    operand = _stock_operand(projection)
    if operand is None or projection.training or projection.trainable_parameters():
        return None
    source, n, groups, dtype, layout = operand
    is_tile = layout == "tile"
    gs, bits = projection.group_size, projection.bits
    k = groups * gs
    if (any(owners[id(value)] != 1 for value in source)
            or not _exclusive(source) or inference.ane.prepared_source(projection)
            or not grouped and not _worth_alone(bits, n, k, False, is_tile, gs)):
        return None
    if is_tile:
        bias_sig = _bias_signature(projection)
        ckey = (_route_config(), (gs, bits, n, groups, dtype, "bias" in projection, False, getattr(verifier, "__name__", None)))
        skey = (RepackedLinear, n, k, gs, bits, projection.mode, dtype, bias_sig, False, None)
        if ckey not in _READY or skey not in session.stock:
            return None
        small_rows = _READY[ckey]
        if small_rows is None or not session.stock[skey]:
            return None
        ekey = (gs, bits, n, groups, dtype, small_rows, verifier)
        if ekey not in session.tile_exact:
            return None
        route_info = small_rows
    else:
        ckey = (_route_config(), (gs, bits, n, groups, dtype, grouped, getattr(verifier, "__name__", None)))
        if ckey not in _READY or _READY[ckey] is None:
            return None
        profile = _decode_profile(_READY[ckey])
        ekey = (gs, bits, n, groups, dtype, profile.one, profile.exact, verifier)
        if ekey not in session.record_exact:
            return None
        pkey = (n, k, dtype, bits, gs)
        if pkey not in _verified or _checked_until.get(pkey, 1) < _PREFILL_SAMPLE_ROWS:
            if _probe_available() and _vector_limit(n, k) is not None and _stock_split_budget() is not None:
                return None
        route_info = profile
    return projection, source, n, groups, dtype, is_tile, gs, bits, route_info, verifier


def _plan_batched_group(members, owners, session, verifier):
    planned = []
    for p in members:
        entry = _plan_batched_member(p, owners, session, grouped = True, verifier = verifier)
        if entry is None:
            return None
        planned.append(entry)
    return planned


def _install_group(prepared, *, marker="_unsloth_repacked_target"):
    accepted = False
    try:
        accepted = all(_install_one(p, source, record, marker=marker) for p, source, record in prepared)
    finally:
        if not accepted:
            error = None
            for projection, _, _ in reversed(prepared):
                try:
                    if isinstance(projection, RepackedAffineProjection):
                        projection._to_stock()
                except BaseException as exc:
                    error = exc
            if error is not None:
                raise RuntimeError("Could not roll back the repacked projection group") from error


def _prepare_batch_unit(grouped, items):
    prepared = []
    for projection, source, n, groups, dtype, is_tile, gs, bits, route_info, tile, int8_exprs, check_data in items:
        x = check_data[0]
        sample_w, sample_s32, sample_b32 = check_data[1]
        reference = (_fp64(x, (source[0] if sample_w is None else sample_w, sample_s32, sample_b32), bits)
                     if is_tile or check_data[2] else None)
        if is_tile:
            f32_buckets, stock_f32, few_exprs = check_data[2], check_data[3], check_data[4]
            if stock_f32 is None or not _accurate_bucket_widths(
                    [(ms, np.asarray(arr)) for ms, arr in f32_buckets], stock_f32, reference, dtype):
                return None
            record = RepackedLinear(tile, dtype, projection.get("bias"), group_size = gs, bits = bits, _evaluated = True)
            if route_info:
                record._repack_small_rows = route_info
            if few_exprs is not None and all(e.item() for e in few_exprs):
                record._repack_few_rows = True
        else:
            approx_widths, stock_f32, prof_by_m, half_profile, half_expr, half_by_m, verifier, few_widths, few_exprs = check_data[2:]
            selected = None
            few_ok = (not few_widths) or (few_exprs is not None and all(e.item() for e in few_exprs))
            if few_ok and not approx_widths:
                selected = route_info
            elif few_ok and stock_f32 is not None:
                check_half = half_profile is not None and half_expr is not None and half_expr.item()
                accurate, half_ok = _record_approx_accurate(
                    approx_widths, stock_f32, prof_by_m, half_by_m, reference, dtype, check_half)
                if accurate:
                    selected = half_profile if half_ok else route_info
            if selected is None:
                selected = _calibrate(source, tile, n, groups, bits, grouped = grouped, verifier = verifier, group_size = gs)
            if selected is None:
                return None
            record = RepackedRecordLinear(tile, dtype, projection.get("bias"), group_size = gs, bits = bits, _evaluated = True)
            vars(record)["_repack_profile"] = selected
        if int8_exprs is not None:
            eq_expr, agree_expr, bounded_expr = int8_exprs
            if eq_expr.item() and agree_expr.item():
                vars(record)["_unsloth_repacked_int8_ready"] = (
                    ref(record.repacked), False if bounded_expr is None else bool(bounded_expr.item())
                )
            else:
                mx.synchronize()
                vars(record)["_unsloth_repacked_int8_ready"] = None
        else:
            vars(record)["_unsloth_repacked_int8_ready"] = None
        prepared.append((projection, source, record))
    return prepared


class _RepackBatch:
    __slots__ = ("units", "arrays", "nbytes")

    def __init__(self):
        self.units = []
        self.arrays = []
        self.nbytes = 0

    def _build_item(self, entry, session):
        projection, source, n, groups, dtype, is_tile, gs, bits, route_info, verifier = entry
        k = groups * gs
        x = _inputs(k, dtype)
        sample = _sample(source)
        sample_w = None if sample is source else sample[0]
        sample_s32, sample_b32 = sample[1].astype(mx.float32), sample[2].astype(mx.float32)
        sample_f32 = (sample_w, sample_s32, sample_b32)
        if sample_w is not None:
            self.arrays.append(sample_w)
        self.arrays.extend((sample_s32, sample_b32))
        if is_tile:
            tile = _tile_view(matmul.lane_pack(*source, gs, bits = bits), dtype, dtype, gs, bits)
            self.arrays.append(tile)
            self.nbytes += tile.nbytes
            sample_tile = tile if sample is source else _tile_view(matmul.lane_pack(*sample, gs, bits = bits), dtype, dtype, gs, bits)
            approx_widths = [m for m in range(1, len(x) + 1) if m > 1 and not inference._lane_exact_width(m)]
            baseline_src = sample if _sample_stock_equivalent(sample, n, k, gs, bits, dtype, verifier, approx_widths) else source
            baseline_n = baseline_src[1].shape[0]
            stub = SimpleNamespace(logical_shape = (sample[1].shape[0], k), group_size = gs, bits = bits, dtype = dtype,
                                   repacked = sample_tile, _small_row_product = lambda v, r, _t=sample_tile, _b=bits, _g=gs: _repacked_small_rows(r, _b, _g)(v, _t))
            token = matmul.fast_lane_verify.set(True)
            try:
                with _stock_baselines(baseline_src, bits, verifier) as (_, sample_stock):
                    if sample_stock is None:
                        f32_buckets, stock_f32 = None, None
                    else:
                        stock_at = _stock_prefix_cache(sample_stock, x, baseline_src, baseline_n, k, bits, gs)
                        stock_f32 = {m: stock_at(m).astype(mx.float32) for m in approx_widths}
                        self.arrays.extend(stock_f32.values())
                        raw_buckets = _tile_packed_buckets(approx_widths, x, stub, route_info)
                        f32_buckets = [(ms, full.astype(mx.float32)) for ms, full in raw_buckets]
                        self.arrays.extend(arr for _, arr in f32_buckets)
            finally:
                matmul.fast_lane_verify.reset(token)
            few_exprs = (_few_rows_check_exprs(source, tile, bits, gs, x)
                         if few_rows_supported(8, bits, gs, n, k) and _few_rows_ready() else None)
            if few_exprs is not None:
                self.arrays.extend(few_exprs)
            check_data = (x, sample_f32, f32_buckets, stock_f32, few_exprs)
        else:
            tile = record_pack(source, bits, group_size = gs)
            self.arrays.append(tile)
            self.nbytes += tile.nbytes
            profile = route_info
            approx_widths = list(range(len(profile.exact) + 2, len(x) + 1))
            few_widths = _profile_few_widths(profile, len(x))
            few_exprs = (_few_rows_check_exprs(source, tile, bits, gs, x)
                         if few_widths and few_rows_supported(8, bits, gs, n, k) and _few_rows_ready() else None)
            if few_exprs is not None:
                self.arrays.extend(few_exprs)
            lane_widths = [m for m in approx_widths if m not in few_widths]
            if not lane_widths:
                check_data = (x, sample_f32, lane_widths, None, None, None, None, None, verifier, few_widths, few_exprs)
            else:
                checked = tile if sample is source else record_pack(sample, bits, group_size = gs)
                n_sample = sample[1].shape[0]
                half_profile = (profile._replace(short = _half_route(profile.short), wide = _half_route(profile.wide))
                                if gs >= 64 else profile)
                has_half = half_profile != profile
                half_expr = _half_codebooks_expr(source[1], source[2], bits) if has_half else None
                if half_expr is not None:
                    self.arrays.append(half_expr)
                baseline_src = sample if _sample_stock_equivalent(sample, n, k, gs, bits, dtype, verifier, lane_widths) else source
                baseline_n = baseline_src[1].shape[0]
                token = matmul.fast_lane_verify.set(True)
                try:
                    with _stock_baselines(baseline_src, bits, verifier) as (_, sample_stock):
                        if sample_stock is None:
                            stock_f32, prof_by_m, half_by_m = None, None, None
                        else:
                            stock_at = _stock_prefix_cache(sample_stock, x, baseline_src, baseline_n, k, bits, gs)
                            stock_f32 = {m: stock_at(m).astype(mx.float32) for m in lane_widths}
                            self.arrays.extend(stock_f32.values())
                            prof_by_m, prof_u = _record_prefix_outputs(lane_widths, x, checked, n_sample, bits, profile, gs)
                            self.arrays.extend(prof_u)
                            half_approx = [m for m in lane_widths if m in _half_widths(profile, half_profile, len(x))] if has_half else []
                            half_by_m, half_u = (
                                _record_prefix_outputs(half_approx, x, checked, n_sample, bits, half_profile, gs)
                                if half_approx else ({}, [])
                            )
                            self.arrays.extend(half_u)
                finally:
                    matmul.fast_lane_verify.reset(token)
                check_data = (x, sample_f32, lane_widths, stock_f32, prof_by_m, half_profile if has_half else None, half_expr, half_by_m, verifier, few_widths, few_exprs)
        try:
            int8_exprs = _int8_check_exprs(tile, source, n, k, gs, bits, dtype, projection.mode, session)
        except (RuntimeError, ValueError) as error:
            matmul._unless_failed_buffer(error)
            int8_exprs = None
        if int8_exprs is not None:
            self.arrays.extend(e for e in int8_exprs if e is not None)
        return (projection, source, n, groups, dtype, is_tile, gs, bits, route_info, tile, int8_exprs, check_data)

    def enqueue(self, planned, *, grouped, session):
        self.units.append((grouped, [self._build_item(entry, session) for entry in planned]))
        if self.nbytes >= _REPACK_BATCH_BYTES:
            self.flush()

    def flush(self):
        if not self.units:
            return
        mx.eval(*self.arrays)
        units = self.units
        self.units, self.arrays, self.nbytes = [], [], 0
        while units:
            grouped, items = units.pop(0)
            prepared = _prepare_batch_unit(grouped, items)
            items = None
            if prepared is None:
                continue
            if not grouped:
                _install_one(*prepared[0])
            else:
                _install_group(prepared)


def repack_target(model):
    with conversion_lock:
        state = inference._fast_verify_state(model)
        if state.get("_unsloth_repack_done") or not _target_repackable(model):
            return
        state["_unsloth_repack_done"] = True
        inference.invalidate_inference_scopes(model)
        inference._release_kept_moe_plans(model)   # their references would fail every projection's ownership check
        _, verifier, languages, covered = inference._lane_coverage(model, None)
        simd = not nax.nax_available()
        # Records match decode only up to 4 rows; batch-invariant forwards need stock fields.
        if simd and (inference._LANE_LOW_ROWS > 4 or any(callable(getattr(lm, "_batch_invariant_decode", None)) for lm in languages)):
            return
        bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
        # Calibration runs the lane kernels in this process; verify wrappers install lazily on the first _install_one (a rolled-back group leaves them installed).
        if (not covered or bindings is None or not nax.kernel_probe_passed(
                matmul.LANE_QMM_PROBE_KEY, matmul.__name__, "probe_lane_qmm", matmul.lane_qmm_available)
                or not verify_compatible()):
            return
        owners = Counter(id(value) for _, value in tree_flatten(model.parameters()))
        # Qwen4-Exp's fused hyperconnection read takes its down projection in the stock layout.
        fused = {id(m.get("input_mix_weight_down")) for language in languages for m in language.modules()}
        eligible = {id(projection) for projection in covered} - fused
        served = served_widths.set(_served_widths(model))
        try:
            with _optional_repack():
                session = _REPACK_SESSION.get()
                batch = _RepackBatch()
                seen = set()
                for language in languages:
                    head = getattr(language, "lm_head", None)
                    for calls in (() if simd else _publication_groups(language, verifier, eligible)):
                        projections = {id(p): p for call in calls for p in call if id(p) in eligible}
                        if not seen.intersection(projections):
                            group = tuple(projections.values())
                            members = [p for p in group if _stock_operand(p) is not None]
                            if (members and not any(isinstance(p, RepackedAffineProjection) for p in group)
                                    and not any(p is head for p in members) and _group_worth(calls, eligible)):
                                planned = _plan_batched_group(members, owners, session, verifier)
                                if planned is not None:
                                    batch.enqueue(planned, grouped = True, session = session)
                                    del planned
                                else:
                                    batch.flush()
                                    _repack_group(calls, group, owners, head, verifier, eligible)
                            else:
                                batch.flush()
                                _repack_group(calls, group, owners, head, verifier, eligible)
                        seen.update(projections)
                    for _, projection in language.named_modules():
                        key = id(projection)
                        if key in eligible and key not in seen:
                            seen.add(key)
                            is_head = projection is head
                            planned = (None if simd or is_head else
                                       _plan_batched_member(projection, owners, session, grouped = False, verifier = verifier))
                            if planned is not None:
                                batch.enqueue((planned,), grouped = False, session = session)
                                del planned
                            else:
                                batch.flush()
                                _repack_one(projection, owners, head = is_head, verifier = verifier)
                if simd:
                    _warm_simd_prefill(languages)
                batch.flush()
            if not simd:
                try:
                    _warm_nax_prefill(languages)   # _optional_repack discards probe results.
                except (MemoryError, RuntimeError) as error:
                    if not _out_of_memory(error):
                        raise
        except BaseException:
            if not nax.nax_available():
                restore_model(model)
                state.pop("_unsloth_repack_done", None)
            raise
        finally:
            served_widths.reset(served)
            # mlx-vlm's one-row decode and zoo's fused decode linears cache their projections' stock arrays concatenated on the first.
            for language in languages:
                for _, module in language.named_modules():
                    dict.pop(module, ONE_ROW_CACHE, None)
                    module.__dict__.pop(inference._FUSED_LINEARS_CACHE, None)


def _served_widths(model):
    from . import speculative

    # The widths verify rounds take: a sparse target's sized trees, else the band ending at a dense target's row tile.
    if any(hasattr(module, "switch_mlp") for _, module in model.named_modules()):
        return tuple(range(speculative._MIN_SIZED_TREE, inference._NATIVE_CAUSAL_ROWS + 1))
    tile = inference.lane_tile_rows(model)
    below = max((band for band in (1, *VERIFY_BANDS) if band < tile), default=1)
    return tuple(range(below + 1, tile + 1)) if tile in VERIFY_BANDS else ()


def _warm_simd_prefill(roots):
    shapes = {
        (*m.logical_shape, m.bits, m.group_size, m.dtype)
        for root in roots for _, m in root.named_modules() if simd_record(m)
    }
    matmul.compile_simd_record_wides((b, gs, dt) for n, _, b, gs, dt in shapes if n % 64 == 0)
    for shape in sorted(shapes, key=str):
        matmul.warm_simd_record_prefill(*shape, probe=False)


def _target_layout(p, source, simd):
    shape = _stock_shape(p, source)
    if shape is None:
        return None
    dtype, (n, groups) = source[1].dtype, source[1].shape
    if simd:
        return _SIMD_PROFILE if matmul.simd_record_supported(n, groups, p.group_size, p.bits, dtype) else None
    if matmul.lane_packable(*shape, p.group_size, p.bits, p.mode, dtype):
        return "tile"
    if dtype == mx.bfloat16 and "bias" not in p and record_supported(n, groups, p.bits, p.group_size):
        return "record"


def _stock_operand(projection, *, simd=False):
    if (not _stock_linear(projection) or projection.group_size not in matmul._LANE_GROUP_SIZES
            or projection.mode != "affine" or "__call__" in projection):
        return
    source = tuple(dict.get(projection, name) for name in _FIELDS)
    layout = _target_layout(projection, source, simd)
    if layout:
        return source, *source[1].shape, source[1].dtype, layout


def _repack_one(projection, owners, *, head, grouped=False, verifier=None, marker="_unsloth_repacked_target"):
    prepared = _prepare_one(projection, owners, head=head, grouped=grouped, verifier=verifier)
    return prepared is not None and _install_one(projection, *prepared, marker=marker)


def _warm_nax_prefill(roots):
    if not nax.nax_available() or not nax.stock_qmm_mirrored() or _repacked_staged_kernel(False, True) is None:
        return
    modules, narrow = {}, {}
    formats = set()
    for root in roots:
        for _, m in root.named_modules():
            if isinstance(m, RepackedAffineProjection) and not simd_record(m) and m.dtype in _HALF:
                n, k = m.logical_shape
                if repacked_staged_supported(n, k, m.group_size, m.bits):
                    modules.setdefault((n, k, m.group_size, m.dtype, m.bits), m)
                    formats.add((m.bits, m.group_size, m.dtype))
                if n <= 8192 and n % 64 == k % 64 == 0:
                    narrow.setdefault((n, k, m.group_size, m.dtype, m.bits), m)
    for (n, k, gs, dt, _), m in modules.items():
        if (n, k, gs, dt, m.bits) not in _REPACKED_QMM_VERIFIED:
            rows = _repacked_qmm_staged_start(n, k, gs) or max(33, 64 * (128 // (n // 64)) + 1)
            if native_qmm_staged(rows, n, k, gs):
                repacked_qmm_ready(m, mx.random.normal((rows, k), key=mx.random.key(rows)).astype(dt))
    warms = []
    for (n, k, gs, dt, _), m in narrow.items():
        routes = {}   # The split-K cutoff depends on GPU core count.
        for rows in range(33, 4097, 31):
            parts = _native_qmm_splits(rows, n, k, gs)
            if parts != -1 and not native_qmm_staged(rows, n, k, gs):
                routes.setdefault((parts > 0) + (parts > 1), rows)
        for rows in routes.values():
            y = _narrow_prefill(mx.random.normal((rows, k), key=mx.random.key(rows)).astype(dt),
                                m.repacked.reshape(n, -1), k, gs, m.bits, m._encoded_dtype, m.borrow)
            if y is not None:
                warms.append(y)
    for dt in sorted({dt for *_, dt in formats} | {dt for _, _, _, dt, _ in narrow}, key=str):
        for s in (2, 4):
            for shape in ((2, 2), (257, 256)):   # MLX compiles another kernel above 65,535 elements
                warms.append(_sum_parts(mx.zeros((s, *shape), mx.float32), mx.zeros(shape, dt)))
    for bits, gs, dt in sorted(formats, key=str):
        k0 = max(64, gs)
        tile = mx.zeros((64, (k0 // gs) * (gs * bits // 32 + 1)), mx.uint32)
        x0, g0 = mx.zeros((64, k0), dt), mx.zeros((64, 64), dt)
        warms.append(repacked_staged_qmm(x0, tile, gs, bits, record=False))
        warms.append(repacked_staged_qmm(x0, tile, gs, bits, gate=g0, record=False))
    if warms:
        mx.eval(*warms)


def _prepare_one(projection, owners, *, head, grouped=False, verifier=None):
    simd = not nax.nax_available()
    operand = _stock_operand(projection, simd=simd)
    if operand is None or projection.training or projection.trainable_parameters():
        return None
    source, n, groups, dtype, layout = operand
    tile = layout == "tile"
    if (any(owners[id(value)] != 1 for value in source)
            or not _exclusive(source) or inference.ane.prepared_source(projection)
            or not grouped and not simd and not _worth_alone(projection.bits, n, groups * projection.group_size, head, tile, projection.group_size)):
        return None
    if layout == _SIMD_PROFILE:
        if head:
            return None
        gs = projection.group_size
        if gs >= 64 and n % 64 == 0 and _native_simd_qmm_splits(96, n, groups * gs, gs) == 1:
            matmul._compile_record_tile(projection.bits, gs, dtype, 32, 32, dtype)
        tile = matmul.simd_record_pack(source, projection.bits, projection.group_size)
        record = RepackedRecordLinear(tile, dtype, projection.get("bias"), bits=projection.bits, group_size=projection.group_size)
        vars(record)["_repack_profile"] = _SIMD_PROFILE
        return source, record
    if tile:
        record = _prepare_tile(projection, source, n, groups, dtype, head, verifier=verifier)
    else:
        record = _install_record(projection, source, n, groups, dtype, head, grouped=grouped, verifier=verifier)
    if record is not None:
        prepare_repacked_int8(record, source)
        return source, record


def _install_one(projection, source, record, *, marker="_unsloth_repacked_target"):
    if not install_verify():
        return False
    with inference._NAX_QMM_LOCK, inference._DENSE_QMM_LOCK, publication_lock:
        if (_active_dtype_casts or not _stock_linear(projection)
                or not same_source(projection, source) or not _exclusive(source)):
            return False
        native = type(projection)
        record._adopt_target(projection)
        vars(projection)[marker] = True
        if marker == "_unsloth_repacked_draft" and native is not nn.QuantizedLinear:
            vars(projection)["_unsloth_draft_stock_class"] = native
    return True


def _publication_groups(language, verifier, eligible):
    fields = inference._lane_group_fields(verifier)
    if not fields:
        return
    units = []
    for _, parent in language.named_modules():
        for names in fields:
            call = tuple(parent.get(name) for name in names)
            if not all(isinstance(p, nn.Module) for p in call):
                continue
            members = {id(p) for p in call if id(p) in eligible}
            if not members:
                continue
            overlapping = [i for i, (_, ids) in enumerate(units) if members.intersection(ids)]
            calls = [call]
            for i in reversed(overlapping):
                previous, ids = units.pop(i)
                calls[:0] = previous
                members.update(ids)
            units.append((calls, members))
    for calls, _ in units:
        yield calls


def _worth_packing(bits, n, k, group_size=64):
    return worth_repacking(bits, n, k) or (
        k >= _ALIGNED_MIN_SIDE and n % 64 == 0
        and few_rows_supported(8, bits, group_size, n, k) and _few_rows_ready()
    )


def _worth_alone(bits, n, k, head, tile, group_size=64):
    # A tile's exact-width (2-4 row) head reader is several times slower than stock's.
    return _worth_packing(bits, n, k, group_size) and not (
        head and tile and any(inference._lane_exact_width(m) for m in served_widths.get()))


def _group_worth(calls, eligible):
    """Whether each launch the group's calls share reads faster packed, by each code width's total outputs."""
    for call in calls:
        launches = {}
        for p in call:
            if id(p) in eligible and (operand := _stock_operand(p)) is not None:
                launches.setdefault((p.bits, p.group_size, operand[2] * p.group_size), []).append(operand[1])
        if not all(worth_repacking(bits, sum(ns), k) or all(_worth_packing(bits, n, k, gs) for n in ns)
                   for (bits, gs, k), ns in launches.items()):
            return False
    return True


def _repack_group(calls, projections, owners, head, verifier, eligible):
    if any(isinstance(p, RepackedAffineProjection) for p in projections):
        return
    members = [p for p in projections if _stock_operand(p) is not None]
    if not members or not _group_worth(calls, eligible):
        return
    prepared = []
    for projection in members:
        entry = _prepare_one(projection, owners, head=projection is head, grouped=True, verifier=verifier)
        if entry is None:
            return
        prepared.append((projection, *entry))
    _install_group(prepared)


def _prepare_tile(projection, source, n, groups, dtype, head, *, verifier=None):
    # A cached profile checks the tile readers before conversion would run their probe.
    if not nax.kernel_probe_passed(_REPACK_PROBE_KEY, matmul.__name__, "probe_lane_packed"):
        return None
    gs = projection.group_size
    key = gs, projection.bits, n, groups, dtype, "bias" in projection, head, getattr(verifier, "__name__", None)
    tile = None

    def calibrate():
        nonlocal tile
        tile = RepackedLinear.from_stock(projection)
        if tile is not None:
            return _calibrate_tile(projection, tile, source, head, verifier=verifier)

    small_rows = cached(key, calibrate)
    if small_rows is None:
        return None
    if tile is None:
        if not _tile_mask_accurate(source, groups * gs, dtype, projection.bits, small_rows, verifier, gs):
            return None
        tile = RepackedLinear.from_stock(projection)
        if tile is not None and head and not _check_head(projection, tile, groups, dtype):
            return None
    if tile is not None:
        if small_rows:
            tile._repack_small_rows = small_rows
        if (few_rows_supported(8, projection.bits, gs, n, groups * gs) and _few_rows_ready()
                and _few_rows_matches_stock(source, tile.repacked, projection.bits, gs, _inputs(groups * gs, dtype))):
            tile._repack_few_rows = True
    return tile


def _check_head(stock, candidate, groups, dtype):
    x = _inputs(groups * stock.group_size, dtype)
    token = matmul.fast_lane_verify.set(True)
    try:
        return _calibrate_head(stock, candidate, x)
    finally:
        matmul.fast_lane_verify.reset(token)


def _install_record(projection, source, n, groups, dtype, head, *, grouped=False, verifier=None):
    bits, gs = projection.bits, projection.group_size
    selection = prepare_record(source, bits, grouped=grouped, verifier=verifier, group_size=gs)
    if selection is None:
        return None
    record = RepackedRecordLinear(selection[0], dtype, projection.get("bias"), group_size=gs, bits=bits, _evaluated=True)
    vars(record)["_repack_profile"] = selection[1]
    if prefill_key(record, dtype) not in _verified or _checked_until.get(prefill_key(record, dtype), 1) < _PREFILL_SAMPLE_ROWS:
        sample = mx.random.normal((_PREFILL_SAMPLE_ROWS, groups * gs), key=mx.random.key(n)).astype(dtype)
        prefill_prepare(record, sample, source)
    if head and not _check_head(projection, record, groups, dtype):
        return None
    return record


def _calibrate_tile(projection, tile, source, head, *, verifier=None):
    with _stock_baselines(source, tile.bits, verifier) as (_, sample_stock):
        if sample_stock is not None:
            return _calibrate_tile_routes(projection, tile, source, head, sample_stock, verifier=verifier)


def _tile_packed_buckets(widths, x, tile, mask):
    n_sample, k = tile.logical_shape
    gs, bits, dtype = tile.group_size, tile.bits, tile.dtype
    groups, direct = {}, []
    for m in widths:
        if bool(mask & (1 << m)):
            direct.append(([m], _tile_sample(m, tile, x[:m], True)))
        else:
            geom = matmul.lane_qmm_geometry(m, n_sample, k, gs, bits=bits, dtype=dtype, packed=True)
            groups.setdefault(geom, []).append(m)
    buckets = list(direct)
    for ms in groups.values():
        hi = max(ms)
        buckets.append((ms, _tile_sample(hi, tile, x[:hi], False)))
    return buckets


def _eval_tile_chunk(widths, x, tile, stock_at, mask):
    exact, approx, pending = [], [], []
    approx_widths = []
    for m in widths:
        if m == 1 or inference._lane_exact_width(m):
            stock = stock_at(m)
            selected = _tile_sample(m, tile, x[:m], bool(mask & (1 << m)))
            eq = _equal_bits(selected, stock)
            exact.append((m, eq, stock))
            pending.append(eq)
        else:
            approx_widths.append(m)
    if approx_widths:
        buckets = _tile_packed_buckets(approx_widths, x, tile, mask)
        for ms, full in buckets:
            sel_by_m = {m: full[:m] for m in ms}
            for m in ms:
                st32, sel32 = stock_at(m).astype(mx.float32), sel_by_m[m].astype(mx.float32)
                approx.append((m, st32, sel32))
                pending.extend((st32, sel32))
    if pending:
        mx.eval(*pending)
    return exact, approx


def _calibrate_tile_routes(projection, tile, source, head, sample_stock, *, verifier=None):
    n, k = tile.logical_shape
    dtype, bits = tile.dtype, tile.bits
    x, reference, small = _tile_accuracy_operands(source, k, dtype, bits, tile, tile.group_size)
    session = _REPACK_SESSION.get()
    token = matmul.fast_lane_verify.set(True)
    small_mask = 0
    spacing, denom = _accurate_ref_bounds(reference, dtype)
    try:
        stock_at = _stock_prefix_cache(sample_stock, x, source, n, k, bits, tile.group_size)
        for start in range(1, len(x) + 1, 8):
            widths = range(start, min(start + 8, len(x) + 1))
            exact, approx = _eval_tile_chunk(widths, x, small, stock_at, 0)
            for m, eq, stock in exact:
                if eq.item():
                    continue
                can_small = qmv_fast_supported(k, bits) if m == 1 else False
                if not can_small or not _same_bits(_tile_sample(m, small, x[:m], True), stock):
                    _refuse((bits, n, k, dtype), f"W{m} accuracy")
                    return None
                small_mask |= 1 << m
            for m, st32, sel32 in approx:
                target = reference[:m]
                sp, dn = spacing[:m], denom[:m]
                stock_mean = (np.abs(np.asarray(st32) - target) / sp).mean()
                abs_sel = np.abs(np.asarray(sel32) - target)
                if _verify_error_within((abs_sel / dn).max(), (abs_sel / sp).mean(), stock_mean):
                    continue
                can_small = not head and inference._LANE_LOW_ROWS < m <= 8
                base = np.abs(np.asarray(st32) - target) / sp
                if not can_small or not _accurate(_tile_sample(m, small, x[:m], True), target, base):
                    _refuse((bits, n, k, dtype), f"W{m} accuracy")
                    return None
                small_mask |= 1 << m
        if not head or _calibrate_head(projection, _lane_shadow(tile, target=True), x):
            if session is not None and not head:
                session.tile_exact.add((tile.group_size, bits, n, source[1].shape[1], dtype, small_mask, verifier))
            return small_mask
    finally:
        matmul.fast_lane_verify.reset(token)


def _tile_accuracy_operands(source, k, dtype, bits, tile=None, group_size=64):
    x = _inputs(k, dtype)
    sample = _sample(source)
    reference = _fp64(x, sample, bits)
    if tile is None or sample is not source or "bias" in tile:
        tile = RepackedLinear(matmul.lane_pack(*sample, group_size, bits=bits), dtype,
                                        group_size=group_size, bits=bits)
    return x, reference, tile


def _tile_mask_accurate(source, k, dtype, bits, mask, verifier, group_size=64):
    x, reference, tile = _tile_accuracy_operands(source, k, dtype, bits, group_size=group_size)
    n, groups = source[1].shape
    session = _REPACK_SESSION.get()
    ekey = (group_size, bits, n, groups, dtype, mask, verifier)
    exact_ok = session is not None and ekey in session.tile_exact
    approx_widths = [m for m in range(1, len(x) + 1) if m > 1 and not inference._lane_exact_width(m)]
    sample = _sample(source)
    use_sample = exact_ok and _sample_stock_equivalent(sample, n, k, group_size, bits, dtype, verifier, approx_widths)
    baseline_src = sample if use_sample else source
    baseline_n = baseline_src[1].shape[0]
    token = matmul.fast_lane_verify.set(True)
    try:
        with _stock_baselines(baseline_src, bits, verifier) as (_, sample_stock):
            if sample_stock is None:
                return False
            stock_at = _stock_prefix_cache(sample_stock, x, baseline_src, baseline_n, k, bits, group_size)
            if exact_ok:
                raw_buckets = _tile_packed_buckets(approx_widths, x, tile, mask)
                f32_buckets = [(ms, full.astype(mx.float32)) for ms, full in raw_buckets]
                stock_f32 = {m: stock_at(m).astype(mx.float32) for m in approx_widths}
                mx.eval(*(arr for _, arr in f32_buckets), *stock_f32.values())
                return _accurate_bucket_widths([(ms, np.asarray(arr)) for ms, arr in f32_buckets], stock_f32, reference, dtype)
            spacing, denom = _accurate_ref_bounds(reference, dtype)
            for start in range(1, len(x) + 1, 8):
                exact, approx = _eval_tile_chunk(range(start, min(start + 8, len(x) + 1)), x, tile, stock_at, mask)
                if not all(eq.item() for _, eq, _ in exact):
                    return False
                for m, st32, sel32 in approx:
                    target = reference[:m]
                    sp, dn = spacing[:m], denom[:m]
                    stock_mean = (np.abs(np.asarray(st32) - target) / sp).mean()
                    abs_sel = np.abs(np.asarray(sel32) - target)
                    if not _verify_error_within((abs_sel / dn).max(), (abs_sel / sp).mean(), stock_mean):
                        return False
            if session is not None:
                session.tile_exact.add(ekey)
    finally:
        matmul.fast_lane_verify.reset(token)
    return True


def _tile_sample(rows, tile, x, use_small):
    if use_small:
        return tile._small_row_product(x, rows)
    if rows == 1:
        return tile._qmv(x)
    if rows <= inference._LANE_LOW_ROWS:
        return _tile_exact_product(tile, x)
    return matmul.lane_packed_qmms(x, [tile.repacked], tile.group_size, bits=tile.bits, record=False)[0]


def _tile_exact_product(tile, x):
    from mlx_vlm.models.quantized_verifier import optimized_affine_linear

    rows = x[None]

    def native():
        out = optimized_affine_linear(tile, rows)
        if out is not None:
            return out
        y = tile._qmv(rows)
        return y + tile["bias"] if "bias" in tile else y

    return inference._verify_projection_rows(native, (tile,), rows)[0]


def _calibrate_head(stock, tile, x):
    shape = inference._sparse_head_shape(stock)
    if (shape is None or inference._sparse_head_shape(tile) != shape
            or isinstance(tile, RepackedLinear) and not install_verify_argmax()):
        return False
    n, _, _ = shape
    # The drafter's shortlist also reads the head, at rows the target's verify widths do not bound.
    for scan in (None, inference._HeadScan(n)):
        checks = []
        for m in inference._shortlist_widths():
            expected = inference._sparse_head_candidates(stock, x[:m], shape, scan)
            got = inference._sparse_head_candidates(tile, x[:m], shape, scan)
            if got is None or expected is None:
                return False
            got_t = got if isinstance(got, tuple) else (got,)
            exp_t = expected if isinstance(expected, tuple) else (expected,)
            if len(got_t) != len(exp_t):
                return False
            checks.extend(_equal_bits(a, b) for a, b in zip(got_t, exp_t))
        if not all(_settled_batch(checks)):
            return False
    return True


def restore_modules(modules, *, select=None):
    restored = set()
    for _, projection in modules:
        if (id(projection) in restored
                or not (isinstance(projection, RepackedRecordLinear)
                        or type(projection) is RepackedLinear and vars(projection).get("_unsloth_repacked_target"))):
            continue
        with conversion_lock:
            if isinstance(projection, RepackedAffineProjection) and (
                    select is None or any(select(dtype) for dtype in stock_dtypes(projection.dtype))):
                projection._to_stock()
                restored.add(id(projection))

from . import inference

if _native_cast is not None and getattr(nn.Module, "set_dtype", None) is _native_cast:
    nn.Module.set_dtype = _set_dtype

_native_save = getattr(nn.Module, "save_weights", None)
_native_load = getattr(nn.Module, "load_weights", None)


def _restore_live(module):
    if (_tiles or _live) and hasattr(module, "named_modules"):
        for _, child in module.named_modules():
            _restore(child)


# Fast Verify layouts are not a checkpoint format: native saves and loads see stock keys.
if _native_save is not None and _native_load is not None:
    @functools.wraps(_native_save)
    def _save_weights(module, *args, **kwargs):
        with conversion_lock:
            _restore_live(module)
            return _native_save(module, *args, **kwargs)

    @functools.wraps(_native_load)
    def _load_weights(module, *args, **kwargs):
        with conversion_lock:
            _restore_live(module)
            return _native_load(module, *args, **kwargs)

    nn.Module.save_weights = _save_weights
    nn.Module.load_weights = _load_weights
