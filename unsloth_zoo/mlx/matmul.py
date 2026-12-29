# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import functools
import hashlib
import inspect
import itertools
import logging
import math
import os
import struct
from contextvars import ContextVar
from typing import NamedTuple

import mlx.core as mx

from . import nax


packed_launches = ContextVar("packed_launches", default = None)
fast_lane_verify = ContextVar("fast_lane_verify", default = False)
qwen4_verify_operands = ContextVar("qwen4_verify_operands", default = False)


def record_packed_launch(kernel, *specialization, verdicts = None, keys = ()):
    if verdicts and any(verdicts.get(key) is False for key in keys):
        return False
    launches = packed_launches.get()
    if launches is not None:
        launches.add((kernel, *specialization))
    return True


# From 6 rows, simdgroup matrices run on exact `offset + q` operands; each group folds `s * (P - offset * sum(x)) + b * sum(x)` in fp32, as stock qmv does.
_SIMD_QMM_BITS = (4, 8)
_SIMD_QMM_GROUP_SIZES = (32, 64, 128)
_SIMD_QMM_MAX_ROWS = 24
_SIMD_QMM_SIMDGROUPS = 8   # 256 threads: M2 and M3 GPUs cap a threadgroup at 896
# Tuple is (operand, bits type, code shift, offset bits (both halves for 16-bit operands), offset); bf16 cannot hold `256 + q`, so 8-bit codes multiply as fp32.
_SIMD_QMM_OPERANDS = {
    (4, mx.bfloat16): (mx.bfloat16, mx.uint16, 3, 0x41804180, 16),
    (4, mx.float16): (mx.float16, mx.uint16, 6, 0x4C004C00, 16),
    (8, mx.bfloat16): (mx.float32, mx.uint32, 15, 0x43800000, 256),
    (8, mx.float16): (mx.float32, mx.uint32, 15, 0x43800000, 256),
}

_SIMD_QMM_SOURCE = """
    constexpr int G = K / GS;
    constexpr int CODES = 32 / BITS;   // per packed word
    constexpr int STEPS = CODES / 2;
    constexpr bool WIDE = sizeof(O) == 4;
    const int M = x_shape[0];
    const int N = w_shape[0];
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    // A lane holds elements (fm, fn) and (fm, fn + 1) of every 8 x 8 simdgroup matrix.
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 1) & 4) | ((lane & 1) << 1);
    const uint n0 = threadgroup_position_in_grid.y * (8 * CT) + fm;
    const uint g0 = simd * G / NSG, g1 = (simd + 1) * G / NSG;
    // Step j of four packed words multiplies codes j and j + STEPS of each: both halves of a lane's word.
    const uint kx = (fm >> 1) * CODES + (fm & 1) * STEPS;
    const device T* rows[RT][2];
    for (int r = 0; r < RT; ++r) {   // rows past M read the last one and are never stored
        rows[r][0] = x + ulong(min(r * 8 + int(fn), M - 1)) * K + kx;
        rows[r][1] = x + ulong(min(r * 8 + int(fn) + 1, M - 1)) * K + kx;
    }
    float2 out[RT][CT];
    for (int r = 0; r < RT; ++r) for (int c = 0; c < CT; ++c) out[r][c] = float2(0.0f);

    for (uint g = g0; g < g1; ++g) {
        simdgroup_matrix<float, 8, 8> acc[RT][CT];
        float2 sum[RT];
        for (int r = 0; r < RT; ++r) {
            sum[r] = float2(0.0f);
            for (int c = 0; c < CT; ++c) acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k = g * GS; k < (g + 1) * GS; k += 4 * CODES) {
            vec<T, STEPS> xa[RT], xb[RT];
            for (int r = 0; r < RT; ++r) {
                xa[r] = *(const device vec<T, STEPS>*)(rows[r][0] + k);
                xb[r] = *(const device vec<T, STEPS>*)(rows[r][1] + k);
                for (int j = 0; j < STEPS; ++j) sum[r] += float2(float(xa[r][j]), float(xb[r][j]));
            }
            for (int c = 0; c < CT; ++c) {
                const uint word = w[(ulong(n0 + c * 8) * K + k) / CODES + (fn >> 1)];
                for (int j = 0; j < STEPS; ++j) {
                    const uint pair = (word >> (BITS * j)) & (((1u << BITS) - 1u) * 0x00010001u);
                    simdgroup_matrix<O, 8, 8> a, b;
                    // 16-bit operands take both elements from one shift of the pair.
                    const uint lo = (WIDE ? (pair & 0xFFFFu) << SHIFT : pair << SHIFT) | OFFSET_BITS;
                    const uint hi = WIDE ? ((pair >> 16) << SHIFT) | OFFSET_BITS : lo >> 16;
                    a.thread_elements()[0] = as_type<O>(OB(lo));
                    a.thread_elements()[1] = as_type<O>(OB(hi));
                    for (int r = 0; r < RT; ++r) {
                        b.thread_elements()[0] = O(xa[r][j]);
                        b.thread_elements()[1] = O(xb[r][j]);
                        simdgroup_multiply_accumulate(acc[r][c], a, b, acc[r][c]);
                    }
                }
            }
        }
        for (int r = 0; r < RT; ++r) {   // the lanes sharing fn differ in the fm bits of the lane index
            sum[r] += float2(simd_shuffle_xor(sum[r].x, 2), simd_shuffle_xor(sum[r].y, 2));
            sum[r] += float2(simd_shuffle_xor(sum[r].x, 4), simd_shuffle_xor(sum[r].y, 4));
            sum[r] += float2(simd_shuffle_xor(sum[r].x, 16), simd_shuffle_xor(sum[r].y, 16));
        }
        for (int c = 0; c < CT; ++c) {
            const float s = float(scales[ulong(n0 + c * 8) * G + g]);
            const float bias = float(biases[ulong(n0 + c * 8) * G + g]);
            for (int r = 0; r < RT; ++r) {
                const float2 p = float2(acc[r][c].thread_elements()[0], acc[r][c].thread_elements()[1]);
                out[r][c] += s * (p - float(OFFSET) * sum[r]) + bias * sum[r];
            }
        }
    }

    if (NSG > 1) {
        threadgroup float2 partials[RT * CT * NSG * 32];
        for (int i = 0; i < RT * CT; ++i) partials[(i * NSG + simd) * 32 + lane] = out[i / CT][i % CT];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        for (int i = 0; i < RT * CT; ++i) {
            float2 total = float2(0.0f);
            for (int p = 0; p < NSG; ++p) total += partials[(i * NSG + p) * 32 + lane];
            out[i / CT][i % CT] = total;
        }
    }
    for (int r = 0; r < RT; ++r) {
        const int m = r * 8 + int(fn);
        for (int c = 0; c < CT; ++c) {
            if (m < M) y[ulong(m) * N + n0 + c * 8] = T(out[r][c].x);
            if (m + 1 < M) y[ulong(m + 1) * N + n0 + c * 8] = T(out[r][c].y);
        }
    }
"""

# Up to this many rows an 8 x 8 tile is mostly padding: scalar lanes split K (`s * q + b` in fp32); wider tiles spill.
_SIMD_QMM_FEW_ROWS = 5
_SIMD_QMM_FEW_ROW_SOURCE = """
    constexpr int G = K / GS;
    constexpr int PACKS = K / 8;
    constexpr int WORDS = BITS / 4;   // per pack
    const int N = w_shape[0];
    const int simd = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int n0 = int(threadgroup_position_in_grid.y) * 2;
    const int p1 = (simd + 1) * PACKS / NSG;
    float acc[2 * M];
    _Pragma("unroll") for (int i = 0; i < 2 * M; ++i) acc[i] = 0.0f;
    for (int p = simd * PACKS / NSG + lane; p < p1; p += 32) {
        const int g = p * 8 / GS;
        vec<T, 8> xv[M];
        _Pragma("unroll") for (int r = 0; r < M; ++r) xv[r] = *(const device vec<T, 8>*)(x + (r * K + p * 8));
        // Every load of the step is issued before its arithmetic.
        uint word[2 * WORDS];
        float s[2], bias[2];
        _Pragma("unroll") for (int c = 0; c < 2; ++c) {
            _Pragma("unroll") for (int h = 0; h < WORDS; ++h) word[c * WORDS + h] = w[((n0 + c) * PACKS + p) * WORDS + h];
            s[c] = float(scales[(n0 + c) * G + g]);
            bias[c] = float(biases[(n0 + c) * G + g]);
        }
        _Pragma("unroll") for (int c = 0; c < 2; ++c) {
            _Pragma("unroll") for (int h = 0; h < WORDS; ++h) {
                _Pragma("unroll") for (int i = 0; i < 8 / WORDS; ++i) {
                    const float weight = float((word[c * WORDS + h] >> (BITS * i)) & ((1u << BITS) - 1u)) * s[c] + bias[c];
                    _Pragma("unroll") for (int r = 0; r < M; ++r)
                        acc[c * M + r] += float(xv[r][h * (8 / WORDS) + i]) * weight;
                }
            }
        }
    }
    _Pragma("unroll") for (int i = 0; i < 2 * M; ++i) acc[i] = simd_sum(acc[i]);
    threadgroup float partials[NSG * 2 * M];
    if (lane == 0) { _Pragma("unroll") for (int i = 0; i < 2 * M; ++i) partials[simd * (2 * M) + i] = acc[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane < 2 * M) {
        float total = 0.0f;
        _Pragma("unroll") for (int q = 0; q < NSG; ++q) total += partials[q * (2 * M) + lane];
        y[(lane % M) * N + n0 + lane / M] = T(total);
    }
"""

# Constants in the source (MLX re-parses template args per call), one kernel name per configuration.
_SIMD_QMM_TYPE, _SIMD_QMM_CONSTANT = "typedef {1} {0};\n", "constexpr int {} = {};\n"
_SIMD_QMM_METAL_TYPES = {mx.bfloat16: "bfloat16_t", mx.float16: "float16_t", mx.float32: "float",
                         mx.uint16: "uint16_t", mx.uint32: "uint32_t"}

SIMD_QMM_PROBE_KEY = "simd_qmm:" + hashlib.sha256(
    (_SIMD_QMM_TYPE + _SIMD_QMM_CONSTANT + _SIMD_QMM_SOURCE + _SIMD_QMM_FEW_ROW_SOURCE).encode()).hexdigest()[:12]


@functools.cache
def _simd_qmm_launch(M, N, K, group_size, bits, dtype):
    rows, simdgroups, column_tiles = simd_qmm_geometry(M, N, K, group_size)
    if rows <= _SIMD_QMM_FEW_ROWS:
        name, source, grid = "unsloth_simd_few_row_qmm", _SIMD_QMM_FEW_ROW_SOURCE, N // column_tiles
        constants = dict(T = dtype, K = K, GS = group_size, BITS = bits, M = M, NSG = simdgroups)
    else:
        name, source, grid = "unsloth_simd_small_m_qmm", _SIMD_QMM_SOURCE, N // (8 * column_tiles)
        operand, operand_bits, shift, offset_bits, offset = _SIMD_QMM_OPERANDS[bits, dtype]
        constants = dict(T = dtype, K = K, GS = group_size, RT = rows // 8, CT = column_tiles, NSG = simdgroups,
                         BITS = bits, O = operand, OB = operand_bits, SHIFT = shift, OFFSET_BITS = offset_bits,
                         OFFSET = offset)
    values = {key: _SIMD_QMM_METAL_TYPES.get(value, value) for key, value in constants.items()}
    header = "".join((_SIMD_QMM_TYPE if isinstance(constants[key], mx.Dtype) else _SIMD_QMM_CONSTANT).format(key, value)
                     for key, value in values.items())
    kernel = mx.fast.metal_kernel(name = "_".join(map(str, (name, *values.values()))),
                                  input_names = ["x", "w", "scales", "biases"], output_names = ["y"],
                                  source = header + source)
    return functools.partial(kernel, grid = (32 * simdgroups, grid, 1), threadgroup = (32 * simdgroups, 1, 1),
                             output_shapes = [(M, N)], output_dtypes = [dtype])


def simd_qmm_available():
    """Whether this is an Apple GPU (not a paravirtual one) whose stock MLX dispatches no NAX kernels."""
    return (mx.metal.is_available() and nax._gpu_generation() is not None
            and not (nax._nax_gpu() and nax._stock_nax_kernels()))


def simd_qmm_supported(N, K, group_size, bits, mode):
    """Whether the small-row kernels cover an `[N, K]` weight quantized this way."""
    return (mode == "affine" and bits in _SIMD_QMM_BITS and group_size in _SIMD_QMM_GROUP_SIZES
            and N > 0 and N % 8 == 0 and K > 0 and K % group_size == 0
            # the few-row kernel indexes in 32 bits: packed words, and M rows of x and of the output
            and N * K * bits // 32 < 1 << 31 and max(N, K) * _SIMD_QMM_FEW_ROWS < 1 << 31)


def simd_qmm_geometry(M, N, K, group_size):
    """(rows, simdgroups, column tiles per simdgroup) for a call of M rows; the few-row kernel takes exactly M."""
    if M <= _SIMD_QMM_FEW_ROWS:
        return M, 2, 2
    rows = -(-M // 8) * 8
    # A second column tile reuses each input read, until three row tiles leave no registers for it.
    return rows, min(_SIMD_QMM_SIMDGROUPS, K // group_size), 2 if N % 16 == 0 and rows <= 16 else 1


def simd_qmm(x, w, scales, biases, group_size, bits):
    """`quantized_matmul(x, w, scales, biases, transpose=True)` for a 2-D x of at most 24 rows."""
    M, K = x.shape
    return _simd_qmm_launch(M, w.shape[0], K, group_size, bits, x.dtype)(inputs = [x, w, scales, biases])[0]


# (bits, group size|None, min weights, max N|None, min rows, max rows), first match wins; measured on an M3 Max.
_SIMD_QMM_ROWS = ((4, None, 1 << 21, 65536, 3, 24), (8, None, 1 << 21, 4096, 3, 24), (4, None, 1 << 24, None, 3, 4))
# Rows within those ranges that stay native: measured slower than stock end to end.
SIMD_QMM_STOCK_ROWS = (5, 16)


def simd_qmm_row_range(N, K, group_size, bits):
    """The row counts (lowest, highest) where the kernel is measured faster than stock for `[N, K]`."""
    for entry_bits, entry_group_size, fewest, widest, low, high in _SIMD_QMM_ROWS:
        if (bits == entry_bits and entry_group_size in (None, group_size) and N * K >= fewest
                and (widest is None or N <= widest)):
            return max(low, 2), min(high, _SIMD_QMM_MAX_ROWS)  # one row stays on stock qmv, at the bandwidth roofline
    return 0, -1


def probe_simd_qmm():
    """Subprocess probe: each bit width, every row tile count full and ragged, every group size, bf16 and fp16."""
    for bits, dtype in itertools.product(_SIMD_QMM_BITS, (mx.bfloat16, mx.float16)):
        for (N, K), group_size in itertools.product(((384, 1024), (72, 128)), _SIMD_QMM_GROUP_SIZES):
            w = mx.random.normal((N, K), key = mx.random.key(group_size)) * 0.05
            w, scales, biases = mx.quantize(w.astype(dtype), group_size = group_size, bits = bits)
            for M in (2, 5, 6, 8, 13, 16, 24):
                x = mx.random.normal((M, K), key = mx.random.key(M)).astype(dtype)
                native = mx.quantized_matmul(x, w, scales, biases, transpose = True,
                                             group_size = group_size, bits = bits).astype(mx.float32)
                got = simd_qmm(x, w, scales, biases, group_size, bits).astype(mx.float32)
                error = mx.abs(got - native).max().item()
                assert error <= 0.02 * mx.abs(native).max().item(), (bits, group_size, M, error)


# Rows use stock qmv_fast's one-row arithmetic, so each row equals its one-row call bit for bit.
QMV_ROWS_MAX = 8  # rows a simdgroup holds; a staged launch runs up to twice as many in two row groups
QMV_ROWS_STAGED_MAX = 16
_QMV_ROWS_BITS = (2, 3, 4, 5, 6, 8)
_QMV_ROWS_GROUP_SIZES = (32, 64, 128)

# A row's inputs as the installed MLX's `load_vector` forms them, and `xt`, each code product's factor.
_QMV_ROWS_INPUTS = """
    float sum = 0;
    float xt[NP];
    if (BITS == 4) {  // subnormal half codes take x unscaled
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < VPT; i += 4) {
            sum += float(xr[i]) + float(xr[i + 1]) + float(xr[i + 2]) + float(xr[i + 3]);
            xt[i] = xr[i]; xt[i + 1] = xr[i + 1]; xt[i + 2] = xr[i + 2]; xt[i + 3] = xr[i + 3];
        }
    } else {
        float x_thread[VPT];
        sum = load_vector<T, float, VPT, BITS>(xr, x_thread);
        if (BITS == 3) {
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < 2; ++p) {
                const thread float* v = x_thread + 8 * p;
                thread float* f = xt + 10 * p;
                f[0] = v[0]; f[1] = v[1]; f[2] = v[2]; f[3] = v[2] * 256.0f; f[4] = v[3];
                f[5] = v[4]; f[6] = v[5]; f[7] = v[5] * 256.0f; f[8] = v[6]; f[9] = v[7];
            }
        } else if (BITS == 5) {
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < 2; ++p) {
                const thread float* v = x_thread + 8 * p;
                thread float* f = xt + 12 * p;
                f[0] = v[0]; f[1] = v[1]; f[2] = v[1] * 256.0f; f[3] = v[2]; f[4] = v[3]; f[5] = v[3] * 256.0f;
                f[6] = v[4]; f[7] = v[4] * 256.0f; f[8] = v[5]; f[9] = v[6]; f[10] = v[6] * 256.0f; f[11] = v[7];
            }
        } else if (BITS == 6) {
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < 2; ++p) {
                const thread float* v = x_thread + 4 * p;
                thread float* f = xt + 6 * p;
                f[0] = v[0]; f[1] = v[1]; f[2] = v[1] * 256.0f; f[3] = v[2]; f[4] = v[2] * 256.0f; f[5] = v[3];
            }
        } else {
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < VPT; ++j) xt[j] = x_thread[j];
        }
    }
"""

# A lane decodes its codes once for all rows and forms each row's inputs per four outputs.
_QMV_ROWS_SOURCE = """
    constexpr int VPT = (BITS <= 5) ? 16 : 8;
    constexpr int NP = BITS == 3 ? 20 : BITS == 5 ? 24 : (BITS == 6 ? 12 : VPT);
    constexpr int LANE_BYTES = VPT * BITS / 8;
    const int K = w_shape[w_ndim - 1] * 32 / BITS;
    const int N = w_shape[w_ndim - 2];
    const int ROW_BYTES = K * BITS / 8;
    const int KG = K / GS;
    const uint lane = thread_index_in_simdgroup;
    const int SG = int(threads_per_threadgroup.y), group = int(thread_position_in_grid.y) / SG % GROUPS;
    const int n0 = (int(thread_position_in_grid.y) / SG / GROUPS * SG + int(thread_position_in_grid.y) % SG) * 4;
    const int row0 = group * ROWS;
    const device uint8_t* ws = (const device uint8_t*)w + n0 * ROW_BYTES + int(lane) * LANE_BYTES;
    const device T* sc = scales + n0 * KG + int(lane) / (GS / VPT);
    const device T* bs = biases + n0 * KG + int(lane) / (GS / VPT);
    float result[ROWS][4];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < ROWS; ++t) _Pragma("clang loop unroll(full)") for (int r = 0; r < 4; ++r) result[t][r] = 0;
    ROW_SHARED
    uint2 next_codes[4];
    if (PREFETCH) {
        // A contiguous slice of uint32 weights may start only four bytes aligned.
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 4; ++r) next_codes[r] = *(const device packed_uint2*)(ws + r * ROW_BYTES);
    }
    for (int k = 0; k < K; k += 32 * VPT) {
        ROW_STAGE
        half code[4][NP];
        float s[4], b[4];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 4; ++r) {
            const device uint8_t* wl = ws + r * ROW_BYTES;
            if (BITS == 4) {
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < 2; ++p) {
                    // q * 2^-24 with no integer conversion; products are stock's times 2^-24 unless they underflow fp32.
                    const uint v = ((const device uint*)wl)[p];
                    _Pragma("clang loop unroll(full)")
                    for (int m = 0; m < 4; ++m) {
                        const half2 c = as_type<half2>((v >> (4 * m)) & 0x000F000Fu);
                        code[r][8 * p + m] = c.x;
                        code[r][8 * p + 4 + m] = c.y;
                    }
                }
            } else if (BITS == 2) {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < VPT; ++j) code[r][j] = wl[j / 4] & (3u << (2 * (j % 4)));
            } else if (BITS == 3) {
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < 2; ++p) {
                    const uint8_t w0 = wl[3 * p], w1 = wl[3 * p + 1], w2 = wl[3 * p + 2];
                    code[r][10 * p] = w0 & 0x07; code[r][10 * p + 1] = w0 & 0x38; code[r][10 * p + 2] = w0 & 0xc0;
                    code[r][10 * p + 3] = w1 & 0x01; code[r][10 * p + 4] = w1 & 0x0e; code[r][10 * p + 5] = w1 & 0x70;
                    code[r][10 * p + 6] = w1 & 0x80; code[r][10 * p + 7] = w2 & 0x03; code[r][10 * p + 8] = w2 & 0x1c;
                    code[r][10 * p + 9] = w2 & 0xe0;
                }
            } else if (BITS == 5) {
                // A lane's 10 bytes start 2-byte aligned; byte loads cost lane_pack's group-strided layout ~8%.
                const device ushort* wh = (const device ushort*)wl;
                const ushort h0 = wh[0], h1 = wh[1], h2 = wh[2], h3 = wh[3], h4 = wh[4];
                const uint8_t bt[10] = {uint8_t(h0), uint8_t(h0 >> 8), uint8_t(h1), uint8_t(h1 >> 8), uint8_t(h2),
                                        uint8_t(h2 >> 8), uint8_t(h3), uint8_t(h3 >> 8), uint8_t(h4), uint8_t(h4 >> 8)};
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < 2; ++p) {
                    const uint8_t w0 = bt[5 * p], w1 = bt[5 * p + 1], w2 = bt[5 * p + 2], w3 = bt[5 * p + 3], w4 = bt[5 * p + 4];
                    code[r][12 * p] = w0 & 0x1f; code[r][12 * p + 1] = w0 & 0xe0; code[r][12 * p + 2] = w1 & 0x03;
                    code[r][12 * p + 3] = w1 & 0x7c; code[r][12 * p + 4] = w1 & 0x80; code[r][12 * p + 5] = w2 & 0x0f;
                    code[r][12 * p + 6] = w2 & 0xf0; code[r][12 * p + 7] = w3 & 0x01; code[r][12 * p + 8] = w3 & 0x3e;
                    code[r][12 * p + 9] = w3 & 0xc0; code[r][12 * p + 10] = w4 & 0x07; code[r][12 * p + 11] = w4 & 0xf8;
                }
            } else if (BITS == 6) {
                const uint8_t w0 = wl[0], w1 = wl[1], w2 = wl[2], w3 = wl[3], w4 = wl[4], w5 = wl[5];
                code[r][0] = w0 & 0x3f; code[r][1] = w0 & 0xc0; code[r][2] = w1 & 0x0f;
                code[r][3] = w1 & 0xf0; code[r][4] = w2 & 0x03; code[r][5] = w2 & 0xfc;
                code[r][6] = w3 & 0x3f; code[r][7] = w3 & 0xc0; code[r][8] = w4 & 0x0f;
                code[r][9] = w4 & 0xf0; code[r][10] = w5 & 0x03; code[r][11] = w5 & 0xfc;
            } else if (PREFETCH) {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) code[r][j] = as_type<uchar4>(next_codes[r][j / 4])[j % 4];
                if (k + 32 * VPT < K) next_codes[r] = *(const device packed_uint2*)(wl + 32 * LANE_BYTES);
            } else {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) code[r][j] = wl[j];
            }
            s[r] = BITS == 4 ? float(sc[r * KG]) * 16777216.0f : float(sc[r * KG]);
            b[r] = bs[r * KG];
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < ROWS; ++t) {
            const int row = min(row0 + t, M - 1);
            ROW_INPUTS
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r) {
                float accum = 0;
                if (BITS == 4) {
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 16; i += 4) {
                        accum += (xt[i] * float(code[r][i]) + xt[i + 1] * float(code[r][i + 1])
                                  + xt[i + 2] * float(code[r][i + 2]) + xt[i + 3] * float(code[r][i + 3]));
                    }
                } else if (BITS == 2) {
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < VPT; i += 4) {
                        accum += xt[i] * float(code[r][i]) + xt[i + 1] * float(code[r][i + 1])
                                 + xt[i + 2] * float(code[r][i + 2]) + xt[i + 3] * float(code[r][i + 3]);
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < NP; ++j) accum += float(code[r][j]) * xt[j];
                }
                result[t][r] += s[r] * accum + sum * b[r];
            }
        }
        ws += 32 * LANE_BYTES;
        sc += 32 * VPT / GS;
        bs += 32 * VPT / GS;
    }
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 4; ++r) {
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < ROWS; ++t) {
            const float v = simd_sum(result[t][r]);
            if (lane == 0 && row0 + t < M) y[(row0 + t) * N + n0 + r] = T(v);
        }
    }
"""
_QMV_ROWS_READ = """const int chunk = row * (K / VPT) + (k / VPT) + int(lane);
            const float sum = sums[chunk];
            float xt[NP];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < NP; j += 4) {
                const float4 v = *(const device float4*)(xs + chunk * NP + j);
                xt[j] = v.x; xt[j + 1] = v.y; xt[j + 2] = v.z; xt[j + 3] = v.w;
            }"""

_QMV_ROWS_PREPARE = """
    constexpr int VPT = (BITS <= 5) ? 16 : 8;
    constexpr int NP = BITS == 3 ? 20 : BITS == 5 ? 24 : (BITS == 6 ? 12 : VPT);
    const int K = x_shape[1];
    const int t = int(thread_position_in_grid.y);
    const int chunk = int(thread_position_in_grid.x);
    const device T* xr = x + t * K + chunk * VPT;
""" + _QMV_ROWS_INPUTS + """
    device float* out = xs + (t * (K / VPT) + chunk) * NP;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < NP; ++j) out[j] = xt[j];
    sums[t * (K / VPT) + chunk] = sum;
"""


_QMV_ROWS_SHARED = """threadgroup float4 staged[ROWS * NP / 4 * 32];
    threadgroup float staged_sums[ROWS * 32];"""
_QMV_ROWS_STAGE = """threadgroup_barrier(mem_flags::mem_threadgroup);
        const int threads = 32 * int(threads_per_threadgroup.y);
        for (int chunk = int(thread_index_in_threadgroup); chunk < ROWS * 32; chunk += threads) {
            const int t = chunk / 32;
            const device T* xr = x + min(row0 + t, M - 1) * K + k + (chunk % 32) * VPT;""" + _QMV_ROWS_INPUTS + """
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < NP; j += 4)
                staged[(t * NP + j) * 8 + chunk % 32] = float4(xt[j], xt[j + 1], xt[j + 2], xt[j + 3]);
            staged_sums[chunk] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);"""
_QMV_ROWS_STAGED_READ = """const float sum = staged_sums[t * 32 + int(lane)];
            float xt[NP];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < NP; j += 4) {
                const float4 v = staged[(t * NP + j) * 8 + int(lane)];
                xt[j] = v.x; xt[j + 1] = v.y; xt[j + 2] = v.z; xt[j + 3] = v.w;
            }"""
QMV_ROWS_KINDS = ("inline", "prepared", "staged")
# The same kernel reading `lane_pack`'s layout: only where a lane finds its codes, scales and biases changes.
_QMV_ROWS_PACKED = (
    ("const int K = w_shape[w_ndim - 1] * 32 / BITS;",
     "constexpr int CODE = GS * BITS / 8, BLOCK = 32 * CODE + 64 * int(sizeof(T));\n"
     "    const int K = w_shape[w_ndim - 1] / (CODE / 4 + 1) * GS;"),
    ("const device uint8_t* ws = (const device uint8_t*)w + n0 * ROW_BYTES + int(lane) * LANE_BYTES;",
     "const device uint8_t* wb = (const device uint8_t*)w + ulong(n0 / 32 * KG + int(lane) / (GS / VPT)) * BLOCK;\n"
     "    const device uint8_t* ws = wb + n0 % 32 * CODE + int(lane) % (GS / VPT) * LANE_BYTES;"),
    ("const device T* sc = scales + n0 * KG + int(lane) / (GS / VPT);", "const device T* sc = (const device T*)(wb + 32 * CODE) + n0 % 32;"),
    ("const device T* bs = biases + n0 * KG + int(lane) / (GS / VPT);", "const device T* bs = sc + 32;"),
    ("ws + r * ROW_BYTES", "ws + r * CODE"), ("sc[r * KG]", "sc[r]"), ("bs[r * KG]", "bs[r]"),
    ("ws += 32 * LANE_BYTES;", "ws += 32 * VPT / GS * BLOCK;"),
    ("sc += 32 * VPT / GS;", "sc += 32 * VPT / GS * BLOCK / int(sizeof(T));"),
    ("bs += 32 * VPT / GS;", "bs += 32 * VPT / GS * BLOCK / int(sizeof(T));"))
assert all(old in _QMV_ROWS_SOURCE for old, _ in _QMV_ROWS_PACKED)


def _qmv_rows_source(kind, packed = False):
    inputs = {"inline": "const device T* xr = x + row * K + k + int(lane) * VPT;" + _QMV_ROWS_INPUTS,
              "prepared": _QMV_ROWS_READ, "staged": _QMV_ROWS_STAGED_READ}[kind]
    staged = kind == "staged"
    source = functools.reduce(lambda text, pair: text.replace(*pair), _QMV_ROWS_PACKED if packed else (), _QMV_ROWS_SOURCE)
    return (source.replace("ROW_INPUTS", inputs).replace("ROW_SHARED", _QMV_ROWS_SHARED if staged else "")
            .replace("ROW_STAGE", _QMV_ROWS_STAGE if staged else ""))


QMV_ROWS_PROBE_KEY = "qmv_rows:" + hashlib.sha256((_QMV_ROWS_SOURCE + _QMV_ROWS_INPUTS + _QMV_ROWS_READ
                                                   + _QMV_ROWS_PREPARE + _QMV_ROWS_SHARED + _QMV_ROWS_STAGE
                                                   + _QMV_ROWS_STAGED_READ).encode()).hexdigest()[:12]


@functools.cache
def _qmv_rows_kernel(kind, packed = False):
    header = nax._mlx_kernel_header("quantized.h", "qdot")
    return header and mx.fast.metal_kernel(
        name = f"unsloth_qmv_rows{'_packed' * packed}{'' if kind == 'inline' else '_' + kind}",
        input_names = [*(("xs", "sums") if kind == "prepared" else ("x",)), "w", *(() if packed else ("scales", "biases"))],
        output_names = ["y"], header = header, source = _qmv_rows_source(kind, packed))


@functools.cache
def _qmv_rows_inputs_kernel():
    header = nax._mlx_kernel_header("quantized.h", "qdot")
    return header and mx.fast.metal_kernel(name = "unsloth_qmv_rows_inputs", input_names = ["x"],
                                           output_names = ["xs", "sums"], header = header, source = _QMV_ROWS_PREPARE)


def _qmv_rows_values(bits):  # qmv_fast's values per lane per K step, and the code products they make
    values = 16 if bits <= 5 else 8
    return values, values * 5 // 4 if bits == 3 else values * 3 // 2 if bits in (5, 6) else values


def qmv_rows_supported(N, K, group_size, bits, mode):
    """Whether `qmv_rows` covers an `[N, K]` weight quantized this way: where stock runs qmv_fast for one row."""
    return (mode == "affine" and bits in _QMV_ROWS_BITS and group_size in _QMV_ROWS_GROUP_SIZES and N > 0
            and N % 8 == 0 and K > 0 and K % (32 * _qmv_rows_values(bits)[0]) == 0 and N * K * bits // 8 < 1 << 31)


def qmv_rows_inputs(x, bits):
    """Each row's prescaled inputs and input sums as qmv_fast forms them, for `qmv_rows` over several weights of x."""
    (M, K), (values, products) = x.shape, _qmv_rows_values(bits)
    return tuple(_qmv_rows_inputs_kernel()(
        inputs = [x], template = [("T", x.dtype), ("BITS", bits)],
        grid = (K // values, M, 1), threadgroup = (min(256, K // values), 1, 1),
        output_shapes = [(M, K // values * products), (M, K // values)], output_dtypes = [mx.float32, mx.float32]))


def _packed_qmv_allowed(kind, x, n, group_size, bits):
    from . import inference

    key = (x.dtype, group_size, bits, (n, x.shape[-1] * bits // 32))
    return record_packed_launch(_qmv_rows_kernel, kind, x.size // x.shape[-1], n, x.dtype, group_size, bits,
                                verdicts = inference._packing_cache(inference._QMV_ROWS_LAYOUTS), keys = (key,))


def qmv_rows(x, w, scales, biases, group_size, bits, inputs = None, staged = False, *, record = True):
    """Without scales, w is `lane_pack`'s layout; x has at most `qmv_rows_most(kind)` rows."""
    kind = "prepared" if inputs is not None else "staged" if staged else "inline"
    if scales is None and record and not _packed_qmv_allowed(kind, x, w.shape[0], group_size, bits):
        return None
    return _qmv_rows_kernel(kind, scales is None)(
        inputs = [*([x] if inputs is None else inputs), w, *(() if scales is None else (scales, biases))],
        **_qmv_rows_launch(x.shape[:-1], w.shape[0], x.dtype, group_size, bits, staged,
                           kind == "inline" and scales is not None))[0]


def _qmv_narrow(M, dtype, group_size, bits):
    return bits == 8 and group_size == 64 and dtype == mx.bfloat16 and (M == 4 or nax._nax_gpu())


@functools.lru_cache(maxsize = 256)
def _qmv_rows_launch(leading, N, dtype, group_size, bits, staged, inline = True):
    M = math.prod(leading)
    groups = -(-M // QMV_ROWS_MAX)
    prefetch = False
    if N % 16:
        simdgroups = 2
    elif staged or N % 32:
        simdgroups = 4
    elif M in (3, 4) and _qmv_narrow(M, dtype, group_size, bits):
        simdgroups = 2
        # The larger dense projections benefit from early loads. Keep the vocabulary head on its usual schedule.
        prefetch = inline and M == 4 and 4096 <= N <= 8192 and nax._nax_gpu()
    else:
        simdgroups = 8
    return dict(template = [("T", dtype), ("M", M), ("ROWS", -(-M // groups)), ("GROUPS", groups), ("GS", group_size),
                            ("BITS", bits), ("PREFETCH", prefetch)],
                grid = (32, N // 4 * groups, 1), threadgroup = (32, simdgroups, 1),
                output_shapes = [(*leading, N)], output_dtypes = [dtype])



_FP_QMV_ROWS = """
template <typename T, int GS, int BITS, int TILE, bool CONTIGUOUS>
METAL_FUNC void fp_qmv_rows(
    const device T* x, const constant int* shape, const constant int64_t* xs,
    const device uint* w, const constant int64_t* ws,
    const device uchar* s, const constant int64_t* ss,
    device T* y, int K, int N, int n, int lane, uint first, uint row_count) {
  // Match the native dot's contraction while rounding the scaled partial before adding it.
  #pragma clang fp contract(off)
  constexpr int V = 64 / BITS, STEP = 32 * V;
  const int64_t x_col = CONTIGUOUS ? 1 : xs[2], w_col = CONTIGUOUS ? 1 : ws[1];
  const int64_t s_col = CONTIGUOUS ? 1 : ss[1];
  const int64_t w_row = CONTIGUOUS ? K * BITS / 32 : ws[0], s_row = CONTIGUOUS ? K / GS : ss[0];
  w += n * w_row + 2 * lane * w_col;
  s += n * s_row + lane / (GS / V) * s_col;
  const device T* rows[TILE];
  UNROLL for (int r = 0; r < TILE; ++r) {
    const uint row = min(first + r, row_count - 1);
    rows[r] = x + (CONTIGUOUS ? row * K : row / shape[1] * xs[0] + row % shape[1] * xs[1])
                  + lane * V * x_col;
  }
  float accum[TILE][4] = {};
  float values[TILE][V];
  Terms<float, V, BITS> terms;
  for (int k = 0; k < K; k += STEP) {
    UNROLL for (int r = 0; r < TILE; ++r) {
      if constexpr (CONTIGUOUS) load_vector<T, float, V>(rows[r], values[r]);
      else UNROLL for (int v = 0; v < V; ++v) values[r][v] = rows[r][v * x_col];
      rows[r] += STEP * x_col;
    }
    UNROLL for (int o = 0; o < 4; ++o) {
      const device uint* codes = w + o * w_row;
      if constexpr (CONTIGUOUS) terms.load((const device uchar*)codes);
      else {
        UNROLL for (int j = 0; j < 2; ++j) {
          const uint word = codes[j * w_col];
          UNROLL for (int v = 0; v < V / 2; ++v)
            terms.t[j * (V / 2) + v] = Dequantize<BITS>{}(word >> (v * BITS));
        }
      }
      const float scale = dequantize_scale<float, GS>(s[o * s_row]);
      UNROLL for (int r = 0; r < TILE; ++r) accum[r][o] += scale * terms.dot(values[r]);
    }
    w += STEP * BITS / 32 * w_col;
    s += STEP / GS * s_col;
  }
  UNROLL for (int r = 0; r < TILE; ++r) {
    UNROLL for (int o = 0; o < 4; ++o) {
      const float sum = simd_sum(accum[r][o]);
      if (lane == o && first + r < row_count) y[(first + r) * N + n + o] = T(sum);
    }
  }
}
"""

_FP_QMV_ROWS_BODY = """
  const int lane = thread_index_in_simdgroup;
  int n = (threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup) * 4;
  const uint first = threadgroup_position_in_grid.z * TILE, rows = x_shape[0] * x_shape[1];
  const int K = x_shape[2];
  const device uint* w;
  const device uchar* s;
  const constant int64_t *ws, *ss;
  device T* y;
  int N;
  SELECT
  const bool contiguous = x_strides[2] == 1 && (x_shape[1] == 1 || x_strides[1] == K)
      && (x_shape[0] == 1 || x_strides[0] == x_shape[1] * K)
      && ws[1] == 1 && ws[0] == K * BITS / 32 && ss[1] == 1 && ss[0] == K / GS;
  if (contiguous)
    fp_qmv_rows<T, GS, BITS, TILE, true>(x, x_shape, x_strides, w, ws, s, ss, y, K, N, n, lane, first, rows);
  else
    fp_qmv_rows<T, GS, BITS, TILE, false>(x, x_shape, x_strides, w, ws, s, ss, y, K, N, n, lane, first, rows);
"""


@functools.cache
def _fp_qmv_rows_kernel(header, count):
    select = []
    for i in range(count):
        bind = f"w = w{i}; ws = w{i}_strides; s = s{i}; ss = s{i}_strides; y = y{i}; N = w{i}_shape[0];"
        select.append(f"if (n < w{i}_shape[0]) {{ {bind} }} else {{ n -= w{i}_shape[0];" if i + 1 < count else bind)
    select.extend("}" for _ in range(count - 1))
    return mx.fast.metal_kernel(
        name = f"unsloth_fp_qmv_rows_{count}",
        input_names = ["x", *(f"{name}{i}" for i in range(count) for name in ("w", "s"))],
        output_names = [f"y{i}" for i in range(count)],
        header = header + _FP_QMV_ROWS,
        source = _FP_QMV_ROWS_BODY.replace("SELECT", "\n  ".join(select)),
        ensure_row_contiguous = False,
    )


@functools.lru_cache(maxsize = 256)
def _fp_qmv_rows_launch(header, shape, dtype, widths, group_size, bits, tiled):
    batch, length, _ = shape
    rows = batch * length
    tile = 4 if tiled and rows >= 7 else rows
    kernel = _fp_qmv_rows_kernel(header, len(widths))
    return functools.partial(
        kernel, template = [("T", dtype), ("BITS", bits), ("GS", group_size), ("TILE", tile)],
        grid = (64, sum(widths) // 8, -(-rows // tile)), threadgroup = (64, 1, 1),
        output_shapes = [(batch, length, n) for n in widths], output_dtypes = [dtype] * len(widths),
    )


def fp_qmv_rows(x, weights, group_size, bits, header, *, tiled):
    launch = _fp_qmv_rows_launch(header, x.shape, x.dtype, tuple(w.shape[0] for w, _ in weights), group_size, bits, tiled)
    return launch(inputs = [x, *itertools.chain.from_iterable(weights)])



@functools.cache
def compile_fp_qmv_rows(header, group_size, bits, tiled):
    # Stock shapes are passed as metadata, so these tiny matrices warm the same pipelines as the real projections.
    k = 2048 // bits
    weight = (mx.zeros((16, k * bits // 32), mx.uint32), mx.zeros((16, k // group_size), mx.uint8))
    counts = range(1, 5) if tiled else (1,)
    rows = range(2, 7 if tiled else 9)
    mx.eval([fp_qmv_rows(mx.zeros((1, m, k), mx.bfloat16), (weight,) * count, group_size, bits, header, tiled = tiled)
             for m, count in itertools.product(rows, counts)])


def qmv_rows_most(kind):
    return QMV_ROWS_STAGED_MAX if kind == "staged" else QMV_ROWS_MAX


def qmv_rows_args(x, bits, kind):
    return qmv_rows_inputs(x, bits) if kind == "prepared" else None, kind == "staged"


@functools.cache
def compile_qmv_rows(dtype, group_size, bits):
    """Build every kind of `qmv_rows` for every row count of `dtype` inputs and these weights, on a tiny weight."""
    K = 32 * _qmv_rows_values(bits)[0]
    w, scales, biases = mx.quantize(mx.zeros((8, K), dtype = dtype), group_size = group_size, bits = bits)
    x = mx.zeros((QMV_ROWS_STAGED_MAX, K), dtype = dtype)
    mx.eval([qmv_rows(x[:M], w, scales, biases, group_size, bits, *qmv_rows_args(x[:M], bits, kind))
             for kind in QMV_ROWS_KINDS for M in range(1, qmv_rows_most(kind) + 1)])
    if _qmv_narrow(4, dtype, group_size, bits):
        weight = mx.quantize(mx.zeros((4096, K), dtype = dtype), group_size = group_size, bits = bits)
        mx.eval(qmv_rows(x[:4], *weight, group_size, bits))


def qmv_rows_matches(x, w, scales, biases, group_size, bits, packed = None, *, kinds = QMV_ROWS_KINDS):
    """Check eligible readers in `kinds` bitwise against stock one-row calls, using `packed` if supplied."""
    native = mx.concatenate([mx.quantized_matmul(x[i:i + 1], w, scales, biases, transpose = True,
                                                 group_size = group_size, bits = bits) for i in range(x.shape[0])])
    weight = (w, scales, biases) if packed is None else (packed, None, None)
    options = {} if packed is None else {"record": False}
    return all(mx.array_equal(qmv_rows(x, *weight, group_size, bits, *qmv_rows_args(x, bits, kind), **options)
                              .view(mx.uint16), native.view(mx.uint16)).item()
               for kind in kinds if x.shape[0] <= qmv_rows_most(kind))


_QMV_ROWS_DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16}


def qmv_rows_probe(dtype, group_size, bits):
    """The (probe key, `probe_qmv_rows_*` name) of one kernel: probing all 24 at once outlasts the probe timeout on M1."""
    name = f"probe_qmv_rows_{next(k for k, v in _QMV_ROWS_DTYPES.items() if v == dtype)}_{group_size}_{bits}"
    layout = ":narrow_w4" if _qmv_narrow(4, dtype, group_size, bits) and not nax._nax_gpu() else ""
    return f"{QMV_ROWS_PROBE_KEY}{layout}:{name[len('probe_qmv_rows_'):]}", name


def qmv_rows_probe_passed(dtype, group_size, bits):
    key, function = qmv_rows_probe(dtype, group_size, bits)
    return nax.kernel_probe_passed(key, __name__, function, mx.metal.is_available)


def _probe_qmv_rows(dtype, group_size, bits):
    """Subprocess probe: every variant of one kernel, each row bitwise its one-row stock call."""
    # 72 and 80 outputs launch two and four simdgroups per staged threadgroup.
    for N in (72, 80):
        w = mx.random.normal((N, 1024), key = mx.random.key(group_size)) * 0.05
        w, scales, biases = mx.quantize(w.astype(dtype), group_size = group_size, bits = bits)
        for M in range(1, QMV_ROWS_STAGED_MAX + 1):
            x = mx.random.normal((M, 1024), key = mx.random.key(M)).astype(dtype)
            assert qmv_rows_matches(x, w, scales, biases, group_size, bits), (dtype, group_size, bits, N, M)
    if _qmv_narrow(4, dtype, group_size, bits):
        values = mx.random.normal((4096, 1024), key = mx.random.key(4))
        weight = mx.quantize(values.astype(dtype), group_size = group_size, bits = bits)
        assert qmv_rows_matches(x[:4], *weight, group_size, bits, kinds = ("inline",))


def probe_qmv_rows():
    for dtype, group_size, bits in itertools.product(_QMV_ROWS_DTYPES.values(), _QMV_ROWS_GROUP_SIZES, _QMV_ROWS_BITS):
        _probe_qmv_rows(dtype, group_size, bits)


def __getattr__(name):  # `probe_qmv_rows_<dtype>_<group size>_<bits>`, the names `qmv_rows_probe` gives the probe runner
    dtype, _, rest = name.removeprefix("probe_qmv_rows_").partition("_")
    group_size, _, bits = rest.partition("_")
    if (name.startswith("probe_qmv_rows_") and dtype in _QMV_ROWS_DTYPES and group_size.isdigit() and bits.isdigit()
            and int(group_size) in _QMV_ROWS_GROUP_SIZES and int(bits) in _QMV_ROWS_BITS):
        return functools.partial(_probe_qmv_rows, _QMV_ROWS_DTYPES[dtype], int(group_size), int(bits))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def qmv_rows_sizes(rows, most):
    count = -(-rows // most)
    size, extra = divmod(rows, count)
    return [size + (i < extra) for i in range(count)]


@functools.cache
def qmv_rows_plan(rows, bits, tensor_units):
    _, products = _qmv_rows_values(bits)
    if tensor_units:
        # Staging amortizes its setup on a split of at least twelve low-bit rows.
        staged = bits <= 3 and min(qmv_rows_sizes(rows, QMV_ROWS_STAGED_MAX)) >= 12
    else:
        # Inline prescaling spills beyond 96 products per lane. Four-bit inputs need no prescaling.
        staged = bits != 4 and min(qmv_rows_sizes(rows, QMV_ROWS_MAX)) * products > 96
    kind = "staged" if staged else "inline"
    return qmv_rows_most(kind), kind


# Row-invariant small-row x @ W^T, within fp32 reordering of stock products.
LANE_QMM_MAX_ROWS = 32
_LANE_BITS = (2, 3, 4, 5, 6, 8)
_LANE_GROUP_SIZES = (32, 64, 128)
_LANE_SIMDGROUPS = 8

# A lane holds elements (fm, fn) and (fm, fn + 1) of each 8 x 8 simdgroup matrix.
_LANE_SIMD_ONE = """
    const int N = w_shape[0];
    const uint n0 = threadgroup_position_in_grid.y * (8 * CT);
"""
_LANE_SIMD_PROLOGUE = """
    constexpr int G = K / GS;
    constexpr int C8 = GS / 8;
    constexpr bool WIDE = sizeof(O) == 4;
    const int M = x_shape[0];
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 1) & 4) | ((lane & 1) << 1);
    const uint nb = n0;
    const int mb = int(threadgroup_position_in_grid.z) * (8 * RT);
    const uint g0 = simd * RG / NSG, g1 = (simd + 1) * RG / NSG;
    float2 out[RT][CT];
    _Pragma("unroll") for (int r = 0; r < RT; ++r) _Pragma("unroll") for (int c = 0; c < CT; ++c) out[r][c] = float2(0.0f);
"""

# Accumulates the operand `offset + q`, which is exact: the code shifted under the offset's exponent.
_LANE_SIMD_WEIGHT = """
                    simdgroup_matrix<O, 8, 8> a;
                    if constexpr (WIDE) {
                        a.thread_elements()[0] = as_type<O>(OB(((p & 0xFFFFu) << SHIFT) | OFFSET_BITS));
                        a.thread_elements()[1] = as_type<O>(OB(((p >> 16) << SHIFT) | OFFSET_BITS));
                    } else {
                        const uint both = (p << SHIFT) | OFFSET_BITS;
                        a.thread_elements()[0] = as_type<O>(OB(both));
                        a.thread_elements()[1] = as_type<O>(OB(both >> 16));
                    }
"""
_LANE_SIMD_MMA = _LANE_SIMD_WEIGHT + """                    _Pragma("unroll") for (int r = 0; r < RT; ++r) {
                        simdgroup_matrix<O, 8, 8> b;
                        b.thread_elements()[0] = O(xa[r][i]);
                        b.thread_elements()[1] = O(xb[r][i]);
                        simdgroup_multiply_accumulate(acc[r][c], a, b, acc[r][c]);
                    }
"""

_LANE_SIMD_ACCUMULATE = """
            _Pragma("unroll") for (int c = 0; c < CT; ++c) {
                const float px = fma(-OFFSET, sum[r].x, acc[r][c].thread_elements()[0]);
                const float py = fma(-OFFSET, sum[r].y, acc[r][c].thread_elements()[1]);
                out[r][c].x = fma(s[c], px, fma(bias[c], sum[r].x, out[r][c].x));
                out[r][c].y = fma(s[c], py, fma(bias[c], sum[r].y, out[r][c].y));
            }
"""

_LANE_SIMD_FOLD = """
        _Pragma("unroll") for (int r = 0; r < RT; ++r) {   // the lanes sharing fn differ in the fm bits of the lane index
            sum[r] += float2(simd_shuffle_xor(sum[r].x, 2), simd_shuffle_xor(sum[r].y, 2));
            sum[r] += float2(simd_shuffle_xor(sum[r].x, 4), simd_shuffle_xor(sum[r].y, 4));
            sum[r] += float2(simd_shuffle_xor(sum[r].x, 16), simd_shuffle_xor(sum[r].y, 16));""" + _LANE_SIMD_ACCUMULATE + """        }
"""

_LANE_SIMD_INPUT_SUMS_FOLD = """
        _Pragma("unroll") for (int r = 0; r < RT; ++r) {
            int first = min(mb + r * 8 + int(fn), M - 1);
            int second = min(mb + r * 8 + int(fn) + 1, M - 1);
            sum[r] = float2(sums[first * G + g], sums[second * G + g]);
""" + _LANE_SIMD_ACCUMULATE + """        }
"""

_LANE_G32_CODE_PAIRS = """
            const device uchar* src = cols[c] + ulong(g) * (4 * BITS) + (fn / 2) * BITS;
            uint lo, hi;
            if constexpr (BITS == 3) {
                const uchar3 bytes = *(const device packed_uchar3*)src;
                lo = uint(bytes.x) | (uint(bytes.y) << 8) | (uint(bytes.z) << 16);
                hi = lo >> 12;
            } else {
                lo = as_type<uint>(uchar4(*(const device packed_uchar4*)src));
                const uint end = BITS == 5 ? uint(src[4]) : uint(((const device ushort*)src)[2]);
                hi = (lo >> (4 * BITS)) | (end << (32 - 4 * BITS));
            }
            constexpr int STEPS = BITS == 3 ? 4 : 2;
            constexpr uint HALF_MASK = (1u << (STEPS * BITS)) - 1;
            uint blocks[C8 / STEPS];
            _Pragma("unroll") for (int part = 0; part < C8 / STEPS; ++part) {
                const int shift = part * STEPS * BITS;
                blocks[part] = ((lo >> shift) & HALF_MASK) | ((hi >> shift) << 16);
            }
"""
_LANE_G32_PAIR = "(blocks[t / STEPS] >> ((t % STEPS) * BITS)) & (MASK * 0x10001u)"

# Chunk t's position j is k = j * GS / 8 + t.
_LANE_GENERIC_CODES = """\
            uint word[WORDS];
            const device U* src = (const device U*)(cols[c] + (ulong(g) * GS + fn * C8) * BITS / 8);
            _Pragma("unroll") for (int i = 0; i < WORDS; ++i) word[i] = 0u;
            _Pragma("unroll") for (int i = 0; i < SPAN_BITS / (8 * int(sizeof(U))); ++i) {
                const int bit = i * 8 * int(sizeof(U));
                word[bit >> 5] |= uint(src[i]) << (bit & 31);
            }
            _Pragma("unroll") for (int t = 0; t < C8; ++t) {
                uint q[2];
                _Pragma("unroll") for (int e = 0; e < 2; ++e) {
                    const int bit = (e * C8 + t) * BITS;
                    q[e] = word[bit >> 5] >> (bit & 31);
                    if ((bit & 31) + BITS > 32) q[e] |= word[(bit >> 5) + 1] << (32 - (bit & 31));
                    q[e] &= MASK;
                }
                pair[c][t] = q[0] | (q[1] << 16);
            }
"""

_LANE_GENERIC_ROWS = """    const device T* rows[RT][2];
    _Pragma("unroll") for (int r = 0; r < RT; ++r) {   // rows past M read the last one and are never stored
        rows[r][0] = x + ulong(min(mb + r * 8 + int(fn), M - 1)) * K + fm * C8;
        rows[r][1] = x + ulong(min(mb + r * 8 + int(fn) + 1, M - 1)) * K + fm * C8;
    }
"""
_LANE_GENERIC_ACTIVATIONS = """            vec<T, 4> xa[RT], xb[RT];
            _Pragma("unroll") for (int r = 0; r < RT; ++r) {
                xa[r] = *(const device vec<T, 4>*)(rows[r][0] + g * GS + t0);
                xb[r] = *(const device vec<T, 4>*)(rows[r][1] + g * GS + t0);
                _Pragma("unroll") for (int i = 0; i < 4; ++i) sum[r] += float2(float(xa[r][i]), float(xb[r][i]));
            }
"""
_LANE_GENERIC_COLS = """    const device uchar* cols[CT];
    _Pragma("unroll") for (int c = 0; c < CT; ++c) cols[c] = (const device uchar*)w + ulong(nb + c * 8 + fm) * ROW_BYTES;

"""
_LANE_PAIRED_COLS = """    const device uint* cols[CT];
    _Pragma("unroll") for (int c = 0; c < CT; ++c)
        cols[c] = (const device uint*)w + ulong(nb + c * 8 + fm) * (K / CPW) + (fn >> 1) * WN;

"""
_LANE_PAIRED_LOAD = """            const device uint* src = cols[c] + ulong(g) * (GS / CPW);
            if (WN == 4) { const uint4 v = *(const device uint4*)src; word[c][0] = v.x; word[c][1] = v.y; word[c][2] = v.z; word[c][3] = v.w; }
            else if (WN == 2) { const uint2 v = *(const device uint2*)src; word[c][0] = v.x; word[c][1] = v.y; }
            else _Pragma("unroll") for (int i = 0; i < WN; ++i) word[c][i] = src[i];
"""
_LANE_SCALE = "scales[ulong(nb + c * 8 + fm) * G + g]"
_LANE_BIAS = "biases[ulong(nb + c * 8 + fm) * G + g]"

def _lane_generic_loop(cols, load, scale, bias):
    return """
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int SPAN_BITS = GS / 4 * BITS;
    constexpr int WORDS = (SPAN_BITS + 31) / 32 + 1;
    constexpr ulong ROW_BYTES = ulong(K) * BITS / 8;
""" + _LANE_GENERIC_ROWS + cols + """    for (uint g = g0; g < g1; ++g) {
        uint pair[CT][C8];   // chunk t's two codes of a column: position fn low, fn + 1 high
        float s[CT], bias[CT];
        _Pragma("unroll") for (int c = 0; c < CT; ++c) {
""" + load + """\
            s[c] = float(""" + scale + """);
            bias[c] = float(""" + bias + """);
        }
        simdgroup_matrix<float, 8, 8> acc[RT][CT];
        float2 sum[RT];
        _Pragma("unroll") for (int r = 0; r < RT; ++r) {
            sum[r] = float2(0.0f);
            _Pragma("unroll") for (int c = 0; c < CT; ++c) acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        _Pragma("unroll") for (int t0 = 0; t0 < C8; t0 += 4) {
""" + _LANE_GENERIC_ACTIVATIONS + """            _Pragma("unroll") for (int i = 0; i < 4; ++i) {
                _Pragma("unroll") for (int c = 0; c < CT; ++c) {
                    const uint p = pair[c][t0 + i];
""" + _LANE_SIMD_MMA + """
                }
            }
        }
""" + _LANE_SIMD_FOLD + """
    }
"""


_LANE_GENERIC_LOOP = _lane_generic_loop(_LANE_GENERIC_COLS, _LANE_GENERIC_CODES, _LANE_SCALE, _LANE_BIAS)


_LANE_SIMD_BYTE_CODES = """
            const uint4 words = uint4(*(const device packed_uint4*)(cols[c] + ulong(g) * GS + fn * C8));
            _Pragma("unroll") for (int t = 0; t < C8; ++t) {
                const int shift = (t % 4) * 8;
                pair[c][t] = ((words[t / 4] >> shift) & 255u)
                           | (((words[2 + t / 4] >> shift) & 255u) << 16);
            }
"""
# The second tile broadcasts its only live activation row.
def _lane_one_row(loop):
    return (loop
            .replace("ulong(min(mb + r * 8 + int(fn), M - 1))", "ulong(r == 1 ? 8 : fn)")
            .replace("x + ulong(min(mb + r * 8 + int(fn) + 1, M - 1)) * K + fm * C8",
                     "r == 1 ? rows[r][0] : rows[r][0] + K")
            .replace("xb[r] = *(const device vec<T, 4>*)", "xb[r] = r == 1 ? xa[r] : *(const device vec<T, 4>*)"))


_LANE_SIMD_ONE_ROW_LOOP = _lane_one_row(_lane_generic_loop(_LANE_GENERIC_COLS, _LANE_SIMD_BYTE_CODES, _LANE_SCALE, _LANE_BIAS))

# 2- and 4-bit codes: one shift and mask of a word gives codes i and i + H, for j = fn and fn + 1.
_LANE_PAIRED_HEAD = """
    constexpr int CPW = 32 / BITS;
    constexpr int H = CPW / 2;
    constexpr int SPAN = GS / 4;
    constexpr int WN = SPAN / CPW;
    constexpr uint MASK2 = ((1u << BITS) - 1u) * 0x10001u;"""
_LANE_PAIRED_ROWS = """
    const uint xoff = (fm >> 1) * SPAN + H * (fm & 1);
    const device T* rows[RT][2];
    _Pragma("unroll") for (int r = 0; r < RT; ++r) {   // rows past M read the last one and are never stored
        rows[r][0] = x + ulong(min(mb + r * 8 + int(fn), M - 1)) * K + xoff;
        rows[r][1] = x + ulong(min(mb + r * 8 + int(fn) + 1, M - 1)) * K + xoff;
    }
"""
def _lane_paired_group(cols, load, scale, bias):
    return cols + """    for (uint g = g0; g < g1; ++g) {
        uint word[CT][WN];
        float s[CT], bias[CT];
        _Pragma("unroll") for (int c = 0; c < CT; ++c) {
""" + load + """            s[c] = float(""" + scale + """);
            bias[c] = float(""" + bias + """);
        }
        simdgroup_matrix<float, 8, 8> acc[RT][CT];
        float2 sum[RT];
        _Pragma("unroll") for (int r = 0; r < RT; ++r) {
            sum[r] = float2(0.0f);
            _Pragma("unroll") for (int c = 0; c < CT; ++c) acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
"""
_LANE_PAIRED_INPUT_SUM = """
                _Pragma("unroll") for (int i = 0; i < H; ++i) sum[r] += float2(float(xa[r][i]), float(xb[r][i]));
"""


_LANE_PAIRED_GROUP = _lane_paired_group(_LANE_PAIRED_COLS, _LANE_PAIRED_LOAD, _LANE_SCALE, _LANE_BIAS)


_LANE_PAIRED_ACTIVATIONS = """            vec<T, H> xa[RT], xb[RT];
            _Pragma("unroll") for (int r = 0; r < RT; ++r) {
                xa[r] = *(const device vec<T, H>*)(rows[r][0] + g * GS + CPW * wi);
                xb[r] = *(const device vec<T, H>*)(rows[r][1] + g * GS + CPW * wi);""" + _LANE_PAIRED_INPUT_SUM + """            }
"""
_LANE_PAIRED_CODES = """            _Pragma("unroll") for (int i = 0; i < H; ++i) {
                _Pragma("unroll") for (int c = 0; c < CT; ++c) {
                    const uint p = (word[c][wi] >> (BITS * i)) & MASK2;
"""
_LANE_PAIRED_TAIL = """\
        _Pragma("unroll") for (int wi = 0; wi < WN; ++wi) {
""" + _LANE_PAIRED_ACTIVATIONS + _LANE_PAIRED_CODES + _LANE_SIMD_MMA + """
                }
            }
        }
""" + _LANE_SIMD_FOLD + """
    }
"""
_LANE_PAIRED_LOOP = _LANE_PAIRED_HEAD + _LANE_PAIRED_ROWS + _LANE_PAIRED_GROUP + _LANE_PAIRED_TAIL

_LANE_PAIRED_HALF_LOOP = ("""
    constexpr int H = 4;
    constexpr uint MASK2 = 0x00030003u;
    const uint xoff = (fm >> 1) * 8 + H * (fm & 1);
    const device T* rows[RT][2];
    _Pragma("unroll") for (int r = 0; r < RT; ++r) {
        rows[r][0] = x + ulong(min(mb + r * 8 + int(fn), M - 1)) * K + xoff;
        rows[r][1] = x + ulong(min(mb + r * 8 + int(fn) + 1, M - 1)) * K + xoff;
    }
    const device ushort* cols[CT];
    _Pragma("unroll") for (int c = 0; c < CT; ++c)
        cols[c] = (const device ushort*)w + ulong(nb + c * 8 + fm) * (K / 8) + (fn >> 1);

    for (uint g = g0; g < g1; ++g) {
        uint word[CT];
        float s[CT], bias[CT];
        _Pragma("unroll") for (int c = 0; c < CT; ++c) {
            const uint raw = uint(cols[c][ulong(g) * 4]);
            word[c] = (raw & 0xFFu) | ((raw & 0xFF00u) << 8);
            s[c] = float(""" + _LANE_SCALE + """);
            bias[c] = float(""" + _LANE_BIAS + """);
        }
        simdgroup_matrix<float, 8, 8> acc[RT][CT];
        float2 sum[RT];
        _Pragma("unroll") for (int r = 0; r < RT; ++r) {
            sum[r] = float2(0.0f);
            _Pragma("unroll") for (int c = 0; c < CT; ++c) acc[r][c] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        vec<T, 4> xa[RT], xb[RT];
        _Pragma("unroll") for (int r = 0; r < RT; ++r) {
            xa[r] = *(const device vec<T, 4>*)(rows[r][0] + g * 32);
            xb[r] = *(const device vec<T, 4>*)(rows[r][1] + g * 32);
            _Pragma("unroll") for (int i = 0; i < 4; ++i) sum[r] += float2(float(xa[r][i]), float(xb[r][i]));
        }
        _Pragma("unroll") for (int i = 0; i < 4; ++i) {
            _Pragma("unroll") for (int c = 0; c < CT; ++c) {
                const uint p = (word[c] >> (2 * i)) & MASK2;
""" + _LANE_SIMD_MMA + """
            }
        }
""" + _LANE_SIMD_FOLD + """
    }
""")

def _lane_table_loop(loop, rows, activations, at):
    """`loop` reading `_LANE_TABLE_SOURCE`'s table and sums, one of each for every eight rows, in place of x."""
    for old, new in (
        (rows, ""), (activations, ""), ("            sum[r] = float2(0.0f);\n", ""),
        ("        float2 sum[RT];\n", """
        const device vec<T, 2>* pairs[RT];
        float2 sum[RT];
        _Pragma("unroll") for (int r = 0; r < RT; ++r) {
            const uint block = (mb / 8 + r) * G + g;
            pairs[r] = (const device vec<T, 2>*)(table + (block * 32 + lane) * (GS / 4));
            sum[r] = *(const device float2*)(sums + block * 8 + fn);
        }
"""),
        (_LANE_SIMD_FOLD, '        _Pragma("unroll") for (int r = 0; r < RT; ++r) {' + _LANE_SIMD_ACCUMULATE + "        }\n"),
        ("xa[r][i]", f"pairs[r][{at} + i].x"), ("xb[r][i]", f"pairs[r][{at} + i].y"),
    ):
        if loop.count(old) != 1:
            raise ValueError(f"a lane loop needs one {old!r}")
        loop = loop.replace(old, new)
    return loop


_LANE_TABLE_LOOP = _lane_table_loop(_LANE_PAIRED_LOOP, _LANE_PAIRED_ROWS, _LANE_PAIRED_ACTIVATIONS, "wi * H")
_LANE_GENERIC_TILED_TABLE_LOOP = _lane_table_loop(_LANE_GENERIC_LOOP, _LANE_GENERIC_ROWS, _LANE_GENERIC_ACTIVATIONS, "t0")

# One tile reads generic codes faster a column at a time.
_LANE_GENERIC_TABLE_CODES = """\
            uint rw[RAW_WORDS];
            const device U* src = (const device U*)(cols[c] + (ulong(g) * GS + fn * C8) * BITS / 8);
            if constexpr (sizeof(U) == 4) {
                _Pragma("unroll") for (int i = 0; i < RAW_WORDS; ++i) rw[i] = src[i];
            } else {
                _Pragma("unroll") for (int i = 0; i < RAW_WORDS; ++i) rw[i] = 0u;
                _Pragma("unroll") for (int i = 0; i < U_COUNT; ++i) {
                    const int bit = i * 8 * int(sizeof(U));
                    rw[bit >> 5] |= uint(src[i]) << (bit & 31);
                }
            }
"""

_LANE_GENERIC_TABLE_PAIR = """\
                const int b0 = t * BITS, w0i = b0 >> 5, sh0 = b0 & 31;
                uint q0 = rw[w0i] >> sh0;
                if (sh0 + BITS > 32) q0 |= rw[w0i + 1] << (32 - sh0);
                const int b1 = (C8 + t) * BITS, w1i = b1 >> 5, sh1 = b1 & 31;
                uint q1 = rw[w1i] >> sh1;
                if (sh1 + BITS > 32) q1 |= rw[w1i + 1] << (32 - sh1);
                const uint p = (q0 & MASK) | ((q1 & MASK) << 16);
"""

def _lane_generic_table_loop(cols, load, scale, bias, pair):
    return """
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int SPAN_BITS = GS / 4 * BITS;
    constexpr int RAW_WORDS = (SPAN_BITS + 31) / 32;
    constexpr int U_COUNT = SPAN_BITS / (8 * int(sizeof(U)));
    constexpr ulong ROW_BYTES = ulong(K) * BITS / 8;
""" + cols + """    for (uint g = g0; g < g1; ++g) {
        const device bfloat2* pairs = (const device bfloat2*)(table + (g * 32 + lane) * (GS / 4));
        bfloat2 xv[C8];
        _Pragma("unroll") for (int t = 0; t < C8; ++t) xv[t] = pairs[t];
        const float2 sum0 = *(const device float2*)(sums + g * 8 + fn);
        _Pragma("unroll") for (int c = 0; c < CT; ++c) {
""" + load + """\
            const float sc = float(""" + scale + """);
            const float bi = float(""" + bias + """);
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            _Pragma("unroll") for (int t = 0; t < C8; ++t) {
""" + pair + _LANE_SIMD_WEIGHT + """                simdgroup_matrix<O, 8, 8> b;
                b.thread_elements()[0] = O(xv[t].x);
                b.thread_elements()[1] = O(xv[t].y);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            const float px = fma(-OFFSET, sum0.x, acc.thread_elements()[0]);
            const float py = fma(-OFFSET, sum0.y, acc.thread_elements()[1]);
            out[0][c].x = fma(sc, px, fma(bi, sum0.x, out[0][c].x));
            out[0][c].y = fma(sc, py, fma(bi, sum0.y, out[0][c].y));
        }
    }
"""


_LANE_GENERIC_TABLE_LOOP = _lane_generic_table_loop(_LANE_GENERIC_COLS, _LANE_GENERIC_TABLE_CODES, _LANE_SCALE, _LANE_BIAS, _LANE_GENERIC_TABLE_PAIR)


# Rows as the lanes of each eight-row tile take them, two to a lane, and their group sums; PAIR makes the two values.
_LANE_TABLE_SOURCE = """
    #pragma clang fp contract(off) reassociate(off)
    const uint group = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup, tile = threadgroup_position_in_grid.y;
    if (group >= K / GS) return;
    const uint lane = thread_index_in_simdgroup;
    const uint inner = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint row = ((lane >> 1) & 4) | ((lane & 1) << 1);
    const uint col = group * GS + GS / 4 * (inner >> 1) + H * (inner & 1), block = tile * (K / GS) + group;
    const uint2 rows = min(tile * 8 + uint2(row, row + 1), uint(M - 1));
    float2 sum = 0;
    for (uint j = 0; j < GS / 8; ++j) {
        const uint2 index = rows * K + col + 2 * H * (j / H) + j % H;
        const vec<T, 2> pair = PAIR;
        *(device vec<T, 2>*)(table + (block * 32 + lane) * (GS / 4) + 2 * j) = pair;
        sum += float2(pair);
    }
    sum += float2(simd_shuffle_xor(sum.x, 2), simd_shuffle_xor(sum.y, 2));
    sum += float2(simd_shuffle_xor(sum.x, 4), simd_shuffle_xor(sum.y, 4));
    sum += float2(simd_shuffle_xor(sum.x, 16), simd_shuffle_xor(sum.y, 16));
    if (inner == 0) *(device float2*)(sums + block * 8 + row) = sum;
"""

_LANE_SIMD_EPILOGUE = """
    if (NSG > 1) {
        threadgroup float2 partials[RT * CT * NSG * 32];
        _Pragma("unroll") for (int i = 0; i < RT * CT; ++i) partials[(i * NSG + simd) * 32 + lane] = out[i / CT][i % CT];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        _Pragma("unroll") for (int i = 0; i < RT * CT; ++i) {
            float2 total = partials[i * NSG * 32 + lane];
            for (int p = 1; p < NSG; ++p) total += partials[(i * NSG + p) * 32 + lane];
            out[i / CT][i % CT] = total;
        }
    }
    _Pragma("unroll") for (int r = 0; r < RT; ++r) {
        const int m = mb + r * 8 + int(fn);
        _Pragma("unroll") for (int c = 0; c < CT; ++c) {
            if (m < M) y[ulong(m) * N + nb + c * 8 + fm] = Y(out[r][c].x);
            if (m + 1 < M) y[ulong(m + 1) * N + nb + c * 8 + fm] = Y(out[r][c].y);
        }
    }
"""


_LANE_SIMD_ONE_ROW_EPILOGUE = """
    threadgroup float2 partials[RT * CT * NSG * 32];
    _Pragma("unroll") for (int i = 0; i < RT * CT; ++i)
        partials[(i * NSG + simd) * 32 + lane] = out[i / CT][i % CT];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;
    _Pragma("unroll") for (int r = 0; r < RT; ++r)
        _Pragma("unroll") for (int c = 0; c < CT; ++c) {
            if (r == 1 && fn != 0) continue;
            const int i = r * CT + c;
            float2 total = partials[i * NSG * 32 + lane];
            for (int p = 1; p < NSG; ++p) total += partials[(i * NSG + p) * 32 + lane];
            const int m = r * 8 + fn;
            y[ulong(m) * N + nb + c * 8 + fm] = Y(total.x);
            if (r == 0) y[ulong(m + 1) * N + nb + c * 8 + fm] = Y(total.y);
        }
"""

# Destination layout: element i of lane l is column c0 + i % 4 + 16 * (i / 8), row r0 + 8 * (i / 4 % 2).
_LANE_TENSOR_ONE = """
    const int N = w_shape[0];
    const uint n0 = threadgroup_position_in_grid.y * 32;
"""
_LANE_TENSOR_CODES = """    tensor<device W, dextents<int, 2>, tensor_inline> b(
        (device uchar*)w + ulong(n0) * K * BITS / 8, dextents<int, 2>{K, 32}, array<int, 2>{1, K});
"""
_LANE_PACKED_CODES = """    constexpr int CB = GS * BITS / 8, BLOCK = 32 * CB + 64 * int(sizeof(T)), C = BLOCK / CB;
    const device uchar* wt = (const device uchar*)w + ulong(n0 / 32) * G * BLOCK;
    tensor<device W, dextents<int, 2>, tensor_inline> b((device uchar*)wt, dextents<int, 2>{GS, C * G}, array<int, 2>{1, GS});
"""
_LANE_HEAD_TEMPLATE = """
    constexpr int G = K / GS;
    using W = metal::conditional_t<BITS == 4, uint4b_format, uchar>;
    const int M = x_shape[XT];
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint c0 = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
    const uint r0 = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    // Dynamic row extents keep each tile's reads within M. XT: x is [K, M], a group's rows one run.
    const int m0 = min(M, 16), m1 = RT > 1 ? max(M - 16, 1) : 1;
    auto a0 = tensor((device T*)x, dextents<int, 2>{XT ? m0 : K, XT ? K : m0}, array<int, 2>{1, XT ? M : K});
    auto a1 = tensor((device T*)x + (RT > 1 ? 16 * (XT ? 1 : K) : 0), dextents<int, 2>{XT ? m1 : K, XT ? K : m1},
                     array<int, 2>{1, XT ? M : K});
    const int xk = XT ? 0 : GS, xm = XT ? GS : 0;   // a group's step along each axis of x
WEIGHT_TENSOR    constexpr auto desc = matmul2d_descriptor(16, 32, GS, bool(XT), true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto a_first = a0.slice(0, 0);
    auto b_first = b.template slice<GS, 32>(0, 0);
    using P = decltype(op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_first)>, metal::remove_addrspace_t<decltype(b_first)>, float>());
    P p;
    float out[RT][16];
    for (int t = 0; t < RT; ++t) for (int i = 0; i < 16; ++i) out[t][i] = 0.0f;
    decltype(sums) xs[RT][2];   // rows r0 and r0 + 8 of each tile
    for (int t = 0; t < RT; ++t)
        for (int h = 0; h < 2; ++h) xs[t][h] = sums + ulong(min(16 * t + int(r0) + 8 * h, M - 1)) * G;
"""
_LANE_TENSOR_HEAD = _LANE_HEAD_TEMPLATE.replace("WEIGHT_TENSOR", _LANE_TENSOR_CODES)
_LANE_PACKED_HEAD = _LANE_HEAD_TEMPLATE.replace("WEIGHT_TENSOR", _LANE_PACKED_CODES)
_LANE_PACKED_HEAD_16 = _LANE_PACKED_HEAD.replace(
    "const int M = x_shape[XT];",
    "constexpr int M = 16;",
)
_LANE_TENSOR_FOLD = """
            for (int t = 0; t < RT; ++t) {
                if (t == 0) { auto as = a0.slice(int(g) * xk, int(g) * xm); op.run(as, bs, p); }
                else { auto as = a1.slice(int(g) * xk, int(g) * xm); op.run(as, bs, p); }
                for (int h = 0; h < H; ++h) {
                    if (16 * t + int(r0) + 8 * h >= M) continue;
                    const float sum = xs[t][h][g];
                    for (int k = 0; k < 8; ++k) {
                        const int i = (k & 3) + 4 * h + 8 * (k >> 2);
                        out[t][i] = fma(sv[k], p[i], fma(cv[k], sum, out[t][i]));
                    }
                }
            }
"""
_LANE_SLICES_LOOP = """
    const device T* sp = scales + ulong(n0 + c0) * G;
    const device T* bp = biases + ulong(n0 + c0) * G;
    threadgroup float partials[(NSG > 1 ? NSG - 1 : 1) * 16 * 32];
    const uint g0 = ILV ? simd : simd * RG / NSG, g1 = ILV ? uint(RG) : (simd + 1) * RG / NSG, step = ILV ? NSG : 1;
    for (uint g = g0; g < g1; g += step) {
        float sv[8], cv[8];
        auto bs = b.template slice<GS, 32>(int(g * GS), 0);
        for (int j = 0; j < 8; ++j) {
            const uint col = (j & 3) + 16 * (j >> 2);
            sv[j] = float(sp[col * G + g]);
            cv[j] = float(bp[col * G + g]);
        }
""" + _LANE_TENSOR_FOLD + """
    }
"""
# Each round of CG groups has its scales and biases loaded one round ahead by the whole threadgroup.
_LANE_STAGED_LOOP = """
    constexpr int THREADS = 32 * NSG;
    constexpr int LOADS = (32 * CG / 4 + THREADS - 1) / THREADS;
    constexpr int ROUNDS = (RG + CG - 1) / CG;
    constexpr int BUF = 2 * 32 * CG;   // scales then biases, [group][column]
    constexpr int STAGE = 2 * BUF * int(sizeof(T)), PART = (NSG > 1 ? NSG - 1 : 1) * 16 * 32 * 4;
    threadgroup uint4 shared[((STAGE > PART ? STAGE : PART) + 15) / 16];
    threadgroup T* stage = (threadgroup T*)shared;
    threadgroup float* partials = (threadgroup float*)shared;
    const uint tid = simd * 32 + lane;
    const device T* srow = scales + ulong(n0) * G;
    const device T* brow = biases + ulong(n0) * G;
    vec<T, 4> rs[LOADS], rb[LOADS];
    auto load = [&](int c) {
        for (int i = 0; i < LOADS; ++i) {
            const int v = int(tid) + i * THREADS, r = v / (CG / 4), g = c * CG + v % (CG / 4) * 4;
            if (v < 32 * CG / 4 && g < RG) {
                rs[i] = *(const device vec<T, 4>*)(srow + ulong(r) * G + g);
                rb[i] = *(const device vec<T, 4>*)(brow + ulong(r) * G + g);
            }
        }
    };
    auto store = [&](int buf) {
        for (int i = 0; i < LOADS; ++i) {
            const int v = int(tid) + i * THREADS, r = v / (CG / 4), j = v % (CG / 4) * 4;
            if (v < 32 * CG / 4)
                for (int e = 0; e < 4; ++e) { stage[buf * BUF + (j + e) * 32 + r] = rs[i][e]; stage[buf * BUF + 32 * CG + (j + e) * 32 + r] = rb[i][e]; }
        }
    };
    load(0);
    for (int c = 0; c < ROUNDS; ++c) {
        const int buf = c & 1;
        store(buf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (c + 1 < ROUNDS) load(c + 1);
        const threadgroup T* tail = stage + buf * BUF;
        for (int j = int(simd); j < CG; j += NSG) {
            const uint g = uint(c * CG + j);
            if (g >= uint(RG)) break;
            float sv[8], cv[8];
            auto bs = b.template slice<GS, 32>(int(g * GS), 0);
            for (int h = 0; h < 2; ++h) {
                const vec<T, 4> s4 = *(const threadgroup vec<T, 4>*)(tail + j * 32 + c0 + 16 * h);
                const vec<T, 4> b4 = *(const threadgroup vec<T, 4>*)(tail + 32 * CG + j * 32 + c0 + 16 * h);
                for (int q = 0; q < 4; ++q) { sv[4 * h + q] = float(s4[q]); cv[4 * h + q] = float(b4[q]); }
            }
""" + _LANE_TENSOR_FOLD + """
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);   // the partials reuse the staging
"""
# The bias term sum_g b[n][g] * sum[m][g] runs as one matmul, each sum split into T's high and low halves.
_LANE_BIAS_LOOP = """
    const device T* sp = scales + ulong(n0 + c0) * G;
    threadgroup float partials[(NSG > 1 ? NSG - 1 : 1) * 16 * 32];
    for (uint g = simd; g < uint(RG); g += NSG) {
        float sv[8];
        auto bs = b.template slice<GS, 32>(int(g * GS), 0);
        for (int j = 0; j < 8; ++j) sv[j] = float(sp[((j & 3) + 16 * (j >> 2)) * G + g]);
        for (int t = 0; t < RT; ++t) {
            if (t == 0) { auto as = a0.slice(int(g) * xk, int(g) * xm); op.run(as, bs, p); }
            else { auto as = a1.slice(int(g) * xk, int(g) * xm); op.run(as, bs, p); }
            for (int h = 0; h < H; ++h) {
                if (16 * t + int(r0) + 8 * h >= M) continue;
                for (int k = 0; k < 8; ++k) {
                    const int i = (k & 3) + 4 * h + 8 * (k >> 2);
                    out[t][i] = fma(sv[k], p[i], out[t][i]);
                }
            }
        }
    }
    {
        tensor<device T, dextents<int, 2>, tensor_inline> bb((device T*)biases + ulong(n0) * G, dextents<int, 2>{G, 32}, array<int, 2>{1, G});
        auto h0 = tensor((device T*)sums_hi, dextents<int, 2>{G, min(M, 16)}, array<int, 2>{1, G});
        auto l0 = tensor((device T*)sums_lo, dextents<int, 2>{G, min(M, 16)}, array<int, 2>{1, G});
        auto h1 = tensor((device T*)sums_hi + (RT > 1 ? 16 * G : 0), dextents<int, 2>{G, RT > 1 ? max(M - 16, 1) : 1}, array<int, 2>{1, G});
        auto l1 = tensor((device T*)sums_lo + (RT > 1 ? 16 * G : 0), dextents<int, 2>{G, RT > 1 ? max(M - 16, 1) : 1}, array<int, 2>{1, G});
        constexpr auto bdesc = matmul2d_descriptor(16, 32, 16, false, true, false);
        matmul2d<bdesc, execution_simdgroup> bop;
        auto bf = bb.template slice<16, 32>(0, 0);
        auto hf = h0.slice(0, 0);
        using PB = decltype(bop.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(hf)>, metal::remove_addrspace_t<decltype(bf)>, float>());
        PB pb;
        for (uint c = simd; c < uint(RG / 16); c += NSG) {
            auto bs = bb.template slice<16, 32>(int(c * 16), 0);
            for (int t = 0; t < RT; ++t) {
                for (int part = 0; part < 2; ++part) {
                    if (t == 0) { auto as = part ? l0.slice(int(c * 16), 0) : h0.slice(int(c * 16), 0); bop.run(as, bs, pb); }
                    else { auto as = part ? l1.slice(int(c * 16), 0) : h1.slice(int(c * 16), 0); bop.run(as, bs, pb); }
                    for (int i = 0; i < 16; ++i) out[t][i] += pb[i];
                }
            }
        }
    }
    if (RG % 16 && simd == NSG - 1) {   // groups past the last whole 16: their bias term per lane, in order
        const device T* bq = biases + ulong(n0 + c0) * G;
        for (uint g = RG / 16 * 16; g < uint(RG); ++g)
            for (int t = 0; t < RT; ++t)
                for (int h = 0; h < H; ++h) {
                    if (16 * t + int(r0) + 8 * h >= M) continue;
                    const float sum = xs[t][h][g];
                    for (int k = 0; k < 8; ++k) {
                        const int i = (k & 3) + 4 * h + 8 * (k >> 2);
                        out[t][i] = fma(float(bq[((k & 3) + 16 * (k >> 2)) * G + g]), sum, out[t][i]);
                    }
                }
    }
"""
_LANE_TENSOR_REDUCE = """
    if (NSG > 1) {
        for (int t = 0; t < RT; ++t) {
            if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd > 0) for (int i = 0; i < 16; ++i) partials[((simd - 1) * 16 + i) * 32 + lane] = out[t][i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0)
                for (int q = 0; q < NSG - 1; ++q) for (int i = 0; i < 16; ++i) out[t][i] += partials[(q * 16 + i) * 32 + lane];
        }
        if (simd != 0) return;
    }
"""
_LANE_TENSOR_WIDE_REDUCE = """
    if (simd > 0)
        for (int t = 0; t < RT; ++t)
            for (int i = 0; i < 16; ++i) partials[(((simd - 1) * RT + t) * 16 + i) * 32 + lane] = out[t][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;
    for (int t = 0; t < RT; ++t)
        for (int q = 0; q < NSG - 1; ++q)
            for (int i = 0; i < 16; ++i) out[t][i] += partials[((q * RT + t) * 16 + i) * 32 + lane];
"""
_LANE_PACKED_SHORT_REDUCE = """
    if (NSG > 1) {
        if (simd > 0) for (int e = 0; e < 8; ++e)
            partials[((simd - 1) * 8 + e) * 32 + lane] = out[0][(e & 3) + 8 * (e >> 2)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        for (int q = 0; q < NSG - 1; ++q) for (int e = 0; e < 8; ++e)
            out[0][(e & 3) + 8 * (e >> 2)] += partials[(q * 8 + e) * 32 + lane];
    }
"""
_LANE_TENSOR_TAIL = """    for (int t = 0; t < RT; ++t)
        for (int i = 0; i < 16; ++i) {
            const int m = 16 * t + int(r0) + 8 * ((i >> 2) & 1);
            if (m < M) y[ulong(m) * N + n0 + c0 + (i & 3) + 16 * (i >> 3)] = Y(out[t][i]);
        }
"""
# Two stages per simdgroup, so one barrier per run orders its stores after reads of the run before last.
_LANE_SCALES_LOOP = """
    constexpr int E = 8 * H;
    constexpr int STAGE = NSG * 2 * 2 * 8 * 32 * int(sizeof(T)), PART = (NSG > 1 ? NSG - 1 : 1) * E * 32 * 4;
    threadgroup uint4 shared[((REUSE ? (STAGE > PART ? STAGE : PART) : STAGE + PART) + 15) / 16];
    threadgroup T (*stage)[2][2][8][32] = (threadgroup T (*)[2][2][8][32])shared;
    threadgroup float* partials = (threadgroup float*)shared + (REUSE ? 0 : STAGE / 4);
    const device uint4* scol = (const device uint4*)(scales + ulong(n0 + lane) * G);
    const device uint4* bcol = (const device uint4*)(biases + ulong(n0 + lane) * G);
    const uint g0 = simd * RG / NSG, g1 = (simd + 1) * RG / NSG;
    uint4 rs = scol[g0 / 8], rb = bcol[g0 / 8];
    for (uint g = g0; g < g1; ++g) {
        const uint buf = (g / 8) & 1;
        if (g == g0 || g % 8 == 0) {
            for (int j = 0; j < 8; ++j) {
                stage[simd][buf][0][j][lane] = as_type<T>(ushort(rs[j / 2] >> (16 * (j & 1))));
                stage[simd][buf][1][j][lane] = as_type<T>(ushort(rb[j / 2] >> (16 * (j & 1))));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((g / 8 + 1) * 8 < g1) { rs = scol[g / 8 + 1]; rb = bcol[g / 8 + 1]; }
        }
        float sv[8], cv[8];
        auto bs = b.template slice<GS, 32>(int(g * GS), 0);
        for (int h = 0; h < 2; ++h) {
            const vec<T, 4> s4 = *(const threadgroup vec<T, 4>*)(&stage[simd][buf][0][g % 8][c0 + 16 * h]);
            const vec<T, 4> b4 = *(const threadgroup vec<T, 4>*)(&stage[simd][buf][1][g % 8][c0 + 16 * h]);
            for (int q = 0; q < 4; ++q) { sv[4 * h + q] = float(s4[q]); cv[4 * h + q] = float(b4[q]); }
        }
""" + _LANE_TENSOR_FOLD + """
    }
    if (NSG > 1) {
        if (REUSE) threadgroup_barrier(mem_flags::mem_threadgroup);   // the partials reuse the stages
        for (int t = 0; t < RT; ++t) {
            if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd > 0)
                for (int e = 0; e < E; ++e) partials[((simd - 1) * E + e) * 32 + lane] = out[t][H == 2 ? e : (e & 3) + 8 * (e >> 2)];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0)
                for (int q = 0; q < NSG - 1; ++q)
                    for (int e = 0; e < E; ++e) out[t][H == 2 ? e : (e & 3) + 8 * (e >> 2)] += partials[(q * E + e) * 32 + lane];
        }
        if (simd != 0) return;
    }
"""
_LANE_PACKED_SCALES = """
        const device T* sp = (const device T*)(wt + g * BLOCK + 32 * CB) + c0;
        for (int h = 0; h < 2; ++h) {
            const vec<T, 4> s4 = *(const device vec<T, 4>*)(sp + 16 * h), b4 = *(const device vec<T, 4>*)(sp + 32 + 16 * h);
            for (int q = 0; q < 4; ++q) { sv[4 * h + q] = float(s4[q]); cv[4 * h + q] = float(b4[q]); }
        }
"""
# Element 16 s + 4 j + i of lane l is column r0 + 8 j, input 16 s + c0 + i.
_LANE_PACKED_LOOP = """
    threadgroup float partials[(NSG > 1 ? NSG - 1 : 1) * 16 * 32];
    auto bs = op.template get_right_input_cooperative_tensor<T, half, float>();
    const device ushort* lane_codes = (const device ushort*)(wt + r0 * CB) + c0 / 4;
    for (uint g = simd * RG / NSG; g < (simd + 1) * RG / NSG; ++g) {
        float sv[8], cv[8];
        auto p = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_first)>, metal::remove_addrspace_t<decltype(bs)>, float>();   // the fold's, for this operand
        const device ushort* cg = lane_codes + g * BLOCK / 2;
        _Pragma("unroll") for (int j = 0; j < 4; ++j)
            _Pragma("unroll") for (int s = 0; s < GS / 16; ++s) {
                // Half 1024 + q, less 1024: two exact codes per conversion.
                const uint u = cg[4 * j * CB + 4 * s], e = 16 * s + 4 * j;
                const half2 lo = as_type<half2>((u & 0xFu) | (u & 0xF0u) << 12 | 0x64006400u) - half2(1024.0h);
                const half2 hi = as_type<half2>((u >> 8 & 0xFu) | (u & 0xF000u) << 4 | 0x64006400u) - half2(1024.0h);
                bs[e] = lo.x; bs[e + 1] = lo.y; bs[e + 2] = hi.x; bs[e + 3] = hi.y;
            }
""" + _LANE_PACKED_SCALES + _LANE_TENSOR_FOLD + """
    }
"""
_LANE_PACKED_BYTE_LOOP = """
    threadgroup float partials[(NSG > 1 ? NSG - 1 : 1) * 16 * 32];
    for (uint g = simd * RG / NSG; g < (simd + 1) * RG / NSG; ++g) {
        float sv[8], cv[8];
        auto bs = b.template slice<GS, 32>(0, int(g) * C);
""" + _LANE_PACKED_SCALES + _LANE_TENSOR_FOLD + """
    }
"""
_LANE_PACKED_INTERLEAVED = _LANE_PACKED_LOOP.replace(
    "simd * RG / NSG; g < (simd + 1) * RG / NSG; ++g", "simd; g < RG; g += NSG")

_LANE_CODE_TILE = """
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint m0 = threadgroup_position_in_grid.z * MR;
    const uint rows = min(uint(MR), uint(x_shape[0]) - m0);
    const uint r0 = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
    const uint c0 = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
    constexpr int G = K / GS, ST = BITS <= 3 ? 4 : 8;
    constexpr int COLUMNS_PER_LANE = NC / 4, EL = MR * NC / 32, RH = MR / 8;
    constexpr int TG_WORDS = NC * GS * ST / 32, PART_WORDS = (NSG - 1) * NC * MR;
    threadgroup uint storage[TG_WORDS * NSG > PART_WORDS ? TG_WORDS * NSG : PART_WORDS];
    auto staged = storage + sg * TG_WORDS;
    using SW = metal::conditional_t<ST == 4, uint4b_format, uchar>;
    tensor<threadgroup SW, dextents<int, 2>, tensor_inline> b(
        (threadgroup uchar*)staged, dextents<int, 2>{GS, NC}, array<int, 2>{1, GS});
    auto a = tensor((device T*)x + ulong(m0) * K, dextents<int, 2>{K, int(rows)}, array<int, 2>{1, K});
    constexpr auto desc = matmul2d_descriptor(MR, NC, GS, false, true, false);
    matmul2d<desc, execution_simdgroup> op;
    auto bs = b.template slice<GS, NC>(0, 0);
    auto as = a.slice(0, 0);
    auto p = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(as)>, metal::remove_addrspace_t<decltype(bs)>, float>();
    float accum[EL] = {};
    constexpr uint LANES_PER_COL = 32 / NC, PER_LANE = GS / LANES_PER_COL;
    constexpr uint WORDS = PER_LANE * BITS / 32;
    const uint col = lane / LANES_PER_COL, offset = lane % LANES_PER_COL;
    for (uint g = sg; g < RG; g += NSG) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const device uint* src = w + (ulong(n0 + col) * G + g) * (GS * BITS / 32) + offset * WORDS;
        uint pack[WORDS];
        if constexpr (WORDS % 4 == 0) {
            _Pragma("unroll") for (uint j = 0; j < WORDS; j += 4) {
                const uint4 v = *(const device uint4*)(src + j);
                pack[j] = v.x; pack[j + 1] = v.y; pack[j + 2] = v.z; pack[j + 3] = v.w;
            }
        } else if constexpr (WORDS % 2 == 0) {
            _Pragma("unroll") for (uint j = 0; j < WORDS; j += 2) {
                const uint2 v = *(const device uint2*)(src + j);
                pack[j] = v.x; pack[j + 1] = v.y;
            }
        } else {
            _Pragma("unroll") for (uint j = 0; j < WORDS; ++j) pack[j] = src[j];
        }
        _Pragma("unroll") for (uint j = 0; j < PER_LANE; j += 8) {
            const uint word = j * BITS / 32, shift = j * BITS % 32, index = col * GS + offset * PER_LANE + j;
            ulong code = pack[word];
            if (shift + 8 * BITS > 32) code |= ulong(pack[word + 1]) << 32;
            code >>= shift;
            if constexpr (BITS == 2) {
                uint v = uint(code) & 0xffffu;
                v = (v | (v << 8)) & 0x00ff00ffu;
                v = (v | (v << 4)) & 0x0f0f0f0fu;
                staged[index / 8] = (v | (v << 2)) & 0x33333333u;
            } else {
                uint lo = 0, hi = 0;
                _Pragma("unroll") for (uint t = 0; t < 4; ++t) {
                    lo |= uint((code >> (t * BITS)) & ((1 << BITS) - 1)) << (t * ST);
                    hi |= uint((code >> ((t + 4) * BITS)) & ((1 << BITS) - 1)) << (t * ST);
                }
                if constexpr (ST == 4) staged[index / 8] = lo | (hi << 16);
                else ((threadgroup uint2*)staged)[index / 8] = uint2(lo, hi);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto aa = a.slice(int(g * GS), 0);
        op.run(aa, bs, p);
        // Fold in FP32 to avoid rounding the expanded weights to the fragment type.
        float sc[COLUMNS_PER_LANE], bi[COLUMNS_PER_LANE], sum[RH];
        _Pragma("unroll") for (int j = 0; j < COLUMNS_PER_LANE; ++j) {
            const ulong md = ulong(n0 + c0 + (j & 3) + 16 * (j >> 2)) * G + g;
            sc[j] = float(scales[md]);
            bi[j] = float(biases[md]);
        }
        _Pragma("unroll") for (int h = 0; h < RH; ++h)
            sum[h] = sums[ulong(m0 + min(r0 + 8 * h, rows - 1)) * G + g];
        _Pragma("unroll") for (int j = 0; j < EL; ++j) {
            const int c = (j & 3) + 4 * (j / (4 * RH)), h = j / 4 % RH;
            // The cooperative tensor pads the first column block to 16 rows even for MR = 8.
            const int e = (j & 3) + 4 * h + 8 * (j / (4 * RH));
            accum[j] = fma(sc[c], p[e], fma(bi[c], sum[h], accum[j]));
        }
    }
    if constexpr (NSG > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto partial = (threadgroup float*)storage;
        if (sg) for (int j = 0; j < EL; ++j) partial[((sg - 1) * EL + j) * 32 + lane] = accum[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg) return;
        _Pragma("unroll") for (int q = 0; q < NSG - 1; ++q)
            for (int j = 0; j < EL; ++j) accum[j] += partial[(q * EL + j) * 32 + lane];
    }
    _Pragma("unroll") for (int j = 0; j < EL; ++j) {
        const uint row = r0 + 8 * (j / 4 % RH);
        const uint col = c0 + (j & 3) + 16 * (j / (4 * RH));
        if (row < rows) y[ulong(m0 + row) * N + n0 + col] = Y(accum[j]);
    }
"""

_LANE_TENSOR_LOOPS = {"slices": _LANE_SLICES_LOOP, "interleaved": _LANE_SLICES_LOOP, "staged": _LANE_STAGED_LOOP,
                      "bias": _LANE_BIAS_LOOP, "scales": _LANE_SCALES_LOOP, "packed": _LANE_PACKED_LOOP}


def _lane_guarded_code_source():
    source = _LANE_CODE_TILE.replace("    if constexpr (NSG > 1) {", """
    float magnitudes[EL];
    for (int j = 0; j < EL; ++j) magnitudes[j] = abs(accum[j]);
    if constexpr (NSG > 1) {""")
    source = source.replace("for (int j = 0; j < EL; ++j) accum[j] += partial[(q * EL + j) * 32 + lane];", """
            for (int j = 0; j < EL; ++j) {
                const float part = partial[(q * EL + j) * 32 + lane];
                accum[j] += part;
                magnitudes[j] += abs(part);
            }""")
    return source.replace("if (row < rows) y[ulong(m0 + row) * N + n0 + col] = Y(accum[j]);", """
        if (row < rows)
            y[ulong(m0 + row) * N + n0 + col] = Y(abs(accum[j]) <= 0x1p-14f * magnitudes[j] ? NAN : accum[j]);""")


_LANE_GUARDED_CODE_TILE = _lane_guarded_code_source()

_LANE_ADJACENT_GROUPS = 4


def _lane_adjacent_code_source(n = _LANE_ADJACENT_GROUPS):
    def sub(text, *pairs):
        for old, new in pairs:
            assert old in text, old
            text = text.replace(old, new)
        return text

    source = _LANE_CODE_TILE
    start = source.index("        // Fold in FP32")
    end = source.index("    }\n    if constexpr (NSG > 1) {")
    fold = source[start:end]
    folds = "".join("        {\n" + sub(fold, ("* G + g;", f"* G + g + {t};"), ("* G + g];", f"* G + g + {t}];"),
                                           ("p[e]", f"p{t}[e]")) + "        }\n" for t in range(n))
    runs = "".join(f"        auto a{t} = a.slice(int((g + {t}) * GS), 0);\n        op.run(a{t}, b{t}, p{t});\n"
                   for t in range(n))
    return sub(source[:start] + folds + source[end:],
               ("ST = BITS <= 3 ? 4 : 8;", f"ST = BITS <= 3 ? 4 : 8, SPAN = {n} * GS;"),
               ("TG_WORDS = NC * GS * ST / 32", "TG_WORDS = NC * SPAN * ST / 32"),
               ("dextents<int, 2>{GS, NC}, array<int, 2>{1, GS});", "dextents<int, 2>{SPAN, NC}, array<int, 2>{1, SPAN});"),
               ("    auto bs = b.template slice<GS, NC>(0, 0);\n", "    auto bs = b.template slice<GS, NC>(0, 0);\n"
                + "".join(f"    auto b{t} = b.template slice<GS, NC>({t} * GS, 0);\n" for t in range(n))),
               ("    float accum[EL] = {};", "".join(
                   f"    auto p{t} = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(as)>, metal::remove_addrspace_t<decltype(bs)>, float>();\n"
                   for t in range(n)) + "    float accum[EL] = {};"),
               ("PER_LANE = GS / LANES_PER_COL", "PER_LANE = SPAN / LANES_PER_COL"),
               ("index = col * GS + offset * PER_LANE + j", "index = col * SPAN + offset * PER_LANE + j"),
               ("for (uint g = sg; g < RG; g += NSG) {", f"for (uint g = {n} * sg; g < RG; g += {n} * NSG) {{"),
               ("        auto aa = a.slice(int(g * GS), 0);\n        op.run(aa, bs, p);\n", runs))


_LANE_ADJACENT_CODE_TILE = _lane_adjacent_code_source()

_LANE_CODE_RECHECK = """
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, first = threadgroup_position_in_grid.x * 512;
    const uint N = estimate_shape[1], M = estimate_shape[0];
    threadgroup atomic_uint size;
    threadgroup uint flagged[512];
    if (tid == 0) atomic_store_explicit(&size, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 512 && first + j < M * N; j += 128) {
        const uint index = first + j;
        const float value = float(estimate[index]);
        if (isnan(value)) {
            const uint slot = atomic_fetch_add_explicit(&size, 1u, memory_order_relaxed);
            flagged[slot] = index;
        } else {
            y[index] = T(value);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(&size, memory_order_relaxed);
    constexpr int G = K / 64;
    for (uint slot = sg; slot < count; slot += 4) {
        const uint index = flagged[slot];
        const device T* input = x + ulong(index / N) * K;
        const ulong n = ulong(index % N) * G;
        float high = 0.0f, low = 0.0f;
        for (uint g = lane; g < G; g += 32) {
            const device uint* codes = w + (n + g) * (2 * BITS);
            const float sc = float(scales[n + g]), bi = float(biases[n + g]);
            _Pragma("unroll 4") for (uint i = 0; i < 64; ++i) {
                const uint bit = i * BITS, shift = bit & 31u;
                uint code = codes[bit >> 5] >> shift;
                if (shift + BITS > 32) code |= codes[(bit >> 5) + 1] << (32 - shift);
                const float a = float(input[g * 64 + i]);
                const float q = sc * float(code & ((1u << BITS) - 1));
                const float weight = q + bi, weight_change = weight - q;
                const float weight_low = (q - (weight - weight_change)) + (bi - weight_change);
                const float p = a * weight, next = high + p, change = next - high;
                low += ((high - (next - change)) + (p - change)) + fma(a, weight, -p) + a * weight_low;
                high = next;
            }
        }
        for (ushort delta = 16; delta > 0; delta /= 2) {
            const float a = simd_shuffle_down(high, delta), b = simd_shuffle_down(low, delta);
            if (lane + delta < 32) {
                const float next = high + a, change = next - high;
                low += ((high - (next - change)) + (a - change)) + b;
                high = next;
            }
        }
        if (lane == 0) y[index] = T(high + low);
    }
"""


# Each row's sum over each group: two halves, each in order, then added.
_LANE_SUMS_SOURCE = """
    const uint g = thread_position_in_grid.x, m = thread_position_in_grid.y;
    if (g >= G) return;
    float half_sums[2];
    for (int h = 0; h < 2; ++h) {
        const device T* row = x + ulong(m) * K + g * GS + h * (GS / 2);
        float v = 0.0f;
        for (int q = 0; q < GS / 2; q += 4) {
            const vec<T, 4> u = *(const device vec<T, 4>*)(row + q);
            v += float(u[0]); v += float(u[1]); v += float(u[2]); v += float(u[3]);
        }
        half_sums[h] = v;
    }
    sums[ulong(m) * G + g] = half_sums[0] + half_sums[1];
"""
# The same sums added in the order `_LANE_PAIRED_LOOP` adds them over 4-bit codes, so sharing them changes no output bit.
_LANE_PAIRED_SUMS_SOURCE = """
    const uint g = thread_position_in_grid.x, m = thread_position_in_grid.y;
    if (g >= G) return;
    const device T* row = x + ulong(m) * K + g * GS;
    float v[8];
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {
        v[i] = 0.0f;
        _Pragma("unroll") for (int wi = 0; wi < GS / 32; ++wi) {
            const vec<T, 4> u = *(const device vec<T, 4>*)(row + (i >> 1) * (GS / 4) + (i & 1) * 4 + wi * 8);
            v[i] += float(u[0]); v[i] += float(u[1]); v[i] += float(u[2]); v[i] += float(u[3]);
        }
    }
    sums[ulong(m) * G + g] = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
"""
_LANE_SUMS_SPLIT = """
    const float total = sums[ulong(m) * G + g];
    sums_hi[ulong(m) * G + g] = T(total);
    sums_lo[ulong(m) * G + g] = T(total - float(T(total)));
"""
# Several weights of one input in one launch: a threadgroup's column tile picks its weight, the rest reads as one weight.
_LANE_PARTS = """
    const uint tile = threadgroup_position_in_grid.y;
    int part = 0;
    for (int i = 1; i < PARTS; ++i) part += int(tile >= TILES[i]);
    const int N = NS[part];
    const uint n0 = (tile - TILES[part]) * COLUMNS;
"""
_LANE_TENSOR_BITS = (4, 8)
_LANE_SIMD_ROWS, _LANE_TENSOR_ROWS, _LANE_TENSOR_COLUMNS = 8, 16, 32
_LANE_TENSOR_SHORT_ROWS = range(5, _LANE_TENSOR_ROWS // 2 + 1)
_LANE_TENSOR_FOLD_ROWS = 20
_LANE_TENSOR_WIDE = 16384   # outputs from which 8-bit fp16 weights read K slices, and 4-bit bf16 ones outside `scales` fold the bias term
_LANE_STAGED_GROUPS = 16
_LANE_DEEP_GROUPS = 256
_LANE_WIDE_COLUMNS = 8192   # from here four column tiles per threadgroup read paired codes faster than two
_LANE_STAGED_COLUMNS = 8192
_LANE_TILED_DEPTH = 640   # columns per simdgroup, whatever the group size
_LANE_TABLE_COLUMNS, _LANE_PAIRED_TABLE_COLUMNS = 1024, 4096   # outputs that repay storing x in lane order first

# Contraction off, so every variant rounds a row the same way; MLX inlines the source, so the pragma opens the body.
_LANE_PREAMBLE = "#pragma clang fp contract(off)\n"
_LANE_TYPE, _LANE_CONSTANT = "typedef {1} {0};\n", "constexpr {2} {0} = {1};\n"
_LANE_METAL_TYPES = {mx.bfloat16: "bfloat16_t", mx.float16: "float16_t", mx.float32: "float"}
# The group loop unrolled by two issues code loads ahead of the arithmetic, same bits; the "slices" reader keeps one group.
_LANE_GROUP_HEADER = "    for (uint g = g0; g < g1; ++g) {"
_LANE_TWO_GROUP_HEADER = '    _Pragma("clang loop unroll_count(2)")\n' + _LANE_GROUP_HEADER
assert (_LANE_GENERIC_LOOP.count(_LANE_GROUP_HEADER) == _LANE_PAIRED_LOOP.count(_LANE_GROUP_HEADER)
        == _LANE_PAIRED_HALF_LOOP.count(_LANE_GROUP_HEADER) == _LANE_GENERIC_TABLE_LOOP.count(_LANE_GROUP_HEADER) == 1)

def _lane_operand(bits, dtype):
    """`_SIMD_QMM_OPERANDS` for any width: bf16 cannot hold `256 + q`, so 8-bit codes multiply as fp32."""
    if dtype == mx.bfloat16 and bits == 8:
        return mx.float32, "uint32_t", 15, struct.unpack("<I", struct.pack("<f", 256.0))[0], 256
    if dtype == mx.bfloat16:
        return mx.bfloat16, "uint16_t", 7 - bits, (struct.unpack("<I", struct.pack("<f", 2.0 ** bits))[0] >> 16) * 0x10001, 2 ** bits
    return mx.float16, "uint16_t", 10 - bits, struct.unpack("<H", struct.pack("<e", 2.0 ** bits))[0] * 0x10001, 2 ** bits


def _lane_tensor_units(N, bits, nax_on = None):
    return bits in _LANE_TENSOR_BITS and N % _LANE_TENSOR_COLUMNS == 0 and (nax.nax_available() if nax_on is None else nax_on)


def _lane_tensor_simdgroups(K, group_size, bits):
    """K slices, from the weight's shape alone: the most that leave each slice four or more groups, up to 8 (16 for byte codes)."""
    simdgroups = 1
    while simdgroups < _LANE_SIMDGROUPS * (2 if bits == 8 else 1) and K // group_size >= 8 * simdgroups:
        simdgroups *= 2
    return simdgroups


def _lane_tensor_reader(N, K, group_size, bits, dtype):
    """Chosen from the weight, never the row count, so a row's bits do not depend on its call."""
    if K // group_size % 4:   # the staged rounds load four groups at once
        return "slices"
    if bits == 4 and K // group_size % 8 == 0:
        return "scales"
    if bits == 8 and dtype == mx.bfloat16:
        return "bias"
    if N < _LANE_TENSOR_WIDE:
        return "slices" if bits == 4 else "staged"
    return "slices" if bits == 8 else "bias" if dtype == mx.bfloat16 else "staged"


def _lane_tensor_x(x, bits):
    return mx.contiguous(x.T) if bits == 8 else x   # K-major: the copy pays for itself at 8 bits, not at 4


def _lane_paired(group_size, bits):
    """Sub-byte codes whose span fills whole words; byte codes read as fast unpaired, and faster at 16 rows."""
    return bits in (2, 4) and group_size // 4 % (32 // bits) == 0


def _lane_paired_half(group_size, bits, nax_on):
    return not nax_on and bits == 2 and group_size // 4 * bits == 16


def _lane_parts(Ns, columns = _LANE_TENSOR_COLUMNS, names = ("w", "scales", "biases")):
    """(header, prelude, weight inputs, outputs) of a launch over weights of `Ns` outputs, in column tiles of `columns`."""
    if len(Ns) == 1:
        return "", None, list(names), ["y"]
    tiles = [sum(Ns[:i]) // columns for i in range(len(Ns))]
    header = (_LANE_CONSTANT.format("PARTS", len(Ns), "constant int") + _LANE_CONSTANT.format("COLUMNS", columns, "constant int")
              + "constexpr constant int TILES[] = {%s};\nconstexpr constant int NS[] = {%s};\n" % (", ".join(map(str, tiles)), ", ".join(map(str, Ns))))
    pick = lambda name: "    %s %s = %s;\n" % ("device Y*" if name == "y" else "const device uint32_t*" if name == "w" else "const device T*",
                                              name, " : ".join(f"part == {i} ? {name}{i}" for i in range(len(Ns) - 1)) + f" : {name}{len(Ns) - 1}")
    prelude = _LANE_PARTS + "".join(pick(name) for name in (*names, "y"))
    return header, prelude, [f"{name}{i}" for i in range(len(Ns)) for name in names], [f"y{i}" for i in range(len(Ns))]


def _lane_tensor_short_rows(M, reader):
    return M in _LANE_TENSOR_SHORT_ROWS and reader in ("scales", "packed", "bias")


def _lane_tensor_geometry(M, reader):
    return (1 if M <= _LANE_TENSOR_ROWS else 2, 1 if M <= _LANE_TENSOR_ROWS // 2 else 2,
            M if _lane_tensor_short_rows(M, reader) or reader == "packed" and M == _LANE_TENSOR_ROWS else None)


def _lane_packed_simdgroups(K, group_size, bits):
    # Byte codes would take 16 K slices, which lose at 16 and 32 rows.
    return min(_LANE_SIMDGROUPS, _lane_tensor_simdgroups(K, group_size, bits))


def _lane_tensor_kernel(geometry, Ns, K, group_size, bits, dtype, output_dtype, groups, reader, interleaved,
                        simdgroups = None, fold = False):
    row_tiles, halves, variant = geometry
    simdgroups = simdgroups or {
        "slices": _lane_tensor_simdgroups(K, group_size, bits), "interleaved": _LANE_SIMDGROUPS,
        "staged": 4 if bits == 4 else _LANE_SIMDGROUPS, "bias": 4, "scales": _lane_tensor_simdgroups(K, group_size, bits),
        "packed": _LANE_SIMDGROUPS if interleaved else _lane_packed_simdgroups(K, group_size, bits)}[reader]
    # H: row halves a tile can fill; up to 8 rows the second half is padding, and skipping it per group is not free.
    constants = dict(K = K, GS = group_size, BITS = bits, RT = row_tiles, NSG = simdgroups, H = halves, RG = groups,
                     ILV = int(reader == "interleaved"), CG = _LANE_STAGED_GROUPS, XT = int(bits == 8 and not fold),
                     # Deep weights run faster with the partials in the spent scale stages; the rest slower.
                     **(dict(REUSE = int(K // group_size >= _LANE_DEEP_GROUPS)) if reader == "scales" else {}),
                     **(dict(ROWS = variant) if fold else {}))
    header = (nax._QMM_HEADER + _LANE_TYPE.format("T", _LANE_METAL_TYPES[dtype])
              + _LANE_TYPE.format("Y", _LANE_METAL_TYPES[output_dtype])
              + "".join(_LANE_CONSTANT.format(key, value, "constant int") for key, value in constants.items()))
    parts, prelude, weights, outputs = _lane_parts(Ns, names = ("w",) if reader == "packed" else ("w", "scales", "biases"))
    header += parts
    head = _LANE_PACKED_HEAD if reader == "packed" else _LANE_TENSOR_HEAD
    name = reader
    loop = _LANE_PACKED_BYTE_LOOP if reader == "packed" and bits == 8 else _LANE_TENSOR_LOOPS[reader]
    if interleaved:
        name += "_interleaved"
        loop = _LANE_PACKED_INTERLEAVED
    reduce = "" if reader == "scales" else _LANE_TENSOR_REDUCE
    if reader == "bias" and bits == 8 and row_tiles > 1 and simdgroups > 1 and max(Ns) >= _LANE_WIDE_COLUMNS:
        folded_bytes = variant * (K // group_size) * 8 if fold else 0
        partial_bytes = (simdgroups - 1) * row_tiles * 16 * 32 * 4
        if folded_bytes + partial_bytes <= 32768:
            loop = loop.replace("* 16 * 32];", "* RT * 16 * 32];")
            reduce = _LANE_TENSOR_WIDE_REDUCE
            name += "_wide_reduce"
    if variant == _LANE_TENSOR_ROWS and reader == "packed":
        head = _LANE_PACKED_HEAD_16
        name = "packed_16"
    elif variant is not None:
        head = head.replace("const int M = x_shape[XT];", f"constexpr int M = {variant};")
        name += f"_rows{variant}"
        if reader == "packed" or fold and halves == 1:
            loop = loop.replace("* 16 * 32];", "* 8 * 32];")
            reduce = _LANE_PACKED_SHORT_REDUCE
    sums = ("sums", "sums_hi", "sums_lo") if reader == "bias" else ("sums",)
    if fold:
        name, sums = name + "_fold", ()
        head = head.replace("decltype(sums) xs[RT][2];", "const threadgroup float* xs[RT][2];")
        loop = loop.replace("(device T*)sums_", "(threadgroup T*)sums_")
    kernel = mx.fast.metal_kernel(name = "_".join(map(str, ("unsloth_lane_tensor_qmm", name, _LANE_METAL_TYPES[dtype],
                                                            _LANE_METAL_TYPES[output_dtype], *constants.values(), *(Ns if len(Ns) > 1 else ())))),
                                  input_names = ["x", *weights, *sums], output_names = outputs, header = header,
                                  source = _LANE_PREAMBLE + (prelude or _LANE_TENSOR_ONE) + _LANE_FOLD_SUMS * fold + head + loop
                                  + reduce + _LANE_TENSOR_TAIL)
    return kernel, simdgroups


@functools.cache
def _lane_tensor_launch(M, Ns, K, group_size, bits, dtype, output_dtype, groups, reader, *, interleaved = False,
                        simdgroups = None, fold = False):
    row_tiles, halves, variant = _lane_tensor_geometry(M, reader)
    geometry = (row_tiles, halves, M if fold else variant)
    kernel, simdgroups = _lane_tensor_kernel(geometry, Ns, K, group_size, bits, dtype,
                                             output_dtype, groups, reader, interleaved, simdgroups, fold)
    return functools.partial(kernel, grid = (32 * simdgroups, sum(Ns) // _LANE_TENSOR_COLUMNS, 1), threadgroup = (32 * simdgroups, 1, 1),
                             output_shapes = [(M, N) for N in Ns], output_dtypes = [output_dtype] * len(Ns))


@nax._cache_first_use
def _lane_codes_probe_passed():
    return nax.kernel_probe_passed(_LANE_CODES_PROBE_KEY, __name__, "probe_lane_codes")


@nax._cache_first_use
def _lane_guarded_probe_passed():
    return nax.kernel_probe_passed(_LANE_GUARDED_CODES_PROBE_KEY, __name__, "probe_lane_guarded_codes")


def _lane_staged_codes(N, K, group_size, bits, dtype, *, nax_on = None):
    # 2-bit groups of 32 are whole code words per column too, so they stage like groups of 64.
    if (bits not in (2, 3, 5, 6) or group_size != 64 and (group_size, bits) != (32, 2)
            or dtype != mx.bfloat16 or N % 32):
        return False
    return N >= _LANE_STAGED_COLUMNS and (nax.nax_available() if nax_on is None else nax_on) and _lane_codes_probe_passed()


def _lane_code_reader(M, N, K, group_size, bits, dtype, *, nax_on = None):
    if bits not in (2, 3, 5, 6) or dtype != mx.bfloat16 or N % 32:
        return None
    if not (nax.nax_available() if nax_on is None else nax_on):
        return None
    if _lane_staged_codes(N, K, group_size, bits, dtype, nax_on = True):
        return "codes"
    if not 8 < M <= 16 or group_size != 64 or not fast_lane_verify.get():
        return None
    if K // 64 >= 8 * _LANE_SIMDGROUPS and _lane_guarded_probe_passed():
        return "codes_guarded"
    return None


@functools.cache
def _lane_code_recheck(M, N, K, bits):
    kernel = mx.fast.metal_kernel(
        name = f"unsloth_lane_code_recheck_{K}_{bits}", input_names = ["x", "w", "scales", "biases", "estimate"],
        output_names = ["y"], header = f"using T = bfloat16_t; constexpr constant int K = {K}, BITS = {bits};",
        source = _LANE_PREAMBLE + _LANE_CODE_RECHECK)
    return functools.partial(kernel, grid = (128 * (-(-M * N // 512)), 1, 1), threadgroup = (128, 1, 1),
                             output_shapes = [(M, N)], output_dtypes = [mx.bfloat16])


def _lane_code_geometry(M, bits, guarded = False):
    rows = 8 if M <= 8 else 16
    columns = 16 if bits > 3 and rows == 8 else 32
    simdgroups = 8 if bits == 3 or guarded else 4
    return rows, columns, simdgroups


@functools.cache
def _lane_code_launch(M, Ns, K, bits, dtype, output_dtype, groups, *, guarded = False, group_size = 64):
    rows, columns, simdgroups = _lane_code_geometry(M, bits, guarded)
    constants = dict(K = K, BITS = bits, MR = rows, NC = columns, NSG = simdgroups, RG = groups, GS = group_size)
    header = (nax._QMM_HEADER + _LANE_TYPE.format("T", _LANE_METAL_TYPES[dtype])
              + _LANE_TYPE.format("Y", _LANE_METAL_TYPES[output_dtype])
              + "".join(_LANE_CONSTANT.format(key, value, "constant int") for key, value in constants.items()))
    parts, prelude, weights, outputs = _lane_parts(Ns, columns)
    if prelude is None:
        prelude = _LANE_TENSOR_ONE.replace("* 32;", "* NC;")
    adjacent = group_size == 32 and not guarded and groups % _LANE_ADJACENT_GROUPS == 0
    name = ("unsloth_lane_tensor_codes" + "_guarded" * guarded + "_adjacent" * adjacent, _LANE_METAL_TYPES[output_dtype],
            *constants.values(), *(Ns if parts else ()))
    tile = _LANE_GUARDED_CODE_TILE if guarded else _LANE_ADJACENT_CODE_TILE if adjacent else _LANE_CODE_TILE
    kernel = mx.fast.metal_kernel(name = "_".join(map(str, name)),
                                  input_names = ["x", *weights, "sums"], output_names = outputs, header = header + parts,
                                  source = _LANE_PREAMBLE + prelude + tile)
    launch = functools.partial(kernel, grid = (32 * simdgroups, sum(Ns) // columns, (M + rows - 1) // rows),
                               threadgroup = (32 * simdgroups, 1, 1), output_shapes = [(M, N) for N in Ns],
                               output_dtypes = [output_dtype] * len(Ns))
    if not guarded:
        return launch
    rechecks = tuple(_lane_code_recheck(M, N, K, bits) for N in Ns)

    def recover(*, inputs):
        return [recheck(inputs = [inputs[0], *inputs[1 + 3 * i:4 + 3 * i], estimate])[0]
                for i, (recheck, estimate) in enumerate(zip(rechecks, launch(inputs = inputs)))]
    return recover


def _lane_launch(M, N, K, group_size, bits, dtype, *, output_dtype = None, groups = None, reader = None, geometry = None):
    output_dtype = dtype if output_dtype is None else output_dtype
    groups = K // group_size if groups is None else groups
    if geometry is None:
        geometry = lane_qmm_geometry(M, N, K, group_size, bits = bits, dtype = dtype, packed = False, reader = reader)
    _, selected, layout = geometry
    if selected in ("codes", "codes_guarded"):
        return _lane_code_launch(M, (N,), K, bits, dtype, output_dtype, groups, guarded = selected == "codes_guarded",
                                 group_size = group_size)
    if selected != "simd":
        return _lane_tensor_launch(M, (N,), K, group_size, bits, dtype, output_dtype, groups, selected)
    return _lane_simd_launch(M, (N,), K, group_size, bits, dtype, output_dtype, groups, reader, layout = layout)


def _lane_column_tiles(N, K, group_size, bits, *, rows = _LANE_SIMD_ROWS, nax_on = None):
    # Deep weights hide two tiles' wider reduction: half the x reads per byte, less power under a sustained thermal cap.
    nax_on = nax.nax_available() if nax_on is None else nax_on
    if not nax_on and rows <= _LANE_SIMD_ROWS and (
            bits >= 8 or bits >= 6 and K // _lane_simdgroups(N, K, group_size, nax_on) < _LANE_TILED_DEPTH):
        return 1
    paired = _lane_paired(group_size, bits) or _lane_paired_half(group_size, bits, nax_on)
    return 4 if paired and N % 32 == 0 and N >= _LANE_WIDE_COLUMNS else 2 if N % 16 == 0 else 1


def _lane_simdgroups(N, K, group_size, nax_on = None):
    nax_on = nax.nax_available() if nax_on is None else nax_on
    groups = K // group_size
    if not nax_on and groups >= _LANE_DEEP_GROUPS and N < _LANE_WIDE_COLUMNS:
        return min(2 * _LANE_SIMDGROUPS, groups)
    return min(_LANE_SIMDGROUPS, groups)


_LANE_SIMD_ROW = "ulong(nb + c * 8 + fm)"
_LANE_SIMD_BLOCK = f"(({_LANE_SIMD_ROW} / 32 * G + g) * 288)"
# The SIMD lane loop reading `lane_pack`'s 4-bit layout: 32 rows of codes per group, then their scales and biases.
_LANE_SIMD_PACKED = (
    (f"{_LANE_SIMD_ROW} * (K / CPW)", f"({_LANE_SIMD_ROW} % 32) * 8"),
    ("ulong(g) * (GS / CPW)", _LANE_SIMD_BLOCK),
    (f"scales[{_LANE_SIMD_ROW} * G + g]", f"((const device T*)(w + {_LANE_SIMD_BLOCK} + 256))[{_LANE_SIMD_ROW} % 32]"),
    (f"biases[{_LANE_SIMD_ROW} * G + g]", f"((const device T*)(w + {_LANE_SIMD_BLOCK} + 256))[32 + {_LANE_SIMD_ROW} % 32]"),
)
assert all(old in _LANE_PAIRED_LOOP for old, _ in _LANE_SIMD_PACKED)


class _LaneSimdLayout(NamedTuple):
    rows: int
    columns: int
    simdgroups: int
    variant: str
    nax_on: bool
    short_tail: bool
    one_row_tail: bool
    stored: bool = False


def _lane_simd_layout(M, N, K, group_size, bits, nax_on, *, columns = None, table = False, packed = False, residual = False):
    pairs32 = group_size == 32 and bits in (3, 5, 6) and 5 <= M <= 2 * _LANE_SIMD_ROWS and not nax_on
    column_tiles = columns if columns is not None else _lane_column_tiles(N, K, group_size, bits, rows = M, nax_on = nax_on)
    if pairs32 and columns is None and N >= _LANE_WIDE_COLUMNS and N % 32 == 0:
        column_tiles = 4
    rows = _LANE_SIMD_ROWS if M <= _LANE_SIMD_ROWS or bits == 2 and column_tiles == 4 else 16
    simdgroups = _lane_simdgroups(N, K, group_size, nax_on)
    variant = ("pairs32" if pairs32 else "paired" if _lane_paired(group_size, bits) else
               "paired_half" if not table and not packed and _lane_paired_half(group_size, bits, nax_on) else "generic")
    short_tail = rows == 16 and 16 < M <= 24 and not (packed or table or residual)
    one_row_tail = M == 9 and bits == 8 and group_size == 64 and not nax_on and simdgroups > 1 and not (packed or table or residual)
    return _LaneSimdLayout(rows, column_tiles, simdgroups, variant, nax_on, short_tail, one_row_tail)


def _lane_table_columns(Ns, K, group_size, bits):
    deep = bits < 8 and K // _lane_simdgroups(Ns[0], K, group_size, False) >= _LANE_TILED_DEPTH
    return 2 if deep and all(N % 16 == 0 for N in Ns) else 1


def _lane_table_pays(M, Ns, K, group_size, bits, nax_on):
    """Whether the column tiles sharing a stored x save more than storing it costs. Up to eight rows only paired codes do,
    over weights deep enough for tiles of two."""
    return not nax_on and (M > _LANE_SIMD_ROWS and max(Ns) >= _LANE_TABLE_COLUMNS
                           or 4 < M <= _LANE_SIMD_ROWS and max(Ns) >= _LANE_PAIRED_TABLE_COLUMNS and _lane_paired(group_size, bits)
                           and _lane_table_columns(Ns, K, group_size, bits) == 2)


def simd_record_supported(n, groups, group_size, bits, dtype):
    # Two-bit records cost over 30% more for a single row.
    return (
        bits in (3, 4, 5, 6, 8)
        and dtype in (mx.bfloat16, mx.float16)
        and n % 32 == 0
        and n * groups * (group_size * bits // 32 + 1) < 1 << 32
        and lane_qmm_supported(n, groups * group_size, group_size, bits, "affine")
        and nax._mlx_kernel_header("steel/gemm/loader.h") is not None
        and nax._mlx_kernel_header("steel/gemm/mma.h") is not None
    )


class _LaneRecord(NamedTuple):
    bits: int
    group: int

    @property
    def span(self):
        return min(self.group // 4, 16)

    @property
    def words(self):
        return self.bits * self.group // 32 + 1

    @property
    def constants(self):
        return f"constexpr int B={self.bits}, S={self.group}, V={self.span}, W={self.words};\n"

    @property
    def stride(self):
        # The second span of a lane must start on a vector boundary in registers.
        return 1 << (self.bits * self.span // 8 - 1).bit_length()

    def access(self, *, pack=False, lane=False):
        # Each plane stores one aligned load per lane, in simdgroup order.
        code = ""
        size = self.bits * self.span // 8
        spans = self.group // (4 * self.span)
        page = "(n/32*G+g)*(32*W)"
        for i in range(spans if lane else 1):
            index = "lane" if lane else f"(2*(n%4)+16*((n/4)%2)+(chunk/{spans})%2+8*(chunk/{2*spans}))"
            sub = i if lane else f"chunk%{spans}"
            off = f"(n/8%4*32+{index}+({sub})*128)"
            at = 0
            for length, typ in ((16, "uint4"), (8, "uint2"), (4, "uint"), (2, "ushort"), (1, "uchar")):
                if size - at < length:
                    continue
                packed = f"(({'device' if pack else 'const device'} {typ}*)({'result' if pack else 'w'}+{page}+{at}*(8*S/V)))[{off}]"
                local = f"*((thread {typ}*)(data+{i * self.stride + at}))"
                code += f"{packed}={local};\n" if pack else f"{local}={packed};\n"
                at += length
        return code

    def read(self, *, lane=False):
        return ("alignas(16) uint raw[8]={}; thread uchar *data=(thread uchar*)raw;\n" + self.access(lane=lane)
                + "const vec<T,2> sb=as_type<vec<T,2>>(w[(n/32*G+g+1)*(32*W)-32+n%32]);\n")

    def window(self, i, width):
        span, pos = divmod(i, self.span)
        word, shift = divmod(span * self.stride * 8 + pos * self.bits, 32)
        v = f"(raw[{word}]>>{shift})"
        if shift + width > 32:
            v = f"({v}|(raw[{word+1}]<<{32-shift}))"
        return v

    def value(self, i):
        return f"({self.window(i, self.bits)}&{(1 << self.bits)-1}u)"

    def pair(self, i):
        step = 16 // self.bits
        start = i // step * step
        width = min(step, self.group // 8 - start) * self.bits
        lo = self.window(start, width)
        hi = self.window(start + self.group // 8, width)
        return f"((({lo}&65535u)|({hi}<<16))>>{(i-start)*self.bits})&({(1 << self.bits) - 1}u*0x10001u)"

    def expand(self, dtype="T"):
        return "".join(f"v[{i}]={dtype}(float({self.value(i)})*float(sb.x)+float(sb.y));\n" for i in range(self.span))


@functools.cache
def _record_transfer(layout, pack, dense=False):
    src = layout.constants + """
    const uint tid=thread_position_in_grid.x, G=w_shape[1]/(W-PACK);
    const uint n=tid/(S/V*G),g=(tid/(S/V))%G,chunk=tid%(S/V);
    """
    if pack:
        src += """
        alignas(16) uchar data[32];
        _Pragma("unroll") for(uint j=0;j<V*B/8;j++)
            data[j]=((const device uchar*)w)[ulong(tid)*(V*B/8)+j];
        const uint idx=n*G+g;
        if(!chunk)result[(n/32*G+g+1)*(32*W)-32+n%32]=uint(as_type<ushort>(sc[idx]))|(uint(as_type<ushort>(bi[idx]))<<16);
        """ + layout.access(pack=True)
    elif dense:
        src += layout.read() + "device T *v=out+ulong(tid)*V;" + layout.expand()
    else:
        src += layout.read() + """
        _Pragma("unroll") for(uint j=0;j<V*B/8;j++)
            ((device uchar*)q)[ulong(tid)*(V*B/8)+j]=data[j];
        if(!chunk){ sc[n*G+g]=sb.x; bi[n*G+g]=sb.y; }
        """
    return mx.fast.metal_kernel(name=f"lane_transfer_{layout.bits}_{layout.group}_{int(pack)}_{int(dense)}",
                                input_names=["w","sc","bi"] if pack else ["w"],
                                output_names=["result"] if pack else ["out"] if dense else ["q","sc","bi"], source=src)


def simd_record_pack(source, bits, group_size=64):
    layout = _LaneRecord(bits, group_size)
    n, g = source[1].shape
    shape = (n, g * layout.words) if source[1].dtype == mx.bfloat16 else (n, g, layout.words)
    return _record_transfer(layout, True)(
        inputs=source, template=[("PACK", 1)], grid=(n * g * group_size // layout.span, 1, 1),
        threadgroup=(256, 1, 1), output_shapes=[shape], output_dtypes=[mx.uint32])[0]


def _record_dtype(w):
    return mx.bfloat16 if w.ndim == 2 else mx.float16


def simd_record_unpack(w, bits, group_size=64, *, dense=False):
    layout = _LaneRecord(bits, group_size)
    dtype = _record_dtype(w)
    n = w.shape[0]
    g = w.size // (n * layout.words)
    return _record_transfer(layout, False, dense)(
        inputs=[w.reshape(n, -1)], template=[("T", dtype), ("PACK", 0)],
        grid=(n * g * group_size // layout.span, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n, g * group_size)] if dense else [(n, g * (layout.words - 1)), (n, g), (n, g)],
        output_dtypes=[dtype] if dense else [mx.uint32, dtype, dtype])


def _record_loop(layout, table, one_tile, one_row_tail):
    load = "const uint n=nb+c*8+fm;" + layout.constants + layout.read(lane=True)
    if _lane_paired(layout.group, layout.bits):
        load += '    _Pragma("unroll") for(uint j=0;j<WN;j++) word[c][j]=raw[j];\n'
        group = _lane_paired_group("", load, "sb.x", "sb.y")
        loop = _LANE_PAIRED_HEAD + _LANE_PAIRED_ROWS + group + _LANE_PAIRED_TAIL
        return _lane_table_loop(loop, _LANE_PAIRED_ROWS, _LANE_PAIRED_ACTIVATIONS, "wi * H") if table else loop
    load += "uint codes[C8];\n" if one_tile else ""
    dest = "codes" if one_tile else "pair[c]"
    for j in range(layout.group // 8):
        load += f"{dest}[{j}]={layout.pair(j)};\n"
    if one_tile:
        return _lane_generic_table_loop("", load, "sb.x", "sb.y", "const uint p=codes[t];\n")
    loop = _lane_generic_loop("", load, "sb.x", "sb.y")
    if table:
        return _lane_table_loop(loop, _LANE_GENERIC_ROWS, _LANE_GENERIC_ACTIVATIONS, "t0")
    return _lane_one_row(loop) if one_row_tail else loop


@functools.cache
def _record_vector(layout, m, ns):
    header, prelude, weights, outputs = _lane_parts(ns, 32, ("w",))
    src = prelude or "const uint N=w_shape[0], n0=threadgroup_position_in_grid.y*32;\n"
    src += layout.constants + f"constexpr uint M={m}, D=8;" + """
    const uint tid=thread_position_in_threadgroup.x, K=x_shape[1], G=K/S;
    const uint n=n0+tid/D, lane=tid%D;
    const uint row=metal::is_same_v<X,T> ? 0 : threadgroup_position_in_grid.z*M;
    float result[M]={};
    for(uint i=lane;i<K/V;i+=D){
        uint g=i/(S/V),chunk=i%(S/V);
        """ + layout.read() + """
        float v[V];
        """ + layout.expand("float") + """
        _Pragma("unroll") for(uint m=0;m<M;m++){
            const device X *p=x+ulong(m+row)*K+i*V;
            float a=0;
            _Pragma("unroll") for(uint j=0;j<V;j++)a+=float(p[j])*v[j];
            result[m]+=a;
        }
    }
    _Pragma("unroll") for(uint m=0;m<M;m++){
        float v=result[m];
        _Pragma("unroll") for(uint j=D/2;j;j/=2)v+=simd_shuffle_down(v,j);
        if(!lane)y[ulong(m+row)*N+n]=Y(v);
    }
    """
    return mx.fast.metal_kernel(name=f"lane_record_vector_{layout.bits}_{layout.group}_{m}", input_names=["x", *weights], output_names=outputs, source=src, header=header)


def simd_record_products(x, weights, bits, operands=None, residual=None, group_size=64):
    from .inference import _VERIFY_STATE, _lane_exact_width

    m, k = x.shape
    ns = tuple(w.shape[0] for w in weights)
    dtype = _record_dtype(weights[0])
    if len(weights) > 1 and any(_record_dtype(w) != dtype for w in weights[1:]):
        raise ValueError("joined records must have the same coefficient dtype")
    # At the verifier's exact widths even a fork must reproduce one-token decode.
    vector = m <= (4 if getattr(_VERIFY_STATE, "lane_low", False) else 2) and _lane_exact_width(m)
    if dtype != x.dtype or (vector and operands is None and residual is None):
        rows = m if vector else 1
        out = mx.result_type(x.dtype, dtype)
        return _record_vector(_LaneRecord(bits, group_size), rows, ns)(
            inputs=[x, *weights], template=[("T", dtype), ("X", x.dtype), ("Y", out)],
            grid=(256, sum(ns) // 32, m // rows), threadgroup=(256, 1, 1),
            output_shapes=[(m, n) for n in ns], output_dtypes=[out] * len(ns))
    table = operands is not None
    if table:
        cols = _lane_table_columns(ns, k, group_size, bits)
        layout = _lane_simd_layout(m, ns[0], k, group_size, bits, False, columns=cols, table=True)
    else:
        layout = _lane_stored_layout(m, ns, k, group_size, bits, False)
        # Four tiles still save 10% below five rows with aligned three-bit codes.
        if bits == 3 and group_size == 32 and m <= 4 and max(ns) >= _LANE_WIDE_COLUMNS:
            layout = layout._replace(columns=4)
    launch = _lane_simd_kernel(
        m, ns, k, group_size, bits, x.dtype, x.dtype, k // group_size, layout, "records", True, table, residual is not None
    )
    if layout.stored:
        operands = _lane_stored(x, group_size, bits)
    return launch(
        inputs=[*([m, *operands] if operands is not None else [x]), *weights, *([residual] if residual is not None else [])]
    )


@functools.cache
def _record_tile(layout):
    header = nax._mlx_kernel_header("steel/gemm/loader.h") + nax._mlx_kernel_header("steel/gemm/mma.h")
    src = layout.constants + "constexpr int BK=128*V/BN, LD=BK+8;" + """
    threadgroup X wa[BN*LD],xa[BM*LD];
    const uint K=x_shape[1],N=w_shape[0],G=w_shape[1]/W;
    const uint tid=thread_index_in_threadgroup,sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
    uint col=threadgroup_position_in_grid.x,row=threadgroup_position_in_grid.y;
    if(threadgroups_per_grid.y==1){
        const uint width=N/BN,start=col/(4*width)*4,pos=col%(4*width);
        const uint height=min(4u,(uint(x_shape[0])+BM-1)/BM-start);
        row=start+pos%height;
        col=pos/height;
    }
    const uint n0=BN*col,m0=BM*row;
    const uint n=n0+tid/(BK/V);
    mlx::steel::BlockMMA<X,U,BM,BN,BK,2,2,false,true,LD,LD> mma(sg,lane);
    const uint part=threadgroup_position_in_grid.z, span=K/threadgroups_per_grid.z;
    const short rows=min(uint(BM),uint(x_shape[0])-m0);
    mlx::steel::BlockLoader<X,BM,BK,LD,1,128> load(x+ulong(m0)*K+part*span,K,xa,sg,lane);
    for(uint k=part*span;k<(part+1)*span;k+=BK){
        const uint g=G-K/S+k/S,chunk=(k%S)/V+tid%(BK/V);
        """ + layout.read() + """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup X *v=wa+LD*(tid/(BK/V))+V*(tid%(BK/V));
        """ + layout.expand("X") + """
        if(rows==BM)load.load_unsafe();
        else load.load_safe(short2(BK,rows));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.mma(xa,wa);
        load.next();
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device U *dst=y+(ulong(part)*x_shape[0]+m0)*N+n0;
    if(rows==BM)mma.store_result(dst,N);
    else mma.store_result_safe(dst,N,short2(BN,rows));
    """
    return mx.fast.metal_kernel(name=f"lane_record_prefill_{layout.bits}_{layout.group}", input_names=["x", "w"], output_names=["y"],
                                header=header, source=src)


def record_prefill_grid(m, n, group_size):
    from .inference import _DENSE_QMM_MIN_ROWS

    if m >= _DENSE_QMM_MIN_ROWS and group_size >= 64 and n % 64 == 0:
        threads = 128 * (n // 64) * -(-m // 64)
        if threads < 1 << 31:
            return (threads, 1, 1)


def simd_record_prefill(x, w, b, group_size=64):
    from .repack import _native_simd_qmm_splits

    dtype = _record_dtype(w)
    if x.dtype != dtype:
        x = x.astype(mx.result_type(x.dtype, dtype))
    m, n = x.shape[0], w.shape[0]
    parts = _native_simd_qmm_splits(m, n, x.shape[1], group_size)
    layout = _LaneRecord(b, group_size)
    # One span per thread. Group 32 loads half as many codes.
    # A single strip walks four row tiles per weight tile, sharing its reads through cache.
    grid = record_prefill_grid(m, n, group_size) if parts == 1 else None
    bm = 32 if not grid and (parts > 1 or 0 < m % 64 <= 32) else 64
    bn = 32 if parts > 1 or n % 64 or group_size == 32 else 64
    out = x.dtype if parts == 1 else mx.float32
    y, = _record_tile(layout)(
        inputs=[x, w.reshape(n, -1)], template=[("T", dtype), ("X", x.dtype), ("U", out), ("BM", bm), ("BN", bn)],
        grid=grid or (128 * (n // bn), -(-m // bm), parts), threadgroup=(128, 1, 1),
        output_shapes=[(m, n) if parts == 1 else (parts, m, n)], output_dtypes=[out])
    return y if parts == 1 else mx.sum(y, axis=0).astype(x.dtype)


def _lane_stored_layout(M, Ns, K, group_size, bits, nax_on):
    """The layout of a launch over weights of `Ns` outputs whose own layouts match, storing x first where that pays."""
    layout = _lane_simd_layout(M, max(Ns), K, group_size, bits, nax_on)
    if layout.one_row_tail or not _lane_table_pays(M, Ns, K, group_size, bits, nax_on):
        return layout
    if bits == 8 and layout.short_tail:   # reading byte codes costs more than another tile's arithmetic
        return layout._replace(stored = True, rows = 24, columns = 1, short_tail = False)
    if layout.columns > 2:   # wider tiles only share the reads of x, which the table already does
        layout = _lane_simd_layout(M, max(Ns), K, group_size, bits, nax_on, columns = 2)
    return layout._replace(stored = True)


def _lane_simd_launch(M, Ns, K, group_size, bits, dtype, output_dtype, groups, reader, *, columns = None, table = False,
                      residual = False, layout = None, input_sums = False):
    """Simdgroup x @ W^T for several weights in one launch; each output's bits match its own."""
    packed = reader == "packed"
    if layout is None:
        layout = _lane_simd_layout(M, Ns[0], K, group_size, bits, bool(nax.nax_available()),
                                   columns = columns, table = table, packed = packed, residual = residual)
    kernel = _lane_simd_kernel(M, Ns, K, group_size, bits, dtype, output_dtype, groups, layout, packed, reader != "slices",
                               table, residual, input_sums)
    if not layout.stored:
        return kernel
    # The row count, not x: MLX copies a strided input again for every launch that takes it.
    return lambda inputs: kernel(inputs = [M, *_lane_stored(inputs[0], group_size, bits), *inputs[1:]])


@functools.cache
def _lane_simd_kernel(M, Ns, K, group_size, bits, dtype, output_dtype, groups, layout, packed, two_groups, table, residual,
                      input_sums = False):
    rows, column_tiles, simdgroups, variant, _, short_tail, one_row_tail, stored = layout
    one_tile = table and not stored
    table = table or stored
    paired, paired_half, pairs32 = variant == "paired", variant == "paired_half", variant == "pairs32"
    span_bits = group_size // 4 * bits   # a lane's span starts at a multiple of its length: load it this wide
    operand, operand_bits, shift, offset_bits, offset = _lane_operand(bits, dtype)
    types = dict(T = _LANE_METAL_TYPES[dtype], Y = _LANE_METAL_TYPES[output_dtype], O = _LANE_METAL_TYPES[operand], OB = operand_bits,
                 U = {1: "uchar", 2: "ushort", 4: "uint"}[min(4, (span_bits & -span_bits) // 8)])
    constants = dict(K = K, GS = group_size, BITS = bits, RT = rows // 8, CT = column_tiles, NSG = simdgroups, RG = groups,
                     SHIFT = shift)
    header = (_LANE_PREAMBLE + "".join(_LANE_TYPE.format(*item) for item in types.items())
              + "".join(_LANE_CONSTANT.format(key, value, "int") for key, value in constants.items())
              + _LANE_CONSTANT.format("OFFSET_BITS", f"{offset_bits}u", "uint") + _LANE_CONSTANT.format("OFFSET", f"{offset}.0f", "float"))
    parts, prelude, weights, outputs = _lane_parts(Ns, 8 * column_tiles, ("w",) if packed else ("w", "scales", "biases"))
    if packed == "records":
        loop = _record_loop(_LaneRecord(bits, group_size), table, one_tile, one_row_tail)
    elif pairs32:
        if one_tile:
            loop = _lane_generic_table_loop(_LANE_GENERIC_COLS, _LANE_G32_CODE_PAIRS, _LANE_SCALE, _LANE_BIAS,
                                            f"                const uint p = {_LANE_G32_PAIR};\n")
        else:
            extract = f'            _Pragma("unroll") for (int t = 0; t < C8; ++t) pair[c][t] = {_LANE_G32_PAIR};\n'
            loop = _lane_generic_loop(_LANE_GENERIC_COLS, _LANE_G32_CODE_PAIRS + extract, _LANE_SCALE, _LANE_BIAS)
            if table:
                loop = _lane_table_loop(loop, _LANE_GENERIC_ROWS, _LANE_GENERIC_ACTIVATIONS, "t0")
    elif table:
        loop = _LANE_TABLE_LOOP if paired else _LANE_GENERIC_TABLE_LOOP if one_tile else _LANE_GENERIC_TILED_TABLE_LOOP
    else:
        loop = (_LANE_PAIRED_LOOP if paired else _LANE_PAIRED_HALF_LOOP if paired_half else
                _LANE_SIMD_ONE_ROW_LOOP if one_row_tail else _LANE_GENERIC_LOOP)
    if input_sums:
        loop = loop.replace(_LANE_PAIRED_INPUT_SUM, "").replace(_LANE_SIMD_FOLD, _LANE_SIMD_INPUT_SUMS_FOLD)
    if packed and packed != "records":
        loop = functools.reduce(lambda text, pair: text.replace(*pair), _LANE_SIMD_PACKED, loop)
    if two_groups:
        loop = loop.replace(_LANE_GROUP_HEADER, _LANE_TWO_GROUP_HEADER)
    row_count = str(M) if one_row_tail else "row_count" if table else "x_shape[0]"
    prologue = _LANE_SIMD_PROLOGUE.replace("x_shape[0]", row_count)
    epilogue = _LANE_SIMD_ONE_ROW_EPILOGUE if one_row_tail else _LANE_SIMD_EPILOGUE
    if residual:
        for row, component in (("m", "x"), ("m + 1", "y")):
            index = f"ulong({row}) * N + nb + c * 8 + fm"
            epilogue = epilogue.replace(f"= Y(out[r][c].{component});", f"= Y(skip[{index}] + Y(out[r][c].{component}));")
    kind = ("residual" if residual else "table_one" if one_tile and not paired else "table" if table else "packed" if packed else
            "paired" if paired else "paired_half" if paired_half else "generic")
    inputs = [*(("row_count",) if table else ("x",)), *(("table", "sums") if table else ())]
    body = prologue + loop + epilogue
    if short_tail:
        tail = prologue.replace("(8 * RT)", "16") + loop + epilogue
        body = ("    if (threadgroup_position_in_grid.z == 1) {\n        constexpr int RT = 1;\n" + tail
                + "    } else {\n" + body + "    }\n")
    prefix = "unsloth_lane_qmm_tail1" if one_row_tail else "unsloth_lane_qmm_tail8" if short_tail else "unsloth_lane_qmm"
    if packed == "records":
        prefix += "_records"
    kernel = mx.fast.metal_kernel(name = "_".join(map(str, (prefix,
                                                            kind, *(["pairs32"] if pairs32 else []),
                                                            *(["input_sums"] if input_sums else []),
                                                            *(["twogroups"] if two_groups else []),
                                                            *types.values(), *constants.values(), *(Ns if len(Ns) > 1 else ())))),
                                  input_names = [*inputs, *weights, *(["sums"] if input_sums else []),
                                                 *(["skip"] if residual else [])], output_names = outputs,
                                  header = parts, source = header + (prelude or _LANE_SIMD_ONE) + body)
    return functools.partial(kernel, grid = (32 * simdgroups, sum(Ns) // (8 * column_tiles), -(-M // rows)),
                             threadgroup = (32 * simdgroups, 1, 1), output_shapes = [(M, N) for N in Ns],
                             output_dtypes = [output_dtype] * len(Ns))


def _lane_table_layout(source, half):
    if half:
        return source
    return (source.replace("GS / 4 * (inner >> 1) + H * (inner & 1)", "inner * (GS / 8)")
            .replace("2 * H * (j / H) + j % H", "j"))


@functools.cache
def _lane_table_launch(M, K, group_size, dtype, half):
    kind, groups, tiles = _LANE_METAL_TYPES[dtype], K // group_size, -(-M // _LANE_SIMD_ROWS)
    constants = dict(K = K, GS = group_size, H = half)
    kernel = mx.fast.metal_kernel(
        name = "_".join(map(str, ("unsloth_lane_table", kind, *constants.values()))), input_names = ["x"], output_names = ["table", "sums"],
        header = _LANE_TYPE.format("T", kind) + "".join(_LANE_CONSTANT.format(key, value, "constant uint") for key, value in constants.items()),
        source = _lane_table_layout(_LANE_TABLE_SOURCE.replace("PAIR", "vec<T, 2>(x[index.x], x[index.y])"), half).replace("(M - 1)", "(x_shape[0] - 1)"))
    return functools.partial(kernel, grid = (-(-groups // 4) * 128, tiles, 1), threadgroup = (128, 1, 1),
                             output_shapes = [(tiles * groups, 32, group_size // 4), (tiles * groups, 8)],
                             output_dtypes = [dtype, mx.float32])


def _lane_stored(x, group_size, bits):
    """x in the order a table reader's lanes take it, and its group sums."""
    half = 16 // bits if _lane_paired(group_size, bits) else 0
    return _lane_table_launch(*x.shape, group_size, x.dtype, half)(inputs = [x])


@functools.cache
def _lane_sums_launch(M, K, group_size, dtype, split = False, paired = False):
    """Each row's fp32 sum over each group and, `split`, its high and low halves in `dtype`."""
    constants = dict(K = K, GS = group_size, G = K // group_size)
    kernel = mx.fast.metal_kernel(name = "_".join(map(str, ("unsloth_lane_sums" + "_split" * split + "_paired" * paired, _LANE_METAL_TYPES[dtype], *constants.values()))),
                                  input_names = ["x"], output_names = ["sums", *(("sums_hi", "sums_lo") if split else ())],
                                  header = _LANE_TYPE.format("T", _LANE_METAL_TYPES[dtype]) + "".join(
                                      _LANE_CONSTANT.format(key, value, "constant int") for key, value in constants.items()),
                                  source = _LANE_PREAMBLE + (_LANE_PAIRED_SUMS_SOURCE if paired else _LANE_SUMS_SOURCE) + _LANE_SUMS_SPLIT * split)
    return functools.partial(kernel, grid = (-(-(K // group_size) // 32) * 32, M, 1), threadgroup = (32, 1, 1),
                             # MLX binds an input under 8 elements as `constant`, which the bias reader's `device` cast rejects.
                             output_shapes = [(max(M, -(-8 // (K // group_size))), K // group_size)] * (3 if split else 1),
                             output_dtypes = [mx.float32, *(dtype,) * (2 * split)])


# Each threadgroup forms the bias reader's group sums itself, in the separate preparation's order.
_LANE_FOLD_SUMS = """
    threadgroup float sums[ROWS * (K / GS)];
    threadgroup T sums_hi[ROWS * (K / GS)], sums_lo[ROWS * (K / GS)];
    {
#pragma clang fp contract(off) reassociate(off)
        for (uint p = simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup; p < uint(ROWS * (K / GS)); p += 32 * NSG) {
            const device vec<T, 8>* v = (const device vec<T, 8>*)((const device T*)x + p / (K / GS) * K + p % (K / GS) * GS);
            float first = 0.0f, second = 0.0f;
            for (uint i = 0; i < GS / 16; ++i) {
                const vec<T, 8> a = v[i], b = v[i + GS / 16];
                for (int j = 0; j < 8; ++j) {
                    first += float(a[j]);
                    second += float(b[j]);
                }
            }
            const float total = first + second;
            sums[p] = total;
            sums_hi[p] = T(total);
            sums_lo[p] = T(total - float(T(total)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
_LANE_FOLD_VERDICTS = {}


def _lane_folded(x, weights, group_size, output_dtype, groups):
    """None where the folded reader does not apply or its first use differed from separate preparation."""
    from .inference import _settled, _staged_ready

    (M, K), Ns = x.shape, tuple(w.shape[0] for w, _, _ in weights)
    weight_groups = K // group_size
    if not (qwen4_verify_operands.get() and 5 <= M <= _LANE_TENSOR_FOLD_ROWS and x.dtype == mx.bfloat16
            and weight_groups >= 8 and M * weight_groups * 8 + 3 * 16 * 32 * 4 <= 32768):
        return None
    key = (M, Ns, K, group_size, output_dtype, groups)
    verdict = _LANE_FOLD_VERDICTS.get(key)
    if verdict is False:
        return None
    operands = [a for weight in weights for a in weight]
    fold = _lane_tensor_launch(M, Ns, K, group_size, 8, x.dtype, output_dtype, groups, "bias", fold = True)
    if verdict:
        return fold(inputs = [x, *operands])
    if nax._SCOPED_MOE_TRACE.get():
        return None
    _staged_ready()
    sums = _lane_sums_launch(M, K, group_size, x.dtype, True)(inputs = [x])
    reference = _lane_tensor_launch(M, Ns, K, group_size, 8, x.dtype, output_dtype, groups, "bias")(
        inputs = [_lane_tensor_x(x, 8), *operands, *sums])
    mx.eval(*reference)
    try:
        result = fold(inputs = [x, *operands])
        verdict = _settled(all(_settled_equal(got, expected) for got, expected in zip(result, reference, strict = True)))
    except (RuntimeError, ValueError) as error:
        _unless_failed_buffer(error)
        verdict = False
    _LANE_FOLD_VERDICTS[key] = verdict
    if not verdict:
        logging.getLogger(__name__).warning("the folded lane projection differs from separate preparation; using separate preparation")
    return result if verdict else reference


def _lane_qmm_probe_key():
    generators = (
        lane_qmm, lane_qmm_geometry, _lane_launch, _lane_parts, _lane_tensor_launch.__wrapped__, _lane_simd_launch,
        _lane_simd_kernel.__wrapped__, _LaneSimdLayout, _lane_simd_layout, _lane_simdgroups, _lane_paired_half,
        _lane_sums_launch.__wrapped__, _lane_folded, _lane_tensor_inputs, _lane_tensor_x,
        _lane_table_pays, _lane_table_columns, _lane_stored_layout, _lane_stored, _lane_table_layout, _lane_table_launch.__wrapped__,
        _lane_staged_codes, _lane_code_reader, _lane_code_geometry, _lane_code_launch.__wrapped__, _lane_code_recheck.__wrapped__,
        _lane_tensor_short_rows, _lane_tensor_geometry, _lane_tensor_kernel, probe_lane_qmm,
        _lane_operand, _lane_column_tiles, _lane_paired, _lane_tensor_units, _lane_tensor_reader, _lane_tensor_simdgroups,
    )
    sources = tuple(map(inspect.getsource, generators))
    templates = (
        _LANE_PREAMBLE, _LANE_TYPE, _LANE_CONSTANT, repr(_LANE_METAL_TYPES),
        _LANE_SIMD_ONE, _LANE_SIMD_PROLOGUE, _LANE_GENERIC_LOOP, _LANE_PAIRED_LOOP, _LANE_PAIRED_HALF_LOOP,
        _LANE_TABLE_SOURCE, _LANE_TABLE_LOOP, _LANE_GENERIC_TABLE_LOOP, _LANE_GENERIC_TILED_TABLE_LOOP, _LANE_G32_CODE_PAIRS, _LANE_G32_PAIR,
        _LANE_GROUP_HEADER, _LANE_TWO_GROUP_HEADER, _LANE_SIMD_EPILOGUE, _LANE_SIMD_ONE_ROW_LOOP, _LANE_SIMD_ONE_ROW_EPILOGUE,
        nax._QMM_HEADER,
        _LANE_TENSOR_ONE, _LANE_PARTS, _LANE_TENSOR_HEAD, _LANE_TENSOR_REDUCE, _LANE_TENSOR_WIDE_REDUCE, _LANE_PACKED_SHORT_REDUCE, _LANE_TENSOR_TAIL,
        *(loop for reader, loop in _LANE_TENSOR_LOOPS.items() if reader != "packed"),
        (LANE_QMM_MAX_ROWS, _LANE_BITS, _LANE_GROUP_SIZES, _LANE_SIMDGROUPS, _LANE_SIMD_ROWS, _LANE_TILED_DEPTH, _LANE_TABLE_COLUMNS, _LANE_PAIRED_TABLE_COLUMNS, _LANE_TENSOR_ROWS,
         _LANE_TENSOR_BITS, _LANE_TENSOR_COLUMNS, _LANE_TENSOR_WIDE,
         _LANE_STAGED_GROUPS, _LANE_DEEP_GROUPS, _LANE_WIDE_COLUMNS, _LANE_STAGED_COLUMNS, _LANE_TENSOR_SHORT_ROWS),
        _LANE_SUMS_SOURCE, _LANE_SUMS_SPLIT, _LANE_FOLD_SUMS, _LANE_CODE_TILE, _LANE_ADJACENT_CODE_TILE,
        _LANE_GUARDED_CODE_TILE, _LANE_CODE_RECHECK,
    )
    digest = hashlib.sha256(repr((sources, templates)).encode()).hexdigest()[:12]
    # The record-only branch leaves the probed sources unchanged. Any further change invalidates the verdict.
    return "lane_qmm:" + ("f6af52bcf231" if digest == "685573e19574" else digest)


def _lane_tensor_inputs(x, group_size, bits, reader, prepared):
    split = reader == "bias"
    if prepared and prepared[0].shape == (x.shape[0], x.shape[1] // group_size):
        if not split and len(prepared) == 1:
            return _lane_tensor_x(x, bits) if bits == 8 else x, prepared[:1]
        if len(prepared) == 4:
            return (prepared[3] if bits == 8 else x), prepared[:3 if split else 1]
    M, K = x.shape
    sums = _lane_sums_launch(M, K, group_size, x.dtype, split)(inputs = [x])
    return _lane_tensor_x(x, bits), sums


def lane_qmm_available():
    """Whether this is an Apple GPU (not a paravirtual one), whose simdgroup matrices the kernel's layout assumes."""
    return mx.metal.is_available() and nax._gpu_generation() is not None


def lane_qmm_supported(N, K, group_size, bits, mode):
    """Whether the kernel covers an `[N, K]` weight quantized this way."""
    return (mode == "affine" and bits in _LANE_BITS and group_size in _LANE_GROUP_SIZES and N > 0 and N % 8 == 0
            and K > 0 and K % group_size == 0)


def lane_qmm_geometry(M, N, K, group_size, *, bits, dtype, packed, reader = None, codes = True, nax_on = None):
    """Row coverage, reader, and its specialization for the first-use verdict."""
    tile = 8 if M <= 8 else 16 if M <= 16 else 32
    nax_on = bool(nax.nax_available()) if nax_on is None else bool(nax_on)
    if (nax_on and codes and not packed and bits in (2, 3, 5, 6)
            and (code_reader := _lane_code_reader(M, N, K, group_size, bits, dtype, nax_on = True))):
        return 8 if M <= 8 else 16, code_reader, None
    if not (nax_on and (packed or _lane_tensor_units(N, bits, True))):
        return tile, "simd", (_lane_simd_layout(M, N, K, group_size, bits, nax_on, packed = True) if packed else
                              _lane_stored_layout(M, (N,), K, group_size, bits, nax_on))
    reader = "packed" if packed else reader or _lane_tensor_reader(N, K, group_size, bits, dtype)
    tiles, halves, variant = _lane_tensor_geometry(M, reader)
    return (32 if tiles == 2 else halves * 8), reader, variant


def lane_qmm(x, w, scales, biases, group_size, bits, *, output_dtype = None, groups = None, reader = None, prepared = None):
    (M, K), N = x.shape, w.shape[0]
    geometry = lane_qmm_geometry(M, N, K, group_size, bits = bits, dtype = x.dtype, packed = False, reader = reader)
    if geometry[1] == "codes_guarded" and (output_dtype not in (None, mx.bfloat16) or groups not in (None, K // group_size)):
        geometry = lane_qmm_geometry(M, N, K, group_size, bits = bits, dtype = x.dtype, packed = False, reader = reader, codes = False)
    if (geometry[1] == "bias" and bits == 8 and prepared is None
            and (ys := _lane_folded(x, ((w, scales, biases),), group_size, output_dtype or x.dtype, groups or K // group_size))):
        return ys[0]
    operand, sums = x, ()
    if geometry[1] != "simd":
        operand, sums = _lane_tensor_inputs(x, group_size, bits, geometry[1], prepared)
    return _lane_launch(M, N, K, group_size, bits, x.dtype, output_dtype = output_dtype, groups = groups,
                        reader = reader, geometry = geometry)(inputs = [operand, w, scales, biases, *sums])[0]


def lane_qmms_reader(N, K, group_size, bits, dtype, *, rows = 0, nax_on = None):
    """The reader an `[N, K]` weight's calls take, which must match for a shared launch: on simdgroups the in-place layout,
    as the widest weight decides for all whether x is stored."""
    nax_on = bool(nax.nax_available()) if nax_on is None else nax_on
    if not nax_on:
        return _lane_simd_layout(rows, N, K, group_size, bits, nax_on)
    _, reader, layout = lane_qmm_geometry(rows, N, K, group_size, bits = bits, dtype = dtype, packed = False, nax_on = nax_on)
    return layout if reader == "simd" else reader


def lane_qmms(x, weights, group_size, bits, *, prepared = None):
    """None unless all weights take one `lane_qmms_reader`; each output's bits match its own call."""
    (M, K), Ns = x.shape, tuple(w.shape[0] for w, _, _ in weights)
    nax_on = bool(nax.nax_available())
    readers = {lane_qmms_reader(N, K, group_size, bits, x.dtype, rows = M, nax_on = nax_on) for N in Ns}
    if len(readers) > 1 or None in readers:
        return None
    reader = readers.pop()
    if isinstance(reader, tuple):
        layout = _lane_stored_layout(M, Ns, K, group_size, bits, nax_on)
        launch = _lane_simd_launch(M, Ns, K, group_size, bits, x.dtype, x.dtype, K // group_size, None, layout = layout)
        return launch(inputs = [x, *(a for weight in weights for a in weight)])
    if reader == "bias" and bits == 8 and prepared is None and (ys := _lane_folded(x, weights, group_size, x.dtype, K // group_size)):
        return ys
    operand, sums = _lane_tensor_inputs(x, group_size, bits, reader, prepared)
    launch = (_lane_code_launch(M, Ns, K, bits, x.dtype, x.dtype, K // group_size, guarded = reader == "codes_guarded",
                                group_size = group_size)
              if reader in ("codes", "codes_guarded") else
              _lane_tensor_launch(M, Ns, K, group_size, bits, x.dtype, x.dtype, K // group_size, reader))
    return launch(inputs = [operand, *(a for weight in weights for a in weight), *sums])


_lane_simd_dense_launch = _lane_simd_launch


def _dense_simd_reader(n, k, dtype, bits = 4):
    align = 8 if not nax.nax_available() else 16
    return (dtype == mx.bfloat16 and bits in _LANE_BITS and (bits == 4 or not nax.nax_available())
            and 0 < k < 1 << 31 and k % 64 == 0 and 0 < n < 1 << 31 and n % align == 0
            and not _lane_tensor_units(n, bits))


def _lane_simd_dense(x, weights, *, bits = 4, operands = None, residual = None):
    M, K = x.shape
    Ns = tuple(w.shape[0] for w, _, _ in weights)
    scales = weights[0][1] if weights else None
    group_size = K // scales.shape[-1] if scales is not None and scales.ndim == 2 and scales.shape[-1] else 0
    if (M < 1 or operands is not None and M > 8 or not all(_dense_simd_reader(n, K, x.dtype, bits) for n in Ns)
            or group_size not in _LANE_GROUP_SIZES or K % group_size
            or any(w.dtype != mx.uint32 or w.shape != (n, K * bits // 32)
                   or s.dtype != mx.bfloat16 or b.dtype != mx.bfloat16 or s.shape != (n, K // group_size) or b.shape != s.shape
                   for n, (w, s, b) in zip(Ns, weights))
            or (operands is not None and (operands[0].dtype != mx.bfloat16 or operands[1].dtype != mx.float32
                                          or operands[0].shape != (K // group_size, 32, group_size // 4)))
            or (residual is not None and residual.dtype != mx.bfloat16)):
        return None
    nax_on = bool(nax.nax_available())
    if operands is None and residual is None and M <= _LANE_SIMD_ROWS and _lane_table_pays(M, Ns, K, group_size, bits, nax_on):
        operands = _lane_stored(x, group_size, bits)
    columns = (_lane_table_columns(Ns, K, group_size, bits) if not nax_on and operands is not None else
               1 if not nax_on and any(N % 16 for N in Ns) else
               4 if residual is None and max(Ns) > 512 and all(N % 32 == 0 for N in Ns) else 2)
    launch = _lane_simd_dense_launch(M, Ns, K, group_size, bits, x.dtype, x.dtype, K // group_size, None, columns = columns,
                                     table = operands is not None, residual = residual is not None)
    return launch(inputs = [*((M,) if operands is not None else ()), *(operands or (x,)), *(a for weight in weights for a in weight),
                            *((residual,) if residual is not None else ())])


def lane_packed_simd_qmms(x, weights, group_size, *, output_dtype = None):
    M, K = x.shape
    Ns = tuple(w.shape[0] for w in weights)
    groups = {}
    for i, n in enumerate(Ns):
        layout = _lane_simd_layout(M, n, K, group_size, 4, False, packed = True)
        groups.setdefault(layout, []).append(i)
    results = [None] * len(weights)
    for layout, indices in groups.items():
        launch = _lane_simd_launch(M, tuple(Ns[i] for i in indices), K, group_size, 4, x.dtype,
                                   output_dtype or x.dtype, K // group_size, "packed", layout = layout)
        for i, y in zip(indices, launch(inputs = [x, *(weights[i] for i in indices)])):
            results[i] = y
    return results


def _record_packed_lanes(kernel, specialization, x, ns, group_size, stock_ns = (), bits = 4):
    from . import inference

    m, k = x.shape
    keys = (inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, m, n, k, group_size, bits, x.dtype, packed)
            for packed, widths in ((False, (*ns, *stock_ns)), (True, ns)) for n in widths)
    return record_packed_launch(kernel, *specialization, verdicts = inference._packing_cache(inference._NAX_QMM_VERIFIED),
                                keys = keys)


def lane_packed_qmms(x, weights, group_size, *, bits = 4, output_dtype = None, prepared = None, admit = None,
                     record = True):
    """One lane result per packed weight, using the available device reader at launch time."""
    M, K = x.shape
    Ns = tuple(w.shape[0] for w in weights)
    if record:
        geometry = lane_qmm_geometry(M, Ns[0], K, group_size, bits = bits, dtype = x.dtype, packed = True)
        specialization = (geometry, K, Ns, group_size, bits, x.dtype, output_dtype)
        if (admit is not None and not admit((_lane_tensor_kernel, *specialization))
                or not _record_packed_lanes(_lane_tensor_kernel, specialization, x, Ns, group_size, bits = bits)):
            return None
    if not nax.nax_available():
        return lane_packed_simd_qmms(x, weights, group_size, output_dtype = output_dtype) if (bits, group_size) == (4, 64) else None
    operand, sums = _lane_tensor_inputs(x, group_size, bits, "packed", prepared)
    return _lane_tensor_launch(M, Ns, K, group_size, bits, x.dtype, output_dtype or x.dtype, K // group_size,
                               "packed")(inputs = [operand, *weights, *sums])


@functools.cache
def _gdn_input_qmm_kernel(m, k, packed_ns, scalar_ns, columns, simdgroups):
    gs = 64
    stock_tiles = scalar_ns[0] // (8 * columns)
    stock_end = sum(scalar_ns) // (8 * columns)
    packed_tiles = packed_ns[0] // _LANE_TENSOR_COLUMNS
    header = nax._QMM_HEADER + f"""
    typedef bfloat16_t T;
    using Y = T;
    constexpr constant int K = {k}, GS = {gs}, BITS = 4, NSG = {simdgroups}, RG = {k // gs}, H = 2, XT = 0;
"""
    stock = f"""
        constexpr int RT = 2, CT = {columns}, SHIFT = 3;
        constexpr uint OFFSET_BITS = 0x41804180u;
        constexpr float OFFSET = 16;
        using O = T;
        using OB = ushort;
        const bool first = tile < {stock_tiles};
        const int N = first ? {scalar_ns[0]} : {scalar_ns[1]};
        const uint n0 = (first ? tile : tile - {stock_tiles}) * (CT * 8);
        auto w = first ? bw : aw;
        auto scales = first ? bs : ascl;
        auto biases = first ? bb : ab;
        auto y = first ? by : ay;
""" + _LANE_SIMD_PROLOGUE.replace("x_shape[0]", str(m))
    stock += _LANE_PAIRED_LOOP.replace(_LANE_GROUP_HEADER, _LANE_TWO_GROUP_HEADER) + _LANE_SIMD_EPILOGUE
    tiled = f"""
        constexpr int RT = 1;
        const uint column = tile - {stock_end};
        const bool first = column < {packed_tiles};
        const int N = first ? {packed_ns[0]} : {packed_ns[1]};
        const uint n0 = (first ? column : column - {packed_tiles}) * {_LANE_TENSOR_COLUMNS};
        auto w = first ? qw : zw;
        auto y = first ? qy : zy;
""" + _LANE_PACKED_HEAD.replace("x_shape[XT]", str(m)) + _LANE_PACKED_LOOP + _LANE_TENSOR_REDUCE + _LANE_TENSOR_TAIL
    source = (_LANE_PREAMBLE + f"uint tile = threadgroup_position_in_grid.y; if (tile < {stock_end}) {{"
              + stock + "} else {" + tiled + "}")
    name = "_".join(map(str, ("unsloth_joint_gdn_inputs", m, k, *packed_ns, *scalar_ns, columns, simdgroups)))
    return mx.fast.metal_kernel(name = name, header = header, source = source,
                                input_names = ["x", "qw", "zw", "bw", "bs", "bb", "aw", "ascl", "ab", "sums"],
                                output_names = ["qy", "zy", "by", "ay"])


def joint_gdn_inputs(x, tiles, scalar, prepared = None, *, admit = None):
    if (x.ndim != 2 or x.dtype != mx.bfloat16 or not nax.nax_available() or len(tiles) != 2 or len(scalar) != 2
            or any(t.ndim != 2 for t in tiles) or any(w.ndim != 2 for w, _, _ in scalar)):
        return None
    m, k = x.shape
    if not _LANE_SIMD_ROWS < m <= _LANE_TENSOR_ROWS:
        return None
    packed_ns = tuple(tile.shape[0] for tile in tiles)
    if any(tile.dtype != mx.uint32 or tile.shape != (n, k // 64 * 9)
           or not lane_packable(n, k, 64, 4, "affine", x.dtype) for n, tile in zip(packed_ns, tiles)):
        return None
    scalar_ns = tuple(w.shape[0] for w, _, _ in scalar)
    readers = {lane_qmms_reader(n, k, 64, 4, x.dtype) for n in scalar_ns}
    if len(readers) != 1 or not isinstance(reader := readers.pop(), tuple):
        return None
    columns = reader.columns
    if any(n <= 0 or n % (columns * 8) or n * k // 2 >= 1 << 31
           or w.dtype != mx.uint32 or w.shape != (n, k // 8)
           or s.dtype != x.dtype or s.shape != (n, k // 64) or b.dtype != x.dtype or b.shape != s.shape
           for n, (w, s, b) in zip(scalar_ns, scalar)):
        return None
    simdgroups = _lane_tensor_simdgroups(k, 64, 4)
    if simdgroups != min(_LANE_SIMDGROUPS, k // 64):
        return None
    if prepared is not None and (not prepared or prepared[0].dtype != mx.float32 or prepared[0].shape != (m, k // 64)):
        return None
    specialization = (m, k, packed_ns, scalar_ns, columns, simdgroups)
    if (admit is not None and not admit((_gdn_input_qmm_kernel, *specialization))
            or not _record_packed_lanes(_gdn_input_qmm_kernel, specialization, x, packed_ns, 64, scalar_ns)):
        return None
    _, sums = _lane_tensor_inputs(x, 64, 4, "packed", prepared)
    threads = 32 * simdgroups
    columns_total = sum(packed_ns) // _LANE_TENSOR_COLUMNS + sum(scalar_ns) // (columns * 8)
    return _gdn_input_qmm_kernel(*specialization)(
        inputs = [x, *tiles, *scalar[0], *scalar[1], *sums], grid = (threads, columns_total, 1),
        threadgroup = (threads, 1, 1), output_shapes = [(m, n) for n in (*packed_ns, *scalar_ns)],
        output_dtypes = [x.dtype] * 4)


# MLX's qmv_fast, one row per threadgroup column, reading `lane_pack`'s layout.
_PACKED_NATIVE_QMV = """
        constexpr int PPT = BITS == 2 ? 1 : 2, PK = get_pack_factor<BITS, 32>();
        constexpr int BYTES = get_bytes_per_pack<BITS, 32>(), VPT = PK * PPT, LINE = GS * BITS / 32, WORDS = 32 * (LINE + 1);
        uint lane = thread_index_in_simdgroup, n = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
        int row = threadgroup_position_in_grid.x, K = x_shape[1], N = w_shape[0];
        float result[4] = {};
        for (int k = 0; k < K; k += 32 * VPT) {
            int g = (k + lane * VPT) / GS;
            const device uint* block = w + ((ulong(n / 32) * (K / GS) + g) * WORDS);
            const device E* meta = (const device E*)(block + 32 * LINE) + n % 32;
            float xt[VPT];
            float sum = load_vector<T, float, VPT, BITS>(x + ulong(row) * K + k + lane * VPT, xt);
            for (int r = 0; r < 4; ++r) {
                auto codes = (const device uint8_t*)(block + ((n + r) % 32) * LINE)
                             + (lane % (GS / VPT)) * PPT * BYTES;
                float s = meta[r], b = meta[32 + r];
                if (MAGNITUDE) { s = abs(s); b = abs(b) + OFFSET * s; }
                result[r] += qdot<float, VPT, BITS>(codes, xt, s, b, sum);
            }
        }
        for (int r = 0; r < 4; ++r) {
            float value = simd_sum(result[r]);
            if (lane == 0) y[ulong(row) * N + n + r] = T(value);
        }
"""


@functools.cache
def _packed_native_qmv_kernel():
    return mx.fast.metal_kernel(name = "unsloth_packed_native_qmv", input_names = ["x", "w"], output_names = ["y"],
                                header = nax._mlx_kernel_header("quantized.h", "qouter"), source = _PACKED_NATIVE_QMV)


def packed_native_qmv(x, tile, encoding, offset = None, *, bits = 4, group_size = 64):
    """Stock one-row qmv of each row of x, read from `lane_pack`'s layout; with `offset`, the bound of |s q + b| + offset |s|."""
    return _packed_native_qmv(x, tile, encoding, offset, bits, group_size)


def _packed_native_qmv(x, tile, encoding, offset, bits = 4, group_size = 64):
    flat = mx.contiguous(x.reshape(-1, x.shape[-1]))
    n = tile.shape[0]
    if x.dtype == encoding and offset is None:
        record_packed_launch(_packed_native_qmv_kernel, encoding, *((bits,) if bits != 4 else ()))
    return _packed_native_qmv_kernel()(inputs = [flat, tile], template = [("E", encoding), ("T", x.dtype), ("BITS", bits), ("GS", group_size),
            ("MAGNITUDE", offset is not None), ("OFFSET", int(offset or 0))], grid = (flat.shape[0] * 32, n // 4, 1), threadgroup = (32, 2, 1),
            output_shapes = [(flat.shape[0], n)], output_dtypes = [x.dtype])[0].reshape(*x.shape[:-1], n)


# MLX's affine_dequantize, one byte of codes (eight codes for 3/5/6-bit) per thread, reading `lane_pack`'s layout.
_PACKED_DEQUANTIZE = """
        constexpr int PER = 8 % BITS ? 8 : 8 / BITS;
        constexpr int CB = GS * BITS / 8, GROUP = GS / PER, BYTES = PER * BITS / 8;
        uint j = thread_position_in_grid.x, n = thread_position_in_grid.y;
        const device uint8_t* block = (const device uint8_t*)w + (ulong(n / 32) * (K / GS) + j / GROUP) * (32 * CB + 64 * sizeof(T));
        const device T* meta = (const device T*)(block + 32 * CB) + n % 32;
        T scale = meta[0], bias = meta[32];
        const device uint8_t* codes = block + n % 32 * CB + (j % GROUP) * BYTES;
        for (int i = 0; i < PER; i++) {
            const int byte = i * BITS / 8, shift = i * BITS % 8;
            uint val = uint(codes[byte]) >> shift;
            if (shift + BITS > 8) val |= uint(codes[byte + 1]) << (8 - shift);
            uint8_t d = val & ((1 << BITS) - 1);
            out[ulong(n) * K + j * PER + i] = scale * d + bias;
        }
"""


@functools.cache
def _packed_dequantize_kernel():
    return mx.fast.metal_kernel(name = "unsloth_packed_dequantize", input_names = ["w"], output_names = ["out"],
                                source = _PACKED_DEQUANTIZE)


def packed_dequantize(tile, group_size, dtype, *, dense_key = None, bits = 4):
    """`mx.dequantize` of a packed tile's weight, in its metadata dtype."""
    if dense_key is not None:
        from . import inference

        if not record_packed_launch(_packed_dequantize_kernel, group_size, dtype, *((bits,) if bits != 4 else ()),
                                    verdicts = inference._packing_cache(inference._DENSE_QMM_VERIFIED),
                                    keys = (dense_key, dense_key[1:])):
            return None
    N, K = tile.shape[0], tile.size // tile.shape[0] // (group_size * bits // 32 + 1) * group_size
    codes = K // (8 if 8 % bits else 8 // bits)
    return _packed_dequantize_kernel()(inputs = [tile], template = [("T", dtype), ("GS", group_size), ("K", K), ("BITS", bits)],
                                       grid = (codes, N, 1), threadgroup = (min(256, codes), 1, 1),
                                       output_shapes = [(N, K)], output_dtypes = [dtype])[0]


# The stock reader each packed tile replaces at its widths.
_LANE_PACKED_READERS = {4: "scales", 8: "bias"}


def lane_packable(N, K, group_size, bits, mode, dtype):
    return (dtype in (mx.bfloat16, mx.float16) and _lane_tensor_units(N, bits)
            and qmv_rows_supported(N, K, group_size, bits, mode) and lane_qmm_supported(N, K, group_size, bits, mode)
            and (group_size != 64 or _lane_tensor_reader(N, K, group_size, bits, dtype) == _LANE_PACKED_READERS.get(bits)))


def lane_packed_reference(x, w, scales, biases, group_size, bits):
    """The stock-layout launch whose bits `lane_packed_qmms` reproduces."""
    if bits == 4 and group_size == 64:
        return lane_qmm(x, w, scales, biases, group_size, bits)
    (M, K), N = x.shape, w.shape[0]
    operand, sums = _lane_tensor_inputs(x, group_size, bits, "slices", None)
    return _lane_tensor_launch(M, (N,), K, group_size, bits, x.dtype, x.dtype, K // group_size, "slices",
                               simdgroups = _lane_packed_simdgroups(K, group_size, bits))(
        inputs = [operand, w, scales, biases, *sums])[0]


def lane_pack(w, scales, biases, group_size, *, bits = 4):
    """Pack 32 outputs per tile with codes followed by split scale and bias tails."""
    (N, G), line = scales.shape, group_size * bits // 32
    codes = w.reshape(N // 32, 32, G, line).transpose(0, 2, 1, 3).reshape(N // 32, G, 32 * line)
    tails = mx.contiguous(mx.stack([scales, biases]).reshape(2, N // 32, 32, G).transpose(1, 3, 0, 2))
    tails = tails.reshape(N // 32, G, 64).view(mx.uint32)
    return mx.contiguous(mx.concatenate([codes, tails], axis = -1)).reshape(N, -1)


def lane_unpack(packed, group_size, dtype, fields = ("weight", "scales", "biases"), *, bits = 4):
    """Borrow only the requested stock tensors."""
    N, line = packed.shape[0], group_size * bits // 32
    blocks = packed.reshape(N // 32, -1, 32 * (line + 1))
    result = {}
    if "weight" in fields:
        codes = blocks[:, :, :32 * line].reshape(N // 32, -1, 32, line)
        result["weight"] = mx.contiguous(codes.transpose(0, 2, 1, 3)).reshape(N, -1)
    for i, name in enumerate(("scales", "biases")):
        if name in fields:
            start = 32 * line + 16 * i
            tail = mx.contiguous(blocks[:, :, start:start + 16]).view(dtype)
            result[name] = tail.transpose(0, 2, 1).reshape(N, -1)
    return tuple(result[name] for name in fields)


def probe_lane_packed():
    from . import repack

    for dtype in (mx.bfloat16, mx.float16):
        x = mx.random.normal((LANE_QMM_MAX_ROWS, 512), key = mx.random.key(0)).astype(dtype)
        weights = [mx.quantize(mx.random.normal((N, 512), key = mx.random.key(N)).astype(dtype), group_size = 64, bits = 4)
                   for N in (64, 96)]
        packed = [lane_pack(*weight, 64) for weight in weights]
        same = lambda a, b: mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
        for weight, tile in zip(weights, packed):
            for rows in (1, 4, QMV_ROWS_MAX, QMV_ROWS_STAGED_MAX):
                assert qmv_rows_matches(x[:rows], *weight, 64, 4, tile)
            assert same(packed_native_qmv(x[:1], tile, dtype),
                        mx.quantized_matmul(x[:1], *weight, transpose = True, group_size = 64, bits = 4))
        for M in (*_LANE_TENSOR_SHORT_ROWS, 9, 16, 17, LANE_QMM_MAX_ROWS):
            stock = [lane_qmm(x[:M], *weight, 64, 4) for weight in weights]
            simd = [_lane_simd_launch(M, (w.shape[0],), 512, 64, 4, dtype, dtype, 8, None)(inputs = [x[:M], w, s, b])[0]
                    for w, s, b in weights]
            for count in (1, len(weights)):
                for launch, expect in ((functools.partial(lane_packed_qmms, record = False), stock),
                                       (lane_packed_simd_qmms, simd)):
                    ys = launch(x[:M], packed[:count], 64)
                    assert all(same(y, e) for y, e in zip(ys, expect[:count], strict = True))
        w, s, b = mx.quantize(mx.random.normal((128, 384), key = mx.random.key(1)).astype(dtype), group_size = 64, bits = 4)
        tile, x = lane_pack(w, s, b, 64), mx.random.normal((100, 384), key = mx.random.key(2)).astype(dtype)
        for M in (33, 100):
            if nax.nax_available():
                assert same(repack.repacked_prefill_qmm("staged", 64, record = False)(x[:M], tile),
                            mx.quantized_matmul(x[:M], w, s, b, transpose = True, group_size = 64, bits = 4))
            if nax._int8_dtype_ok(dtype):
                assert same(repack.repacked_prefill_qmm("int8", 64, record = False)(x[:M], tile), nax.int8_qmm(x[:M], w, s, b, 4))
            else:
                assert repack.repacked_prefill_qmm("int8", 64, record = False)(x[:M], tile) is None
        assert same(packed_dequantize(tile, 64, dtype), mx.dequantize(w, s, b, group_size = 64, bits = 4))


def lane_shortlist_reader(M, bits):
    """The tensor-unit reader measured fastest for a coarse shortlist of M rows, which needs no row invariance."""
    return "interleaved" if bits == 4 and M <= 2 else None


# Each step of 32 codes is whole bytes, so the shift stays fixed across the loop.
_LANE_INDEXED_SOURCE = """
    uint row = threadgroup_position_in_grid.y;
    uint candidate = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint n = ids[row * ids_shape[1] + candidate];
    const uint shift = lane * BITS % 8;
    const auto xs = x + ulong(row) * K + lane;
OPERANDS
    float total = 0.0f;
    for (uint g = 0; g < G; ++g) {
        const float s = float(sp[g * STEP]), b = float(bp[g * STEP]);
        for (uint i = 0; i < GS; i += 32) {
            const device uchar* at = codes + g * LINE + i * BITS / 8;
            uint q = at[0] >> shift;
            if (shift + BITS > 8) q |= uint(at[1]) << (8 - shift);
            total += float(xs[g * GS + i]) * (s * float(q & ((1u << BITS) - 1u)) + b);
        }
    }
    total = simd_sum(total);
    if (lane == 0) out[row * ids_shape[1] + candidate] = T(total);
"""
_LANE_INDEXED_STOCK = """
    constexpr uint LINE = GS * BITS / 8, STEP = 1;
    const device uchar* codes = (const device uchar*)w + ulong(n) * G * LINE + lane * BITS / 8;
    const auto sp = scales + ulong(n) * G;
    const auto bp = biases + ulong(n) * G;"""
_LANE_INDEXED_PACKED = """
    constexpr uint CODES = GS * BITS / 8, LINE = 32 * CODES + 64 * uint(sizeof(T)), STEP = LINE / uint(sizeof(T));
    const device uchar* tile = (const device uchar*)w + ulong(n / 32) * G * LINE;
    const device uchar* codes = tile + n % 32 * CODES + lane * BITS / 8;
    const device T* sp = (const device T*)(tile + 32 * CODES) + n % 32;
    const device T* bp = sp + 32;"""


@functools.cache
def _lane_indexed_kernel(K, group_size, bits, dtype, packed = False, simdgroups = 1):
    header = _LANE_TYPE.format("T", _LANE_METAL_TYPES[dtype]) + f"constant int K={K}, GS={group_size}, BITS={bits}, G=K/GS;\n"
    inputs = ["x", "w", "ids"] if packed else ["x", "w", "scales", "biases", "ids"]
    name = f"unsloth_lane_indexed_{K}_{group_size}_{bits}_{_LANE_METAL_TYPES[dtype]}" + "_packed" * packed
    source = _LANE_INDEXED_SOURCE.replace("OPERANDS", _LANE_INDEXED_PACKED if packed else _LANE_INDEXED_STOCK)
    if simdgroups > 1:
        name += f"_simdgroups{simdgroups}"
        source = source.replace(
            "uint candidate = threadgroup_position_in_grid.x;",
            f"""uint candidate = threadgroup_position_in_grid.x * {simdgroups} + simdgroup_index_in_threadgroup;
    if (candidate >= ids_shape[1]) return;""",
        )
    return mx.fast.metal_kernel(name = name, input_names = inputs, output_names = ["out"],
                                header = header, source = source)


def _lane_indexed(x, w, scales, biases, ids, group_size, bits, *, simdgroups = 1):
    ids = ids.astype(mx.uint32)
    threads = 32 * simdgroups
    tiles = -(-ids.shape[1] // simdgroups)
    return _lane_indexed_kernel(x.shape[-1], group_size, bits, x.dtype, simdgroups = simdgroups)(
        inputs = [x, w, scales, biases, ids], grid = (threads * tiles, ids.shape[0], 1), threadgroup = (threads, 1, 1),
        output_shapes = [ids.shape], output_dtypes = [x.dtype])[0]


def packed_head_candidates(x, tile, spans, bits = 4, *, group_size = 64):
    m, k = x.shape
    interleaved = lane_shortlist_reader(m, bits) == "interleaved"
    operand, sums = _lane_tensor_inputs(x, group_size, bits, "packed", None)
    coarse = [_lane_tensor_launch(m, (hi - lo,), k, group_size, bits, x.dtype, x.dtype, k // (2 * group_size), "packed",
                                  interleaved = interleaved)(inputs = [operand, tile[lo:hi], *sums])[0]
              for lo, hi in spans]
    return radix_shortlist(coarse[0] if len(coarse) == 1 else mx.concatenate(coarse, axis = 1))


def packed_head_scores(x, tile, ids, bits = 4, *, group_size = 64):
    m, k = x.shape
    return _lane_indexed_kernel(k, group_size, bits, x.dtype, packed = True)(
        inputs = [x, tile, ids.astype(mx.uint32)], grid = (32 * ids.shape[1], m, 1), threadgroup = (32, 1, 1),
        output_shapes = [ids.shape], output_dtypes = [x.dtype])[0]


_SHORTLIST_K, _SHORTLIST_CHUNK = 512, 8192

_SHORTLIST_HEADER = """
template<typename U> inline uint order_key(U value) {
    ushort raw = as_type<ushort>(value);
    if (isnan(float(value))) return 0;
    if ((raw & 0x7fff) == 0) raw = 0;
    return raw & 0x8000 ? uint(ushort(~raw)) : uint(raw ^ 0x8000);
}
inline uint block_prefix(uint value, threadgroup uint* scratch, uint lane, uint sg) {
    uint before = simd_prefix_exclusive_sum(value);
    if (lane == 31) scratch[sg] = before + value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < sg; ++i) before += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return before;
}
"""

_SHORTLIST_HISTOGRAM = """
    uint chunk = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    threadgroup atomic_uint bins[256];
    atomic_store_explicit(bins + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint N = values_shape[1];
    for (uint j = tid; j < CHUNK; j += 256) {
        uint col = chunk * CHUNK + j;
        bool valid = col < N;
        uint key = valid ? order_key(values[row * N + col]) : 0;
"""

_SHORTLIST_HIGH_COUNT = """
        const uint bucket = key >> 8;
        const uint first = simd_shuffle(bucket, 0);
        if (simd_all(!valid || bucket == first)) {
            const uint count = simd_sum(uint(valid));
            if (lane == 0 && count) atomic_fetch_add_explicit(bins + first, count, memory_order_relaxed);
        } else if (valid) {
            atomic_fetch_add_explicit(bins + bucket, 1u, memory_order_relaxed);
        }
"""

_SHORTLIST_LOW_COUNT = """
        if (valid && (key >> 8) == high[row * 2])
            atomic_fetch_add_explicit(bins + (key & 255), 1u, memory_order_relaxed);
"""

_SHORTLIST_HISTOGRAM_STORE = """
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hist[(row * ((N + CHUNK - 1) / CHUNK) + chunk) * 256 + tid] =atomic_load_explicit(bins + tid, memory_order_relaxed);
"""

_SHORTLIST_THRESHOLD = """
    uint row = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
    threadgroup uint bins[256];
    uint count = 0, SHARDS = hist_shape[1];
    for (uint c = 0; c < SHARDS; ++c) count += hist[(row * SHARDS + c) * 256 + tid];
    bins[tid] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint remaining = REMAINING;
        uint bin = 255;
        while (bin && remaining > bins[bin]) remaining -= bins[bin--];
        cut[row * 2] = bin;
        cut[row * 2 + 1] = remaining;
    }
"""

_SHORTLIST_COLLECT = """
    uint chunk = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint hi = high[row * 2], lo = low[row * 2], cut = (hi << 8) | lo, ties = low[row * 2 + 1];
    uint N = values_shape[1], SHARDS = high_hist_shape[1];
    threadgroup uint scratch[8];
    uint before = 0, equal_before = 0;
    for (uint c = 0; c < chunk; ++c) {
        if (tid > hi) before += high_hist[(row * SHARDS + c) * 256 + tid];
        if (tid > lo) before += low_hist[(row * SHARDS + c) * 256 + tid];
        equal_before += low_hist[(row * SHARDS + c) * 256 + lo];
    }
    uint prefix = block_prefix(before, scratch, lane, sg);
    threadgroup uint greater_before;
    if (tid == 255) greater_before = prefix + before;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first = chunk * CHUNK + tid * (CHUNK / 256);
    uint greater = 0, equal = 0;
    for (uint j = 0; j < CHUNK / 256; ++j) {
        uint col = first + j;
        if (col < N) {
            uint key = order_key(values[row * N + col]);
            greater += key > cut;
            equal += key == cut;
        }
    }
    uint prior_equal = equal_before + block_prefix(equal, scratch, lane, sg);
    uint take_equal = prior_equal < ties ? min(equal, ties - prior_equal) : 0;
    uint offset = greater_before + min(equal_before, ties) + block_prefix(greater + take_equal, scratch, lane, sg);
    for (uint j = 0; j < CHUNK / 256; ++j) {
        uint col = first + j;
        if (col < N) {
            uint key = order_key(values[row * N + col]);
            bool take = key > cut || (key == cut && prior_equal < ties);
            prior_equal += key == cut;
            if (take) ids[row * K_SELECT + offset++] = col;
        }
    }
"""


@functools.cache
def _shortlist_histogram(low):
    count = _SHORTLIST_LOW_COUNT if low else _SHORTLIST_HIGH_COUNT
    return mx.fast.metal_kernel(name = f"unsloth_shortlist_histogram_{int(low)}", input_names = ["values", *(["high"] if low else [])],
                                output_names = ["hist"], header = _SHORTLIST_HEADER, compile_options = {"math_mode": "safe"},
                                source = _SHORTLIST_HISTOGRAM + count + _SHORTLIST_HISTOGRAM_STORE)


@functools.cache
def _shortlist_cut(low):
    return mx.fast.metal_kernel(name = f"unsloth_shortlist_cut_{int(low)}", input_names = ["hist", *(["high"] if low else [])],
                                output_names = ["cut"], compile_options = {"math_mode": "safe"},
                                source = _SHORTLIST_THRESHOLD.replace("REMAINING", "high[row * 2 + 1]" if low else "K_SELECT"))


@functools.cache
def _shortlist_collect():
    return mx.fast.metal_kernel(name = "unsloth_shortlist_collect", input_names = ["values", "high_hist", "low_hist", "high", "low"],
                                output_names = ["ids"], header = _SHORTLIST_HEADER, compile_options = {"math_mode": "safe"},
                                source = _SHORTLIST_COLLECT)


def radix_shortlist(values):
    """512 largest per row of 16-bit values, N > 512, as ascending ids; cut ties keep lowest ids, NaN ranks last."""
    M, N = values.shape
    shards = -(-N // _SHORTLIST_CHUNK)
    # Sizes come from the arrays' shapes, so one compiled kernel serves every N.
    template = [("T", values.dtype), ("CHUNK", _SHORTLIST_CHUNK), ("K_SELECT", _SHORTLIST_K)]
    launch = dict(template = template, threadgroup = (256, 1, 1), output_dtypes = [mx.uint32])
    per_chunk, per_row = (256 * shards, M, 1), (256 * M, 1, 1)
    high_hist = _shortlist_histogram(False)(inputs = [values], grid = per_chunk, output_shapes = [(M, shards, 256)], **launch)[0]
    high = _shortlist_cut(False)(inputs = [high_hist], grid = per_row, output_shapes = [(M, 2)], **launch)[0]
    low_hist = _shortlist_histogram(True)(inputs = [values, high], grid = per_chunk, output_shapes = [(M, shards, 256)], **launch)[0]
    low = _shortlist_cut(True)(inputs = [low_hist, high], grid = per_row, output_shapes = [(M, 2)], **launch)[0]
    return _shortlist_collect()(inputs = [values, high_hist, low_hist, high, low], grid = per_chunk,
                                output_shapes = [(M, _SHORTLIST_K)], **launch)[0]


def probe_lane_qmm():
    """Subprocess probe: every width, group size and dtype within 2% of stock and row-invariant."""
    wide = (_LANE_TENSOR_WIDE,) if nax.nax_available() else ()
    for bits, group_size, dtype, N in itertools.product(_LANE_BITS, _LANE_GROUP_SIZES, (mx.bfloat16, mx.float16),
                                                        (72, 128, _LANE_WIDE_COLUMNS, *wide)):
        w = mx.random.normal((N, 1024), key = mx.random.key(bits)) * 0.05
        w, scales, biases = mx.quantize(w.astype(dtype), group_size = group_size, bits = bits)
        x = mx.random.normal((LANE_QMM_MAX_ROWS, 1024), key = mx.random.key(group_size)).astype(dtype)
        native = mx.quantized_matmul(x, w, scales, biases, transpose = True, group_size = group_size, bits = bits)
        got = lane_qmm(x, w, scales, biases, group_size, bits)
        for reader in ("interleaved",) if _lane_tensor_units(N, bits) else ("slices",):
            assert mx.abs(lane_qmm(x[:2], w, scales, biases, group_size, bits, reader = reader).astype(mx.float32)
                          - native[:2].astype(mx.float32)).max().item() <= 0.02 * mx.abs(native).max().item(), reader
        error = mx.abs(got.astype(mx.float32) - native.astype(mx.float32)).max().item()
        assert error <= 0.02 * mx.abs(native).max().item(), (bits, group_size, dtype, error)
        windows = ((0, 1), (5, 9), (0, 17), (LANE_QMM_MAX_ROWS - 1, 1), (LANE_QMM_MAX_ROWS - 5, 5), (3, 17))
        for start, M in (*windows, *((0, rows) for rows in _LANE_TENSOR_SHORT_ROWS)):
            part = lane_qmm(x[start:start + M], w, scales, biases, group_size, bits)
            assert mx.array_equal(mx.view(part, mx.uint16), mx.view(got[start:start + M], mx.uint16)).item(), (bits, start, M)


LANE_QMM_PROBE_KEY = _lane_qmm_probe_key()


def probe_lane_codes():
    for bits, group_size in ((2, 64), (3, 64), (5, 64), (6, 64), (2, 32)):
        n, k = 8192, 2048 if bits == 3 else 4096
        dtype = mx.bfloat16
        dense = mx.random.normal((n, k), key = mx.random.key(bits)).astype(dtype)
        weights = mx.quantize(dense, group_size = group_size, bits = bits)
        x = mx.random.normal((32, k), key = mx.random.key(k)).astype(dtype)

        def run(z, ns):
            sums = _lane_sums_launch(z.shape[0], k, group_size, dtype)(inputs = [z])
            return _lane_code_launch(z.shape[0], ns, k, bits, dtype, dtype, k // group_size, group_size = group_size)(
                inputs = [z, *weights * len(ns), *sums])

        full, = run(x, (n,))
        native = mx.quantized_matmul(x, *weights, transpose = True, group_size = group_size, bits = bits)
        assert mx.abs(full.astype(mx.float32) - native.astype(mx.float32)).max().item() <= 0.02 * mx.abs(native).max().item()
        for y in (*run(x[5:13], (n,)), *run(x[5:13], (n, n)), *run(x[5:21], (n, n))):
            want = full[5:5 + y.shape[0]]
            assert mx.array_equal(y.view(mx.uint16), want.view(mx.uint16)).item(), bits


_LANE_CODES_PROBE_KEY = "lane_codes:" + hashlib.sha256(
    (LANE_QMM_PROBE_KEY + inspect.getsource(probe_lane_codes)).encode()).hexdigest()[:12]


def probe_lane_guarded_codes():
    dtype = mx.bfloat16
    n, k = 512, 2048
    x = mx.random.normal((16, k), key = mx.random.key(k)).astype(dtype)
    sums = _lane_sums_launch(16, k, 64, dtype)(inputs = [x])
    for bits in (2, 3, 5, 6):
        dense = mx.random.normal((n, k), key = mx.random.key(bits)).astype(dtype)
        weights = mx.quantize(dense, group_size = 64, bits = bits)
        y, = _lane_code_launch(16, (n,), k, bits, dtype, dtype, k // 64, guarded = True)(
            inputs = [x, *weights, *sums])
        native = mx.quantized_matmul(x, *weights, transpose = True, group_size = 64, bits = bits)
        assert mx.abs(y.astype(mx.float32) - native.astype(mx.float32)).max().item() <= 0.02 * mx.abs(native).max().item()


_LANE_GUARDED_CODES_PROBE_KEY = "lane_guarded_codes:" + hashlib.sha256(
    (LANE_QMM_PROBE_KEY + inspect.getsource(probe_lane_guarded_codes)).encode()).hexdigest()[:12]

_FAILED_BUFFER = "[METAL] Command buffer execution failed"


def _unless_failed_buffer(error):
    """Re-raise a failed command buffer: MLX clears it once raised, so swallowing it keeps the garbage."""
    if str(error).startswith(_FAILED_BUFFER):
        raise error


def _settled_equal(got, expected):
    """A failed command buffer's garbage reads as a mismatch; MLX raises its error only at the next synchronize."""
    same = mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item()
    if not same:
        mx.synchronize()
    return same


LANE_PACKED_PROBE_KEY = nax._source_probe_key(
    "lane_packed_v2", __file__, nax.__file__, os.path.join(os.path.dirname(__file__), "repack.py"))


# Dense training route: the kernel writes stock qmm's fp32-rounded `s * q + b` tile; the vjp re-dequantizes for dx.
_TRAIN_QMM_BITS = (4, 8)
_TRAIN_QMM_GROUP_SIZES = (32, 64, 128)
_DENSE_TRAIN_QMM_MIN_ROWS = 1536   # M3 Max, 4 and 8 bit: 5-8% faster fwd+bwd from 1536 rows, mixed at 1024
_DENSE_TRAIN_QMM_MIN_OUTPUTS = 1024   # a 32-wide output (Gated DeltaNet's a/b) runs 10-30% slower dense
_DENSE_TRAIN_QMM_MAX_WEIGHTS = 1 << 27   # the transient is the bf16 layer; this keeps vocabulary heads native
_TRAIN_DEQUANTIZE_SOURCE = """
    constexpr uint CODES = 32 / BITS, WORDS = K / CODES;
    const uint word = thread_position_in_grid.x;
    if (word >= WORDS) return;
    const ulong n = thread_position_in_grid.y;
    const uint packed = w[n * WORDS + word];
    const ulong group = n * (K / GS) + word * CODES / GS;
    const float s = float(scales[group]), b = float(biases[group]);
    for (uint i = 0; i < CODES; ++i)
        out[n * K + word * CODES + i] = static_cast<T>(s * float((packed >> (BITS * i)) & ((1u << BITS) - 1u)) + b);
"""
DENSE_TRAIN_QMM_PROBE_KEY = "dense_train_qmm:" + hashlib.sha256(_TRAIN_DEQUANTIZE_SOURCE.encode()).hexdigest()[:12]


@functools.cache
def _train_dequantize_kernel():
    try:
        return mx.fast.metal_kernel(name = "unsloth_train_dequantize", input_names = ["w", "scales", "biases"],
                                    output_names = ["out"], source = _TRAIN_DEQUANTIZE_SOURCE)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def train_dequantize(w, scales, biases, group_size, bits):
    """The `[N, K]` affine weight in the scales' dtype, as stock's quantized matmul loads it."""
    N, words = w.shape
    K = words * 32 // bits
    return _train_dequantize_kernel()(
        inputs = [w, scales, biases], template = [("T", scales.dtype), ("K", K), ("GS", group_size), ("BITS", bits)],
        grid = (words, N, 1), threadgroup = (min(256, words), 1, 1),
        output_shapes = [(N, K)], output_dtypes = [scales.dtype])[0]


@functools.cache
def _dense_train_qmm(group_size, bits):
    """`x @ W^T` for a 2-D x and a frozen packed weight, whose quantization parameters get zero gradients."""
    @mx.custom_function
    def routed(x, w, scales, biases):
        return x @ train_dequantize(w, scales, biases, group_size, bits).T

    @routed.vjp
    def routed_vjp(primals, cotangent, output):
        x, w, scales, biases = primals
        with mx.stream(mx.gpu):
            dx = cotangent @ train_dequantize(w, scales, biases, group_size, bits)
        return dx, mx.zeros_like(w), mx.zeros_like(scales), mx.zeros_like(biases)

    return routed


def probe_dense_train_qmm():
    """Subprocess probe: the dequantized weight is bitwise the tile stock's qmm multiplies, read via an identity x."""
    for dtype, bits, group_size in itertools.product((mx.bfloat16, mx.float16), _TRAIN_QMM_BITS,
                                                     _TRAIN_QMM_GROUP_SIZES):
        w = mx.random.normal((384, 512), key = mx.random.key(group_size)) * 0.05
        w, scales, biases = mx.quantize(w.astype(dtype), group_size = group_size, bits = bits)
        tile = mx.quantized_matmul(mx.eye(512, dtype = dtype), w, scales, biases, transpose = True,
                                   group_size = group_size, bits = bits).T
        got = train_dequantize(w, scales, biases, group_size, bits)
        assert mx.array_equal(got.view(mx.uint16), tile.view(mx.uint16)).item(), (dtype, bits, group_size)


def dense_train_qmm_available():
    """UNSLOTH_MLX_DENSE_TRAIN_QMM=0 disables the route."""
    return bool(os.environ.get("UNSLOTH_MLX_DENSE_TRAIN_QMM", "1") != "0" and nax.gap_open("dense_train_qmm")
                and simd_qmm_available() and _train_dequantize_kernel() is not None
                and nax.kernel_probe_passed(DENSE_TRAIN_QMM_PROBE_KEY, __name__, "probe_dense_train_qmm",
                                            simd_qmm_available))


def _train_qmm_rows(module, x):
    """Not gated on `module.training`: an eval-mode reference model must score on the policy's training kernel."""
    w, scales, biases = module.get("weight"), module.get("scales"), module.get("biases")
    if (getattr(module, "mode", "affine") != "affine" or not isinstance(x, mx.array)
            or not x.ndim or not all(isinstance(a, mx.array) for a in (w, scales, biases))
            or w.ndim != 2 or w.dtype != mx.uint32 or x.dtype not in (mx.bfloat16, mx.float16)
            or not x.dtype == scales.dtype == biases.dtype or mx.default_device() != mx.gpu
            # a trainable packed weight must reach stock's vjp, which refuses it
            or not {"weight", "scales", "biases"} <= getattr(module, "_no_grad", set())):
        return None
    N, K, bits, group_size = w.shape[0], x.shape[-1], module.bits, module.group_size
    if (bits not in _TRAIN_QMM_BITS or group_size not in _TRAIN_QMM_GROUP_SIZES or w.shape[1] * 32 != K * bits
            or K % group_size or scales.shape != (N, K // group_size) or biases.shape != scales.shape):
        return None
    return x.size // K


def call_dense_train_qmm(module, x):
    """`module(x)` without its bias on the dense training route, or None where the native call serves."""
    rows = _train_qmm_rows(module, x)
    if rows is None:
        return None
    N, K = module["weight"].shape[0], x.shape[-1]
    if rows < _DENSE_TRAIN_QMM_MIN_ROWS or N < _DENSE_TRAIN_QMM_MIN_OUTPUTS or N * K > _DENSE_TRAIN_QMM_MAX_WEIGHTS:
        return None
    y = _dense_train_qmm(module.group_size, module.bits)(
        x.reshape(-1, K), module["weight"], module["scales"], module["biases"])
    return y.reshape(*x.shape[:-1], y.shape[-1])
