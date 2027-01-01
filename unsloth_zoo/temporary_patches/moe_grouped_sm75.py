# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Grouped fp16 GEMM for sm_75 (T4, RTX 20xx): Triton has no tensor-core dot below sm_80."""

import os
import re
import threading

import torch
from unsloth_zoo.out_of_memory import out_of_memory_errors

__all__ = ["sm75_on", "sm75_worth", "sm75_limits", "sm75_ready", "sm75_mm_or_none", "sm75_wgrad_or_none", "SM75_CALLS"]

# Launches of each kernel; "fallback" counts calls that kept the previous path (a failure, or an unprepared capture).
SM75_CALLS = {"gemm": 0, "wgrad": 0, "fallback": 0}

# Tile: BM rows x BN outputs, BK inner values per step; ALIGNED = 0 uses 2-byte loads and stores.
_COMMON_SOURCE = r"""
#define DEV __device__ __forceinline__
typedef unsigned short u16; typedef unsigned int u32;
#ifdef GGUF_BYTES
struct alignas(16) unit { u32 w[4]; };
#else
struct unit { u32 w[4]; };
#endif
DEV u32 F2H(float f) { u16 s; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(s) : "f"(f)); return s; }
DEV u32 saddr(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
DEV void ldm4(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void ldmt4(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void ldmt2(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
DEV void ldm1(u32* r, u32 a) { asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r[0]) : "r"(a)); }
DEV void ldmt1(u32* r, u32 a) { asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];" : "=r"(r[0]) : "r"(a)); }
DEV void mma(float* c, const u32* a, u32 b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b));
}
// A shared memory row holds U 16-byte units, permuted by the row so that the 8 rows one ldmatrix reads sit in 8
// different bank groups.
template <int U> DEV int swz(int r, int u) {
    return r * U + (U >= 8 ? (u ^ (r & 7)) : U == 4 ? (u ^ ((r >> 1) & 3)) : U == 2 ? (u ^ ((r >> 2) & 1)) : u);
}
DEV void zero(unit& r) { r.w[0] = 0; r.w[1] = 0; r.w[2] = 0; r.w[3] = 0; }
// 8 values from p, of which the first n exist.
DEV void load(unit& r, const u16* p, int n) {
#if ALIGNED
    if (n > 0) r = *(const unit*)p; else zero(r);
#else
    for (int q = 0; q < 4; q++)
        r.w[q] = (2 * q < n ? (u32)p[2 * q] : 0) | ((2 * q + 1 < n ? (u32)p[2 * q + 1] : 0) << 16);
#endif
}
DEV void store(u16* p, const unit& r, int n) {
#if ALIGNED
    if (n > 0) *(unit*)p = r;
#else
    for (int q = 0; q < 8; q++) if (q < n) p[q] = (u16)(r.w[q >> 1] >> (16 * (q & 1)));
#endif
}
"""

_GEMM_SOURCE = r"""
#define NT (32 * WARPS_M * WARPS_N)
#define WM (BM / WARPS_M)
#define WN (BN / WARPS_N)
#define KU (BK / 8)
#define NU (BN / 8)
#define A_UNITS (BM * KU)
#define B_UNITS (BK * NU)
#define A_PER ((A_UNITS + NT - 1) / NT)
#define B_PER ((B_UNITS + NT - 1) / NT)
#define IN_UNITS (2 * (A_UNITS + B_UNITS))
// The outputs leave through the memory of the tiles, in as many row bands as they need to fit.
#if WM % 32 || WN % 8
#error "a warp needs a multiple of 32 rows and of 8 outputs"
#endif
#define BANDS (BM * NU <= IN_UNITS ? 1 : BM * NU <= 2 * IN_UNITS ? 2 : 4)
#define BAND (BM / BANDS)

DEV void load_a(unit* ra, const u16* x, int stride, int nrows, int k, int inner, int tid) {
    #pragma unroll
    for (int i = 0; i < A_PER; i++) {
        const int id = tid + i * NT, row = id / KU, col = k + (id % KU) * 8;
        if (row < nrows) load(ra[i], x + (long long)row * stride + col, inner - col); else zero(ra[i]);
    }
}
#ifdef GGUF_BYTES
// Each thread reads eight consecutive values, contained in a single scale group.
// GGUF rows and expert strides are measured in u16, including for 210-byte Q6_K blocks.
DEV float gguf_half(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
struct alignas(8) octet { u16 v[4]; };
DEV void gguf_load(unit& r, const u16* row, int col) {
    const u16* block = row + (col / 256) * (GGUF_BYTES / 2);
    const unsigned char* p = (const unsigned char*)block;
    const int j = col & 255, group = j / 32;
#if GGUF_BYTES == 66 || GGUF_BYTES == 74 || GGUF_BYTES == 82 || GGUF_BYTES == 98 || GGUF_BYTES == 110
    // One grid of eight magnitudes (IQ2) or two grids of four (IQ3).
    const int e = j / 8;
#if GGUF_BYTES == 66 || GGUF_BYTES == 98
    // XXS blocks only have two-byte alignment. Four 7-bit signs share a scale.
    const int off = GGUF_BYTES == 66 ? 3 + 4 * group : 33 + 2 * group;
    const u32 aux = block[off] | (u32(block[off + 1]) << 16);
    const u32 s = (aux >> (7 * (e & 3))) & 127;
    const float d = gguf_half(block[0]) * (0.5f + (aux >> 28)) * (GGUF_BYTES == 66 ? 0.25f : 0.5f);
#elif GGUF_BYTES == 74 || GGUF_BYTES == 82
    const int sc = (p[GGUF_BYTES - 8 + group] >> (4 * ((j / 16) & 1))) & 15;
    const float d = gguf_half(block[0]) * (0.5f + sc) * 0.25f;
#if GGUF_BYTES == 74
    const u32 s = block[1 + e] >> 9;
#endif
#else
    const int sc = (p[106 + group / 2] >> (4 * (group & 1))) & 15;
    const float d = gguf_half(block[0]) * (1 + 2 * sc);
#endif
#if GGUF_BYTES == 82 || GGUF_BYTES == 110
    const int high = (p[66 + group] >> (2 * (e & 3))) & 3;
    const u32 signs = p[(GGUF_BYTES == 82 ? 34 : 74) + e];
#else
#if GGUF_BYTES == 98
    const int high = 0;
#endif
    const u32 signs = s | ((__popc(s) & 1) << 7);
#endif
#if GGUF_BYTES == 66 || GGUF_BYTES == 74 || GGUF_BYTES == 82
#if GGUF_BYTES == 66
    const int code = p[2 + 8 * group + (e & 3)];
#elif GGUF_BYTES == 74
    const int code = block[1 + e] & 511;
#else
    const int code = p[2 + e] | (high << 8);
#endif
    const unsigned long long v = iq_grid[code];
    const u32 a = u32(v), b = u32(v >> 32);
#else
    const u32 codes = block[1 + e];
    const u32 a = iq_grid[(codes & 255) | ((high & 1) << 8)];
    const u32 b = iq_grid[(codes >> 8) | ((high & 2) << 7)];
#endif
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 q = (i < 2 ? a : b) >> (16 * (i & 1));
        const u32 mask = signs >> (2 * i);
        r.w[i] = F2H(d * (q & 255)) | (F2H(d * ((q >> 8) & 255)) << 16);
        r.w[i] ^= ((mask & 1) << 15) | ((mask & 2) << 30);
    }
#elif GGUF_BYTES == 50 || GGUF_BYTES == 56
    // Eight ternary values per 11-bit code; (q - 1) +/- 1/8 = (8 q - bias) / 8.
    const int e = j / 8;
#if GGUF_BYTES == 50
    const u32 h = block[17 + group];
    const u32 code = p[2 + e] | (((h >> (3 * (e & 3))) & 7) << 8);
    const int bias = (h & 0x8000) ? 9 : 7;
    const float d = gguf_half(block[0]) * (2 * ((h >> 12) & 7) + 1) * 0.125f;
#else
    // Each of the four scale words carries one nibble of the block's scale.
    const u16 scale = (block[24] >> 12) | ((block[25] >> 8) & 0xf0)
                    | ((block[26] >> 4) & 0xf00) | (block[27] & 0xf000);
    const int sc = (block[24 + j / 64] >> (3 * ((j / 16) & 3))) & 7;
    const u32 h = p[32 + e / 2] >> (4 * (e & 1));
    const u32 code = p[e] | ((h & 7) << 8);
    const int bias = (h & 8) ? 9 : 7;
    const float d = gguf_half(scale) * (2 * sc + 1) * 0.125f;
#endif
    const u32 grid = iq_grid[code];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 q = grid >> (4 * i);
        r.w[i] = F2H(d * (int(8 * (q & 3)) - bias)) | (F2H(d * (int(8 * ((q >> 2) & 3)) - bias)) << 16);
    }
#elif GGUF_BYTES == 136
    const int low = (p[4 + group / 2] >> (4 * (group & 1))) & 15;
    const int high = (block[1] >> (2 * group)) & 3;
    const float d = gguf_half(block[0]) * ((low | (high << 4)) - 32);
    const octet lo = *(const octet*)(p + 8 + group * 16 + (j & 15));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 q = lo.v[i] >> (4 * ((j / 16) & 1));
        r.w[i] = F2H(d * iq_grid[q & 15]) | (F2H(d * iq_grid[(q >> 8) & 15]) << 16);
    }
#else
#if GGUF_BYTES == 210
    const float d = gguf_half(block[104]) * (int)((const signed char*)p)[192 + j / 16];
    const int low = (j / 128) * 64 + j % 64, high = 128 + (j / 128) * 32 + j % 32;
#else
    const int a = p[4 + group % 4], b = p[8 + group % 4], c = p[12 + group % 4];
    const int sc = group < 4 ? a & 63 : (c & 15) | ((a >> 2) & 48);
    const int mn = group < 4 ? b & 63 : (c >> 4) | ((b >> 2) & 48);
    const float d = gguf_half(block[0]) * sc, m = gguf_half(block[1]) * mn;
    const int low = GGUF_BYTES - 128 + (j / 64) * 32 + j % 32;
    const octet lo = *(const octet*)(p + low);
#if GGUF_BYTES == 176
    const octet hi = *(const octet*)(p + 16 + j % 32);
#endif
#endif
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
#if GGUF_BYTES == 210
        const u32 v = block[low / 2 + i];
        const u32 h = block[high / 2 + i];
        const u32 q = ((v >> (4 * ((j / 64) & 1))) & 0x0f0f) | (((h >> (2 * (group & 3))) & 0x0303) << 4);
        r.w[i] = F2H(d * (int(q & 63) - 32)) | (F2H(d * (int(q >> 8) - 32)) << 16);
#else
        u32 q = (lo.v[i] >> (4 * (group & 1))) & 0x0f0f;
#if GGUF_BYTES == 176
        q |= ((hi.v[i] >> group) & 0x0101) << 4;
#endif
        r.w[i] = F2H(d * (q & 31) - m) | (F2H(d * (q >> 8) - m) << 16);
#endif
    }
#endif
}
#endif
#ifdef NF4
#define NF4_PARAMS , const unsigned char* scales, const float* table, const float* scale2, const float* offset, const float* code
#define NF4_ARGS , scales, table, scale2, offset, code
DEV u32 nf4_half(float x) {
#if NF4_BF16
    // Preserve the stored weight dtype before the fp16 compute cast.
    const u32 bits = __float_as_uint(x);
    x = __uint_as_float((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u);
#endif
    return F2H(x);
}
#else
#define NF4_PARAMS
#define NF4_ARGS
#endif
DEV void load_b(unit* rb, const u16* w, int stride, int n0, int outer, int k, int inner, int tid, int e NF4_PARAMS) {
    #pragma unroll
    for (int i = 0; i < B_PER; i++) {
        const int id = tid + i * NT;
#if TRANS_B
        const int row = n0 + id / KU, col = k + (id % KU) * 8, rows = outer, cols = inner;  // W[n, k]
#else
        const int row = k + id / NU, col = n0 + (id % NU) * 8, rows = inner, cols = outer;  // W[k, n]
#endif
#ifdef GGUF_BYTES
        if (row < rows && col < cols) gguf_load(rb[i], w + (long long)row * stride, col); else zero(rb[i]);
#elif defined(NF4)
        if (row >= rows || col >= cols) { zero(rb[i]); continue; }
        // 8 consecutive values per lane. Stride counts values, w_expert counts u16.
        const int pos = row * stride + col;
        const u32 word = ((const u32*)w)[pos >> 3];
        const int block = e * ((inner * outer) >> 6) + (pos >> 6);
        const float scale = __fmul_rn(table[scales[block]], scale2[block >> 8]) + *offset;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const u32 b = word >> (8 * j);
            rb[i].w[j] = nf4_half(code[(b >> 4) & 15] * scale) | (nf4_half(code[b & 15] * scale) << 16);
        }
#else
        if (row < rows) load(rb[i], w + (long long)row * stride + col, cols - col); else zero(rb[i]);
#endif
    }
}
DEV void put(unit* sa, unit* sb, const unit* ra, const unit* rb, int tid) {
    #pragma unroll
    for (int i = 0; i < A_PER; i++) { const int id = tid + i * NT; if (id < A_UNITS) sa[swz<KU>(id / KU, id % KU)] = ra[i]; }
    #pragma unroll
    for (int i = 0; i < B_PER; i++) {
        const int id = tid + i * NT;
#if TRANS_B
        if (id < B_UNITS) sb[swz<KU>(id / KU, id % KU)] = rb[i];
#else
        if (id < B_UNITS) sb[swz<NU>(id / NU, id % NU)] = rb[i];
#endif
    }
}

extern "C" __global__ __launch_bounds__(NT) void sm75_gemm(
    const u16* x, const u16* weight, u16* out, const int* ends, int M, int E, int inner, int outer, int x_stride, int w_expert, int w_stride, int out_stride NF4_PARAMS) {
    // Row tile t of expert e sits in slot start_e / BM + e + t: those ranges never overlap, so the row ends alone place
    // every tile and no second prefix sum is needed. Slots without rows exit. Expert E stands for the rows past the last
    // end, which are zero as in the per-expert loop.
    const int ncols = (outer + BN - 1) / BN;
    #define START(e) ((e) ? min(ends[(e) - 1], M) : 0)
    const int at = blockIdx.x / ncols;
    int lo = 0, hi = E;  // last expert whose first slot is <= at
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (START(mid) / BM + mid <= at) lo = mid; else hi = mid - 1;
    }
    const int e = lo, start = START(e), stop = e < E ? START(e + 1) : M, s0 = start / BM + e;
#if BY_COLUMN
    // The row tiles of one output column run next to each other, so they read the same weights while those are cached.
    const int slots = (e < E ? stop / BM + e + 1 : M / BM + E + 1) - s0, id0 = blockIdx.x - s0 * ncols;
    const int slot = id0 % slots, n0 = (id0 / slots) * BN;
#else
    const int slot = at - s0, n0 = (blockIdx.x % ncols) * BN;
#endif
    const int r0 = start + slot * BM, nrows = min(BM, stop - r0);
    if (nrows <= 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / WARPS_N, wn = warp % WARPS_N;
    u16* const o = out + (long long)r0 * out_stride + n0;
    if (e == E) {
        for (int id = tid; id < BM * BN; id += NT)
            if (id / BN < nrows && id % BN < outer - n0) o[(long long)(id / BN) * out_stride + id % BN] = 0;
        return;
    }
    const u16* xa = x + (long long)r0 * x_stride;
    const u16* w = weight + (long long)e * w_expert;

    // Two stages of both tiles; the outputs reuse the memory after the loop.
    __shared__ __align__(16) unit S[IN_UNITS];
    unit* const SA[2] = {S, S + A_UNITS};
    unit* const SB[2] = {S + 2 * A_UNITS, S + 2 * A_UNITS + B_UNITS};
    float c[WM / 16][WN / 8][4];
    #pragma unroll
    for (int i = 0; i < WM / 16; i++)
        #pragma unroll
        for (int j = 0; j < WN / 8; j++) { c[i][j][0] = 0; c[i][j][1] = 0; c[i][j][2] = 0; c[i][j][3] = 0; }

    unit ra[A_PER], rb[B_PER];
    load_a(ra, xa, x_stride, nrows, 0, inner, tid);
    load_b(rb, w, w_stride, n0, outer, 0, inner, tid, e NF4_ARGS);
    put(SA[0], SB[0], ra, rb, tid);
    __syncthreads();
    int cur = 0;
    for (int k = 0; k < inner; k += BK) {
        const bool more = k + BK < inner;
        if (more) {
            load_a(ra, xa, x_stride, nrows, k + BK, inner, tid);
            load_b(rb, w, w_stride, n0, outer, k + BK, inner, tid, e NF4_ARGS);
        }
        if (wm * WM < nrows) {  // a warp whose rows do not exist only helps with the loads
            const u32 pa = saddr(SA[cur]), pb = saddr(SB[cur]);
            #pragma unroll
            for (int kk = 0; kk < KU; kk++) {
                u32 a[WM / 8], b[WN / 8];
                #pragma unroll
                for (int i = 0; i < WM / 32; i++) ldm4(a + 4 * i, pa + 16 * swz<KU>(wm * WM + i * 32 + lane, kk));
#if TRANS_B
#if WN >= 32
                #pragma unroll
                for (int i = 0; i < WN / 32; i++) ldm4(b + 4 * i, pb + 16 * swz<KU>(wn * WN + i * 32 + lane, kk));
#else
                #pragma unroll
                for (int i = 0; i < WN / 8; i++) ldm1(b + i, pb + 16 * swz<KU>(wn * WN + i * 8 + (lane & 7), kk));
#endif
#else
#if WN >= 32
                #pragma unroll
                for (int i = 0; i < WN / 32; i++)
                    ldmt4(b + 4 * i, pb + 16 * swz<NU>(kk * 8 + (lane & 7), (wn * WN + i * 32) / 8 + (lane >> 3)));
#else
                #pragma unroll
                for (int i = 0; i < WN / 8; i++) ldmt1(b + i, pb + 16 * swz<NU>(kk * 8 + (lane & 7), wn * WN / 8 + i));
#endif
#endif
                #pragma unroll
                for (int i = 0; i < WM / 16; i++)
                    #pragma unroll
                    for (int j = 0; j < WN / 8; j++) mma(c[i][j], a + 2 * i, b[j]);
            }
        }
        if (more) {
            put(SA[cur ^ 1], SB[cur ^ 1], ra, rb, tid);
            cur ^= 1;
        }
        __syncthreads();
    }
    // The accumulators cross shared memory once, so every store to global memory is a full 16-byte unit.
    u32* sc = (u32*)S;
    #pragma unroll
    for (int band = 0; band < BANDS; band++) {
        const int top = band * BAND;
        #pragma unroll
        for (int i = 0; i < WM / 16; i++) {
            const int row = wm * WM + i * 16 + (lane >> 2) - top;
            if (wm * WM + i * 16 < top || wm * WM + i * 16 >= top + BAND) continue;
            #pragma unroll
            for (int j = 0; j < WN / 8; j++) {
                const int col = (wn * WN + j * 8) / 2 + (lane & 3);
                sc[row * (BN / 2) + col] = F2H(c[i][j][0]) | (F2H(c[i][j][1]) << 16);
                sc[(row + 8) * (BN / 2) + col] = F2H(c[i][j][2]) | (F2H(c[i][j][3]) << 16);
            }
        }
        __syncthreads();
        for (int id = tid; id < BAND * NU; id += NT) {
            const int row = top + id / NU;
            if (row < nrows) store(o + (long long)row * out_stride + (id % NU) * 8, S[id], outer - n0 - (id % NU) * 8);
        }
        if (band + 1 < BANDS) __syncthreads();
    }
}
"""


# dW[e] = x[rows of e].T @ g[rows of e] as [E, K, N]: a block owns BM x BN outputs of one expert and walks its rows.
_WGRAD_SOURCE = r"""
#define NT (32 * WARPS_M * WARPS_N)
#define WM (BM / WARPS_M)
#define WN (BN / WARPS_N)
#define MU (BM / 8)
#define NU (BN / 8)
#define A_UNITS (BK * MU)
#define B_UNITS (BK * NU)
#define A_PER ((A_UNITS + NT - 1) / NT)
#define B_PER ((B_UNITS + NT - 1) / NT)
#define IN_UNITS (2 * (A_UNITS + B_UNITS))
#define S_UNITS (IN_UNITS > BM * NU ? IN_UNITS : BM * NU)

template <int U, int PER> DEV void load_rows(unit* r, const u16* p, int stride, int nrows, int ncols, int tid) {
    #pragma unroll
    for (int i = 0; i < PER; i++) {
        const int id = tid + i * NT, row = id / U, col = (id % U) * 8;
        if (id < BK * U && row < nrows) load(r[i], p + (long long)row * stride + col, ncols - col); else zero(r[i]);
    }
}
template <int U, int PER> DEV void put(unit* s, const unit* r, int tid) {
    #pragma unroll
    for (int i = 0; i < PER; i++) { const int id = tid + i * NT; if (id < BK * U) s[swz<U>(id / U, id % U)] = r[i]; }
}

extern "C" __global__ __launch_bounds__(NT) void sm75_wgrad(
    const u16* x, const u16* g, u16* out, const int* ends, int M, int K, int N, int x_stride, int g_stride) {
    const int kt = (K + BM - 1) / BM, nt = (N + BN - 1) / BN, tile = blockIdx.x % (kt * nt), e = blockIdx.x / (kt * nt);
    const int k0 = (tile / nt) * BM, n0 = (tile % nt) * BN;
    const int start = e ? min(ends[e - 1], M) : 0, rows = min(ends[e], M) - start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / WARPS_N, wn = warp % WARPS_N;
    const u16* xa = x + (long long)start * x_stride + k0;
    const u16* ga = g + (long long)start * g_stride + n0;
    __shared__ __align__(16) unit S[S_UNITS];
    unit* const SA[2] = {S, S + A_UNITS};
    unit* const SB[2] = {S + 2 * A_UNITS, S + 2 * A_UNITS + B_UNITS};
    float c[WM / 16][WN / 8][4];
    #pragma unroll
    for (int i = 0; i < WM / 16; i++)
        #pragma unroll
        for (int j = 0; j < WN / 8; j++) { c[i][j][0] = 0; c[i][j][1] = 0; c[i][j][2] = 0; c[i][j][3] = 0; }
    if (rows > 0) {
        unit ra[A_PER], rb[B_PER];
        load_rows<MU, A_PER>(ra, xa, x_stride, rows, K - k0, tid);
        load_rows<NU, B_PER>(rb, ga, g_stride, rows, N - n0, tid);
        put<MU, A_PER>(SA[0], ra, tid); put<NU, B_PER>(SB[0], rb, tid);
        __syncthreads();
        int cur = 0;
        for (int r = 0; r < rows; r += BK) {
            const bool more = r + BK < rows;
            if (more) {
                load_rows<MU, A_PER>(ra, xa + (long long)(r + BK) * x_stride, x_stride, rows - r - BK, K - k0, tid);
                load_rows<NU, B_PER>(rb, ga + (long long)(r + BK) * g_stride, g_stride, rows - r - BK, N - n0, tid);
            }
            const u32 pa = saddr(SA[cur]), pb = saddr(SB[cur]);
            #pragma unroll
            for (int kk = 0; kk < BK / 8; kk++) {
                if (r + kk * 8 >= rows) continue;
                u32 a[WM / 8], b[WN / 8];
                const int row = kk * 8 + (lane & 7);
#if WM >= 32
                #pragma unroll
                for (int i = 0; i < WM / 32; i++) ldmt4(a + 4 * i, pa + 16 * swz<MU>(row, (wm * WM + i * 32) / 8 + (lane >> 3)));
#else
                // One ldmatrix for the whole warp: lanes 16 to 31 pass an unused address. ".aligned" in a branch that only
                // some lanes take hangs the GPU.
                ldmt2(a, lane < 16 ? pa + 16 * swz<MU>(row, wm * WM / 8 + (lane >> 3)) : pa);
#endif
#if WN >= 32
                #pragma unroll
                for (int i = 0; i < WN / 32; i++) ldmt4(b + 4 * i, pb + 16 * swz<NU>(row, (wn * WN + i * 32) / 8 + (lane >> 3)));
#else
                #pragma unroll
                for (int i = 0; i < WN / 8; i++) ldmt1(b + i, pb + 16 * swz<NU>(row, wn * WN / 8 + i));
#endif
                #pragma unroll
                for (int i = 0; i < WM / 16; i++)
                    #pragma unroll
                    for (int j = 0; j < WN / 8; j++) mma(c[i][j], a + 2 * i, b[j]);
            }
            if (more) {
                put<MU, A_PER>(SA[cur ^ 1], ra, tid); put<NU, B_PER>(SB[cur ^ 1], rb, tid);
                cur ^= 1;
            }
            __syncthreads();
        }
    }
    u32* sc = (u32*)S;
    #pragma unroll
    for (int i = 0; i < WM / 16; i++)
        #pragma unroll
        for (int j = 0; j < WN / 8; j++) {
            const int row = wm * WM + i * 16 + (lane >> 2), col = (wn * WN + j * 8) / 2 + (lane & 3);
            sc[row * (BN / 2) + col] = F2H(c[i][j][0]) | (F2H(c[i][j][1]) << 16);
            sc[(row + 8) * (BN / 2) + col] = F2H(c[i][j][2]) | (F2H(c[i][j][3]) << 16);
        }
    __syncthreads();
    u16* const o = out + ((long long)e * K + k0) * N + n0;
    for (int id = tid; id < BM * NU; id += NT)
        if (k0 + id / NU < K) store(o + (long long)(id / NU) * N + (id % NU) * 8, S[id], N - n0 - (id % NU) * 8);
}
"""


def _defines(config, **more):
    names = ("BM", "BN", "BK", "WARPS_M", "WARPS_N")
    return "".join(f"#define {n} {int(v)}\n" for n, v in (*zip(names, config), *more.items()))


def gemm_source(config, trans_b, aligned, by_column = True):
    return _defines(config, TRANS_B = trans_b, ALIGNED = aligned, BY_COLUMN = by_column) + _COMMON_SOURCE + _GEMM_SOURCE


def wgrad_source(config, aligned):
    return _defines(config, ALIGNED = aligned) + _COMMON_SOURCE + _WGRAD_SOURCE


def gemm_config(M, E, inner, outer):
    """(BM, BN, BK, warps along the rows, warps along the outputs) from the shapes alone, timed on T4 and TITAN RTX."""
    if outer <= 32:
        # 64 inner values per step: few sums per value read, so the reads in flight set the speed.
        return (64, 16 if outer <= 16 else 32, 64, 2, 1)
    if inner <= 32:
        BK = 16 if inner <= 16 else 32
        if M <= 32 * E:
            return (32, 128 if outer > 64 else 64, BK, 1, 4 if outer > 64 else 2)
        return (64, 128 if outer > 64 else 64, BK, 2, 2)
    if outer <= 128:
        return (64, 64, 64, 2, 2)
    if outer <= 1024 and M <= 64 * E:
        return (64, 128, 64, 2, 2)
    return (128, 256, 32, 4, 2)


def wgrad_config(M, E, K, N):
    if N <= 32:
        return (128 if K > 32 else 32, 16 if N <= 16 else 32, 32, 4 if K > 32 else 1, 1)
    if K <= 32:
        return (16 if K <= 16 else 32, 128 if N > 64 else 64, 32, 1, 4)
    return (64, 64, 32, 2, 2)


_KERNELS = {}
_COMPILE_LOCK = threading.Lock()


def _compile(source, name, capability = "75"):
    # _compile_kernel raises without CUDA_HOME; the source includes nothing, so any folder will do.
    from torch.utils import cpp_extension

    with _COMPILE_LOCK:
        home = cpp_extension.CUDA_HOME
        if home is None:
            cpp_extension.CUDA_HOME = os.path.dirname(torch.__file__)
        try:
            return torch.cuda._compile_kernel(source, name, compute_capability = capability)
        finally:
            cpp_extension.CUDA_HOME = home


def _launch(index, key, source, name, grid, threads, args):
    # A kernel belongs to the context it was loaded in and the launch takes the current stream: both must be x's GPU.
    with torch.cuda.device(index):
        kernel = _KERNELS.get((index, key))
        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                return False   # loading a module is not allowed inside a CUDA graph capture
            kernel = _KERNELS[(index, key)] = _compile(source(), name)
        kernel(grid = (grid, 1, 1), block = (threads, 1, 1), args = args)
    return True


def _int32_ends(offsets):
    return offsets if offsets.dtype == torch.int32 and offsets.is_contiguous() else offsets.to(torch.int32).contiguous()


def sm75_grouped_mm(inputs, weight, offsets, config = None):
    """offsets are cumulative row ends; rows past the last are zero. None: kernel not loadable during graph capture."""
    M, K = inputs.shape
    E, _, N = weight.shape
    out = inputs.new_empty((M, N))
    if M == 0 or N == 0:
        return out
    if K == 0 or E == 0:
        return out.zero_()
    if inputs.stride(1) != 1:
        inputs = inputs.contiguous()
    trans_b = weight.stride(1) == 1
    if not trans_b and weight.stride(2) != 1:
        weight = weight.contiguous()
    row = weight.stride(2) if trans_b else weight.stride(1)
    layout = (K, N, inputs.stride(0), weight.stride(0), row, inputs.data_ptr() // 2, weight.data_ptr() // 2)
    aligned = not any(s % 8 for s in layout)
    config = config or gemm_config(M, E, K, N)
    if not _launch(
        inputs.device.index, ("gemm", config, trans_b, aligned),
        lambda: gemm_source(config[:5], trans_b, aligned, *config[5:]), "sm75_gemm",
        (M // config[0] + E + 1) * -(-N // config[1]), 32 * config[3] * config[4],
        [inputs, weight, out, _int32_ends(offsets), M, E, K, N, inputs.stride(0), weight.stride(0), row, N],
    ):
        return None
    SM75_CALLS["gemm"] += 1
    return out


# Routed rows per expert up to which reading the packed blocks beats decoding once.
NF4_ROWS_PER_EXPERT = 40


def sm75_nf4_mm(x, packed, out, ends, trans_b, bf16, scales, table, scale2, offset, code):
    M, K = x.shape
    E, N = ends.numel(), out.shape[1]
    # The custom op is callable separately, so validate raw pointer assumptions here too.
    size = E * K * N
    if (
        x.dtype != torch.float16 or K % 64 or N % 64 or min(K, N) < 64 or max(K, N) > 8192
        or E > 1024 or M > NF4_ROWS_PER_EXPERT * E or packed.numel() * 2 != size or scales.numel() != size // 64
        or scale2.numel() != -(-size // 16384) or table.numel() != 256 or code.numel() != 16 or offset.numel() != 1
        or packed.dtype != torch.uint8 or scales.dtype != torch.uint8
        or any(t.dtype != torch.float32 for t in (scale2, table, offset, code))
        or any(t.device != x.device or not t.is_contiguous() for t in (packed, scales, table, scale2, offset, code))
        or ends.device != x.device or packed.data_ptr() % 4 or x.data_ptr() % 16 or not sm75_on(x.device.index)
    ):
        return False
    key = (x.device.index, trans_b, bf16)
    if x.is_cuda and key not in _NF4_CHECKED:
        if _capturing(x.device):
            return False
        with torch.no_grad(), torch.autocast("cuda", enabled = False):
            _check_nf4(x.device, trans_b, bf16)
        _NF4_CHECKED.add(key)
    return _nf4_launch(x, packed, out, ends, trans_b, bf16, scales, table, scale2, offset, code)


_NF4_CHECKED = set()


def _check_nf4(device, trans_b, bf16):
    # Check both addressing and arithmetic with an empty middle expert, once per variant.
    from .moe_nf4_grouped import _decode_torch
    g = torch.Generator("cpu").manual_seed(3407)
    def rand(n):
        return torch.randn(n, generator = g, device = "cpu")
    def u8(n):
        return torch.randint(256, (n,), generator = g, device = "cpu", dtype = torch.uint8)
    size = 3 * 128 * 128
    args = (u8(size // 2), u8(size // 64), rand(256), rand(3), rand(1), rand(16))
    dtype = torch.bfloat16 if bf16 else torch.float16
    w = _decode_torch(*args, size, 64, 256, True, dtype).view(3, 128, 128).half().float()
    if trans_b:
        w = w.mT
    x = rand((70, 128)).half()
    want = torch.cat((x[:5].float() @ w[0], x[5:].float() @ w[2]))
    ends = torch.tensor([5, 5, 70], device = device, dtype = torch.int32)
    out = torch.empty_like(x, device = device)
    p, *meta = [t.to(device) for t in args]
    if not _nf4_launch(x.to(device), p, out, ends, trans_b, bf16, *meta) or not (
        (out.cpu().float() - want).abs().max() <= 0.002 * want.abs().max()
    ):
        raise RuntimeError("sm75 NF4 grouped GEMM failed its numerical check")


def _nf4_launch(x, packed, out, ends, trans_b, bf16, scales, table, scale2, offset, code):
    M, K = x.shape
    E, N = ends.numel(), out.shape[1]
    config = (64, 64, 32, 2, 2)
    return _launch(
        x.device.index, ("nf4", trans_b, bf16),
        lambda: f"#define NF4 1\n#define NF4_BF16 {int(bf16)}\n" + gemm_source(config, trans_b, True), "sm75_gemm",
        (M // config[0] + E + 1) * (N // config[1]), 32 * config[3] * config[4],
        [x, packed, out, _int32_ends(ends), M, E, K, N, K, K * N // 4, K if trans_b else N, N,
         scales, table, scale2, offset, code],
    )


def _gguf_source(config, trans_b, block_bytes):
    prefix = f"#define GGUF_BYTES {block_bytes}\n"
    # Table name, codes and bytes per code. Only this type's table goes into the cached module.
    grids = {
        66: ("iq2xxs", 256, 8), 74: ("iq2xs", 512, 8), 82: ("iq2s", 1024, 8),
        98: ("iq3xxs", 256, 4), 110: ("iq3s", 512, 4), 136: ("iq4nl", 16, 1),
        50: ("iq1s", 2048, 2), 56: ("iq1s", 2048, 2),
    }
    if block_bytes in grids:
        from unsloth_zoo.gguf_kernels import formats

        name, size, width = grids[block_bytes]
        if name == "iq1s":  # packed: two bits per value
            grid = bytes.fromhex(formats._IQ1S_GRID_HEX)
        else:
            start = formats.TABLE_OFFSETS[name]
            grid = formats.table_values()[start : start + size * width]
        ctype = {1: "signed char", 2: "unsigned short", 4: "unsigned int", 8: "unsigned long long"}[width]
        if width > 1:
            grid = [int.from_bytes(bytes(grid[i : i + width]), "little") for i in range(0, len(grid), width)]
        prefix += f"static __device__ const {ctype} iq_grid[] = {{" + ",".join(map(str, grid)) + "};\n"
    return prefix + gemm_source(config, trans_b, True)


def sm75_gguf_mm(inputs, packed, out, counts, trans_b, block_bytes):
    """Like sm75_grouped_mm, with 256 values per packed block and no dense weight allocation."""
    M, inner = inputs.shape
    E, outer = counts.numel(), out.shape[1]
    N, K = (outer, inner) if trans_b else (inner, outer)
    stride = (K // 256) * (block_bytes // 2)
    config = (64, 64, 32, 2, 2)
    ends = counts.cumsum(0, dtype = torch.int32)
    return _launch(
        inputs.device.index, ("gguf", block_bytes, trans_b),
        lambda: _gguf_source(config, trans_b, block_bytes), "sm75_gemm",
        (M // config[0] + E + 1) * -(-outer // config[1]), 32 * config[3] * config[4],
        [inputs, packed, out, ends, M, E, inner, outer, inner, N * stride, stride, outer],
    )


def sm75_grouped_wgrad(inputs, grad, offsets, config = None):
    """dW[e] = inputs[rows of e].T @ grad[rows of e] as [E, K, N] in one launch; an expert without rows gets zeros."""
    M, K = inputs.shape
    N, E = grad.shape[1], offsets.shape[0]
    out = inputs.new_empty((E, K, N))
    if M == 0 or out.numel() == 0:
        return out.zero_()
    if inputs.stride(1) != 1:
        inputs = inputs.contiguous()
    if grad.stride(1) != 1 or grad.stride(0) < 0:
        grad = grad.contiguous()
    layout = (K, N, inputs.stride(0), grad.stride(0), inputs.data_ptr() // 2, grad.data_ptr() // 2)
    aligned = not any(s % 8 for s in layout)
    config = config or wgrad_config(M, E, K, N)
    if not _launch(
        inputs.device.index, ("wgrad", config, aligned), lambda: wgrad_source(config, aligned), "sm75_wgrad",
        E * -(-K // config[0]) * -(-N // config[1]), 32 * config[3] * config[4],
        [inputs, grad, out, _int32_ends(offsets), M, K, N, inputs.stride(0), grad.stride(0)],
    ):
        return None
    SM75_CALLS["wgrad"] += 1
    return out


_DEVICE_OK = {}
_CHECKED = {}
_OFF_REASON = None


def _turn_off(reason):
    global _OFF_REASON
    if _OFF_REASON is None:
        _OFF_REASON = reason
        print(f"Unsloth: the fast MoE expert kernel for T4 / RTX 20 GPUs is off, so MoE steps are slower: {reason}", flush = True)


def sm75_on(index):
    if index is None:
        return False
    ok = _DEVICE_OK.get(index)
    if ok is None:
        ok = (
            torch.version.cuda is not None and tuple(torch.cuda.get_device_capability(index)) == (7, 5)
            # sm_75 without tensor cores (GTX 16xx, T400 to T1200) has no mma.sync.
            and re.search(r"\bT4G?\b|RTX", torch.cuda.get_device_name(index) or "", re.IGNORECASE) is not None
        )
        _DEVICE_OK[index] = ok
    if not ok or _OFF_REASON is not None:
        return False
    if os.environ.get("UNSLOTH_MOE_SM75_GROUPED", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not hasattr(torch.cuda, "_compile_kernel"):
        _turn_off(f"torch {torch.__version__} cannot compile CUDA kernels at run time, a newer torch can")
        return False
    return True


# cuBLAS multiplies large blocks faster: it wins with few experts, many values per expert or rank > 128.
_LORA_MAX_RANK = 128
_MIN_EXPERTS = 16
_MAX_VALUES_PER_EXPERT = 1 << 20


def _forced():
    return os.environ.get("UNSLOTH_MOE_SM75_GROUPED", "").strip().lower() == "force"


def sm75_limits():
    """(largest rank, fewest experts) the kernel takes: what a traced call can check without the row count."""
    return (1 << 30, 0) if _forced() else (_LORA_MAX_RANK, _MIN_EXPERTS)


def sm75_worth(rows, E, K, N):
    """Whether the kernel is the faster path for this GEMM. UNSLOTH_MOE_SM75_GROUPED=force takes it for every shape."""
    if _forced():
        return True
    return min(K, N) <= _LORA_MAX_RANK and E >= _MIN_EXPERTS and rows * (K + N) <= _MAX_VALUES_PER_EXPERT * E


def _self_check(device):
    g = torch.Generator("cpu").manual_seed(0)
    counts = [5, 0, 70, 3]
    E, M = len(counts), sum(counts) + 2
    offsets = torch.tensor(counts, dtype = torch.int32, device = device).cumsum(0).to(torch.int32)
    def rand(*shape):
        # device: the caller may have made CUDA the default device.
        return torch.randn(*shape, generator = g, device = "cpu").to(device, torch.float16)
    def close(got, want, what):
        if got.shape != want.shape or not (got.double() - want).abs().max().item() <= 2e-3 * want.abs().max().item():
            raise RuntimeError(f"self-check of the {what} failed")
    for K, N in ((40, 136), (36, 20)):
        x, w, y = rand(M, K), rand(E, N, K), rand(M, N)
        fwd = torch.zeros(M, N, dtype = torch.float64, device = device)
        dx = torch.zeros(M, K, dtype = torch.float64, device = device)
        dw = torch.zeros(E, K, N, dtype = torch.float64, device = device)
        start = 0
        for e, c in enumerate(counts):
            rows = slice(start, start + c)
            start += c
            fwd[rows] = x[rows].double() @ w[e].double().T
            dx[rows] = y[rows].double() @ w[e].double()
            dw[e] = x[rows].double().T @ y[rows].double()
        close(sm75_grouped_mm(x, w.transpose(-2, -1), offsets), fwd, "forward")
        close(sm75_grouped_mm(y, w, offsets), dx, "input gradient")
        close(sm75_grouped_wgrad(x, y, offsets), dw, "weight gradient")


def _capturing(device):
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _guarded(fn, device, *args):
    index = device.index
    try:
        if index not in _CHECKED:
            if _capturing(device):   # the check reads results on the host
                SM75_CALLS["fallback"] += 1
                return None
            calls = dict(SM75_CALLS)
            with torch.no_grad(), torch.autocast("cuda", enabled = False):
                _self_check(device)
            SM75_CALLS.update(calls)
            _CHECKED[index] = True
        out = fn(*args)
        if out is None:
            SM75_CALLS["fallback"] += 1
        return out
    except out_of_memory_errors():
        raise
    except Exception as err:
        SM75_CALLS["fallback"] += 1
        _turn_off(f"{type(err).__name__}: {str(err).strip()[:300]}")
        return None


def sm75_mm_or_none(inputs, weight, offsets):
    """sm75_grouped_mm, or None when the caller has to take its previous path."""
    return _guarded(sm75_grouped_mm, inputs.device, inputs, weight, offsets)


def sm75_wgrad_or_none(inputs, grad, offsets):
    return _guarded(sm75_grouped_wgrad, inputs.device, inputs, grad, offsets)


def sm75_ready(inputs, weight):
    """Loads the kernel that sm75_grouped_mm(inputs, weight, ...) needs, so that a later CUDA graph capture finds it."""
    E, M = weight.shape[0], inputs.shape[0]
    ends = torch.zeros(E, dtype = torch.int32, device = inputs.device)
    return sm75_mm_or_none(inputs, weight, ends) is not None if M else True
