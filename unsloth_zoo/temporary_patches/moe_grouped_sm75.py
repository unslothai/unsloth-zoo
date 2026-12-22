# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Grouped fp16 GEMM for sm_75 (T4, RTX 20xx): all experts in one launch, on the tensor cores.

torch._grouped_mm runs one cuBLAS GEMM per expert there (128 to 256 launches per call) and Triton has no tensor-core
dot below sm_80. This CUDA kernel is compiled once per tile shape by NVRTC (part of torch). Each block owns one tile of
up to BM rows of one expert, which it finds from the cumulative row ends on the device (no host copy), and runs
mma.sync m16n8k8 with a float32 accumulator. UNSLOTH_MOE_SM75_GROUPED=0 restores the previous path."""

import os
import re
import threading

import torch

__all__ = ["sm75_on", "sm75_worth", "sm75_ready", "sm75_mm_or_none", "sm75_wgrad_or_none", "SM75_CALLS"]

# Launches of each kernel; "fallback" counts calls that kept the previous path (a failure, or an unprepared capture).
SM75_CALLS = {"gemm": 0, "wgrad": 0, "fallback": 0}

# A tile: BM rows x BN outputs, BK inner values per step, WARPS_M x WARPS_N warps. Inner and outer sizes that are not
# multiples of 8, or rows that do not start on 16 bytes, take the ALIGNED = 0 build (2-byte loads and stores).
_COMMON_SOURCE = r"""
#define DEV __device__ __forceinline__
typedef unsigned short u16; typedef unsigned int u32;
struct unit { u32 w[4]; };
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
#if OUT32
typedef float out_t;
#else
typedef u16 out_t;
#endif

DEV void load_a(unit* ra, const u16* x, int stride, int nrows, int k, int inner, int tid) {
    #pragma unroll
    for (int i = 0; i < A_PER; i++) {
        const int id = tid + i * NT, row = id / KU, col = k + (id % KU) * 8;
        if (row < nrows) load(ra[i], x + (long long)row * stride + col, inner - col); else zero(ra[i]);
    }
}
DEV void load_b(unit* rb, const u16* w, int stride, int n0, int outer, int k, int inner, int tid) {
    #pragma unroll
    for (int i = 0; i < B_PER; i++) {
        const int id = tid + i * NT;
#if TRANS_B
        const int row = n0 + id / KU, col = k + (id % KU) * 8, rows = outer, cols = inner;  // W[n, k]
#else
        const int row = k + id / NU, col = n0 + (id % NU) * 8, rows = inner, cols = outer;  // W[k, n]
#endif
        if (row < rows) load(rb[i], w + (long long)row * stride + col, cols - col); else zero(rb[i]);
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
    const u16* x, const u16* weight, out_t* out, const int* ends, const float* bias, const float* row_scale,
    int M, int E, int e_lo, int inner, int outer, int x_stride, int w_expert, int w_stride, int out_stride) {
    // Row tile t of expert e sits in slot start_e / BM + e + t: those ranges never overlap, so the row ends alone place
    // every tile and no second prefix sum is needed. Slots without rows exit. ``weight`` holds the E experts from e_lo
    // on. With ZERO_REST, expert E stands for the rows past the last end, which are zero as in the per-expert loop.
    const int ncols = (outer + BN - 1) / BN;
    #define START(e) ((e) + e_lo ? min(ends[(e) + e_lo - 1], M) : 0)
    const int first = START(0), at = blockIdx.x / ncols;
    int lo = 0, hi = E;  // last expert whose first slot is <= at
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if ((START(mid) - first) / BM + mid <= at) lo = mid; else hi = mid - 1;
    }
    const int e = lo, start = START(e), stop = e < E ? START(e + 1) : M, s0 = (start - first) / BM + e;
#if BY_COLUMN
    // The row tiles of one output column run next to each other, so they read the same weights while those are cached.
    const int slots = (e < E ? (stop - first) / BM + e + 1 : M / BM + E + 1) - s0, id0 = blockIdx.x - s0 * ncols;
    const int slot = id0 % slots, n0 = (id0 / slots) * BN;
#else
    const int slot = at - s0, n0 = (blockIdx.x % ncols) * BN;
#endif
    const int r0 = start + slot * BM, nrows = min(BM, stop - r0);
#if ZERO_REST
    if (nrows <= 0) return;
#else
    if (nrows <= 0 || e == E) return;
#endif
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / WARPS_N, wn = warp % WARPS_N;
    out_t* const o = out + (long long)r0 * out_stride + n0;
#if ZERO_REST
    if (e == E) {
        for (int id = tid; id < BM * BN; id += NT)
            if (id / BN < nrows && id % BN < outer - n0) o[(long long)(id / BN) * out_stride + id % BN] = 0;
        return;
    }
#endif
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
    load_b(rb, w, w_stride, n0, outer, 0, inner, tid);
    put(SA[0], SB[0], ra, rb, tid);
    __syncthreads();
    int cur = 0;
    for (int k = 0; k < inner; k += BK) {
        const bool more = k + BK < inner;
        if (more) {
            load_a(ra, xa, x_stride, nrows, k + BK, inner, tid);
            load_b(rb, w, w_stride, n0, outer, k + BK, inner, tid);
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
    #pragma unroll
    for (int i = 0; i < WM / 16; i++)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int row = wm * WM + i * 16 + h * 8 + (lane >> 2);
#if ROW_SCALE
            const float scale = row < nrows ? row_scale[r0 + row] : 1.0f;
#endif
            #pragma unroll
            for (int j = 0; j < WN / 8; j++)
                #pragma unroll
                for (int q = 0; q < 2; q++) {
                    const int col = wn * WN + j * 8 + (lane & 3) * 2 + q;
                    float& v = c[i][j][2 * h + q];
#if ROW_SCALE
                    v = v / scale;
#endif
#if BIAS
                    if (n0 + col < outer) v += bias[(long long)(e + e_lo) * outer + n0 + col];
#endif
#if OUT32
                    if (row < nrows && n0 + col < outer) o[(long long)row * out_stride + col] = v;
#endif
                }
        }
#if !OUT32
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
#endif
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


def gemm_source(config, trans_b, aligned, out32 = False, bias = False, row_scale = False, zero_rest = True, by_column = True):
    return _defines(config, TRANS_B = trans_b, ALIGNED = aligned, OUT32 = out32, BIAS = bias, ROW_SCALE = row_scale,
                    ZERO_REST = zero_rest, BY_COLUMN = by_column) + _COMMON_SOURCE + _GEMM_SOURCE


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


def _compile(source, name):
    # _compile_kernel asks for the CUDA toolkit's include folder and raises without CUDA_HOME, which a pip install does
    # not have. The source includes nothing, so any folder will do: torch's own, for this call only.
    from torch.utils import cpp_extension

    with _COMPILE_LOCK:
        home = cpp_extension.CUDA_HOME
        if home is None:
            cpp_extension.CUDA_HOME = os.path.dirname(torch.__file__)
        try:
            return torch.cuda._compile_kernel(source, name, compute_capability = "75")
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


def sm75_grouped_mm(inputs, weight, offsets, config = None, out = None, bias = None, row_scale = None, e_lo = None):
    """torch._grouped_mm(inputs [M, K], weight [E, K, N] view, offs = cumulative row ends) in one launch; rows past the
    last end are zero. With ``e_lo`` the weight holds only the experts from e_lo on, ``out`` (fp16 or fp32) gets their
    rows and no others. Each row is divided by row_scale [M] and gets bias [experts, N] added before the one rounding."""
    M, K = inputs.shape
    E, _, N = weight.shape
    window = e_lo is not None
    if out is None:
        out = inputs.new_empty((M, N))
    if M == 0 or N == 0 or (window and E == 0):
        return out
    if (K == 0 or E == 0) and not window:
        return out.zero_()
    if inputs.stride(1) != 1:
        inputs = inputs.contiguous()
    trans_b = weight.stride(1) == 1
    if not trans_b and weight.stride(2) != 1:
        weight = weight.contiguous()
    row = weight.stride(2) if trans_b else weight.stride(1)
    layout = (K, N, inputs.stride(0), weight.stride(0), row, out.stride(0), inputs.data_ptr() // 2, weight.data_ptr() // 2,
              out.data_ptr() // 2)
    aligned = not any(s % 8 for s in layout)
    if bias is not None:
        bias = bias.to(torch.float32).contiguous()
    if row_scale is not None:
        row_scale = row_scale.to(torch.float32).contiguous()
    config = config or gemm_config(M, E, K, N)
    flags = (trans_b, aligned, out.dtype == torch.float32, bias is not None, row_scale is not None, not window)
    if not _launch(
        inputs.device.index, ("gemm", config, flags), lambda: gemm_source(config[:5], *flags, *config[5:]), "sm75_gemm",
        (M // config[0] + E + 1) * -(-N // config[1]), 32 * config[3] * config[4],
        [inputs, weight, out, _int32_ends(offsets), out if bias is None else bias, out if row_scale is None else row_scale,
         M, E, e_lo or 0, K, N, inputs.stride(0), weight.stride(0), row, out.stride(0)],
    ):
        return None
    SM75_CALLS["gemm"] += 1
    return out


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
    """Whether cuda:index takes the kernels: sm_75 with tensor cores, a torch that compiles CUDA source, not switched off
    by UNSLOTH_MOE_SM75_GROUPED=0 or by an earlier failure."""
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


# Where the one launch beats cuBLAS's launch per expert on both a T4 and a TITAN RTX. cuBLAS multiplies large blocks
# faster, so it wins with few experts, with many values per expert, and for expert weights themselves (rank > 128).
_LORA_MAX_RANK = 128
_MIN_EXPERTS = 16
_MAX_VALUES_PER_EXPERT = 1 << 20


def sm75_worth(rows, E, K, N):
    """Whether the kernel is the faster path for this GEMM. UNSLOTH_MOE_SM75_GROUPED=force takes it for every shape."""
    if os.environ.get("UNSLOTH_MOE_SM75_GROUPED", "").strip().lower() == "force":
        return True
    return min(K, N) <= _LORA_MAX_RANK and E >= _MIN_EXPERTS and rows * (K + N) <= _MAX_VALUES_PER_EXPERT * E


def _self_check(device):
    """Forward, dX, dW and the gpt-oss epilogue against fp64 on a small ragged problem (an empty expert, tails, rows past
    the last end), once per GPU."""
    g = torch.Generator().manual_seed(0)
    counts = [5, 0, 70, 3]
    E, M = len(counts), sum(counts) + 2
    offsets = torch.tensor(counts, dtype = torch.int32, device = device).cumsum(0).to(torch.int32)
    def rand(*shape):
        return torch.randn(*shape, generator = g).to(device, torch.float16)
    def close(got, want, what):
        if got.shape != want.shape or not (got.double() - want).abs().max().item() <= 2e-3 * want.abs().max().item():
            raise RuntimeError(f"self-check of the {what} failed")
    for K, N in ((40, 136), (36, 20)):
        x, w, y = rand(M, K), rand(E, N, K), rand(M, N)
        bias, scale = torch.randn(E, N, generator = g).to(device), 2.0 ** torch.randint(-3, 4, (M,), generator = g).to(device)
        fwd = torch.zeros(M, N, dtype = torch.float64, device = device)
        dx = torch.zeros(M, K, dtype = torch.float64, device = device)
        dw = torch.zeros(E, K, N, dtype = torch.float64, device = device)
        ep = torch.zeros(M, N, dtype = torch.float64, device = device)
        start = 0
        for e, c in enumerate(counts):
            rows = slice(start, start + c)
            start += c
            fwd[rows] = x[rows].double() @ w[e].double().T
            dx[rows] = y[rows].double() @ w[e].double()
            dw[e] = x[rows].double().T @ y[rows].double()
            if e:
                ep[rows] = fwd[rows] / scale[rows, None].double() + bias[e].double()
        close(sm75_grouped_mm(x, w.transpose(-2, -1), offsets), fwd, "forward")
        close(sm75_grouped_mm(y, w, offsets), dx, "input gradient")
        close(sm75_grouped_wgrad(x, y, offsets), dw, "weight gradient")
        out = torch.zeros(M, N, device = device)
        close(sm75_grouped_mm(x, w[1:].transpose(-2, -1), offsets, out = out, bias = bias, row_scale = scale, e_lo = 1), ep, "epilogue")


def _capturing(device):
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _guarded(fn, device, *args, **kwargs):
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
        out = fn(*args, **kwargs)
        if out is None:
            SM75_CALLS["fallback"] += 1
        return out
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as err:
        SM75_CALLS["fallback"] += 1
        _turn_off(f"{type(err).__name__}: {str(err).strip()[:300]}")
        return None


def sm75_mm_or_none(inputs, weight, offsets, **kwargs):
    """sm75_grouped_mm, or None when the caller has to take its previous path."""
    return _guarded(sm75_grouped_mm, inputs.device, inputs, weight, offsets, **kwargs)


def sm75_wgrad_or_none(inputs, grad, offsets):
    return _guarded(sm75_grouped_wgrad, inputs.device, inputs, grad, offsets)


def sm75_ready(inputs, weight):
    """Loads the kernel that sm75_grouped_mm(inputs, weight, ...) needs, so that a later CUDA graph capture finds it."""
    E, M = weight.shape[0], inputs.shape[0]
    ends = torch.zeros(E, dtype = torch.int32, device = inputs.device)
    return sm75_mm_or_none(inputs, weight, ends) is not None if M else True
