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

"""Products with packed 1-bit and 2-bit GGUF experts on the tensor cores of RTX 30 and 50 cards.

These types have at most four weight values per scale group. The kernel rounds those once and picks every weight with a byte
permute, so no weight is converted on its own; its weights are the reference decoder's, bit for bit."""

import ctypes
import os
import threading

import torch

from unsloth_zoo.temporary_patches import moe_grouped_sm75 as _runtime

from .formats import GGML_BLOCK, GGMLType as T, TABLE_OFFSETS, table_values

__all__ = ["CUDA_EXPERTS_STATS", "cuda_experts_mm", "cuda_experts_take"]

CUDA_EXPERTS_STATS = {"calls": 0, "refused": 0}
# type: (words read per 32 values, 32-bit words of a held block, grid, rows of the grid)
_TYPES = {
    T.IQ1_S: (4, 12, "iq1s", 2048), T.IQ1_M: (5, 14, "iq1s", 2048), T.IQ2_XXS: (5, 16, "iq2xxs", 256), T.IQ2_XS: (6, 18, "iq2xs", 512),
    T.IQ2_S: (7, 20, "iq2s", 1024), T.Q2_0: (5, 0, None, 0), T.Q2_K: (11, 0, None, 0),
}

_COMMON = r"""
#define DEV __device__ __forceinline__
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
DEV u32 PRMT(u32 a, u32 b, u32 s) { u32 v; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(s)); return v; }  // reads 16 bits of s
DEV u32 SMIN(u32 a, u32 b) { u32 v; asm("min.s32 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }  // in asm, so that the loop compiles as without it
#define POPC(v) __popc(v)
#define FUNNEL(lo, hi, by) __funnelshift_r(lo, hi, by)
struct alignas(16) unit { u32 w[4]; };
#if BF16
#define MMA_TYPE "bf16.bf16"
DEV u32 F2H(float f) { u32 b = __float_as_uint(f); return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16; }
DEV u32 STORE(float f) { return F2H(__uint_as_float(SMIN(__float_as_uint(f), 0x7fff0000u))); }  // F2H alone turns CUDA's NaN, 0x7fffffff, into -0
DEV float WIDE(u32 v) { return __uint_as_float(v << 16); }
#else
#define MMA_TYPE "f16.f16"
DEV u32 F2H(float f) { u16 s; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(s) : "f"(f)); return s; }
#define STORE F2H
DEV float WIDE(u32 v) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)v)); return f; }
#endif
DEV float HALF(u32 v) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((u16)v)); return f; }
// Without it the compiler works these addresses out again in every step.
#define KEEP(v) asm volatile("mov.b32 %0, %0;" : "+r"(v))
DEV u32 saddr(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
DEV void ldm4(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void ldmt4(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// a: rows g and g + 8 of the first 8 of k, then of the next 8; b: the same two halves of k.
DEV void mma(float* c, const u32* a, const u32* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." MMA_TYPE ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEV void copy_async(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src)); }
DEV void put_shared(u32 dst, const unit& u) { asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst), "r"(u.w[0]), "r"(u.w[1]), "r"(u.w[2]), "r"(u.w[3])); }
DEV void copy_commit() { asm volatile("cp.async.commit_group;"); }
DEV void copy_wait() { asm volatile("cp.async.wait_group 0;"); }
// The 8 rows one ldmatrix reads sit in 8 different bank groups.
template <int U> DEV int swz(int r, int u) { return r * U + (U >= 8 ? (u ^ (r & 7)) : U == 4 ? (u ^ ((r >> 1) & 3)) : u); }
"""

_UNPACK = r"""
// A scale group has at most four weight values. They are computed once, rounded, and every weight is picked with a byte
// permute: selector nibbles 2 q and 2 q + 1 are the two bytes of level q.
struct levels { u32 a, b; };
DEV levels pack(float l0, float l1, float l2, float l3) {
    levels v;
    v.a = F2H(l0) | (F2H(l1) << 16);
    v.b = F2H(l2) | (F2H(l3) << 16);
    return v;
}
DEV levels iq2_levels(float d) { return pack(d * 8.0f, d * 25.0f, d * 43.0f, 0.0f); }
DEV levels iq1_levels(float d, float delta) { return pack(d * (delta - 1.0f), d * delta, d * (delta + 1.0f), 0.0f); }
DEV u32 pick(levels v, u32 sel) { return PRMT(v.a, v.b, sel); }
DEV void eight(u32* w, levels v, u64 sel, u32 signs) {
    const u32 s0 = (u32)sel, s1 = (u32)(sel >> 32);
    w[0] = pick(v, s0) ^ ((signs * 0x40008000u) & 0x80008000u);
    w[1] = pick(v, s0 >> 16) ^ ((signs * 0x10002000u) & 0x80008000u);
    w[2] = pick(v, s1) ^ ((signs * 0x04000800u) & 0x80008000u);
    w[3] = pick(v, s1 >> 16) ^ ((signs * 0x01000200u) & 0x80008000u);
}
DEV void eight(u32* w, levels v, u64 sel) {
    const u32 s0 = (u32)sel, s1 = (u32)(sel >> 32);
    w[0] = pick(v, s0); w[1] = pick(v, s0 >> 16); w[2] = pick(v, s1); w[3] = pick(v, s1 >> 16);
}
DEV u32 parity7(u32 s) { return s | ((POPC(s) & 1) << 7); }

// The packed bytes of 32 consecutive values, read ahead of the arithmetic.
struct raw { u32 r[RAW]; };
DEV void fetch(raw& f, const u16* row, int col) {
    const u16* b = row + (col / QK) * (BS / 2);
    const int g = (col % QK) / 32;
    const u16* q = b + (TYPE == 22 || TYPE == 19 || TYPE == 29 ? 2 : 4) * g;
#if TYPE == 16
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = q[3]; f.r[4] = q[4];
#elif TYPE == 17
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = q[3]; f.r[4] = q[4]; f.r[5] = ((const u8*)b + g)[66];
#elif TYPE == 22
    const u8* p = (const u8*)b + g;
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = q[17]; f.r[4] = q[18]; f.r[5] = p[66]; f.r[6] = p[74];
#elif TYPE == 19
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = (b + g)[17];
#elif TYPE == 29
    f.r[0] = q[0]; f.r[1] = q[1]; f.r[2] = (b + g)[16];
    f.r[3] = b[24 + g / 2] >> (6 * (g & 1));
    f.r[4] = (b[24] >> 12) | ((b[25] >> 8) & 0xf0) | ((b[26] >> 4) & 0xf00) | (b[27] & 0xf000);
#elif TYPE == 42
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = q[3]; f.r[4] = q[4];
#elif TYPE == 10
    const u32* p = (const u32*)(b + 8 + 16 * (g / 4));
    #pragma unroll
    for (int i = 0; i < 8; i++) f.r[i] = (p[i] >> (2 * (g & 3))) & 0x03030303u;
    f.r[8] = b[g]; f.r[9] = b[40]; f.r[10] = b[41];
#endif
}
#if HOLD
// x @ W^T walks along the rows: a thread reads its block once and hands 32 values on per step. Words start behind the two
// scale bytes, where the fields of these types are aligned; the address itself may be 2 past a multiple of 4.
#define FIRST (TYPE == 16 || TYPE == 17 || TYPE == 22 || TYPE == 19 ? 1 : 0)
struct held { u32 s[HOLD]; u32 d; };
DEV void read_block(held& h, const u16* b) {
    if (FIRST) h.d = b[0];
    const u16* p = b + FIRST;
    const u32 off = (u32)((u64)p & 2);
    const u32* q = (const u32*)((const u8*)p - off);
    u32 v[HOLD + 1];
    #pragma unroll
    for (int i = 0; i < HOLD; i++) v[i] = q[i];
    v[HOLD] = off ? *(const u16*)(q + HOLD) : 0;
    #pragma unroll
    for (int i = 0; i < HOLD; i++) h.s[i] = FUNNEL(v[i], v[i + 1], 8 * off);
#if TYPE == 29
    h.d = ((h.s[12] >> 12) & 15) | ((h.s[12] >> 24) & 0xf0) | ((h.s[13] >> 4) & 0xf00) | ((h.s[13] >> 16) & 0xf000);
    // The eight scales of 6 bits, one behind the other.
    const u32 a = h.s[12], c = h.s[13];
    h.s[12] = (a & 0xfff) | ((a >> 4) & 0xfff000) | (c << 24);
    h.s[13] = ((c >> 8) & 15) | ((c >> 12) & 0xfff0);
#endif
}
template <int A, int B, int BY> DEV void shift_down(u32* s) {
    #pragma unroll
    for (int i = A; i + BY < B; i++) s[i] = s[i + BY];
}
// The next 32 values; the fields move down behind them.
DEV void take(raw& f, held& h) {
    u32* s = h.s;
    f.r[0] = h.d;
#if TYPE == 16
    f.r[1] = s[0] & 0xffff; f.r[2] = s[0] >> 16; f.r[3] = s[1] & 0xffff; f.r[4] = s[1] >> 16;
    shift_down<0, 16, 2>(s);
#elif TYPE == 17
    f.r[1] = s[0] & 0xffff; f.r[2] = s[0] >> 16; f.r[3] = s[1] & 0xffff; f.r[4] = s[1] >> 16; f.r[5] = s[16] & 255;
    shift_down<0, 16, 2>(s);
    s[16] = FUNNEL(s[16], s[17], 8); s[17] >>= 8;
#elif TYPE == 22
    f.r[1] = s[0] & 0xffff; f.r[2] = s[0] >> 16; f.r[3] = s[8] & 0xffff; f.r[4] = s[8] >> 16; f.r[5] = s[16] & 255; f.r[6] = s[18] & 255;
    shift_down<0, 8, 1>(s); shift_down<8, 16, 1>(s);
    s[16] = FUNNEL(s[16], s[17], 8); s[17] >>= 8; s[18] = FUNNEL(s[18], s[19], 8); s[19] >>= 8;
#elif TYPE == 19
    f.r[1] = s[0] & 0xffff; f.r[2] = s[0] >> 16; f.r[3] = s[8] & 0xffff;
    shift_down<0, 8, 1>(s);
    #pragma unroll
    for (int i = 8; i < 11; i++) s[i] = FUNNEL(s[i], s[i + 1], 16);
    s[11] >>= 16;
#elif TYPE == 29
    f.r[4] = h.d;
    f.r[0] = s[0] & 0xffff; f.r[1] = s[0] >> 16; f.r[2] = s[8] & 0xffff; f.r[3] = s[12] & 63;
    shift_down<0, 8, 1>(s);
    #pragma unroll
    for (int i = 8; i < 11; i++) s[i] = FUNNEL(s[i], s[i + 1], 16);
    s[11] >>= 16;
    s[12] = FUNNEL(s[12], s[13], 6); s[13] >>= 6;
#endif
}
#endif
DEV void unpack(u32* w, const raw& f, const u64* grid) {
#if TYPE == 16
    const u32 aux = f.r[3] | (f.r[4] << 16);
    const levels v = iq2_levels(HALF(f.r[0]) * (0.5f + (float)(aux >> 28)) * 0.25f);
    eight(w, v, grid[f.r[1] & 255], parity7(aux & 127));
    eight(w + 4, v, grid[f.r[1] >> 8], parity7((aux >> 7) & 127));
    eight(w + 8, v, grid[f.r[2] & 255], parity7((aux >> 14) & 127));
    eight(w + 12, v, grid[f.r[2] >> 8], parity7((aux >> 21) & 127));
#elif TYPE == 17
    const float d = HALF(f.r[0]);
    const levels v = iq2_levels(d * (0.5f + (float)(f.r[5] & 15)) * 0.25f), z = iq2_levels(d * (0.5f + (float)(f.r[5] >> 4)) * 0.25f);
    eight(w, v, grid[f.r[1] & 511], parity7(f.r[1] >> 9));
    eight(w + 4, v, grid[f.r[2] & 511], parity7(f.r[2] >> 9));
    eight(w + 8, z, grid[f.r[3] & 511], parity7(f.r[3] >> 9));
    eight(w + 12, z, grid[f.r[4] & 511], parity7(f.r[4] >> 9));
#elif TYPE == 22
    const float d = HALF(f.r[0]);
    const levels v = iq2_levels(d * (0.5f + (float)(f.r[6] & 15)) * 0.25f), z = iq2_levels(d * (0.5f + (float)(f.r[6] >> 4)) * 0.25f);
    const u32 h = f.r[5];
    eight(w, v, grid[(f.r[1] & 255) | ((h & 3) << 8)], f.r[3] & 255);
    eight(w + 4, v, grid[(f.r[1] >> 8) | ((h & 12) << 6)], f.r[3] >> 8);
    eight(w + 8, z, grid[(f.r[2] & 255) | ((h & 48) << 4)], f.r[4] & 255);
    eight(w + 12, z, grid[(f.r[2] >> 8) | ((h & 192) << 2)], f.r[4] >> 8);
#elif TYPE == 19
    const u32 h = f.r[3];
    const levels v = iq1_levels(HALF(f.r[0]) * (float)(2 * ((h >> 12) & 7) + 1), (h & 0x8000) ? -0.125f : 0.125f);
    eight(w, v, grid[(f.r[1] & 255) | ((h & 7) << 8)]);
    eight(w + 4, v, grid[(f.r[1] >> 8) | ((h & 0x38) << 5)]);
    eight(w + 8, v, grid[(f.r[2] & 255) | ((h & 0x1c0) << 2)]);
    eight(w + 12, v, grid[(f.r[2] >> 8) | ((h & 0xe00) >> 1)]);
#elif TYPE == 29
    const float d = HALF(f.r[4]);
    const float d0 = d * (float)(2 * (f.r[3] & 7) + 1), d1 = d * (float)(2 * ((f.r[3] >> 3) & 7) + 1);
    const u32 h = f.r[2];
    eight(w, iq1_levels(d0, (h & 8) ? -0.125f : 0.125f), grid[(f.r[0] & 255) | ((h & 7) << 8)]);
    eight(w + 4, iq1_levels(d0, (h & 0x80) ? -0.125f : 0.125f), grid[(f.r[0] >> 8) | ((h & 0x70) << 4)]);
    eight(w + 8, iq1_levels(d1, (h & 0x800) ? -0.125f : 0.125f), grid[(f.r[1] & 255) | (h & 0x700)]);
    eight(w + 12, iq1_levels(d1, (h & 0x8000) ? -0.125f : 0.125f), grid[(f.r[1] >> 8) | ((h & 0x7000) >> 4)]);
#elif TYPE == 42
    const float d = HALF(f.r[0]);
    const levels v = pack(-d, 0.0f * d, d, 2.0f * d);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const u32 q = f.r[1 + i] >> (4 * j);   // two codes: q0 | q1 << 8 times 0x22, plus 0x1010
            w[4 * i + j] = pick(v, ((q & 3) | ((q & 12) << 6)) * 0x22u + 0x1010u);
        }
    }
#elif TYPE == 10
    const float d = HALF(f.r[9]), m = HALF(f.r[10]);
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const u32 sc = (f.r[8] >> (8 * i)) & 255;
        const float dl = d * (float)(sc & 15), ml = m * (float)(sc >> 4);
        const levels v = pack(-ml, dl - ml, dl * 2.0f - ml, dl * 3.0f - ml);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const u32 t = f.r[4 * i + j] * 0x22u + 0x10101010u;
            w[8 * i + 2 * j] = pick(v, t);
            w[8 * i + 2 * j + 1] = pick(v, t >> 16);
        }
    }
#endif
}
"""

_GEMM = r"""
#define NT (32 * WARPS_M * WARPS_N)
#define WM (BM / WARPS_M)
#define WN (BN / WARPS_N)
#define KU (BK / 8)
#define NU (BN / 8)
#define A_UNITS (BM * KU)
#define B_UNITS (BK * NU)
#define A_PER ((A_UNITS + NT - 1) / NT)
#define B_RUNS (B_UNITS / 4)            // runs of 32 values
#define B_PER ((B_RUNS + NT - 1) / NT)
#define IN_UNITS (2 * (A_UNITS + B_UNITS))
#if WM % 32 || WN % 32 || BK % 32
#error "a warp takes 32 n rows and 32 n outputs"
#endif
#define BANDS (BM * NU <= IN_UNITS ? 1 : BM * NU <= 2 * IN_UNITS ? 2 : 4)
#define BAND (BM / BANDS)

DEV void start_a(u32 sa, const u16* x, int nrows, int k, int inner, int tid) {
    #pragma unroll
    for (int i = 0; i < A_PER; i++) {
        const int id = tid + i * NT, row = id / KU;
        if (id < A_UNITS && row < nrows) copy_async(sa + 16 * swz<KU>(row, id % KU), x + (long long)row * inner + k + (id % KU) * 8);
    }
    copy_commit();
}
DEV int run_row(int id) { return TRANS_B ? id / (BK / 32) : id / (BN / 32); }
DEV int run_col(int id) { return TRANS_B ? id % (BK / 32) : id % (BN / 32); }
DEV void fetch_b(raw* rb,
#if HOLD
    held* hb,
#endif
    const u16* w, int stride, int n0, int outer, int k, int inner, int tid) {
    #pragma unroll
    for (int i = 0; i < B_PER; i++) {
        const int id = tid + i * NT;
        const int row = (TRANS_B ? n0 : k) + run_row(id), col = (TRANS_B ? k : n0) + 32 * run_col(id);
        if (id < B_RUNS && row < (TRANS_B ? outer : inner) && col < (TRANS_B ? inner : outer)) {
#if HOLD
            if (!(col & 255)) read_block(hb[i], w + (long long)row * stride + (col / QK) * (BS / 2));
            take(rb[i], hb[i]);
#else
            fetch(rb[i], w + (long long)row * stride, col);
#endif
        }
    }
}
DEV void put_b(u32 sb, const raw* rb, const u64* grid, int n0, int outer, int k, int inner, int tid) {
    #pragma unroll
    for (int i = 0; i < B_PER; i++) {
        const int id = tid + i * NT;
        const int row = (TRANS_B ? n0 : k) + run_row(id), col = (TRANS_B ? k : n0) + 32 * run_col(id);
        // What lies outside belongs to outputs that are never stored: inner is a multiple of 32.
        if (id >= B_RUNS || row >= (TRANS_B ? outer : inner) || col >= (TRANS_B ? inner : outer)) continue;
        u32 v[16];
        unpack(v, rb[i], grid);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            unit u;
            u.w[0] = v[4 * j]; u.w[1] = v[4 * j + 1]; u.w[2] = v[4 * j + 2]; u.w[3] = v[4 * j + 3];
            put_shared(sb + 16 * (TRANS_B ? swz<KU>(run_row(id), 4 * run_col(id) + j) : swz<NU>(run_row(id), 4 * run_col(id) + j)), u);
        }
    }
}

// x sorted by expert, ends[e] = the row after e's last. w_expert, w_stride in u16.
extern "C" __global__ __launch_bounds__(NT) void packed_gemm(
    const u16* __restrict__ x, const u16* __restrict__ weight, u16* __restrict__ out, const int* __restrict__ ends, const u64* __restrict__ grid,
    const u16* __restrict__ add, int M, int E, int inner, int outer, int w_expert, int w_stride, int has_add) {
    // Row tile t of expert e sits in slot start_e / BM + e + t: these ranges never overlap. Slots without rows exit.
    const int ncols = (outer + BN - 1) / BN, at = blockIdx.x / ncols, n0 = (blockIdx.x % ncols) * BN;
    #define START(e) ((e) ? ends[(e) - 1] : 0)
    int lo = 0, hi = E - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (START(mid) / BM + mid <= at) lo = mid; else hi = mid - 1;
    }
    const int e = lo, start = START(e), stop = ends[e], r0 = start + (at - start / BM - e) * BM, nrows = min(BM, stop - r0);
    if (nrows <= 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / WARPS_N, wn = warp % WARPS_N;
    const u16* xa = x + (long long)r0 * inner;
    const u16* w = weight + (long long)e * w_expert;

    __shared__ __align__(16) unit S[IN_UNITS];
    #define SA(s) (base + 16 * ((s) * A_UNITS))
    #define SB(s) (base + 16 * (2 * A_UNITS + (s) * B_UNITS))
    const u32 base = saddr(S);
    float c[WM / 16][WN / 8][4];
    #pragma unroll
    for (int i = 0; i < WM / 16; i++)
        #pragma unroll
        for (int j = 0; j < WN / 8; j++) { c[i][j][0] = 0; c[i][j][1] = 0; c[i][j][2] = 0; c[i][j][3] = 0; }

    raw rb[B_PER];
#if HOLD
    held hb[B_PER];
#define HB hb,
#else
#define HB
#endif
    start_a(base, xa, nrows, 0, inner, tid);
    fetch_b(rb, HB w, w_stride, n0, outer, 0, inner, tid);
    put_b(SB(0), rb, grid, n0, outer, 0, inner, tid);
    copy_wait();
    __syncthreads();
    int cur = 0;
    // One ldmatrix brings the four registers of a, or two pairs of b, in the order the product wants them.
    u32 la[KU / 2][WM / 16], lb[KU / 2][WN / 16];
    #pragma unroll
    for (int kk = 0; kk < KU / 2; kk++) {
        #pragma unroll
        for (int i = 0; i < WM / 16; i++) { la[kk][i] = SA(0) + 16 * swz<KU>(wm * WM + i * 16 + (lane & 15), 2 * kk + (lane >> 4)); KEEP(la[kk][i]); }
        #pragma unroll
        for (int i = 0; i < WN / 16; i++) {
            const int k8 = 2 * kk + ((lane >> 3) & 1), n8 = (wn * WN + i * 16) / 8 + (lane >> 4);
            lb[kk][i] = SB(0) + 16 * (TRANS_B ? swz<KU>(n8 * 8 + (lane & 7), k8) : swz<NU>(k8 * 8 + (lane & 7), n8));
            KEEP(lb[kk][i]);
        }
    }
    for (int k = 0; k < inner; k += BK) {
        const bool more = k + BK < inner;
        if (more) {
            start_a(SA(cur ^ 1), xa, nrows, k + BK, inner, tid);
            fetch_b(rb, HB w, w_stride, n0, outer, k + BK, inner, tid);
        }
        if (wm * WM < nrows) {
            const u32 pa = 16 * cur * A_UNITS, pb = 16 * cur * B_UNITS;
            #pragma unroll
            for (int kk = 0; kk < KU / 2; kk++) {
                u32 a[WM / 16][4], b[WN / 16][4];
                #pragma unroll
                for (int i = 0; i < WM / 16; i++) ldm4(a[i], la[kk][i] + pa);
                #pragma unroll
                for (int i = 0; i < WN / 16; i++)
#if TRANS_B
                    ldm4(b[i], lb[kk][i] + pb);
#else
                    ldmt4(b[i], lb[kk][i] + pb);
#endif
                #pragma unroll
                for (int i = 0; i < WM / 16; i++) {
                    if (wm * WM + i * 16 >= nrows) continue;
                    #pragma unroll
                    for (int j = 0; j < WN / 8; j++) mma(c[i][j], a[i], b[j / 2] + 2 * (j & 1));
                }
            }
        }
        if (more) {
            put_b(SB(cur ^ 1), rb, grid, n0, outer, k + BK, inner, tid);
            copy_wait();
            cur ^= 1;
        }
        __syncthreads();
    }
    // Shared memory gathers the outputs, so every store to the card is a full 16-byte unit.
    u32* sc = (u32*)S;
    u16* const o = out + (long long)r0 * outer + n0;
    #pragma unroll
    for (int band = 0; band < BANDS; band++) {
        const int top = band * BAND;
        #pragma unroll
        for (int i = 0; i < WM / 16; i++) {
            const int first = wm * WM + i * 16;
            if (first < top || first >= top + BAND || first >= nrows) continue;
            #pragma unroll
            for (int j = 0; j < WN / 8; j++) {
                const int col = wn * WN + j * 8 + 2 * (lane & 3);
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int row = first + 8 * h + (lane >> 2);
                    float p = c[i][j][2 * h], q = c[i][j][2 * h + 1];
                    if (has_add && row < nrows && n0 + col < outer) {
                        const u32 v = *(const u32*)(add + (long long)(r0 + row) * outer + n0 + col);
                        p += WIDE(v & 0xffff); q += WIDE(v >> 16);
                    }
                    sc[(row - top) * (BN / 2) + col / 2] = STORE(p) | (STORE(q) << 16);
                }
            }
        }
        __syncthreads();
        for (int id = tid; id < BAND * NU; id += NT) {
            const int row = top + id / NU, col = (id % NU) * 8;
            if (row < nrows && n0 + col < outer) *(unit*)(o + (long long)row * outer + col) = S[id];
        }
        if (band + 1 < BANDS) __syncthreads();
    }
}
"""

# Rows of x, outputs and inner values per step, warps along the rows and along the outputs: the fastest of eight in nearly every
# product of 512 to 4,096 tokens on RTX 3060, 3090 and 5060 Ti.
_TILE = (64, 128, 32, 2, 2)
# Rows of x per expert up to which it was timed and never slower. The kernel decodes an expert again for every 64 rows.
_UP_TO_ROWS, _MOST_ROWS = 256, {(T.Q2_K, True): 128}
# (type, x @ W^T): rows of x per expert below which the Triton kernels were faster in some of the cases. Those not named: never.
_FROM_ROWS = {(T.IQ1_S, False): 32, (T.IQ1_M, False): 1, (T.Q2_K, True): 32}
_FROM_ROWS_RTX50 = {(T.IQ2_S, False): 8, (T.IQ1_M, False): 8}
# Desktop GeForce cards on which the kernel was timed against the others.
_ARCHS = frozenset(((8, 6), (8, 9), (12, 0)))
_OK = {}
_CHECKED = set()
_FAILED = set()
_GRIDS = {}
_READY = {}


class _Ready:
    """One compiled kernel with its argument slots. PyTorch's own call opens the CUDA library and wraps every argument again at
    each launch, longer than a small product takes. CUDA copies the values at the launch, so the slots are free after it."""

    __slots__ = ("function", "kernel", "launch", "lock", "pointers", "slots", "threads")

    def __init__(self, kernel, threads, args):
        self.kernel, self.threads, self.lock = kernel, threads, threading.Lock()
        self.slots = [ctypes.c_void_p() if isinstance(a, torch.Tensor) else ctypes.c_int() for a in args]
        self.pointers = (ctypes.c_void_p * len(args))(*(ctypes.addressof(slot) for slot in self.slots))
        try:
            self.function = kernel.func
            self.launch = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel
            self.launch.argtypes = [ctypes.c_void_p, *([ctypes.c_uint] * 7), *([ctypes.c_void_p] * 3)]
        except AttributeError:   # a PyTorch that keeps them elsewhere
            self.launch = None

    def __call__(self, grid, args):
        if self.launch is None:
            return self.kernel(grid = (grid, 1, 1), block = (self.threads, 1, 1), args = args)
        stream = torch.cuda.current_stream().cuda_stream
        values = [a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args]
        with self.lock:
            for slot, value in zip(self.slots, values):
                slot.value = value
            code = self.launch(self.function, grid, 1, 1, self.threads, 1, 1, 0, stream, self.pointers, None)
        if code:
            torch.cuda._utils._check_cuda(code)


def _run(index, key, source, grid, threads, args):
    # A kernel belongs to the context it was loaded in and the launch takes the current stream: both must be x's GPU.
    with torch.cuda.device(index):
        ready = _READY.get((index, key))
        if ready is None:
            if torch.cuda.is_current_stream_capturing():
                return False   # loading a module is not allowed inside a CUDA graph capture
            ready = _READY[(index, key)] = _Ready(_runtime._compile(source(), "packed_gemm", _card_ok(index)[2]), threads, args)
        ready(grid, args)
    return True


def _setting():
    return os.environ.get("UNSLOTH_GGUF_EXPERTS_CUDA", "1").strip().lower()


def _card_ok(index):
    ok = _OK.get(index)
    if ok is None:
        arch, name = tuple(torch.cuda.get_device_capability(index)), torch.cuda.get_device_name(index)
        ok = _OK[index] = (
            torch.version.cuda is not None and hasattr(torch.cuda, "_compile_kernel"),
            arch in _ARCHS and "GeForce RTX" in name and "Laptop" not in name,
            f"{arch[0]}{arch[1]}" if arch[0] >= 8 else None,
        )
    return ok


def _from_rows(kind, trans_b, rtx50 = False):
    """Rows of x per expert from which the kernel was never slower than the others."""
    rows = _FROM_ROWS.get((kind, trans_b), 0)
    return max(rows, _FROM_ROWS_RTX50.get((kind, trans_b), 1)) if rtx50 else rows


def cuda_experts_take(x, packed, ggml_type, shape, trans_b):
    """Whether this product goes to the kernel: type, card, and the alignment that its loads need."""
    if ggml_type not in _TYPES or x.device.type != "cuda" or x.dtype not in (torch.bfloat16, torch.float16):
        return False
    mode = _setting()
    if mode in ("0", "false", "no", "off"):
        return False
    index = x.device.index or 0
    built, timed, capability = _card_ok(index)
    if not built or capability is None or not (timed or mode == "force"):
        return False
    E, N, K = shape
    if mode != "force" and not _from_rows(ggml_type, trans_b, capability == "120") * E <= x.shape[0] <= _MOST_ROWS.get((ggml_type, trans_b), _UP_TO_ROWS) * E:
        return False
    if not packed.is_contiguous() and (packed.dim() != 3 or packed.stride(2) != 1 or packed.stride(0) % 4 or packed.stride(1) % 4):
        return False
    return (
        (index, ggml_type, trans_b) not in _FAILED and E > 0 and x.shape[0] > 0 and N % 32 == 0 and K % (64 if ggml_type == T.Q2_0 else 256) == 0
        and x.data_ptr() % 16 == 0 and packed.data_ptr() % 4 == 0
    )


def _grid(ggml_type, device):
    """Per row of the grid four selectors of 16 bits, each for two neighbouring weights."""
    grid = _GRIDS.get((device, ggml_type))
    if grid is None:
        _, _, name, rows = _TYPES[ggml_type]
        words = [0]
        if name is not None:
            level = {-1: 0, 0: 1, 1: 2} if name == "iq1s" else {8: 0, 25: 1, 43: 2}
            start = TABLE_OFFSETS[name]
            flat = [level[v] for v in table_values()[start : start + rows * 8]]
            words = [sum((2 * q | (2 * q + 1) << 4) << (8 * i) for i, q in enumerate(flat[r : r + 8])) for r in range(0, rows * 8, 8)]
        grid = _GRIDS[(device, ggml_type)] = torch.tensor(words, dtype = torch.int64, device = "cpu").to(device)
    return grid


def _source(ggml_type, trans_b, bf16):
    qk, bs = GGML_BLOCK[ggml_type]
    raw, held, _, _ = _TYPES[ggml_type]
    names = dict(
        zip(("BM", "BN", "BK", "WARPS_M", "WARPS_N"), _TILE), TRANS_B = trans_b, BF16 = bf16, TYPE = ggml_type, BS = bs, QK = qk, RAW = raw,
        HOLD = held if trans_b else 0,
    )
    return "".join(f"#define {n} {int(v)}\n" for n, v in names.items()) + _COMMON + _UNPACK + _GEMM


def _launch(x, packed, ggml_type, shape, ends, trans_b, addend, out):
    E, N, K = shape
    M, inner = x.shape
    outer = out.shape[1]
    qk, bs = GGML_BLOCK[ggml_type]
    stride = K // qk * (bs // 2)
    # Half of a stack whose gate and up rows have two types: longer steps between its rows and its experts.
    expert, stride = (N * stride, stride) if packed.is_contiguous() else (packed.stride(0) // 2, packed.stride(1) // 2)
    bf16 = x.dtype == torch.bfloat16
    return _run(
        x.device.index or 0, ("gguf_experts", ggml_type, trans_b, bf16), lambda: _source(ggml_type, trans_b, bf16),
        (M // _TILE[0] + E) * -(-outer // _TILE[1]), 32 * _TILE[3] * _TILE[4],
        [x, packed, out, ends, _grid(ggml_type, x.device), x if addend is None else addend, M, E, inner, outer, expert, stride, int(addend is not None)],
    )


def _check(device, ggml_type, trans_b, dtype):
    """One small product with an empty expert, a full and a partial tile, against the reference decoder on the CPU."""
    from .reference import dequantize_reference

    qk, bs = GGML_BLOCK[ggml_type]
    g = torch.Generator("cpu").manual_seed(3407)
    E, N, K, counts = 3, 160, 512, (5, 0, 70)
    p = torch.randint(256, (E * N * K // qk, bs), generator = g, dtype = torch.uint8, device = "cpu")
    scale = 80 if ggml_type == T.Q2_K else 0
    if ggml_type == T.IQ1_M:
        p[:, 53], p[:, 55] = p[:, 53] & 0x7F, p[:, 55] & 15 | 0x10
    else:
        p[:, scale + 1] = p[:, scale + 1] & 3 | 0x18
    if ggml_type == T.Q2_K:
        p[:, 83] = p[:, 83] & 3 | 0x18
    p = p.reshape(-1)
    w = dequantize_reference(p, ggml_type, (E, N, K), dtype).float()
    if trans_b:
        w = w.transpose(1, 2)
    x = torch.randn(sum(counts), w.shape[1], device = "cpu", generator = g).to(dtype)
    add = torch.randn(sum(counts), w.shape[2], device = "cpu", generator = g).to(dtype)
    want = torch.cat((x[:5].float() @ w[0], x[5:].float() @ w[2])) + add.float()
    out = torch.empty_like(want, device = device, dtype = dtype)
    ends = torch.tensor(counts, device = device).cumsum(0).to(torch.int32)
    if not _launch(x.to(device), p.to(device), ggml_type, (E, N, K), ends, trans_b, add.to(device), out):
        return None
    return bool((out.cpu().float() - want).abs().max() <= (0.004 if dtype == torch.bfloat16 else 0.002) * want.abs().max())


def cuda_experts_mm(x, packed, ggml_type, shape, counts, trans_b, addend, out):
    """out = x @ W[e]^T (trans_b) or x @ W[e], plus addend, rounded once; rows of x sorted by expert. False: not run."""
    key = (x.device.index, ggml_type, trans_b)
    check = (*key, x.dtype)
    if check not in _CHECKED:
        with torch.no_grad():
            right = None if _runtime._capturing(x.device) else _check(x.device, ggml_type, trans_b, x.dtype)
        if right is None:   # inside a CUDA graph capture no kernel can be loaded
            CUDA_EXPERTS_STATS["refused"] += 1
            return False
        if not right:
            _FAILED.add(key)
            raise RuntimeError("the packed expert kernel failed its self-check")
        _CHECKED.add(check)
    ends = counts.cumsum(0, dtype = torch.int32)
    if not _launch(x, packed, ggml_type, shape, ends, trans_b, addend, out):
        CUDA_EXPERTS_STATS["refused"] += 1
        return False
    CUDA_EXPERTS_STATS["calls"] += 1
    return True
