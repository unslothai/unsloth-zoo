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

"""Products with packed experts on the tensor cores of RTX 30 and 50 cards: GGUF types from 1 to 8 bits, MXFP4 and NVFP4.

One frame, four ways to make a weight. LEVELS: 1-bit and 2-bit types have at most four values per scale group, which are rounded once
and picked with a byte permute. LINEAR: scale times code plus offset. TABLE: both values of a pair of 4-bit codes, times the scale.
GRID: four magnitudes per grid index. All weights are the reference decoder's, bit for bit."""

import ctypes
import os
import threading
from collections import namedtuple

import torch

from unsloth_zoo.temporary_patches import moe_grouped_sm75 as _runtime

from .formats import GGML_BLOCK, GGML_TYPE_NAMES, GGMLType as T, TABLE_OFFSETS, table_values

__all__ = ["CUDA_EXPERTS_STATS", "MXFP4_SPLIT", "NVFP4_SPLIT", "cuda_experts_mm", "cuda_experts_take"]

CUDA_EXPERTS_STATS = {"calls": 0, "refused": 0}
LEVELS, LINEAR, TABLE, GRID = range(4)
MXFP4_SPLIT, NVFP4_SPLIT = 139, 140   # as safetensors files keep them: codes here, scales in a tensor of their own
_Kind = namedtuple("_Kind", "family bytes values raw held grid entries")


def _kinds():
    def kind(t, family, raw = 0, held = 0, grid = None, entries = 0):
        values, size = GGML_BLOCK[t]
        return _Kind(family, size, values, raw, held, grid, entries)

    return {
        # raw: words read per 32 values; held: 32-bit words of a block that stays in registers
        T.IQ1_S: kind(T.IQ1_S, LEVELS, 4, 12, "iq1s", 2048 * 8), T.IQ1_M: kind(T.IQ1_M, LEVELS, 5, 14, "iq1s", 2048 * 8),
        T.IQ2_XXS: kind(T.IQ2_XXS, LEVELS, 5, 16, "iq2xxs", 256 * 8), T.IQ2_XS: kind(T.IQ2_XS, LEVELS, 6, 18, "iq2xs", 512 * 8),
        T.IQ2_S: kind(T.IQ2_S, LEVELS, 7, 20, "iq2s", 1024 * 8), T.Q2_0: kind(T.Q2_0, LEVELS, 5), T.Q2_K: kind(T.Q2_K, LEVELS, 11),
        **{t: kind(t, LINEAR) for t in (T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K, T.Q4_0, T.Q4_1, T.Q5_0, T.Q5_1, T.Q8_0)},
        **{t: kind(t, TABLE, 0, 0, "iq4nl", 16) for t in (T.IQ4_NL, T.IQ4_XS)}, **{t: kind(t, TABLE, 0, 0, "fp4", 16) for t in (T.MXFP4, T.NVFP4)},
        T.IQ3_XXS: kind(T.IQ3_XXS, GRID, 0, 0, "iq3xxs", 256 * 4), T.IQ3_S: kind(T.IQ3_S, GRID, 0, 0, "iq3s", 512 * 4),
        MXFP4_SPLIT: _Kind(TABLE, 16, 32, 0, 0, "fp4", 16), NVFP4_SPLIT: _Kind(TABLE, 8, 16, 0, 0, "fp4", 16),
    }


_KINDS = _kinds()
# Rows of x per expert up to which it was timed and never slower. The kernel decodes an expert again for every 64 rows.
_UP_TO_ROWS, _MOST_ROWS = 256, {(MXFP4_SPLIT, False): 512, (T.Q2_K, True): 128}
# (type, x @ W^T): rows of x per expert from which it was faster than the Triton kernels in every cell. Those not named: always.
_NEVER = 1 << 30
_FROM_ROWS = {
    (MXFP4_SPLIT, True): _NEVER, (NVFP4_SPLIT, True): _NEVER,
    (T.IQ1_S, False): 32, (T.IQ1_M, False): 1, (T.Q2_K, True): 32,
    (T.Q4_K, True): 96, (T.Q4_K, False): 24, (T.Q5_K, True): 24, (T.Q5_K, False): 24, (T.Q8_0, True): 24,
}
_FROM_ROWS_RTX50 = {(T.IQ2_S, False): 8, (T.IQ1_M, False): 8, (T.Q5_K, True): 48, (T.Q8_0, True): 48}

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

_LEVELS = r"""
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
DEV void fetch(raw& f, const u8* row, int col) {
    const u16* b = (const u16*)(row + (col / QK) * BS);
    const int g = (col % QK) / 32;
    const u16* q = b + (TYPE == IQ2_S || TYPE == IQ1_S || TYPE == IQ1_M ? 2 : 4) * g;
#if TYPE == IQ2_XXS
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = q[3]; f.r[4] = q[4];
#elif TYPE == IQ2_XS
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = q[3]; f.r[4] = q[4]; f.r[5] = ((const u8*)b + g)[66];
#elif TYPE == IQ2_S
    const u8* p = (const u8*)b + g;
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = q[17]; f.r[4] = q[18]; f.r[5] = p[66]; f.r[6] = p[74];
#elif TYPE == IQ1_S
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = (b + g)[17];
#elif TYPE == IQ1_M
    f.r[0] = q[0]; f.r[1] = q[1]; f.r[2] = (b + g)[16];
    f.r[3] = b[24 + g / 2] >> (6 * (g & 1));
    f.r[4] = (b[24] >> 12) | ((b[25] >> 8) & 0xf0) | ((b[26] >> 4) & 0xf00) | (b[27] & 0xf000);
#elif TYPE == Q2_0
    f.r[0] = b[0]; f.r[1] = q[1]; f.r[2] = q[2]; f.r[3] = q[3]; f.r[4] = q[4];
#elif TYPE == Q2_K
    const u32* p = (const u32*)(b + 8 + 16 * (g / 4));
    #pragma unroll
    for (int i = 0; i < 8; i++) f.r[i] = (p[i] >> (2 * (g & 3))) & 0x03030303u;
    f.r[8] = b[g]; f.r[9] = b[40]; f.r[10] = b[41];
#endif
}
#if HOLD
// x @ W^T walks along the rows: a thread reads its block once and hands 32 values on per step. Words start behind the two
// scale bytes, where the fields of these types are aligned; the address itself may be 2 past a multiple of 4.
#define FIRST (TYPE == IQ2_XXS || TYPE == IQ2_XS || TYPE == IQ2_S || TYPE == IQ1_S ? 1 : 0)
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
#if TYPE == IQ1_M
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
#if TYPE == IQ2_XXS
    f.r[1] = s[0] & 0xffff; f.r[2] = s[0] >> 16; f.r[3] = s[1] & 0xffff; f.r[4] = s[1] >> 16;
    shift_down<0, 16, 2>(s);
#elif TYPE == IQ2_XS
    f.r[1] = s[0] & 0xffff; f.r[2] = s[0] >> 16; f.r[3] = s[1] & 0xffff; f.r[4] = s[1] >> 16; f.r[5] = s[16] & 255;
    shift_down<0, 16, 2>(s);
    s[16] = FUNNEL(s[16], s[17], 8); s[17] >>= 8;
#elif TYPE == IQ2_S
    f.r[1] = s[0] & 0xffff; f.r[2] = s[0] >> 16; f.r[3] = s[8] & 0xffff; f.r[4] = s[8] >> 16; f.r[5] = s[16] & 255; f.r[6] = s[18] & 255;
    shift_down<0, 8, 1>(s); shift_down<8, 16, 1>(s);
    s[16] = FUNNEL(s[16], s[17], 8); s[17] >>= 8; s[18] = FUNNEL(s[18], s[19], 8); s[19] >>= 8;
#elif TYPE == IQ1_S
    f.r[1] = s[0] & 0xffff; f.r[2] = s[0] >> 16; f.r[3] = s[8] & 0xffff;
    shift_down<0, 8, 1>(s);
    #pragma unroll
    for (int i = 8; i < 11; i++) s[i] = FUNNEL(s[i], s[i + 1], 16);
    s[11] >>= 16;
#elif TYPE == IQ1_M
    f.r[4] = h.d;
    f.r[0] = s[0] & 0xffff; f.r[1] = s[0] >> 16; f.r[2] = s[8] & 0xffff; f.r[3] = s[12] & 63;
    shift_down<0, 8, 1>(s);
    #pragma unroll
    for (int i = 8; i < 11; i++) s[i] = FUNNEL(s[i], s[i + 1], 16);
    s[11] >>= 16;
    s[12] = FUNNEL(s[12], s[13], 6); s[13] >>= 6;
#endif
}
#else
struct held { u32 none; };
#endif
template <bool ALL> DEV void next(raw& f, held& h, const u8* row, int col, const u8*, const float*) {
#if HOLD
    if (!ALL) {
        if (!(col & 255)) read_block(h, (const u16*)(row + (col / QK) * BS));
        take(f, h);
        return;
    }
#endif
    fetch(f, row, col);
}
DEV void unpack(u32* w, const raw& f, const u64* grid, const u32*) {
#if TYPE == IQ2_XXS
    const u32 aux = f.r[3] | (f.r[4] << 16);
    const levels v = iq2_levels(HALF(f.r[0]) * (0.5f + (float)(aux >> 28)) * 0.25f);
    eight(w, v, grid[f.r[1] & 255], parity7(aux & 127));
    eight(w + 4, v, grid[f.r[1] >> 8], parity7((aux >> 7) & 127));
    eight(w + 8, v, grid[f.r[2] & 255], parity7((aux >> 14) & 127));
    eight(w + 12, v, grid[f.r[2] >> 8], parity7((aux >> 21) & 127));
#elif TYPE == IQ2_XS
    const float d = HALF(f.r[0]);
    const levels v = iq2_levels(d * (0.5f + (float)(f.r[5] & 15)) * 0.25f), z = iq2_levels(d * (0.5f + (float)(f.r[5] >> 4)) * 0.25f);
    eight(w, v, grid[f.r[1] & 511], parity7(f.r[1] >> 9));
    eight(w + 4, v, grid[f.r[2] & 511], parity7(f.r[2] >> 9));
    eight(w + 8, z, grid[f.r[3] & 511], parity7(f.r[3] >> 9));
    eight(w + 12, z, grid[f.r[4] & 511], parity7(f.r[4] >> 9));
#elif TYPE == IQ2_S
    const float d = HALF(f.r[0]);
    const levels v = iq2_levels(d * (0.5f + (float)(f.r[6] & 15)) * 0.25f), z = iq2_levels(d * (0.5f + (float)(f.r[6] >> 4)) * 0.25f);
    const u32 h = f.r[5];
    eight(w, v, grid[(f.r[1] & 255) | ((h & 3) << 8)], f.r[3] & 255);
    eight(w + 4, v, grid[(f.r[1] >> 8) | ((h & 12) << 6)], f.r[3] >> 8);
    eight(w + 8, z, grid[(f.r[2] & 255) | ((h & 48) << 4)], f.r[4] & 255);
    eight(w + 12, z, grid[(f.r[2] >> 8) | ((h & 192) << 2)], f.r[4] >> 8);
#elif TYPE == IQ1_S
    const u32 h = f.r[3];
    const levels v = iq1_levels(HALF(f.r[0]) * (float)(2 * ((h >> 12) & 7) + 1), (h & 0x8000) ? -0.125f : 0.125f);
    eight(w, v, grid[(f.r[1] & 255) | ((h & 7) << 8)]);
    eight(w + 4, v, grid[(f.r[1] >> 8) | ((h & 0x38) << 5)]);
    eight(w + 8, v, grid[(f.r[2] & 255) | ((h & 0x1c0) << 2)]);
    eight(w + 12, v, grid[(f.r[2] >> 8) | ((h & 0xe00) >> 1)]);
#elif TYPE == IQ1_M
    const float d = HALF(f.r[4]);
    const float d0 = d * (float)(2 * (f.r[3] & 7) + 1), d1 = d * (float)(2 * ((f.r[3] >> 3) & 7) + 1);
    const u32 h = f.r[2];
    eight(w, iq1_levels(d0, (h & 8) ? -0.125f : 0.125f), grid[(f.r[0] & 255) | ((h & 7) << 8)]);
    eight(w + 4, iq1_levels(d0, (h & 0x80) ? -0.125f : 0.125f), grid[(f.r[0] >> 8) | ((h & 0x70) << 4)]);
    eight(w + 8, iq1_levels(d1, (h & 0x800) ? -0.125f : 0.125f), grid[(f.r[1] & 255) | (h & 0x700)]);
    eight(w + 12, iq1_levels(d1, (h & 0x8000) ? -0.125f : 0.125f), grid[(f.r[1] >> 8) | ((h & 0x7000) >> 4)]);
#elif TYPE == Q2_0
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
#elif TYPE == Q2_K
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

_WIDE = r"""
#define MAD(a, b, c) __fmaf_rn(a, b, c)
#define BITS(v) __uint_as_float(v)
#define DIV(a, b) __fdiv_rn(a, b)
#define LOW(v) WIDE((v) & 0xffff)
#if BF16
#define HIGH(v) BITS((v) & 0xffff0000u)
DEV u32 PACK2(float a, float b) { u32 v; asm("{ .reg .b16 l, h; cvt.rn.bf16.f32 l, %1; cvt.rn.bf16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(v) : "f"(a), "f"(b)); return v; }
#else
#define HIGH(v) WIDE((v) >> 16)
DEV u32 PACK2(float a, float b) { return F2H(a) | (F2H(b) << 16); }
#endif
#define COPY(d, s, n) _Pragma("unroll") for (int i_ = 0; i_ < (n); i_++) (d)[i_] = (s)[i_]
#define SHIFT(d, n, by) _Pragma("unroll") for (int i_ = 0; i_ + (by) < (n); i_++) (d)[i_] = (d)[i_ + (by)]
DEV u32 parity7(u32 s) { return s | ((POPC(s) & 1) << 7); }

// 32 bits from any address: the words around it, shifted together. No word is read that holds no byte asked for.
template <int N> DEV void words(u32* d, const u8* p) {
#if BS % 4 == 0
    #pragma unroll
    for (int i = 0; i < N; i++) d[i] = ((const u32*)p)[i];
#else
    const u32 off = (u32)((u64)p & 3), by = 8 * off;
    const u32* q = (const u32*)(p - off);
    u32 a = q[0];
    #pragma unroll
    for (int i = 0; i < N; i++) { const u32 b = i + 1 < N || off ? q[i + 1] : 0; d[i] = FUNNEL(a, b, by); a = b; }
#endif
}
#define NIBBLES(v, by) (((v) >> (by)) & 0x0f0f0f0fu)
// What one step needs of a block. ALL: read it all (x @ W: every step is another row); else what is new since the last step.
struct held {
#if TYPE == Q4_K
    u32 c[8], h[4];
#elif TYPE == Q5_K
    u32 c[8], h[4], t[8];
#elif TYPE == Q6_K
    u32 c[16], t[8], h[4], d;
#elif TYPE == Q3_K
    u32 c[8], t[8], h[4];
#elif TYPE == IQ4_XS
    u32 h[2];
#elif TYPE == IQ3_XXS
    u32 i[16], a[8], d;
#elif TYPE == IQ3_S
    u32 i[16], a[8], t[2], h, d;
#else
    u32 none;
#endif
};
struct raw {
#if FAMILY == LINEAR
    u32 q[8], h[4];   // 32 codes, one per byte
#elif SPLIT
    u32 q[4], h[1]; float g;
#elif FAMILY == TABLE
    u32 q[8], h[2];
#else
    u32 i[2], a, d, t;
#endif
};
// side: this row's own scales, one byte per 32 (MXFP4) or 16 (NVFP4) weights; global: this row's NVFP4 factor.
template <bool ALL> DEV void next(raw& f, held& h, const u8* row, int col, const u8* side, const float* global) {
    const u8* b = row + (col / QK) * BS;
    const int g = (col % QK) / 32;
    (void)g;
#if SPLIT
    words<4>(f.q, row + col / 2);
    f.h[0] = TYPE == MXFP4_SPLIT ? side[col / 32] : ((const u16*)side)[col / 32];
#if TYPE == NVFP4_SPLIT
    f.g = *global;
#endif
#elif TYPE == Q4_0 || TYPE == Q4_1 || TYPE == Q5_0 || TYPE == Q5_1 || TYPE == IQ4_NL || TYPE == MXFP4
    u32 c[4];
    words<4>(c, b + BS - 16);
    #pragma unroll
    for (int i = 0; i < 4; i++) { f.q[i] = NIBBLES(c[i], 0); f.q[i + 4] = NIBBLES(c[i], 4); }
#if TYPE == MXFP4
    f.h[0] = b[0];
#else
    f.h[0] = *(const u16*)b;
#if TYPE == Q4_1 || TYPE == Q5_1
    f.h[1] = *(const u16*)(b + 2);
#endif
#if TYPE == Q5_0 || TYPE == Q5_1
    f.h[2] = ((const u16*)(b + BS - 20))[0] | ((u32)((const u16*)(b + BS - 20))[1] << 16);
#endif
#endif
#elif TYPE == Q8_0
    words<8>(f.q, b + 2);
    f.h[0] = *(const u16*)b;
#elif TYPE == NVFP4
    u32 c[4];
    words<4>(c, b + 4 + 16 * g);
    f.q[0] = NIBBLES(c[0], 0); f.q[1] = NIBBLES(c[1], 0); f.q[2] = NIBBLES(c[0], 4); f.q[3] = NIBBLES(c[1], 4);
    f.q[4] = NIBBLES(c[2], 0); f.q[5] = NIBBLES(c[3], 0); f.q[6] = NIBBLES(c[2], 4); f.q[7] = NIBBLES(c[3], 4);
    f.h[0] = ((const u16*)b)[g];
#elif TYPE == Q4_K || TYPE == Q5_K
    if (ALL || g == 0) {
        words<4>(h.h, b);
#if TYPE == Q5_K
        words<8>(h.t, b + 16);
#endif
    }
    if (ALL || !(g & 1)) words<8>(h.c, b + BS - 128 + 32 * (g >> 1));
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        f.q[i] = NIBBLES(h.c[i], 4 * (g & 1));
#if TYPE == Q5_K
        f.q[i] |= ((h.t[i] >> g) & 0x01010101u) << 4;
#endif
    }
    // the four 6-bit numbers of this group's scale and offset
    const int by = 8 * (g & 3);
    const u32 s = (h.h[1] >> by) & 255, m = (h.h[2] >> by) & 255, e = (h.h[3] >> by) & 255;
    f.h[0] = h.h[0];
    f.h[1] = g < 4 ? s & 63 : (e & 15) | ((s >> 2) & 48);
    f.h[2] = g < 4 ? m & 63 : (e >> 4) | ((m >> 2) & 48);
#elif TYPE == Q6_K
    if (ALL) {
        words<8>(h.c, b + 64 * (g >> 2) + 32 * (g & 1));
        #pragma unroll
        for (int i = 0; i < 8; i++) f.q[i] = NIBBLES(h.c[i], 4 * ((g >> 1) & 1));
    } else {
        if (!(g & 3)) words<16>(h.c, b + 16 * g);
        #pragma unroll
        for (int i = 0; i < 8; i++) f.q[i] = NIBBLES(g & 1 ? h.c[i + 8] : h.c[i], 4 * ((g >> 1) & 1));
    }
    if (ALL || !(g & 3)) words<8>(h.t, b + 128 + 32 * (g >> 2));
    #pragma unroll
    for (int i = 0; i < 8; i++) f.q[i] |= ((h.t[i] >> (2 * (g & 3))) & 0x03030303u) << 4;
    f.h[0] = *(const u16*)(b + 208);
    f.h[1] = ((const u16*)(b + 192))[g];
#elif TYPE == Q3_K
    if (ALL || g == 0) words<8>(h.t, b);
    if (ALL || !(g & 3)) words<8>(h.c, b + 32 + 8 * (g & 4));
    if (ALL || g == 0) { words<3>(h.h, b + 96); h.h[3] = *(const u16*)(b + 108); }
    #pragma unroll
    for (int i = 0; i < 8; i++) f.q[i] = ((h.c[i] >> (2 * (g & 3))) & 0x03030303u) | (((h.t[i] >> g) & 0x01010101u) << 2);
    f.h[0] = h.h[3];
    f.h[1] = (((g & 2) ? h.h[1] : h.h[0]) >> (16 * (g & 1) + 4 * (g >> 2))) & 0x0f0fu;   // low 4 bits of both scales
    f.h[2] = (h.h[2] >> (16 * (g & 1) + 2 * (g >> 1))) & 0x0303u;                            // high 2 bits
#elif TYPE == IQ4_XS
    if (ALL || g == 0) words<2>(h.h, b);
    u32 c[4];
    words<4>(c, b + 8 + 16 * g);
    #pragma unroll
    for (int i = 0; i < 4; i++) { f.q[i] = NIBBLES(c[i], 0); f.q[i + 4] = NIBBLES(c[i], 4); }
    f.h[0] = h.h[0];
    f.h[1] = ((h.h[1] >> (4 * g)) & 15) | (((h.h[0] >> (16 + 2 * g)) & 3) << 4);
#elif TYPE == IQ3_XXS
    if (ALL) { words<2>(f.i, b + 2 + 8 * g); words<1>(&f.a, b + 66 + 4 * g); f.d = *(const u16*)b; }
    else {
        if (g == 0) { u32 v[24]; words<24>(v, b + 2); COPY(h.i, v, 16); COPY(h.a, v + 16, 8); h.d = *(const u16*)b; }
        f.i[0] = h.i[0]; f.i[1] = h.i[1]; f.a = h.a[0]; f.d = h.d;
        SHIFT(h.i, 16, 2); SHIFT(h.a, 8, 1);
    }
#elif TYPE == IQ3_S
    if (ALL) { words<2>(f.i, b + 2 + 8 * g); words<1>(&f.a, b + 74 + 4 * g); f.t = b[66 + g]; f.d = *(const u16*)b | ((u32)((b[106 + (g >> 1)] >> (4 * (g & 1))) & 15) << 16); }
    else {
        if (g == 0) { u32 v[27]; words<27>(v, b + 2); COPY(h.i, v, 16); COPY(h.t, v + 16, 2); COPY(h.a, v + 18, 8); h.h = v[26]; h.d = *(const u16*)b; }
        f.i[0] = h.i[0]; f.i[1] = h.i[1]; f.a = h.a[0]; f.t = h.t[0] & 255; f.d = h.d | ((h.h & 15) << 16);
        SHIFT(h.i, 16, 2); SHIFT(h.a, 8, 1); h.t[0] = FUNNEL(h.t[0], h.t[1], 8); h.t[1] >>= 8; h.h >>= 4;
    }
#endif
}
DEV void unpack(u32* w, const raw& f, const u64* grid, const u32* pairs) {
#if FAMILY == LINEAR
    // w = s q + c with one rounding: the product alone is exact, so these are the reference's bits.
    float s[2], c[2];
#if TYPE == Q4_0
    s[0] = s[1] = HALF(f.h[0]); c[0] = c[1] = -8.0f * s[0];
#elif TYPE == Q4_1 || TYPE == Q5_1
    s[0] = s[1] = HALF(f.h[0]); c[0] = c[1] = HALF(f.h[1]);
#elif TYPE == Q5_0
    s[0] = s[1] = HALF(f.h[0]); c[0] = c[1] = -16.0f * s[0];
#elif TYPE == Q8_0
    s[0] = s[1] = HALF(f.h[0]); c[0] = c[1] = -128.0f * s[0];
#elif TYPE == Q4_K || TYPE == Q5_K
    s[0] = s[1] = HALF(f.h[0]) * (float)f.h[1]; c[0] = c[1] = -(HALF(f.h[0] >> 16) * (float)f.h[2]);
#elif TYPE == Q6_K
    const float d = HALF(f.h[0]);
    s[0] = d * (float)(int)(signed char)f.h[1]; s[1] = d * (float)(int)(signed char)(f.h[1] >> 8); c[0] = -32.0f * s[0]; c[1] = -32.0f * s[1];
#elif TYPE == Q3_K
    const float d = HALF(f.h[0]);
    const u32 k = f.h[1] | (f.h[2] << 4);
    s[0] = d * (float)((int)(k & 63) - 32); s[1] = d * (float)((int)(k >> 8) - 32); c[0] = -4.0f * s[0]; c[1] = -4.0f * s[1];
#endif
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        u32 q = f.q[i];
#if TYPE == Q5_0 || TYPE == Q5_1
        q |= ((((f.h[2] >> (4 * i)) & 15) * 0x00204081u) & 0x01010101u) << 4;
#elif TYPE == Q8_0
        q ^= 0x80808080u;
#endif
        const float a = s[i >> 2], o = c[i >> 2];
        w[2 * i] = PACK2(MAD(a, (float)(q & 255), o), MAD(a, (float)((q >> 8) & 255), o));
        w[2 * i + 1] = PACK2(MAD(a, (float)((q >> 16) & 255), o), MAD(a, (float)(q >> 24), o));
    }
#elif FAMILY == TABLE
    float s[2];
#if TYPE == IQ4_NL
    s[0] = s[1] = HALF(f.h[0]);
#elif TYPE == IQ4_XS
    s[0] = s[1] = HALF(f.h[0]) * (float)((int)f.h[1] - 32);
#elif TYPE == MXFP4 || TYPE == MXFP4_SPLIT
    s[0] = s[1] = BITS(f.h[0] < 2 ? 0x00200000u << f.h[0] : (f.h[0] - 1) << 23);
#elif TYPE == NVFP4
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const u32 x = (f.h[0] >> (8 * i)) & 255, e = (x >> 3) & 15, m = x & 7;
        const float v = e == 0 ? (float)m * 0.0009765625f : BITS(((e + 119) << 23) | (m << 20));
        s[i] = x == 0 || x == 0x7f ? 0.0f : v;
    }
#elif TYPE == NVFP4_SPLIT
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const u32 x = (f.h[0] >> (8 * i)) & 255, e = (x >> 3) & 15, m = x & 7;
        const float v = e == 0 ? (float)m * 0.001953125f : BITS(((e + 120) << 23) | (m << 20));
        const float z = (x & 127) == 127 ? BITS(0x7fc00000u) : x & 128 ? -v : v;
#if MULTIPLY
        s[i] = z * f.g * 0.5f;
#else
        s[i] = DIV(z, f.g) * 0.5f;   // the table holds twice the value
#endif
    }
#endif
#if SPLIT
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float a = s[i >> 1];
        #pragma unroll
        for (int j = 0; j < 4; j++) { const u32 v = pairs[(f.q[i] >> (8 * j)) & 255]; w[4 * i + j] = PACK2(LOW(v) * a, HIGH(v) * a); }
    }
#else
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const u32 t = f.q[i] | (f.q[i] >> 4), v0 = pairs[t & 255], v1 = pairs[(t >> 16) & 255];   // two codes make one index
        const float a = s[i >> 2];
        w[2 * i] = PACK2(LOW(v0) * a, HIGH(v0) * a);
        w[2 * i + 1] = PACK2(LOW(v1) * a, HIGH(v1) * a);
    }
#endif
#else
    // Two grid rows of four magnitudes for every eight signs.
#if TYPE == IQ3_XXS
    const float a = HALF(f.d) * (0.5f + (float)(f.a >> 28)) * 0.5f;
#else
    const float a = HALF(f.d) * (float)(1 + 2 * (f.d >> 16));
#endif
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        const u32 at = f.i[e >> 1] >> (16 * (e & 1));
#if TYPE == IQ3_XXS
        const u64 lo = grid[at & 255], hi = grid[(at >> 8) & 255];
        const u32 signs = parity7((f.a >> (7 * e)) & 127);
#else
        const u32 t = f.t >> (2 * e);
        const u64 lo = grid[(at & 255) | ((t & 1) << 8)], hi = grid[((at >> 8) & 255) | ((t & 2) << 7)];
        const u32 signs = (f.a >> (8 * e)) & 255;
#endif
        const u32 v0 = (u32)lo ^ ((signs * 0x40008000u) & 0x80008000u), v1 = (u32)(lo >> 32) ^ ((signs * 0x10002000u) & 0x80008000u);
        const u32 v2 = (u32)hi ^ ((signs * 0x04000800u) & 0x80008000u), v3 = (u32)(hi >> 32) ^ ((signs * 0x01000200u) & 0x80008000u);
        w[4 * e] = PACK2(LOW(v0) * a, HIGH(v0) * a); w[4 * e + 1] = PACK2(LOW(v1) * a, HIGH(v1) * a);
        w[4 * e + 2] = PACK2(LOW(v2) * a, HIGH(v2) * a); w[4 * e + 3] = PACK2(LOW(v3) * a, HIGH(v3) * a);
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
DEV void fetch_b(raw* rb, held* hb, const u8* w, int stride, const u8* side, int side_stride, const float* global, int part_rows,
                 int n0, int outer, int k, int inner, int tid) {
    #pragma unroll
    for (int i = 0; i < B_PER; i++) {
        const int id = tid + i * NT;
        const int row = (TRANS_B ? n0 : k) + run_row(id), col = (TRANS_B ? k : n0) + 32 * run_col(id);
        if (id < B_RUNS && row < (TRANS_B ? outer : inner) && col < (TRANS_B ? inner : outer))
            next<!TRANS_B>(rb[i], hb[i], w + (long long)row * stride, col, side + (SPLIT ? (long long)row * side_stride : 0),
                           global + (TYPE == NVFP4_SPLIT ? row / part_rows : 0));
    }
}
DEV void put_b(u32 sb, const raw* rb, const u64* grid, const u32* pairs, int n0, int outer, int k, int inner, int tid) {
    #pragma unroll
    for (int i = 0; i < B_PER; i++) {
        const int id = tid + i * NT;
        const int row = (TRANS_B ? n0 : k) + run_row(id), col = (TRANS_B ? k : n0) + 32 * run_col(id);
        // What lies outside belongs to outputs that are never stored: inner is a multiple of 32.
        if (id >= B_RUNS || row >= (TRANS_B ? outer : inner) || col >= (TRANS_B ? inner : outer)) continue;
        u32 v[16];
        unpack(v, rb[i], grid, pairs);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            unit u;
            u.w[0] = v[4 * j]; u.w[1] = v[4 * j + 1]; u.w[2] = v[4 * j + 2]; u.w[3] = v[4 * j + 3];
            put_shared(sb + 16 * (TRANS_B ? swz<KU>(run_row(id), 4 * run_col(id) + j) : swz<NU>(run_row(id), 4 * run_col(id) + j)), u);
        }
    }
}

// x sorted by expert, ends[e] = the row after e's last. w_expert, w_stride in bytes. side, global, parts: scales that are not in the blocks.
extern "C" __global__ __launch_bounds__(NT) void packed_gemm(
    const u16* __restrict__ x, const u8* __restrict__ weight, u16* __restrict__ out, const int* __restrict__ ends, const u64* __restrict__ grid,
    const u16* __restrict__ add, int M, int E, int inner, int outer, int w_expert, int w_stride, int has_add,
    const u8* __restrict__ side, const float* __restrict__ global, int side_stride, int part_rows, int parts) {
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
    const u8* w = weight + (long long)e * w_expert;
    const u8* w_side = side + (SPLIT ? (long long)e * (TRANS_B ? outer : inner) * side_stride : 0);
    const float* w_global = global + (TYPE == NVFP4_SPLIT ? e * parts : 0);

    __shared__ __align__(16) unit S[IN_UNITS];
    #define SA(s) (base + 16 * ((s) * A_UNITS))
    #define SB(s) (base + 16 * (2 * A_UNITS + (s) * B_UNITS))
    const u32 base = saddr(S);
    float c[WM / 16][WN / 8][4];
    #pragma unroll
    for (int i = 0; i < WM / 16; i++)
        #pragma unroll
        for (int j = 0; j < WN / 8; j++) { c[i][j][0] = 0; c[i][j][1] = 0; c[i][j][2] = 0; c[i][j][3] = 0; }

#if FAMILY == TABLE
    __shared__ u64 table[128];
    for (int i = tid; i < 128; i += NT) table[i] = grid[i];
    __syncthreads();
    const u32* pairs = (const u32*)table;
#else
    const u32* pairs = 0;
#endif
    raw rb[B_PER];
    held hb[B_PER];
#define FETCH(k) fetch_b(rb, hb, w, w_stride, w_side, side_stride, w_global, part_rows, n0, outer, k, inner, tid)
    start_a(base, xa, nrows, 0, inner, tid);
    FETCH(0);
    put_b(SB(0), rb, grid, pairs, n0, outer, 0, inner, tid);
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
            FETCH(k + BK);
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
            put_b(SB(cur ^ 1), rb, grid, pairs, n0, outer, k + BK, inner, tid);
            copy_wait();
            cur ^= 1;
        }
        __syncthreads();
    }
    // Shared memory gathers the outputs, so every store to the card is a full 16-byte unit.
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
                    ((u32*)S)[(row - top) * (BN / 2) + col / 2] = STORE(p) | (STORE(q) << 16);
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

# Rows of x, outputs and inner values per step, warps along the rows and along the outputs: one tile for all types and cards.
_TILE = (64, 128, 32, 2, 2)
# Desktop GeForce cards on which the kernel was timed against the others.
_ARCHS = frozenset(((8, 6), (12, 0)))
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
    """(torch can build it, a card on which it was timed, its architecture for the compiler)"""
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


def cuda_experts_take(x, packed, kind, shape, trans_b):
    """Whether this product goes to the kernel: type, card, and the alignment that its loads need."""
    if kind not in _KINDS or x.device.type != "cuda" or x.dtype not in (torch.bfloat16, torch.float16):
        return False
    mode = _setting()
    if mode in ("0", "false", "no", "off"):
        return False
    index = x.device.index or 0
    built, timed, capability = _card_ok(index)
    if not built or capability is None or not (timed or mode == "force"):
        return False
    E, N, K = shape
    if not packed.is_contiguous() and (packed.dim() != 3 or packed.stride(2) != 1 or packed.stride(0) % 4 or packed.stride(1) % 4):
        return False
    if mode != "force" and not _from_rows(kind, trans_b, capability == "120") * E <= x.shape[0] <= _MOST_ROWS.get((kind, trans_b), _UP_TO_ROWS) * E:
        return False
    return (
        (index, kind, trans_b) not in _FAILED and E > 0 and x.shape[0] > 0 and N % 32 == 0 and K % max(32, _KINDS[kind].values) == 0
        and x.data_ptr() % 16 == 0 and packed.data_ptr() % 4 == 0
    )


def _table(kind, device, bf16):
    """64-bit words. LEVELS: per grid row four selectors of 16 bits, each for two neighbouring weights. TABLE: the two values of every
    pair of 4-bit codes. GRID: the four magnitudes of every grid row."""
    key = (device, kind, bf16)
    table = _GRIDS.get(key)
    if table is None:
        k, dtype = _KINDS[kind], torch.bfloat16 if bf16 else torch.float16
        table = torch.zeros(1, dtype = torch.int64, device = "cpu")
        if k.grid is not None:
            start = TABLE_OFFSETS[k.grid]
            flat = table_values()[start : start + k.entries]
            if k.family == LEVELS:
                level = {-1: 0, 0: 1, 1: 2} if k.grid == "iq1s" else {8: 0, 25: 1, 43: 2}
                flat = [level[v] for v in flat]
                words = [sum((2 * q | (2 * q + 1) << 4) << (8 * i) for i, q in enumerate(flat[r : r + 8])) for r in range(0, k.entries, 8)]
                table = torch.tensor(words, dtype = torch.int64, device = "cpu")
            else:
                table = torch.tensor(flat, dtype = dtype, device = "cpu")
                if k.family == TABLE:
                    code = torch.arange(256, device = "cpu")
                    table = torch.stack((table[code & 15], table[code >> 4]), 1).view(-1)
                table = table.view(torch.int64)
        table = _GRIDS[key] = table.to(device)
    return table


def _source(kind, trans_b, bf16, multiply = False):
    k = _KINDS[kind]
    split = kind in (MXFP4_SPLIT, NVFP4_SPLIT)
    names = dict(LEVELS = LEVELS, LINEAR = LINEAR, TABLE = TABLE, GRID = GRID, MXFP4_SPLIT = MXFP4_SPLIT, NVFP4_SPLIT = NVFP4_SPLIT)
    names.update((GGML_TYPE_NAMES[t], t) for t in _KINDS if t in GGML_TYPE_NAMES)
    names.update(zip(("BM", "BN", "BK", "WARPS_M", "WARPS_N"), _TILE))
    names.update(
        TRANS_B = trans_b, BF16 = bf16, TYPE = kind, FAMILY = k.family, SPLIT = split, MULTIPLY = multiply, BS = k.bytes, QK = k.values,
        RAW = k.raw, HOLD = k.held if trans_b else 0,
    )
    return "".join(f"#define {n} {int(v)}\n" for n, v in names.items()) + _COMMON + (_LEVELS if k.family == LEVELS else _WIDE) + _GEMM


def _launch(x, packed, kind, shape, ends, trans_b, addend, out, scales = None):
    E, N, K = shape
    M, inner = x.shape
    outer = out.shape[1]
    stride = K // _KINDS[kind].values * _KINDS[kind].bytes
    # Half of a stack whose gate and up rows have two types: longer steps between its rows and its experts.
    expert, stride = (N * stride, stride) if packed.is_contiguous() else (packed.stride(0), packed.stride(1))
    bf16 = x.dtype == torch.bfloat16
    side, factor, multiply = scales or (None, None, False)
    parts = 1 if factor is None else factor.shape[1]
    return _run(
        x.device.index or 0, ("packed_experts", kind, trans_b, bf16, multiply), lambda: _source(kind, trans_b, bf16, multiply),
        (M // _TILE[0] + E) * -(-outer // _TILE[1]), 32 * _TILE[3] * _TILE[4],
        [x, packed, out, ends, _table(kind, x.device, bf16), x if addend is None else addend, M, E, inner, outer, expert, stride, int(addend is not None),
         x if side is None else side, x if factor is None else factor, 0 if side is None else side.shape[-1], N // parts, parts],
    )


def _sample(kind, E, N, K, dtype):
    """(packed experts, their scales or None, the reference's weights) with random codes."""
    from .testing import random_packed

    if kind not in (MXFP4_SPLIT, NVFP4_SPLIT):
        from .reference import dequantize_reference

        p = random_packed(kind, E * N, K, seed = 3407, special = False).contiguous()
        return p.view(-1), None, dequantize_reference(p.view(-1), kind, (E, N, K), dtype)
    g = torch.Generator("cpu").manual_seed(3407)
    p = torch.randint(256, (E, N, K // 2), generator = g, dtype = torch.uint8, device = "cpu")
    if kind == MXFP4_SPLIT:
        from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch

        side = torch.randint(118, 124, (E, N, K // 32), generator = g, dtype = torch.uint8, device = "cpu")
        return p, (side, None, False), mxfp4_dequantize_torch(p.view(E, N, K // 32, 16), side, dtype).reshape(E, N, K)
    from unsloth_zoo.packed_experts import nvfp4_experts_dequantize_torch

    side = torch.randint(40, 90, (E, N, K // 16), generator = g, dtype = torch.uint8, device = "cpu")
    factor = torch.tensor([[3.7, 5.1]], device = "cpu").repeat(E, 1)
    return p, (side, factor, False), nvfp4_experts_dequantize_torch(p, side.view(torch.float8_e4m3fn), factor, dtype)


def _check(device, kind, trans_b, dtype):
    """One small product with an empty expert, a full and a partial tile, against the reference decoder on the CPU."""
    E, N, K, counts = 3, 160, 512, (5, 0, 70)
    p, scales, w = _sample(kind, E, N, K, dtype)
    w = w.float()
    if trans_b:
        w = w.transpose(1, 2)
    g = torch.Generator("cpu").manual_seed(3407)
    x = torch.randn(sum(counts), w.shape[1], device = "cpu", generator = g).to(dtype)
    want = torch.cat((x[:5].float() @ w[0], x[5:].float() @ w[2]))
    add = (torch.randn(want.shape, device = "cpu", generator = g) * 0.1 * want.abs().max()).to(dtype)
    want += add.float()
    out = torch.empty_like(want, device = device, dtype = dtype)
    ends = torch.tensor(counts, device = device).cumsum(0).to(torch.int32)
    if scales is not None:
        scales = tuple(s.to(device) if isinstance(s, torch.Tensor) else s for s in scales)
    if not _launch(x.to(device), p.to(device), kind, (E, N, K), ends, trans_b, add.to(device), out, scales):
        return None
    return bool((out.cpu().float() - want).abs().max() <= (0.004 if dtype == torch.bfloat16 else 0.002) * want.abs().max())


def cuda_experts_mm(x, packed, kind, shape, counts, trans_b, addend, out, scales = None):
    """out = x @ W[e]^T (trans_b) or x @ W[e], plus addend, rounded once; rows of x sorted by expert. False: not run.
    scales, for the two layouts that keep them apart: (uint8 [E, N, groups], NVFP4's float32 [E, parts] or None, whether that multiplies)."""
    key = (x.device.index, kind, trans_b)
    check = (*key, x.dtype)
    if check not in _CHECKED:
        with torch.no_grad():
            right = None if _runtime._capturing(x.device) else _check(x.device, kind, trans_b, x.dtype)
        if right is None:   # inside a CUDA graph capture no kernel can be loaded
            CUDA_EXPERTS_STATS["refused"] += 1
            return False
        if not right:
            _FAILED.add(key)
            raise RuntimeError("the packed expert kernel failed its self-check")
        _CHECKED.add(check)
    ends = counts.cumsum(0, dtype = torch.int32)
    if not _launch(x, packed, kind, shape, ends, trans_b, addend, out, scales):
        CUDA_EXPERTS_STATS["refused"] += 1
        return False
    CUDA_EXPERTS_STATS["calls"] += 1
    return True
