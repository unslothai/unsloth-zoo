# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Grouped GEMM that decodes MXFP4 per tile; packed stack is blocks (E, R, G, 16) + scales (E, R, G)."""

import os

import torch
from unsloth_zoo.fake_tensors import dispatch_modes_active
from unsloth_zoo.rocm_build import is_rocm_torch
from unsloth_zoo.rocm_expert_tiles import KERNEL_MAX_ROWS, rocm_expert_tile, rocm_tiles_on
from .triton_specialize import jit_any_alignment as _jit_any_alignment
from unsloth_zoo.out_of_memory import out_of_memory_errors

__all__ = [
    "mxfp4_grouped_mm",
    "mxfp4_grouped_mm_available",
    "Mxfp4GroupedMM",
    "mxfp4_expert_grouped_mm",
    "mxfp4_grouped_matmul",
    "mxfp4_gemm_available",
    "mxfp4_grouped_gemv_available",
    "mxfp4_matmul",
]

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _decode_mxfp4_tile(packed, scale, ROWS: tl.constexpr, COLS: tl.constexpr):  # tile rows / decoded cols per row
        """e2m1 bits into bf16 give value * 2^-126 (0.5 on the subnormal 2^-127); 2^(scale - 1) restores it exactly."""
        x0 = ((packed & 0x07) << 6) | ((packed & 0x08) << 12)
        x1 = ((packed & 0x70) << 2) | ((packed & 0x80) << 8)
        lo = x0.to(tl.uint16).to(tl.bfloat16, bitcast = True)
        hi = x1.to(tl.uint16).to(tl.bfloat16, bitcast = True)
        vals = tl.reshape(tl.join(lo, hi), (ROWS, COLS // 32, 32))
        # 2^(scale - 1) as bf16 bits (always normal); above scale 128 it overflows, so split off a 2^127.
        big = scale > 128
        f1 = tl.where(big, scale - 1, scale + 126) << 7
        f1 = f1.to(tl.uint16).to(tl.bfloat16, bitcast = True)
        vals = vals * f1[:, :, None]
        vals = vals * tl.where(big, 1.7014118346046923e38, 1.0).to(tl.bfloat16)[:, :, None]
        return tl.reshape(vals, (ROWS, COLS))

    @triton.jit
    def _decode_mxfp4_tile_asm(packed, scale):
        R: tl.constexpr = packed.shape[0]
        CB: tl.constexpr = packed.shape[1]
        CG: tl.constexpr = scale.shape[1]
        sc = tl.reshape(tl.broadcast_to(scale[:, :, None], (R, CG, 16)), (R, CB))
        lo, hi = tl.inline_asm_elementwise(
            asm = """
            {
            .reg .b32 t, u, s, f, g, z;
            and.b32 s, $5, 0xFF;
            min.u32 f, s, 128;
            add.u32 f, f, 126;
            shl.b32 f, f, 7;
            prmt.b32 f, f, 0, 0x1010;
            max.u32 g, s, 128;
            sub.u32 g, g, 1;
            shl.b32 g, g, 7;
            prmt.b32 g, g, 0, 0x1010;
            mov.b32 z, 0x80008000;
            prmt.b32 t, $4, 0, 0x4140;
            and.b32 u, t, 0x00070007;
            shl.b32 u, u, 6;
            and.b32 $0, t, 0x00080008;
            shl.b32 $0, $0, 12;
            or.b32 $0, $0, u;
            fma.rn.bf16x2 $0, $0, f, z;
            fma.rn.bf16x2 $0, $0, g, z;
            and.b32 u, t, 0x00700070;
            shl.b32 u, u, 2;
            and.b32 $2, t, 0x00800080;
            shl.b32 $2, $2, 8;
            or.b32 $2, $2, u;
            fma.rn.bf16x2 $2, $2, f, z;
            fma.rn.bf16x2 $2, $2, g, z;
            prmt.b32 t, $4, 0, 0x4342;
            and.b32 u, t, 0x00070007;
            shl.b32 u, u, 6;
            and.b32 $1, t, 0x00080008;
            shl.b32 $1, $1, 12;
            or.b32 $1, $1, u;
            fma.rn.bf16x2 $1, $1, f, z;
            fma.rn.bf16x2 $1, $1, g, z;
            and.b32 u, t, 0x00700070;
            shl.b32 u, u, 2;
            and.b32 $3, t, 0x00800080;
            shl.b32 $3, $3, 8;
            or.b32 $3, $3, u;
            fma.rn.bf16x2 $3, $3, f, z;
            fma.rn.bf16x2 $3, $3, g, z;
            }
            """,
            constraints = "=r,=r,=r,=r,r,r",
            args = [packed, sc], dtype = (tl.bfloat16, tl.bfloat16), is_pure = True, pack = 4,
        )
        return tl.reshape(tl.join(lo, hi), (R, CB * 2))

    @triton.jit
    def _decode_mxfp4_tile_cvt(packed, scale):
        """Scale 255 is NaN to the cvt but value * 2^128 in the reference, so it decodes at 254 and is doubled."""
        R: tl.constexpr = packed.shape[0]
        CB: tl.constexpr = packed.shape[1]
        CG: tl.constexpr = scale.shape[1]
        sc = tl.reshape(tl.broadcast_to(scale[:, :, None], (R, CG, 16)), (R, CB))
        lo, hi = tl.inline_asm_elementwise(
            asm = """
            {
            .reg .b32 s, t1, t2, t3, c0, c1, c2, c3, z, two;
            .reg .b16 s2, h0, h1, h2, h3;
            .reg .b8 q0, q1, q2, q3;
            .reg .pred p;
            and.b32 s, $5, 0xFF;
            setp.eq.u32 p, s, 255;
            min.u32 s, s, 254;
            prmt.b32 s, s, 0, 0x0000;
            cvt.u16.u32 s2, s;
            shr.b32 t1, $4, 8;
            shr.b32 t2, $4, 16;
            shr.b32 t3, $4, 24;
            cvt.u16.u32 h0, $4;
            cvt.u16.u32 h1, t1;
            cvt.u16.u32 h2, t2;
            cvt.u16.u32 h3, t3;
            cvt.u8.u16 q0, h0;
            cvt.u8.u16 q1, h1;
            cvt.u8.u16 q2, h2;
            cvt.u8.u16 q3, h3;
            cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c0, q0, s2;
            cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c1, q1, s2;
            cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c2, q2, s2;
            cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c3, q3, s2;
            prmt.b32 $0, c0, c1, 0x5410;
            prmt.b32 $2, c0, c1, 0x7632;
            prmt.b32 $1, c2, c3, 0x5410;
            prmt.b32 $3, c2, c3, 0x7632;
            mov.b32 z, 0x80008000;
            mov.b32 two, 0x40004000;
            @p fma.rn.bf16x2 $0, $0, two, z;
            @p fma.rn.bf16x2 $1, $1, two, z;
            @p fma.rn.bf16x2 $2, $2, two, z;
            @p fma.rn.bf16x2 $3, $3, two, z;
            }
            """,
            constraints = "=r,=r,=r,=r,r,r",
            args = [packed, sc], dtype = (tl.bfloat16, tl.bfloat16), is_pure = True, pack = 4,
        )
        return tl.reshape(tl.join(lo, hi), (R, CB * 2))

    @triton.jit
    def _decode_probe_kernel(blocks_ptr, scales_ptr, out_ptr, CVT: tl.constexpr):  # hw e2m1 convert vs inline asm
        r = tl.program_id(0) * 64 + tl.arange(0, 64)
        packed = tl.load(blocks_ptr + r[:, None] * 16 + tl.arange(0, 16)[None, :])
        scale = tl.load(scales_ptr + r[:, None] + tl.arange(0, 1)[None, :])
        if CVT:
            w = _decode_mxfp4_tile_cvt(packed, scale)
        else:
            w = _decode_mxfp4_tile_asm(packed, scale)
        tl.store(out_ptr + r[:, None] * 32 + tl.arange(0, 32)[None, :], w)

    @triton.jit
    def _mxfp4_scale_factors(scale):
        """e8m0 -> (2^(scale - 1) or 2^(scale - 128), 1 or 2^127) as bf16; their product restores value * 2^-126."""
        big = scale > 128
        f1 = (tl.where(big, scale - 1, scale + 126) << 7).to(tl.uint16).to(tl.bfloat16, bitcast = True)
        f2 = tl.where(big, 1.7014118346046923e38, 1.0).to(tl.bfloat16)
        return f1, f2

    @triton.jit
    def _decode_mxfp4_halves(packed, scale, ROWS: tl.constexpr, BYTES: tl.constexpr):  # tile rows / decoded values per nibble half
        """Low- and high-nibble bf16 tiles, not interleaved (caller pairs them with even / odd columns)."""
        lo = (((packed & 0x07) << 6) | ((packed & 0x08) << 12)).to(tl.uint16).to(tl.bfloat16, bitcast = True)
        hi = (((packed & 0x70) << 2) | ((packed & 0x80) << 8)).to(tl.uint16).to(tl.bfloat16, bitcast = True)
        f1, f2 = _mxfp4_scale_factors(scale)
        f1 = f1[:, :, None]
        f2 = f2[:, :, None]
        lo = tl.reshape(tl.reshape(lo, (ROWS, BYTES // 16, 16)) * f1 * f2, (ROWS, BYTES))
        hi = tl.reshape(tl.reshape(hi, (ROWS, BYTES // 16, 16)) * f1 * f2, (ROWS, BYTES))
        return lo, hi

    # M: rows per call; == 1 kept, no % 16 binary.
    @_jit_any_alignment("M")
    def _mxfp4_grouped_mm_kernel(
        x_ptr, blocks_ptr, scales_ptr, out_ptr, counts_ptr, bias_ptr, add_ptr,
        E, R, G, K, N, M,
        stride_xm, stride_om, stride_am,
        TRANS_B: tl.constexpr, E_POW2: tl.constexpr,  # weight is [E, N, K] / num experts pow2
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,  # tile M rows / N cols / K reduction
        SPLIT: tl.constexpr, GROUPED: tl.constexpr, HAS_BIAS: tl.constexpr, ASM: tl.constexpr,  # even/odd nibble split / routed rows / bias / decode mode 0-2
        HAS_ADD: tl.constexpr,  # add_ptr (out's shape) joins the product before it is rounded
        N_FIRST: tl.constexpr = False,  # grid is (columns, rows): x and W[e] stay in the L2 cache
    ):
        pid_m = tl.program_id(1 if N_FIRST else 0)
        pid_n = tl.program_id(0 if N_FIRST else 1)
        if GROUPED:
            e_offs = tl.arange(0, E_POW2)
            counts = tl.load(counts_ptr + e_offs, mask = e_offs < E, other = 0)
            tiles = (counts + BLOCK_M - 1) // BLOCK_M
            tile_end = tl.cumsum(tiles, 0)
            e = tl.sum((tile_end <= pid_m).to(tl.int32), 0)
            if e >= E:
                return
            row_end_all = tl.cumsum(counts, 0)
            row_end = tl.sum(tl.where(e_offs == e, row_end_all, 0), 0)
            row_start = row_end - tl.sum(tl.where(e_offs == e, counts, 0), 0)
            tile_start = tl.sum(tl.where(e_offs == e, tile_end - tiles, 0), 0)
            m0 = row_start + (pid_m - tile_start) * BLOCK_M
            e64 = e.to(tl.int64)
        else:
            m0 = pid_m * BLOCK_M
            row_end = M
            e64 = tl.full((), 0, tl.int64)

        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
        if HAS_ADD:
            mask_add = mask_m[:, None] & (offs_n[None, :] < (R if TRANS_B else G * 32))
            acc = tl.load(add_ptr + offs_m.to(tl.int64)[:, None] * stride_am + offs_n[None, :], mask = mask_add, other = 0.0).to(tl.float32)
        x_rows = x_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
        C = G * 32
        if TRANS_B:
            # out[m, n] = sum_k x[m, k] * P[e, n, k]; K = C, N = R. Packed rows are n.
            prow = e64 * R + offs_n
            mask_n = offs_n < R
            if SPLIT:
                # x columns arrive permuted per BLOCK_K block as [even | odd], matching lo / hi nibbles.
                for k0 in range(0, K, BLOCK_K):
                    offs_h = k0 + tl.arange(0, BLOCK_K // 2)
                    a_lo = tl.load(x_rows + offs_h[None, :], mask = mask_m[:, None], other = 0.0)
                    a_hi = tl.load(x_rows + (offs_h + BLOCK_K // 2)[None, :], mask = mask_m[:, None], other = 0.0)
                    offs_kb = k0 // 2 + tl.arange(0, BLOCK_K // 2)
                    packed = tl.load(blocks_ptr + prow[:, None] * (G * 16) + offs_kb[None, :], mask = mask_n[:, None], other = 0).to(tl.int32)
                    offs_kg = k0 // 32 + tl.arange(0, BLOCK_K // 32)
                    scale = tl.load(scales_ptr + prow[:, None] * G + offs_kg[None, :], mask = mask_n[:, None], other = 127).to(tl.int32)
                    lo, hi = _decode_mxfp4_halves(packed, scale, BLOCK_N, BLOCK_K // 2)
                    acc = tl.dot(a_lo, tl.trans(lo.to(a_lo.dtype)), acc)
                    acc = tl.dot(a_hi, tl.trans(hi.to(a_hi.dtype)), acc)
            else:
                for k0 in range(0, K, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    a = tl.load(x_rows + offs_k[None, :], mask = mask_m[:, None] & (offs_k[None, :] < K), other = 0.0)
                    offs_kb = k0 // 2 + tl.arange(0, BLOCK_K // 2)
                    packed = tl.load(
                        blocks_ptr + prow[:, None] * (G * 16) + offs_kb[None, :],
                        mask = mask_n[:, None] & (offs_kb[None, :] < G * 16), other = 0,
                    )
                    offs_kg = k0 // 32 + tl.arange(0, BLOCK_K // 32)
                    scale = tl.load(
                        scales_ptr + prow[:, None] * G + offs_kg[None, :],
                        mask = mask_n[:, None] & (offs_kg[None, :] < G), other = 127,
                    )
                    if ASM == 2:
                        w = _decode_mxfp4_tile_cvt(packed, scale)
                    elif ASM:
                        w = _decode_mxfp4_tile_asm(packed, scale)
                    else:
                        w = _decode_mxfp4_tile(packed.to(tl.int32), scale.to(tl.int32), BLOCK_N, BLOCK_K)
                    acc = tl.dot(a, tl.trans(w.to(a.dtype)), acc)
        else:
            # out[m, n] = sum_k x[m, k] * P[e, k, n]; K = R, N = C. Packed rows are k.
            mask_n = offs_n < C
            if SPLIT:
                # Low / high nibbles are even / odd output columns: two half-width dots, interleaved at the store.
                offs_nb = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
                offs_ng = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
                acc_lo = tl.zeros((BLOCK_M, BLOCK_N // 2), dtype = tl.float32)
                acc_hi = tl.zeros((BLOCK_M, BLOCK_N // 2), dtype = tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    mask_k = offs_k < K
                    a = tl.load(x_rows + offs_k[None, :], mask = mask_m[:, None] & mask_k[None, :], other = 0.0)
                    prow = e64 * R + offs_k
                    packed = tl.load(
                        blocks_ptr + prow[:, None] * (G * 16) + offs_nb[None, :],
                        mask = mask_k[:, None] & (offs_nb[None, :] < G * 16), other = 0,
                    ).to(tl.int32)
                    scale = tl.load(
                        scales_ptr + prow[:, None] * G + offs_ng[None, :],
                        mask = mask_k[:, None] & (offs_ng[None, :] < G), other = 127,
                    ).to(tl.int32)
                    lo, hi = _decode_mxfp4_halves(packed, scale, BLOCK_K, BLOCK_N // 2)
                    acc_lo = tl.dot(a, lo.to(a.dtype), acc_lo)
                    acc_hi = tl.dot(a, hi.to(a.dtype), acc_hi)
                acc += tl.reshape(tl.join(acc_lo, acc_hi), (BLOCK_M, BLOCK_N))
            else:
                offs_nb = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
                offs_ng = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
                for k0 in range(0, K, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    mask_k = offs_k < K
                    a = tl.load(x_rows + offs_k[None, :], mask = mask_m[:, None] & mask_k[None, :], other = 0.0)
                    prow = e64 * R + offs_k
                    packed = tl.load(
                        blocks_ptr + prow[:, None] * (G * 16) + offs_nb[None, :],
                        mask = mask_k[:, None] & (offs_nb[None, :] < G * 16), other = 0,
                    )
                    scale = tl.load(
                        scales_ptr + prow[:, None] * G + offs_ng[None, :],
                        mask = mask_k[:, None] & (offs_ng[None, :] < G), other = 127,
                    )
                    if ASM:
                        # The convert decode is slower here on sm_120, so ASM == 2 also uses the fma decode.
                        w = _decode_mxfp4_tile_asm(packed, scale)
                    else:
                        w = _decode_mxfp4_tile(packed.to(tl.int32), scale.to(tl.int32), BLOCK_K, BLOCK_N)
                    acc = tl.dot(a, w.to(a.dtype), acc)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask = mask_n, other = 0.0).to(tl.float32)[None, :]
        out = out_ptr + offs_m.to(tl.int64)[:, None] * stride_om + offs_n[None, :]
        tl.store(out, acc.to(out_ptr.dtype.element_ty), mask = mask_m[:, None] & mask_n[None, :])


if _HAS_TRITON:

    @triton.jit
    def _mxfp4_grouped_gemv_kernel(
        x_ptr, blocks_ptr, scales_ptr, out_ptr, counts_ptr, add_ptr,
        E, R, G, stride_xm, stride_om, stride_am,
        E_POW2: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ASM: tl.constexpr,  # num experts pow2 / tile N / tile K / decode mode
        HAS_ADD: tl.constexpr,  # add_ptr (out's shape) joins the product before it is rounded
    ):
        # out[m] = x[m] @ P[e(m)]^T, one routed row per program: near one row per expert the MMA tiles are latency bound.
        m = tl.program_id(0)
        pid_n = tl.program_id(1)
        e_offs = tl.arange(0, E_POW2)
        counts = tl.load(counts_ptr + e_offs, mask = e_offs < E, other = 0)
        e = tl.sum((tl.cumsum(counts, 0) <= m).to(tl.int32), 0).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < R
        prow = e * R + offs_n
        K = G * 32
        acc = tl.zeros((BLOCK_N,), dtype = tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(x_ptr + m * stride_xm + offs_k, mask = offs_k < K, other = 0.0).to(tl.float32)
            offs_kb = k0 // 2 + tl.arange(0, BLOCK_K // 2)
            packed = tl.load(
                blocks_ptr + prow[:, None] * (G * 16) + offs_kb[None, :],
                mask = mask_n[:, None] & (offs_kb[None, :] < G * 16), other = 0,
            )
            offs_kg = k0 // 32 + tl.arange(0, BLOCK_K // 32)
            scale = tl.load(
                scales_ptr + prow[:, None] * G + offs_kg[None, :],
                mask = mask_n[:, None] & (offs_kg[None, :] < G), other = 127,
            )
            if ASM == 2:
                w = _decode_mxfp4_tile_cvt(packed, scale)
            elif ASM:
                w = _decode_mxfp4_tile_asm(packed, scale)
            else:
                w = _decode_mxfp4_tile(packed.to(tl.int32), scale.to(tl.int32), BLOCK_N, BLOCK_K)
            acc += tl.sum(w.to(tl.float32) * a[None, :], axis = 1)
        if HAS_ADD:
            acc += tl.load(add_ptr + m * stride_am + offs_n, mask = mask_n, other = 0.0).to(tl.float32)
        tl.store(out_ptr + m * stride_om + offs_n, acc.to(out_ptr.dtype.element_ty), mask = mask_n)

    @triton.jit
    def _decode_only_kernel(blocks_ptr, scales_ptr, out_ptr, RG, ROWS: tl.constexpr, COLS: tl.constexpr):  # tile rows / decoded cols per program
        pid = tl.program_id(0)
        rows = pid * ROWS + tl.arange(0, ROWS)
        cols_b = tl.program_id(1) * (COLS // 2) + tl.arange(0, COLS // 2)
        cols_g = tl.program_id(1) * (COLS // 32) + tl.arange(0, COLS // 32)
        G16 = tl.num_programs(1) * (COLS // 2)
        G = tl.num_programs(1) * (COLS // 32)
        m = rows[:, None] < RG
        packed = tl.load(blocks_ptr + rows[:, None].to(tl.int64) * G16 + cols_b[None, :], mask = m, other = 0).to(tl.int32)
        scale = tl.load(scales_ptr + rows[:, None].to(tl.int64) * G + cols_g[None, :], mask = m, other = 127).to(tl.int32)
        vals = _decode_mxfp4_tile(packed, scale, ROWS, COLS)
        cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
        tl.store(out_ptr + rows[:, None].to(tl.int64) * (G * 32) + cols[None, :], vals, mask = m)


if _HAS_TRITON:
    # Same fp32 decode as the packed_experts.py dequantize kernels; no fp8 instructions, so sm_80 works.
    from .packed_experts import _e2m1_value, _e4m3_value, _e8m0_value

    # fp16 holds every FP4 value * 2^-14 in its top bits: shift the code there and let one conversion do the rest.
    _HALF_DECODE = os.environ.get("UNSLOTH_NVFP4_GROUPED_HALF_DECODE", "1") != "0" and not is_rocm_torch(torch)

    @triton.jit
    def _e2m1_pair_scaled(byte):
        low = ((byte & 7) << 9) | ((byte & 8) << 12)
        high = ((byte & 0x70) << 5) | ((byte & 0x80) << 8)
        both = tl.join(low, high).to(tl.int16)
        return both.to(tl.float16, bitcast = True).to(tl.float32)

    @triton.jit
    def _decode_packed_tile(
        codes_ptr, scales_ptr, glob_ptr, e64, rows, col0, NR, KC, ROWS_PER_PART, PARTS,
        ROWS: tl.constexpr, COLS: tl.constexpr, FMT: tl.constexpr, MULTIPLY: tl.constexpr, HALF_DECODE: tl.constexpr,  # tile rows / decoded cols (% 32) / 0 NVFP4, 1 MXFP8 / global multiplies
    ):
        """fp32 values of packed rows ``rows``, decoded columns ``col0 .. col0 + COLS``; out of range reads 0."""
        mask_r = rows < NR
        prow = e64 * NR + rows.to(tl.int64)
        if FMT == 0:
            half = KC // 2
            groups = KC // 16
            cb = col0 // 2 + tl.arange(0, COLS // 2)
            cg = col0 // 16 + tl.arange(0, COLS // 16)
            byte = tl.load(
                codes_ptr + prow[:, None] * half + cb[None, :], mask = mask_r[:, None] & (cb[None, :] < half), other = 0,
            ).to(tl.int32)
            scale = tl.load(
                scales_ptr + prow[:, None] * groups + cg[None, :], mask = mask_r[:, None] & (cg[None, :] < groups),
                other = 0,
            ).to(tl.int32)
            scale = _e4m3_value(scale)
            glob = tl.load(glob_ptr + e64 * PARTS + rows // ROWS_PER_PART, mask = mask_r, other = 1.0).to(tl.float32)
            if MULTIPLY:
                group = scale * glob[:, None]
            else:
                group = tl.math.div_rn(scale, glob[:, None])
            if HALF_DECODE:
                values = _e2m1_pair_scaled(byte)
                group = group * 16384.0
            else:
                values = tl.join(_e2m1_value(byte & 15), _e2m1_value(byte >> 4))
            values = tl.reshape(values, (ROWS, COLS // 16, 16))
            values = tl.reshape(values * group[:, :, None], (ROWS, COLS))
        else:
            groups = KC // 32
            ck = col0 + tl.arange(0, COLS)
            cg = col0 // 32 + tl.arange(0, COLS // 32)
            byte = tl.load(
                codes_ptr + prow[:, None] * KC + ck[None, :], mask = mask_r[:, None] & (ck[None, :] < KC), other = 0,
            ).to(tl.int32)
            s = tl.load(
                scales_ptr + prow[:, None] * groups + cg[None, :], mask = mask_r[:, None] & (cg[None, :] < groups),
                other = 127,
            ).to(tl.int32)
            values = tl.reshape(_e4m3_value(byte), (ROWS, COLS // 32, 32)) * _e8m0_value(s)[:, :, None]
            values = tl.reshape(values, (ROWS, COLS))
        return values

    # M: rows per call; == 1 kept, no % 16 binary.
    @_jit_any_alignment("M")
    def _packed_grouped_mm_kernel(
        x_ptr, codes_ptr, scales_ptr, glob_ptr, out_ptr, counts_ptr, add_ptr,
        E, NR, KC, K, N, M, ROWS_PER_PART, PARTS,
        stride_xm, stride_om, stride_am,
        TRANS_B: tl.constexpr, E_POW2: tl.constexpr,  # x @ W[e]^T (W packed (E, NR, KC)) / num experts pow2
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,  # tile M rows / N cols / K reduction
        FMT: tl.constexpr, MULTIPLY: tl.constexpr,  # 0 NVFP4, 1 MXFP8 / NVFP4 global multiplies (else divides)
        HALF_DECODE: tl.constexpr,  # NVFP4 codes through fp16 bits
        HAS_ADD: tl.constexpr,  # add_ptr (out's shape) joins the product before it is rounded
        N_FIRST: tl.constexpr = False,  # grid is (columns, rows): x and W[e] stay in the L2 cache
    ):
        pid_m = tl.program_id(1 if N_FIRST else 0)
        pid_n = tl.program_id(0 if N_FIRST else 1)
        e_offs = tl.arange(0, E_POW2)
        counts = tl.load(counts_ptr + e_offs, mask = e_offs < E, other = 0)
        tiles = (counts + BLOCK_M - 1) // BLOCK_M
        tile_end = tl.cumsum(tiles, 0)
        e = tl.sum((tile_end <= pid_m).to(tl.int32), 0)
        if e >= E:
            return
        row_end = tl.sum(tl.where(e_offs == e, tl.cumsum(counts, 0), 0), 0)
        row_start = row_end - tl.sum(tl.where(e_offs == e, counts, 0), 0)
        tile_start = tl.sum(tl.where(e_offs == e, tile_end - tiles, 0), 0)
        offs_m = row_start + (pid_m - tile_start) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        e64 = e.to(tl.int64)
        x_rows = x_ptr + offs_m.to(tl.int64)[:, None] * stride_xm
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
        if TRANS_B:
            # out[m, n] = sum_k x[m, k] * W[e, n, k]: packed rows are n, decoded columns k.
            for k0 in range(0, K, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                a = tl.load(x_rows + offs_k[None, :], mask = mask_m[:, None] & (offs_k[None, :] < K), other = 0.0)
                w = _decode_packed_tile(
                    codes_ptr, scales_ptr, glob_ptr, e64, offs_n, k0, NR, KC, ROWS_PER_PART, PARTS,
                    BLOCK_N, BLOCK_K, FMT, MULTIPLY, HALF_DECODE,
                )
                acc = tl.dot(a, tl.trans(w.to(a.dtype)), acc)
        else:
            # out[m, n] = sum_k x[m, k] * W[e, k, n]: packed rows are k, decoded columns n.
            for k0 in range(0, K, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                a = tl.load(x_rows + offs_k[None, :], mask = mask_m[:, None] & (offs_k[None, :] < K), other = 0.0)
                w = _decode_packed_tile(
                    codes_ptr, scales_ptr, glob_ptr, e64, offs_k, pid_n * BLOCK_N, NR, KC, ROWS_PER_PART, PARTS,
                    BLOCK_K, BLOCK_N, FMT, MULTIPLY, HALF_DECODE,
                )
                acc = tl.dot(a, w.to(a.dtype), acc)
        if HAS_ADD:
            add = add_ptr + offs_m.to(tl.int64)[:, None] * stride_am + offs_n[None, :]
            acc += tl.load(add, mask = mask_m[:, None] & (offs_n[None, :] < N), other = 0.0).to(tl.float32)
        out = out_ptr + offs_m.to(tl.int64)[:, None] * stride_om + offs_n[None, :]
        tl.store(out, acc.to(out_ptr.dtype.element_ty), mask = mask_m[:, None] & (offs_n[None, :] < N))


def _decode_for_test(blocks, scales):
    *prefix, G, _ = blocks.shape
    rows = blocks.numel() // (G * 16)
    out = torch.empty((*prefix, G * 32), dtype = torch.bfloat16, device = blocks.device)
    _decode_only_kernel[(triton.cdiv(rows, 32), G)](blocks.contiguous(), scales.contiguous(), out, rows, ROWS = 32, COLS = 32, enable_fp_fusion = True)
    return out


def _pick_config(M, E, N, K, transpose_b, asm = False, big_tiles = True):
    """Swept on B200; big_tiles=False is the sm_120 sweep, where 128x256 tiles spill."""
    per_expert = M / max(E, 1)
    if not big_tiles and (transpose_b or asm):
        if transpose_b:
            return (16, 64, 128, 4, 4, False) if per_expert <= 64 else (64, 128, 64, 4, 3, False)
        return (32, 128, 64, 4, 3, False) if per_expert <= 32 else (64, 128, 64, 4, 3, False)
    if transpose_b:
        if per_expert <= 1:
            return (16, 64, 128, 4, 4, False)
        if per_expert <= 16:
            return (16, 128, 64, 4, 4, False)
        if per_expert <= 48:
            return (64, 256, 64, 8, 3, False)
        if per_expert <= 192:
            return (128, 256, 64, 4, 3, False)
        return (256, 256, 64, 8, 4, False)
    if asm:
        # The PTX decode makes the plain dX tile beat the lo / hi split; BLOCK_M 64 even for 1-row experts.
        if per_expert <= 64:
            return (64, 128, 128 if E >= 256 else 64, 4, 3, False)
        if per_expert <= 96 and E >= 256:
            return (64, 128, 128, 4, 3, False)
        return (128, 128, 64, 8, 3, False)
    if per_expert <= 1:
        return (16, 64, 256, 4, 2, True)
    if per_expert <= 16:
        return (16, 64, 128, 4, 2, True)
    if per_expert <= 96:
        return (64, 128, 64, 4, 3, True)
    return (128, 128, 64, 8, 3, True)


def _split_permute(x, block_k):
    M, K = x.shape
    return x.view(M, K // block_k, block_k // 2, 2).transpose(-1, -2).reshape(M, K)


def _pick_dense_config(M, N, K, transpose_b, big_tiles = True):
    """Single-weight tiles tuned for M <= 64; wider inputs reuse the grouped table."""
    if M > 64:
        return _pick_config(M, 1, N, K, transpose_b, big_tiles = big_tiles)
    if transpose_b:
        if M <= 16:
            return (16, 32, 256, 4, 3, False) if N <= 4096 else (16, 64, 256, 4, 3, False)
        if M <= 32:
            return (16, 64, 256, 4, 3, False) if N <= 4096 else (32, 64, 256, 4, 2, False)
        return (64, 32, 128, 4, 3, False) if N <= 4096 else (64, 64, 128, 4, 4, False)
    if M <= 16:
        return (16, 32, 256, 4, 3, False) if N <= 4096 else (16, 64, 256, 4, 3, False)
    if M <= 32:
        return (32, 32, 128, 4, 4, False) if N <= 4096 else (32, 64, 256, 4, 3, False)
    if N <= 4096:
        # Radeon cards have 64 KB of shared memory per work group, the wide tile needs 80.
        return (64, 32, 128 if is_rocm_torch(torch) else 256, 4, 3, False)
    return (64, 64, 128, 4, 4, False)


_BIG_TILES = {}


def _big_tiles(device):
    """sm_100 / sm_103 (tensor-memory MMA) take the B200 tile table; mma.sync GPUs spill its widest tiles."""
    ok = _BIG_TILES.get(device.index)
    if ok is None:
        index = device.index if device.index is not None else torch.cuda.current_device()
        ok = _BIG_TILES[device.index] = not is_rocm_torch(torch) and torch.cuda.get_device_capability(index)[0] == 10
    return ok


_ASM_OK = {}


def _asm_ok(device, eager = False):
    """Decode mode: 0 plain Triton, 1 inline-PTX fma decode (sm_80+), 2 hardware e2m1 convert."""
    # device may be a plain index: Dynamo cannot trace torch.device.__new__.
    key = device if device is None or isinstance(device, int) else device.index
    ok = _ASM_OK.get(key)
    if ok is None:
        import os
        index = key if key is not None else torch.cuda.current_device()
        ok = (
            not is_rocm_torch(torch)
            and torch.cuda.get_device_capability(index) >= (8, 0)
            and os.environ.get("UNSLOTH_MXFP4_ASM", "1") != "0"
        )
        if ok:
            cvt = _cvt_ok(index, eager)
            if cvt is None:
                return True  # traced before any eager call: decide (and cache) on the next eager launch
            ok = 2 if cvt else True
        _ASM_OK[key] = ok
    return ok


def _cvt_ok(index, eager = False):
    """Needs PTX 9.2 ptxas and sm_100f / sm_120f; None means it cannot probe here (trace or graph capture)."""
    import os
    mode = os.environ.get("UNSLOTH_MXFP4_CVT", "auto").strip().lower()
    if is_rocm_torch(torch):
        return False  # inline PTX; ROCm reports gfx11 as capability 11.x
    major = torch.cuda.get_device_capability(index)[0]
    if mode == "0" or major < 10 or (mode != "1" and major != 12):
        return False
    if not eager:
        try:
            if torch.compiler.is_compiling():
                return None
            from torch._guards import detect_fake_mode
            if detect_fake_mode() is not None:
                return None
        except Exception:
            pass
    try:
        # Probe syncs: a capture on the current stream or on the operand's device would be invalidated.
        if torch.cuda.is_current_stream_capturing():
            return None
        with torch.cuda.device(index):
            if torch.cuda.is_current_stream_capturing():
                return None
    except Exception:
        return None
    try:
        device = torch.device("cuda", index)
        rows = torch.arange(65536, device = device)
        blocks = (rows % 256).to(torch.uint8)[:, None].expand(65536, 16).contiguous()
        scales = (rows // 256).to(torch.uint8)
        got, want = (torch.empty(65536, 32, dtype = torch.bfloat16, device = device) for _ in range(2))
        with torch.cuda.device(device):
            _decode_probe_kernel[(1024,)](blocks, scales, got, CVT = True, enable_fp_fusion = True)
            _decode_probe_kernel[(1024,)](blocks, scales, want, CVT = False, enable_fp_fusion = True)
        return bool(torch.equal(got.view(torch.int16), want.view(torch.int16)))
    except Exception as error:
        from .utils import _is_out_of_memory
        # Out of memory says nothing about the convert: None, decided on a later eager launch.
        return None if _is_out_of_memory(error) else False


def _gemv_rows(M, E, transpose_b):
    """At most one row per two experts: the GEMV beats the MMA tile kernel there."""
    return transpose_b and 2 * M <= E


def _launch_gemv(x, blocks, scales, counts, out, launcher, addend = None):
    E, R, G, _ = blocks.shape
    BN, BK = 32, 256
    launcher(_mxfp4_grouped_gemv_kernel)[(x.shape[0], -(-R // BN))](
        x, blocks, scales, out, counts, x if addend is None else addend, E, R, G, x.stride(0), out.stride(0),
        0 if addend is None else addend.stride(0),
        E_POW2 = 1 << (E - 1).bit_length(), BLOCK_N = BN, BLOCK_K = BK, ASM = _asm_ok(x.device),
        HAS_ADD = addend is not None,
        num_warps = 4, num_stages = 2,
        enable_fp_fusion = True,
    )
    return out


def _rocm_config(device, fmt, M, E, transpose_b):
    """The measured tile of a Radeon RX 9000 as ((BLOCK_M, BLOCK_N, BLOCK_K, warps, stages, split), columns first), else (None, False)."""
    tile = rocm_expert_tile(device.index or 0, fmt, M / max(E, 1), transpose_b)
    if tile is None:
        return None, False
    rows, packed_rows, values, warps, split, columns_first = tile
    return (rows, *((packed_rows, values) if transpose_b else (values, packed_rows)), warps, 3, bool(split)), bool(columns_first)


def _rocm_adds_after(device, rows_per_expert, transpose_b):
    """x @ W with the 128-row tile: up to 14% slower with the LoRA in the kernel, so it is added to the product (R9700)."""
    return not transpose_b and 64 < rows_per_expert <= 192 and is_rocm_torch(torch) and rocm_tiles_on(device.index or 0)


def _ordered(grid, columns_first):
    """(grid, kernel options): with columns first, all columns of one row tile follow each other.
    RDNA4 counts work groups of the second dimension in 16 bits. torch.compile refuses a kernel call that leaves out an option."""
    swap = columns_first and grid[0] < 1 << 16
    return grid[::-1] if swap else grid, {"N_FIRST": bool(swap)}


def _launch(x, blocks, scales, counts, out, transpose_b, config, launcher, bias = None, addend = None):
    E, R, G, _ = blocks.shape
    M, K = x.shape
    N = out.shape[1]
    grouped = counts is not None
    if config is None and grouped and bias is None and _gemv_rows(M, E, transpose_b):
        return _launch_gemv(x, blocks, scales, counts, out, launcher, addend)
    columns_first = False
    if config is None and grouped:
        config, columns_first = _rocm_config(x.device, "mxfp4", M, E, transpose_b)
    if config is None:
        asm, big = _asm_ok(x.device), _big_tiles(x.device)
        config = (
            _pick_config(M, E, N, K, transpose_b, asm, big) if grouped else _pick_dense_config(M, N, K, transpose_b, big)
        )
    else:
        asm = config[6] if len(config) > 6 else _asm_ok(x.device)
    BM, BN, BK, warps, stages, split = config[:6]
    split = split and (K % BK == 0 if transpose_b else BN >= 32)
    if split and transpose_b:
        x = _split_permute(x, BK)
    # Plain ints: triton.cdiv / next_power_of_2 cost microseconds per call on the decode path.
    grid, order = _ordered((-(-M // BM) + (torch.sym_min(E, M) if grouped else 0), -(-N // BN)), columns_first)
    launcher(_mxfp4_grouped_mm_kernel)[grid](
        x, blocks, scales, out, x if counts is None else counts, x if bias is None else bias,
        x if addend is None else addend,
        E, R, G, K, N, M,
        x.stride(0), out.stride(0), 0 if addend is None else addend.stride(0),
        TRANS_B = transpose_b, E_POW2 = 1 << (E - 1).bit_length(),
        BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, SPLIT = split,
        GROUPED = grouped, HAS_BIAS = bias is not None, ASM = asm, HAS_ADD = addend is not None, **order,
        num_warps = warps, num_stages = stages,
        enable_fp_fusion = True,
    )
    return out


def _out_shape(x, blocks, transpose_b):
    E, R, G, _ = blocks.shape
    M, K = x.shape
    if transpose_b and K != G * 32:
        raise ValueError(f"Unsloth: x has {K} columns, packed rows hold {G * 32}")
    if not transpose_b and K != R:
        raise ValueError(f"Unsloth: x has {K} columns, packed stack has {R} rows")
    return (M, R if transpose_b else G * 32)


def _addend_for(addend, shape):
    if tuple(addend.shape) != tuple(shape):
        raise ValueError(f"Unsloth: cannot add {tuple(addend.shape)} to a product of shape {tuple(shape)}")
    if addend.stride(-1) != 1:
        addend = addend.contiguous()
    ADDEND_STATS["launches"] += 1
    return addend


# Products that a kernel added to a given tensor (the LoRA term) before it rounded.
ADDEND_STATS = {"launches": 0}


def _cuda_experts_shape(x, codes, transpose_b):
    """(kind, (E, N, K)) of an MXFP4 stack [E, N, G, 16] or NVFP4 stack [E, N, K / 2] whose product the tensor-core kernel of
    gguf_kernels/cuda_experts.py runs, else None. Decode rows keep the GEMV."""
    if x.device.type != "cuda" or torch.compiler.is_compiling() or is_rocm_torch(torch) or 2 * x.shape[0] <= codes.shape[0]:
        return None
    from unsloth_zoo.gguf_kernels import cuda_experts as ce
    if ce._runtime._capturing(x.device):
        return None
    mxfp4 = codes.dim() == 4
    shape = (codes.shape[0], codes.shape[1], codes.shape[2] * (32 if mxfp4 else 2))
    kind = ce.MXFP4_SPLIT if mxfp4 else ce.NVFP4_SPLIT
    return (kind, shape) if codes.device == x.device and ce.cuda_experts_take(x, codes, kind, shape, transpose_b) else None


def _cuda_experts(x, codes, scales, glob, multiply, counts, transpose_b, addend, out):
    """False: not run, the Triton kernel does it."""
    taken = _cuda_experts_shape(x, codes, transpose_b)
    if taken is None or out.dtype != x.dtype or not out.is_contiguous():
        return False
    from unsloth_zoo.gguf_kernels.ops import _cuda_experts as run
    kind, shape = taken
    side = scales.contiguous().view(*shape[:2], -1)
    return run(
        x, codes.contiguous(), kind, shape, counts.to(device = x.device), transpose_b, None if addend is None else addend.contiguous(), out,
        (side, glob, bool(multiply)),
    )


def mxfp4_grouped_mm(x, blocks, scales, counts, transpose_b = True, out = None, config = None, addend = None):
    """Grouped x @ P[e]^T (transpose_b) or x @ P[e]; x rows sorted by expert, counts (E,) int32 on device.
    addend: a tensor of the product's shape, added to it before the result is rounded."""
    shape = _out_shape(x, blocks, transpose_b)
    if x.stride(-1) != 1:
        x = x.contiguous()
    if out is None:
        out = torch.empty(shape, dtype = x.dtype, device = x.device)
    if x.shape[0] == 0:
        return out
    if addend is not None and config is None and _rocm_adds_after(x.device, x.shape[0] / max(blocks.shape[0], 1), transpose_b):
        return mxfp4_grouped_mm(x, blocks, scales, counts, transpose_b, out).add_(addend)
    if addend is not None:
        addend = _addend_for(addend, shape)
    with torch.cuda.device(x.device):
        if config is None and _cuda_experts(x, blocks, scales, None, False, counts, transpose_b, addend, out):
            return out
        return _launch(x, blocks, scales, counts, out, transpose_b, config, lambda kernel: kernel, addend = addend)


# Custom op so torch.compile can capture the kernel.
mxfp4_grouped_mm_op = None
mxfp4_grouped_gemv_op = None
if _HAS_TRITON:
    try:
        from torch.library import triton_op as _triton_op, wrap_triton as _wrap_triton

        @_triton_op("unsloth_zoo::mxfp4_grouped_mm", mutates_args = ())
        def mxfp4_grouped_mm_op(
            x: torch.Tensor, blocks: torch.Tensor, scales: torch.Tensor, counts: torch.Tensor, transpose_b: bool,
        ) -> torch.Tensor:
            x = x.contiguous()
            out = torch.empty(_out_shape(x, blocks, transpose_b), dtype = x.dtype, device = x.device)
            return _launch(x, blocks, scales, counts, out, transpose_b, None, _wrap_triton)

        @_triton_op("unsloth_zoo::mxfp4_grouped_gemv", mutates_args = ())
        def mxfp4_grouped_gemv_op(
            x: torch.Tensor, blocks: torch.Tensor, scales: torch.Tensor, counts: torch.Tensor,
        ) -> torch.Tensor:
            x = x.contiguous()
            out = torch.empty(_out_shape(x, blocks, True), dtype = x.dtype, device = x.device)
            return _launch_gemv(x, blocks, scales, counts, out, _wrap_triton)
    except Exception:
        mxfp4_grouped_mm_op = mxfp4_grouped_gemv_op = None


_assume_constant_result = getattr(torch.compiler, "assume_constant_result", None) or \
    getattr(torch._dynamo, "assume_constant_result", lambda fn: fn)


@_assume_constant_result
def _resolve_decode_mode(index):
    # Dynamo runs this eagerly at trace time, so a cold compiled region bakes in the probed decode mode.
    return _asm_ok(index, eager = True)


def _never_a_root_frame(fn):
    """If the caller is skipped, compiling fn as its own frame makes its int arg symbolic and fullgraph raises."""
    try:
        from torch._dynamo.eval_frame import set_code_exec_strategy
        from torch._dynamo.types import FrameAction, FrameExecStrategy
        set_code_exec_strategy(fn.__code__, FrameExecStrategy(FrameAction.SKIP, FrameAction.SKIP))
    except Exception:
        try:
            from torch._dynamo.eval_frame import skip_code
            skip_code(fn.__code__)
        except Exception:
            pass
    return fn


_never_a_root_frame(_resolve_decode_mode)


def mxfp4_grouped_mm_compiled(x, blocks, scales, counts, transpose_b):
    """The GEMV / tile choice is made here, where dynamo guards the row count; inside the op it would freeze."""
    if x.is_cuda and not is_rocm_torch(torch):
        _resolve_decode_mode(x.device.index)
    if mxfp4_grouped_gemv_op is not None and _gemv_rows(x.shape[0], blocks.shape[0], transpose_b):
        return mxfp4_grouped_gemv_op(x, blocks, scales, counts)
    return mxfp4_grouped_mm_op(x, blocks, scales, counts, transpose_b)


class Mxfp4GroupedMM(torch.autograd.Function):
    """Grouped GEMM against a frozen packed stack; backward returns dX only (the transposed product)."""

    @staticmethod
    def forward(ctx, x, counts, blocks, scales, transpose_b, addend = None):
        ctx.save_for_backward(counts, blocks, scales)
        ctx.transpose_b = transpose_b
        return mxfp4_grouped_mm(x, blocks, scales, counts, transpose_b = transpose_b, addend = addend)

    @staticmethod
    def backward(ctx, grad_out):
        counts, blocks, scales = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = mxfp4_grouped_mm(grad_out.contiguous(), blocks, scales, counts, transpose_b = not ctx.transpose_b)
        return grad_x, None, None, None, None, grad_out if ctx.needs_input_grad[5] else None


def mxfp4_expert_grouped_mm(x, blocks, scales, counts, transpose_b = True, addend = None):
    if torch.is_grad_enabled() and (x.requires_grad or (addend is not None and addend.requires_grad)):
        return Mxfp4GroupedMM.apply(x, counts, blocks, scales, transpose_b, addend)
    return mxfp4_grouped_mm(x, blocks, scales, counts, transpose_b = transpose_b, addend = addend)


_AVAILABLE = {}


def _triton_too_old():
    # Triton 3.0 (torch 2.4) aborts the whole process compiling these kernels, past any try / except.
    try:
        major, minor = (int(v) for v in triton.__version__.split(".")[:2])
    except Exception:
        return False
    return (major, minor) < (3, 1)


def _triton_lowers_dot(capability, triton_version) -> bool:
    """Triton 3.2 aborts the process compiling these kernels (LLVM assert), past any try / except."""
    try:
        major, minor = (int(v) for v in str(triton_version).split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= (3, 3)


def mxfp4_grouped_mm_available(device = None) -> bool:
    if not _HAS_TRITON or not torch.cuda.is_available() or _triton_too_old():
        return False
    device = torch.device(device) if device is not None else torch.device("cuda")
    if device.type != "cuda":
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if not is_rocm_torch(torch) and not _triton_lowers_dot(
        torch.cuda.get_device_capability(device), triton.__version__,
    ):
        return False
    key = str(device)
    from unsloth_zoo.mxfp4_dequant import _tracing
    if _tracing():
        # The _AVAILABLE read and the probe break the graph: probe outside the trace, bake in the verdict.
        return _grouped_mm_available_outside_trace(key)
    return _grouped_mm_available_eager(device, key)


def _probe_context_ok(device):
    """False inside a graph capture (the probe syncs) or a dispatch mode (make_fx would record the probe's ops)."""
    if dispatch_modes_active():
        return False
    try:
        with torch.cuda.device(device):
            return not torch.cuda.is_current_stream_capturing()
    except Exception:
        return True


# Devices whose last eager grouped probe was deferred: callers must not latch False.
_GROUPED_DEFERRED = set()


def _grouped_mm_available_eager(device, key):
    if key in _AVAILABLE:
        return _AVAILABLE[key]
    if not _probe_context_ok(device):
        _GROUPED_DEFERRED.add(key)
        return False
    ok = False
    try:
        with torch.autocast(device.type, enabled = False), torch.no_grad():
            ok = _probe(device)
    except out_of_memory_errors():
        _GROUPED_DEFERRED.add(key)
        return False  # transient: dequantize this call, probe again on the next one
    except Exception as exception:
        import warnings
        warnings.warn(f"Unsloth: fused MXFP4 grouped GEMM unavailable ({exception}); dequantizing instead.")
        ok = False
    _GROUPED_DEFERRED.discard(key)
    _AVAILABLE[key] = ok
    return ok


def _grouped_mm_available_in_trace(key):
    """Only a passing probe is cached; the next eager call repeats a failed one and warns."""
    if key in _AVAILABLE:
        return _AVAILABLE[key]
    if not _probe_context_ok(torch.device(key)):
        return False
    device = torch.device(key)
    try:
        with torch.autocast(device.type, enabled = False), torch.no_grad():
            ok = _probe(device)
    except Exception:
        return False
    if ok:
        _AVAILABLE[key] = True
    return ok


def _make_grouped_mm_available_outside_trace():
    from unsloth_zoo.mxfp4_dequant import _outside_trace
    return _outside_trace(_grouped_mm_available_in_trace)


_grouped_mm_available_outside_trace = _make_grouped_mm_available_outside_trace()


def _probe(device):
    if True:
        from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
        gen = torch.Generator(device = device).manual_seed(0)
        E, R, G = 3, 96, 4
        blocks = torch.randint(0, 256, (E, R, G, 16), dtype = torch.uint8, device = device, generator = gen)
        scales = torch.randint(118, 136, (E, R, G), dtype = torch.uint8, device = device, generator = gen)
        counts = torch.tensor([5, 0, 19], dtype = torch.int32, device = device)
        x = torch.randn(24, G * 32, dtype = torch.bfloat16, device = device, generator = gen)
        dense = mxfp4_dequantize_torch(blocks, scales, dtype = torch.bfloat16)
        got = mxfp4_grouped_mm(x, blocks, scales, counts, transpose_b = True).float()
        rows = torch.repeat_interleave(torch.arange(E, device = device), counts.long())
        want = torch.bmm(x.float().unsqueeze(1), dense.float()[rows].transpose(1, 2)).squeeze(1)
        gy = torch.randn(24, R, dtype = torch.bfloat16, device = device, generator = gen)
        got_t = mxfp4_grouped_mm(gy, blocks, scales, counts, transpose_b = False).float()
        want_t = torch.bmm(gy.float().unsqueeze(1), dense.float()[rows]).squeeze(1)
        # Decode rows (2 * M <= E) take the GEMV kernel, which returns wrong rows on Triton 3.3.
        E2 = 8
        blocks2 = torch.randint(0, 256, (E2, R, G, 16), dtype = torch.uint8, device = device, generator = gen)
        scales2 = torch.randint(118, 136, (E2, R, G), dtype = torch.uint8, device = device, generator = gen)
        counts2 = torch.tensor([0, 2, 0, 1, 0, 0, 1, 0], dtype = torch.int32, device = device)
        x2 = torch.randn(4, G * 32, dtype = torch.bfloat16, device = device, generator = gen)
        dense2 = mxfp4_dequantize_torch(blocks2, scales2, dtype = torch.bfloat16)
        got_v = mxfp4_grouped_mm(x2, blocks2, scales2, counts2, transpose_b = True).float()
        rows2 = torch.repeat_interleave(torch.arange(E2, device = device), counts2.long())
        want_v = torch.bmm(x2.float().unsqueeze(1), dense2.float()[rows2].transpose(1, 2)).squeeze(1)
        return bool(
            torch.allclose(got, want, rtol = 2e-2, atol = 2e-2 * want.abs().max().item())
            and torch.allclose(got_t, want_t, rtol = 2e-2, atol = 2e-2 * want_t.abs().max().item())
            and torch.allclose(got_v, want_v, rtol = 2e-2, atol = 2e-2 * want_v.abs().max().item())
        )


def mxfp4_grouped_matmul(x, blocks, scales, counts, trans = False, addend = None):
    """``trans=False``: ``x @ W^T``; ``trans=True``: ``x @ W``. No autograd."""
    counts = counts.to(device = x.device, dtype = torch.int32)
    if scales.device != blocks.device:
        scales = scales.to(blocks.device)
    return mxfp4_grouped_mm(
        x, blocks.contiguous(), scales.contiguous(), counts.contiguous(), transpose_b = not trans, addend = addend,
    )


def mxfp4_matmul(x, blocks, scales, trans = False, out = None, bias = None):
    """``x @ W^T (+ bias)`` (``trans=False``) or ``x @ W`` for one MXFP4 weight; bias added in fp32."""
    N, G = scales.shape[-2], scales.shape[-1]
    blocks = blocks.contiguous().view(1, N, G, 16)
    if scales.device != blocks.device:
        scales = scales.to(blocks.device)
    scales = scales.contiguous().view(1, N, G)
    lead = x.shape[:-1]
    x2 = x if x.dim() == 2 else x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1 or (x2.shape[0] > 1 and x2.stride(0) < x2.shape[1]):
        x2 = x2.contiguous()
    M = x2.shape[0]
    n_out = G * 32 if trans else N
    if x2.shape[1] != (N if trans else G * 32):
        raise ValueError(f"Unsloth: MXFP4 matmul expects {N if trans else G * 32} input features, got {x2.shape[1]}")
    if out is None or out.dtype != x.dtype or not out.is_contiguous() or out.numel() != M * n_out:
        out = torch.empty((M, n_out), dtype = x.dtype, device = x.device)
    else:
        out = out.view(M, n_out)
    if bias is not None:
        bias = bias.to(device = x.device).contiguous()
    if M > 0:
        index = x.device.index
        prior = torch.cuda.current_device()
        switch = index is not None and index != prior
        if switch:
            torch.cuda.set_device(index)
        try:
            _launch(x2, blocks, scales, None, out, not trans, None, lambda kernel: kernel, bias = bias)
        finally:
            if switch:
                torch.cuda.set_device(prior)
    return out if x.dim() == 2 else out.view(*lead, n_out)


_AVAILABLE_DTYPE = {}


def _probe_dense(device, dtype):
    from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
    gen = torch.Generator(device = device).manual_seed(0)
    N, G = 96, 5
    blocks = torch.randint(0, 256, (N, G, 16), dtype = torch.uint8, device = device, generator = gen)
    scales = torch.randint(118, 130, (N, G), dtype = torch.uint8, device = device, generator = gen)
    w = mxfp4_dequantize_torch(blocks, scales, dtype = torch.float32)
    bias = torch.randn(N, device = device, generator = gen).to(dtype)
    for rows in (1, 37):
        x = torch.randn(rows, G * 32, device = device, generator = gen).to(dtype)
        got = mxfp4_matmul(x, blocks, scales, bias = bias).float()
        want = x.float() @ w.t() + bias.float()
        gy = torch.randn(rows, N, device = device, generator = gen).to(dtype)
        got_t = mxfp4_matmul(gy, blocks, scales, trans = True).float()
        want_t = gy.float() @ w
        for g, t in ((got, want), (got_t, want_t)):
            if not torch.allclose(g, t, rtol = 2e-2, atol = 2e-2 * t.abs().max().item()):
                return False
    return True


# Answers reached inside a trace: read only by the next eager call.
_TRACE_AVAILABLE = {}


def _available_in_trace(name, dtype, tiles, mode):
    """Does not write _AVAILABLE_DTYPE, which a traced frame reads."""
    key = (name, dtype) + (("tiles",) if tiles and mode != "1" else ())
    try:
        device = torch.device(name) if name is not None else torch.device("cuda", torch.cuda.current_device())
        if not _probe_context_ok(device):
            return False
        ok = mxfp4_grouped_mm_available(device)
        if ok:
            with torch.autocast(device.type, enabled = False), torch.no_grad():
                ok = _probe_dense(device, dtype)
        if ok and len(key) == 3:
            ok = is_rocm_torch(torch) or torch.cuda.get_device_capability(device) >= (8, 0)
    except Exception:
        ok = False  # the eager call repeats the check and warns
    _TRACE_AVAILABLE[key] = ok
    return ok


def _make_available_outside_trace():
    from unsloth_zoo.mxfp4_dequant import _outside_trace
    return _outside_trace(_available_in_trace)


_available_outside_trace = _make_available_outside_trace()


def mxfp4_gemm_available(device = None, dtype = torch.bfloat16) -> bool:
    """UNSLOTH_MXFP4_FUSED_GEMM: 0 turns it off, 1 also allows GPUs below sm_80."""
    return _available(device, dtype, True)


def mxfp4_grouped_gemv_available(device = None, dtype = torch.bfloat16) -> bool:
    """``mxfp4_gemm_available`` without the arch floor: decode rows (``_gemv_rows``) run the GEMV on any GPU."""
    return _available(device, dtype, False)


def _available(device, dtype, tiles):
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    import os
    mode = os.environ.get("UNSLOTH_MXFP4_FUSED_GEMM", "auto")
    if mode in ("0", "dequant"):
        return False
    # An int is a CUDA ordinal; torch.device(int) asks the accelerator API, which raises on CPU torch.
    if isinstance(device, int):
        device = torch.device("cuda", device)
    name = None if device is None else str(torch.device(device))
    if name in (None, "cuda") and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
        name = str(device)
    if name is not None and is_rocm_torch(torch) and not rocm_tiles_on(torch.device(name).index or 0):
        return False  # other Radeon cards are not measured
    key = (name, dtype)
    if tiles and mode != "1":
        # Below sm_80 (T4) the tile kernel loses to dequantize + cuBLAS; the grouped GEMV does not.
        key += ("tiles",)
    ok = _AVAILABLE_DTYPE.get(key)
    if ok is not None:
        return ok
    from unsloth_zoo.mxfp4_dequant import _tracing
    if _tracing():
        # The self-check is data dependent, so it runs outside the trace.
        return _available_outside_trace(name, dtype, tiles, mode)
    if _TRACE_AVAILABLE.get(key) is True:
        _AVAILABLE_DTYPE[key] = True
        return True
    if name is not None and not _probe_context_ok(torch.device(name)):
        return False
    if len(key) == 3:
        ok = _available(device, dtype, False) and (
            is_rocm_torch(torch) or torch.cuda.get_device_capability(device) >= (8, 0)
        )
        if key[:2] in _AVAILABLE_DTYPE:
            _AVAILABLE_DTYPE[key] = ok
        return ok
    ok = mxfp4_grouped_mm_available(device)
    if not ok and name in _GROUPED_DEFERRED:
        return False
    if ok:
        device = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        try:
            with torch.autocast(device.type, enabled = False), torch.no_grad():
                ok = _probe_dense(device, dtype)
        except out_of_memory_errors():
            return False  # transient: dequantize this call, probe again on the next one
        except Exception as exception:
            import warnings
            warnings.warn(f"Unsloth: fused MXFP4 GEMM unavailable for {dtype} ({exception}); dequantizing instead.")
            ok = False
    _AVAILABLE_DTYPE[key] = ok
    return ok


_PACKED_FORMATS = {"nvfp4": 0, "mxfp8": 1}


def _pick_packed_config(M, E, transpose_b):
    """(BLOCK_M, BLOCK_N, BLOCK_K, warps, stages); the decoded tile side must be a multiple of 32."""
    per_expert = M / max(E, 1)
    if transpose_b:
        if per_expert <= 16:
            return (16, 64, 128, 4, 3)
        if per_expert <= 64:
            return (32, 128, 64, 4, 3)
        if per_expert <= 192:
            return (64, 128, 64, 4, 3)
        return (128, 128, 64, 8, 3)
    if per_expert <= 16:
        return (16, 64, 64, 4, 3)
    if per_expert <= 64:
        return (32, 128, 64, 4, 3)
    return (64, 128, 64, 4, 3)


def _half_decode_pays(device, transpose_b, BM, NR, KC):
    if not _HALF_DECODE:
        return False
    if device.type != "cuda":
        return True
    card = tuple(torch.cuda.get_device_capability(device))
    if card in ((8, 6), (12, 0)):  # RTX 3090, 5060 Ti; a 16-row backward tile lost 3.5% on the 3090
        return bool(transpose_b) or BM > 16
    # RTX 4090: 12-34% faster when KC < NR (forward); up to 10% slower otherwise.
    return card == (8, 9) and bool(transpose_b) and KC < NR


def packed_grouped_mm(x, codes, scales, glob, counts, fmt, transpose_b = True, multiply = False, out = None, config = None, addend = None):
    """x rows sorted by expert; NVFP4 low nibble = even column; glob is (E, P) NVFP4 scales, None for MXFP8.
    addend: a tensor of the product's shape, added to it before the result is rounded."""
    f = _PACKED_FORMATS[fmt]
    E, NR, packed_cols = codes.shape
    KC = packed_cols * 2 if f == 0 else packed_cols
    M, K = x.shape
    if K != (KC if transpose_b else NR):
        raise ValueError(f"Unsloth: x has {K} columns, the packed stack multiplies {KC if transpose_b else NR}")
    N = NR if transpose_b else KC
    if x.stride(-1) != 1:
        x = x.contiguous()
    if out is None:
        out = torch.empty((M, N), dtype = x.dtype, device = x.device)
    if M == 0:
        return out
    if addend is not None:
        addend = _addend_for(addend, (M, N))
    if f == 0:
        g = glob.to(torch.float32).reshape(E, -1).contiguous()
        parts = g.shape[1]
        if config is None:
            with torch.cuda.device(x.device):
                if _cuda_experts(x, codes, scales, g, multiply, counts, transpose_b, addend, out):
                    return out
    else:
        g, parts = x, 1
    columns_first = False
    if config is None:
        config, columns_first = _rocm_config(x.device, fmt, M, E, transpose_b)
    BM, BN, BK, warps, stages = (config or _pick_packed_config(M, E, transpose_b))[:5]
    grid, order = _ordered((-(-M // BM) + min(E, M), -(-N // BN)), columns_first)
    half = f == 0 and _half_decode_pays(x.device, transpose_b, BM, NR, KC)
    with torch.cuda.device(x.device):
        _packed_grouped_mm_kernel[grid](
            x, codes.contiguous(), scales.contiguous(), g, out, counts.to(device = x.device, dtype = torch.int32).contiguous(),
            x if addend is None else addend,
            E, NR, KC, K, N, M, NR // parts, parts,
            x.stride(0), out.stride(0), 0 if addend is None else addend.stride(0),
            TRANS_B = bool(transpose_b), E_POW2 = 1 << (E - 1).bit_length(),
            BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, FMT = f, MULTIPLY = bool(multiply), HALF_DECODE = half,
            HAS_ADD = addend is not None, **order,
            num_warps = warps, num_stages = stages,
            enable_fp_fusion = True,
        )
    return out


_PACKED_AVAILABLE = {}


def packed_grouped_mm_mode():
    """UNSLOTH_PACKED_EXPERTS_FUSED: auto (default, fused below the row cutoff), 1 (always), 0 (dequantize)."""
    import os
    mode = os.environ.get("UNSLOTH_PACKED_EXPERTS_FUSED", "auto").strip().lower()
    return mode if mode in ("0", "1") else "auto"


_PACKED_MAX_ROWS = {}


def _packed_default_max_rows(capability):
    """Auto cutoff in rows per expert, measured with NVFP4 experts against dequantize + grouped GEMM."""
    capability = tuple(capability)
    if capability[0] == 12:
        return 192
    if capability in ((8, 6), (8, 7), (8, 9)):
        return 64
    return 32


# Cards measured on their own, NVFP4 experts only; other sm_89 cards differ.
_NVFP4_CARD_MAX_ROWS = {"NVIDIA GeForce RTX 4090": 192, "NVIDIA GeForce RTX 3090": 160, "NVIDIA GeForce RTX 3060": 160}


def packed_grouped_mm_max_rows(device = None, fmt = None):
    """Routed rows per expert below which auto runs the fused kernel."""
    import os
    value = os.environ.get("UNSLOTH_PACKED_EXPERTS_FUSED_MAX_ROWS")
    if value is not None:
        try:
            return max(int(value), 0)
        except ValueError:
            pass
    index = None
    if device is not None:
        index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    if is_rocm_torch(torch):
        return KERNEL_MAX_ROWS
    key = (index, fmt == "nvfp4")
    rows = _PACKED_MAX_ROWS.get(key)
    if rows is None:
        rows = _packed_default_max_rows(torch.cuda.get_device_capability(index))
        if fmt == "nvfp4":
            rows = _NVFP4_CARD_MAX_ROWS.get(torch.cuda.get_device_name(index), rows)
        _PACKED_MAX_ROWS[key] = rows
    return rows


def _packed_arch_supported(capability, triton_version):
    """On Triton 3.2 the kernels fault or abort the process, so the version is checked without a probe."""
    if tuple(capability) < (8, 0):
        return False
    try:
        major, minor = (int(v) for v in str(triton_version).split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= (3, 3)


def packed_grouped_mm_available(device, fmt, dtype = torch.bfloat16) -> bool:
    if fmt not in _PACKED_FORMATS or dtype not in (torch.bfloat16, torch.float16):
        return False
    if not _HAS_TRITON or _triton_too_old() or not torch.cuda.is_available():
        return False
    device = torch.device(device)
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if is_rocm_torch(torch) and not rocm_tiles_on(index):
        return False
    key = (index, fmt, dtype)
    ok = _PACKED_AVAILABLE.get(key)
    if ok is not None:
        return ok
    if not _packed_arch_supported(torch.cuda.get_device_capability(index), triton.__version__):
        _PACKED_AVAILABLE[key] = False
        return False
    try:
        # The probe syncs, and the capture query sees only the current device: check the operand's GPU too.
        if torch.cuda.is_current_stream_capturing():
            return False
        with torch.cuda.device(index):
            if torch.cuda.is_current_stream_capturing():
                return False
    except Exception:
        return False
    try:
        with torch.autocast("cuda", enabled = False), torch.no_grad():
            ok = _probe_packed(torch.device("cuda", index), fmt, dtype)
    except out_of_memory_errors():
        return False  # transient: dequantize this call, probe again on the next one
    except Exception as exception:
        import warnings
        warnings.warn(f"Unsloth: fused {fmt.upper()} grouped GEMM unavailable ({exception}); dequantizing instead.")
        ok = False
    _PACKED_AVAILABLE[key] = ok
    return ok


def _probe_packed(device, fmt, dtype):
    from unsloth_zoo import packed_experts as pe
    gen = torch.Generator(device = device).manual_seed(0)
    E, N, K = 3, 96, 160
    w = torch.randn((E, N, K), device = device, generator = gen)
    param = pe.quantize_experts_nvfp4(w, dtype) if fmt == "nvfp4" else pe.quantize_experts_mxfp8(w, dtype)
    scales, glob = param._companions()
    dense = param.dequantize(torch.float32, transpose = False)  # (E, N, K)
    counts = torch.tensor([5, 0, 19], dtype = torch.int32, device = device)
    rows = torch.repeat_interleave(torch.arange(E, device = device), counts.long())
    for transpose_b in (True, False):
        x = torch.randn((24, K if transpose_b else N), device = device, generator = gen).to(dtype)
        got = packed_grouped_mm(x, param.data, scales, glob, counts, fmt, transpose_b,
                                param.packed_global_mode == "multiply").float()
        weight = dense.to(dtype).float()[rows]
        weight = weight.transpose(1, 2) if transpose_b else weight
        want = torch.bmm(x.float().unsqueeze(1), weight).squeeze(1)
        if not torch.allclose(got, want, rtol = 1e-2, atol = 1e-2 * want.abs().max().item()):
            return False
    return True
