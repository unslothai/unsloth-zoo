# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""W8A16 grouped GEMM over frozen block-FP8 experts: tiles decode in the kernel to the whole-stack dequant's bits."""

__all__ = [
    "FP8_FUSED_STATS",
    "fp8_fused_enabled",
    "fp8_block_grouped_mm",
    "fp8_block_grouped_linear",
    "fp8_experts_as_packed",
    "fp8_block_base_and_lora",
    "fp8_fold_traces",
]

import logging
import os

import torch
from unsloth_zoo.rocm_build import is_rocm_torch

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

FP8_FUSED_STATS = {"fwd": 0, "dx": 0, "kept": 0, "fallback": 0, "lora_fold": 0}
FAILED_SHAPES = {}
FP8_ROW_SCALES = True  # read by unsloth's loader: stacks with block (1, K) run here

_FP8_DTYPE = getattr(torch, "float8_e4m3fn", None)


if triton is not None:

    @triton.jit
    def _fp8_block_grouped_kernel(
        A, W, S, C, COUNTS, A2, B2, ADDEND,
        E, N, K, K2, a2_scale,
        stride_am, stride_cm,
        stride_we, stride_wk, stride_wn,
        stride_se, stride_sk, stride_sn,
        stride_a2m, stride_b2e, stride_b2k, stride_b2n, stride_addm,
        E_POW2: tl.constexpr, BSK: tl.constexpr, BSN: tl.constexpr,  # num experts pow2 / scale block along K / N
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,  # tile M / N / K (BSK % BLOCK_K == 0)
        GROUP_M: tl.constexpr, EVEN_K: tl.constexpr,  # L2 row-tile group (0: 2D grid) / K % BLOCK_K == 0
        HAS_A2: tl.constexpr, BLOCK_K2: tl.constexpr,  # LoRA segment: C += a2_scale * A2 @ B2[e] / its K tile (K2 <= BLOCK_K2)
        SW_FP8: tl.constexpr = False,  # integer e4m3 decode: sm80 / sm86 have no fp8 convert
        HAS_ADD: tl.constexpr = False,  # add ADDEND [M, N] into fp32 acc before rounding
    ):
        # C[m, n] = sum_k A[m, k] * bf16(fp32(W[e, k, n]) * S[e, k // BSK, n // BSN]) for the rows m of expert e. W and
        # S are logical (E, K, N) views of the stored stacks (any strides), so forward and dX are the same kernel.
        # HAS_A2 folds a LoRA term into the same fp32 accumulator, as moe_lora_fold does for 16-bit stacks.
        if GROUP_M > 0:
            pid = tl.program_id(0)
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_pid_m = tl.num_programs(0) // num_pid_n
            width = GROUP_M * num_pid_n
            first_m = (pid // width) * GROUP_M
            size_m = tl.minimum(num_pid_m - first_m, GROUP_M)
            pid_m = first_m + (pid % width) % size_m
            pid_n = (pid % width) // size_m
        else:
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
        # Tile -> expert without a host sync: per-expert row tiles from the device counts, prefix-summed.
        e_offs = tl.arange(0, E_POW2)
        counts = tl.load(COUNTS + e_offs, mask = e_offs < E, other = 0).to(tl.int32)
        tiles = (counts + BLOCK_M - 1) // BLOCK_M
        tile_end = tl.cumsum(tiles, 0)
        e = tl.sum((tile_end <= pid_m).to(tl.int32), 0)
        if e >= E:
            return
        sel = e_offs == e
        row_end = tl.sum(tl.where(sel, tl.cumsum(counts, 0), 0), 0)
        row_start = row_end - tl.sum(tl.where(sel, counts, 0), 0)
        tile_start = tl.sum(tl.where(sel, tile_end - tiles, 0), 0)
        offs_m = row_start + (pid_m - tile_start) * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_m64 = offs_m.to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        e64 = e.to(tl.int64)
        w_base = W + e64 * stride_we
        # One scale row per K step (BLOCK_K divides BSK): the N blocks of this tile, as a [BLOCK_N] vector.
        s_base = S + e64 * stride_se + (offs_n // BSN).to(tl.int64) * stride_sn
        a_rows = A + offs_m64[:, None] * stride_am
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            if EVEN_K:
                a = tl.load(a_rows + offs_k[None, :], mask = mask_m[:, None], other = 0.0)
                q = tl.load(w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                            mask = mask_n[None, :], other = 0.0)
            else:
                mask_k = offs_k < K
                a = tl.load(a_rows + offs_k[None, :], mask = mask_m[:, None] & mask_k[None, :], other = 0.0)
                q = tl.load(w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                            mask = mask_k[:, None] & mask_n[None, :], other = 0.0)
            s = tl.load(s_base + (k0 // BSK) * stride_sk, mask = mask_n, other = 0.0)
            if SW_FP8:
                qi = q.to(tl.int32)
                ex = (qi >> 3) & 15
                mt = qi & 7
                bits = ((ex + 120) << 23) | (mt << 20)
                mag = tl.where(ex == 0, mt.to(tl.float32) * 0.001953125, bits.to(tl.float32, bitcast = True))
                qf = tl.where((qi & 128) != 0, -mag, mag)
            else:
                qf = q.to(tl.float32)
            # One fp32 product rounded once to the activation dtype: the whole-stack dequant's value.
            b = (qf * s[None, :]).to(A.dtype.element_ty)
            acc = tl.dot(a, b, acc)
        if HAS_A2:
            offs_k2 = tl.arange(0, BLOCK_K2)
            mask_k2 = offs_k2 < K2
            a2 = tl.load(A2 + offs_m64[:, None] * stride_a2m + offs_k2[None, :],
                         mask = mask_m[:, None] & mask_k2[None, :], other = 0.0)
            b2 = tl.load(B2 + e64 * stride_b2e + offs_k2[:, None] * stride_b2k + offs_n[None, :] * stride_b2n,
                         mask = mask_k2[:, None] & mask_n[None, :], other = 0.0)
            a2 = (a2.to(tl.float32) * a2_scale).to(b2.dtype)
            acc = tl.dot(a2, b2, acc)
        if HAS_ADD:
            acc += tl.load(ADDEND + offs_m64[:, None] * stride_addm + offs_n[None, :],
                           mask = mask_m[:, None] & mask_n[None, :], other = 0.0).to(tl.float32)
        c = C + offs_m64[:, None] * stride_cm + offs_n[None, :]
        tl.store(c, acc.to(C.dtype.element_ty), mask = mask_m[:, None] & mask_n[None, :])


def _min_capability():
    flag = os.environ.get("UNSLOTH_MOE_FP8_FUSED_SM80", "1").strip().lower()
    return (8, 9) if flag in ("0", "false", "off", "no") else (8, 0)


def fp8_fused_mode() -> str:
    mode = os.environ.get("UNSLOTH_MOE_FP8_FUSED", "auto").strip().lower()
    if mode in ("0", "false", "off", "no", "dequant"):
        return "0"
    return "auto"


def _pow2(n):
    return 1 << max(int(n) - 1, 0).bit_length()


# Fixed, never autotuned: configs that lower tl.dot differently round differently, so bits would vary by run.
_CONFIGS = {
    # (max rows per expert or None, (BLOCK_M, BLOCK_N, BLOCK_K, warps, stages, GROUP_M))
    "sm89": ((None, (64, 128, 128, 4, 3, 8)),),
    "sm120": ((32, (32, 128, 128, 4, 3, 0)), (None, (64, 128, 64, 4, 3, 8))),
    "sm90": ((32, (32, 128, 128, 4, 4, 0)), (None, (128, 128, 64, 8, 4, 8))),
    "sm80": ((None, (64, 128, 128, 4, 3, 8)),),
}
# Reorders tiles, never the bits. Slower at 31 to 75 MB per stack or with fewer rows than experts; faster from 128 MB.
_SM120_GROUP_BYTES = 100_000_000
_CAPABILITY = {}


def _capability(device):
    cap = _CAPABILITY.get(device.index)
    if cap is None:
        index = device.index if device.index is not None else torch.cuda.current_device()
        cap = _CAPABILITY[device.index] = tuple(torch.cuda.get_device_capability(index))
    return cap


def _family(device):
    major = _capability(device)[0]
    if major == 12:
        return "sm120"
    if major >= 9:
        return "sm90"
    return "sm89" if _capability(device) >= (8, 9) else "sm80"


def _config(M, E, N, K, BSK, device):
    rows = M / max(E, 1)
    table = _CONFIGS[_family(device)]
    cfg = table[-1][1]
    for hi, c in table:
        if hi is None or rows <= hi:
            cfg = c
            break
    BM, BN, BK, warps, stages, group_m = cfg
    if not group_m and table is _CONFIGS["sm120"] and E * N * K >= _SM120_GROUP_BYTES and not (type(M) is int and M < E):
        group_m = 8
    BN = max(16, min(BN, _pow2(N)))
    BK = max(16, min(BK, _pow2(K), BSK))
    while BSK % BK:
        BK //= 2
    return BM, BN, BK, warps, stages, group_m


def _logical(w, s, transpose_b):
    """(N, K, strides of W and S as logical (E, K, N)) for the stored (E, R, C) stack: transpose_b reduces over C."""
    if transpose_b:
        return (w.shape[1], w.shape[2], (w.stride(0), w.stride(2), w.stride(1)), (s.stride(0), s.stride(2), s.stride(1)))
    return (w.shape[2], w.shape[1], (w.stride(0), w.stride(1), w.stride(2)), (s.stride(0), s.stride(1), s.stride(2)))


def _row_scales_to_input(x, w, s, counts, transpose_b, block):
    """Per-K scales would force a K tile of 1: scale x by s / top in bf16 (fp16 would underflow), top a power of two."""
    E, R, C = w.shape
    K, per_k, per_n = (C, s.shape[2], s.shape[1]) if transpose_b else (R, s.shape[1], s.shape[2])
    if per_k != K or per_n != 1:
        return x, s, block
    rows = s.reshape(E, K).to(torch.float32)
    top = rows.amax(1, keepdim = True).clamp(min = torch.finfo(torch.float32).tiny)
    top = (top.view(torch.int32) & 0x7F800000).view(torch.float32)
    expert = torch.repeat_interleave(counts, output_size = x.shape[0])
    x = (x * (rows / top)[expert]).to(torch.bfloat16)
    return x, top[:, :, None].expand(E, -(-R // 128), -(-C // 128)).contiguous(), (128, 128)


def _launch(x, w, s, counts, out, transpose_b, block, launcher, lora_in = None, lora_w = None, scale = 1.0, addend = None):
    """out = x @ W[e]^T (transpose_b) or x @ W[e], plus scale * lora_in @ lora_w[e] or addend; rows sorted by expert."""
    E = w.shape[0]
    M = x.shape[0]
    N, K, sw, ss = _logical(w, s, transpose_b)
    br, bc = block
    BSK, BSN = (bc, br) if transpose_b else (br, bc)
    BM, BN, BK, warps, stages, group_m = _config(M, E, N, K, BSK, x.device)
    n_m = -(-M // BM) + torch.sym_min(E, M)
    n_n = -(-N // BN)
    grid = (n_m * n_n,) if group_m else (n_m, n_n)
    has_a2 = lora_in is not None
    has_add = addend is not None
    K2 = lora_in.shape[1] if has_a2 else 0
    sw_fp8 = _capability(x.device) < (8, 9)
    if sw_fp8:
        w = w.view(torch.uint8)
    launcher(_fp8_block_grouped_kernel)[grid](
        x, w, s, out, counts, lora_in if has_a2 else x, lora_w if has_a2 else x, addend if has_add else x,
        E, N, K, K2, float(scale),
        x.stride(0), out.stride(0),
        sw[0], sw[1], sw[2],
        ss[0], ss[1], ss[2],
        lora_in.stride(0) if has_a2 else 0, *(lora_w.stride() if has_a2 else (0, 0, 0)),
        addend.stride(0) if has_add else 0,
        E_POW2 = max(16, _pow2(E)), BSK = BSK, BSN = BSN,
        BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, GROUP_M = group_m, EVEN_K = K % BK == 0,
        HAS_A2 = has_a2, BLOCK_K2 = max(16, _pow2(K2)), SW_FP8 = sw_fp8, HAS_ADD = has_add,
        num_warps = warps, num_stages = stages, enable_fp_fusion = True,
    )
    return out


def _out_cols(w, transpose_b):
    return w.shape[1] if transpose_b else w.shape[2]


def _dequant_stack(w, s, block, dtype):
    """Whole-stack decode in torch, chunked by expert: bf16(fp32(code) * scale), (E, R, C)."""
    E, R, C = w.shape
    br, bc = block
    out = torch.empty((E, R, C), dtype = dtype, device = w.device)
    step = max(1, (1 << 26) // max(R * C, 1))
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        scale = s[e0:e1].float().repeat_interleave(br, dim = 1)[:, :R].repeat_interleave(bc, dim = 2)[:, :, :C]
        out[e0:e1] = (w[e0:e1].float() * scale).to(dtype)
    return out


def _fallback(x, w, s, counts, transpose_b, block, lora_in = None, lora_w = None, scale = 1.0, addend = None):
    from unsloth_zoo.temporary_patches.moe_utils import _grouped_mm_with_backward_fix
    dense = _dequant_stack(w, s, block, x.dtype)
    rhs = dense.transpose(-2, -1) if transpose_b else dense
    offsets = torch.cumsum(counts, dim = 0, dtype = torch.int32)
    with torch.no_grad():
        if lora_in is None and addend is None:
            return _grouped_mm_with_backward_fix(x.contiguous(), rhs, offsets)
        # One rounding, as in the kernel.
        out = torch.empty((x.shape[0], rhs.shape[-1]), dtype = x.dtype, device = x.device)
        ends = [0, *offsets.tolist()]
        for e, (start, end) in enumerate(zip(ends, ends[1:])):
            if start < end:
                acc = x[start:end].float() @ rhs[e].float()
                if lora_in is not None:
                    acc.add_(lora_in[start:end].float() @ lora_w[e].float(), alpha = float(scale))
                if addend is not None:
                    acc.add_(addend[start:end])
                out[start:end] = acc
    return out


def _passthrough_errors():
    try:
        from unsloth_zoo.temporary_patches.moe_triton_kernels import _autograd_control_flow_errors
        flow = _autograd_control_flow_errors()
    except ImportError:
        flow = ()
    return flow + (torch.cuda.OutOfMemoryError,)


def _failure_key(x, w, s, transpose_b, block, lora_in, addend = None):
    """Key on tile config and BLOCK_K2: a failing bucket or rank must not latch dequant for the whole stack."""
    N, K, _, _ = _logical(w, s, transpose_b)
    BSK = block[1] if transpose_b else block[0]
    K2 = lora_in.shape[1] if lora_in is not None else 0
    return (
        tuple(w.shape), tuple(s.shape), tuple(block), bool(transpose_b), x.dtype, str(x.device), lora_in is not None,
        _config(x.shape[0], w.shape[0], N, K, BSK, x.device), max(16, _pow2(K2)), addend is not None,
    )


def _on_cuda(x):
    return x.is_cuda


def _grouped_eager(x, w, s, counts, transpose_b, block, lora_in = None, lora_w = None, scale = 1.0, out_dtype = None, addend = None):
    x = x.contiguous()
    if lora_in is not None:
        lora_in = lora_in.contiguous()
    if addend is not None:
        addend = addend.contiguous()
    out = x.new_empty((x.shape[0], _out_cols(w, transpose_b)), dtype = out_dtype or x.dtype)
    if x.shape[0] == 0:
        return out
    if not _on_cuda(x):
        FP8_FUSED_STATS["fallback"] += 1
        return _fallback(x, w, s, counts, transpose_b, block, lora_in, lora_w, scale, addend).to(out.dtype)
    kx, ks, kblock = _row_scales_to_input(x, w, s, counts, transpose_b, block)
    key = _failure_key(kx, w, ks, transpose_b, kblock, lora_in, addend)
    if key in FAILED_SHAPES:
        FP8_FUSED_STATS["fallback"] += 1
        return _fallback(x, w, s, counts, transpose_b, block, lora_in, lora_w, scale, addend).to(out.dtype)
    try:
        with torch.cuda.device(x.device):
            _launch(kx, w, ks, counts, out, transpose_b, kblock, lambda kernel: kernel, lora_in, lora_w, scale, addend)
    except Exception as exc:
        if isinstance(exc, _passthrough_errors()):
            raise
        FAILED_SHAPES[key] = f"{type(exc).__name__}: {exc}"[:800]
        logger.warning(f"Unsloth: the FP8 W8A16 grouped GEMM failed for {key}; dequantizing instead: {FAILED_SHAPES[key]}")
        FP8_FUSED_STATS["fallback"] += 1
        return _fallback(x, w, s, counts, transpose_b, block, lora_in, lora_w, scale, addend).to(out.dtype)
    FP8_FUSED_STATS["fwd" if transpose_b else "dx"] += 1
    if lora_in is not None:
        FP8_FUSED_STATS["lora_fold"] += 1
    return out


# Custom op: torch.compile traces it (no graph break) and Inductor launches the same kernel.
_OP = None
if triton is not None:
    try:
        from torch.library import triton_op as _triton_op, wrap_triton as _wrap_triton

        @_triton_op("unsloth_zoo::fp8_block_grouped_mm_v1", mutates_args = ())
        def _fp8_block_grouped_mm_op(
            x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, counts: torch.Tensor,
            transpose_b: bool, block_r: int, block_c: int,
        ) -> torch.Tensor:
            out = torch.empty((x.shape[0], _out_cols(w, transpose_b)), dtype = x.dtype, device = x.device)
            x, s, block = _row_scales_to_input(x.contiguous(), w, s, counts, transpose_b, (block_r, block_c))
            return _launch(x, w, s, counts, out, transpose_b, block, _wrap_triton)

        def _op_setup(ctx, inputs, output):
            _, w, s, counts, transpose_b, block_r, block_c = inputs
            ctx.save_for_backward(w, s, counts)
            ctx.transpose_b, ctx.block = transpose_b, (block_r, block_c)

        def _op_backward(ctx, grad):
            w, s, counts = ctx.saved_tensors
            dx = None
            if ctx.needs_input_grad[0]:
                dx = torch.ops.unsloth_zoo.fp8_block_grouped_mm_v1(
                    grad.contiguous(), w, s, counts, not ctx.transpose_b, ctx.block[0], ctx.block[1],
                )
            return dx, None, None, None, None, None, None

        _fp8_block_grouped_mm_op.register_autograd(_op_backward, setup_context = _op_setup)
        _OP = torch.ops.unsloth_zoo.fp8_block_grouped_mm_v1.default
    except Exception:  # pragma: no cover
        _OP = None


def _register_add_op():
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.fp8_block_grouped_add_mm_v1.default
    except (AttributeError, RuntimeError):
        pass
    try:
        @torch.library.custom_op("unsloth_zoo::fp8_block_grouped_add_mm_v1", mutates_args = ())
        def fp8_block_grouped_add_mm_v1(
            addend: torch.Tensor, x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, counts: torch.Tensor,
            transpose_b: bool, block_r: int, block_c: int,
        ) -> torch.Tensor:
            with torch.no_grad():
                return _grouped_eager(x, w, s, counts, transpose_b, (block_r, block_c), addend = addend)

        @fp8_block_grouped_add_mm_v1.register_fake
        def _(addend, x, w, s, counts, transpose_b, block_r, block_c):
            return x.new_empty((x.shape[0], _out_cols(w, transpose_b)))

        def _add_setup(ctx, inputs, output):
            addend, _, w, s, counts, transpose_b, block_r, block_c = inputs
            ctx.save_for_backward(w, s, counts)
            ctx.transpose_b, ctx.block, ctx.add_dtype = transpose_b, (block_r, block_c), addend.dtype

        def _add_backward(ctx, grad):
            w, s, counts = ctx.saved_tensors
            dx = None
            if ctx.needs_input_grad[1]:
                g = grad.contiguous()
                if g.is_cuda and _OP is not None:
                    dx = torch.ops.unsloth_zoo.fp8_block_grouped_mm_v1(
                        g, w, s, counts, not ctx.transpose_b, ctx.block[0], ctx.block[1],
                    )
                else:
                    dx = fp8_block_grouped_mm(g, w, s, counts, not ctx.transpose_b, ctx.block)
            return (grad.to(ctx.add_dtype) if ctx.needs_input_grad[0] else None, dx, None, None, None, None, None, None)

        fp8_block_grouped_add_mm_v1.register_autograd(_add_backward, setup_context = _add_setup)
        return torch.ops.unsloth_zoo.fp8_block_grouped_add_mm_v1.default
    except Exception:  # pragma: no cover
        return None


_ADD_OP = _register_add_op()


class _Fp8BlockGroupedMM(torch.autograd.Function):
    """Eager twin of the custom op (skips its dispatch cost); backward is dX (+ d_addend), the experts are frozen."""

    @staticmethod
    def forward(ctx, x, w, s, counts, transpose_b, block, addend):
        ctx.save_for_backward(w, s, counts)
        ctx.transpose_b, ctx.block = transpose_b, block
        ctx.add_dtype = None if addend is None else addend.dtype
        return _grouped_eager(x, w, s, counts, transpose_b, block, addend = addend)

    @staticmethod
    def backward(ctx, grad):
        w, s, counts = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[0]:
            dx = _grouped_eager(grad, w, s, counts, not ctx.transpose_b, ctx.block)
        d_add = grad.to(ctx.add_dtype) if ctx.needs_input_grad[6] else None
        return dx, None, None, None, None, None, d_add


def fp8_block_grouped_mm(x, w, s, counts, transpose_b = True, block = (128, 128), addend = None):
    """x @ W[e]^T (transpose_b) or x @ W[e]; x rows must be sorted by expert, counts is int32 (E,)."""
    if addend is not None:
        if torch.compiler.is_compiling() and _ADD_OP is not None:
            return _ADD_OP(addend, x, w, s, counts, bool(transpose_b), int(block[0]), int(block[1]))
        if torch.is_grad_enabled() and (x.requires_grad or addend.requires_grad):
            return _Fp8BlockGroupedMM.apply(x, w, s, counts, bool(transpose_b), tuple(block), addend)
        return _grouped_eager(x, w, s, counts, bool(transpose_b), tuple(block), addend = addend)
    if torch.compiler.is_compiling() and _OP is not None and x.is_cuda:
        return _OP(x, w, s, counts, bool(transpose_b), int(block[0]), int(block[1]))
    if torch.is_grad_enabled() and x.requires_grad:
        return _Fp8BlockGroupedMM.apply(x, w, s, counts, bool(transpose_b), tuple(block), None)
    return _grouped_eager(x, w, s, counts, bool(transpose_b), tuple(block))


class _KeptBase(torch.autograd.Function):
    """Returns the first pass's base output, passed in a list so it is not an autograd input; backward is dX."""

    @staticmethod
    def forward(ctx, x, w, s, counts, transpose_b, block, box):
        ctx.save_for_backward(w, s, counts)
        ctx.transpose_b, ctx.block = transpose_b, block
        return box.pop()

    @staticmethod
    def backward(ctx, grad):
        w, s, counts = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[0]:
            dx = _grouped_eager(grad, w, s, counts, not ctx.transpose_b, ctx.block)
        return dx, None, None, None, None, None, None


def fp8_block_grouped_linear(inputs, param, counts, transpose_b, keep_slot = None, proj = None, addend = None):
    """In an Unsloth checkpoint (keep_slot) the no-grad first pass keeps its output and the replay reuses it."""
    w = param.data.view(_FP8_DTYPE)
    s = param.packed_scales
    if s.device != w.device:
        s = param.packed_scales = s.to(w.device)
    counts = counts.to(device = inputs.device, dtype = torch.int32)
    block = tuple(param.packed_block)
    if addend is not None:
        return fp8_block_grouped_mm(inputs, w, s, counts, transpose_b, block, addend = addend)
    # Not under torch's non-reentrant checkpoint (grad_forward): its recompute must save what its forward saved.
    if keep_slot is not None and not torch.compiler.is_compiling() and not getattr(keep_slot.frame, "grad_forward", False):
        if keep_slot.replaying and torch.is_grad_enabled():
            base = keep_slot.take(proj, inputs.shape[0], inputs.dtype, inputs.device)
            if base is not None:
                FP8_FUSED_STATS["kept"] += 1
                if inputs.requires_grad:
                    return _KeptBase.apply(inputs, w, s, counts, bool(transpose_b), block, [base])
                return base
        out = fp8_block_grouped_mm(inputs, w, s, counts, transpose_b, block)
        if not keep_slot.replaying and not torch.is_grad_enabled():
            keep_slot.store(proj, out)
        return out
    return fp8_block_grouped_mm(inputs, w, s, counts, transpose_b, block)


def _register_fold_op():
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    if os.environ.get("UNSLOTH_MOE_FP8_COMPILE", "1").strip().lower() in ("0", "false", "off", "no"):
        return None
    try:
        return torch.ops.unsloth_zoo.fp8_block_lora_fold_v1.default
    except (AttributeError, RuntimeError):
        pass
    try:
        @torch.library.custom_op("unsloth_zoo::fp8_block_lora_fold_v1", mutates_args = ())
        def fp8_block_lora_fold_v1(
            x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, counts: torch.Tensor, lora_in: torch.Tensor,
            lora_w: torch.Tensor, scale: float, transpose_b: bool, block_r: int, block_c: int,
        ) -> torch.Tensor:
            return _grouped_eager(x, w, s, counts, transpose_b, (block_r, block_c), lora_in, lora_w, scale)

        @fp8_block_lora_fold_v1.register_fake
        def _(x, w, s, counts, lora_in, lora_w, scale, transpose_b, block_r, block_c):
            return x.new_empty((x.shape[0], lora_w.shape[-1]))

        return torch.ops.unsloth_zoo.fp8_block_lora_fold_v1.default
    except Exception:
        return None


_FOLD_OP = _register_fold_op()


def fp8_fold_traces() -> bool:
    return _FOLD_OP is not None and _OP is not None


def _fold(x, w, s, counts, transpose_b, block, lora_in, lora_w, scale):
    if torch.compiler.is_compiling():
        return _FOLD_OP(x, w, s, counts, lora_in, lora_w, float(scale), transpose_b, int(block[0]), int(block[1]))
    return _grouped_eager(x, w, s, counts, transpose_b, block, lora_in, lora_w, scale)


class _Fp8LoraFold(torch.autograd.Function):
    """Y = X @ W^T + s (X @ A) @ B; dX = dY @ W + s (dY @ B^T) @ A^T, dA = s X^T (dY @ B^T), dB = s (X @ A)^T dY."""

    @staticmethod
    def forward(ctx, inputs, first, second, w, s, counts, offsets, transpose_b, block, scaling, base_box = None):
        from unsloth_zoo.temporary_patches.moe_lora_fold import _rank_mm
        x = inputs.contiguous()
        t = _rank_mm(x, first, offsets)
        with torch.no_grad():
            if base_box is not None:
                from unsloth_zoo.temporary_patches.moe_grouped_fp16 import generic_lora_accumulate_
                base = base_box.pop()
                keep = base_box.pop() if base_box else False
                dst = torch.empty_like(base) if keep else base
                out = generic_lora_accumulate_(dst, t, second, offsets, scaling, base = base if keep else None)
            else:
                out = _fold(x, w, s, counts, transpose_b, block, t, second, scaling)
        need_x, need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        ctx.save_for_backward(
            x if need_a else None, t if need_b else None, first if (need_x or need_a) else None,
            second if (need_x or need_a) else None, w, s, counts, offsets,
        )
        ctx.transpose_b, ctx.block, ctx.scaling = transpose_b, block, scaling
        return out

    @staticmethod
    def backward(ctx, grad):
        from unsloth_zoo.temporary_patches.moe_lora_fold import _rank_mm, _wgrad
        x, t, first, second, w, s, counts, offsets = ctx.saved_tensors
        need_x, need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        sc = ctx.scaling
        g = grad.contiguous()
        if torch.is_grad_enabled():
            # create_graph=True needs differentiable pieces.
            from unsloth_zoo.temporary_patches import moe_utils as mu
            u = mu._grouped_mm_eager(g, second.transpose(-2, -1), offsets) if (need_x or need_a) else None
            gx = ga = gb = None
            if need_x:
                gx = fp8_block_grouped_mm(g, w, s, counts, not ctx.transpose_b, ctx.block) \
                    + mu._grouped_mm_eager(u, first.transpose(-2, -1), offsets) * sc
            if need_a:
                ga = mu._grouped_mm_fp16_wgrad_eager(x, u, offsets) * sc
            if need_b:
                gb = mu._grouped_mm_fp16_wgrad_eager(t, g, offsets) * sc
            return gx, ga, gb, None, None, None, None, None, None, None, None
        gx = ga = gb = None
        with torch.no_grad():
            u = _rank_mm(g, second.transpose(-2, -1), offsets) if (need_x or need_a) else None
            if need_x:
                gx = _fold(g, w, s, counts, not ctx.transpose_b, ctx.block, u, first.transpose(-2, -1), sc)
            if need_a:
                ga = _wgrad(x, u, offsets).mul_(sc)
            if need_b:
                gb = _wgrad(t, g, offsets).mul_(sc)
        return gx, ga, gb, None, None, None, None, None, None, None, None


def _fold_lora(inputs, lora, traces = False):
    """(first, second, scaling) ready for the folded kernel, or None (the separated LoRA path applies)."""
    if lora is None or (torch.compiler.is_compiling() and (_FOLD_OP is None or not traces)):
        return None
    try:
        from unsloth_zoo.temporary_patches.moe_lora_fold import lora_fold_enabled, _prepare_lora
    except ImportError:
        return None
    if not lora_fold_enabled():
        return None
    first, second, _ = lora
    if not all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in (first, second)):
        return None
    if first.dim() != 3 or second.dim() != 3 or first.shape[1] != inputs.shape[1] or second.shape[1] != first.shape[2]:
        return None
    if first.device != inputs.device or second.device != inputs.device or first.shape[2] > 128:
        return None
    return _prepare_lora(inputs, lora)


def fp8_block_base_and_lora(inputs, param, counts, offsets, transpose_b, lora, keep_slot = None, proj = None):
    """(output, LoRA still to add): the LoRA is folded into the kernel when it can be, else joined before rounding."""
    prepared = _fold_lora(inputs, lora, traces = getattr(param, "_unsloth_fold_in_trace", False))
    if prepared is None:
        if lora is not None and not _keeps_base(keep_slot, inputs, _out_cols(param, transpose_b)):
            from unsloth_zoo.temporary_patches.moe_utils import _lora_joins_packed_base, _separated_lora_delta
            if _lora_joins_packed_base(inputs):
                addend = _separated_lora_delta(inputs, lora, offsets)
                return fp8_block_grouped_linear(inputs, param, counts, transpose_b, addend = addend), None
        return fp8_block_grouped_linear(inputs, param, counts, transpose_b, keep_slot = keep_slot, proj = proj), lora
    first, second, scaling = prepared
    w = param.data.view(_FP8_DTYPE)
    s = param.packed_scales
    if s.device != w.device:
        s = param.packed_scales = s.to(w.device)
    counts = counts.to(device = inputs.device, dtype = torch.int32)
    block = tuple(param.packed_block)
    base_box = _keep_then_fold(inputs, w, s, counts, bool(transpose_b), block, keep_slot, proj)
    out = _Fp8LoraFold.apply(
        inputs, first, second, w, s, counts, offsets, bool(transpose_b), block, scaling, base_box,
    )
    return out, None


def fp8_keep_fold_enabled() -> bool:
    return os.environ.get("UNSLOTH_MOE_FP8_KEEP_FOLD", "1").strip().lower() not in ("0", "false", "off", "no")


def _keeps_base(keep_slot, inputs, cols) -> bool:
    """The checkpoint keeps the product without the LoRA for its replay: that saves a product, so the LoRA stays beside it."""
    if keep_slot is None or torch.compiler.is_compiling() or getattr(keep_slot.frame, "grad_forward", False):
        return False
    from unsloth_zoo.temporary_patches.moe_gc_keep_base import keep_base_budget_bytes
    return inputs.shape[0] * cols * inputs.element_size() <= keep_base_budget_bytes(inputs.device)


def _keep_then_fold(inputs, w, s, counts, transpose_b, block, keep_slot, proj):
    if not fp8_keep_fold_enabled() or not _keeps_base(keep_slot, inputs, _out_cols(w, transpose_b)):
        return None
    grad = torch.is_grad_enabled()
    if keep_slot.replaying != grad:
        return None
    if keep_slot.replaying:
        base = keep_slot.take(proj, inputs.shape[0], inputs.dtype, inputs.device)
        if base is None:
            with torch.no_grad():
                base = _grouped_eager(inputs, w, s, counts, transpose_b, block)
        else:
            FP8_FUSED_STATS["kept"] += 1
        return [False, base]
    base = _grouped_eager(inputs, w, s, counts, transpose_b, block)
    keep_slot.store(proj, base)
    return [True, base]


_AVAILABLE = {}


def _triton_too_old(capability):
    # Triton 3.0 and, on sm_100 / sm_120, Triton 3.2 abort the process at compile, past any try / except.
    try:
        major, minor = (int(v) for v in triton.__version__.split(".")[:2])
    except Exception:
        return False
    return (major, minor) < ((3, 3) if capability[0] >= 10 else (3, 1))


def _probe(device):
    gen = torch.Generator(device = device).manual_seed(0)
    E, R, C, block = 3, 256, 384, (128, 128)
    w = (torch.randn(E, R, C, device = device, generator = gen) * 0.5).to(_FP8_DTYPE)
    s = torch.rand(E, 2, 3, device = device, generator = gen) * 0.02 + 0.001
    counts = torch.tensor([5, 0, 19], dtype = torch.int32, device = device)
    rows = torch.repeat_interleave(torch.arange(E, device = device), counts.long())
    dense = _dequant_stack(w, s, block, torch.bfloat16).float()
    x = torch.randn(24, C, device = device, generator = gen).to(torch.bfloat16)
    got = _grouped_eager(x, w, s, counts, True, block).float()
    want = torch.bmm(x.float().unsqueeze(1), dense[rows].transpose(1, 2)).squeeze(1)
    g = torch.randn(24, R, device = device, generator = gen).to(torch.bfloat16)
    got_t = _grouped_eager(g, w, s, counts, False, block).float()
    want_t = torch.bmm(g.float().unsqueeze(1), dense[rows]).squeeze(1)
    return bool(
        torch.allclose(got, want, rtol = 2e-2, atol = 2e-2 * want.abs().max().item())
        and torch.allclose(got_t, want_t, rtol = 2e-2, atol = 2e-2 * want_t.abs().max().item())
    )


def fp8_fused_enabled(device) -> bool:
    if fp8_fused_mode() == "0" or triton is None or _FP8_DTYPE is None:
        return False
    if getattr(device, "type", None) != "cuda" or is_rocm_torch(torch):
        return False
    key = str(device)
    ok = _AVAILABLE.get(key)
    if ok is not None:
        return ok
    ok = False
    try:
        if _capability(device) < _min_capability() or _triton_too_old(_capability(device)):
            ok = False
        elif torch.cuda.is_current_stream_capturing():
            return False  # the self-check syncs: decide on the next uncaptured call
        else:
            before = dict(FP8_FUSED_STATS)
            with torch.cuda.device(device), torch.autocast(device.type, enabled = False), torch.no_grad():
                ok = _probe(device)
            FP8_FUSED_STATS.update(before)
    except torch.cuda.OutOfMemoryError:
        return False  # transient: dequantize this call, probe again on the next one
    except Exception as exc:
        logger.warning(f"Unsloth: FP8 W8A16 grouped GEMM unavailable ({type(exc).__name__}: {exc}); dequantizing instead.")
        ok = False
    _AVAILABLE[key] = ok
    return ok


def _block_of(weight, scale, block):
    """(rows, cols) block size of a 3-D stack: the attached block_size, else inferred from the scale grid."""
    E, R, C = weight.shape
    p, q = scale.shape[1], scale.shape[2]
    if block is not None and len(block) == 2:
        br, bc = int(block[0]), int(block[1])
    else:
        br, bc = -(-R // max(p, 1)), -(-C // max(q, 1))
    if p != -(-R // br) or q != -(-C // bc):
        return None
    return br, bc


def _stack_view(module, name, cache):
    from unsloth_zoo.temporary_patches.moe_utils_fp8 import _get_moe_weight_and_quant_info
    weight, scale, kind = _get_moe_weight_and_quant_info(module, name)
    if (
        not isinstance(weight, torch.Tensor) or weight.dtype != _FP8_DTYPE or weight.dim() != 3
        # FP8Experts allocates codes with requires_grad=True: under grad, trainable stacks keep the dequant path.
        or (weight.requires_grad and torch.is_grad_enabled())
        or not weight.is_contiguous() or weight.device.type != "cuda"
        or kind != "weight_scale_inv" or not isinstance(scale, torch.Tensor) or scale.dim() != 3
        or scale.shape[0] != weight.shape[0] or not scale.dtype.is_floating_point
        or scale.device != weight.device
    ):
        return None
    E, R, C = weight.shape
    # The kernel indexes one expert's (R, C) codes in int32.
    if R * C >= 2**31:
        return None
    block = _block_of(weight, scale, getattr(weight, "block_size", None) or getattr(scale, "block_size", None))
    if block is None or min(block) < 16 or block[0] % 16 or block[1] % 16:
        return None
    # _version: an in-place copy_ / load_state_dict keeps the storage but must drop the converted scales.
    key = (name, weight.data_ptr(), scale.data_ptr(), tuple(weight.shape), weight._version, scale._version, block)
    view = cache.get(key)
    if view is None:
        from unsloth_zoo.packed_experts import Fp8BlockExpertParam
        with torch.inference_mode(False), torch.no_grad():
            s = scale.detach().to(torch.float32).contiguous()
            view = Fp8BlockExpertParam(weight.detach().view(torch.uint8), packed_scales = s, packed_block = block)
        for stale in [k for k in cache if k[0] == name]:
            cache.pop(stale, None)
        cache[key] = view
    return view


def fp8_experts_as_packed(module, hidden_states):
    """(gate_up, down) Fp8BlockExpertParam views of frozen block-FP8 experts, or None when off or unsupported."""
    if fp8_fused_mode() == "0" or torch.compiler.is_compiling():
        return None
    from unsloth_zoo.temporary_patches.moe_utils import moe_compute_dtype
    if moe_compute_dtype(hidden_states) != torch.bfloat16:
        return None
    cache = module.__dict__.setdefault("_unsloth_fp8_block_views", {})
    views = []
    for name in ("gate_up_proj", "down_proj"):
        view = _stack_view(module, name, cache)
        if view is None:
            return None
        views.append(view)
    if not fp8_fused_enabled(views[0].device):
        return None
    return tuple(views)
