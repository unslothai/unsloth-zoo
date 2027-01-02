# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Fused `hidden @ lm_head.T` + token CE / log-probs, computed one row chunk of logits at a time."""

__all__ = [
    "fused_linear_cross_entropy",
    "fused_linear_logprobs",
    "fused_linear_jsd",
    "fused_linear_rows",
    "CALLS",
]

from contextvars import ContextVar
import functools
import math
import os
import sys
import threading
import warnings
import weakref
import torch
from typing import Optional

from unsloth_zoo.rocm_build import is_rocm_torch
from unsloth_zoo.out_of_memory import is_out_of_memory, out_of_memory_errors
from unsloth_zoo.rocm_gemm_ktail import spare_rows, token_parts

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = os.environ.get("TRITON_INTERPRET", "0") != "1"
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


_TRITON = os.environ.get("UNSLOTH_FUSED_LINEAR_TRITON", "1") != "0"
_FORWARD_GRAD = os.environ.get("UNSLOTH_LOGPROB_FORWARD_GRAD", "1") != "0"
# 1: fp32 logits where fp32-out GEMM is fast; 2: half logits + exact fp32 target logit; 0: half logits.
_ACCURACY = os.environ.get("UNSLOTH_LOGPROB_FP32_LOGITS", "1")
_U_FP32 = os.environ.get("UNSLOTH_LOGPROB_U_FP32", "0") == "1"
# An fp32 forward with a half backward gives wrong gradients: both passes must read this flag.
_RECOMPUTE_FP32 = os.environ.get("UNSLOTH_FUSED_LINEAR_RECOMPUTE_FP32", "1") != "0"
# Restores each block's top two logits to fp32: plain half logits under an fp32 lse give worse gradients.
_BWD_EXACT_TOP = os.environ.get("UNSLOTH_FUSED_LINEAR_BWD_EXACT_TOP", "1") != "0"
_SINGLE_MIN_COLS = max(int(_env_float("UNSLOTH_FUSED_LINEAR_SINGLE_MIN_COLS", 8192)), 0)
# 128 not 2048: frequent tokens cluster at low ids, so wide blocks give 3x worse gradients.
_TOP_COLS = 1 << max(int(math.log2(max(int(_env_float("UNSLOTH_FUSED_LINEAR_TOP_COLS", 128)), 16))), 4)
_CHUNK_GB = _env_float("UNSLOTH_LOGPROB_CHUNK_GB", 2.0)
# Fewer than 512 rows starve the K = vocab GEMM.
_MIN_LOGITS = 512 * 151936
_MIN_ROWS = int(_env_float("UNSLOTH_FUSED_LINEAR_MIN_ROWS", 0))
_MAX_ROWS = max(int(_env_float("UNSLOTH_FUSED_LINEAR_MAX_ROWS", 4096)), 1)
_BLOCK = int(_env_float("UNSLOTH_FUSED_LINEAR_BLOCK", 4096))
_SPLIT_COLS = max(int(_env_float("UNSLOTH_FUSED_LINEAR_SPLIT_COLS", 16384)), 0)
# Must be a multiple of 16, or chunked and vocab-tiled passes of one row differ in the last bit.
_SPLIT_COLS = -(-_SPLIT_COLS // 16) * 16
_SPLIT_BLOCK = max(int(_env_float("UNSLOTH_FUSED_LINEAR_SPLIT_BLOCK", 2048)), 16)
# ROCm: small tiles are faster on gfx1151.
_HIP_TILES = is_rocm_torch(torch)
_BWD_ROWS = max(int(_env_float("UNSLOTH_FUSED_LINEAR_BWD_ROWS", 1024 if _HIP_TILES else 4096)), 1)
_BWD_TILE_BYTES = max(int(_env_float("UNSLOTH_FUSED_LINEAR_BWD_TILE_MB", 8 if _HIP_TILES else 256) * 1024**2), 1)
_HALF = (torch.float16, torch.bfloat16)
# Frozen CUDA head: tiled forward gradient; no-grad makes the same calls, so policy == reference bitwise.
_FLASH = os.environ.get("UNSLOTH_FUSED_LINEAR_FLASH", "1") != "0"
_FLASH_TILE = os.environ.get("UNSLOTH_FUSED_LINEAR_FLASH_TILE", "1") != "0"
# Measured-faster arches only: a T4 (sm75) lost up to 13%.
_FLASH_TILE_ARCHS = frozenset(((8, 6), (8, 9), (12, 0)))
_FLASH_MIN_ROWS = (max(int(_env_float("UNSLOTH_FUSED_LINEAR_FLASH_MIN_ROWS", 0)), 0)
                   if os.environ.get("UNSLOTH_FUSED_LINEAR_FLASH_MIN_ROWS") is not None else None)
_SMALL_CARD_BYTES = 24.5 * 1024**3


def _flash_min_rows(device):
    """Per device, so a policy pass and its reference always take the same route."""
    if _FLASH_MIN_ROWS is not None:
        return _FLASH_MIN_ROWS
    return _flash_min_rows_auto(device)


@functools.cache
def _flash_min_rows_auto(device):
    if device.type != "cuda" or _IS_HIP:
        return 4096
    try:
        total = torch.cuda.get_device_properties(device).total_memory
    except Exception:
        return 4096
    return 0 if total <= _SMALL_CARD_BYTES else 4096
_FWD_TILE_COLS = (max(int(_env_float("UNSLOTH_FUSED_LINEAR_FWD_TILE_COLS", 0)), 0)
                  if os.environ.get("UNSLOTH_FUSED_LINEAR_FWD_TILE_COLS") is not None else None)
_IS_HIP = is_rocm_torch(torch)
# Bump the suffix on any schema / backward change: Inductor / AOTAutograd caches key on neither.
_LP_OP = "fused_linear_logprobs_v7"
_LP_BWD_OP = "fused_linear_logprobs_bwd_v4"
_CE_OP = "fused_linear_ce_v2"

CALLS = {"ce": 0, "logprobs": 0, "logprobs_bwd": 0, "triton": 0, "torch": 0, "tiled": 0, "exact_top": 0,
         "bwd_single": 0, "flash": 0, "flash_tile": 0}


_ROOM, _FULL, _SHRINKING = {}, {}, set()
_ENOUGH_ROOM = 256 * 1024**2
_LEAST_ROOM = 32 * 1024**2
# Chunks over the whole vocabulary lose far more speed below this than tiles of it do (T4: 4 to 5 times at 32 MiB).
_LEAST_WIDE_ROOM = 128 * 1024**2


def _budget_bytes(device):
    """Asked again while small: the first loss may see a full card. Below _ENOUGH_ROOM, powers of two keep chunks equal."""
    have, most = _ROOM.get(device, 0), int(_CHUNK_GB * 1024**3)
    if have >= min(_ENOUGH_ROOM, most) or device in _SHRINKING or _FULL.get(device, 0) > 1:
        return have
    try:
        from unsloth_zoo.memory_budget import _loss_target_gb

        free = float(_loss_target_gb(device, _LEAST_ROOM / 1024**3))
    except Exception:
        free = 0.0
    gb = min(_CHUNK_GB, free) if free > 0 else _CHUNK_GB
    room = max(int(gb * 1024**3), 1)
    if room < min(_ENOUGH_ROOM, most):
        room = 1 << (room.bit_length() - 1)
    _ROOM[device] = max(have, room)
    return _ROOM[device]


def _wide_room(device):
    room = _budget_bytes(device)
    if device in _FULL or device in _SHRINKING or getattr(device, "type", None) != "cuda":
        return room
    return max(room, min(_LEAST_WIDE_ROOM, int(_CHUNK_GB * 1024**3)))


def _forget_room():
    _ROOM.clear()
    _FULL.clear()
    _SHRINKING.clear()


_budget_bytes.cache_clear = _forget_room


def _less_room(device):
    room = min(_wide_room(device), 1024**3)
    if room < 8 * 1024**2:
        return False
    _ROOM[device] = room // 4
    _SHRINKING.add(device)
    return True


@functools.cache
def _flash_ce_ok(device):
    # CE chunks beat the tiled pass on Turing, but not in little memory.
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


def _pow2(x):
    return 1 << max(int(math.ceil(math.log2(max(x, 1)))), 0)


def fused_linear_rows(n_rows, hidden_size, vocab_size, bytes_per_logit = 4, device = None):
    """Power of two at or below `n_rows * hidden / vocab`, clamped; rounding up doubles the transient."""
    rows = _pow2(n_rows * hidden_size / max(vocab_size, 1))
    if rows > n_rows * hidden_size / max(vocab_size, 1):
        rows //= 2
    min_rows = _MIN_ROWS
    if min_rows <= 0:
        min_rows = _pow2(_MIN_LOGITS / max(vocab_size, 1))
        if min_rows > _MIN_LOGITS / max(vocab_size, 1):
            min_rows //= 2
        min_rows = min(max(min_rows, 512), _MAX_ROWS)
    rows = min(max(rows, min_rows), _MAX_ROWS)
    cap = _wide_room(device) // max(vocab_size * bytes_per_logit, 1)
    rows = min(rows, max(cap, 2))
    return max(min(rows, max(n_rows, 1)), 1)


def _bytes_per_logit(fp32_logits, compute_dtype):
    return 4 if fp32_logits else compute_dtype.itemsize


def _chunk_rows(rows, n_rows, hidden_size, vocab_size, bytes_per_logit, device):
    # rows > 0 sets the chunk, rows < 0 caps the automatic one at -rows, 0 is automatic.
    if rows > 0:
        return rows
    auto = fused_linear_rows(n_rows, hidden_size, vocab_size, bytes_per_logit, device)
    return min(auto, -rows) if rows < 0 else auto


@functools.cache
def _fp32_out_ok(device, dtype = torch.float16):
    # bf16 only on sm >= 80 (a T4 raises).
    try:
        a = torch.ones((8, 8), device = device, dtype = dtype)
        return torch.mm(a, a, out_dtype = torch.float32).dtype == torch.float32
    except out_of_memory_errors():
        raise
    except Exception:
        return False


def _logits_mode(device, dtype = torch.float16):
    if device.type != "cuda":
        return False, False
    if _ACCURACY == "0":
        return False, False
    if _ACCURACY == "2":
        return False, True
    if _IS_HIP or not _fp32_out_ok(device, dtype):
        return False, False
    return True, False


def _exact_lpt(device, dtype):
    # Static because the fake uses it: True iff _logits_mode picks the exact target logit.
    return device.type == "cuda" and _ACCURACY == "2" and dtype in _HALF


def _capturing(x):
    # is_current_stream_capturing reads the current device's stream: ask on x's device.
    if not x.is_cuda:
        return False
    index = x.device.index
    if index is None or index == torch.cuda.current_device():
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(index):
        return torch.cuda.is_current_stream_capturing()


def _half_mm_bounded(a, b):
    """fp16 a @ b in fp32 that cannot overflow: |(a @ b)[i, j]| <= ||a[i]||_1 * max|b|."""
    # Reductions without an |a| / |b| temporary (b is a full head slice).
    bound = torch.linalg.vector_norm(a, 1, dim = -1, keepdim = True, dtype = torch.float32) * \
        torch.linalg.vector_norm(b, math.inf, dtype = torch.float32)
    scale = torch.exp2(torch.floor(torch.log2(32768.0 / bound.clamp_min(1e-30)))).clamp_(min = 2.0 ** -38, max = 1.0)
    if not _capturing(a):
        # Scaling a row down can flush small entries below fp16 subnormals, so take an exact fp32 GEMM.
        if bool((scale < 1.0).any()):
            return torch.mm(a.float(), b.float())
        return (a @ b).float()
    # A scale below 2^-24 rounds to 0 in fp16, so apply it as two power-of-two factors.
    s1 = scale.clamp(min = 2.0 ** -14)
    a = a * s1.to(a.dtype)
    a.mul_((scale / s1).to(a.dtype))
    return (a @ b).float().div_(scale)


def _mm_fp32(a, b, out = None):
    """a @ b with an fp32 result."""
    if a.is_cuda and a.dtype in _HALF:
        if not _IS_HIP and _fp32_out_ok(a.device, a.dtype):
            return torch.mm(a, b, out_dtype = torch.float32, out = out) if out is not None \
                else torch.mm(a, b, out_dtype = torch.float32)
        if a.dtype == torch.bfloat16:
            r = (a @ b).float()
        elif _IS_HIP:
            r = _half_mm_bounded(a, b)
        else:
            # An fp16 result can pass 65504 (scaled forward gradient), so upcast.
            r = torch.mm(a.float(), b.float())
    else:
        r = a.float() @ b.float() if a.dtype != torch.float64 else a @ b
    if out is not None:
        out.copy_(r)
        return out
    return r


def _addmm_fp32(acc, a, b, alpha = 1.0):
    if acc.dtype == torch.float32 and a.is_cuda and a.dtype in _HALF:
        if not _IS_HIP and _fp32_out_ok(a.device, a.dtype):
            if alpha == 1.0:
                torch.addmm(acc, a, b, out_dtype = torch.float32, out = acc)
            else:
                torch.addmm(acc, a, b, out_dtype = torch.float32, out = acc, alpha = alpha)
        elif a.dtype == torch.bfloat16:
            acc.add_(a @ b, alpha = alpha)
        elif _IS_HIP:
            acc.add_(_half_mm_bounded(a, b), alpha = alpha)
        else:
            # fp16 partials can pass 65504 before cancelling in acc.
            acc.addmm_(a.float(), b.float(), alpha = alpha)
        return
    if acc.dtype == a.dtype:
        acc.addmm_(a, b, alpha = alpha)
    else:
        acc.add_(a.to(acc.dtype) @ b.to(acc.dtype), alpha = alpha)


if _HAS_TRITON:

    try:
        # 2 sigmoid(2u) - 1 cancels for small u.
        from triton.language.extra import libdevice as _libdevice

        @triton.jit
        def _fl_tanh(x):
            return _libdevice.tanh(x)

        @triton.jit
        def _fl_expm1(x):
            return _libdevice.expm1(x)

        @triton.jit
        def _fl_log1p(x):
            return _libdevice.log1p(x)
    except Exception:
        @triton.jit
        def _fl_tanh(x):
            return 2.0 * tl.sigmoid(2.0 * x) - 1.0

        # Kahan's forms: exact to an ulp for tiny x with tl.exp / tl.log only.
        @triton.jit
        def _fl_expm1(x):
            u = tl.exp(x)
            um1 = u - 1.0
            return tl.where(u == 1.0, x, tl.where(um1 == -1.0, -1.0, um1 * (x / tl.log(tl.where(u == 1.0, 2.0, u)))))

        @triton.jit
        def _fl_log1p(x):
            u = 1.0 + x
            return tl.where(u == 1.0, x, tl.log(u) * (x / tl.where(u == 1.0, 1.0, u - 1.0)))

    @triton.jit
    def _fl_nll(zt, m, so):
        # lse - zt as softplus(log(so) + m - zt): exact past the fp32 cliff, never negative (arXiv 2610.31642).
        r = tl.log(so) + m - zt
        return tl.maximum(r, 0.0) + _fl_log1p(tl.exp(-tl.abs(r)))

    @triton.jit
    def _fl_transform(x, scale, cap, HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr):  # logit scale / tanh softcap
        d = tl.full(x.shape, 1.0, tl.float32)
        if HAS_SCALE:
            x = x * scale
            d = d * scale
        if HAS_CAP:
            t = _fl_tanh(x / cap)
            x = cap * t
            d = d * (1.0 - t * t)
        return x, d

    @triton.jit
    def _fl_block_others(x_row, bias_ptr, bstart, n_end, tgt, m, inv_t, scale, cap, cols,
                         HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr):  # bias / logit scale / tanh softcap
        # sum_{j != tgt} exp(z_j - m) over the block at bstart: the sweep leaves the target's block out (a scalar choice
        # per block, no per-element mask) and this re-read adds the rest back.
        offs = bstart + cols
        ok = offs < n_end
        x = tl.load(x_row + offs, mask = ok, other = 0.0).to(tl.float32)
        if HAS_BIAS:
            x += tl.load(bias_ptr + offs, mask = ok, other = 0.0).to(tl.float32)
        x, _d = _fl_transform(x, scale, cap, HAS_SCALE, HAS_CAP)
        z = tl.where(ok & (offs != tgt), x * inv_t, -float("inf"))
        return tl.sum(tl.exp(z - m), axis = 0)

    @triton.jit
    def _fl_row_stats(row, valid, zt, m, so, a, exact_ptr, logp_ptr, lse_ptr, ent_ptr, lpt_ptr, inv_t, scale, cap,
                      HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr, HAS_EXACT: tl.constexpr, WANT_ENT: tl.constexpr):  # scale / softcap / exact target logit / entropy
        # so excludes the target; lse must match the logits the gradient reads (mixing in the exact target logit biases
        # gradients); lpt = log p_t of those logits, logp unless HAS_EXACT; backward uses 1 - p_t = -expm1(lpt).
        s = so + tl.where(valid, tl.exp(zt - m), 0.0)
        tl.store(lse_ptr + row, m + tl.log(s))
        nll = _fl_nll(zt, m, so)
        lpt = tl.where(valid, -nll, 0.0)
        if HAS_EXACT:
            xe = tl.load(exact_ptr + row).to(tl.float32)
            xe, _d = _fl_transform(xe, scale, cap, HAS_SCALE, HAS_CAP)
            tl.store(logp_ptr + row, tl.where(valid, -_fl_nll(xe * inv_t, m, so), 0.0))
            tl.store(lpt_ptr + row, lpt)
        else:
            tl.store(logp_ptr + row, lpt)
        if WANT_ENT:
            # log s = lse - m, which is nll when the target is the max (log(s) reads 0 past the cliff).
            log_s = tl.where(valid & (zt >= m), nll, tl.log(s))
            tl.store(ent_ptr + row, log_s - a / s)
        return s

    @triton.jit
    def _fl_top1_logits(x, z, ok, TOP1_ROUND: tl.constexpr):  # argmax logits: 0 fp32 / 1 bf16 / 2 fp16
        # TRL's argmax reads the model's half logits: fp32 GEMM output rounded once, ties to the first column.
        if TOP1_ROUND == 1:
            return tl.where(ok, x.to(tl.bfloat16).to(tl.float32), -float("inf"))
        elif TOP1_ROUND == 2:
            return tl.where(ok, x.to(tl.float16).to(tl.float32), -float("inf"))
        else:
            return z

    @triton.jit
    def _fl_forward_kernel(
        x_ptr, x_stride, n_cols,
        tgt_ptr, exact_ptr, bias_ptr,
        logp_ptr, lse_ptr, ent_ptr, sum_ptr, lssp_ptr, top1_ptr, lpt_ptr,
        inv_t, scale, cap,
        HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr, HAS_EXACT: tl.constexpr,  # bias / scale / softcap / exact target logit
        WANT_ENT: tl.constexpr, WANT_SUM: tl.constexpr, WANT_LSSP: tl.constexpr, WANT_TOP1: tl.constexpr,  # outputs: entropy / logit sum / log sum p^2 / argmax
        TOP1_ROUND: tl.constexpr, BLOCK: tl.constexpr,  # argmax reads logits as 0 fp32 / 1 bf16 / 2 fp16, vocab cols per loop step
    ):
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * x_stride
        cols = tl.arange(0, BLOCK)
        tgt = tl.load(tgt_ptr + row).to(tl.int64)
        valid = (tgt >= 0) & (tgt < n_cols)
        tgt_c = tl.where(valid, tgt, 0)

        m = tl.full((), -float("inf"), tl.float32)
        s = tl.zeros((), tl.float32)
        a = tl.zeros((), tl.float32)
        q = tl.zeros((), tl.float32)
        tot = tl.zeros((), tl.float32)
        best = tl.full((), -float("inf"), tl.float32)
        best_i = tl.zeros((), tl.int64)
        sb = tl.zeros((), tl.float32)
        for start in range(0, n_cols, BLOCK):
            offs = start + cols
            ok = offs < n_cols
            x = tl.load(x_row + offs, mask = ok, other = 0.0).to(tl.float32)
            if HAS_BIAS:
                x += tl.load(bias_ptr + offs, mask = ok, other = 0.0).to(tl.float32)
            x, _d = _fl_transform(x, scale, cap, HAS_SCALE, HAS_CAP)
            if WANT_SUM:
                tot += tl.sum(tl.where(ok, x, 0.0), axis = 0)
            z = tl.where(ok, x * inv_t, -float("inf"))
            bm = tl.max(z, axis = 0)
            if WANT_TOP1:
                zr = _fl_top1_logits(x, z, ok, TOP1_ROUND)
                br = tl.max(zr, axis = 0)
                bi = tl.argmax(zr, axis = 0).to(tl.int64) + start
                take = br > best
                best_i = tl.where(take, bi, best_i)
                best = tl.where(take, br, best)
            m_new = tl.maximum(m, bm)
            # Only -inf logits so far leave m_new = -inf, and exp(-inf + inf) is NaN.
            m_e = tl.where(m_new > -float("inf"), m_new, 0.0)
            r = tl.exp(m - m_e)
            e = tl.exp(z - m_e)
            if WANT_ENT:
                shift = tl.where(s + sb > 0, (m - m_new) * (s + sb), 0.0)
                # p = 0 times a clamped log p is 0, not 0 * -inf (a tl.where on z moves the split kernel's last bit).
                lz = tl.maximum(z - m_e, -3.4028234663852886e38)
                a = r * (a + shift) + tl.sum(tl.where(ok, e * lz, 0.0), axis = 0)
            if WANT_LSSP:
                q = q * r * r + tl.sum(e * e, axis = 0)
            # s skips the target's block (sb holds it); its other classes are added back after the sweep.
            es = tl.sum(e, axis = 0)
            inb = valid & (tgt >= start) & (tgt < start + BLOCK)
            s = s * r + tl.where(inb, 0.0, es)
            sb = sb * r + tl.where(inb, es, 0.0)
            m = m_new

        if valid:
            s += _fl_block_others(x_row, bias_ptr, (tgt // BLOCK) * BLOCK, n_cols, tgt, m, inv_t, scale, cap, cols,
                                  HAS_BIAS, HAS_SCALE, HAS_CAP)
        xt = tl.load(x_row + tgt_c).to(tl.float32)
        if HAS_BIAS:
            xt += tl.load(bias_ptr + tgt_c).to(tl.float32)
        xt, _dt = _fl_transform(xt, scale, cap, HAS_SCALE, HAS_CAP)
        zt = xt * inv_t
        s = _fl_row_stats(row, valid, zt, m, s, a, exact_ptr, logp_ptr, lse_ptr, ent_ptr, lpt_ptr, inv_t, scale, cap,
                          HAS_SCALE, HAS_CAP, HAS_EXACT, WANT_ENT)
        if WANT_SUM:
            tl.store(sum_ptr + row, tot)
        if WANT_LSSP:
            tl.store(lssp_ptr + row, tl.log(q) - 2.0 * tl.log(s))
        if WANT_TOP1:
            tl.store(top1_ptr + row, (best_i == tgt) & valid)


    @triton.jit(do_not_specialize = ("n_rows", "stride_k", "split0",))
    def _fl_partial_kernel(
        x_ptr, x_stride, n_cols, n_rows, split_cols, stride_k, col0, split0, bias_ptr, tgt_ptr, part_ptr,
        inv_t, scale, cap, top_ptr, top_stride,
        HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr,  # bias / logit scale / tanh softcap
        WANT_ENT: tl.constexpr, WANT_SUM: tl.constexpr, WANT_LSSP: tl.constexpr, WANT_TOP1: tl.constexpr,  # outputs: entropy / logit sum / log sum p^2 / argmax
        WANT_TGT: tl.constexpr, WANT_BLOCK_TOP: tl.constexpr, SUB: tl.constexpr, BLOCK: tl.constexpr,  # target logit / per-group top2 / top2 group width / cols per step
        TOP1_ROUND: tl.constexpr,  # argmax on logits rounded to 0 fp32 / 1 bf16 / 2 fp16
    ):
        # Split width depends only on the vocabulary, so row statistics do not depend on chunk size; WANT_BLOCK_TOP
        # writes the two largest z of each SUB-aligned column group k to top_ptr[row, 2k + {0, 1}].
        row = tl.program_id(0).to(tl.int64)
        split = tl.program_id(1).to(tl.int64)
        x_row = x_ptr + row * x_stride
        cols = tl.arange(0, BLOCK)
        c0 = split * split_cols
        c1 = tl.minimum(c0 + split_cols, n_cols)
        m = tl.full((), -float("inf"), tl.float32)
        s = tl.zeros((), tl.float32)
        a = tl.zeros((), tl.float32)
        q = tl.zeros((), tl.float32)
        tot = tl.zeros((), tl.float32)
        best = tl.full((), -float("inf"), tl.float32)
        best_i = tl.zeros((), tl.int64)
        tgt = tl.load(tgt_ptr + row).to(tl.int64) - col0
        here = (tgt >= c0) & (tgt < c1)
        sb = tl.zeros((), tl.float32)
        for start in range(c0, c1, BLOCK):
            offs = start + cols
            ok = offs < c1
            x = tl.load(x_row + offs, mask = ok, other = 0.0).to(tl.float32)
            if HAS_BIAS:
                x += tl.load(bias_ptr + offs, mask = ok, other = 0.0).to(tl.float32)
            x, _d = _fl_transform(x, scale, cap, HAS_SCALE, HAS_CAP)
            if WANT_SUM:
                tot += tl.sum(tl.where(ok, x, 0.0), axis = 0)
            z = tl.where(ok, x * inv_t, -float("inf"))
            bm = tl.max(z, axis = 0)
            if WANT_BLOCK_TOP:
                zg = tl.reshape(z, (BLOCK // SUB, SUB))
                t1 = tl.max(zg, axis = 1)
                # Drop one max position only: tied maxima (repeated or zero-initialised head rows) keep t2 == t1.
                i1 = tl.argmax(zg, axis = 1)
                t2 = tl.max(tl.where(tl.arange(0, SUB)[None, :] == i1[:, None], -float("inf"), zg), axis = 1)
                k = tl.arange(0, BLOCK // SUB)
                tp = top_ptr + row * top_stride + ((start + col0) // SUB + k) * 2
                kok = start + k * SUB < c1
                tl.store(tp, t1, mask = kok)
                tl.store(tp + 1, t2, mask = kok)
            if WANT_TOP1:
                zr = _fl_top1_logits(x, z, ok, TOP1_ROUND)
                br = tl.max(zr, axis = 0)
                bi = tl.argmax(zr, axis = 0).to(tl.int64) + start + col0
                take = br > best
                best_i = tl.where(take, bi, best_i)
                best = tl.where(take, br, best)
            m_new = tl.maximum(m, bm)
            # Only -inf logits so far leave m_new = -inf, and exp(-inf + inf) is NaN.
            m_e = tl.where(m_new > -float("inf"), m_new, 0.0)
            r = tl.exp(m - m_e)
            e = tl.exp(z - m_e)
            if WANT_ENT:
                shift = tl.where(s + sb > 0, (m - m_new) * (s + sb), 0.0)
                # p = 0 times a clamped log p is 0, not 0 * -inf (a tl.where on z moves the split kernel's last bit).
                lz = tl.maximum(z - m_e, -3.4028234663852886e38)
                a = r * (a + shift) + tl.sum(tl.where(ok, e * lz, 0.0), axis = 0)
            if WANT_LSSP:
                q = q * r * r + tl.sum(e * e, axis = 0)
            es = tl.sum(e, axis = 0)
            # here: a split narrower than BLOCK must not drop a target that lies past its end.
            inb = here & (tgt >= start) & (tgt < start + BLOCK)
            s = s * r + tl.where(inb, 0.0, es)
            sb = sb * r + tl.where(inb, es, 0.0)
            m = m_new
        if here:
            # A -inf target in an all -inf split: m = -inf, its other logits add 0.
            m_o = tl.where(m > -float("inf"), m, 0.0)
            s += _fl_block_others(x_row, bias_ptr, c0 + ((tgt - c0) // BLOCK) * BLOCK, c1, tgt, m_o, inv_t, scale, cap,
                                  cols, HAS_BIAS, HAS_SCALE, HAS_CAP)
        # part[k, split, row]: m, s without the target, a, q, tot, best, best_i (as float), target logit
        p = part_ptr + (split0 + split) * n_rows + row
        if WANT_TGT:
            if here:
                xt = tl.load(x_row + tgt).to(tl.float32)
                if HAS_BIAS:
                    xt += tl.load(bias_ptr + tgt).to(tl.float32)
                xt, _dt = _fl_transform(xt, scale, cap, HAS_SCALE, HAS_CAP)
                tl.store(p + 7 * stride_k, xt)
        tl.store(p, m)
        tl.store(p + stride_k, s)
        if WANT_ENT:
            tl.store(p + 2 * stride_k, a)
        if WANT_LSSP:
            tl.store(p + 3 * stride_k, q)
        if WANT_SUM:
            tl.store(p + 4 * stride_k, tot)
        if WANT_TOP1:
            tl.store(p + 5 * stride_k, best)
            tl.store(p + 6 * stride_k, best_i.to(tl.float32))

    @triton.jit(do_not_specialize = ("n_rows", "stride_k",))
    def _fl_combine_kernel(
        x_ptr, x_stride, n_cols, n_rows, n_splits, stride_k, split_cols, part_ptr,
        tgt_ptr, exact_ptr, bias_ptr,
        logp_ptr, lse_ptr, ent_ptr, sum_ptr, lssp_ptr, top1_ptr, lpt_ptr,
        inv_t, scale, cap,
        HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr, HAS_EXACT: tl.constexpr,  # bias / scale / softcap / exact target logit
        WANT_ENT: tl.constexpr, WANT_SUM: tl.constexpr, WANT_LSSP: tl.constexpr, WANT_TOP1: tl.constexpr,  # outputs: entropy / logit sum / log sum p^2 / argmax
        HAS_TGT: tl.constexpr, SPLITS: tl.constexpr,  # has targets / vocab splits pow2
    ):
        row = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, SPLITS)
        okk = k < n_splits
        p = part_ptr + k.to(tl.int64) * n_rows + row
        ms = tl.load(p, mask = okk, other = -float("inf"))
        m = tl.max(ms, axis = 0)
        w = tl.where(okk, tl.exp(ms - m), 0.0)
        ss = tl.load(p + stride_k, mask = okk, other = 0.0)
        s = tl.sum(ss * w, axis = 0)
        tgt = tl.load(tgt_ptr + row).to(tl.int64)
        valid = (tgt >= 0) & (tgt < n_cols)
        tgt_c = tl.where(valid, tgt, 0)
        if HAS_TGT:
            xt = tl.load(part_ptr + 7 * stride_k + (tgt_c // split_cols) * n_rows + row)
        else:
            xt = tl.load(x_ptr + row * x_stride + tgt_c).to(tl.float32)
            if HAS_BIAS:
                xt += tl.load(bias_ptr + tgt_c).to(tl.float32)
            xt, _d = _fl_transform(xt, scale, cap, HAS_SCALE, HAS_CAP)
        zt = xt * inv_t
        a = 0.0
        if WANT_ENT:
            # The (ms - m) * ss shift uses each split's full sum: add the target back to its own split.
            aa = tl.load(p + 2 * stride_k, mask = okk, other = 0.0)
            st = tl.where(valid & (k == tgt_c // split_cols) & (ms > -float("inf")), tl.exp(zt - ms), 0.0)
            # An all -inf split (ms = -inf, w = ss = 0) shifts by 0, not -inf * 0.
            dm = tl.where(ms > -float("inf"), ms - m, 0.0)
            a = tl.sum(w * (aa + tl.where(okk, dm * (ss + st), 0.0)), axis = 0)
        s = _fl_row_stats(row, valid, zt, m, s, a, exact_ptr, logp_ptr, lse_ptr, ent_ptr, lpt_ptr, inv_t, scale, cap,
                          HAS_SCALE, HAS_CAP, HAS_EXACT, WANT_ENT)
        if WANT_SUM:
            tl.store(sum_ptr + row, tl.sum(tl.load(p + 4 * stride_k, mask = okk, other = 0.0), axis = 0))
        if WANT_LSSP:
            qq = tl.load(p + 3 * stride_k, mask = okk, other = 0.0)
            q = tl.sum(qq * w * w, axis = 0)
            tl.store(lssp_ptr + row, tl.log(q) - 2.0 * tl.log(s))
        if WANT_TOP1:
            bb = tl.load(p + 5 * stride_k, mask = okk, other = -float("inf"))
            bi = tl.load(p + 6 * stride_k, mask = okk, other = 0.0)
            top = tl.max(bb, axis = 0)
            # Ties go to the earliest column, as torch.argmax.
            first = tl.min(tl.where(bb == top, bi, float(2 ** 30)), axis = 0)
            tl.store(top1_ptr + row, (first.to(tl.int64) == tgt) & valid)

    @triton.jit
    def _fl_backward_kernel(
        x_ptr, x_stride, dz_ptr, dz_stride, n_cols, col0, n_total,
        tgt_ptr, bias_ptr, lse_ptr, ent_ptr, g_ptr, g_stride, ge_ptr, lpt_ptr,
        inv_t, scale, cap, smooth_keep, smooth_each, top_ptr, top_stride,
        HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr, HAS_ENT_GRAD: tl.constexpr,  # bias / scale / softcap / entropy grad
        ALIASED: tl.constexpr, HAS_TOP: tl.constexpr, SUB: tl.constexpr, BLOCK: tl.constexpr,  # dz aliases x / top2 fixup / top2 group width / cols
    ):
        # dz = g * (keep * onehot + each - p) - ge * p * (z - lse + H); with HAS_TOP (half x) each SUB group's two
        # largest z take fp32 forward values (ties in half take their mean); target column takes forward log p_t, since
        # 1 - p_t = -expm1(lpt) (exp(z_t - lse) rounds to 1).
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * x_stride
        dz_row = dz_ptr + row * dz_stride
        cols = tl.arange(0, BLOCK)
        tgt = tl.load(tgt_ptr + row).to(tl.int64)
        valid = (tgt >= 0) & (tgt < n_total)
        lse = tl.load(lse_ptr + row)
        g = tl.where(valid, tl.load(g_ptr + row * g_stride).to(tl.float32), 0.0)
        lpt = tl.load(lpt_ptr + row)
        pt = tl.exp(lpt)
        ct = g * ((smooth_keep + smooth_each - 1.0) - _fl_expm1(lpt))
        if HAS_ENT_GRAD:
            ge = tl.where(valid, tl.load(ge_ptr + row).to(tl.float32), 0.0)
            ent = tl.load(ent_ptr + row)
            ct -= ge * pt * (lpt + ent)
            # -inf target: no entropy term. It is its own product because selecting ct would move FMAs.
            ct = tl.where(lpt == -float("inf"), g * (smooth_keep + smooth_each), ct)
        for start in range(0, n_cols, BLOCK):
            offs = start + cols
            ok = offs < n_cols
            x = tl.load(x_row + offs, mask = ok, other = 0.0).to(tl.float32)
            if ALIASED:
                # dz aliases x: all loads land before any store.
                tl.debug_barrier()
            if HAS_BIAS:
                x += tl.load(bias_ptr + offs, mask = ok, other = 0.0).to(tl.float32)
            x, d = _fl_transform(x, scale, cap, HAS_SCALE, HAS_CAP)
            z = x * inv_t
            if HAS_TOP:
                k = tl.arange(0, BLOCK // SUB)
                kok = start + k * SUB < n_cols
                tp = top_ptr + row * top_stride + ((col0 + start) // SUB + k) * 2
                t1 = tl.load(tp, mask = kok, other = 0.0)[:, None]
                t2 = tl.load(tp + 1, mask = kok, other = 0.0)[:, None]
                zg = tl.reshape(tl.where(ok, z, -float("inf")), (BLOCK // SUB, SUB))
                h1 = tl.max(zg, axis = 1)[:, None]
                is1 = zg == h1
                one = (tl.sum(is1.to(tl.int32), axis = 1) == 1)[:, None]
                h2 = tl.max(tl.where(is1, -float("inf"), zg), axis = 1)[:, None]
                zg = tl.where(is1, tl.where(one, t1, 0.5 * (t1 + t2)), tl.where(one & (zg == h2), t2, zg))
                z = tl.where(ok, tl.reshape(zg, (BLOCK,)), z)
            p = tl.exp(z - lse)
            dz = g * (smooth_each - p)
            if HAS_ENT_GRAD:
                dz -= ge * p * (z - lse + ent)
                # -inf logit (p = 0): no entropy grad. Its own product: selecting the pre-update dz moves FMAs.
                dz = tl.where(z == -float("inf"), g * smooth_each, dz)
            dz = tl.where(offs + col0 == tgt, ct, dz)
            dz = dz * inv_t * d
            tl.store(dz_row + offs, dz.to(dz_ptr.dtype.element_ty), mask = ok)


    @triton.jit(do_not_specialize = ("n_rows", "split0", "stride_k"))
    def _fl_flash_tile_kernel(
        x_ptr, x_stride, p_ptr, p_stride, n_cols, n_rows, col0, split0, stride_k, part_ptr, tgt_ptr,
        m_ptr, acc_ptr, acc_stride, H, inv_t, gscale,
        WANT_ENT: tl.constexpr,  # metric entropy in addition to log p
        BLOCK: tl.constexpr, BLOCK_H: tl.constexpr,  # same reduction width as partial, hidden rescale tile
    ):
        # One full 16K split. Keep its eight groups of logits until the row max is known.
        row = tl.program_id(0).to(tl.int64)
        x_row = x_ptr + row * x_stride
        cols = tl.arange(0, BLOCK)
        tgt = tl.load(tgt_ptr + row).to(tl.int64) - col0
        here = (tgt >= 0) & (tgt < 8 * BLOCK)
        m = tl.full((), -float("inf"), tl.float32)
        s = tl.zeros((), tl.float32)
        a = tl.zeros((), tl.float32)
        sb = tl.zeros((), tl.float32)
        values = ()
        for j in tl.static_range(8):
            x = tl.load(x_row + j * BLOCK + cols).to(tl.float32)
            values += (x,)
            # Always true here: the mask keeps partial's multiply rounding when temperature != 1.
            ok = j * BLOCK + cols < n_cols
            z = tl.where(ok, x * inv_t, -float("inf"))
            m_new = tl.maximum(m, tl.max(z, axis = 0))
            m_e = tl.where(m_new > -float("inf"), m_new, 0.0)
            r = tl.exp(m - m_e)
            e = tl.exp(z - m_e)
            if WANT_ENT:
                shift = tl.where(s + sb > 0, (m - m_new) * (s + sb), 0.0)
                lz = tl.maximum(z - m_e, -3.4028234663852886e38)
                a = r * (a + shift) + tl.sum(tl.where(ok, e * lz, 0.0), axis = 0)
            es = tl.sum(e, axis = 0)
            inb = (tgt >= j * BLOCK) & (tgt < (j + 1) * BLOCK)
            s = s * r + tl.where(inb, 0.0, es)
            sb = sb * r + tl.where(inb, es, 0.0)
            m = m_new
        p = part_ptr + split0.to(tl.int64) * n_rows + row
        if here:
            m_o = tl.where(m > -float("inf"), m, 0.0)
            s += _fl_block_others(x_row, x_row, (tgt // BLOCK) * BLOCK, 8 * BLOCK, tgt, m_o, inv_t,
                                  1.0, 1.0, cols, False, False, False)
            tl.store(p + 7 * stride_k, tl.load(x_row + tgt))
        tl.store(p, m)
        tl.store(p + stride_k, s)
        if WANT_ENT:
            tl.store(p + 2 * stride_k, a)
        m_old = tl.load(m_ptr + row)
        m_run = tl.maximum(m_old, m)
        if (m_run > m_old) & (m_old > -float("inf")):
            r = tl.exp(m_old - m_run)
            hc = tl.arange(0, BLOCK_H)
            for hs in range(0, H, BLOCK_H):
                ho = hs + hc
                ac = acc_ptr + row * acc_stride + ho
                tl.store(ac, tl.load(ac, mask = ho < H, other = 0.0) * r, mask = ho < H)
        # p aliases x. Finish the target reread and every warp's m_old load before either overwrite.
        tl.debug_barrier()
        tl.store(m_ptr + row, m_run)
        p_row = p_ptr + row * p_stride
        c = inv_t * gscale
        for j in tl.static_range(8):
            offs = j * BLOCK + cols
            # Retain flash_p's fused subtraction even if the compiler reuses the rounded z from above.
            e = tl.exp(tl.fma(values[j], inv_t, -m_run)) * c
            # Four-wide stores keep partial's reduction layout, so the sums match bit for bit.
            tl.store(tl.max_contiguous(p_row + offs, 4), tl.where(offs == tgt, 0.0, e).to(p_ptr.dtype.element_ty))

    @triton.jit(do_not_specialize = ("n_rows", "split0", "stride_k",))
    def _fl_flash_p_kernel(
        x_ptr, x_stride, p_ptr, p_stride, n_cols, n_rows, col0, split0, n_splits, stride_k, part_ptr,
        tgt_ptr, bias_ptr, m_ptr, acc_ptr, acc_stride, H,
        inv_t, scale, cap, gscale,
        HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr, SPLITS: tl.constexpr,  # bias / scale / softcap / vocab splits pow2
        BLOCK: tl.constexpr, BLOCK_H: tl.constexpr,  # vocab cols per step / hidden cols per step
    ):
        # p overwrites the tile in place (half view of x); target column zeroed, its term is added exactly later.
        row = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, SPLITS)
        ms = tl.load(part_ptr + (split0 + k).to(tl.int64) * n_rows + row, mask = k < n_splits, other = -float("inf"))
        m_old = tl.load(m_ptr + row)
        m_new = tl.maximum(m_old, tl.max(ms, axis = 0))
        if (m_new > m_old) & (m_old > -float("inf")):
            r = tl.exp(m_old - m_new)
            hc = tl.arange(0, BLOCK_H)
            for hs in range(0, H, BLOCK_H):
                ho = hs + hc
                a = tl.load(acc_ptr + row * acc_stride + ho, mask = ho < H, other = 0.0)
                tl.store(acc_ptr + row * acc_stride + ho, a * r, mask = ho < H)
        x_row = x_ptr + row * x_stride
        p_row = p_ptr + row * p_stride
        tgt = tl.load(tgt_ptr + row).to(tl.int64) - col0
        cols = tl.arange(0, BLOCK)
        c = inv_t * gscale
        for start in range(0, n_cols, BLOCK):
            offs = start + cols
            ok = offs < n_cols
            x = tl.load(x_row + offs, mask = ok, other = 0.0).to(tl.float32)
            tl.debug_barrier()
            if HAS_BIAS:
                x += tl.load(bias_ptr + offs, mask = ok, other = 0.0).to(tl.float32)
            x, d = _fl_transform(x, scale, cap, HAS_SCALE, HAS_CAP)
            e = tl.exp(x * inv_t - m_new) * c * d
            e = tl.where(offs == tgt, 0.0, e)
            tl.store(p_row + offs, e.to(p_ptr.dtype.element_ty), mask = ok)
        # Every warp has read m_old before it is replaced.
        tl.debug_barrier()
        tl.store(m_ptr + row, m_new)

    @triton.jit(do_not_specialize = ("n_rows", "stride_k",))
    def _fl_flash_u_kernel(
        acc_ptr, acc_stride, w_ptr, w_stride, w_stride_h, u_ptr, u_stride, map_ptr, row0, H, n_rows, stride_k, split_cols,
        part_ptr, tgt_ptr, logp_ptr, lse_ptr, m_ptr, g_ptr,
        inv_t, scale, cap, inv_gscale,
        HAS_SCALE: tl.constexpr, HAS_CAP: tl.constexpr, HAS_MAP: tl.constexpr, HAS_G: tl.constexpr,  # scale / softcap / row map / grad scalar
        BLOCK_H: tl.constexpr,  # hidden cols per step
    ):
        # u = inv_t d_t (1 - p_t) w_t - sum_{j != t} p_j inv_t d_j w_j; target term in fp32, the rest from acc.
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(tgt_ptr + row).to(tl.int64)
        xt = tl.load(part_ptr + 7 * stride_k + (tgt // split_cols) * n_rows + row)
        dt = 1.0
        if HAS_SCALE:
            dt = scale
        if HAS_CAP:
            tt = xt / cap
            dt = dt * (1.0 - tt * tt)
        ct = -inv_t * dt * _fl_expm1(tl.load(logp_ptr + row))
        r = tl.exp(tl.load(m_ptr + row) - tl.load(lse_ptr + row)) * inv_gscale
        if HAS_G:
            g = tl.load(g_ptr)
            ct = ct * g
            r = r * g
        if HAS_MAP:
            out = tl.load(map_ptr + row).to(tl.int64)
        else:
            out = row0 + row
        hc = tl.arange(0, BLOCK_H)
        for hs in range(0, H, BLOCK_H):
            ho = hs + hc
            ok = ho < H
            w = tl.load(w_ptr + tgt * w_stride + ho * w_stride_h, mask = ok, other = 0.0).to(tl.float32)
            a = tl.load(acc_ptr + row * acc_stride + ho, mask = ok, other = 0.0)
            tl.store(u_ptr + out * u_stride + ho, (ct * w - a * r).to(u_ptr.dtype.element_ty), mask = ok)

    # n stays specialised: without the % 16 hint the loads and stores lose vectorisation.
    @triton.jit
    def _fl_scale_kernel(x_ptr, g_ptr, out_ptr, n, cols, PER_ROW: tl.constexpr, BLOCK: tl.constexpr):  # per-row grad vs scalar / elements per program
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < n
        x = tl.load(x_ptr + offs, mask = ok, other = 0.0).to(tl.float32)
        if PER_ROW:
            g = tl.load(g_ptr + offs // cols, mask = ok, other = 0.0)
        else:
            g = tl.load(g_ptr)
        tl.store(out_ptr + offs, (x * g).to(out_ptr.dtype.element_ty), mask = ok)


    # GKD generalized JSD over two heads' fp32 logits [R, V]; the grid is (rows, vocab blocks).
    @triton.jit
    def _fl_jsd_load(s_ptr, t_ptr, row, cols, ok, stride, s_scale, s_cap, t_scale, t_cap, inv_t,
                     S_SCALE: tl.constexpr, S_CAP: tl.constexpr, T_SCALE: tl.constexpr, T_CAP: tl.constexpr):  # student scale / cap, teacher scale / cap
        base = row.to(tl.int64) * stride
        s = tl.load(s_ptr + base + cols, mask = ok, other = 0.0).to(tl.float32)
        t = tl.load(t_ptr + base + cols, mask = ok, other = 0.0).to(tl.float32)
        s, ds = _fl_transform(s, s_scale, s_cap, S_SCALE, S_CAP)
        t, _ = _fl_transform(t, t_scale, t_cap, T_SCALE, T_CAP)
        return s * inv_t, t * inv_t, ds

    @triton.jit
    def _fl_jsd_stats_kernel(s_ptr, t_ptr, stride, V, stat_ptr, NB, s_scale, s_cap, t_scale, t_cap, inv_t,
                             S_SCALE: tl.constexpr, S_CAP: tl.constexpr, T_SCALE: tl.constexpr,  # student scale / cap, teacher scale
                             T_CAP: tl.constexpr, BLOCK: tl.constexpr):  # teacher cap / vocab cols per block
        # Per block: maxima, sums of exp(x - max), first student argmax js, and both sums without column js.
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK + tl.arange(0, BLOCK)
        ok = cols < V
        s, t, _ = _fl_jsd_load(s_ptr, t_ptr, row, cols, ok, stride, s_scale, s_cap, t_scale, t_cap, inv_t,
                               S_SCALE, S_CAP, T_SCALE, T_CAP)
        s = tl.where(ok, s, -float("inf"))
        t = tl.where(ok, t, -float("inf"))
        ms, js = tl.max(s, 0, return_indices = True, return_indices_tie_break_left = True)
        mt = tl.max(t, 0)
        # A block of only -inf logits (masked vocabulary rows): exponent reference 0, so its sums are 0, not NaN.
        es = tl.exp(s - tl.where(ms > -float("inf"), ms, 0.0))
        et = tl.exp(t - tl.where(mt > -float("inf"), mt, 0.0))
        off = tl.arange(0, BLOCK) != js
        ls, lt, s_off, t_off = tl.reduce((es, et, tl.where(off, es, 0.0), tl.where(off, et, 0.0)), 0, _fl_add4)
        o = stat_ptr + (row.to(tl.int64) * NB + blk) * 7
        tl.store(o, ms)
        tl.store(o + 1, ls)
        tl.store(o + 2, mt)
        tl.store(o + 3, lt)
        tl.store(o + 4, (blk * BLOCK + js).to(tl.float32))
        tl.store(o + 5, s_off)
        tl.store(o + 6, t_off)

    @triton.jit
    def _fl_add4(a0, a1, a2, a3, b0, b1, b2, b3):
        return a0 + b0, a1 + b1, a2 + b2, a3 + b3

    @triton.jit
    def _fl_log1p_neg(x):
        # log1p(-x) for x in [0, 0.5]: 2 atanh(z), z = -x / (2 - x), |z| <= 1/3 (no libdevice log1p needed).
        z = -x / (2.0 - x)
        z2 = z * z
        poly = 1.0 / 17.0
        poly = poly * z2 + 1.0 / 15.0
        poly = poly * z2 + 1.0 / 13.0
        poly = poly * z2 + 1.0 / 11.0
        poly = poly * z2 + 1.0 / 9.0
        poly = poly * z2 + 1.0 / 7.0
        poly = poly * z2 + 1.0 / 5.0
        poly = poly * z2 + 1.0 / 3.0
        return 2.0 * z * (poly * z2 + 1.0)

    @triton.jit
    def _fl_log1p_sel(y, arg):
        # log1p(y): 2 atanh series on [-1/2, 1], else log(arg) (arg = 1 + y, or an exact sum when 1 + y < 1/2).
        return tl.where((y >= -0.5) & (y <= 1.0), _fl_log1p_neg(-tl.minimum(tl.maximum(y, -0.5), 1.0)), tl.log(arg))

    @triton.jit
    def _fl_log_mix_pair(delta, beta, onemb):
        # delta = lt - ls, m = log((1 - beta) p + beta q): returns (m - ls, lt - m), both exactly 0 at delta = 0.
        x = tl.minimum(tl.maximum(delta, -80.0), 80.0)
        r = tl.exp(x)
        em1 = x * (1.0 + x * (1.0 / 2.0 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (
            1.0 / 720.0 + x * (1.0 / 5040.0 + x * (1.0 / 40320.0))))))))
        em1 = tl.where(tl.abs(x) < 0.25, em1, r - 1.0)
        y = beta * em1
        mix = _fl_log1p_sel(y, tl.where(y < -0.5, onemb + beta * r, 1.0 + y))
        mix = tl.where(delta > 80.0, delta + tl.log(beta), mix)
        rinv = 1.0 / r
        y2 = -onemb * em1 * rinv
        tmix = -_fl_log1p_sel(y2, tl.where(y2 < -0.5, beta + onemb * rinv, 1.0 + y2))
        tmix = tl.where(delta < -80.0, delta - tl.log(onemb), tmix)
        return mix, tmix

    @triton.jit
    def _fl_log1p_small(y, arg):
        # log1p(y) as y - y^2 / 2 + y^3 / 3 below |y| 1e-3 (where 1 + y rounds it away), else log(arg).
        return tl.where(tl.abs(y) < 1e-3, y * (1.0 + y * (-0.5 + y * (1.0 / 3.0))), tl.log(arg))

    @triton.jit
    def _fl_log_mix_fast(delta, beta, onemb, MIRROR: tl.constexpr):  # 1 - beta small: teacher share from its own log-mix
        # _fl_log_mix_pair for the per-element passes: no divisions or series logs (one exp and one log per
        # term), still exactly 0 at delta = 0 and keeping the small share near beta 0 / 1.
        x = tl.minimum(tl.maximum(delta, -80.0), 80.0)
        r = tl.exp(x)
        em1 = tl.where(tl.abs(x) < 0.0625, x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0))))),
                       r - 1.0)
        y = beta * em1
        mix = _fl_log1p_small(y, tl.where(y < -0.5, onemb + beta * r, 1.0 + y))
        mix = tl.where(delta > 80.0, delta + tl.log(beta), mix)
        if MIRROR:
            # 1 - beta below 1e-2: delta - mix would cancel the small lt - m, so take it from its own log-mix.
            rinv = tl.exp(-x)
            y2 = -onemb * em1 * rinv
            tmix = -_fl_log1p_small(y2, tl.where(y2 < -0.5, beta + onemb * rinv, 1.0 + y2))
            tmix = tl.where(delta < -80.0, delta - tl.log(onemb), tmix)
        else:
            tmix = delta - mix
        return mix, tmix

    @triton.jit
    def _fl_jsd_pre_kernel(s_ptr, t_ptr, stride, stat_ptr, NB, aux_ptr, beta, onemb,
                           s_scale, s_cap, t_scale, t_cap, inv_t, MODE: tl.constexpr, S_SCALE: tl.constexpr,  # JSD beta 0 / 1 / general, student scale
                           S_CAP: tl.constexpr, T_SCALE: tl.constexpr, T_CAP: tl.constexpr, BLOCK_NB: tl.constexpr):  # student cap, teacher scale / cap, vocab blocks pow2
        # Per row: confident x_j - lse rounds to 0 in fp32, so j's terms use log1p(-mass of the others).
        # aux row: lse_s, lse_t, j, c = d_j, loss term(s) of j, dz_j / (coef inv_t ds).
        row = tl.program_id(0)
        b = tl.arange(0, BLOCK_NB)
        okb = b < NB
        o = stat_ptr + (row.to(tl.int64) * NB + b) * 7
        ms = tl.load(o, mask = okb, other = -float("inf"))
        ls = tl.load(o + 1, mask = okb, other = 0.0)
        mt = tl.load(o + 2, mask = okb, other = -float("inf"))
        lt = tl.load(o + 3, mask = okb, other = 0.0)
        js = tl.load(o + 4, mask = okb, other = 0.0)
        s_off = tl.load(o + 5, mask = okb, other = 0.0)
        t_off = tl.load(o + 6, mask = okb, other = 0.0)
        top_s, jb = tl.max(ms, 0, return_indices = True, return_indices_tie_break_left = True)
        top_t = tl.max(mt, 0)
        ws = tl.where(okb, tl.exp(ms - top_s), 0.0)
        wt = tl.where(okb, tl.exp(mt - top_t), 0.0)
        at_j = b == jb
        j = tl.sum(tl.where(at_j, js, 0.0), 0).to(tl.int64)
        x = tl.load(s_ptr + row.to(tl.int64) * stride + j).to(tl.float32)
        y = tl.load(t_ptr + row.to(tl.int64) * stride + j).to(tl.float32)
        x, _ = _fl_transform(x, s_scale, s_cap, S_SCALE, S_CAP)
        y, _ = _fl_transform(y, t_scale, t_cap, T_SCALE, T_CAP)
        x = x * inv_t
        y = y * inv_t
        # Totals = mass off j + j's exact 1, so no 1 + tiny in-block sum decides p_o / q_o or lse.
        r_s = tl.sum(tl.where(at_j, s_off, ls) * ws, 0)
        r_t = tl.sum(tl.where(at_j, t_off, lt) * wt, 0)
        sum_s = r_s + tl.exp(x - top_s)
        sum_t = r_t + tl.exp(y - top_t)
        p_o = r_s / sum_s
        q_o = r_t / sum_t
        lse_s = top_s + tl.log(sum_s)
        lse_t = top_t + tl.log(sum_t)
        # A -inf logit's log-prob is the lowest finite fp32 (its p / q is still 0): 0 * finite, not 0 * -inf.
        sj = tl.maximum(x - lse_s, -3.4028234663852886e38)
        tj = tl.maximum(y - lse_t, -3.4028234663852886e38)
        ls_j = tl.where(p_o < 0.5, _fl_log1p_neg(tl.minimum(p_o, 0.5)), sj)
        lt_j = tl.where(q_o < 0.5, _fl_log1p_neg(tl.minimum(q_o, 0.5)), tj)
        a = aux_ptr + row.to(tl.int64) * 8
        tl.store(a, lse_s)
        tl.store(a + 1, lse_t)
        tl.store(a + 2, j.to(tl.float32))
        if MODE == 0:
            tl.store(a + 3, 0.0)
            tl.store(a + 4, tl.exp(lt_j) * (lt_j - ls_j))
            # p_j - q_j: from the masses off j only when both are confident (else they cancel near 1).
            tl.store(a + 6, tl.where((p_o < 0.5) & (q_o < 0.5), q_o - p_o, tl.exp(sj) - tl.exp(tj)))
        elif MODE == 1:
            tl.store(a + 3, sj - tj)
            tl.store(a + 4, ls_j - lt_j)
        else:
            c_mix, _ = _fl_log_mix_pair(tj - sj, beta, onemb)
            tl.store(a + 3, -c_mix)
            # ls_j - m_j and lt_j - m_j from the peak log-probs, each its own log-mix (exact at p = q).
            mix_j, tmix_j = _fl_log_mix_pair(lt_j - ls_j, beta, onemb)
            tl.store(a + 4, tl.exp(lt_j) * tmix_j)
            tl.store(a + 5, -mix_j)

    @triton.jit
    def _fl_jsd_row_kernel(s_ptr, t_ptr, stride, V, aux_ptr, part_ptr, NB, dz_ptr, dz_stride, coef_ptr,
                           beta, onemb, s_scale, s_cap, t_scale, t_cap, inv_t,
                           MODE: tl.constexpr, WRITE_DZ: tl.constexpr, S_SCALE: tl.constexpr,  # JSD beta 0 / 1 / general, write dz, student scale
                           S_CAP: tl.constexpr, T_SCALE: tl.constexpr, T_CAP: tl.constexpr, BLOCK: tl.constexpr,  # student cap, teacher scale / cap, vocab cols
                           MIRROR: tl.constexpr):  # 1 - beta < 1e-2: lt - m from its own log-mix
        # Sums without j (aux has j's terms). MODE 0: beta 0, sum q (lt - ls), dz = p - q. MODE 1: beta 1,
        # sum p (d - c), d = ls - lt. MODE 2: interior, sum q (lt - m), sum p (d - c), d = ls - m.
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK + tl.arange(0, BLOCK)
        ok = cols < V
        s, t, ds = _fl_jsd_load(s_ptr, t_ptr, row, cols, ok, stride, s_scale, s_cap, t_scale, t_cap, inv_t,
                                S_SCALE, S_CAP, T_SCALE, T_CAP)
        a = aux_ptr + row.to(tl.int64) * 8
        ls = tl.maximum(s - tl.load(a), -3.4028234663852886e38)
        lt = tl.maximum(t - tl.load(a + 1), -3.4028234663852886e38)
        off = ok & (cols != tl.load(a + 2).to(tl.int32))
        p = tl.exp(ls)
        q = tl.exp(lt)
        o = part_ptr + (row.to(tl.int64) * NB + blk) * 2
        if MODE == 0:
            tl.store(o, tl.sum(tl.where(off, q * (lt - ls), 0.0), 0))
            if WRITE_DZ:
                dz = tl.where(off, p - q, tl.load(a + 6)) * (tl.load(coef_ptr) * inv_t) * ds
                tl.store(dz_ptr + row.to(tl.int64) * dz_stride + cols, dz.to(dz_ptr.dtype.element_ty), mask = ok)
        elif MODE == 1:
            tl.store(o, tl.sum(tl.where(off, p * (ls - lt - tl.load(a + 3)), 0.0), 0))
        else:
            mix, tmix = _fl_log_mix_fast(lt - ls, beta, onemb, MIRROR)
            # Masked student logit (p = 0): lt - m is exactly -log(beta), which delta - mix loses at huge delta.
            tmix = tl.where(ls > -3.4028234663852886e38, tmix, -tl.log(beta))
            tl.store(o, tl.sum(tl.where(off, q * tmix, 0.0), 0))
            tl.store(o + 1, tl.sum(tl.where(off, p * (-mix - tl.load(a + 3)), 0.0), 0))

    @triton.jit
    def _fl_jsd_dz_kernel(s_ptr, t_ptr, stride, V, aux_ptr, rs_ptr, dz_ptr, dz_stride, coef_ptr, scale_g,
                          beta, onemb, s_scale, s_cap, t_scale, t_cap, inv_t,
                          MODE: tl.constexpr, S_SCALE: tl.constexpr, S_CAP: tl.constexpr, T_SCALE: tl.constexpr,  # JSD beta 0 / 1 / general, student / teacher scale, cap
                          T_CAP: tl.constexpr, BLOCK: tl.constexpr):  # teacher cap / vocab cols per block
        # dz = scale_g * p * (d - sum p d); MODE 1: d = ls - lt, MODE 2: d = ls - m, scale_g = 1 - beta.
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK + tl.arange(0, BLOCK)
        ok = cols < V
        s, t, ds = _fl_jsd_load(s_ptr, t_ptr, row, cols, ok, stride, s_scale, s_cap, t_scale, t_cap, inv_t,
                                S_SCALE, S_CAP, T_SCALE, T_CAP)
        a = aux_ptr + row.to(tl.int64) * 8
        ls = tl.maximum(s - tl.load(a), -3.4028234663852886e38)
        lt = tl.maximum(t - tl.load(a + 1), -3.4028234663852886e38)
        p = tl.exp(ls)
        if MODE == 1:
            d = ls - lt
        else:
            mix, _ = _fl_log_mix_fast(lt - ls, beta, onemb, False)
            d = -mix
        # d is shifted by c = d_j (collapse-safe); column j's term is set to exactly 0, as d_j - c is an ulp off.
        g = p * (tl.where(cols == tl.load(a + 2).to(tl.int32), 0.0, d - tl.load(a + 3)) - tl.load(rs_ptr + row))
        dz = g * (tl.load(coef_ptr) * (scale_g * inv_t)) * ds
        tl.store(dz_ptr + row.to(tl.int64) * dz_stride + cols, dz.to(dz_ptr.dtype.element_ty), mask = ok)


_TRITON_BROKEN = set()


@functools.cache
def _triton_arch_ok(device):
    # Torch bodies on pre-Volta and gfx906: Triton codegen is unsupported or broken there.
    if _IS_HIP:
        arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")).split(":")[0].lower()
        return arch != "gfx906"
    return torch.cuda.get_device_capability(device)[0] >= 7


def _use_triton(device):
    return _TRITON and _HAS_TRITON and device.type == "cuda" and device not in _TRITON_BROKEN and _triton_arch_ok(device)


def _launch(device, fn):
    with torch.cuda.device(device):
        return fn()


def _num_warps():
    return 8 if _IS_HIP else 16


def _split_block():
    return min(triton.next_power_of_2(_SPLIT_BLOCK), triton.next_power_of_2(max(_SPLIT_COLS, 16)))


def _split_launches(width):
    """Triton specialises n_cols on divisibility by 16 (fp32 sum order): only a ragged last split differs."""
    k = -(-width // _SPLIT_COLS)
    if k == 1 or width % 16 == 0:
        return ((0, width, k),)
    c = (k - 1) * _SPLIT_COLS
    return ((0, c, k - 1), (c, width - c, 1))


def _tiled_vocab(V):
    # The chunked pass merges splits only past two, so only there do tiled and chunked statistics agree.
    return _SPLIT_COLS > 0 and -(-V // _SPLIT_COLS) > 2


def _block_top_shape(N, V, device, compute_dtype, recompute):
    # Static (the fake uses it). Trainable heads only: frozen-head entropy passes were slower with it.
    if not (recompute and _BWD_EXACT_TOP and _RECOMPUTE_FP32 and _TRITON and _HAS_TRITON and not _IS_HIP
            and device.type == "cuda" and compute_dtype in _HALF and _tiled_vocab(V)):
        return (0,)
    return (N, 2 * -(-V // _top_cols()))


def _block_top_live(device, compute_dtype, rows, fp32_logits, V):
    # Evaluated alike by forward and backward: True iff the tiled Triton forward wrote the block tops.
    return (_BWD_EXACT_TOP and _RECOMPUTE_FP32 and bool(fp32_logits) and compute_dtype in _HALF and rows <= 0
            and _use_triton(device) and _tiled_vocab(V) and _SPLIT_COLS % _split_block() == 0)


def _top_cols():
    return min(_TOP_COLS, _split_block())


def _stat_dtype(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def _torch_transform(x, scale, cap):
    d = None
    if scale != 1.0:
        x = x * scale
    if cap != 0.0:
        t = torch.tanh(x / cap)
        x = cap * t
        d = 1.0 - t * t
    return x, d


def _top1_round(x_dtype, compute_dtype):
    """TOP1_ROUND for fp32 logits of a half GEMM (TRL <= 1.14 argmaxes the model's half logits)."""
    if x_dtype != torch.float32 or compute_dtype not in _HALF:
        return 0
    return 1 if compute_dtype == torch.bfloat16 else 2


# Without Triton: logits per pass, as every pass holds about 7 fp32 buffers of its logits.
_TORCH_LOGITS = 1 << 23


def _row_slices(x):
    """Slices of whole rows with at most _TORCH_LOGITS logits each; one for an empty x."""
    n, V = x.shape
    step = max(_TORCH_LOGITS // max(V, 1), 1)
    return [slice(a, min(a + step, n)) for a in range(0, max(n, 1), step)]


def _part(t, rows):
    return t if t is None or t.dim() == 0 else t[rows]


def _torch_forward(x, bias, tgt, inv_t, scale, cap, exact, want, top1_dtype = None):
    """Row statistics of raw logits x [R, V] (any dtype). want = (ent, sum, lssp, top1)."""
    sd = _stat_dtype(x.dtype)
    x = x.to(sd)
    if bias is not None:
        x = x + bias.to(sd)
    xt, _ = _torch_transform(x, scale, cap)
    z = xt * inv_t
    V = z.shape[-1]
    valid = (tgt >= 0) & (tgt < V)
    tc = torch.where(valid, tgt, torch.zeros_like(tgt)).unsqueeze(-1)
    zt = z.gather(-1, tc).squeeze(-1)
    # lse without the target: log p_t = -softplus(lse_o - z_t) stays exact past softmax collapse.
    lse_o = torch.logsumexp(z.scatter_(-1, tc, -float("inf")), dim = -1)
    z.scatter_(-1, tc, zt.unsqueeze(-1))
    lse = torch.logaddexp(lse_o, zt)
    zero = torch.zeros_like(lse)
    lpt = torch.where(valid, -torch.nn.functional.softplus(lse_o - zt), zero)
    logp = lpt
    if exact is not None:
        ze = _torch_transform(exact.to(sd), scale, cap)[0] * inv_t
        logp = torch.where(valid, -torch.nn.functional.softplus(lse_o - ze), zero)
    out = {"lse": lse.float(), "logp": logp.float(), "lpt": lpt.float()}
    want_ent, want_sum, want_lssp, want_top1 = want
    logp_all = None
    if want_ent or want_lssp:
        logp_all = (z - lse.unsqueeze(-1)).scatter(-1, tc, (lpt + torch.where(valid, zero, zt - lse)).unsqueeze(-1))
    if want_ent:
        # -inf logit: p = 0 times a clamped log p is 0, not NaN (lssp unchanged).
        logp_all.clamp_(min = torch.finfo(logp_all.dtype).min)
        out["ent"] = (-(logp_all.exp() * logp_all).sum(-1)).float()
    if want_sum:
        out["sum"] = xt.sum(-1).float()
    if want_lssp:
        out["lssp"] = torch.logsumexp(2 * logp_all, dim = -1).float()
    if want_top1:
        zr = z if top1_dtype is None else xt.to(top1_dtype).float()
        out["top1"] = (zr.argmax(-1) == tgt) & valid
    return out, z, lse, valid


def _torch_dz(x, bias, tgt, lse, lpt, inv_t, scale, cap, coef_row, smooth_keep, smooth_each, col0 = 0,
              ge = None, ent = None, n_total = None):
    """dz = coef_row * (p - keep onehot - each) - ge * p * (z - lse + ent); target column uses expm1(lpt)."""
    sd = _stat_dtype(x.dtype)
    x = x.to(sd)
    if bias is not None:
        x = x + bias.to(sd)
    xt, d = _torch_transform(x, scale, cap)
    z = xt * inv_t
    p = torch.exp(z - lse.to(sd).unsqueeze(-1))
    n_total = z.shape[-1] if n_total is None else n_total
    valid = (tgt >= 0) & (tgt < n_total)
    coef = torch.where(valid, coef_row.to(sd), torch.zeros_like(coef_row, dtype = sd))
    # The scatter below supplies the complete target gradient, including label smoothing.
    dz = coef.unsqueeze(-1) * (p - smooth_each)
    lp = lpt.to(sd)
    dzt = coef * (torch.expm1(lp) + (1.0 - smooth_keep - smooth_each))
    if ge is not None:
        gev = torch.where(valid, ge.to(sd), torch.zeros_like(ge, dtype = sd))
        lpz = (z - lse.to(sd).unsqueeze(-1)).clamp(min = torch.finfo(sd).min)
        dz = dz - gev.unsqueeze(-1) * p * (lpz + ent.to(sd).unsqueeze(-1))
        # A masked target has zero entropy gradient, including when gev is zero.
        dzt = dzt - gev * torch.exp(lp) * (lp.clamp_min(torch.finfo(sd).min) + ent.to(sd))
    inside = valid & (tgt >= col0) & (tgt < col0 + z.shape[-1])
    lc = (tgt - col0).clamp(0, z.shape[-1] - 1).unsqueeze(-1)
    dz = dz.scatter_(-1, lc, torch.where(inside, dzt, dz.gather(-1, lc).squeeze(-1)).unsqueeze(-1))
    dz = dz * inv_t
    if d is not None:
        dz = dz * d
    if scale != 1.0:
        dz = dz * scale
    return dz


# Chunked and tiled buffers need strides divisible by 16: Triton's fp32 summation order depends on it.
_FWD_PAD = 16


def _padded(n_cols, pad = 8):
    return -(-n_cols // pad) * pad


class _Buffers:
    """One logits buffer reused by every chunk; rows padded to a multiple of pad (8 for cuBLAS)."""

    def __init__(self, rows, n_cols, device, fp32, compute_dtype, pad = 8):
        self.n_cols = n_cols
        self.fp32 = fp32
        self.stride = _padded(n_cols, pad)
        self.dtype = torch.float32 if fp32 else compute_dtype
        self.buf = torch.empty((rows, self.stride), device = device, dtype = self.dtype)

    def logits(self, n):
        return self.buf[:n, : self.n_cols]

    def grad_view(self, n, half_dtype):
        if self.fp32:
            return self.buf.view(half_dtype)[:n, : self.n_cols]
        return self.buf[:n, : self.n_cols]


def _aligned(V):
    V8 = V - V % 8
    return V8 if 0 < V8 < V else V


def _logits_into(h, w, out, fp32_logits):
    V8 = _aligned(w.shape[0])
    parts = ((0, V8), (V8, w.shape[0])) if V8 < w.shape[0] else ((0, V8),)
    for a, b in parts:
        o = out[:, a:b]
        if fp32_logits:
            _mm_fp32(h, w[a:b].t(), out = o)
        elif h.is_cuda or o.stride() == (b - a, 1):
            torch.mm(h, w[a:b].t(), out = o)
        else:
            # CPU fp16 mm with out= a strided slice reads stale contents on avx512_fp16 hosts (torch 2.10, oneDNN).
            o.copy_(torch.mm(h, w[a:b].t()))
    return out


def _project(h, w, buf, n, fp32_logits):
    return _logits_into(h, w, buf.logits(n), fp32_logits)


def _dz_w(dz, w):
    """dz[n, V] @ w[V, H] with an fp32 result rounded once."""
    V8 = _aligned(w.shape[0])
    if V8 < w.shape[0] and dz.is_cuda and dz.dtype == torch.float16 and (_IS_HIP or not _fp32_out_ok(dz.device, dz.dtype)):
        # fp16 partials can pass 65504 before the rest cancels.
        return _half_mm_bounded(dz, w) if _IS_HIP else torch.mm(dz.float(), w.float())
    out = _mm_fp32(dz[:, :V8], w[:V8])
    if V8 < w.shape[0]:
        _addmm_fp32(out, dz[:, V8:], w[V8:])
    return out


def _dz_w_acc(acc, dz, w):
    V8 = _aligned(w.shape[0])
    _addmm_fp32(acc, dz[:, :V8], w[:V8])
    if V8 < w.shape[0]:
        _addmm_fp32(acc, dz[:, V8:], w[V8:])


def _dz_t_h(acc, dz, h, alpha = 1.0, initialize = False):
    V8 = _aligned(dz.shape[1])
    for dz_t, h_part in token_parts(dz.t(), h):
        if initialize:
            # A fresh, same-dtype head gradient has no previous contribution.
            # Overwrite both vocab slices, then add any remaining token parts.
            acc[:V8].addmm_(dz_t[:V8], h_part, alpha = alpha, beta = 0.0)
            if V8 < dz.shape[1]:
                acc[V8:].addmm_(dz_t[V8:], h_part, alpha = alpha, beta = 0.0)
            initialize = False
        else:
            _addmm_fp32(acc[:V8], dz_t[:V8], h_part, alpha)
            if V8 < dz.shape[1]:
                _addmm_fp32(acc[V8:], dz_t[V8:], h_part, alpha)


def _exact_target(h, w, bias, tgt):
    V = w.shape[0]
    tc = tgt.clamp(0, V - 1)
    x = (h.float() * w.index_select(0, tc).float()).sum(-1)
    if bias is not None:
        x = x + bias.float().index_select(0, tc)
    return x


def _u_dtype(hidden_dtype):
    # Stored before the GradScaler-scaled gradient exists: fp16 flushes small entries, so keep fp32.
    if hidden_dtype == torch.float16 or (_U_FP32 and hidden_dtype in _HALF):
        return torch.float32
    return hidden_dtype


def _row_forward(device, x, dz_out, tgt, bias, exact, coef, scalars, want, write_grad, outs = None,
                 compute_dtype = None):
    """Statistics of raw logits x [n, V]; with write_grad also writes dz into dz_out (may alias x)."""
    top1_round = _top1_round(x.dtype, compute_dtype) if want[3] else 0
    inv_t, scale, cap, smooth_keep, smooth_each = scalars
    n, V = x.shape
    want_ent, want_sum, want_lssp, want_top1 = want
    outs = outs or {}
    if _use_triton(device) and n > 0:
        f32 = dict(device = device, dtype = torch.float32)
        logp = outs.get("logp") if outs.get("logp") is not None else torch.empty(n, **f32)
        lse = outs.get("lse") if outs.get("lse") is not None else torch.empty(n, **f32)
        ent = (outs.get("ent") if outs.get("ent") is not None else torch.empty(n, **f32)) if want_ent else lse
        tot = (outs.get("sum") if outs.get("sum") is not None else torch.empty(n, **f32)) if want_sum else lse
        lssp = (outs.get("lssp") if outs.get("lssp") is not None else torch.empty(n, **f32)) if want_lssp else lse
        top1 = (outs.get("top1") if outs.get("top1") is not None else torch.empty(n, device = device, dtype = torch.bool)) \
            if want_top1 else logp
        lpt = logp
        if exact is not None:
            lpt = outs.get("lpt") if outs.get("lpt") is not None else torch.empty(n, **f32)
        block = min(_BLOCK, triton.next_power_of_2(V))
        splits = -(-V // _SPLIT_COLS) if _SPLIT_COLS > 0 else 1
        if splits <= 2:
            splits = 1

        def run_split():
            # Use _tiled_forward's kernel variant: WANT_TGT / HAS_TGT change FMA contraction when temperature != 1.
            part = torch.empty((8, splits, n), **f32)
            flags = dict(HAS_BIAS = bias is not None, HAS_SCALE = scale != 1.0, HAS_CAP = cap != 0.0,
                         WANT_ENT = want_ent, WANT_SUM = want_sum, WANT_LSSP = want_lssp, WANT_TOP1 = want_top1)
            scal = (float(inv_t), float(scale), float(cap) if cap != 0.0 else 1.0)
            for c, n_c, k in _split_launches(V):
                _fl_partial_kernel[(n, k)](
                    x[:, c:], x.stride(0), n_c, n, _SPLIT_COLS, splits * n, c, c // _SPLIT_COLS,
                    bias[c:] if bias is not None else part, tgt, part,
                    *scal, part, 0, WANT_TGT = True, WANT_BLOCK_TOP = False, SUB = _top_cols(), BLOCK = _split_block(),
                    TOP1_ROUND = top1_round, num_warps = 4, enable_fp_fusion = True, **flags,
                )
            _fl_combine_kernel[(n,)](
                part, 0, V, n, splits, splits * n, _SPLIT_COLS, part,
                tgt, exact if exact is not None else lse, lse,
                logp, lse, ent, tot, lssp, top1, lpt, *scal,
                HAS_EXACT = exact is not None, HAS_TGT = True,
                SPLITS = max(triton.next_power_of_2(splits), 2),
                num_warps = 1, enable_fp_fusion = True, **flags,
            )

        def run():
            if splits > 1:
                return run_split()
            _fl_forward_kernel[(n,)](
                x, x.stride(0), V,
                tgt, exact if exact is not None else lse, bias if bias is not None else lse,
                logp, lse, ent, tot, lssp, top1, lpt,
                float(inv_t), float(scale), float(cap) if cap != 0.0 else 1.0,
                HAS_BIAS = bias is not None, HAS_SCALE = scale != 1.0, HAS_CAP = cap != 0.0,
                HAS_EXACT = exact is not None,
                WANT_ENT = want_ent, WANT_SUM = want_sum, WANT_LSSP = want_lssp, WANT_TOP1 = want_top1,
                TOP1_ROUND = top1_round, BLOCK = block, num_warps = 8, enable_fp_fusion = True,
            )
        _launch(device, run)
        CALLS["triton"] += 1
        out = {"logp": logp, "lse": lse, "lpt": lpt}
        if want_ent:
            out["ent"] = ent
        if want_sum:
            out["sum"] = tot
        if want_lssp:
            out["lssp"] = lssp
        if want_top1:
            out["top1"] = top1
        dz = None
        if write_grad:
            dz = _row_backward(device, x, dz_out, tgt, bias, lse, lpt, None, -coef.reshape(()), None,
                               (inv_t, scale, cap), 0, V, (smooth_keep, smooth_each))
        return out, dz
    CALLS["torch"] += 1
    top1_dtype = (None, torch.bfloat16, torch.float16)[top1_round]
    parts = [_torch_forward(x[r], bias, tgt[r], inv_t, scale, cap, _part(exact, r), want, top1_dtype)[0]
             for r in _row_slices(x)]
    out = parts[0] if len(parts) == 1 else {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
    for key, dst in outs.items():
        if dst is not None and key in out:
            dst.copy_(out[key])
            out[key] = dst
    dz = None
    if write_grad:
        dz = _row_backward(device, x, dz_out, tgt, bias, out["lse"], out["lpt"], None, -coef.reshape(()), None,
                           (inv_t, scale, cap), 0, V, (smooth_keep, smooth_each))
    return out, dz


def _tiled_layout(n_keep, V, cap_rows, bpl, device):
    """(rows, vocab tile), identical for no-grad, frozen and trainable passes of one shape."""
    budget = min(_BWD_TILE_BYTES, _budget_bytes(device))
    R = max(min(_BWD_ROWS, n_keep, cap_rows if cap_rows > 0 else n_keep, budget // (_SPLIT_COLS * bpl)), 1)
    tile = max(budget // max(R * bpl, 1), _SPLIT_COLS)
    cols = _FWD_TILE_COLS if _FWD_TILE_COLS is not None else (16384 if _flash_min_rows(device) == 0 else 0)
    if cols > 0 and bpl == 4:
        tile = min(tile, max(cols, _SPLIT_COLS))
    # A multiple of _SPLIT_COLS (itself of 16), so the padded buffer is exactly R x tile.
    tile = min(tile - tile % _SPLIT_COLS, -(-V // _SPLIT_COLS) * _SPLIT_COLS)
    return R, tile


@functools.cache
def _flash_tile_card(device):
    return device.type == "cuda" and not _IS_HIP and torch.cuda.get_device_capability(device) in _FLASH_TILE_ARCHS


def _tiled_forward(device, hidden, idx, n_keep, w, bias, targets, exact_mode, scalars, want, fp32_logits,
                   compute_dtype, outs, cap_rows, block_top = None, u = None, gscale = 1.0, g = None, top1_half = False):
    """u [N, H] (fp32 logits only) gets d logp / d hidden; g (0-dim fp32) scales u before rounding."""
    inv_t, scale, cap = scalars
    want_ent, want_sum, want_lssp, want_top1 = want
    N, H = hidden.shape
    V = w.shape[0]
    f32 = dict(device = device, dtype = torch.float32)
    bpl = _bytes_per_logit(fp32_logits, compute_dtype)
    top1_round = _top1_round(torch.float32 if fp32_logits else compute_dtype, compute_dtype) if want_top1 and top1_half \
        else 0
    R, tile = _tiled_layout(n_keep, V, cap_rows, bpl, device)
    splits = -(-V // _SPLIT_COLS)
    buf = _Buffers(R, tile, device, fp32_logits, compute_dtype, _FWD_PAD)
    flags = dict(HAS_BIAS = bias is not None, HAS_SCALE = scale != 1.0, HAS_CAP = cap != 0.0,
                 WANT_ENT = want_ent, WANT_SUM = want_sum, WANT_LSSP = want_lssp, WANT_TOP1 = want_top1)
    scal = (float(inv_t), float(scale), float(cap) if cap != 0.0 else 1.0)
    if u is not None:
        assert fp32_logits, "the flash forward gradient writes p into the fp32 logits' bytes"
        acc = torch.empty((R, H), **f32)
        m_run = torch.empty(R, **f32)
        block_h = min(triton.next_power_of_2(H), 1024)
    for a in range(0, n_keep, R):
        b = min(a + R, n_keep)
        n = b - a
        h = _rows_of(hidden, idx, a, b, n_keep, N).to(compute_dtype)
        t = targets[a:b] if n_keep == N else targets.index_select(0, idx[a:b])
        part = torch.empty((8, splits, n), **f32)
        top = block_top[a:b] if block_top is not None else part
        if u is not None:
            acc[:n].zero_()
            m_run[:n].fill_(-float("inf"))
        for first in range(0, V, tile):
            last = min(first + tile, V)
            x = _logits_into(h, w[first:last], buf.buf[:n, : last - first], fp32_logits)
            bias_t = bias[first:last] if bias is not None else None

            def run():
                if (_FLASH_TILE and _flash_tile_card(device) and u is not None and _SPLIT_COLS == 16384 and last - first == 16384
                        and _split_block() == 2048 and bias_t is None and scale == 1.0 and cap == 0.0
                        and not (want_sum or want_lssp or want_top1) and block_top is None):
                    p = buf.buf.view(compute_dtype)[:n, : last - first]
                    _fl_flash_tile_kernel[(n,)](
                        x, x.stride(0), p, p.stride(0), last - first, n, first, first // _SPLIT_COLS, splits * n, part, t,
                        m_run, acc, acc.stride(0), H, scal[0], float(gscale), WANT_ENT = want_ent,
                        BLOCK = _split_block(), BLOCK_H = block_h, num_warps = 4, enable_fp_fusion = True,
                    )
                    CALLS["flash_tile"] += 1
                    return
                for c, n_c, k in _split_launches(last - first):
                    _fl_partial_kernel[(n, k)](
                        x[:, c:], x.stride(0), n_c, n, _SPLIT_COLS, splits * n, first + c, (first + c) // _SPLIT_COLS,
                        bias_t[c:] if bias_t is not None else part, t, part, *scal,
                        top, top.stride(0) if block_top is not None else 0,
                        WANT_TGT = True, WANT_BLOCK_TOP = block_top is not None, SUB = _top_cols(),
                        BLOCK = _split_block(), TOP1_ROUND = top1_round, num_warps = 4, enable_fp_fusion = True,
                        **flags,
                    )
                if u is None:
                    return
                n_split = -(-(last - first) // _SPLIT_COLS)
                p = buf.buf.view(compute_dtype)[:n, : last - first]
                _fl_flash_p_kernel[(n,)](
                    x, x.stride(0), p, p.stride(0), last - first, n, first, first // _SPLIT_COLS, n_split,
                    splits * n, part, t, bias_t if bias_t is not None else part, m_run, acc, acc.stride(0), H,
                    *scal, float(gscale), HAS_BIAS = bias_t is not None, HAS_SCALE = scale != 1.0,
                    HAS_CAP = cap != 0.0, SPLITS = max(triton.next_power_of_2(n_split), 2),
                    BLOCK = min(_BLOCK, triton.next_power_of_2(last - first)), BLOCK_H = block_h,
                    num_warps = _num_warps(), enable_fp_fusion = True,
                )
            _launch(device, run)
            if u is not None:
                _dz_w_acc(acc[:n], buf.buf.view(compute_dtype)[:n, : last - first], w[first:last])
        exact = _exact_target(h, w, bias, t) if exact_mode else None
        o = {k: outs[k][a:b] for k in ("logp", "lse", "ent", "sum", "lssp", "top1", "lpt") if outs.get(k) is not None}
        lse = o["lse"]
        assert exact is None or "lpt" in o, "the exact target logit needs its own lpt"
        lpt = o.get("lpt", o["logp"]) if exact is not None else o["logp"]

        def run():
            _fl_combine_kernel[(n,)](
                part, 0, V, n, splits, splits * n, _SPLIT_COLS, part,
                t, exact if exact is not None else lse, lse,
                o["logp"], lse, o.get("ent", lse), o.get("sum", lse), o.get("lssp", lse), o.get("top1", o["logp"]), lpt,
                *scal, HAS_EXACT = exact is not None, HAS_TGT = True,
                SPLITS = max(triton.next_power_of_2(splits), 2), num_warps = 1, enable_fp_fusion = True, **flags,
            )
            if u is None:
                return
            rowmap = idx[a:b] if n_keep != N else None
            _fl_flash_u_kernel[(n,)](
                acc, acc.stride(0), w, w.stride(0), w.stride(1), u, u.stride(0), rowmap if rowmap is not None else t, a, H, n,
                splits * n, _SPLIT_COLS, part, t, lpt, lse, m_run, g if g is not None else lse,
                float(inv_t), float(scale), scal[2], 1.0 / float(gscale), HAS_SCALE = scale != 1.0,
                HAS_CAP = cap != 0.0, HAS_MAP = rowmap is not None, HAS_G = g is not None, BLOCK_H = block_h, num_warps = 4, enable_fp_fusion = True,
            )
        _launch(device, run)
        CALLS["triton"] += 1
    CALLS["tiled"] += 1
    if u is not None:
        CALLS["flash"] += 1


def _row_backward(device, x, dz_out, tgt, bias_slice, lse, lpt, ent, g, ge, scalars, col0, n_total, smooth = (1.0, 0.0),
                  block_top = None):
    """Writes dz of x [n, Vs] into dz_out (x or a half view of it); lpt is the forward's log p_t."""
    inv_t, scale, cap = scalars
    smooth_keep, smooth_each = smooth
    n, Vs = x.shape
    if _use_triton(device) and n > 0:
        block = _split_block() if block_top is not None else min(_BLOCK, triton.next_power_of_2(Vs))

        def run():
            _fl_backward_kernel[(n,)](
                x, x.stride(0), dz_out, dz_out.stride(0), Vs, col0, n_total,
                tgt, bias_slice if bias_slice is not None else lse, lse, ent if ent is not None else lse,
                g, 0 if g.dim() == 0 else 1, ge if ge is not None else g, lpt,
                float(inv_t), float(scale), float(cap) if cap != 0.0 else 1.0, float(smooth_keep), float(smooth_each),
                block_top if block_top is not None else lse, block_top.stride(0) if block_top is not None else 0,
                HAS_BIAS = bias_slice is not None, HAS_SCALE = scale != 1.0, HAS_CAP = cap != 0.0,
                HAS_ENT_GRAD = ge is not None, ALIASED = dz_out.dtype != x.dtype, HAS_TOP = block_top is not None,
                SUB = _top_cols() if block_top is not None else 1, BLOCK = block, num_warps = _num_warps(), enable_fp_fusion = True,
            )
        _launch(device, run)
        CALLS["triton"] += 1
        if block_top is not None:
            CALLS["exact_top"] += 1
        return dz_out
    assert block_top is None, "exact-top backward needs the Triton kernel"
    CALLS["torch"] += 1
    for r in _row_slices(x):
        # dz_out may be a half view of x: each row lies in the bytes of its own logits.
        dz_out[r] = _torch_dz(x[r], bias_slice, tgt[r], lse[r], lpt[r], inv_t, scale, cap, -_part(g, r), smooth_keep,
                              smooth_each, col0 = col0, ge = _part(ge, r), ent = _part(ent, r), n_total = n_total)
    return dz_out


def _scalars(temperature, mul, div, cap):
    scale = 1.0
    if mul != 0.0:
        scale *= mul
    if div != 0.0:
        scale /= div
    return 1.0 / temperature, scale, cap


def _keep_index(targets, mask, vocab_size, ignore_index):
    keep = (targets >= 0) & (targets < vocab_size)
    if ignore_index is not None:
        keep &= targets != ignore_index
    if mask is not None:
        keep &= mask.to(torch.bool)
    idx = keep.nonzero().squeeze(-1)
    return idx, int(idx.numel())


def _saved_index(idx, n_keep, n_all):
    # Fixed length plus a host-side count, so the backward needs no nonzero / sync.
    full = idx if n_keep == n_all else torch.cat([idx, idx.new_zeros(n_all - n_keep)])
    return full, torch.tensor([n_keep], dtype = torch.long)


def _rows_of(x, idx, a, b, n_keep, n_all):
    if n_keep == n_all:
        return x[a:b]
    return x.index_select(0, idx[a:b])


def _smaller_when_full(run):
    """No out-of-memory retry once a part of the sum is in ext_w, the caller's gradient."""
    @functools.wraps(run)
    def wrapper(hidden, *args, **kwargs):
        weight, ext_w, before = args[0], kwargs.get("ext_w"), None
        device = weight.device
        version = None if ext_w is None else ext_w._version
        try:
            while True:
                try:
                    return run(hidden, *args, **kwargs)
                except out_of_memory_errors():
                    if device.type != "cuda" or _capturing(weight) or (ext_w is not None and ext_w._version != version):
                        raise
                    before = _budget_bytes(device) if before is None else before
                    if not _less_room(device):
                        raise
                # Out of the except block: the error's traceback held the tensors of the failed attempt.
        finally:
            if before is not None:
                _SHRINKING.discard(device)
                _FULL[device] = _FULL.get(device, 0) + 1
                _ROOM[device] = max(_ROOM.get(device, 0), min(before, _LEAST_ROOM))
    return wrapper


def _guarded(fn):
    def attempt(hidden, *args, **kwargs):
        device = args[0].device
        # No retry with ext_w: a retry would add into the caller's gradient a second time.
        if not _use_triton(device) or kwargs.get("ext_w") is not None:
            return fn(hidden, *args, **kwargs)
        err = None
        # Two tries: a transient JIT race on a shared Triton cache must not demote the run to torch.
        for _ in range(2):
            try:
                return fn(hidden, *args, **kwargs)
            except out_of_memory_errors():
                raise
            except Exception as e:
                if type(e).__module__.startswith("torch._dynamo"):
                    raise
                # Text only: the exception's traceback holds this frame, a cycle that pins its tensors.
                err = f"{type(e).__name__}: {e}"
        _TRITON_BROKEN.add(device)
        try:
            out = fn(hidden, *args, **kwargs)
        except BaseException:
            # Torch fails too: the inputs are at fault.
            _TRITON_BROKEN.discard(device)
            raise
        warnings.warn(f"Unsloth: fused linear Triton kernel failed on {device} ({err}); "
                      f"using the torch path.", stacklevel = 2)
        return out

    return functools.wraps(fn)(_smaller_when_full(attempt))


@_guarded
def _ce_impl(hidden, weight, bias, targets, divisor, scaling, ignore_index, mul, div, cap, label_smoothing,
             logits_bias, compute_dtype, need_h, need_w, need_b, fp32_head_grad, rows, ext_w = None, ext_alpha = 1.0, ext_fresh = False):
    device = weight.device
    N, H = hidden.shape
    V = weight.shape[0]
    targets = targets.contiguous()
    idx, n_keep = _keep_index(targets, None, V, ignore_index)
    f32 = dict(device = device, dtype = torch.float32)
    grad_h = torch.zeros((N, H), device = device, dtype = hidden.dtype) if need_h else hidden.new_empty(0)
    acc_w = None
    if need_w and ext_w is not None:
        acc_w = ext_w
    elif need_w:
        acc_w = torch.empty(weight.shape, device = device,
                            dtype = torch.float32 if fp32_head_grad and weight.dtype in _HALF else weight.dtype)
    initialize = need_w and (ext_w is None or ext_fresh)
    if initialize and (n_keep == 0 or acc_w.dtype != compute_dtype):
        # No GEMM for an all-ignored batch. Mixed precision uses the normal accumulator.
        acc_w.zero_()
        initialize = False
    acc_b = torch.zeros(V, **f32) if need_b else None
    loss = torch.zeros((), **f32)
    inv_t, scale, cap = _scalars(1.0, mul, div, cap)
    eps = float(label_smoothing)
    full_bias = None
    if bias is not None or logits_bias is not None:
        full_bias = torch.zeros(V, **f32)
        if bias is not None:
            full_bias += bias.float()
        if logits_bias is not None:
            full_bias += logits_bias.float()
    if n_keep > 0:
        grad = need_h or need_w or need_b
        fp32_logits, exact_mode = _logits_mode(device, compute_dtype)
        if compute_dtype not in _HALF:
            fp32_logits, exact_mode = False, False
        R = _chunk_rows(rows, n_keep, H, _padded(V, _FWD_PAD), _bytes_per_logit(fp32_logits, compute_dtype), device)
        R = min(R, n_keep)
        w = weight.to(compute_dtype)
        coef = (scaling.to(**f32) / divisor.to(**f32)).reshape(())
        lp_all = torch.empty(n_keep, **f32)
        lse_all = torch.empty(n_keep, **f32) if eps != 0.0 else None
        sum_all = torch.empty(n_keep, **f32) if eps != 0.0 else None
        # Frozen head, no label smoothing: the log-prob op's tiled forward (no [rows, V] buffer).
        if (_FLASH and fp32_logits and not _IS_HIP and compute_dtype in _HALF and eps == 0.0 and rows <= 0
                and n_keep >= _flash_min_rows(device) and not need_w and not need_b and _tiled_vocab(V) and _use_triton(device)
                and (_flash_ce_ok(device) or _budget_bytes(device) < _ENOUGH_ROOM)):
            gscale = 1.0
            if need_h and compute_dtype == torch.float16:
                gscale = 2.0 ** max(math.floor(math.log2(16384.0 / max(abs(scale), 1e-30))), 0)
            with torch.autocast(device.type, enabled = False):
                _tiled_forward(device, hidden, idx, n_keep, w, full_bias, targets, False, (inv_t, scale, cap),
                               (False, False, False, False), True, compute_dtype,
                               {"logp": lp_all, "lse": torch.empty(n_keep, **f32)}, -rows, None,
                               grad_h if need_h else None, gscale, -coef if need_h else None)
            n_chunked = 0
        else:
            n_chunked = n_keep
            buf = _Buffers(R, V, device, fp32_logits, compute_dtype, _FWD_PAD)
        ratio = None
        if n_chunked and grad and compute_dtype in _HALF and (not need_w or acc_w.dtype == torch.float32):
            # half(coef) per row is a 0.4% bf16 scale error: buffer takes a power of two, fp32 the rest.
            pow2 = torch.exp2(torch.round(torch.log2(coef)))
            ratio, coef = coef / pow2, pow2
        w_alpha = float(ext_alpha)
        if ext_w is not None and need_w and ratio is not None:
            # Buffer already holds other gradients: fold the fp32 remainder into the accumulate's alpha.
            w_alpha = w_alpha * float(ratio)
        # Off CUDA _mm_fp32 upcasts both operands: copy the head once, not per chunk (same bits).
        w_dh = w.float() if need_h and not w.is_cuda and compute_dtype in _HALF and n_chunked > R else w
        with torch.autocast(device.type, enabled = False):
            for a in range(0, n_chunked, R):
                b = min(a + R, n_keep)
                n = b - a
                h = _rows_of(hidden, idx, a, b, n_keep, N).to(compute_dtype)
                t = targets[a:b] if n_keep == N else targets.index_select(0, idx[a:b])
                x = _project(h, w, buf, n, fp32_logits)
                exact = _exact_target(h, w, full_bias, t) if exact_mode else None
                dz_out = buf.grad_view(n, compute_dtype) if grad else None
                outs = {"logp": lp_all[a:b]}
                if eps != 0.0:
                    outs["lse"], outs["sum"] = lse_all[a:b], sum_all[a:b]
                st, dz = _row_forward(
                    device, x, dz_out, t, full_bias, exact, coef, (inv_t, scale, cap, 1.0 - eps, eps / V),
                    (False, eps != 0.0, False, False), grad, outs,
                )
                if grad:
                    if need_h:
                        gh = _dz_w(dz, w_dh)
                        if ratio is not None:
                            gh.mul_(ratio)
                        if n_keep == N:
                            grad_h[a:b].copy_(gh)
                        else:
                            grad_h.index_copy_(0, idx[a:b], gh.to(grad_h.dtype))
                    if need_w:
                        _dz_t_h(acc_w, dz, h, w_alpha, initialize = initialize and a == 0)
                    if need_b:
                        acc_b += dz.sum(0, dtype = torch.float32)
        # float64 (MPS has none): fp32 over thousands of terms is off by an ulp or more.
        acc = torch.float64 if device.type in ("cuda", "cpu") else torch.float32
        if eps != 0.0:
            nll = (1.0 - eps) * (-lp_all.to(acc)) + eps * (lse_all.to(acc) - sum_all.to(acc) * (inv_t / V))
        else:
            nll = -lp_all.to(acc)
        loss = (nll.sum() / divisor.to(acc)).float()
    if n_keep > 0 and ratio is not None:
        if need_w and ext_w is None:
            acc_w.mul_(ratio)
        if need_b:
            acc_b.mul_(ratio)
    grad_w = acc_w.to(weight.dtype) if need_w and ext_w is None else hidden.new_empty(0)
    grad_b = acc_b.to(bias.dtype) if need_b else hidden.new_empty(0)
    return loss, grad_h, grad_w, grad_b


@_guarded
def _logprobs_impl(hidden, weight, bias, targets, mask, temperature, mul, div, cap, compute_dtype,
                   want_ent, want_mean, want_lssp, want_top1, want_u, rows, tiled = False, head_grad = False,
                   top1_half = False):
    device = weight.device
    N, H = hidden.shape
    V = weight.shape[0]
    targets = targets.contiguous()
    bias = bias.contiguous() if bias is not None else None
    idx, n_keep = _keep_index(targets, mask, V, None)
    f32 = dict(device = device, dtype = torch.float32)
    logps = torch.zeros(N, **f32)
    lse = torch.zeros(N, **f32)
    ent = torch.zeros(N, **f32) if want_ent else logps.new_empty(0)
    mean = torch.zeros(N, **f32) if want_mean else logps.new_empty(0)
    lssp = torch.zeros(N, **f32) if want_lssp else logps.new_empty(0)
    top1 = torch.zeros(N, device = device, dtype = torch.bool) if want_top1 else torch.empty(0, device = device,
                                                                                               dtype = torch.bool)
    u_dtype = _u_dtype(hidden.dtype)
    u = torch.zeros((N, H), device = device, dtype = u_dtype) if want_u else hidden.new_empty(0)
    # A softcap keeps the fp32 recompute (half recompute error 3.4x at cap 5).
    block_top = torch.empty(_block_top_shape(N, V, device, compute_dtype, tiled and head_grad and not cap), device = device,
                            dtype = torch.float32)
    inv_t, scale, cap = _scalars(temperature, mul, div, cap)
    fp32_logits, exact_mode = _logits_mode(device, compute_dtype)
    if compute_dtype not in _HALF:
        fp32_logits, exact_mode = False, False
    # log p_t of the logits the gradient reads; differs from logps only with the exact target logit.
    exact_lpt = _exact_lpt(device, compute_dtype)
    lpt = torch.zeros(N, **f32) if exact_lpt else None
    if n_keep > 0:
        if tiled and not _RECOMPUTE_FP32:
            fp32_logits = False
        w = weight.to(compute_dtype)
        outs = (("ent", ent, want_ent), ("sum", mean, want_mean), ("lssp", lssp, want_lssp), ("top1", top1, want_top1))
        # fp16: onehot - p flushes to 0, so scale by a power of two and divide out after the GEMM.
        u_scale = 1.0
        if want_u and compute_dtype == torch.float16:
            u_scale = 2.0 ** max(math.floor(math.log2(16384.0 / max(abs(inv_t * scale), 1e-30))), 0)
        # Decided without want_u / tiled, so every pass kind of one shape takes the same route.
        flash = _FLASH and fp32_logits and not _IS_HIP and compute_dtype in _HALF and n_keep >= _flash_min_rows(device)
        if (tiled or flash) and rows <= 0 and _tiled_vocab(V) and _use_triton(device):
            full = n_keep == N
            dst = {"logp": logps, "lse": lse, "ent": ent if want_ent else None, "sum": mean if want_mean else None,
                   "lssp": lssp if want_lssp else None, "top1": top1 if want_top1 else None,
                   "lpt": lpt if exact_mode else None}
            if not full:
                dst = {k: (torch.empty(n_keep, dtype = v.dtype, device = device) if v is not None else None)
                       for k, v in dst.items()}
            top = None
            if block_top.numel() > 0 and _block_top_live(device, compute_dtype, rows, fp32_logits, V):
                top = block_top if full else torch.empty((n_keep,) + block_top.shape[1:], device = device,
                                                         dtype = torch.float32)
            with torch.autocast(device.type, enabled = False):
                _tiled_forward(device, hidden, idx, n_keep, w, bias, targets, exact_mode, (inv_t, scale, cap),
                               (want_ent, want_mean, want_lssp, want_top1), fp32_logits, compute_dtype, dst, -rows,
                               top, u if want_u else None, u_scale, top1_half = top1_half)
            if want_mean:
                dst["sum"].div_(V)
            if not full:
                for key, out in (("logp", logps), ("lse", lse), ("ent", ent), ("sum", mean), ("lssp", lssp),
                                 ("top1", top1), ("lpt", lpt)):
                    if dst[key] is not None:
                        out.index_copy_(0, idx, dst[key])
                if top is not None:
                    block_top.index_copy_(0, idx, top)
            return (logps, ent, mean, lssp, top1, u, lse, block_top) + _saved_index(idx, n_keep, N) + \
                (lpt if exact_lpt else logps.clone(),)
        R = _chunk_rows(rows, n_keep, H, _padded(V, _FWD_PAD), _bytes_per_logit(fp32_logits, compute_dtype), device)
        R = min(R, n_keep)
        buf = _Buffers(R, V, device, fp32_logits, compute_dtype, _FWD_PAD)
        coef = torch.full((), -u_scale, **f32)
        with torch.autocast(device.type, enabled = False):
            for a in range(0, n_keep, R):
                b = min(a + R, n_keep)
                n = b - a
                h = _rows_of(hidden, idx, a, b, n_keep, N).to(compute_dtype)
                t = targets[a:b] if n_keep == N else targets.index_select(0, idx[a:b])
                x = _project(h, w, buf, n, fp32_logits)
                exact = _exact_target(h, w, bias, t) if exact_mode else None
                dz_out = buf.grad_view(n, compute_dtype) if want_u else None
                direct = {"logp": logps[a:b], "lse": lse[a:b]} if n_keep == N else None
                if direct is not None and exact_mode:
                    direct["lpt"] = lpt[a:b]
                if direct is not None:
                    for key, dst, on in outs:
                        if on and key != "sum":
                            direct[key] = dst[a:b]
                st, dz = _row_forward(
                    device, x, dz_out, t, bias, exact, coef, (inv_t, scale, cap, 1.0, 0.0),
                    (want_ent, want_mean, want_lssp, want_top1), want_u, direct,
                    compute_dtype = compute_dtype if top1_half else None,
                )
                put = (lambda dst, src: dst[a:b].copy_(src)) if n_keep == N \
                    else (lambda dst, src: dst.index_copy_(0, idx[a:b], src.to(dst.dtype)))
                if direct is None:
                    put(logps, st["logp"])
                    put(lse, st["lse"])
                    if exact_mode:
                        put(lpt, st["lpt"])
                for key, dst, on in outs:
                    if on and (direct is None or key == "sum"):
                        put(dst, st[key] / V if key == "sum" else st[key])
                if want_u:
                    put(u, _dz_w(dz, w) if u_scale == 1.0 else _dz_w(dz, w).div_(u_scale))
    return (logps, ent, mean, lssp, top1, u, lse, block_top) + _saved_index(idx, n_keep, N) + \
        (lpt if exact_lpt else logps.clone(),)


# The reduction switch is process-wide: concurrent backward threads must not interleave its save / restore.
_REDUCTION_LOCK = threading.Lock()


def _mm_into(out, a, b):
    """out = a @ b accumulated in fp32 and rounded once to out's dtype."""
    if out.dtype == torch.float32:
        _mm_fp32(a, b, out = out)
        return
    if a.is_cuda and a.dtype == out.dtype == b.dtype and a.dtype in _HALF:
        flags = torch.backends.cuda.matmul
        name = "allow_bf16_reduced_precision_reduction" if a.dtype == torch.bfloat16 else \
            "allow_fp16_reduced_precision_reduction"
        with _REDUCTION_LOCK:
            old = getattr(flags, name)
            # torch >= 2.10: assigning a bool turns split-K back on, so restore the caller's pair as a tuple.
            split_k = getattr(flags, name + "_split_k", None)
            setattr(flags, name, False if split_k is None else (False, split_k))
            try:
                torch.mm(a, b, out = out)
            finally:
                setattr(flags, name, old if split_k is None else (old, split_k))
        return
    out.copy_(_mm_fp32(a, b))


def _dz_t_h_into(out, dz, h):
    V8, h = _aligned(dz.shape[1]), spare_rows(h)
    _mm_into(out[:V8], spare_rows(dz[:, :V8]).t(), h)
    if V8 < dz.shape[1]:
        _mm_into(out[V8:], spare_rows(dz[:, V8:]).t(), h)


def _bwd_layout(n_keep, V, H, rows, bpl, budget, need_w, single, align):
    if single:
        R, tile = n_keep, budget // max(n_keep * bpl, 1)
    else:
        R = max(min(rows if rows > 0 else (min(_BWD_ROWS, -rows) if rows < 0 else _BWD_ROWS), n_keep), 1)
        if rows <= 0:
            R = min(R, max(budget // (min(V, 256) * bpl), 1))
        tile = budget // max(R * bpl, 1)
        if need_w:
            tile = min(tile, budget // (4 * H))
    tile = max(tile, 8)
    tile = min(V, tile - tile % (align if tile >= align else 8))
    return R, tile


@_guarded
def _logprobs_bwd_impl(hidden, weight, bias, targets, idx, n_keep, lse, ent, g, ge, block_top, lpt, temperature, mul,
                       div, cap, compute_dtype, need_h, need_w, need_b, rows, score = None, row_scale = None, ext_w = None):
    """row_scale [N] (hidden gradient only): g and score arrive divided by it; grad_h is multiplied back.
    ext_w: the head gradient is added here, one vocabulary tile at a time, and not returned."""
    device = weight.device
    N, H = hidden.shape
    V = weight.shape[0]
    n_keep = int(n_keep[0])
    idx = idx[:n_keep]
    f32 = dict(device = device, dtype = torch.float32)
    inv_t, scale, cap = _scalars(temperature, mul, div, cap)
    has_ge = ge.numel() > 0
    # Autograd hands in stride-0 gradients (from .sum()).
    g, ge, lse, ent, targets = g.contiguous(), ge.contiguous(), lse.contiguous(), ent.contiguous(), targets.contiguous()
    lpt = lpt.contiguous()
    bias = bias.contiguous() if bias is not None else None
    if n_keep == 0:
        return (torch.zeros((N, H), device = device, dtype = hidden.dtype) if need_h else hidden.new_empty(0),
                torch.zeros(weight.shape, device = device, dtype = weight.dtype) if need_w else hidden.new_empty(0),
                torch.zeros(V, device = device, dtype = bias.dtype) if need_b else hidden.new_empty(0))
    grad_h = (torch.empty if n_keep == N else torch.zeros)((N, H), device = device, dtype = hidden.dtype) \
        if need_h else hidden.new_empty(0)
    # Contiguous, as the fake kernel reports: empty_like would keep a transposed head's strides.
    grad_w = torch.empty(weight.shape, device = device, dtype = weight.dtype) if need_w and ext_w is None \
        else hidden.new_empty(0)
    grad_b = torch.zeros(V, device = device, dtype = bias.dtype) if need_b else hidden.new_empty(0)
    fp32_logits, _ = _logits_mode(device, compute_dtype)
    if compute_dtype not in _HALF or not _RECOMPUTE_FP32:
        fp32_logits = False
    budget = min(_BWD_TILE_BYTES, _budget_bytes(device))
    head_acc_mode = need_w and need_h and n_keep > V
    exact_top = block_top.numel() > 0 and _block_top_live(device, compute_dtype, rows, fp32_logits, V)
    for _ in range(2):
        bpl = _bytes_per_logit(fp32_logits and not exact_top, compute_dtype)
        single = (need_w and not head_acc_mode and not _HIP_TILES and _SINGLE_MIN_COLS > 0
                  and (rows == 0 or (rows < 0 and n_keep <= -rows))
                  and n_keep * bpl * min(V, _SINGLE_MIN_COLS) <= budget)
        align = _top_cols() if exact_top else 256
        R, tile = _bwd_layout(n_keep, V, H, rows, bpl, budget, need_w, single, align)
        if not exact_top or tile == V or tile % align == 0:
            break
        exact_top = False
    if exact_top:
        fp32_logits = False
    # The tile loop is outermost: cast each tile once, not the whole head (a transposed head keeps its strides).
    cast_tiles = need_w and not head_acc_mode and tile < V and weight.dtype != compute_dtype and weight.is_contiguous()
    w = weight if cast_tiles else weight.to(compute_dtype)
    buf = _Buffers(R, tile, device, fp32_logits, compute_dtype)
    if n_keep == N:
        tk, lk, ek, gk, gek, topk, ptk = targets, lse, ent, g, ge, block_top, lpt
    else:
        tk, lk, gk = targets.index_select(0, idx), lse.index_select(0, idx), g.index_select(0, idx)
        ptk = lpt.index_select(0, idx)
        ek = ent.index_select(0, idx) if has_ge else ent
        gek = ge.index_select(0, idx) if has_ge else ge
        topk = block_top.index_select(0, idx) if exact_top else block_top
    if score is not None and n_keep != N:
        score = tuple(x.index_select(0, idx) for x in score)
    if row_scale is not None and n_keep != N:
        row_scale = row_scale.index_select(0, idx)
    acc_b = torch.zeros(V, **f32) if need_b else None

    def tile_grad(h, a, b, first, last, wt):
        n = b - a
        x = _logits_into(h, wt, buf.buf[:n, : last - first], fp32_logits)
        dz_out = buf.buf.view(compute_dtype)[:n, : last - first] if fp32_logits else x
        dz = _row_backward(
            device, x, dz_out, tk[a:b], bias[first:last] if bias is not None else None,
            lk[a:b], ptk[a:b], ek[a:b] if has_ge else None, gk[a:b], gek[a:b] if has_ge else None, (inv_t, scale, cap), first,
            V, block_top = topk[a:b] if exact_top else None,
        )
        if score is not None:
            _score_overwrite(dz, score[0][a:b], score[1][a:b], score[2][a:b], first, last)
        if acc_b is not None:
            acc_b[first:last] += dz.sum(0, dtype = torch.float32)
        return dz

    def put_h(a, b, gh):
        if row_scale is not None:
            gh = gh.float() * row_scale[a:b].unsqueeze(1)
        if n_keep == N:
            grad_h[a:b].copy_(gh)
        else:
            grad_h.index_copy_(0, idx[a:b], gh.to(grad_h.dtype))

    def head_tile(first, last):
        return w[first:last].to(compute_dtype) if cast_tiles else w[first:last]

    head_acc = torch.zeros((V, H), **f32) if head_acc_mode else None
    with torch.autocast(device.type, enabled = False):
        if single:
            CALLS["bwd_single"] += 1
            hk = _rows_of(hidden, idx, 0, n_keep, n_keep, N).to(compute_dtype)
            acc_h = torch.zeros((n_keep, H), **f32) if need_h else None
            for first in range(0, V, tile):
                last = min(first + tile, V)
                wt = head_tile(first, last)
                dz = tile_grad(hk, 0, n_keep, first, last, wt)
                if acc_h is not None:
                    _dz_w_acc(acc_h, dz, wt)
                del wt
                if ext_w is None:
                    _dz_t_h_into(grad_w[first:last], dz, hk)
                    continue
                cols = max(budget // (4 * H) // 256 * 256, 256)
                for c in range(first, last, cols):
                    d = min(c + cols, last)
                    part = torch.empty((d - c, H), device = device, dtype = weight.dtype)
                    _dz_t_h_into(part, dz[:, c - first : d - first], hk)
                    ext_w[c:d].add_(part)
                    del part
            if acc_h is not None:
                put_h(0, n_keep, acc_h)
        elif need_w and head_acc is None:
            acc_h = torch.zeros((n_keep, H), **f32) if need_h else None
            for first in range(0, V, tile):
                last = min(first + tile, V)
                wt = head_tile(first, last)
                acc_w = torch.zeros((last - first, H), **f32)
                for a in range(0, n_keep, R):
                    b = min(a + R, n_keep)
                    h = _rows_of(hidden, idx, a, b, n_keep, N).to(compute_dtype)
                    dz = tile_grad(h, a, b, first, last, wt)
                    if acc_h is not None:
                        _dz_w_acc(acc_h[a:b], dz, wt)
                    _dz_t_h(acc_w, dz, h)
                if ext_w is None:
                    grad_w[first:last].copy_(acc_w)
                else:
                    ext_w[first:last].add_(acc_w.to(weight.dtype))
                del acc_w, wt
            if acc_h is not None:
                put_h(0, n_keep, acc_h)
        else:
            acc_h = torch.zeros((R, H), **f32) if (need_h and tile < V) else None
            for a in range(0, n_keep, R):
                b = min(a + R, n_keep)
                h = _rows_of(hidden, idx, a, b, n_keep, N).to(compute_dtype)
                if acc_h is not None:
                    acc_h[: b - a].zero_()
                for first in range(0, V, tile):
                    last = min(first + tile, V)
                    dz = tile_grad(h, a, b, first, last, w[first:last])
                    if head_acc is not None:
                        _dz_t_h(head_acc[first:last], dz, h)
                    if not need_h:
                        continue
                    if acc_h is None:
                        put_h(a, b, _dz_w(dz, w[first:last]))
                    else:
                        _dz_w_acc(acc_h[: b - a], dz, w[first:last])
                if acc_h is not None:
                    put_h(a, b, acc_h[: b - a])
            if head_acc is not None and ext_w is not None:
                ext_w.add_(head_acc.to(weight.dtype))
            elif head_acc is not None:
                grad_w.copy_(head_acc)
    if acc_b is not None:
        grad_b.copy_(acc_b)
    return grad_h, grad_w, grad_b


_OPS = getattr(torch, "_unsloth_fused_linear_ops", None)
if _OPS is None:
    from torch.library import custom_op

    @custom_op(f"unsloth_zoo::{_CE_OP}", mutates_args = ())
    def _ce_op(
        hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], targets: torch.Tensor,
        divisor: torch.Tensor, scaling: torch.Tensor, ignore_index: int, mul: float, div: float, cap: float,
        label_smoothing: float, logits_bias: Optional[torch.Tensor], compute_dtype: torch.dtype,
        need_h: bool, need_w: bool, need_b: bool, fp32_head_grad: bool, rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        CALLS["ce"] += 1
        return _OPS["ce_impl"](hidden, weight, bias, targets, divisor, scaling, ignore_index, mul, div, cap,
                               label_smoothing, logits_bias, compute_dtype, need_h, need_w, need_b, fp32_head_grad,
                               rows)

    @_ce_op.register_fake
    def _ce_fake(hidden, weight, bias, targets, divisor, scaling, ignore_index, mul, div, cap, label_smoothing,
                 logits_bias, compute_dtype, need_h, need_w, need_b, fp32_head_grad, rows):
        return (
            torch.empty((), device = weight.device, dtype = torch.float32),
            hidden.new_empty(hidden.shape) if need_h else hidden.new_empty(0),
            weight.new_empty(weight.shape) if need_w else hidden.new_empty(0),
            bias.new_empty(bias.shape) if need_b else hidden.new_empty(0),
        )

    def _ce_setup(ctx, inputs, output):
        loss, grad_h, grad_w, grad_b = output
        ctx.mark_non_differentiable(grad_h, grad_w, grad_b)
        # Otherwise autograd materializes zero gradients for the stored-gradient outputs in every backward.
        ctx.set_materialize_grads(False)
        ctx.need = inputs[13:16]
        ctx.save_for_backward(grad_h, grad_w, grad_b, inputs[5])
        ctx.owned = _owned_ptrs((grad_h, grad_w, grad_b))

    def _ce_backward(ctx, grad_loss, *_):
        if grad_loss is None:
            return (None,) * 18
        grad_h, grad_w, grad_b, scaling = ctx.saved_tensors
        # fp32 factor, not rounded to half.
        acc = torch.float64 if grad_loss.device.type in ("cuda", "cpu") else torch.float32
        s = grad_loss.to(acc) / scaling.to(acc)
        need_h, need_w, need_b = ctx.need
        if need_w and type(s) is torch.Tensor and not torch.compiler.is_compiling():
            _HEAD_S["last"] = s.detach()
        scale = _stored_grad_scaler(s, (grad_h, grad_w, grad_b), ctx)
        out_h = scale(grad_h) if need_h else None
        out_w = scale(grad_w) if need_w else None
        out_b = scale(grad_b) if need_b else None
        return (out_h, out_w, out_b) + (None,) * 15

    _ce_op.register_autograd(_ce_backward, setup_context = _ce_setup)

    @custom_op(f"unsloth_zoo::{_LP_OP}", mutates_args = ())
    def _lp_op(
        hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], targets: torch.Tensor,
        mask: Optional[torch.Tensor], temperature: float, mul: float, div: float, cap: float,
        compute_dtype: torch.dtype, want_ent: bool, want_mean: bool, want_lssp: bool, want_top1: bool,
        want_u: bool, need_h: bool, need_w: bool, need_b: bool, rows: int, ent_lazy: bool, top1_half: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        CALLS["logprobs"] += 1
        return _OPS["lp_impl"](hidden, weight, bias, targets, mask, temperature, mul, div, cap, compute_dtype,
                               want_ent, want_mean, want_lssp, want_top1, want_u, rows,
                               (need_h or need_w or need_b) and not want_u, need_w, top1_half)

    @_lp_op.register_fake
    def _lp_fake(hidden, weight, bias, targets, mask, temperature, mul, div, cap, compute_dtype,
                 want_ent, want_mean, want_lssp, want_top1, want_u, need_h, need_w, need_b, rows, ent_lazy,
                 top1_half = False):
        N = hidden.shape[0]
        f32 = dict(device = weight.device, dtype = torch.float32)
        e = lambda: torch.empty(0, **f32)  # noqa: E731
        u_dtype = _u_dtype(hidden.dtype)
        return (
            torch.empty(N, **f32),
            torch.empty(N, **f32) if want_ent else e(),
            torch.empty(N, **f32) if want_mean else e(),
            torch.empty(N, **f32) if want_lssp else e(),
            torch.empty(N if want_top1 else 0, device = weight.device, dtype = torch.bool),
            torch.empty((N, hidden.shape[1]), device = weight.device, dtype = u_dtype) if want_u
            else hidden.new_empty(0),
            torch.empty(N, **f32),
            torch.empty(_block_top_shape(N, weight.shape[0], weight.device, compute_dtype,
                                         (need_h or need_w or need_b) and not want_u and need_w and not cap), **f32),
            torch.empty(N, device = targets.device, dtype = torch.long),
            torch.empty(1, device = "cpu", dtype = torch.long),
            torch.empty(N, **f32),
        )

    def _lp_setup(ctx, inputs, output):
        logps, ent, mean, lssp, top1, u, lse, block_top, idx, n_keep, lpt = output
        ctx.mark_non_differentiable(mean, lssp, top1, u, lse, block_top, idx, n_keep, lpt)
        ctx.set_materialize_grads(False)
        (hidden, weight, bias, targets, mask, temperature, mul, div, cap, compute_dtype,
         want_ent, want_mean, want_lssp, want_top1, want_u, need_h, need_w, need_b, rows, ent_lazy, *_) = inputs
        ctx.want_u = want_u
        # Read the permission now: the ContextVar is reset before backward runs.
        manual = _GRPO_MANUAL_DDP.get() if need_w and not torch.compiler.is_compiling() else None
        ctx.manual_ddp = weakref.ref(manual[1]) if manual is not None and manual[0] is weight else None
        # Lazy entropy: its gradient is recomputed only when one arrives (a logged entropy costs nothing).
        ctx.ent_lazy = bool(want_u and ent_lazy and want_ent)
        ctx.need = (need_h, need_w, need_b)
        ctx.args = (temperature, mul, div, cap, compute_dtype, rows)
        ctx.has_bias = bias is not None
        ctx.has_mask = mask is not None
        ctx.hidden_dtype = hidden.dtype
        # lpt: log p_t for the backward's target column (logps unless the exact target logit is on).
        if ctx.ent_lazy:
            ctx.save_for_backward(u, hidden, weight, bias, targets, idx, n_keep, lse, ent, lpt)
        elif want_u:
            ctx.save_for_backward(u)
        else:
            ctx.save_for_backward(hidden, weight, bias, targets, idx, n_keep, lse, ent, block_top, lpt)

    def _lp_backward(ctx, g_logps, g_ent, *_):
        need_h, need_w, need_b = ctx.need
        none = (None,) * 20
        if ctx.want_u:
            if not need_h:
                return (None,) + none
            if ctx.ent_lazy and g_ent is not None:
                _, hidden, weight, bias, targets, idx, n_keep, lse, ent, lpt = ctx.saved_tensors
                temperature, mul, div, cap, compute_dtype, rows = ctx.args
                g = g_logps.float() if g_logps is not None else torch.zeros_like(lse)
                gh, _, _ = getattr(torch.ops.unsloth_zoo, _LP_BWD_OP)(
                    hidden, weight, bias, targets, idx, n_keep, lse, ent, g, g_ent.float(), lse.new_empty(0), lpt,
                    temperature, mul, div, cap, compute_dtype, True, False, False, rows,
                )
                return (gh,) + none
            if g_logps is None:
                return (None,) + none
            return (torch.ops.unsloth_zoo.fused_linear_scale_rows(ctx.saved_tensors[0], g_logps, ctx.hidden_dtype),) + none
        hidden, weight, bias, targets, idx, n_keep, lse, ent, block_top, lpt = ctx.saved_tensors
        if g_logps is None and g_ent is None:
            return (None,) + none
        g = g_logps.float() if g_logps is not None else torch.zeros_like(lse)
        ge = g_ent.float() if (g_ent is not None and ent.numel() > 0) else lse.new_empty(0)
        temperature, mul, div, cap, compute_dtype, rows = ctx.args
        if need_w and _head_grad_ready(weight, ctx.manual_ddp):
            CALLS["lp_head_inplace"] += 1
            gh, _, gb = _OPS["lp_bwd_impl"](
                hidden, weight, bias, targets, idx, n_keep, lse, ent, g, ge, block_top, lpt, temperature, mul, div, cap,
                compute_dtype, need_h, True, need_b, rows, ext_w = weight.grad,
            )
            return (gh if need_h else None, None, gb if need_b else None) + (None,) * 18
        gh, gw, gb = getattr(torch.ops.unsloth_zoo, _LP_BWD_OP)(
            hidden, weight, bias, targets, idx, n_keep, lse, ent, g, ge, block_top, lpt, temperature, mul, div, cap,
            compute_dtype, need_h, need_w, need_b, rows,
        )
        return (gh if need_h else None, gw if need_w else None, gb if need_b else None) + (None,) * 18

    _lp_op.register_autograd(_lp_backward, setup_context = _lp_setup)

    @custom_op(f"unsloth_zoo::{_LP_BWD_OP}", mutates_args = ())
    def _lp_bwd_op(
        hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], targets: torch.Tensor,
        idx: torch.Tensor, n_keep: torch.Tensor, lse: torch.Tensor, ent: torch.Tensor, g: torch.Tensor,
        ge: torch.Tensor, block_top: torch.Tensor, lpt: torch.Tensor, temperature: float, mul: float, div: float, cap: float,
        compute_dtype: torch.dtype, need_h: bool, need_w: bool, need_b: bool, rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        CALLS["logprobs_bwd"] += 1
        return _OPS["lp_bwd_impl"](hidden, weight, bias, targets, idx, n_keep, lse, ent, g, ge, block_top, lpt,
                                   temperature, mul, div, cap, compute_dtype, need_h, need_w, need_b, rows)

    @_lp_bwd_op.register_fake
    def _lp_bwd_fake(hidden, weight, bias, targets, idx, n_keep, lse, ent, g, ge, block_top, lpt, temperature, mul, div,
                     cap, compute_dtype, need_h, need_w, need_b, rows):
        return (
            hidden.new_empty(hidden.shape) if need_h else hidden.new_empty(0),
            weight.new_empty(weight.shape) if need_w else hidden.new_empty(0),
            bias.new_empty(bias.shape) if need_b else hidden.new_empty(0),
        )

    @custom_op("unsloth_zoo::fused_linear_scale_rows", mutates_args = ())
    def _scale_rows_op(u: torch.Tensor, g: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return _OPS["scale_rows_impl"](u, g, dtype)

    @_scale_rows_op.register_fake
    def _scale_rows_fake(u, g, dtype):
        return u.new_empty(u.shape, dtype = dtype)

    _OPS = {}
    torch._unsloth_fused_linear_ops = _OPS

_ASSERT_ASYNC_MSG = "msg" in torch.ops.aten._assert_async.overloads()


def _ce_checked(hidden, weight, bias, targets, divisor, scaling, ignore_index, *args, **kwargs):
    # Raise like F.cross_entropy; on GPU a device-side assert, since a host read would sync every step.
    V = weight.shape[0]
    bad = (targets != ignore_index) & ((targets < 0) | (targets >= V))
    if targets.is_cuda:
        ok = torch.logical_not(bad.any())
        if _ASSERT_ASYNC_MSG:
            torch._assert_async(ok, f"Unsloth: cross entropy target out of bounds for a vocabulary of {V}")
        else:
            torch._assert_async(ok)
    elif bool(bad.any()):
        raise IndexError(f"Unsloth: cross entropy target {int(targets[bad][0])} is out of bounds for a vocabulary "
                         f"of {V} (ignore_index = {ignore_index}).")
    return _ce_impl(hidden, weight, bias, targets, divisor, scaling, ignore_index, *args, **kwargs)


# Bodies are looked up at call time, so a reloaded module serves the registered ops.
_OPS["ce_impl"] = _ce_checked
_OPS["lp_impl"] = _logprobs_impl
_OPS["lp_bwd_impl"] = _logprobs_bwd_impl


# One vocabulary pass for all ids: the top-logit id gets the exact log-prob, others shift by logit gaps.
_SCORE_OP = "fused_linear_score_logprobs_v3"
_SCORE_BWD_OP = "fused_linear_score_logprobs_bwd_v3"
CALLS.setdefault("score_logprobs", 0)


def _score_ids(targets, mask, score_ids, V, device):
    N = targets.shape[0]
    ids = torch.cat([targets.reshape(N, 1), score_ids.reshape(N, score_ids.shape[-1])], 1).to(device = device, dtype = torch.long)
    valid = (ids >= 0) & (ids < V)
    if mask is not None:
        valid &= mask.to(device = device, dtype = torch.bool).reshape(N, 1)
    return torch.where(valid, ids, torch.zeros_like(ids)), valid


def _score_dupes(ids, valid, gall = None):
    """write: first occurrence of each valid id per row; scored: id is in a score column; g_id: summed grad per id."""
    N, K = ids.shape
    earlier = torch.ones((K, K), device = ids.device, dtype = torch.bool).tril(-1)
    g_id = torch.empty_like(gall) if gall is not None else None
    write = torch.empty_like(valid)
    scored = torch.empty_like(valid)
    step = max(1, (1 << 22) // (K * K))
    for a in range(0, N, step):
        b = min(a + step, N)
        v = valid[a:b]
        same = v.unsqueeze(2) & v.unsqueeze(1) & (ids[a:b].unsqueeze(2) == ids[a:b].unsqueeze(1))
        if gall is not None:
            g_id[a:b] = (same.to(gall.dtype) * gall[a:b].unsqueeze(1)).sum(-1)
        write[a:b] = v & ~(same & earlier).any(-1)
        scored[a:b] = same[:, :, 1:].any(-1)
    return g_id, write, scored


@_smaller_when_full
def _score_tail(hidden, weight, bias, ids, inset, inv_t, scale, cap, compute_dtype, half_logits = False, rows = 0):
    """log(1 - sum p) over the distinct score ids (inset), without cancellation; 0 for rows without ids."""
    N = hidden.shape[0]
    V = weight.shape[0]
    out = torch.zeros(N, device = weight.device, dtype = _stat_dtype(compute_dtype))
    w = weight.to(compute_dtype).t()
    # 16 B/element: headroom for the in-place fp32 tile and its reduction temporaries.
    step = max(1, min(N, (1 << 26) // max(V, 1), _budget_bytes(weight.device) // (16 * max(V, 1))))
    if rows != 0:
        step = max(1, min(step, abs(rows)))
    with torch.autocast(weight.device.type, enabled = False):
        for a in range(0, N, step):
            b = min(a + step, N)
            x = _mm_fp32(hidden[a:b].to(compute_dtype), w)
            if half_logits:
                x = x.to(compute_dtype).to(out.dtype)
            # Safe to mutate: x is private here and no transform derivative consumes it.
            if bias is not None:
                x.add_(bias.to(x.dtype))
            if scale != 1.0:
                x.mul_(scale)
            if cap != 0.0:
                x.div_(cap).tanh_().mul_(cap)
            z = x.mul_(inv_t)
            lse_in = torch.where(inset[a:b], z.gather(1, ids[a:b]), -math.inf).logsumexp(-1)
            hit = torch.where(inset[a:b], -math.inf, math.inf).to(z.dtype)
            z.scatter_reduce_(1, ids[a:b], hit, "amin")
            # logsumexp in place on the dead tile (no second fp32 tile); inf maxima zeroed as torch does.
            maximum = z.amax(-1)
            maximum.masked_fill_(maximum.abs() == math.inf, 0.0)
            lse_out = z.sub_(maximum[:, None]).exp_().sum(-1).log_().add_(maximum)
            out[a:b] = -torch.nn.functional.softplus(lse_in - lse_out)
            del z, x
    return out.clamp_min(math.log(torch.finfo(torch.float32).tiny))


def _score_logits(hidden, weight, bias, ids, compute_dtype, half_logits):
    N, K = ids.shape
    H = hidden.shape[1]
    out = torch.empty((N, K), device = weight.device, dtype = _stat_dtype(compute_dtype))
    step = max(1, min(N, (1 << 24) // max(K * H, 1)))
    with torch.autocast(weight.device.type, enabled = False):
        for a in range(0, N, step):
            b = min(a + step, N)
            rows = weight.index_select(0, ids[a:b].reshape(-1)).view(b - a, K, H).to(compute_dtype)
            dots = _bmm_fp32(rows, hidden[a:b].to(compute_dtype).unsqueeze(-1)).squeeze(-1)
            # Round as the vocabulary pass does, so ids share its normalization.
            out[a:b] = (dots.to(compute_dtype) if half_logits else dots).to(out.dtype)
    if bias is not None:
        out += bias.to(out.dtype)[ids]
    return out


def _score_overwrite(dz, ids, vals, write, first, last):
    # Plain scatter keeps inf/NaN dz; unwritten entries repeat the first written (column, value) pair.
    loc = ids - first
    ok = write & (loc >= 0) & (loc < last - first)
    loc = loc.clamp(0, last - first - 1)
    vals = vals.to(dz.dtype)
    j = ok.to(torch.uint8).argmax(-1, keepdim = True)
    has = ok.any(-1, keepdim = True)
    loc_j = torch.where(has, loc.gather(1, j), torch.zeros_like(j))
    val_j = torch.where(has, vals.gather(1, j), dz[:, :1])
    dz.scatter_(1, torch.where(ok, loc, loc_j), torch.where(ok, vals, val_j))


def _score_impl(hidden, weight, bias, targets, mask, score_ids, temperature, mul, div, cap, compute_dtype,
                need_any, need_w, rows, want_tail = False, want_entropy = False):
    device = weight.device
    V = weight.shape[0]
    ids, valid = _score_ids(targets, mask, score_ids, V, device)
    inv_t, scale, cap_ = _scalars(temperature, mul, div, cap)
    fp32_logits, exact_mode = _logits_mode(device, compute_dtype)
    if need_any and not _RECOMPUTE_FP32:
        fp32_logits = False
    half_logits = compute_dtype in _HALF and not fp32_logits and not exact_mode
    x = _score_logits(hidden, weight, bias, ids, compute_dtype, half_logits)
    z = _torch_transform(x, scale, cap_)[0] * inv_t
    pick = torch.where(valid, z, torch.full_like(z, -math.inf)).argmax(-1, keepdim = True)
    ref = torch.where(valid.any(-1), ids.gather(1, pick).squeeze(1), torch.full_like(ids[:, 0], -1))
    logps, entropy, _, _, _, _, lse, block_top, idx, n_keep, lpt = _OPS["lp_impl"](
        hidden, weight, bias, ref, None, temperature, mul, div, cap, compute_dtype,
        want_entropy, False, False, False, False, rows, need_any, need_w,
    )
    lp = torch.where(valid, logps.to(z.dtype).unsqueeze(1) + (z - z.gather(1, pick)), torch.zeros_like(z))
    if want_tail:
        _, write, scored = _score_dupes(ids, valid)
        tail = _score_tail(hidden, weight, bias, ids, write & scored, inv_t, scale, cap, compute_dtype, half_logits,
                           rows).float()
    else:
        tail = torch.zeros_like(lse)
    lp = lp.float()
    # clone: one-row slices are contiguous views of lp, which a custom op may not return.
    return lp[:, 0].clone(), lp[:, 1:].clone(), tail, lse, block_top, idx, n_keep, lpt, ref, x, entropy


def _score_bwd_impl(hidden, weight, bias, targets, mask, score_ids, ref, x, idx, n_keep, lse, lpt, block_top, tail, g, gs,
                    gt, temperature, mul, div, cap, compute_dtype, need_h, need_w, need_b, rows):
    device = weight.device
    N = hidden.shape[0]
    ids, valid = _score_ids(targets, mask, score_ids, weight.shape[0], device)
    sd = x.dtype
    gall = torch.cat([g.reshape(N, 1), gs.reshape(N, gs.shape[-1])], 1).to(device = device, dtype = sd)
    gall = torch.where(valid, gall, torch.zeros_like(gall))
    inv_t, scale, cap_ = _scalars(temperature, mul, div, cap)
    xt, d = _torch_transform(x, scale, cap_)
    z = xt * inv_t
    is_ref = valid & (ids == ref.unsqueeze(1))
    z_ref = torch.where(is_ref, z, torch.full_like(z, -math.inf)).amax(-1, keepdim = True)
    lp_ref = lpt.to(sd).unsqueeze(1)
    G = gall.sum(-1, keepdim = True)
    g_id, write, scored = _score_dupes(ids, valid, gall)
    lp_col = torch.where(is_ref, lp_ref, lp_ref + (z - z_ref))
    p_col = torch.where(write, torch.exp(lp_col), torch.zeros_like(lp_col))
    # dlog T/dz_v = p_v/T - p_v off ids, -p_v on; off part joins G as -gt(1/T - 1), ids written directly.
    gt = gt.to(device = device, dtype = sd).unsqueeze(1)
    tl = tail.to(sd).unsqueeze(1)
    # The fp32 value of the forward clamp, whatever the default dtype / device.
    floor = torch.tensor(math.log(torch.finfo(torch.float32).tiny), dtype = torch.float32, device = "cpu").item()
    live = (tail.float() > floor).unsqueeze(1) & (write & scored).any(-1, keepdim = True)
    # Tiny T: off-id p_v flush to 0, so pass lse + log T with G scaled by T, unless fp32 would overflow.
    shift = live & (tl <= -69.0)
    G_shift = G * torch.exp(tl) + gt * torch.expm1(tl)
    live = live & (~shift | (G_shift.abs() * torch.exp(-tl) < 1e38))
    shift = shift & live
    gt = torch.where(live, gt, torch.zeros_like(gt))
    # Reference column: -g_other - G expm1(log p_ref) avoids cancellation when p ~ 1.
    g_other = torch.where(is_ref, torch.zeros_like(gall), gall).sum(-1, keepdim = True)
    # Written columns add their tail term here, also a target that is not one of the score ids.
    t_col = torch.where(scored, -p_col, torch.exp(lp_col - tl) - p_col)
    val = torch.where(is_ref, -g_other - G * torch.expm1(lp_ref), g_id - G * torch.exp(lp_col)) + gt * t_col
    chain = inv_t * scale
    dz = val * (chain if d is None else d * chain)
    dz = torch.where(write, dz, torch.zeros_like(dz))
    G_base = G.squeeze(1).float()
    G_shift = (G * torch.exp(tl) + gt * torch.expm1(tl)).squeeze(1).float()
    shift = shift.squeeze(1)
    gt = gt.squeeze(1).float()
    G = torch.where(shift, G_shift, G_base - gt * torch.expm1(-tail.float()))
    lse = torch.where(shift, lse + tail.to(lse.dtype), lse)
    row_scale = None
    if compute_dtype == torch.float16 and need_h and not need_w and not need_b:
        # fp16 dz = g * p can flush to 0; rescale rows by an exact power of two so max is ~16384.
        bound = torch.maximum(G_base.abs() + gt.abs(), dz.abs().amax(-1).float()) * max(abs(inv_t * scale), 1.0)
        row_scale = torch.exp2(torch.ceil(torch.log2(bound.clamp_min(1e-30) / 16384.0)))
        row_scale = torch.where(bound > 0, row_scale, torch.ones_like(row_scale))
        G = G / row_scale
        dz = dz / row_scale.to(dz.dtype).unsqueeze(1)
    return _OPS["lp_bwd_impl"](
        hidden, weight, bias, ref, idx, n_keep, lse, lse.new_empty(0), G, lse.new_empty(0),
        block_top, lpt, temperature, mul, div, cap, compute_dtype, need_h, need_w, need_b, rows,
        score = (ids, dz, write), row_scale = row_scale,
    )


_OPS["score_v3_impl"] = _score_impl
_OPS["score_bwd_v3_impl"] = _score_bwd_impl
if not _OPS.get("score_v3_registered", False):
    from torch.library import custom_op as _custom_op

    @_custom_op(f"unsloth_zoo::{_SCORE_OP}", mutates_args = ())
    def _score_op(
        hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], targets: torch.Tensor,
        mask: Optional[torch.Tensor], score_ids: torch.Tensor, temperature: float, mul: float, div: float,
        cap: float, compute_dtype: torch.dtype, need_h: bool, need_w: bool, need_b: bool, rows: int,
        want_tail: bool, want_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _OPS["calls"]["score_logprobs"] = _OPS["calls"].get("score_logprobs", 0) + 1
        return _OPS["score_v3_impl"](hidden, weight, bias, targets, mask, score_ids, temperature, mul, div, cap,
                                  compute_dtype, need_h or need_w or need_b, need_w, rows, want_tail, want_entropy)

    @_score_op.register_fake
    def _score_fake(hidden, weight, bias, targets, mask, score_ids, temperature, mul, div, cap, compute_dtype,
                    need_h, need_w, need_b, rows, want_tail, want_entropy):
        N = hidden.shape[0]
        K = score_ids.shape[-1]
        device = weight.device
        f32 = dict(device = device, dtype = torch.float32)
        return (
            torch.empty(N, **f32),
            torch.empty((N, K), **f32),
            torch.empty(N, **f32),
            torch.empty(N, **f32),
            torch.empty(_block_top_shape(N, weight.shape[0], device, compute_dtype,
                                         (need_h or need_w or need_b) and need_w and not cap), **f32),
            torch.empty(N, device = device, dtype = torch.long),
            torch.empty(1, device = "cpu", dtype = torch.long),
            torch.empty(N, **f32),
            torch.empty(N, device = device, dtype = torch.long),
            torch.empty((N, K + 1), device = device, dtype = _stat_dtype(compute_dtype)),
            torch.empty(N if want_entropy else 0, **f32),
        )

    def _score_setup(ctx, inputs, output):
        logps, score, tail, lse, block_top, idx, n_keep, lpt, ref, x, entropy = output
        ctx.mark_non_differentiable(lse, block_top, idx, n_keep, lpt, ref, x, entropy)
        ctx.set_materialize_grads(False)
        (hidden, weight, bias, targets, mask, score_ids, temperature, mul, div, cap, compute_dtype,
         need_h, need_w, need_b, rows, _, _) = inputs
        ctx.need = (need_h, need_w, need_b)
        ctx.args = (temperature, mul, div, cap, compute_dtype, rows)
        ctx.save_for_backward(hidden, weight, bias, targets, mask, score_ids, ref, x, idx, n_keep, lse, lpt,
                              block_top, tail)

    def _score_backward(ctx, g_logps, g_score, g_tail, *_):
        need_h, need_w, need_b = ctx.need
        if (g_logps is None and g_score is None and g_tail is None) or not (need_h or need_w or need_b):
            return (None,) * 17
        hidden, weight, bias, targets, mask, score_ids, ref, x, idx, n_keep, lse, lpt, block_top, tail = \
            ctx.saved_tensors
        g = g_logps.float() if g_logps is not None else torch.zeros_like(lse)
        gs = g_score.float() if g_score is not None else torch.zeros(x.shape[0], x.shape[1] - 1, device = lse.device,
                                                                     dtype = torch.float32)
        gt = g_tail.float() if g_tail is not None else torch.zeros_like(lse)
        temperature, mul, div, cap, compute_dtype, rows = ctx.args
        gh, gw, gb = getattr(torch.ops.unsloth_zoo, _SCORE_BWD_OP)(
            hidden, weight, bias, targets, mask, score_ids, ref, x, idx, n_keep, lse, lpt, block_top, tail, g, gs, gt,
            temperature, mul, div, cap, compute_dtype, need_h, need_w, need_b, rows,
        )
        return (gh if need_h else None, gw if need_w else None, gb if need_b else None) + (None,) * 14

    _score_op.register_autograd(_score_backward, setup_context = _score_setup)

    @_custom_op(f"unsloth_zoo::{_SCORE_BWD_OP}", mutates_args = ())
    def _score_bwd_op(
        hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], targets: torch.Tensor,
        mask: Optional[torch.Tensor], score_ids: torch.Tensor, ref: torch.Tensor, x: torch.Tensor,
        idx: torch.Tensor, n_keep: torch.Tensor, lse: torch.Tensor, lpt: torch.Tensor, block_top: torch.Tensor,
        tail: torch.Tensor, g: torch.Tensor, gs: torch.Tensor, gt: torch.Tensor, temperature: float, mul: float,
        div: float, cap: float, compute_dtype: torch.dtype, need_h: bool, need_w: bool, need_b: bool, rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _OPS["score_bwd_v3_impl"](hidden, weight, bias, targets, mask, score_ids, ref, x, idx, n_keep, lse, lpt,
                                      block_top, tail, g, gs, gt, temperature, mul, div, cap, compute_dtype, need_h,
                                      need_w, need_b, rows)

    @_score_bwd_op.register_fake
    def _score_bwd_fake(hidden, weight, bias, targets, mask, score_ids, ref, x, idx, n_keep, lse, lpt, block_top, tail,
                        g, gs, gt, temperature, mul, div, cap, compute_dtype, need_h, need_w, need_b, rows):
        return (
            hidden.new_empty(hidden.shape) if need_h else hidden.new_empty(0),
            weight.new_empty(weight.shape) if need_w else hidden.new_empty(0),
            bias.new_empty(bias.shape) if need_b else hidden.new_empty(0),
        )

    _OPS["score_v3_registered"] = True


def _scale_rows_impl(u, g, dtype, out = None):
    # half * 0-dim fp32 would round g to half.
    sd = _stat_dtype(u.dtype)
    g = g.reshape(-1, 1).to(device = u.device, dtype = sd)
    one = g.shape[0] == 1
    if out is None:
        out = torch.empty(u.shape, device = u.device, dtype = dtype)
    if sd == torch.float32 and u.is_contiguous() and u.numel() > 0 and _use_triton(u.device):
        n = u.numel()
        block = 4096
        g = g.contiguous()

        def run():
            _fl_scale_kernel[(triton.cdiv(n, block),)](
                u, g, out, n, max(n // max(u.shape[0], 1), 1) if u.dim() > 1 else 1, PER_ROW = not one,
                BLOCK = block, num_warps = 8, enable_fp_fusion = True,
            )
        err = None
        for _ in range(2):
            try:
                _launch(u.device, run)
                return out
            except out_of_memory_errors():
                raise
            except Exception as e:
                if type(e).__module__.startswith("torch._dynamo"):
                    raise
                # Text only: the exception's traceback holds this frame, a cycle that pins its tensors.
                err = f"{type(e).__name__}: {e}"
        _TRITON_BROKEN.add(u.device)
        warnings.warn(f"Unsloth: fused linear Triton kernel failed on {u.device} ({err}); "
                      f"using the torch path.", stacklevel = 2)
    u2, out2 = (u.reshape(-1, 1), out.reshape(-1, 1)) if u.dim() == 1 else (u, out)
    step = 8192
    for a in range(0, u2.shape[0], step):
        b = min(a + step, u2.shape[0])
        ga = g if one else g[a:b]
        torch.mul(u2[a:b].to(sd), ga, out = out2[a:b]) if dtype == sd else out2[a:b].copy_(u2[a:b].to(sd) * ga)
    return out


def _scale_rows_inplace_impl(u, g):
    # Triton retry is safe in place: a launch that raises wrote nothing.
    return _scale_rows_impl(u, g, u.dtype, out = u)


_KEEP_GRAPH = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)
# torch 2.8+; older torch relies on the address check only.
_TOP_SAVED_HOOKS = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)


def _owned_ptrs(stored):
    """None under a saved-tensor hook: it may return one shared buffer for equal tensors, scaled twice in place."""
    if torch.compiler.is_compiling():
        return None
    try:
        if _TOP_SAVED_HOOKS is not None and _TOP_SAVED_HOOKS(True) is not None:
            return None
        return tuple(x.data_ptr() for x in stored)
    except (RuntimeError, TypeError):  # fake / functional tensors have no storage
        return None


def _owns(ctx, saved):
    owned = getattr(ctx, "owned", None)
    return owned is not None and owned == tuple(x.data_ptr() for x in saved)


def _stored_grad_scaler(s, saved, ctx = None):
    """In place only in eager backward without retain_graph, on contiguous buffers the op still owns."""
    inplace = _OPS.get("scale_rows_inplace")
    if (
        inplace is not None
        and _KEEP_GRAPH is not None
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and all(type(x) is torch.Tensor and not x.requires_grad and x.is_contiguous() for x in saved)
        and _owns(ctx, saved)
    ):
        try:
            keep = _KEEP_GRAPH()
        except RuntimeError:  # not inside a backward pass
            keep = True
        if not keep:
            return lambda x: inplace(x, s)
    return lambda x: torch.ops.unsloth_zoo.fused_linear_scale_rows(x, s, x.dtype)


_OPS["scale_rows_impl"] = _scale_rows_impl
_OPS["scale_rows_inplace"] = _scale_rows_inplace_impl
if "calls" in _OPS:
    CALLS = _OPS["calls"]
else:
    _OPS["calls"] = CALLS
CALLS.setdefault("jsd", 0)


# Generalized JSD, student vs frozen teacher head (TRL GKDTrainer.generalized_jsd_loss).
_JSD_OP = "fused_linear_jsd_v3"
# Live [rows, vocab] buffers per eager chunk in the statistic dtype.
_JSD_BUFFERS = 4
_JSD_CHUNK_BYTES = max(int(_env_float("UNSLOTH_FUSED_LINEAR_JSD_CHUNK_MB", 1024) * 1024**2), 1)


def _jsd_rows(rows, n_rows, V, bytes_per_row):
    if rows > 0:
        return rows
    fit = max(_JSD_CHUNK_BYTES // max(bytes_per_row * V, 1), 1)
    auto = min(max(1 << (fit.bit_length() - 1), 16), _MAX_ROWS)
    return min(auto, -rows) if rows < 0 else auto


def _jsd_logprobs(h, w, bias, scale, cap, inv_t, sd, device):
    x = _jsd_logits(h, w, bias, sd)
    if scale != 1.0:
        x.mul_(scale)
    if cap != 0.0:
        x.div_(cap).tanh_().mul_(cap)
    if inv_t != 1.0:
        x.mul_(inv_t)
    x = x.to(device)
    lse = torch.logsumexp(x, dim = -1, keepdim = True)
    x.sub_(lse)
    return x, lse


def _jsd_logits(h, w, bias, sd):
    # On HIP fp16 _mm_fp32 is the bounded half-result GEMM: raw logits past 65504 stay finite.
    x = _mm_fp32(h, w.t()) if sd == torch.float32 else (h.to(sd) @ w.to(sd).t())
    if bias is not None:
        x.add_(bias.to(sd))
    return x


def _jsd_apply(dzc, h, w, grad_h, acc_w, idx, a, b, n_keep, N, ratio, need_h, need_w, sd):
    if need_h:
        gh = _dz_w(dzc, w) if sd == torch.float32 else dzc @ w
        if ratio is not None:
            gh.mul_(ratio)
        if n_keep == N:
            grad_h[a:b].copy_(gh)
        else:
            grad_h.index_copy_(0, idx[a:b], gh.to(grad_h.dtype))
    if need_w:
        _dz_t_h(acc_w, dzc, h)


def _jsd_peak(l_j, others):
    """log1p(-others) for the top token: confident fp32 x_j - lse rounds to 0 and collapses KL / dz."""
    return torch.where(others < 0.5, torch.log1p(-others), l_j)


def _jsd_log_mix(delta, beta, onemb = None):
    """log((1-b) + b exp(delta)), exactly 0 at delta = 0: else Adam amplifies a spurious p = q gradient."""
    onemb = 1.0 - beta if onemb is None else onemb
    u = torch.expm1(delta.clamp_max(80.0)) * beta
    # log1p keeps a small (1-b) share; use log space where u < -1/2 or exp overflows (delta > 80).
    lse = torch.logaddexp(delta + math.log(beta), torch.full_like(delta, math.log(onemb)))
    return torch.where((delta <= 80.0) & (u >= -0.5), torch.log1p(u), lse)


def _jsd_peak_mix(ls_j, lt_j, p_o, q_o, beta):
    """(ls_j - m_j, lt_j - m_j) with m_j = log((1-b) p_j + b q_j), each its own log-mix to avoid cancellation."""
    return -_jsd_log_mix(lt_j - ls_j, beta), -_jsd_log_mix(ls_j - lt_j, 1.0 - beta, beta)


def _jsd_peak_dz(ls_j, lt_j, p_o, q_o):
    """beta 0 top-token dz: q_o - p_o if both confident (p_j - q_j cancels), else direct."""
    return torch.where((p_o < 0.5) & (q_o < 0.5), q_o - p_o, ls_j.exp() - lt_j.exp())


def _jsd_chunk(ls, lt, beta, want_grad):
    """Consumes ls/lt. M = (1-b)p + bq; interior dz = (1-b)(g - p sum g), g = p (ls - m). Returns (row, dz)."""
    lowest = torch.finfo(ls.dtype).min
    ls.clamp_min_(lowest)
    lt.clamp_min_(lowest)
    if beta == 0.0:
        j = ls.argmax(-1, keepdim = True)
        ls_j, lt_j = ls.gather(1, j), lt.gather(1, j)
        q = lt.exp().scatter_(1, j, 0.0)
        q_o = q.sum(-1, keepdim = True)
        lt.sub_(ls).mul_(q)
        p = ls.exp_().scatter_(1, j, 0.0)
        p_o = p.sum(-1, keepdim = True)
        dz_j = _jsd_peak_dz(ls_j, lt_j, p_o, q_o)
        ls_j, lt_j = _jsd_peak(ls_j, p_o), _jsd_peak(lt_j, q_o)
        row = lt.sum(-1) + (lt_j.exp() * (lt_j - ls_j)).squeeze(-1)
        if not want_grad:
            return row, None
        return row, p.sub_(q).scatter_(1, j, dz_j)
    # beta 1 / interior: d shifted by c = d_j keeps the gradient a confident d - sum p d rounds away.
    j = ls.argmax(-1, keepdim = True)
    if beta == 1.0:
        ls_j, lt_j = ls.gather(1, j), lt.gather(1, j)
        p = ls.exp()
        p_j = p.gather(1, j)
        p_o = p.scatter_(1, j, 0.0).sum(-1, keepdim = True)
        p.scatter_(1, j, p_j)
        ls.sub_(lt)
        c = ls.gather(1, j)
        ls.sub_(c)
        q_o = lt.exp_().scatter_(1, j, 0.0).sum(-1, keepdim = True)
        g = torch.mul(p, ls, out = lt)
        rs = g.sum(-1, keepdim = True)
        ls_j, lt_j = _jsd_peak(ls_j, p_o), _jsd_peak(lt_j, q_o)
        row = (rs + (ls_j - lt_j)).squeeze(-1)
        if not want_grad:
            return row, None
        p.mul_(rs)
        return row, g.sub_(p)
    ls_j, lt_j = ls.gather(1, j), lt.gather(1, j)
    # m = lt - ls, q = m_mix - ls (exactly 0 where p = q); _jsd_impl's n_buf counts the log-mix transients.
    m = torch.sub(lt, ls)
    q = _jsd_log_mix(m, beta)
    # lt - m_mix from the mirrored log-mix, not m - q (which cancels against a large |lt - ls|).
    m = _jsd_log_mix(m.neg_(), 1.0 - beta, beta).neg_()
    q.neg_()
    lt.exp_()
    q_o = lt.scatter_(1, j, 0.0).sum(-1, keepdim = True)
    m.mul_(lt)
    row_t = m.sum(-1, keepdim = True)
    c = q.gather(1, j)
    q.sub_(c)
    p = torch.exp(ls, out = lt)
    p_j = p.gather(1, j)
    p_o = p.scatter_(1, j, 0.0).sum(-1, keepdim = True)
    p.scatter_(1, j, p_j)
    g = torch.mul(p, q, out = m)
    rs = g.sum(-1, keepdim = True)
    ls_j, lt_j = _jsd_peak(ls_j, p_o), _jsd_peak(lt_j, q_o)
    sm_j, tm_j = _jsd_peak_mix(ls_j, lt_j, p_o, q_o, beta)
    row_t = row_t + lt_j.exp() * tm_j
    row = (beta * row_t + (1.0 - beta) * (rs + sm_j)).squeeze(-1)
    if not want_grad:
        return row, None
    p.mul_(rs)
    return row, g.sub_(p).mul_(1.0 - beta)


def _jsd_body(s, t, factor, beta: float, inv_t: float, s_scale: float, s_cap: float, t_scale: float, t_cap: float,
              want_grad: bool, grad_dtype: torch.dtype):
    """Raw fp32 logits (bias added) of both heads -> per-row JSD and dz in grad_dtype."""
    s = s * s_scale
    u = None
    if s_cap != 0.0:
        u = torch.tanh(s / s_cap)
        s = s_cap * u
    s = s * inv_t
    t = t * t_scale
    if t_cap != 0.0:
        t = t_cap * torch.tanh(t / t_cap)
    t = t * inv_t
    # Clamp -inf log-probs to lowest finite, so 0 weight times them is 0, not NaN.
    lowest = torch.finfo(s.dtype).min
    ls = (s - torch.logsumexp(s, dim = -1, keepdim = True)).clamp_min(lowest)
    lt = (t - torch.logsumexp(t, dim = -1, keepdim = True)).clamp_min(lowest)
    p = torch.exp(ls)
    # Top token j: log-probs from the others' mass, d shifted by d_j, as in _jsd_chunk.
    j = ls.argmax(-1, keepdim = True)
    top = torch.arange(ls.shape[-1], device = ls.device) == j
    q = torch.exp(lt)
    p_o = torch.where(top, 0.0, p).sum(-1, keepdim = True)
    q_o = torch.where(top, 0.0, q).sum(-1, keepdim = True)
    ls_j, lt_j = _jsd_peak(ls.gather(1, j), p_o), _jsd_peak(lt.gather(1, j), q_o)
    if beta == 0.0:
        row = torch.where(top, 0.0, q * (lt - ls)).sum(-1) + (lt_j.exp() * (lt_j - ls_j)).squeeze(-1)
        dz = torch.where(top & (p_o < 0.5) & (q_o < 0.5), q_o - p_o, p - q)
    elif beta == 1.0:
        d = ls - lt
        g = p * torch.where(top, 0.0, d - d.gather(1, j))
        rs = g.sum(-1, keepdim = True)
        row = (rs + (ls_j - lt_j)).squeeze(-1)
        dz = g - p * rs
    else:
        delta = lt - ls
        sm_j, tm_j = _jsd_peak_mix(ls_j, lt_j, p_o, q_o, beta)
        row_t = (torch.where(top, 0.0, q * -_jsd_log_mix(-delta, 1.0 - beta, beta)).sum(-1, keepdim = True)
                 + lt_j.exp() * tm_j)
        d = -_jsd_log_mix(delta, beta)
        g = p * torch.where(top, 0.0, d - d.gather(1, j))
        rs = g.sum(-1, keepdim = True)
        row = (beta * row_t + (1.0 - beta) * (rs + sm_j)).squeeze(-1)
        dz = (1.0 - beta) * (g - p * rs)
    if not want_grad:
        return row, None
    dz = dz * (factor * (inv_t * s_scale))
    if u is not None:
        dz = dz * (1.0 - u * u)
    return row, dz.to(grad_dtype)


_JSD_BLOCK = 4096
# An explicit UNSLOTH_FUSED_LINEAR_JSD_CHUNK_MB sizes the Triton chunk by budget instead.
_JSD_TRITON_ROWS = os.environ.get("UNSLOTH_FUSED_LINEAR_JSD_CHUNK_MB") is None


def _jsd_triton(s, t, factor, beta, inv_t, s_scale, s_cap, t_scale, t_cap, want_grad, grad_dtype):
    # Triton launches on the current device: else a head on another card falls back and marks it broken.
    return _launch(s.device, lambda: _jsd_triton_launch(s, t, factor, beta, inv_t, s_scale, s_cap, t_scale, t_cap,
                                                         want_grad, grad_dtype))


def _jsd_triton_launch(s, t, factor, beta, inv_t, s_scale, s_cap, t_scale, t_cap, want_grad, grad_dtype):
    R, V = s.shape
    NB = triton.cdiv(V, _JSD_BLOCK)
    flags = dict(S_SCALE = s_scale != 1.0, S_CAP = s_cap != 0.0, T_SCALE = t_scale != 1.0, T_CAP = t_cap != 0.0,
                 num_warps = 8, enable_fp_fusion = True)
    sc = (float(s_scale), float(s_cap) or 1.0, float(t_scale), float(t_cap) or 1.0, float(inv_t))
    mode = 0 if beta == 0.0 else (1 if beta == 1.0 else 2)
    stats = torch.empty((R, NB, 7), device = s.device, dtype = torch.float32)
    aux = torch.empty((R, 8), device = s.device, dtype = torch.float32)
    part = torch.empty((R, NB, 2), device = s.device, dtype = torch.float32)
    grid = (R, NB)
    _fl_jsd_stats_kernel[grid](s, t, s.stride(0), V, stats, NB, *sc, BLOCK = _JSD_BLOCK, **flags)
    _fl_jsd_pre_kernel[(R,)](s, t, s.stride(0), stats, NB, aux, float(beta), 1.0 - float(beta), *sc, MODE = mode,
                             BLOCK_NB = triton.next_power_of_2(NB), **flags)
    dz = torch.empty((R, V), device = s.device, dtype = grad_dtype) if want_grad else s.new_empty((1, 1))
    factor = factor.reshape(1).to(torch.float32)
    _fl_jsd_row_kernel[grid](s, t, s.stride(0), V, aux, part, NB, dz, dz.stride(0), factor, float(beta), 1.0 - float(beta),
                             *sc, MODE = mode, WRITE_DZ = want_grad and mode == 0, BLOCK = _JSD_BLOCK,
                             MIRROR = mode == 2 and 1.0 - float(beta) < 1e-2, **flags)
    if mode == 0:
        row = part[..., 0].sum(1) + aux[:, 4]
    elif mode == 1:
        rs = part[..., 0].sum(1)
        row = rs + aux[:, 4]
    else:
        rs = part[..., 1].sum(1)
        row = beta * (part[..., 0].sum(1) + aux[:, 4]) + (1.0 - beta) * (rs + aux[:, 5])
    if not want_grad:
        return row, None
    if mode != 0:
        _fl_jsd_dz_kernel[grid](s, t, s.stride(0), V, aux, rs.contiguous(), dz, dz.stride(0), factor,
                                1.0 if mode == 1 else 1.0 - beta, float(beta), 1.0 - float(beta), *sc,
                                MODE = mode,
                                BLOCK = _JSD_BLOCK, **flags)
    return row, dz


_JSD_COMPILE = os.environ.get("UNSLOTH_FUSED_LINEAR_JSD_COMPILE", "1") != "0"
_JSD_COMPILED = {}


def _jsd_compiled(device):
    if not _JSD_COMPILE or device.type != "cuda":
        return None
    fn = _JSD_COMPILED.get("fn", False)
    if fn is False:
        fn = None
        try:
            from unsloth_zoo.temporary_patches.common import _maybe_compile, torch_compile_options

            # Static shapes (every chunk padded to the same rows): faster and fewer live buffers than dynamic.
            compiled = _maybe_compile(dynamic = False, fullgraph = True, options = torch_compile_options)(_jsd_body)
            fn = None if compiled is _jsd_body else compiled
        except Exception:
            fn = None
        _JSD_COMPILED["fn"] = fn
    return fn


def _jsd_hidden_rows(x, indices, start, stop, all_rows):
    # A shifted [batch, time, hidden] view has gaps; index its two leading axes to avoid copying the window.
    if x.ndim == 3:
        positions = indices[start:stop]
        width = x.shape[1]
        return x[positions // width, positions % width]
    return x[start:stop] if all_rows else x.index_select(0, indices[start:stop])


def _jsd_impl(hidden, weight, bias, t_hidden, t_weight, t_bias, mask, divisor, scaling, beta, temperature,
              s_scale, s_cap, t_scale, t_cap, compute_dtype, t_dtype, need_h, need_w, need_b, rows):
    device = weight.device
    N, H = mask.numel(), hidden.shape[-1]
    V = weight.shape[0]
    sd = _stat_dtype(compute_dtype)
    acc = torch.float64 if device.type in ("cuda", "cpu") else torch.float32
    keep = mask.to(device = device, dtype = torch.bool).reshape(-1)
    idx = keep.nonzero().squeeze(-1)
    n_keep = int(idx.numel())
    grad = need_h or need_w or need_b
    grad_h = torch.zeros((N, H), device = device, dtype = hidden.dtype) if need_h else hidden.new_empty(0)
    acc_w = None
    if need_w:
        acc_w = torch.zeros(weight.shape, device = device,
                            dtype = torch.float32 if weight.dtype in _HALF else weight.dtype)
    acc_b = torch.zeros(V, device = device, dtype = sd) if need_b else None
    total = torch.zeros((), device = device, dtype = acc)
    inv_t = 1.0 / temperature
    divisor = divisor.to(device = device, dtype = torch.float32)
    coef = (scaling.to(device = device, dtype = torch.float32) / divisor).reshape(())
    ratio = None
    if n_keep > 0:
        fused = None
        if sd == torch.float32:
            fused = _jsd_triton if _use_triton(device) else _jsd_compiled(device)
        # Compiled body: both logits + about 1.5 buffers (measured); eager four, five with softcapping.
        n_buf = 4 if fused is not None else _JSD_BUFFERS + (s_cap != 0.0) + 4 * (0.0 < beta < 1.0)
        R = max(_jsd_rows(rows, n_keep, V, n_buf * sd.itemsize), 1)
        if fused is _jsd_triton and rows <= 0 and _JSD_TRITON_ROWS:
            # Triton keeps 2.5 [rows, vocab] fp32 buffers; rows capped at 2**26 logits, within [64, 1024].
            R = min(1024, max(64, 1 << max(((1 << 26) // max(V, 1)).bit_length() - 1, 0)))
            if rows < 0:
                R = min(R, -rows)
        pad = fused is not None and fused is not _jsd_triton
        if not pad:
            R = min(R, n_keep)
        w = weight.to(compute_dtype)
        t_device = t_weight.device
        wt = t_weight.to(t_dtype)
        t_idx = idx.to(t_hidden.device)
        coef_dz = coef.to(sd)
        if grad and compute_dtype in _HALF:
            # half(coef) rounds: dz takes a power of two, fp32 the rest.
            pow2 = torch.exp2(torch.round(torch.log2(coef)))
            ratio, coef_dz = coef / pow2, pow2
        with torch.autocast(device.type, enabled = False):
            for a in range(0, n_keep, R):
                b = min(a + R, n_keep)
                h = _jsd_hidden_rows(hidden, idx, a, b, n_keep == N).to(compute_dtype)
                ht = _jsd_hidden_rows(t_hidden, t_idx, a, b, n_keep == N)
                if fused is not None:
                    n = b - a
                    # One static shape for the compiled body: pad the tail with zero rows, sliced off below.
                    hp = h if n == R or not pad else torch.cat([h, h.new_zeros(R - n, h.shape[1])])
                    htp = ht if n == R or not pad else torch.cat([ht, ht.new_zeros(R - n, ht.shape[1])])
                    s_raw = _jsd_logits(hp, w, bias, sd)
                    with torch.no_grad():
                        t_raw = _jsd_logits(htp.to(device = t_device, dtype = t_dtype), wt, t_bias, sd).to(device)
                    del hp, htp
                    try:
                        row, dzc = fused(s_raw, t_raw, coef_dz, beta, inv_t, s_scale, s_cap, t_scale, t_cap, grad,
                                         compute_dtype)
                    except Exception as e:
                        if is_out_of_memory(e):
                            raise
                        if fused is _jsd_triton:
                            _TRITON_BROKEN.add(device)
                        else:
                            _JSD_COMPILED["fn"] = None
                        fused = None
                        warnings.warn(f"Unsloth: fused GKD JSD body failed ({type(e).__name__}: {e}); using eager.",
                                      stacklevel = 2)
                        row, dzc = _jsd_body(s_raw, t_raw, coef_dz, beta, inv_t, s_scale, s_cap, t_scale, t_cap,
                                             grad, compute_dtype)
                    del s_raw, t_raw
                    if row.shape[0] != n:
                        row = row[:n]
                        dzc = dzc[:n] if dzc is not None else None
                    total += row.sum(dtype = acc)
                    if not grad:
                        continue
                    if need_b:
                        acc_b += dzc.sum(0, dtype = sd)
                    _jsd_apply(dzc, h, w, grad_h, acc_w, idx, a, b, n_keep, N, ratio, need_h, need_w, sd)
                    # Free this chunk's dz before the next chunk's logits are allocated.
                    del dzc, row
                    continue
                ls, lse_s = _jsd_logprobs(h, w, bias, s_scale, s_cap, inv_t, sd, device)
                with torch.no_grad():
                    lt, _ = _jsd_logprobs(ht.to(device = t_device, dtype = t_dtype), wt, t_bias, t_scale, t_cap,
                                          inv_t, sd, device)
                if grad and s_cap != 0.0:
                    # 1 - tanh^2 of the capped logit, recovered from the log-probs before they are consumed.
                    dcap = ls.add(lse_s).mul_(1.0 / (inv_t * s_cap)).square_().neg_().add_(1.0)
                else:
                    dcap = None
                row, dz = _jsd_chunk(ls, lt, beta, grad)
                total += row.sum(dtype = acc)
                if not grad:
                    continue
                factor = coef_dz * (inv_t * s_scale)
                dz.mul_(factor)
                if dcap is not None:
                    dz.mul_(dcap)
                    del dcap
                if need_b:
                    acc_b += dz.sum(0)
                dzc = dz.to(compute_dtype) if compute_dtype != sd else dz
                _jsd_apply(dzc, h, w, grad_h, acc_w, idx, a, b, n_keep, N, ratio, need_h, need_w, sd)
    loss = (total / divisor.to(acc)).float()
    if ratio is not None:
        if need_w:
            acc_w.mul_(ratio)
        if need_b:
            acc_b.mul_(ratio)
    grad_w = acc_w.to(weight.dtype) if need_w else hidden.new_empty(0)
    grad_b = acc_b.to(bias.dtype) if need_b else hidden.new_empty(0)
    return loss, grad_h.view_as(hidden) if need_h else grad_h, grad_w, grad_b


_OPS["jsd_impl"] = _jsd_impl
if not _OPS.get("jsd_registered", False):
    from torch.library import custom_op as _custom_op

    @_custom_op(f"unsloth_zoo::{_JSD_OP}", mutates_args = ())
    def _jsd_op(
        hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
        t_hidden: torch.Tensor, t_weight: torch.Tensor, t_bias: Optional[torch.Tensor],
        mask: torch.Tensor, divisor: torch.Tensor, scaling: torch.Tensor, beta: float, temperature: float,
        s_scale: float, s_cap: float, t_scale: float, t_cap: float, compute_dtype: torch.dtype,
        t_dtype: torch.dtype, need_h: bool, need_w: bool, need_b: bool, rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _OPS["calls"]["jsd"] += 1
        return _OPS["jsd_impl"](hidden, weight, bias, t_hidden, t_weight, t_bias, mask, divisor, scaling, beta,
                                temperature, s_scale, s_cap, t_scale, t_cap, compute_dtype, t_dtype, need_h, need_w,
                                need_b, rows)

    @_jsd_op.register_fake
    def _jsd_fake(hidden, weight, bias, t_hidden, t_weight, t_bias, mask, divisor, scaling, beta, temperature,
                  s_scale, s_cap, t_scale, t_cap, compute_dtype, t_dtype, need_h, need_w, need_b, rows):
        return (
            torch.empty((), device = weight.device, dtype = torch.float32),
            hidden.new_empty(hidden.shape) if need_h else hidden.new_empty(0),
            weight.new_empty(weight.shape) if need_w else hidden.new_empty(0),
            bias.new_empty(bias.shape) if need_b else hidden.new_empty(0),
        )

    def _jsd_setup(ctx, inputs, output):
        loss, grad_h, grad_w, grad_b = output
        ctx.mark_non_differentiable(grad_h, grad_w, grad_b)
        ctx.set_materialize_grads(False)
        ctx.need = inputs[17:20]
        ctx.save_for_backward(grad_h, grad_w, grad_b, inputs[8])
        ctx.owned = _owned_ptrs((grad_h, grad_w, grad_b))

    def _jsd_backward(ctx, grad_loss, *_):
        if grad_loss is None:
            return (None,) * 21
        grad_h, grad_w, grad_b, scaling = ctx.saved_tensors
        acc = torch.float64 if grad_loss.device.type in ("cuda", "cpu") else torch.float32
        s = grad_loss.to(acc) / scaling.to(acc)
        need_h, need_w, need_b = ctx.need
        scale = _stored_grad_scaler(s, (grad_h, grad_w, grad_b), ctx)
        return ((scale(grad_h) if need_h else None, scale(grad_w) if need_w else None,
                 scale(grad_b) if need_b else None) + (None,) * 18)

    _jsd_op.register_autograd(_jsd_backward, setup_context = _jsd_setup)
    _OPS["jsd_registered"] = True


CALLS.setdefault("jsd_candidates", 0)
_JSD_CAND_OP = "fused_linear_jsd_candidates_v1"
_JSD_CAND_GATHER_BYTES = max(int(_env_float("UNSLOTH_FUSED_LINEAR_JSD_GATHER_MB", 256) * 1024**2), 1)


_BMM_FP32_OK = {}


def _bmm_fp32(a, b):
    """fp32-output bmm; CUDA half inputs use out_dtype=fp32 if supported, avoiding fp32 input copies."""
    if a.is_cuda and a.dtype in _HALF and not _IS_HIP:
        key = (a.device, a.dtype)
        ok = _BMM_FP32_OK.get(key)
        if ok is None:
            try:
                t = torch.ones((1, 8, 8), device = a.device, dtype = a.dtype)
                ok = torch.bmm(t, t, out_dtype = torch.float32).dtype == torch.float32
            except out_of_memory_errors():
                raise
            except Exception:
                ok = False
            _BMM_FP32_OK[key] = ok
        if ok:
            return torch.bmm(a, b, out_dtype = torch.float32)
        if a.dtype == torch.bfloat16:
            return torch.bmm(a, b).float()
    return torch.bmm(a.float(), b.float()) if a.dtype != torch.float64 else torch.bmm(a, b)


def _cand_logprobs(w, h, rid, bias, scale, cap, inv_t, sd):
    rows, k = rid.shape
    ws = w.index_select(0, rid.reshape(-1)).view(rows, k, w.shape[1])
    x = _bmm_fp32(ws, h.unsqueeze(-1)).squeeze(-1).to(sd)
    if bias is not None:
        x.add_(bias.to(sd)[rid])
    if scale != 1.0:
        x.mul_(scale)
    u = None
    if cap != 0.0:
        u = x.div_(cap).tanh_()
        x = u * cap
    if inv_t != 1.0:
        x.mul_(inv_t)
    return x.sub_(torch.logsumexp(x, dim = -1, keepdim = True)), u, ws


def _jsd_cand_impl(hidden, weight, bias, t_hidden, t_weight, t_bias, mask, divisor, scaling, beta, temperature,
                   s_scale, s_cap, t_scale, t_cap, compute_dtype, t_dtype, need_h, need_w, need_b, rows, k):
    device = weight.device
    N, H = hidden.shape
    V = weight.shape[0]
    sd = _stat_dtype(compute_dtype)
    acc = torch.float64 if device.type in ("cuda", "cpu") else torch.float32
    keep = mask.to(device = device, dtype = torch.bool).reshape(-1)
    idx = keep.nonzero().squeeze(-1)
    n_keep = int(idx.numel())
    grad = need_h or need_w or need_b
    grad_h = torch.zeros((N, H), device = device, dtype = hidden.dtype) if need_h else hidden.new_empty(0)
    acc_w = None
    if need_w:
        acc_w = torch.zeros(weight.shape, device = device,
                            dtype = torch.float32 if weight.dtype in _HALF else weight.dtype)
    acc_b = torch.zeros(V, device = device, dtype = sd) if need_b else None
    total = torch.zeros((), device = device, dtype = acc)
    inv_t = 1.0 / temperature
    divisor = divisor.to(device = device, dtype = torch.float32)
    factor = (scaling.to(device = device, dtype = torch.float32) / divisor).to(sd) * (inv_t * s_scale)
    if n_keep > 0:
        R = min(max(_jsd_rows(rows, n_keep, V, 2 * sd.itemsize), 1), n_keep)
        G = max(min(_JSD_CAND_GATHER_BYTES // max(k * max(H, t_weight.shape[1]) * compute_dtype.itemsize, 1), R), 1)
        w = weight.to(compute_dtype)
        t_device = t_weight.device
        wt = t_weight.to(t_dtype)
        t_idx = idx.to(t_hidden.device)
        with torch.autocast(device.type, enabled = False):
            for a in range(0, n_keep, R):
                b = min(a + R, n_keep)
                ht = (t_hidden[a:b] if n_keep == N else t_hidden.index_select(0, t_idx[a:b])).to(
                    device = t_device, dtype = t_dtype)
                with torch.no_grad():
                    t = _jsd_logits(ht, wt, t_bias, sd)
                    if t_scale != 1.0:
                        t.mul_(t_scale)
                    if t_cap != 0.0:
                        t.div_(t_cap).tanh_().mul_(t_cap)
                    ids = t.topk(k, dim = -1, sorted = False).indices.to(device)
                    del t
                for c in range(a, b, G):
                    d = min(c + G, b)
                    rid = ids[c - a:d - a]
                    with torch.no_grad():
                        # Same gathered product as the student gives exact 0 for identical heads; [0] frees the weight gather.
                        lt = _cand_logprobs(
                            wt, ht[c - a:d - a], rid.to(t_device), t_bias, t_scale, t_cap, inv_t, sd,
                        )[0].to(device)
                    h = (hidden[c:d] if n_keep == N else hidden.index_select(0, idx[c:d])).to(compute_dtype)
                    ls, u, ws = _cand_logprobs(w, h, rid, bias, s_scale, s_cap, inv_t, sd)
                    row, dz = _jsd_chunk(ls, lt, beta, grad)
                    total += row.sum(dtype = acc)
                    if not grad:
                        del ws, ls, lt, dz, row, u
                        continue
                    dz.mul_(factor)
                    if u is not None:
                        dz.mul_(u.square_().neg_().add_(1.0))
                    if need_b:
                        acc_b.index_add_(0, rid.reshape(-1), dz.reshape(-1))
                    dzc = dz.to(compute_dtype)
                    if need_h:
                        gh = _bmm_fp32(dzc.unsqueeze(1), ws).squeeze(1)
                        if n_keep == N:
                            grad_h[c:d].copy_(gh)
                        else:
                            grad_h.index_copy_(0, idx[c:d], gh.to(grad_h.dtype))
                    if need_w:
                        acc_w.index_add_(0, rid.reshape(-1),
                                         (dz.to(acc_w.dtype).unsqueeze(-1) * h.to(acc_w.dtype).unsqueeze(1)).reshape(-1, H))
                    del ws, ls, lt, dz, dzc, row, u
    loss = (total / divisor.to(acc)).float()
    grad_w = acc_w.to(weight.dtype) if need_w else hidden.new_empty(0)
    grad_b = acc_b.to(bias.dtype) if need_b else hidden.new_empty(0)
    return loss, grad_h, grad_w, grad_b


_OPS["jsd_cand_impl"] = _jsd_cand_impl
if not _OPS.get("jsd_cand_registered", False):
    from torch.library import custom_op as _custom_op

    @_custom_op(f"unsloth_zoo::{_JSD_CAND_OP}", mutates_args = ())
    def _jsd_cand_op(
        hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
        t_hidden: torch.Tensor, t_weight: torch.Tensor, t_bias: Optional[torch.Tensor],
        mask: torch.Tensor, divisor: torch.Tensor, scaling: torch.Tensor, beta: float, temperature: float,
        s_scale: float, s_cap: float, t_scale: float, t_cap: float, compute_dtype: torch.dtype,
        t_dtype: torch.dtype, need_h: bool, need_w: bool, need_b: bool, rows: int, k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _OPS["calls"]["jsd_candidates"] = _OPS["calls"].get("jsd_candidates", 0) + 1
        return _OPS["jsd_cand_impl"](hidden, weight, bias, t_hidden, t_weight, t_bias, mask, divisor, scaling, beta,
                                     temperature, s_scale, s_cap, t_scale, t_cap, compute_dtype, t_dtype, need_h,
                                     need_w, need_b, rows, k)

    @_jsd_cand_op.register_fake
    def _jsd_cand_fake(hidden, weight, bias, t_hidden, t_weight, t_bias, mask, divisor, scaling, beta, temperature,
                       s_scale, s_cap, t_scale, t_cap, compute_dtype, t_dtype, need_h, need_w, need_b, rows, k):
        return (
            torch.empty((), device = weight.device, dtype = torch.float32),
            hidden.new_empty(hidden.shape) if need_h else hidden.new_empty(0),
            weight.new_empty(weight.shape) if need_w else hidden.new_empty(0),
            bias.new_empty(bias.shape) if need_b else hidden.new_empty(0),
        )

    def _jsd_cand_setup(ctx, inputs, output):
        loss, grad_h, grad_w, grad_b = output
        ctx.mark_non_differentiable(grad_h, grad_w, grad_b)
        ctx.set_materialize_grads(False)
        ctx.need = inputs[17:20]
        ctx.save_for_backward(grad_h, grad_w, grad_b, inputs[8])
        ctx.owned = _owned_ptrs((grad_h, grad_w, grad_b))

    def _jsd_cand_backward(ctx, grad_loss, *_):
        if grad_loss is None:
            return (None,) * 22
        grad_h, grad_w, grad_b, scaling = ctx.saved_tensors
        acc = torch.float64 if grad_loss.device.type in ("cuda", "cpu") else torch.float32
        s = grad_loss.to(acc) / scaling.to(acc)
        need_h, need_w, need_b = ctx.need
        scale = _stored_grad_scaler(s, (grad_h, grad_w, grad_b), ctx)
        return ((scale(grad_h) if need_h else None, scale(grad_w) if need_w else None,
                 scale(grad_b) if need_b else None) + (None,) * 19)

    _jsd_cand_op.register_autograd(_jsd_cand_backward, setup_context = _jsd_cand_setup)
    _OPS["jsd_cand_registered"] = True


def _compute_dtype(hidden, weight):
    device_type = weight.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    if weight.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return weight.dtype
    return hidden.dtype


def _dense_head(weight):
    """Dequantize a TorchAO head weight; activation quantization stays in the module forward."""
    if type(weight).__name__ == "PackedHeadWeight":
        return weight.dense()
    base_cls = getattr(sys.modules.get("torchao.utils"), "TorchAOBaseTensor", None)
    if base_cls is not None and isinstance(weight, base_cls):
        return weight.dequantize()
    return weight


def _requires_grad(x):
    return x is not None and x.requires_grad


def _head_bias(bias, weight):
    if bias is None:
        return None
    if bias.numel() != weight.shape[0]:
        raise ValueError(f"Unsloth: lm_head bias has {bias.numel()} entries for a vocabulary of {weight.shape[0]}.")
    return bias.reshape(-1).to(weight.device)


# Eager: add head grad into .grad in forward, pre-scaled by the last backward factor, repaired if it differs.
_HEAD_INPLACE = os.environ.get("UNSLOTH_FUSED_CE_HEAD_GRAD_INPLACE", "1") != "0"
_HEAD_DEVICES = ("cuda",)
_HEAD_S = {"last": None}
CALLS.setdefault("lp_head_inplace", 0)
CALLS.setdefault("ce_head_inplace", 0)
CALLS.setdefault("ce_head_repair", 0)
CALLS.setdefault("ce_head_undo", 0)


_GRPO_MANUAL_DDP = ContextVar("_GRPO_MANUAL_DDP", default = None)


def _plain_head_leaf(weight, manual_ddp = None):
    if torch.compiler.is_compiling() or weight.device.type not in _HEAD_DEVICES:
        return False
    if type(weight) not in (torch.nn.Parameter, torch.Tensor) or not weight.is_leaf:
        return False
    # Hooks on the head (reducers, user hooks, a pending forward of this path) expect a gradient to arrive.
    if not hasattr(weight, "register_post_accumulate_grad_hook"):
        return False
    if weight._backward_hooks or getattr(weight, "_post_accumulate_grad_hooks", None):
        return False
    if manual_ddp is not None and getattr(manual_ddp(), "_unsloth_ddp_forward_with_grad", None) is False:
        return True
    return not (torch.distributed.is_available() and torch.distributed.is_initialized())


def _plain_head_grad(weight, g):
    return (type(g) is torch.Tensor and g.dtype == weight.dtype and g.shape == weight.shape
            and g.device == weight.device and g.is_contiguous() and g._base is None and not g.requires_grad)


def _head_grad_ready(weight, manual_ddp = None):
    """The log-prob backward may add straight into weight.grad: accumulation steps after the first one."""
    return (_HEAD_INPLACE and not torch.is_grad_enabled() and _plain_head_leaf(weight, manual_ddp) and weight.grad is not None
            and _plain_head_grad(weight, weight.grad) and _head_accumulates(weight))


def _head_inplace_s0(weight, need_w, fp32_head_grad, bias, logits_bias):
    if not (_HEAD_INPLACE and need_w) or fp32_head_grad:
        return None
    last = _HEAD_S["last"]
    if last is None or not _plain_head_leaf(weight):
        return None
    # Saved-tensor hooks (checkpoint, offload) break the recompute; old torch can't detect them, so stock.
    if _TOP_SAVED_HOOKS is None or _TOP_SAVED_HOOKS(True) is not None:
        return None
    if weight.grad is not None and not _plain_head_grad(weight, weight.grad):
        return None
    try:
        s0 = float(last)
    except Exception:
        return None
    if not math.isfinite(s0) or s0 == 0.0:
        return None
    return s0


class _HeadInplaceBox:
    __slots__ = ("applied", "weight", "grad", "s0", "args", "fresh_v", "hooks", "pre_ok")


class _HeadInplaceToken:
    pass


def _head_grad_recompute(box):
    hidden, weight, bias, targets, divisor, scaling, rest = box.args
    with torch.no_grad():
        return _OPS["ce_impl"](hidden, weight, bias, targets, divisor, scaling, *rest[:7], False, True, False,
                               *rest[7:])[2]


def _head_inplace_intact(box):
    w, g = box.weight(), box.grad()
    return w is not None and g is not None and w.grad is g and g._version == getattr(g, "_unsloth_head_v", -1), g


def _head_take_back(box, gw = None):
    intact, g = _head_inplace_intact(box)
    if not intact:
        return gw
    if box.fresh_v is not None and g._version == box.fresh_v:
        # .grad was created by this forward and not written since: restore None.
        box.weight().grad = None
        return gw
    gw = _head_grad_recompute(box) if gw is None else gw
    g.add_(gw, alpha = -box.s0)
    g._unsloth_head_v = g._version
    return gw


def _head_accumulates(weight):
    """False under autograd.grad or backward(inputs=...), where the head's AccumulateGrad does not run."""
    will_run = getattr(torch._C, "_will_engine_execute_node", None)
    if will_run is None or weight is None:
        return False
    try:
        return bool(will_run(torch.autograd.graph.get_gradient_edge(weight).node))
    except Exception:
        return False


def _head_track(box, weight):
    """Another backward's accumulation keeps the pre-applied part: its version bump is not a zeroed .grad."""
    def pre(grad):
        box.pre_ok = box.applied and _head_inplace_intact(box)[0]

    def post(p):
        g = p.grad
        if box.pre_ok and g is not None and g is box.grad():
            g._unsloth_head_v = g._version
        box.pre_ok = False

    box.pre_ok = False
    box.hooks = (weight.register_hook(pre), weight.register_post_accumulate_grad_hook(post))


def _head_untrack(box):
    hooks, box.hooks = box.hooks, ()
    for h in hooks:
        h.remove()


def _head_inplace_undo(box):
    _head_untrack(box)
    if not box.applied:
        box.args = None
        return
    box.applied = False
    try:
        CALLS["ce_head_undo"] += 1
        _head_take_back(box)
    finally:
        box.args = None


class _HeadInplaceCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, divisor, scaling, s0, need_h, need_b, rest):
        g = weight.grad
        fresh = g is None
        if fresh:
            g = torch.empty_like(weight, memory_format = torch.contiguous_format)
        loss, grad_h, _, grad_b = _OPS["ce_impl"](
            hidden, weight, bias, targets, divisor, scaling, *rest[:7], need_h, True, need_b, *rest[7:],
            ext_w = g, ext_alpha = s0, ext_fresh = fresh,
        )
        if fresh:
            weight.grad = g
        g._unsloth_head_v = g._version
        CALLS["ce_head_inplace"] += 1
        box = _HeadInplaceBox()
        box.fresh_v = g._version if fresh else None
        box.applied, box.weight, box.grad, box.s0 = True, weakref.ref(weight), weakref.ref(g), s0
        box.args = (hidden.detach(), weight.detach(), None if bias is None else bias.detach(), targets, divisor,
                    scaling, rest)
        _head_track(box, weight)
        ctx.box = box
        # Fires when the graph is freed (after backward or not); hold the box, not ctx, or it never fires.
        ctx.token = _HeadInplaceToken()
        weakref.finalize(ctx.token, _head_inplace_undo, box)
        ctx.need = (need_h, need_b)
        ctx.save_for_backward(grad_h, grad_b, scaling)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        box = ctx.box
        grad_h, grad_b, scaling = ctx.saved_tensors
        need_h, need_b = ctx.need
        acc = torch.float64 if grad_loss.device.type in ("cuda", "cpu") else torch.float32
        s = grad_loss.to(acc) / scaling.to(acc)
        out_w = None
        try:
            keep = _KEEP_GRAPH() if _KEEP_GRAPH is not None else True
        except RuntimeError:
            keep = True
        try:
            s_val = float(s)
            _HEAD_S["last"] = s.detach()
            intact, g = _head_inplace_intact(box) if box.applied else (False, None)
            if box.applied and not _head_accumulates(box.weight()):
                CALLS["ce_head_repair"] += 1
                gw = _head_take_back(box, _head_grad_recompute(box))
                out_w = _stored_grad_scaler(s, (gw,))(gw)
            elif not intact or s_val != box.s0:
                CALLS["ce_head_repair"] += 1
                gw = _head_grad_recompute(box)
                if intact and box.fresh_v is not None and g._version == box.fresh_v:
                    # .grad holds only this forward's part, maybe overflowed under the old factor: overwrite, not add.
                    g.copy_(_stored_grad_scaler(s, (gw,))(gw))
                    g._unsloth_head_v = g._version
                elif intact:
                    g.add_(gw, alpha = s_val - box.s0)
                    g._unsloth_head_v = g._version
                else:
                    # Pre-applied part is gone (.grad replaced or zeroed, or retain_graph): return the grad to autograd.
                    out_w = _stored_grad_scaler(s, (gw,))(gw)
        finally:
            box.applied = False
            _head_untrack(box)
            if not keep:
                box.args = None
        scale = _stored_grad_scaler(s, (grad_h, grad_b))
        out_h = scale(grad_h) if need_h else None
        out_b = scale(grad_b) if need_b else None
        return out_h, out_w, out_b, None, None, None, None, None, None, None


def fused_linear_cross_entropy(
    hidden, weight, bias, targets, *,
    divisor,
    scaling = None,
    ignore_index = -100,
    logit_scale_multiply = 0.0, logit_scale_divide = 0.0, logit_softcapping = 0.0,
    label_smoothing = 0.0,
    logits_bias = None,
    fp32_head_grad = False,
    rows_per_chunk = None,
):
    """sum CE / divisor; `scaling` (fp16 GradScaler) pre-multiplies stored grads; 0 divisor/scaling counts as 1."""
    weight = _dense_head(weight)
    device = weight.device
    hidden2 = hidden.reshape(-1, hidden.shape[-1]).to(device)
    targets2 = targets.reshape(-1).to(device)
    grad_on = torch.is_grad_enabled()
    need_h = grad_on and hidden.requires_grad
    need_w = grad_on and weight.requires_grad
    need_b = grad_on and _requires_grad(bias)
    bias = _head_bias(bias, weight)
    label_smoothing = float(label_smoothing or 0.0)
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError(f"Unsloth: label_smoothing must be between 0.0 and 1.0, got {label_smoothing}.")
    f32 = dict(device = device, dtype = torch.float32)
    divisor = torch.as_tensor(divisor).to(**f32).reshape(-1)[:1].reshape(())
    divisor = torch.where(divisor == 0, torch.ones_like(divisor), divisor)
    if scaling is None:
        scaling = torch.ones((), **f32)
    else:
        scaling = torch.as_tensor(scaling).to(**f32).reshape(())
        scaling = torch.where(scaling == 0, torch.ones_like(scaling), scaling)
    if logits_bias is not None:
        # Bart's final_logits_bias is [1, vocab]; a split model may keep it off the head's device.
        logits_bias = logits_bias.reshape(-1).to(device)
    s0 = _head_inplace_s0(weight, need_w, fp32_head_grad, bias, logits_bias)
    if s0 is not None:
        rest = (int(ignore_index), float(logit_scale_multiply or 0.0), float(logit_scale_divide or 0.0),
                float(logit_softcapping or 0.0), float(label_smoothing or 0.0), logits_bias,
                _compute_dtype(hidden, weight), bool(fp32_head_grad), int(rows_per_chunk or 0))
        return _HeadInplaceCE.apply(hidden2, weight, bias, targets2, divisor, scaling, s0, need_h, need_b, rest)
    loss = getattr(torch.ops.unsloth_zoo, _CE_OP)(
        hidden2, weight, bias, targets2, divisor, scaling, int(ignore_index),
        float(logit_scale_multiply or 0.0), float(logit_scale_divide or 0.0), float(logit_softcapping or 0.0),
        float(label_smoothing or 0.0), logits_bias, _compute_dtype(hidden, weight),
        need_h, need_w, need_b, bool(fp32_head_grad), int(rows_per_chunk or 0),
    )[0]
    return loss


def fused_linear_logprobs(
    hidden, weight, targets, *,
    bias = None,
    mask = None,
    temperature = 1.0,
    logit_scale_multiply = 0.0, logit_scale_divide = 0.0, logit_softcapping = 0.0,
    return_entropy = False,
    return_mean_logits = False,
    return_log_sum_sq_probs = False,
    return_is_top1 = False,
    rows_per_chunk = None,
    entropy_requires_grad = True,
    max_rows_per_chunk = None,
    is_top1_half_logits = False,
    score_ids = None,
    return_score_tail = False,
    return_score_entropy = False,
):
    """log_softmax(hidden @ W.T)[targets]; score_ids [..., K], -1 pads; tail = log(1 - sum of distinct ids' p)."""
    if type(weight).__name__ == "PackedHeadWeight" and bias is None and mask is None and score_ids is None and not (
        return_mean_logits or return_log_sum_sq_probs or return_is_top1
        or (return_entropy and entropy_requires_grad is not False and torch.is_grad_enabled())
    ):
        from unsloth_zoo.fused_losses import packed_head
        if packed_head._LOGPROBS:
            out = packed_head.packed_head_logprobs(
                weight, hidden.reshape(-1, hidden.shape[-1]).to(weight.device), targets.reshape(-1).to(weight.device),
                _compute_dtype(hidden, weight), temperature, logit_scale_multiply, logit_scale_divide,
                logit_softcapping, return_entropy,
            )
            place = lambda x: x.reshape(targets.shape).to(hidden.device)  # noqa: E731
            return tuple(map(place, out)) if return_entropy else place(out)
    weight = _dense_head(weight)
    device = weight.device
    lead = targets.shape
    hidden2 = hidden.reshape(-1, hidden.shape[-1]).to(device)
    targets2 = targets.reshape(-1).to(device)
    mask2 = mask.reshape(-1).to(device = device, dtype = torch.bool) if mask is not None else None
    grad_on = torch.is_grad_enabled()
    need_h = grad_on and hidden.requires_grad
    need_w = grad_on and weight.requires_grad
    need_b = grad_on and _requires_grad(bias)
    bias = _head_bias(bias, weight)
    lazy = entropy_requires_grad is None
    ent_grad = bool(return_entropy) and (lazy or bool(entropy_requires_grad))
    head_grad = need_w or need_b
    if return_score_entropy and score_ids is None:
        raise ValueError("Unsloth: fused_linear_logprobs return_score_entropy needs score_ids.")
    if return_score_tail and score_ids is None:
        raise ValueError("Unsloth: fused_linear_logprobs return_score_tail needs score_ids.")
    if score_ids is not None:
        if return_entropy or return_mean_logits or return_log_sum_sq_probs or return_is_top1:
            raise ValueError("Unsloth: fused_linear_logprobs score_ids does not combine with entropy, mean logits, "
                             "log sum p^2 or is_top1.")
        K = score_ids.shape[-1]
        if tuple(score_ids.shape[:-1]) != tuple(lead):
            raise ValueError(f"Unsloth: score_ids {tuple(score_ids.shape)} must be targets {tuple(lead)} + [K].")
        result = getattr(torch.ops.unsloth_zoo, _SCORE_OP)(
            hidden2, weight, bias, targets2, mask2, score_ids.reshape(targets2.shape[0], K).to(device), float(temperature),
            float(logit_scale_multiply or 0.0), float(logit_scale_divide or 0.0), float(logit_softcapping or 0.0),
            _compute_dtype(hidden, weight), need_h, need_w, need_b,
            int(rows_per_chunk or 0) or -int(max_rows_per_chunk or 0), bool(return_score_tail),
            bool(return_score_entropy),
        )
        logps, score, tail = result[:3]
        out_device = hidden.device
        out = (logps.reshape(lead).to(out_device), score.reshape(tuple(lead) + (K,)).to(out_device))
        if return_score_tail:
            out = out + (tail.reshape(lead).to(out_device),)
        return out + (result[-1].reshape(lead).to(out_device),) if return_score_entropy else out
    want_u = _FORWARD_GRAD and need_h and not head_grad and (not ent_grad or lazy)
    logps, ent, mean, lssp, top1, u, lse, _, _, _, _ = getattr(torch.ops.unsloth_zoo, _LP_OP)(
        hidden2, weight, bias, targets2, mask2, float(temperature),
        float(logit_scale_multiply or 0.0), float(logit_scale_divide or 0.0), float(logit_softcapping or 0.0),
        _compute_dtype(hidden, weight), bool(return_entropy), bool(return_mean_logits),
        bool(return_log_sum_sq_probs), bool(return_is_top1), want_u, need_h, need_w, need_b,
        int(rows_per_chunk or 0) or -int(max_rows_per_chunk or 0), bool(lazy and ent_grad),
        bool(return_is_top1 and is_top1_half_logits),
    )
    out_device = hidden.device
    result = [logps.reshape(lead).to(out_device)]
    if return_entropy:
        e = ent if (lazy or entropy_requires_grad) else ent.detach()
        result.append(e.reshape(lead).to(out_device))
    if return_mean_logits:
        result.append(mean.reshape(lead).to(out_device))
    if return_log_sum_sq_probs:
        result.append(lssp.reshape(lead).to(out_device))
    if return_is_top1:
        result.append(top1.reshape(lead).to(out_device))
    return result[0] if len(result) == 1 else tuple(result)


def fused_linear_jsd(
    student_hidden, student_weight, teacher_hidden, teacher_weight, *,
    mask = None,
    labels = None,
    ignore_index = -100,
    beta = 0.5,
    temperature = 1.0,
    student_bias = None,
    teacher_bias = None,
    student_logit_scale = 1.0, student_logit_softcapping = 0.0,
    teacher_logit_scale = 1.0, teacher_logit_softcapping = 0.0,
    num_items_in_batch = None,
    scaling = None,
    rows_per_chunk = None,
    candidate_k = None,
):
    """TRL GKD JSD: beta 0 forward KL, 1 reverse; candidate_k changes the objective (teacher top-k only)."""
    student_weight, teacher_weight = _dense_head(student_weight), _dense_head(teacher_weight)
    beta = float(beta)
    temperature = float(temperature)
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"Unsloth: GKD beta must be in [0, 1], got {beta}.")
    # Not math.isfinite: it graph-breaks on a SymFloat (dynamic = True); NaN / inf fail these comparisons.
    if not (0.0 < temperature < math.inf):
        raise ValueError(f"Unsloth: GKD temperature must be finite and > 0, got {temperature}.")
    if teacher_weight.shape[0] != student_weight.shape[0]:
        raise ValueError(f"Unsloth: GKD student vocabulary {student_weight.shape[0]} != teacher vocabulary "
                         f"{teacher_weight.shape[0]}.")
    device = student_weight.device
    def prepare_rows(x):
        if candidate_k is None and x.ndim == 3 and x.shape[0] > 1 and not x.is_contiguous():
            return x, x.shape[0] * x.shape[1]
        flat = x.reshape(-1, x.shape[-1])
        return flat, flat.shape[0]

    hidden2, n_student = prepare_rows(student_hidden)
    hidden2 = hidden2.to(device)
    t_hidden2, n_teacher = prepare_rows(teacher_hidden.detach())
    if n_teacher != n_student:
        raise ValueError(f"Unsloth: GKD student has {n_student} rows, teacher {n_teacher}.")
    keep = torch.ones(n_student, device = device, dtype = torch.bool)
    if mask is not None:
        keep = keep & (mask.reshape(-1).to(device) != 0)
    if labels is not None:
        keep = keep & (labels.reshape(-1).to(device) != ignore_index)
    grad_on = torch.is_grad_enabled()
    need_h = grad_on and student_hidden.requires_grad
    need_w = grad_on and student_weight.requires_grad
    need_b = grad_on and _requires_grad(student_bias)
    student_bias = _head_bias(student_bias, student_weight)
    teacher_weight = teacher_weight.detach()
    teacher_bias = _head_bias(teacher_bias.detach(), teacher_weight) if teacher_bias is not None else None
    f32 = dict(device = device, dtype = torch.float32)
    if num_items_in_batch is None:
        divisor = keep.sum().to(**f32)
    else:
        divisor = torch.as_tensor(num_items_in_batch).to(**f32).reshape(-1)[:1].reshape(())
    divisor = torch.where(divisor == 0, torch.ones_like(divisor), divisor)
    if scaling is None:
        scaling = torch.ones((), **f32)
    else:
        scaling = torch.as_tensor(scaling).to(**f32).reshape(())
        scaling = torch.where(scaling == 0, torch.ones_like(scaling), scaling)
    args = (
        hidden2, student_weight, student_bias, t_hidden2, teacher_weight, teacher_bias, keep, divisor, scaling,
        beta, temperature, float(student_logit_scale or 1.0), float(student_logit_softcapping or 0.0),
        float(teacher_logit_scale or 1.0), float(teacher_logit_softcapping or 0.0),
        _compute_dtype(student_hidden, student_weight), _compute_dtype(teacher_hidden, teacher_weight),
        need_h, need_w, need_b, int(rows_per_chunk or 0),
    )
    if candidate_k is None:
        return getattr(torch.ops.unsloth_zoo, _JSD_OP)(*args)[0]
    if isinstance(candidate_k, bool) or int(candidate_k) != candidate_k \
            or not 1 <= int(candidate_k) <= student_weight.shape[0]:
        raise ValueError(f"Unsloth: GKD candidate_k must be an integer in [1, {student_weight.shape[0]}], "
                         f"got {candidate_k!r}.")
    return getattr(torch.ops.unsloth_zoo, _JSD_CAND_OP)(*args, int(candidate_k))[0]
