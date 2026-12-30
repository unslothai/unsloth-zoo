# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Grouped GEMM over expert-sorted rows; its K-loop NF4 decode matches bitsandbytes dequantize_4bit bitwise."""

__all__ = [
    "NF4_FUSED_STATS",
    "nf4_fused_mode",
    "nf4_auto_fused",
    "nf4_grouped_mm",
    "nf4_grouped_spec",
    "maybe_nf4_grouped_mm",
]

import logging
import math
import os

import torch
from unsloth_zoo import kept_outputs
from unsloth_zoo.out_of_memory import out_of_memory_errors
from unsloth_zoo.rocm_build import is_rocm_torch

logger = logging.getLogger(__name__)

try:
    from unsloth_zoo.temporary_patches.moe_expert_cache import parse_expert_cache_mode as _parse_expert_cache_mode
except ImportError:  # pragma: no cover
    _parse_expert_cache_mode = None

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

# calls and fallbacks count eager dispatch decisions; launches count kernel runs inside the op.
NF4_FUSED_STATS = {"calls": 0, "fallbacks": 0, "launches": 0}
_DISABLED_REASON = None   # set by hand / tests: every stack takes the dequant path
FAILED_SHAPES = {}        # (inner, outer, s_i, s_j) -> reason a build or launch failed
_OP_NS = "unsloth_zoo"


# Rows per expert up to which an unset UNSLOTH_MOE_NF4_FUSED means "auto"; unlisted devices stay off.
DEFAULT_AUTO_MAX_ROWS_BY_MAJOR = {12: 64}
DEFAULT_AUTO_MAX_ROWS_BY_CAPABILITY = {(8, 6): 64, (8, 9): 64}


_DEFAULT_AUTO_ROWS = {}


# Constant to Dynamo: a traced read of the dict would guard on it and recompile once it is filled.
@torch.compiler.assume_constant_result
def _default_auto_rows_for(index) -> int:
    rows = _DEFAULT_AUTO_ROWS.get(index)
    if rows is None:
        rows = 0
        if not is_rocm_torch(torch):
            try:
                cap = tuple(torch.cuda.get_device_capability(index))
                rows = DEFAULT_AUTO_MAX_ROWS_BY_CAPABILITY.get(cap, DEFAULT_AUTO_MAX_ROWS_BY_MAJOR.get(cap[0], 0))
            except Exception:
                rows = 0
        _DEFAULT_AUTO_ROWS[index] = rows
    return rows


def _default_auto_rows(device) -> int:
    if device is None or getattr(device, "type", None) != "cuda":
        return 0
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _default_auto_rows_for(index)


@torch.compiler.assume_constant_result
def _sm75_default(index):
    from .moe_grouped_sm75 import sm75_on
    try:
        return sm75_on(index)
    except Exception:
        return False


def nf4_fused_mode(device = None) -> str:
    """'0' off, 'sm75' implicit Turing, '1' sm80+ CUDA, 'auto' sm80+ CUDA up to a rows-per-expert cap, 'force' any CUDA device."""
    raw = os.environ.get("UNSLOTH_MOE_NF4_FUSED")
    if raw is None:
        # An explicitly enabled dequant-path policy owns that path (expert cache stacks are admitted from it).
        if getattr(device, "type", None) == "cuda" and _sm75_default(device.index):
            return "0" if _dequant_policy_explicit() else "sm75"
        return "auto" if _default_auto_rows(device) and not _dequant_policy_explicit() else "0"
    mode = raw.strip().lower()
    if mode in ("1", "true", "on", "yes"):
        return "1"
    if mode in ("auto", "force"):
        return mode
    return "0"


# Average rows per expert at or below which "auto" fuses: dequant dominates the dequant path there.
AUTO_MAX_ROWS = 128


# Per compute capability: whole training steps on A100 (sm80) lose at 64 rows per expert.
AUTO_MAX_ROWS_BY_CAPABILITY = {(8, 0): 32}


def nf4_auto_max_rows(device = None) -> int:
    raw = os.environ.get("UNSLOTH_MOE_NF4_AUTO_MAX_ROWS")
    if raw is not None:
        try:
            return int(raw)
        except ValueError:
            return AUTO_MAX_ROWS
    if os.environ.get("UNSLOTH_MOE_NF4_FUSED") is None:
        default = _default_auto_rows(device)
        if default:
            return default
    if device is not None and getattr(device, "type", None) == "cuda" and AUTO_MAX_ROWS_BY_CAPABILITY:
        try:
            cap = tuple(torch.cuda.get_device_capability(device))
        except Exception:
            return AUTO_MAX_ROWS
        return AUTO_MAX_ROWS_BY_CAPABILITY.get(cap, AUTO_MAX_ROWS)
    return AUTO_MAX_ROWS


def nf4_auto_fused(rows, num_experts, device = None) -> bool:
    """Shapes only (no host sync); under torch.compile this guards on the row count."""
    return rows <= nf4_auto_max_rows(device) * num_experts


if triton is not None:

    def _configs():
        c = triton.Config
        out = []
        for bm in (16, 32, 64, 128):
            for bn in (64, 128):
                for warps in (4, 8):
                    for lut in (0, 1):
                        if warps == 8 and bm * bn < 64 * 64:
                            continue
                        out.append(c({"BM": bm, "BN": bn, "BK": 64, "LUT": lut, "MSUB": 1}, num_warps = warps, num_stages = 3))
        return out

    def _prune(configs, named_args, **kwargs):
        # Shared memory and the pair layout need BK, BN >= 16 and even; small dims drop huge tiles.
        args = {**named_args, **kwargs}
        I, J, rows = args["I"], args["J"], args["M_HINT"]
        # BM by average rows per expert: a tile mostly past an expert's last row decodes for nothing.
        bms = (16, 32) if rows <= 16 else (32, 64) if rows <= 64 else (64, 128)
        keep = [
            cfg for cfg in configs
            if cfg.kwargs["BM"] in bms
            # A [64+, 32] pair tile transposed for the dot trips TritonGPUOptimizeDotOperands on sm100.
            and not (args["PAIR"] == 2 and cfg.kwargs["BK"] < 64)
            and cfg.kwargs["BN"] <= max(16, triton.next_power_of_2(J))
            and cfg.kwargs["BK"] <= max(16, triton.next_power_of_2(I))
        ]
        return keep or configs[:1]

    @triton.jit
    def _nf4_select(nib, CODE):
        # code[nib] as a select tree on the nibble bits (bitsandbytes' dDequantizeNF4 shape): no gather.
        b0 = (nib & 1) != 0
        b1 = (nib & 2) != 0
        b2 = (nib & 4) != 0
        b3 = (nib & 8) != 0
        v0 = tl.where(b0, tl.load(CODE + 1), tl.load(CODE + 0))
        v1 = tl.where(b0, tl.load(CODE + 3), tl.load(CODE + 2))
        v2 = tl.where(b0, tl.load(CODE + 5), tl.load(CODE + 4))
        v3 = tl.where(b0, tl.load(CODE + 7), tl.load(CODE + 6))
        v4 = tl.where(b0, tl.load(CODE + 9), tl.load(CODE + 8))
        v5 = tl.where(b0, tl.load(CODE + 11), tl.load(CODE + 10))
        v6 = tl.where(b0, tl.load(CODE + 13), tl.load(CODE + 12))
        v7 = tl.where(b0, tl.load(CODE + 15), tl.load(CODE + 14))
        w0 = tl.where(b1, v1, v0)
        w1 = tl.where(b1, v3, v2)
        w2 = tl.where(b1, v5, v4)
        w3 = tl.where(b1, v7, v6)
        x0 = tl.where(b2, w1, w0)
        x1 = tl.where(b2, w3, w2)
        return tl.where(b3, x1, x0)

    @triton.jit
    def _code(nib, CODE, LUT: tl.constexpr):  # 1 select nf4 code, else table load
        if LUT == 1:
            return _nf4_select(nib, CODE)
        return tl.load(CODE + nib)

    @triton.jit
    def _decode_pairs(q, scale, CODE, W_DT: tl.constexpr, OUT_DT: tl.constexpr, LUT: tl.constexpr):  # weight dtype / out dtype / nf4 code select
        hi = _code((q >> 4).to(tl.int32), CODE, LUT)
        lo = _code((q & 15).to(tl.int32), CODE, LUT)
        hi = (hi * scale).to(W_DT).to(OUT_DT)
        lo = (lo * scale).to(W_DT).to(OUT_DT)
        return hi, lo

    @triton.jit
    def _scale(blk, mask, ABSMAX, CODE2, ABSMAX2, OFFSET, BS2: tl.constexpr, NESTED: tl.constexpr):  # nested absmax block / double quant
        if NESTED:
            aq = tl.load(ABSMAX + blk, mask = mask, other = 0).to(tl.int32)
            am2 = tl.load(ABSMAX2 + blk // BS2, mask = mask, other = 0.0).to(tl.float32)
            # Multiply then add, two roundings, as bitsandbytes does.
            return tl.load(CODE2 + aq) * am2 + tl.load(OFFSET).to(tl.float32)
        return tl.load(ABSMAX + blk, mask = mask, other = 0.0).to(tl.float32)

    @triton.autotune(configs = _configs(), key = ["I", "J", "M_HINT", "PAIR"], prune_configs_by = {"early_config_prune": _prune})
    # M / M_HINT are never read in the body (M_HINT is only the autotune key), so not specialized.
    @triton.jit(do_not_specialize = ["M", "M_HINT"])
    def _nf4_grouped_kernel(
        A, Q, ABSMAX, CODE2, ABSMAX2, OFFSET, CODE, ENDS, C, ADDEND,
        M, M_HINT,
        NUM_E: tl.constexpr, E_POW2: tl.constexpr,  # num experts / num experts pow2
        I: tl.constexpr, J: tl.constexpr, S_I: tl.constexpr, S_J: tl.constexpr,  # weight in / out dims and their strides
        PAIR: tl.constexpr,                 # 1: bytes pair along J, 2: along I, 0: per element
        BS: tl.constexpr, BS2: tl.constexpr, NESTED: tl.constexpr, W_DT: tl.constexpr,  # nf4 block / nested block / double quant / weight dtype
        HAS_ADD: tl.constexpr,              # 1: add ADDEND to the fp32 sum before it is rounded
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, LUT: tl.constexpr,  # tile M / N / K, nf4 code select
        MSUB: tl.constexpr,                 # M sub-tiles sharing one decoded weight tile
    ):
        pid = tl.program_id(0)
        pid_n = tl.program_id(1)
        # Tile -> expert without a host sync: per-expert tile counts from the row ends, prefix-summed.
        e_idx = tl.arange(0, E_POW2)
        e_ok = e_idx < NUM_E
        ends = tl.load(ENDS + e_idx, mask = e_ok, other = 0).to(tl.int32)
        starts = tl.load(ENDS + e_idx - 1, mask = e_ok & (e_idx > 0), other = 0).to(tl.int32)
        tiles = tl.where(e_ok, (ends - starts + BM * MSUB - 1) // (BM * MSUB), 0)
        cum = tl.cumsum(tiles, 0)
        if pid >= tl.sum(tiles, 0):
            return
        e = tl.sum((cum <= pid).to(tl.int32), 0)
        sel = e_idx == e
        row_lo = tl.sum(tl.where(sel, starts, 0), 0)
        row_hi = tl.sum(tl.where(sel, ends, 0), 0)
        local = pid - tl.sum(tl.where(sel, cum - tiles, 0), 0)

        offs_m = row_lo + local * (BM * MSUB) + tl.arange(0, BM)
        mask_m = offs_m < row_hi
        offs_m = offs_m.to(tl.int64)
        offs_m1 = offs_m + BM
        mask_m1 = offs_m1 < row_hi
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_n = offs_n < J
        w_base = e.to(tl.int64) * (I * J)       # even whenever PAIR != 0
        out_dt = C.dtype.element_ty

        acc = tl.zeros((BM, BN), dtype = tl.float32)
        acc1 = tl.zeros((BM, BN), dtype = tl.float32)
        for k0 in range(0, I, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < I
            a = tl.load(A + offs_m[:, None] * I + offs_k[None, :], mask = mask_m[:, None] & mask_k[None, :], other = 0.0)
            if PAIR == 1:
                # W[k, n] at w_base + k * J + n: a byte holds columns 2p (high nibble) and 2p + 1.
                offs_p = pid_n * (BN // 2) + tl.arange(0, BN // 2)
                bmask = mask_k[:, None] & (offs_p < J // 2)[None, :]
                byte = w_base // 2 + offs_k[:, None].to(tl.int64) * (J // 2) + offs_p[None, :]
                q = tl.load(Q + byte, mask = bmask, other = 0)
                if (J % BS == 0) and (BS % BN == 0):
                    # The tile's columns sit in one absmax block per row: one scale per k.
                    blk = (w_base + offs_k.to(tl.int64) * J + pid_n * BN) // BS
                    s = _scale(blk, mask_k, ABSMAX, CODE2, ABSMAX2, OFFSET, BS2, NESTED)[:, None]
                else:
                    s = _scale(byte // (BS // 2), bmask, ABSMAX, CODE2, ABSMAX2, OFFSET, BS2, NESTED)
                hi, lo = _decode_pairs(q, s, CODE, W_DT, out_dt, LUT)
                b = tl.reshape(tl.join(hi, lo), (BK, BN))
            elif PAIR == 2:
                # W[k, n] at w_base + n * I + k: a byte holds rows 2p and 2p + 1 of one column.
                offs_p = k0 // 2 + tl.arange(0, BK // 2)
                bmask = mask_n[:, None] & (offs_p < I // 2)[None, :]
                byte = w_base // 2 + offs_n[:, None].to(tl.int64) * (I // 2) + offs_p[None, :]
                q = tl.load(Q + byte, mask = bmask, other = 0)
                if (I % BS == 0) and (BS % BK == 0):
                    blk = (w_base + offs_n.to(tl.int64) * I + k0) // BS
                    s = _scale(blk, mask_n, ABSMAX, CODE2, ABSMAX2, OFFSET, BS2, NESTED)[:, None]
                else:
                    s = _scale(byte // (BS // 2), bmask, ABSMAX, CODE2, ABSMAX2, OFFSET, BS2, NESTED)
                hi, lo = _decode_pairs(q, s, CODE, W_DT, out_dt, LUT)
                b = tl.trans(tl.reshape(tl.join(hi, lo), (BN, BK)))
            else:
                bmask = mask_k[:, None] & mask_n[None, :]
                flat = w_base + offs_k[:, None].to(tl.int64) * S_I + offs_n[None, :].to(tl.int64) * S_J
                q = tl.load(Q + flat // 2, mask = bmask, other = 0)
                nib = tl.where((flat % 2) == 0, q >> 4, q & 15).to(tl.int32)
                s = _scale(flat // BS, bmask, ABSMAX, CODE2, ABSMAX2, OFFSET, BS2, NESTED)
                b = (_code(nib, CODE, LUT) * s).to(W_DT).to(out_dt)
            # Masked weights decode finite against zero A / unstored columns: no select needed.
            acc = tl.dot(a, b, acc)
            if MSUB == 2:
                a1 = tl.load(A + offs_m1[:, None] * I + offs_k[None, :], mask = mask_m1[:, None] & mask_k[None, :], other = 0.0)
                acc1 = tl.dot(a1, b, acc1)
        if HAS_ADD:
            acc += tl.load(ADDEND + offs_m[:, None] * J + offs_n[None, :], mask = mask_m[:, None] & mask_n[None, :], other = 0.0).to(tl.float32)
        tl.store(C + offs_m[:, None] * J + offs_n[None, :], acc.to(out_dt), mask = mask_m[:, None] & mask_n[None, :])
        if MSUB == 2:
            if HAS_ADD:
                acc1 += tl.load(ADDEND + offs_m1[:, None] * J + offs_n[None, :], mask = mask_m1[:, None] & mask_n[None, :], other = 0.0).to(tl.float32)
            tl.store(C + offs_m1[:, None] * J + offs_n[None, :], acc1.to(out_dt), mask = mask_m1[:, None] & mask_n[None, :])

    _TL_DTYPES = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}


def _passthrough_errors():
    """Not kernel faults, so never a reason to blacklist a shape: OOM and checkpoint control flow."""
    try:
        from unsloth_zoo.temporary_patches.moe_triton_kernels import _autograd_control_flow_errors
        flow = _autograd_control_flow_errors()
    except ImportError:
        flow = ()
    return flow + out_of_memory_errors()


def _launch(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j, blocksize, blocksize2, nested, w_dtype,
            addend = None):
    M = a.shape[0]
    out = a.new_empty((M, outer))
    if M == 0:
        return out if addend is None else addend.to(a.dtype).clone()
    E = ends.shape[0]
    if addend is None and os.environ.get("UNSLOTH_MOE_NF4_FUSED") is None and _sm75_default(a.device.index):
        from .moe_grouped_sm75 import sm75_nf4_mm
        key = (inner, outer, s_i, s_j)
        try:
            if (key not in FAILED_SHAPES and blocksize == 64 and nested and blocksize2 == 256
                and sm75_nf4_mm(a, packed, out, ends, s_i == 1, w_dtype == torch.bfloat16,
                                absmax, code2, absmax2, offset, code)):
                NF4_FUSED_STATS["launches"] += 1
                return out
        except _passthrough_errors():
            raise
        except Exception as exc:
            FAILED_SHAPES[key] = str(exc)[:800]
            logger.warning(f"Unsloth: sm75 NF4 failed, using decoded weights: {exc}")
        return _dequant_grouped_mm(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer,
                                   s_i, s_j, blocksize, blocksize2, nested, w_dtype)
    if s_j == 1 and outer % 2 == 0:
        pair = 1
    elif s_i == 1 and inner % 2 == 0:
        pair = 2
    else:
        pair = 0
    m_hint = triton.next_power_of_2(max(1, M // max(E, 1)))
    grid = lambda meta: (triton.cdiv(M, meta["BM"] * meta["MSUB"]) + E, triton.cdiv(outer, meta["BN"]))
    key = (inner, outer, s_i, s_j)
    if _DISABLED_REASON is not None or key in FAILED_SHAPES:
        return _launch_eager(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                             blocksize, blocksize2, nested, w_dtype, addend = addend)
    NF4_FUSED_STATS["launches"] += 1
    try:
        _run_kernel(a, out, grid, packed, absmax, code2, absmax2, offset, code, ends, M, m_hint, E,
                    inner, outer, s_i, s_j, pair, blocksize, blocksize2, nested, w_dtype, addend = addend)
    except Exception as exc:
        NF4_FUSED_STATS["launches"] -= 1
        if isinstance(exc, _passthrough_errors()):
            try:
                raise exc
            finally:
                del exc   # its traceback holds this frame: keeping it pins the failed call's tensors
        # Decode in torch for this call; later calls for this shape take the dequant path.
        FAILED_SHAPES[key] = f"{type(exc).__name__}: {exc}"[:800]
        logger.warning(f"Unsloth: the NF4 fused grouped GEMM failed for {key}, using the dequant path: {FAILED_SHAPES[key]}")
        return _launch_eager(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                             blocksize, blocksize2, nested, w_dtype, addend = addend)
    return out


# Fixed by default: a timing-picked config may use other MMA instructions and round differently.
def _fixed_config(m_hint, inner, outer, pair):
    bm = 16 if m_hint <= 16 else 32 if m_hint <= 32 else 64 if m_hint <= 64 else 128
    msub = 1
    if m_hint >= 256:
        bm, msub = 64, 2
    bn = 128 if pair == 2 else 64
    bn = min(bn, max(16, triton.next_power_of_2(outer)))
    bk = 64 if pair == 2 else 32 if pair == 0 else min(64, max(16, triton.next_power_of_2(inner)))
    warps = 8 if bm * bn >= 128 * 128 else 4
    return {"BM": bm, "BN": bn, "BK": bk, "LUT": 1, "MSUB": msub}, warps, 3


CONFIGS_USED = {}


def _run_kernel(a, out, grid, packed, absmax, code2, absmax2, offset, code, ends, M, m_hint, E,
                inner, outer, s_i, s_j, pair, blocksize, blocksize2, nested, w_dtype, addend = None):
    has_add = addend is not None
    addend = addend.contiguous() if has_add else out
    args = (a, packed, absmax, code2, absmax2, offset, code, ends, out, addend, M, m_hint)
    kwargs = dict(
        NUM_E = E, E_POW2 = max(16, triton.next_power_of_2(E)),
        I = inner, J = outer, S_I = s_i, S_J = s_j, PAIR = pair,
        BS = blocksize, BS2 = blocksize2, NESTED = nested, W_DT = _TL_DTYPES[w_dtype],
        HAS_ADD = has_add, enable_fp_fusion = False,
    )
    with torch.cuda.device(a.device):
        if os.environ.get("UNSLOTH_MOE_NF4_AUTOTUNE", "0") == "1":
            _nf4_grouped_kernel[grid](*args, **kwargs)
            key = ("autotune", inner, outer, m_hint, pair)
            if key not in CONFIGS_USED and getattr(_nf4_grouped_kernel, "best_config", None) is not None:
                CONFIGS_USED[key] = str(_nf4_grouped_kernel.best_config)
            return
        cfg, warps, stages = _fixed_config(m_hint, inner, outer, pair)
        CONFIGS_USED.setdefault((inner, outer, m_hint, pair), f"{cfg} warps {warps} stages {stages}")
        _nf4_grouped_kernel.fn[grid(cfg)](*args, **kwargs, **cfg, num_warps = warps, num_stages = stages)


def _decode_torch(packed, absmax, code2, absmax2, offset, code, numel, blocksize, blocksize2, nested, w_dtype):
    """The same decode in torch ops: flat [numel] stack in w_dtype."""
    q = packed.reshape(-1)
    nib = torch.stack(((q >> 4), (q & 15)), dim = -1).reshape(-1).long()
    if nested:
        scale = code2[absmax.long()] * absmax2.float().repeat_interleave(blocksize2)[: absmax.numel()] + offset.float()
    else:
        scale = absmax.float()
    scale = scale.repeat_interleave(blocksize)[:numel]
    return (code[nib][:numel] * scale).to(w_dtype)


def _launch_eager(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                  blocksize, blocksize2, nested, w_dtype, addend = None):
    E = ends.shape[0]
    flat = _decode_torch(packed, absmax, code2, absmax2, offset, code, E * inner * outer,
                         blocksize, blocksize2, nested, w_dtype)
    w = flat.as_strided((E, inner, outer), (inner * outer, s_i, s_j)).to(a.dtype)
    out = a.new_zeros((a.shape[0], outer)) if addend is None else addend.to(a.dtype).clone()
    lo = 0
    for e, hi in enumerate(ends.tolist()):
        if hi > lo:
            acc = a[lo:hi].float() @ w[e].float()
            if addend is not None:
                acc = acc + addend[lo:hi].float()
            out[lo:hi] = acc.to(a.dtype)
        lo = hi
    return out


_W_DTYPE_CODE = {0: torch.float16, 1: torch.bfloat16, 2: torch.float32}
_W_DTYPE_ID = {v: k for k, v in _W_DTYPE_CODE.items()}


def _strides(kn_layout, K, N):
    return (N, 1) if kn_layout else (1, K)


def _register_ops():
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.nf4_grouped_mm.default
    except (AttributeError, RuntimeError):
        pass

    @torch.library.custom_op(f"{_OP_NS}::nf4_grouped_mm", mutates_args = ())
    def nf4_grouped_mm_op(
        x: torch.Tensor, packed: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor,
        absmax2: torch.Tensor, code2: torch.Tensor, offset: torch.Tensor, offsets: torch.Tensor,
        K: int, N: int, kn_layout: bool, blocksize: int, blocksize2: int, nested: bool, w_dtype: int,
    ) -> torch.Tensor:
        # A checkpoint's second pass returns the first one's product; backward runs from the saved tensors either way.
        kind = kept_outputs.nf4_kind(N, K)
        saved = None if kind is None else kept_outputs.take(kind, [(x.shape[0], N)], x.dtype)
        if saved is not None:
            return saved[0].read()
        s_i, s_j = _strides(kn_layout, K, N)
        out = _launch(x.contiguous(), packed, absmax, code2, absmax2, offset, code, offsets,
                      K, N, s_i, s_j, blocksize, blocksize2, nested, _W_DTYPE_CODE[w_dtype])
        if kind is not None:
            kept_outputs.keep(kind, [out])
        return out

    @nf4_grouped_mm_op.register_fake
    def _(x, packed, absmax, code, absmax2, code2, offset, offsets, K, N, kn_layout, blocksize, blocksize2, nested, w_dtype):
        return x.new_empty((x.shape[0], N))

    @torch.library.custom_op(f"{_OP_NS}::nf4_grouped_mm_dx", mutates_args = ())
    def nf4_grouped_mm_dx_op(
        dy: torch.Tensor, packed: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor,
        absmax2: torch.Tensor, code2: torch.Tensor, offset: torch.Tensor, offsets: torch.Tensor,
        K: int, N: int, kn_layout: bool, blocksize: int, blocksize2: int, nested: bool, w_dtype: int,
    ) -> torch.Tensor:
        # dX[m, k] = sum_n dY[m, n] W[k, n]: inner N, outer K, same packed elements.
        s_k, s_n = _strides(kn_layout, K, N)
        return _launch(dy.contiguous(), packed, absmax, code2, absmax2, offset, code, offsets,
                       N, K, s_n, s_k, blocksize, blocksize2, nested, _W_DTYPE_CODE[w_dtype])

    @nf4_grouped_mm_dx_op.register_fake
    def _(dy, packed, absmax, code, absmax2, code2, offset, offsets, K, N, kn_layout, blocksize, blocksize2, nested, w_dtype):
        return dy.new_empty((dy.shape[0], K))

    def _setup_context(ctx, inputs, output):
        x, packed, absmax, code, absmax2, code2, offset, offsets, K, N, kn_layout, bs, bs2, nested, w_dtype = inputs
        ctx.save_for_backward(packed, absmax, code, absmax2, code2, offset, offsets)
        ctx.meta = (K, N, kn_layout, bs, bs2, nested, w_dtype)

    def _backward(ctx, grad):
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.ops.unsloth_zoo.nf4_grouped_mm_dx(grad, *ctx.saved_tensors, *ctx.meta)
        return (dx,) + (None,) * 14

    nf4_grouped_mm_op.register_autograd(_backward, setup_context = _setup_context)

    @torch.library.custom_op(f"{_OP_NS}::nf4_grouped_add_mm", mutates_args = ())
    def nf4_grouped_add_mm_op(
        x: torch.Tensor, addend: torch.Tensor, packed: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor,
        absmax2: torch.Tensor, code2: torch.Tensor, offset: torch.Tensor, offsets: torch.Tensor,
        K: int, N: int, kn_layout: bool, blocksize: int, blocksize2: int, nested: bool, w_dtype: int,
    ) -> torch.Tensor:
        s_i, s_j = _strides(kn_layout, K, N)
        return _launch(x.contiguous(), packed, absmax, code2, absmax2, offset, code, offsets,
                       K, N, s_i, s_j, blocksize, blocksize2, nested, _W_DTYPE_CODE[w_dtype], addend = addend)

    @nf4_grouped_add_mm_op.register_fake
    def _(x, addend, packed, absmax, code, absmax2, code2, offset, offsets, K, N, kn_layout, blocksize, blocksize2,
          nested, w_dtype):
        return x.new_empty((x.shape[0], N))

    def _setup_add_context(ctx, inputs, output):
        x, addend, packed, absmax, code, absmax2, code2, offset, offsets = inputs[:9]
        ctx.save_for_backward(packed, absmax, code, absmax2, code2, offset, offsets)
        ctx.meta = tuple(inputs[9:])
        ctx.addend_dtype = addend.dtype

    def _backward_add(ctx, grad):
        dx = dadd = None
        if ctx.needs_input_grad[0]:
            dx = torch.ops.unsloth_zoo.nf4_grouped_mm_dx(grad, *ctx.saved_tensors, *ctx.meta)
        if ctx.needs_input_grad[1]:
            dadd = grad if grad.dtype == ctx.addend_dtype else grad.to(ctx.addend_dtype)
        return (dx, dadd) + (None,) * 14

    nf4_grouped_add_mm_op.register_autograd(_backward_add, setup_context = _setup_add_context)
    return torch.ops.unsloth_zoo.nf4_grouped_mm.default


def _dequant_flat(packed, absmax, code2, absmax2, offset, code, numel, blocksize, blocksize2, nested, w_dtype):
    """The whole stack decoded flat [numel] in w_dtype, with the same bits as bitsandbytes."""
    if code.numel() == 16:
        try:
            from bitsandbytes.functional import QuantState, dequantize_4bit
            state2 = QuantState(absmax = absmax2, code = code2, blocksize = blocksize2, dtype = torch.float32) if nested else None
            qs = QuantState(absmax = absmax, shape = torch.Size((numel,)), code = code, blocksize = blocksize,
                            quant_type = "nf4", dtype = w_dtype, offset = offset if nested else None, state2 = state2)
            out = None
            if blocksize == 64:
                from unsloth_zoo.temporary_patches.moe_triton_kernels import nf4_dequant_triton
                out = nf4_dequant_triton(packed, qs, (numel,))
            if out is None and numel < 2**31:
                # bitsandbytes' decode comes before the torch one, which peaks at about 10x the stack.
                out = dequantize_4bit(packed.reshape(-1, 1), qs).reshape(-1)
            if out is not None:
                return out
        except Exception as exc:
            if isinstance(exc, _passthrough_errors()):
                try:
                    raise exc
                finally:
                    del exc
    return _decode_torch(packed, absmax, code2, absmax2, offset, code, numel, blocksize, blocksize2, nested, w_dtype)


def _dequant_grouped_mm(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                        blocksize, blocksize2, nested, w_dtype):
    """Dequant path: the strides match preprocess_weight, so the kernel and rounding match too."""
    from unsloth_zoo.temporary_patches.moe_utils import _grouped_mm_with_backward_fix
    E = ends.shape[0]
    flat = _dequant_flat(packed, absmax, code2, absmax2, offset, code, E * inner * outer,
                         blocksize, blocksize2, nested, w_dtype)
    w = flat.as_strided((E, inner, outer), (inner * outer, s_i, s_j))
    if w.dtype != a.dtype:
        w = w.to(a.dtype)
    # Autocast stays on inside a custom op and would return bf16 for an fp16 input, unlike the fake impl.
    with torch.no_grad(), torch.autocast(device_type = a.device.type, enabled = False):
        return _grouped_mm_with_backward_fix(a, w, ends)


AUTO_STATS = {"fused": 0, "dequant": 0}


def _auto_launch(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                 blocksize, blocksize2, nested, w_dtype, max_rows):
    """Must use the same rule as nf4_auto_fused: fused while rows <= max_rows * E."""
    if a.shape[0] > max_rows * ends.shape[0]:
        AUTO_STATS["dequant"] += 1
        return _dequant_grouped_mm(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                                   blocksize, blocksize2, nested, w_dtype)
    AUTO_STATS["fused"] += 1
    return _launch(a, packed, absmax, code2, absmax2, offset, code, ends, inner, outer, s_i, s_j,
                   blocksize, blocksize2, nested, w_dtype)


def _register_auto_ops():
    """One opaque node whatever the row count, so crossing the cap never recompiles."""
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.nf4_grouped_mm_auto.default
    except (AttributeError, RuntimeError):
        pass

    # The dequant path and the failed-launch fallback may sync with the host: CUDA graphs must not capture them.
    tags = {}
    if hasattr(torch, "Tag") and hasattr(torch.Tag, "cudagraph_unsafe"):
        import inspect
        if "tags" in inspect.signature(torch.library.custom_op).parameters:
            tags = {"tags": (torch.Tag.cudagraph_unsafe,)}

    @torch.library.custom_op(f"{_OP_NS}::nf4_grouped_mm_auto", mutates_args = (), **tags)
    def nf4_grouped_mm_auto_op(
        x: torch.Tensor, packed: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor,
        absmax2: torch.Tensor, code2: torch.Tensor, offset: torch.Tensor, offsets: torch.Tensor,
        K: int, N: int, kn_layout: bool, blocksize: int, blocksize2: int, nested: bool, w_dtype: int, max_rows: int,
    ) -> torch.Tensor:
        s_i, s_j = _strides(kn_layout, K, N)
        return _auto_launch(x.contiguous(), packed, absmax, code2, absmax2, offset, code, offsets,
                            K, N, s_i, s_j, blocksize, blocksize2, nested, _W_DTYPE_CODE[w_dtype], max_rows)

    @nf4_grouped_mm_auto_op.register_fake
    def _(x, packed, absmax, code, absmax2, code2, offset, offsets, K, N, kn_layout, blocksize, blocksize2, nested,
          w_dtype, max_rows):
        return x.new_empty((x.shape[0], N))

    @torch.library.custom_op(f"{_OP_NS}::nf4_grouped_mm_auto_dx", mutates_args = (), **tags)
    def nf4_grouped_mm_auto_dx_op(
        dy: torch.Tensor, packed: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor,
        absmax2: torch.Tensor, code2: torch.Tensor, offset: torch.Tensor, offsets: torch.Tensor,
        K: int, N: int, kn_layout: bool, blocksize: int, blocksize2: int, nested: bool, w_dtype: int, max_rows: int,
    ) -> torch.Tensor:
        s_k, s_n = _strides(kn_layout, K, N)
        return _auto_launch(dy.contiguous(), packed, absmax, code2, absmax2, offset, code, offsets,
                            N, K, s_n, s_k, blocksize, blocksize2, nested, _W_DTYPE_CODE[w_dtype], max_rows)

    @nf4_grouped_mm_auto_dx_op.register_fake
    def _(dy, packed, absmax, code, absmax2, code2, offset, offsets, K, N, kn_layout, blocksize, blocksize2, nested,
          w_dtype, max_rows):
        return dy.new_empty((dy.shape[0], K))

    def _setup_context(ctx, inputs, output):
        x, packed, absmax, code, absmax2, code2, offset, offsets = inputs[:8]
        ctx.save_for_backward(packed, absmax, code, absmax2, code2, offset, offsets)
        ctx.meta = tuple(inputs[8:])

    def _backward(ctx, grad):
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.ops.unsloth_zoo.nf4_grouped_mm_auto_dx(grad, *ctx.saved_tensors, *ctx.meta)
        return (dx,) + (None,) * 15

    nf4_grouped_mm_auto_op.register_autograd(_backward, setup_context = _setup_context)
    return torch.ops.unsloth_zoo.nf4_grouped_mm_auto.default


_OP = _register_ops() if triton is not None else None
_ADD_OP = torch.ops.unsloth_zoo.nf4_grouped_add_mm.default if _OP is not None else None
_AUTO_OP = _register_auto_ops() if triton is not None else None


def _dequant_policy_explicit() -> bool:
    if os.environ.get("UNSLOTH_MOE_SELECTIVE_DEQUANT", "auto") == "1":
        return True
    chunk = os.environ.get("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "0").strip()
    if chunk.isdigit() and int(chunk) > 0:
        return True
    if _parse_expert_cache_mode is None:
        return False
    # The cache declines compiled callers unless UNSLOTH_MOE_EXPERT_CACHE_TRACED=1.
    if torch.compiler.is_compiling() and os.environ.get("UNSLOTH_MOE_EXPERT_CACHE_TRACED", "0") != "1":
        return False
    return _parse_expert_cache_mode(os.environ.get("UNSLOTH_MOE_EXPERT_CACHE", "0")) is not None


def nf4_auto_in_op() -> bool:
    """Whether 'auto' decides inside one op; otherwise a Dynamo guard on rows recompiles at the cap."""
    if os.environ.get("UNSLOTH_MOE_NF4_AUTO_IN_OP", "1") == "0":
        return False
    return not _dequant_policy_explicit()


class _KeptProduct(torch.autograd.Function):
    """Returns the first pass's product (LoRA included); the list box keeps it out of autograd's inputs."""

    @staticmethod
    def forward(ctx, x, addend, tensors, meta, box):
        ctx.save_for_backward(*tensors)
        ctx.meta, ctx.addend_dtype = meta, None if addend is None else addend.dtype
        return box.pop()

    @staticmethod
    def backward(ctx, grad):
        dx = torch.ops.unsloth_zoo.nf4_grouped_mm_dx(grad, *ctx.saved_tensors, *ctx.meta) if ctx.needs_input_grad[0] else None
        return dx, grad.to(ctx.addend_dtype) if ctx.needs_input_grad[1] else None, None, None, None


def nf4_grouped_mm(x, offsets, spec, addend = None, keep_slot = None, proj = None):
    """x [M, K] sorted by expert, offsets int32 [E] inclusive row ends (offsets[-1] == M) -> [M, N].
    `addend` [M, N] (the LoRA term) joins the fp32 sum before it is rounded."""
    op, args = (_OP, (x,)) if addend is None else (_ADD_OP, (x, addend))
    tensors = (spec["packed"], spec["absmax"], spec["code"], spec["absmax2"], spec["code2"], spec["offset"], offsets)
    meta = (spec["K"], spec["N"], spec["kn_layout"], spec["blocksize"], spec["blocksize2"], spec["nested"], spec["w_dtype"])
    keeps = False
    if keep_slot is not None:
        from unsloth_zoo.temporary_patches.moe_fp8_grouped import _keeps_base
        keeps = _keeps_base(keep_slot, x, spec["N"]) and keep_slot.replaying == torch.is_grad_enabled()
    if keeps and keep_slot.replaying:
        kept = keep_slot.take(f"{proj}_nf4", x.shape[0], x.dtype, x.device)
        if kept is not None:
            return _KeptProduct.apply(x, addend, tensors, meta, [kept])
    out = op(*args, *tensors, *meta)
    if keeps and not keep_slot.replaying:
        keep_slot.store(f"{proj}_nf4", out)
    return out


def _unwrap(param):
    while hasattr(param, "base_layer"):
        param = param.base_layer
    return param


def _device_ok(device, mode) -> bool:
    if device.type != "cuda" or is_rocm_torch(torch):
        return False
    if mode == "sm75":
        return _sm75_default(device.index)
    if mode == "force":
        return True
    return torch.cuda.get_device_capability(device)[0] >= 8


def _layout_from_preprocess(shape, preprocess):
    """True: logical [K, N] == stored; False: logical is the stored transpose; None: anything else."""
    probe = torch.empty(shape, device = "meta")
    out = preprocess(probe)
    if out is probe:
        return True, tuple(shape[1:])
    if (
        out.dim() == 3 and out.shape == (shape[0], shape[2], shape[1])
        and out.stride() == (probe.stride(0), 1, shape[2])
    ):
        return False, (shape[2], shape[1])
    return None, None


def nf4_grouped_spec(param, preprocess, compute_dtype, mode = None):
    """Arguments for nf4_grouped_mm, or None for the dequant path; preprocess maps [E, a, b] to [E, K, N]."""
    mode = nf4_fused_mode(getattr(_unwrap(param), "device", None)) if mode is None else mode
    if mode == "0" or _OP is None or _DISABLED_REASON is not None:
        return None
    try:
        from bitsandbytes.nn import Params4bit
    except Exception:
        return None
    param = _unwrap(param)
    if not isinstance(param, Params4bit) or param.requires_grad:
        return None
    qs = getattr(param, "quant_state", None)
    if qs is None or getattr(qs, "quant_type", None) != "nf4" or compute_dtype not in (torch.float16, torch.bfloat16):
        return None
    if not _device_ok(param.device, mode):
        return None
    shape = getattr(param, "_original_shape", None) or qs.shape
    if shape is None or len(shape) != 3:
        return None
    shape = tuple(int(s) for s in shape)
    numel = math.prod(shape)
    bs = int(qs.blocksize)
    if bs < 2 or bs % 2 or qs.dtype not in _W_DTYPE_ID or qs.code.numel() != 16:
        return None
    data = param.data
    if not data.is_contiguous():
        return None
    packed = data.reshape(-1)
    if packed.dtype != torch.uint8:
        packed = packed.view(torch.uint8)   # FSDP float quant storage holds the same bytes
    if packed.numel() * 2 != numel or qs.absmax.numel() != -(-numel // bs):
        return None
    kn_layout, kn = _layout_from_preprocess(shape, preprocess)
    if kn_layout is None:
        return None
    device = packed.device
    code = qs.code if qs.code.dtype == torch.float32 else qs.code.float()
    nested = bool(getattr(qs, "nested", False))
    if nested:
        s2 = qs.state2
        offset = qs.offset
        if not isinstance(offset, torch.Tensor):
            offset = torch.tensor(float(offset), dtype = torch.float32, device = device)
        absmax, absmax2 = qs.absmax, s2.absmax
        code2 = s2.code if s2.code.dtype == torch.float32 else s2.code.float()
        bs2 = int(s2.blocksize)
        if absmax.dtype != torch.uint8:
            return None
    else:
        absmax = qs.absmax
        if absmax.dtype != torch.float32:
            absmax = absmax.float()
        absmax2 = code2 = offset = absmax   # unused, valid pointers
        bs2 = 1
    tensors = (code, absmax, absmax2, code2, offset.reshape(-1))
    if any(t.device != device for t in tensors):
        return None
    return {
        "packed": packed, "absmax": absmax, "code": code, "absmax2": absmax2, "code2": code2,
        "offset": offset.reshape(-1), "K": int(kn[0]), "N": int(kn[1]), "kn_layout": kn_layout,
        "blocksize": bs, "blocksize2": bs2, "nested": nested, "w_dtype": _W_DTYPE_ID[qs.dtype],
        "num_experts": shape[0],
    }


def maybe_nf4_grouped_mm(inputs, offsets, source, preprocess, addend = None, keep_slot = None, proj = None):
    mode = nf4_fused_mode(inputs.device)
    # Unset auto never takes the in-op branch (no LoRA fold / kept base there).
    in_op = (mode == "auto" and os.environ.get("UNSLOTH_MOE_NF4_FUSED") is not None and nf4_auto_in_op()
             and _AUTO_OP is not None)
    if mode == "auto" and not in_op and not nf4_auto_fused(inputs.shape[0], offsets.shape[0], inputs.device):
        return None
    try:
        spec = nf4_grouped_spec(source, preprocess, inputs.dtype)
    except Exception:
        spec = None
    if spec is None:
        if mode != "0" and not torch.compiler.is_compiling():
            NF4_FUSED_STATS["fallbacks"] += 1
        return None
    if (
        inputs.dim() != 2 or inputs.shape[1] != spec["K"] or offsets.shape[0] != spec["num_experts"]
        or inputs.device != spec["packed"].device
    ):
        return None
    if mode == "sm75":
        from .moe_grouped_sm75 import NF4_ROWS_PER_EXPERT
        K, N, E = spec["K"], spec["N"], spec["num_experts"]
        if (
            inputs.dtype != torch.float16 or offsets.ndim != 1
            or not 64 <= E <= 1024 or not E < inputs.shape[0] <= NF4_ROWS_PER_EXPERT * E
            or K % 64 or N % 64 or min(K, N) < 64 or max(K, N) > 8192
            or not spec["nested"] or spec["blocksize"] != 64 or spec["blocksize2"] != 256
        ):
            return None
    if FAILED_SHAPES:
        K, N = spec["K"], spec["N"]
        s_k, s_n = _strides(spec["kn_layout"], K, N)
        if (K, N, s_k, s_n) in FAILED_SHAPES or (N, K, s_n, s_k) in FAILED_SHAPES:
            return None
    offsets = offsets if offsets.dtype == torch.int32 else offsets.to(torch.int32)
    addend = None if addend is None else addend()
    if in_op:
        out = _AUTO_OP(
            inputs, spec["packed"], spec["absmax"], spec["code"], spec["absmax2"], spec["code2"], spec["offset"],
            offsets, spec["K"], spec["N"], spec["kn_layout"], spec["blocksize"], spec["blocksize2"],
            spec["nested"], spec["w_dtype"], nf4_auto_max_rows(inputs.device),
        )
        if addend is not None:
            out = out + addend
    elif mode == "sm75" and addend is not None:
        out = nf4_grouped_mm(inputs, offsets, spec, None, keep_slot, proj) + addend  # this kernel takes no addend
    else:
        out = nf4_grouped_mm(inputs, offsets, spec, addend, keep_slot, proj)
    if not torch.compiler.is_compiling():
        NF4_FUSED_STATS["calls"] += 1
    return out
