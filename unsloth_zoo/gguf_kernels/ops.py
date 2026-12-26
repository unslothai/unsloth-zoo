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

"""Public GGUF kernel entry points.

``dequantize_gguf``            packed bytes -> dense tensor.
``gguf_linear``                x @ W^T (+ bias) against a packed weight, autograd gives dX only.
``gguf_linear_backward_input`` grad_out @ W.
``gguf_grouped_mm``            per-expert x @ W[e]^T (or x @ W[e]) on a packed (E, N, K) stack, rows sorted by
                               expert with ``counts`` (E,) like the other unsloth_zoo grouped MoE kernels.

CUDA (and ROCm) run Triton kernels: a fused GEMV for one row, a fused dequant-in-GEMM tile kernel for few rows
(and every grouped call). Below sm80 dense calls skip the tile kernel; grouped calls dequantize in chunks outside
CUDA graph capture; a multi-row GEMV takes 2 to 8 rows; there grouped decode (at most one row per two experts) runs
a grouped one-row GEMV. Kill switches: ``UNSLOTH_GGUF_TRITON=0``, ``UNSLOTH_GGUF_FUSED=0``,
``UNSLOTH_GGUF_PRE_SM80_FUSED=1``, ``UNSLOTH_GGUF_GEMV_ROWS=0`` (or a row cap), ``UNSLOTH_GGUF_GROUPED_GEMV=0``."""

import os
from typing import List, Optional

import torch

from unsloth_zoo.rocm_build import is_rocm_torch

from .formats import GGML_BLOCK, GGMLType as T, TABLE_OFFSETS, ggml_packed_bytes, ggml_row_bytes, ggml_type_id, table_values
from .reference import dequantize_reference
from unsloth_zoo.triton_fast_launch import launch as _fast_launch

# UNSLOTH_TRITON_FAST_LAUNCH=0 turns every cached launch off, this one included.
_GGUF_FAST_LAUNCH = os.environ.get("UNSLOTH_GGUF_FAST_LAUNCH", "1").strip().lower() not in ("0", "false", "no", "off")

__all__ = [
    "COMPILE_TRACED_DEQUANTIZE",
    "dequantize_gguf",
    "gguf_linear",
    "gguf_linear_backward_input",
    "gguf_grouped_mm",
    "gguf_kernels_available",
]

try:
    import triton  # noqa: F401
    from . import triton_kernels as _tk
    _HAS_TRITON = True
except Exception:
    _tk = None
    _HAS_TRITON = False

_PASSTHROUGH = {T.F32: torch.float32, T.F16: torch.float16, T.BF16: torch.bfloat16}
# Formats whose 8-value group fields (u32 aux words, sign bytes, sub-block scales) dominate the decode: the tile GEMM
# indexes those per group (4-D tile); for the rest the cheaper reshape into a dot operand wins (L4 / A100 timings).
_SPLIT_MM = frozenset((T.IQ2_XXS, T.IQ3_XXS, T.IQ4_XS, T.Q3_K, T.Q6_K))
# The GEMV and dequantize kernels index group fields per group for every format.
_NO_SPLIT_GEMV = frozenset()
# gfx1151, Triton 3.6: split GEMV is wrong at some shapes for Q4_0/Q4_1/Q8_0/Q2_K, so ROCm uses flat for every format.
# Rows of x up to which the fused tile kernel beats Triton dequantize + cuBLAS (dense weights), from A100 / L4 runs
# at 17408 x 5120: on HBM datacenter parts (A100 / H100 / B200: sm80, sm90, sm100) dequantize + cuBLAS is cheap, so
# 256-value formats leave the fused path above 8 rows and the rest above 16; elsewhere (T4 / L4 / consumer cards)
# fused wins up to 128, except NVFP4 (16 everywhere). UNSLOTH_GGUF_FUSED_MAX_ROWS overrides.
_FUSED_MAX_ROWS_ENV = os.environ.get("UNSLOTH_GGUF_FUSED_MAX_ROWS")
_FUSED_MAX_ROWS = int(_FUSED_MAX_ROWS_ENV) if _FUSED_MAX_ROWS_ENV else None
_HBM_ARCHS = frozenset(((8, 0), (9, 0), (10, 0)))
_ROW_CAPS = {}


@torch.compiler.assume_constant_result
def _row_cap(index, big_blocks):
    key = (index, big_blocks)
    cap = _ROW_CAPS.get(key)
    if cap is None:
        hbm = not is_rocm_torch() and torch.cuda.get_device_capability(index) in _HBM_ARCHS
        cap = (8 if big_blocks else 16) if hbm else 128
        _ROW_CAPS[key] = cap
    return cap


# Below sm80 tl.dot is CUDA-core FMA: the tile GEMM ran ~10x slower than dequantize + cuBLAS on a T4 from 2 rows,
# so dense calls keep only the one-row GEMV (tile cap 0).
_PRE_SM80_MAX_ROWS = 0
_TENSOR_CORE_DOT = {}
# Grouped-fallback chunk budget in values (128 MB in 16-bit).
_GROUPED_CHUNK_ELEMS = 1 << 26
# Rows per expert (M / E) above which a grouped call leaves the fused tile kernel (it re-decodes each weight tile
# per BLOCK_M rows) for the chunked dequantize + 16-bit GEMM fallback. Crossovers from Qwen3-30B-A3B expert-shape
# sweeps on A100 / L4 / RTX PRO 6000 (PR #3211); ROCm unmeasured, keeps the fused kernel.
# UNSLOTH_GGUF_GROUPED_MAX_ROWS overrides.
_GROUPED_MAX_ROWS_ENV = os.environ.get("UNSLOTH_GGUF_GROUPED_MAX_ROWS")
_GROUPED_ROW_CAPS = {}
# (other 256-value blocks, Q6_K, smaller blocks)
_GROUPED_CAP_HBM = (192, 96, 32)
_GROUPED_CAP_SM120 = (224, 96, 64)
_GROUPED_CAP_OTHER = (160, 96, 64)
_NATIVE_GROUPED_GEMM = {}


def _grouped_row_cap(device, ggml_type):
    if _GROUPED_MAX_ROWS_ENV:
        try:
            return max(int(_GROUPED_MAX_ROWS_ENV), 0)
        except ValueError:
            pass
    key = (device.index or 0, ggml_type)
    cap = _GROUPED_ROW_CAPS.get(key)
    if cap is None:
        cap = _GROUPED_ROW_CAPS[key] = _default_grouped_row_cap(device.index or 0, ggml_type)
    return cap


def _default_grouped_row_cap(index, ggml_type):
    if is_rocm_torch():
        return 1 << 30
    cap = torch.cuda.get_device_capability(index)
    caps = _GROUPED_CAP_HBM if cap in _HBM_ARCHS else _GROUPED_CAP_SM120 if cap[0] >= 12 else _GROUPED_CAP_OTHER
    if ggml_type == T.Q6_K:
        return caps[1]
    return caps[0] if GGML_BLOCK[ggml_type][0] >= 256 else caps[2]


def _native_grouped_gemm(index):
    """Grouped GEMM per decoded chunk on HBM parts and sm90+; on sm86 / sm89 the per-expert cuBLAS loop was as fast."""
    ok = _NATIVE_GROUPED_GEMM.get(index)
    if ok is None:
        cap = torch.cuda.get_device_capability(index)
        ok = _NATIVE_GROUPED_GEMM[index] = not is_rocm_torch() and (cap in _HBM_ARCHS or cap[0] >= 9)
    return ok


@torch.compiler.assume_constant_result
def _tensor_core_dot(index):
    ok = _TENSOR_CORE_DOT.get(index)
    if ok is None:
        ok = _TENSOR_CORE_DOT[index] = is_rocm_torch() or torch.cuda.get_device_capability(index)[0] >= 8
    return ok


def _fma_dot(device):
    return not _tensor_core_dot(device.index or 0) and not _env_on("UNSLOTH_GGUF_PRE_SM80_FUSED", "0")


# Below sm80 only: tl.dot is CUDA-core FMA there. On L4 (sm89) this GEMV was 6% slower at 8 GRPO generations.
# Never on ROCm: gfx1151 (Triton 3.6) returned wrong rows for float32 x and for Q4_1 at 2-4 rows.
_GEMV_ROWS_ENV = os.environ.get("UNSLOTH_GGUF_GEMV_ROWS")
_GEMV_ROWS_MAX = 8


def _gemv_rows_max(device):
    if is_rocm_torch():
        return 0
    if _GEMV_ROWS_ENV is not None and _GEMV_ROWS_ENV.strip():
        try:
            return max(int(_GEMV_ROWS_ENV), 0)
        except ValueError:
            pass
    return _GEMV_ROWS_MAX if _fma_dot(device) else 0


def _fused_max_rows(device, ggml_type):
    if _FUSED_MAX_ROWS is not None:
        return _FUSED_MAX_ROWS
    if _fma_dot(device):
        return _PRE_SM80_MAX_ROWS
    cap = _row_cap(device.index or 0, GGML_BLOCK[ggml_type][0] >= 256)
    return min(cap, 16) if ggml_type == T.NVFP4 else cap


# Compiled code: up to this many weight values the fused custom op's Python launch costs more than the product saves
# (timed on T4, RTX 4060 Ti and 5060 Ti).
_COMPILED_DENSE_ELEMS = 1 << 24
# On an RTX 5060 Ti the fused product mostly lost at 128 rows and won at 64.
_COMPILED_FUSED_MAX_ROWS = 64


def _linear_fused_rows(x, ggml_type, shape, compiled = False):
    """Rows up to which ``x @ W^T`` multiplies straight from the packed blocks; above it, dequantize + matmul.
    Never depends on the row count: a dynamic graph compiles once per side of the limit, not per batch size.
    One row (the GEMV) does not ask here."""
    if x.dtype == torch.float32:
        return 0
    # ROCm: not timed compiled.
    if compiled and (shape[0] * shape[1] <= _COMPILED_DENSE_ELEMS or is_rocm_torch()):
        return 0
    if _FUSED_MAX_ROWS is not None:
        return _FUSED_MAX_ROWS
    rows = max(_fused_max_rows(x.device, ggml_type), _gemv_rows_max(x.device))
    return min(rows, _COMPILED_FUSED_MAX_ROWS) if compiled else rows


def _env_on(name, default = "1"):
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _triton_ok(t):
    return _HAS_TRITON and t.is_cuda and _env_on("UNSLOTH_GGUF_TRITON")


def _old_triton():
    try:
        major, minor = (int(v) for v in triton.__version__.split(".")[:2])
    except Exception:
        return False
    return (major, minor) < (3, 3)


_OLD_TRITON = _HAS_TRITON and _old_triton()
_DOT_LOWERS = {}


@torch.compiler.assume_constant_result
def _dot_lowers(index):
    # Triton < 3.3 aborts the process lowering tl.dot on sm_100 / sm_120 (an assert, not an exception): as mxfp4_gemm.
    ok = _DOT_LOWERS.get(index)
    if ok is None:
        from unsloth_zoo.rocm_build import is_rocm_torch
        ok = _DOT_LOWERS[index] = not _OLD_TRITON or is_rocm_torch(torch) or torch.cuda.get_device_capability(index)[0] < 10
    return ok


_TABLES = {}


def _table(device):
    key = (device.type, device.index)
    tab = _TABLES.get(key)
    if tab is None:
        tab = torch.tensor(table_values(), dtype = torch.int8, device = device)
        _TABLES[key] = tab
    return tab


def _check(packed, ggml_type, shape, *others):
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise TypeError("Unsloth: packed GGUF weight must be a torch.uint8 tensor")
    need = ggml_packed_bytes(ggml_type, shape)
    if packed.numel() != need:
        raise ValueError(f"Unsloth: packed GGUF tensor has {packed.numel()} bytes, shape {tuple(shape)} needs {need}")
    for name, t in others:
        if t is not None and t.device != packed.device:
            raise ValueError(f"Unsloth: {name} is on {t.device} but the packed GGUF weight is on {packed.device}")


def _launch_ok(err):
    """Re-raise what a fallback must not hide: compile-time tracing, OOM."""
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return False
    mod = type(err).__module__ or ""
    return not mod.startswith("torch._dynamo")


_WARNED = set()


def _warn_fallback(what, err):
    if what not in _WARNED:
        _WARNED.add(what)
        import warnings
        warnings.warn(f"Unsloth: GGUF Triton {what} failed ({type(err).__name__}: {err}); using the torch path.")


def _dequant_triton(packed, ggml_type, shape, dtype):
    qk, bs = GGML_BLOCK[ggml_type]
    K = shape[-1]
    rows = packed.numel() // ggml_row_bytes(ggml_type, K)
    # sm < 80 has no bf16 conversion instruction (Triton 3.2 cannot emit one): decode to float32, round in torch.
    native = dtype != torch.bfloat16 or is_rocm_torch() or torch.cuda.get_device_capability(packed.device)[0] >= 8
    out = torch.empty(shape, dtype = dtype if native else torch.float32, device = packed.device)
    if out.numel() == 0:
        return out.to(dtype)
    NB = max(1, 256 // qk)
    BLOCK_R = 16
    grid = (-(-rows // BLOCK_R), -(-(K // qk) // NB))
    args = (packed, out, _table(packed.device), rows, K, ggml_row_bytes(ggml_type, K))
    constexprs = dict(TYPE = ggml_type, QK = qk, BS = bs, BLOCK_R = BLOCK_R, NB = NB, SPLIT = True)
    if _GGUF_FAST_LAUNCH:
        # Skips JITFunction's per-call binding (most of a T4 decode's host time); a device switch falls back to Triton's path.
        index = packed.device.index if packed.device.index is not None else torch.cuda.current_device()
        _fast_launch(_tk.dequantize_kernel, grid, args, constexprs, index, (out,), num_warps = 4, enable_fp_fusion = False)
    else:
        with torch.cuda.device(packed.device):
            _tk.dequantize_kernel[grid](*args, **constexprs, num_warps = 4, enable_fp_fusion = False)
    return out if native else out.to(dtype)


# Under torch.compile the dequantize kernel is launched straight from the graph (Dynamo traces a user Triton
# kernel, Inductor launches it from its wrapper): no Python custom op per use, which costs about as much host time as
# the decode itself costs the GPU in a LoRA step, and the matmul after it stays an aten op Inductor plans.
# Same kernel and launch arguments as _dequant_triton. Inductor keeps `enable_fp_fusion = False` on a user kernel it
# launches from torch 2.14 (before, it re-emits the kernel with fp fusion on, so the decode would not be bitwise the
# eager one): UNSLOTH_GGUF_TRACED unset / "auto" = on from 2.14, "1" on, "0" custom ops only.
def _torch_at_least(major, minor):
    try:
        found = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    except Exception:
        return False
    return found >= (major, minor)


def _traced_setting():
    value = os.environ.get("UNSLOTH_GGUF_TRACED", "auto").strip().lower()
    if value in ("0", "false", "no", "off"):
        return False
    if value in ("1", "true", "yes", "on"):
        return _HAS_TRITON
    return _HAS_TRITON and _torch_at_least(2, 14)


_TRACED = _traced_setting()
# Feature flag for callers: Unsloth picks these kernels by default only when it is set.
COMPILE_TRACED_DEQUANTIZE = _TRACED


def _tag_compile_caches():
    """Inductor's FX graph cache keys a traced user kernel without its source: key compiled graphs on this kernel
    file too, so a cached graph never launches an older decoder."""
    try:
        import hashlib
        config = torch.compiler.config
        if not hasattr(config, "cache_key_tag"):
            return
        with open(_tk.__file__, "rb") as f:
            tag = "unsloth_zoo_gguf:" + hashlib.sha256(f.read()).hexdigest()[:16]
        # Comma-separated like the other Unsloth tags.
        tags = [t for t in (config.cache_key_tag or "").split(",") if t]
        if tag not in tags:
            # Plain assignment is per thread on torch >= 2.12; autograd's backward thread would miss it.
            from unsloth_zoo.torch_config import set_torch_config
            set_torch_config(config, "cache_key_tag", ",".join(tags + [tag]))
        # Inductor compile workers read the tag from the environment at startup.
        os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] = config.cache_key_tag
    except Exception:
        pass


if _TRACED:
    _tag_compile_caches()
_NATIVE_BF16 = {}


@torch.compiler.assume_constant_result
def _native_bf16(index):
    native = _NATIVE_BF16.get(index)
    if native is None:
        native = _NATIVE_BF16[index] = is_rocm_torch() or torch.cuda.get_device_capability(index)[0] >= 8
    return native


@torch.compiler.assume_constant_result
def _cuda_table(index):
    # The lookup table as a graph constant: built once at trace time, never inside the compiled graph.
    return _table(torch.device("cuda", index))


def _compiling():
    try:
        return torch.compiler.is_compiling()
    except Exception:
        return False


def _traced_ok(packed, ggml_type, dtype):
    """Whether this compiled graph launches the dequantize kernel itself."""
    if not (_TRACED and _HAS_TRITON and packed.is_cuda and ggml_type not in _PASSTHROUGH and _compiling()):
        return False
    if dtype not in (torch.float16, torch.bfloat16, torch.float32) or not _env_on("UNSLOTH_GGUF_TRITON"):
        return False
    return dtype != torch.bfloat16 or _native_bf16(packed.device.index or 0)


def _dequant_traced(packed, ggml_type, shape, dtype):
    qk, bs = GGML_BLOCK[ggml_type]
    K = shape[-1]
    row_bytes = ggml_row_bytes(ggml_type, K)
    rows = packed.numel() // row_bytes
    out = torch.empty(shape, dtype = dtype, device = packed.device)
    NB = max(1, 256 // qk)
    BLOCK_R = 16
    grid = (-(-rows // BLOCK_R), -(-(K // qk) // NB))
    _tk.dequantize_kernel[grid](
        packed, out, _cuda_table(packed.device.index or 0), rows, K, row_bytes,
        TYPE = ggml_type, QK = qk, BS = bs, BLOCK_R = BLOCK_R, NB = NB, SPLIT = True,
        num_warps = 4, enable_fp_fusion = False,
    )
    return out


def _dequantize_impl(packed, ggml_type, shape, dtype):
    if ggml_type in _PASSTHROUGH:
        out = dequantize_reference(packed, ggml_type, shape, dtype)
        # F32 -> float32 is a view of the input bytes; a custom op must return a fresh tensor
        return out.clone() if out.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr() else out
    if _triton_ok(packed):
        try:
            return _dequant_triton(packed.contiguous(), ggml_type, shape, dtype)
        except Exception as err:
            if not _launch_ok(err):
                raise
            _warn_fallback("dequantize", err)
    return dequantize_reference(packed, ggml_type, shape, dtype)


@torch.library.custom_op("unsloth_zoo::gguf_dequantize", mutates_args = ())
def _dequantize_op(packed: torch.Tensor, ggml_type: int, shape: List[int], dtype: torch.dtype) -> torch.Tensor:
    return _dequantize_impl(packed, ggml_type, tuple(shape), dtype)


@_dequantize_op.register_fake
def _dequantize_fake(packed, ggml_type, shape, dtype):
    return packed.new_empty(tuple(shape), dtype = dtype)


def dequantize_gguf(packed: torch.Tensor, ggml_type, shape, dtype = torch.bfloat16) -> torch.Tensor:
    """Dense ``shape`` tensor of ``dtype`` from packed GGUF bytes (``prod(shape[:-1])`` rows of blocks)."""
    ggml_type = ggml_type_id(ggml_type)
    shape = [int(s) for s in shape]
    _check(packed, ggml_type, shape)
    if _traced_ok(packed, ggml_type, dtype):
        return _dequant_traced(packed.contiguous(), ggml_type, shape, dtype)
    return _dequantize_op(packed, ggml_type, shape, dtype)


def _fused_ok(x, ggml_type):
    if not (_triton_ok(x) and _env_on("UNSLOTH_GGUF_FUSED")) or ggml_type in _PASSTHROUGH:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if not _dot_lowers(x.device.index or 0):
        return False
    if x.dtype == torch.bfloat16:
        # tl.dot needs native bf16 (sm80+); T4 runs fp16.
        return _native_bf16(x.device.index or 0)
    return True


# Largest BLOCK_M whose tile config fits a device's shared memory, per (device, type, direction), learnt from the first
# OutOfResources: T4 (64 KB) cannot hold the 128-row tile of 256-value formats, gfx1151 (64 KB LDS) not even 64 rows.
_MM_BLOCK_M_CAP = {}


def _out_of_resources(err):
    return type(err).__name__ == "OutOfResources"


# Grouped x @ W above 32 rows per expert, 256-value blocks: 64-row tiles with 4 warps on these cards, else the tiles below.
# RTX 3090 and 5060 Ti, 40 to 64 rows: IQ2_XXS 1.2 to 1.3 times as fast, IQ4_XS and Q4_K 1.4 to 1.6 times, the same output
# bit for bit. At 32 rows and fewer the smaller tiles below are often faster. Other cards are not measured.
_DX_FOUR_WARPS_ARCHS = frozenset(((8, 6), (12, 0)))


def _dx_four_warps(device, ggml_type, rows_per_expert):
    if rows_per_expert <= 32 or GGML_BLOCK[ggml_type][0] < 256 or is_rocm_torch():
        return False
    return tuple(torch.cuda.get_device_capability(device.index or 0)) in _DX_FOUR_WARPS_ARCHS


def _mm_launch(x2, packed, ggml_type, out, bias, counts, M, N, K, E, R, trans_b, grouped):
    rows_per_tile = M / E if grouped else M
    BLOCK_M = 16 if rows_per_tile <= 16 else (32 if rows_per_tile <= 32 else (64 if rows_per_tile <= 64 else 128))
    warps = None
    if grouped and not trans_b and _dx_four_warps(x2.device, ggml_type, rows_per_tile):
        BLOCK_M, warps = 64, 4
    key = (x2.device.index, ggml_type, trans_b)
    BLOCK_M = min(BLOCK_M, _MM_BLOCK_M_CAP.get(key, BLOCK_M))
    while True:
        try:
            return _mm_launch_tile(x2, packed, ggml_type, out, bias, counts, M, N, K, E, R, trans_b, grouped, BLOCK_M, warps)
        except Exception as err:
            if BLOCK_M <= 16 or not _out_of_resources(err):
                raise
            # A smaller tile is the same product: retry it now, and start there next time.
            BLOCK_M //= 2
            _MM_BLOCK_M_CAP[key] = BLOCK_M


def _mm_launch_tile(x2, packed, ggml_type, out, bias, counts, M, N, K, E, R, trans_b, grouped, BLOCK_M, num_warps = None):
    qk, bs = GGML_BLOCK[ggml_type]
    row_bytes = ggml_row_bytes(ggml_type, K if trans_b else N)
    # Two tile configs from an L4 sweep (17408 x 5120, M = 16 / 64 / 128); the value axis holds whole blocks.
    if BLOCK_M <= 32:
        packed_rows, values, warps, stages = 32, 256, 4, (3 if qk <= 64 else 2)
    elif qk <= 64:
        packed_rows, values, warps, stages = 128, 128, 8, 3
    else:
        packed_rows, values, warps, stages = 32, 256, 8, 2
    warps = num_warps or warps
    BLOCK_N, BLOCK_K = (packed_rows, values) if trans_b else (values, packed_rows)
    tiles_m = (-(-M // BLOCK_M) + min(E, M)) if grouped else -(-M // BLOCK_M)
    grid = (tiles_m, -(-N // BLOCK_N))
    host_sched = grouped and _OLD_TRITON
    sched = None
    if host_sched:
        sched = torch.stack((torch.cumsum((counts + BLOCK_M - 1) // BLOCK_M, 0), torch.cumsum(counts, 0))).to(torch.int32)
    _tk.mm_kernel[grid](
        x2, packed, out, x2 if bias is None else bias, x2 if counts is None else counts,
        x2 if sched is None else sched, _table(x2.device),
        M, N, K, E, R, row_bytes, x2.stride(0), out.stride(0),
        TYPE = ggml_type, QK = qk, BS = bs, TRANS_B = trans_b, GROUPED = grouped,
        E_POW2 = 1 << max(E - 1, 0).bit_length(), HAS_BIAS = _bias_kind(bias), HOST_SCHED = host_sched,
        BLOCK_M = BLOCK_M, BLOCK_N = BLOCK_N, BLOCK_K = BLOCK_K, SPLIT = ggml_type in _SPLIT_MM,
        num_warps = warps, num_stages = stages, enable_fp_fusion = True,
    )
    return out


def _split_gemv_miscompiled():
    # Triton < 3.7 miscompiles the split one-row GEMV on CUDA too (T4: wrong Q4_0 / Q8_0 / Q2_K rows, garbage decode).
    try:
        major, minor = (int(v) for v in triton.__version__.split(".")[:2])
    except Exception:
        return False
    return (major, minor) < (3, 7)


_SPLIT_GEMV_MISCOMPILED = _HAS_TRITON and _split_gemv_miscompiled()
# The only formats wrong split on Triton < 3.7 (T4, L4); flat slows the rest (L4 one-row GEMV: Q4_K 1.41x).
_SPLIT_GEMV_MISCOMPILED_TYPES = frozenset((T.Q4_0, T.Q4_1, T.Q8_0, T.Q2_K, T.Q3_K, T.TQ2_0))


def _gemv_split(ggml_type, one_row = False):
    if ggml_type in _NO_SPLIT_GEMV:
        return False
    from unsloth_zoo.rocm_build import is_rocm_torch
    if is_rocm_torch(torch):
        return False
    # The multi-row GEMV is the reverse on Triton 3.6: right split, wrong flat.
    return not (one_row and _SPLIT_GEMV_MISCOMPILED and ggml_type in _SPLIT_GEMV_MISCOMPILED_TYPES)


def _gemv_launch(x1, packed, ggml_type, out, bias, N, K):
    qk, bs = GGML_BLOCK[ggml_type]
    # 4 rows x 512 values per step: best or near-best for every format on A100 and L4 (interleaved sweep)
    BLOCK_N, NB = 4, max(1, 512 // qk)
    grid = (-(-N // BLOCK_N),)
    _tk.gemv_kernel[grid](
        x1, packed, out, x1 if bias is None else bias, _table(x1.device), N, K, ggml_row_bytes(ggml_type, K),
        TYPE = ggml_type, QK = qk, BS = bs, HAS_BIAS = bias is not None,
        BLOCK_N = BLOCK_N, NB = NB, SPLIT = _gemv_split(ggml_type, one_row = True), num_warps = 4,
        enable_fp_fusion = True,
    )
    return out


_GEMV_ROWS_CFG = {4: (4, 4, 512, 4), 8: (8, 4, 256, 4)}


def _gemv_rows_launch(x2, packed, ggml_type, out, bias, M, N, K):
    qk, bs = GGML_BLOCK[ggml_type]
    ROWS, BLOCK_N, values, warps = _GEMV_ROWS_CFG[4 if M <= 4 else 8]
    values = values if qk >= 256 else min(values, 256)
    grid = (-(-N // BLOCK_N), -(-M // ROWS))
    _tk.gemv_rows_kernel[grid](
        x2, packed, out, x2 if bias is None else bias, _table(x2.device), M, N, K, ggml_row_bytes(ggml_type, K),
        x2.stride(0), out.stride(0),
        TYPE = ggml_type, QK = qk, BS = bs, HAS_BIAS = _bias_kind(bias),
        ROWS = ROWS, BLOCK_N = BLOCK_N, NB = max(1, values // qk), SPLIT = _gemv_split(ggml_type), num_warps = warps,
        enable_fp_fusion = True,
    )
    return out


def _bias_kind(bias):
    """HAS_BIAS of the multi-row kernels: one value per output column (N,), or one per value of the output (M, N)."""
    return 0 if bias is None else bias.dim()


def _bias_like(bias, x):
    return bias if bias is None or bias.dtype == x.dtype else bias.to(x.dtype)


def _autocast_input(t):
    """Under autocast the ops compute in the autocast dtype, as F.linear does: x goes in already cast, so every route
    (the fused kernels write x's dtype, dequantize + matmul runs autocast off) and the fake impl agree on it."""
    device_type = t.device.type
    try:
        # Autocast-eligible dtypes only: float64 (and other dtypes) stay as given, as autocast leaves them.
        if t.dtype in (torch.float16, torch.bfloat16, torch.float32) and torch.is_autocast_enabled(device_type):
            dtype = torch.get_autocast_dtype(device_type)
            if dtype != t.dtype:
                return t.to(dtype)
    except Exception:
        pass
    return t


def _autocast_off(t):
    try:
        return torch.autocast(device_type = t.device.type, enabled = False)
    except Exception:
        import contextlib
        return contextlib.nullcontext()


# Unsloth's kernel for a few rows in one launch, set by unsloth: (rows it takes for (device index, ggml type, N, K),
# the product or None for (x [M, K], packed, ggml type, N, bias)).
ONE_LAUNCH = [None]


@torch.compiler.assume_constant_result
def _one_launch_rows(index, ggml_type, N, K):
    kernel = ONE_LAUNCH[0]
    return 0 if kernel is None else kernel[0](index, ggml_type, N, K)


def _linear_impl(x, packed, ggml_type, shape, bias, trans_b):
    """trans_b: y = x @ W^T (+ bias), W = (N, K). Else: y = x @ W."""
    N, K = shape
    if trans_b and ONE_LAUNCH[0] is not None and x.is_cuda and x.dtype != torch.float32 and x.numel():
        if x.numel() <= K * _one_launch_rows(x.device.index or 0, ggml_type, N, K):
            y = ONE_LAUNCH[0][1](x.reshape(-1, K), packed, ggml_type, N, _bias_like(bias, x))
            if y is not None:
                return y.reshape(*x.shape[:-1], N)
    inner, outer = (K, N) if trans_b else (N, K)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, inner)
    M = x2.shape[0]
    gemv = M == 1 and trans_b
    # float32 activations take the one-row GEMV or dequantize + matmul only: tl.dot rounds them to tf32, and the
    # multi-row GEMV returned wrong rows for them on T4 with Triton 3.6.
    # Kernels add one bias element per output column or per output value (LoRA's part of the output, so that the sum is
    # rounded once); a scalar or per-row bias broadcasts through F.linear.
    # A (1, ..., N) bias no wider than x is that same column vector: F.linear's output shape does not change.
    if (
        bias is not None and 1 < bias.dim() <= x.dim()
        and bias.shape[-1] == outer and bias.numel() == outer
    ):
        bias = bias.reshape(outer)
    per_value = bias is not None and trans_b and M > 1 and bias.shape == (*lead, outer)
    if per_value:
        bias = bias.reshape(M, outer)
    fits = bias is None or per_value or (bias.dim() == 1 and bias.numel() == outer)
    fused = M > 0 and fits and _fused_ok(x, ggml_type)
    half = x.dtype != torch.float32
    if fused and not gemv:
        fused = half and M <= (_linear_fused_rows(x, ggml_type, shape) if trans_b else _fused_max_rows(x.device, ggml_type))
    rows = fused and not gemv and trans_b and M <= _gemv_rows_max(x.device)
    if fused:
        try:
            x2 = x2.contiguous()
            # The kernels read the bias at unit stride: a strided view (bias[::2]) would add the wrong elements.
            # Cast to x's dtype as F.linear on the dequantize + matmul route does, so the routes agree.
            if bias is not None:
                bias = _bias_like(bias, x).contiguous()
            out = torch.empty((M, outer), dtype = x.dtype, device = x.device)
            with torch.cuda.device(x.device):
                if gemv:
                    _gemv_launch(x2, packed, ggml_type, out, bias, N, K)
                elif rows:
                    _gemv_rows_launch(x2, packed, ggml_type, out, bias, M, N, K)
                else:
                    _mm_launch(x2, packed, ggml_type, out, bias, None, M, outer, inner, 1, N, trans_b, False)
            return out.reshape(*lead, outer)
        except Exception as err:
            if not _launch_ok(err):
                raise
            _warn_fallback("fused GEMM", err)
    w = _dequantize_impl(packed, ggml_type, (N, K), x.dtype)
    if per_value:
        y = torch.nn.functional.linear(x2, w, _bias_like(bias, x)).reshape(*lead, outer)
    elif trans_b:
        y = torch.nn.functional.linear(x, w, _bias_like(bias, x))
    else:
        y = x @ w
    return y


def _traced_linear_ok(x, packed, ggml_type, shape, bias, trans_b):
    """Whether a compiled graph runs this linear as the traced dequantize + an aten matmul.

    - Only without autograd through it: a differentiable call keeps the custom op, whose backward saves just the
      packed bytes and decodes again (an aten matmul would keep the 16-bit weight alive until backward).
    - A single row keeps the fused GEMV (decode). Sizes 0 and 1 are static under torch.compile, so this adds no guard.
    - Up to _linear_fused_rows rows (batched decode) keep the custom op: this route decodes the whole weight per token."""
    if not _traced_ok(packed, ggml_type, x.dtype):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)):
        return False
    if not trans_b or not _fused_ok(x, ggml_type):
        return True
    M = 1
    for d in x.shape[:-1]:
        M = M * d
    if M == 1:
        return False
    one_launch = _one_launch_rows(x.device.index or 0, ggml_type, int(shape[0]), int(shape[1]))
    if one_launch and x.dtype != torch.float32:
        return not M <= max(one_launch, _linear_fused_rows(x, ggml_type, shape, compiled = True))
    return not M <= _linear_fused_rows(x, ggml_type, shape, compiled = True)


@torch.library.custom_op("unsloth_zoo::gguf_linear", mutates_args = ())
def _linear_op(x: torch.Tensor, packed: torch.Tensor, ggml_type: int, shape: List[int], bias: Optional[torch.Tensor]) -> torch.Tensor:
    with _autocast_off(x):
        return _linear_impl(x, packed, ggml_type, tuple(shape), bias, True)


@_linear_op.register_fake
def _linear_fake(x, packed, ggml_type, shape, bias):
    return x.new_empty((*x.shape[:-1], shape[0]))


@torch.library.custom_op("unsloth_zoo::gguf_linear_backward_input", mutates_args = ())
def _linear_bwd_op(grad_out: torch.Tensor, packed: torch.Tensor, ggml_type: int, shape: List[int]) -> torch.Tensor:
    with _autocast_off(grad_out):
        return _linear_impl(grad_out, packed, ggml_type, tuple(shape), None, False)


@_linear_bwd_op.register_fake
def _linear_bwd_fake(grad_out, packed, ggml_type, shape):
    return grad_out.new_empty((*grad_out.shape[:-1], shape[1]))


def _linear_setup(ctx, inputs, output):
    x, packed, ggml_type, shape, bias = inputs
    ctx.save_for_backward(packed)
    ctx.ggml_type = ggml_type
    ctx.shape = list(shape)
    ctx.bias_grad = bias is not None and bias.requires_grad
    ctx.bias_shape = bias.shape if ctx.bias_grad else None


def _linear_backward(ctx, grad):
    (packed,) = ctx.saved_tensors
    grad_x = None
    if ctx.needs_input_grad[0]:
        grad_x = _linear_bwd_op(grad.contiguous(), packed, ctx.ggml_type, ctx.shape)
    grad_b = None
    if ctx.bias_grad:
        # A (K,) input with a (1, N) bias gives a (N,) output: restore the dims the broadcast dropped first.
        grad_b = grad.reshape((1,) * max(0, len(ctx.bias_shape) - grad.dim()) + tuple(grad.shape))
        grad_b = grad_b.sum_to_size(ctx.bias_shape)
    return grad_x, None, None, None, grad_b


torch.library.register_autograd("unsloth_zoo::gguf_linear", _linear_backward, setup_context = _linear_setup)


# gguf_linear's kernels take a bias as large as the output: base + LoRA with one rounding, at no extra launch.
FUSED_BIAS_PER_VALUE = True


def gguf_linear(x: torch.Tensor, packed: torch.Tensor, ggml_type, shape, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``x @ W^T + bias`` with ``W`` the packed GGUF weight of logical ``shape = (out_features, in_features)``.
    Differentiable in ``x`` (and ``bias``); the packed base is frozen."""
    ggml_type = ggml_type_id(ggml_type)
    shape = [int(s) for s in shape]
    if len(shape) != 2:
        raise ValueError(f"Unsloth: gguf_linear needs a 2-D weight shape, got {shape}")
    _check(packed, ggml_type, shape, ("x", x), ("bias", bias))
    if x.shape[-1] != shape[1]:
        raise ValueError(f"Unsloth: x has {x.shape[-1]} features, the GGUF weight expects {shape[1]}")
    # The kernels address blocks as contiguous rows of row_bytes: a strided view would be read as other bytes.
    packed = packed.contiguous()
    x = _autocast_input(x)
    if _traced_linear_ok(x, packed, ggml_type, shape, bias, True):
        w = _dequant_traced(packed, ggml_type, shape, x.dtype)
        return torch.nn.functional.linear(x, w, _bias_like(bias, x))
    return _linear_op(x, packed, ggml_type, shape, bias)


def gguf_linear_backward_input(grad_out: torch.Tensor, packed: torch.Tensor, ggml_type, shape) -> torch.Tensor:
    """``grad_out @ W`` (the input gradient of ``gguf_linear``)."""
    ggml_type = ggml_type_id(ggml_type)
    shape = [int(s) for s in shape]
    _check(packed, ggml_type, shape, ("grad_out", grad_out))
    if grad_out.shape[-1] != shape[0]:
        raise ValueError(f"Unsloth: grad_out has {grad_out.shape[-1]} features, the GGUF weight has {shape[0]} rows")
    packed = packed.contiguous()
    grad_out = _autocast_input(grad_out)
    if _traced_linear_ok(grad_out, packed, ggml_type, shape, None, False):
        return grad_out @ _dequant_traced(packed, ggml_type, shape, grad_out.dtype)
    return _linear_bwd_op(grad_out, packed, ggml_type, shape)


def _no_host_sync(device):
    """Whether this call runs inside a CUDA graph capture, or a decode step Unsloth plans to capture (its eager
    warm-up must take the capture's kernels so the first replay validates bitwise)."""
    try:
        from unsloth_zoo.decode_graph_state import in_graph_decode_step
        if in_graph_decode_step():
            return True
    except Exception:
        pass
    if device.type != "cuda" or not torch.cuda.is_initialized():
        return False
    try:
        if torch.cuda.is_current_stream_capturing():
            return True
        if device.index is not None and device.index != torch.cuda.current_device():
            # The query only sees the current device; a split-device model may capture on another GPU.
            with torch.cuda.device(device):
                return torch.cuda.is_current_stream_capturing()
    except Exception:
        pass
    return False


def _grouped_gemv_ok(x, ggml_type, M, E, trans_b):
    """Decode: at most one row per two experts (as the MXFP4 grouped GEMV) runs one program per routed row instead of
    the host-synced dequantize fallback (or, captured, the FMA tile kernel): T4 Qwen3-30B-A3B expert shapes 2-5x eager,
    15-35x captured. Below sm80 only: on L4 the tile kernel is already bandwidth bound at one row per expert and the
    GEMV was 0.5-1.7x. UNSLOTH_GGUF_GROUPED_GEMV=0 disables it, =1 takes it on every CUDA / ROCm device."""
    if not (trans_b and 2 * M <= E):
        return False
    mode = os.environ.get("UNSLOTH_GGUF_GROUPED_GEMV", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if not _fused_ok(x, ggml_type):
        return False
    return mode in ("1", "true", "yes", "on") or _fma_dot(x.device)


def _gemv_grouped_launch(x2, packed, ggml_type, out, counts, M, N, K, E):
    qk, bs = GGML_BLOCK[ggml_type]
    # The one-row GEMV's tile (4 rows x 512 values per step), so each row is that kernel's product.
    BLOCK_N, NB = 4, max(1, 512 // qk)
    # Triton < 3.3 (and gfx1151 Triton 3.2) scan a replicated layout wrongly: row ends from torch, still on device.
    sched = torch.cumsum(counts, 0).to(torch.int32) if (_OLD_TRITON or is_rocm_torch()) else None
    _tk.gemv_grouped_kernel[(M, -(-N // BLOCK_N))](
        x2, packed, out, counts, counts if sched is None else sched, _table(x2.device),
        M, N, K, E, ggml_row_bytes(ggml_type, K), x2.stride(0), out.stride(0),
        TYPE = ggml_type, QK = qk, BS = bs, E_POW2 = 1 << max(E - 1, 0).bit_length(), HOST_SCHED = sched is not None,
        BLOCK_N = BLOCK_N, NB = NB, SPLIT = _gemv_split(ggml_type, one_row = True), num_warps = 4,
        enable_fp_fusion = True,
    )
    return out


def _grouped_impl(x, packed, ggml_type, shape, counts, trans_b):
    E, N, K = shape
    inner, outer = (K, N) if trans_b else (N, K)
    M = x.shape[0]
    out = torch.empty((M, outer), dtype = x.dtype, device = x.device)
    if M == 0:
        return out
    if _grouped_gemv_ok(x, ggml_type, M, E, trans_b):
        try:
            with torch.cuda.device(x.device):
                return _gemv_grouped_launch(x.contiguous(), packed, ggml_type, out, counts.to(torch.int32).contiguous(),
                                            M, N, K, E)
        except Exception as err:
            if not _launch_ok(err):
                raise
            _warn_fallback("grouped GEMV", err)
    # FMA tile kernel only under CUDA graph capture (no host counts): the fallback would decode every expert.
    fused = _fused_ok(x, ggml_type) and x.dtype != torch.float32
    if fused and _fma_dot(x.device):
        fused = _no_host_sync(x.device)
    elif fused and not _no_host_sync(x.device):
        cap = _grouped_row_cap(x.device, ggml_type)
        device_cap = _device_chunk_row_cap(x.device, ggml_type, trans_b)
        if device_cap is not None and min(cap, device_cap) * E < M <= max(cap, device_cap) * E and _device_chunks_ok(x):
            cap = device_cap
        fused = M <= cap * E
    if fused:
        try:
            with torch.cuda.device(x.device):
                return _mm_launch(x.contiguous(), packed, ggml_type, out, None, counts.to(torch.int32).contiguous(),
                                  M, outer, inner, E, N, trans_b, True)
        except Exception as err:
            if not _launch_ok(err):
                raise
            _warn_fallback("grouped GEMM", err)
    per = max(1, _GROUPED_CHUNK_ELEMS // max(N * K, 1))
    packed_in = packed
    packed = packed.reshape(E, N, -1)
    # A capture keeps its own branch below (the Triton grouped GEMM self-checks on first use, which a capture forbids).
    if not _no_host_sync(x.device) and _device_chunks_ok(x):
        try:
            with torch.cuda.device(x.device):
                return _grouped_device_chunks(x, packed, ggml_type, (E, N, K), counts, trans_b, out, per)
        except Exception as err:
            if not _launch_ok(err):
                raise
            _DEVICE_CHUNKS_FAILED.add(_device_index(x.device))
            _warn_fallback("grouped GEMM over device-side chunks", err)
        # Retry after the handler frees the failed window's decode; `del out` first so recovery peaks at one output, not two.
        del out
        return _grouped_impl(x, packed_in, ggml_type, shape, counts, trans_b)
    if _no_host_sync(x.device):
        # Inside a CUDA graph capture (or a decode step planned for one) the expert bounds stay on the device.
        ends = torch.cumsum(counts.to(torch.int64), 0)
        row = torch.arange(M, device = x.device)[:, None]
        for e0 in range(0, E, per):
            e1 = min(E, e0 + per)
            w = _dequantize_impl(packed[e0:e1], ggml_type, (e1 - e0, N, K), x.dtype)
            for e in range(e0, e1):
                we = w[e - e0]
                keep = (row >= ends[e] - counts[e]) & (row < ends[e])
                out = torch.where(keep, x @ (we.t() if trans_b else we), out)
            # Free before the next decode allocates, else two chunks are alive at once.
            del w, we
        return out
    ends = torch.cumsum(counts.to(torch.int64), 0).tolist()
    spans = [(e, ends[e - 1] if e else 0, end) for e, end in enumerate(ends) if end > (ends[e - 1] if e else 0)]
    for c in range(0, len(spans), per):
        chunk = spans[c:c + per]
        e0, e1 = chunk[0][0], chunk[-1][0] + 1
        if e1 - e0 == len(chunk):
            blocks = packed[e0:e1]
        else:
            blocks = packed.index_select(0, _expert_index([e for e, _, _ in chunk], packed.device))
        w = _dequantize_impl(blocks, ggml_type, (len(chunk), N, K), x.dtype)
        if not _chunk_grouped_mm(x, w, chunk, trans_b, out) and not _chunk_expert_mm(x, w, chunk, trans_b, out):
            for i, (_, start, end) in enumerate(chunk):
                we = w[i]
                out[start:end] = x[start:end] @ (we.t() if trans_b else we)
            del we
        # Free before the next decode allocates, else two chunks are alive at once.
        del w, blocks
    return out


_GROUPED_TORCH_MM_FAILED = set()
# Above the fused row cap: decode fixed expert chunks, one Triton grouped GEMM per chunk window, rows found on the device
# (no counts.tolist(), no per-chunk upload, no torch._grouped_mm, which is a syncing per-expert mm loop on sm_120).
# UNSLOTH_GGUF_GROUPED_DEVICE: auto = sm80 / sm86 / sm89 / sm_12x, 1 = any sm80+ device whose Triton grouped GEMM self-checks,
# 0 = the host-counts loop. sm87 unmeasured; sm90 / sm100 keep torch's native grouped GEMM, ROCm the fused kernel.
_DEVICE_CHUNK_ARCHS = frozenset(((8, 0), (8, 6), (8, 9)))
_DEVICE_CHUNKS_FAILED = set()
_DEVICE_CHUNKS_DEFAULT = {}
GROUPED_DEVICE_CHUNK_STATS = {"calls": 0, "chunks": 0}
# Fused row caps while the device path takes the calls above them (crossover of fused vs device time per call; the fused
# kernel is relatively faster on x @ W). {trans_b: (other 256-value blocks, Q6_K, smaller blocks, 256-value i-quants)}.
# sm120 x @ W 256-value blocks stays at 224 (batch-4 loss parity was measured there). No entry = the caps above.
_GROUPED_CAP_DEVICE = {
    (8, 0): {True: (40, 8, 48, 16), False: (80, 24, 48, 40)},
    (8, 6): {True: (72, 24, 64, 48), False: (160, 48, 64, 144)},
    (8, 9): {True: (96, 64, 128, 80), False: (320, 160, 112, 256)},
    (12, 0): {True: (96, 64, 96, 64), False: (224, 96, 96, 224)},
}
# x @ W^T of IQ2_XXS: from 33 rows on, where the tiles grow to 64 rows, decoding first is faster. At 40 rows 1.1 to 1.3 times
# on an RTX 3090 and 1.0 to 1.3 times on an RTX 5060 Ti, at 48 rows 1.3 to 1.4 times on both.
_GROUPED_CAP_DEVICE_IQ2_XXS = {(8, 6): 32, (12, 0): 32}
_I_QUANTS_256 = frozenset((T.IQ1_S, T.IQ1_M, T.IQ2_XXS, T.IQ2_XS, T.IQ2_S, T.IQ3_XXS, T.IQ3_S, T.IQ4_XS))
_DEVICE_CHUNK_ROW_CAPS = {}


def _device_chunk_row_cap(device, ggml_type, trans_b):
    if _GROUPED_MAX_ROWS_ENV or is_rocm_torch():
        return None
    key = (device.index or 0, ggml_type, bool(trans_b))
    if key not in _DEVICE_CHUNK_ROW_CAPS:
        arch = tuple(torch.cuda.get_device_capability(key[0]))
        caps = _GROUPED_CAP_DEVICE.get(arch)
        if caps is not None:
            caps = caps[key[2]]
            caps = (caps[1] if ggml_type == T.Q6_K else caps[3] if ggml_type in _I_QUANTS_256 else
                    caps[0] if GGML_BLOCK[ggml_type][0] >= 256 else caps[2])
            if ggml_type == T.IQ2_XXS and key[2]:
                caps = _GROUPED_CAP_DEVICE_IQ2_XXS.get(arch, caps)
        _DEVICE_CHUNK_ROW_CAPS[key] = caps
    return _DEVICE_CHUNK_ROW_CAPS[key]


def _device_index(device):
    if device.index is not None or device.type != "cuda":
        return device.index
    return torch.cuda.current_device()


def _device_chunks_ok(x):
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or is_rocm_torch():
        return False
    mode = os.environ.get("UNSLOTH_GGUF_GROUPED_DEVICE", "auto").strip().lower()
    if mode in ("0", "false", "no", "off") or not _env_on("UNSLOTH_GGUF_TRITON"):
        return False
    index = _device_index(x.device)
    # _dot_lowers: Triton < 3.3 aborts the process lowering tl.dot on sm_100 / sm_120, as for the fused kernel.
    if index in _DEVICE_CHUNKS_FAILED or not _tensor_core_dot(index) or not _dot_lowers(index):
        return False
    if mode not in ("1", "true", "yes", "on"):
        on = _DEVICE_CHUNKS_DEFAULT.get(index)
        if on is None:
            cap = tuple(torch.cuda.get_device_capability(index))
            on = _DEVICE_CHUNKS_DEFAULT[index] = cap[0] == 12 or cap in _DEVICE_CHUNK_ARCHS
        if not on:
            return False
    try:
        from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    except Exception:
        return False
    return mg.triton_grouped_available(x.device)


def _grouped_device_chunks(x, packed, ggml_type, shape, counts, trans_b, out, per):
    """Chunked fallback without host reads: experts [e0, e1) decode together and one Triton grouped GEMM writes their
    rows, found on the device from ``counts`` (every other row is left alone). Experts without rows are not decoded."""
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    E, N, K = shape
    inner, outer = (K, N) if trans_b else (N, K)
    M = x.shape[0]
    x = x.contiguous()
    counts = counts.to(torch.int32).contiguous()
    # Tiles for the whole call's rows per expert, so every window launches the same kernel.
    config = mg.generic_gemm_config(M, E, outer, inner, x.device, x.dtype)
    for e0 in range(0, E, per):
        e1 = min(E, e0 + per)
        w = _dequant_window(packed[e0:e1], ggml_type, (e1 - e0, N, K), x.dtype, counts, e0)
        # w[e] is (N, K): read transposed for x @ W^T, as is for x @ W.
        mg.grouped_gemm(x, w, counts, x.dtype, b_trans = trans_b, e_lo = e0, e_hi = e1, num_experts = E, out = out,
                        config = config, backend = "triton")
        GROUPED_DEVICE_CHUNK_STATS["chunks"] += 1
        # Free before the next decode allocates, else two chunks are alive at once.
        del w
    GROUPED_DEVICE_CHUNK_STATS["calls"] += 1
    return out


def _dequant_window(packed, ggml_type, shape, dtype, counts, e0, out = None):
    """Decoded experts [e0, e0 + shape[0]) for the device-side chunks. Experts with no rows in ``counts`` are skipped on
    the device (their slices stay uninitialised: the grouped GEMM never reads them), so a skewed call decodes only
    its active experts, as the host-counts loop does, without reading the counts on the host."""
    if ggml_type in _PASSTHROUGH or not _triton_ok(packed):
        return _dequantize_impl(packed, ggml_type, shape, dtype)
    packed = packed.contiguous()
    qk, bs = GGML_BLOCK[ggml_type]
    n_exp, N, K = shape
    if out is None:
        out = torch.empty(shape, dtype = dtype, device = packed.device)
    if out.numel() == 0:
        return out
    NB = max(1, 256 // qk)
    BLOCK_R = 16
    rows = n_exp * N
    grid = (-(-rows // BLOCK_R), -(-(K // qk) // NB))
    with torch.cuda.device(packed.device):
        _tk.dequantize_experts_kernel[grid](
            packed, out, _table(packed.device), counts, rows, K, ggml_row_bytes(ggml_type, K), N, e0,
            TYPE = ggml_type, QK = qk, BS = bs, BLOCK_R = BLOCK_R, NB = NB, SPLIT = True,
            num_warps = 4, enable_fp_fusion = False,
        )
    return out


def _expert_index(experts, device):
    """Pinned, non-blocking upload (no per-chunk stream sync); the caching host allocator holds the block until the copy runs."""
    if device.type == "cuda" and _env_on("UNSLOTH_GGUF_GROUPED_ASYNC_INDEX"):
        return torch.tensor(experts, dtype = torch.int64, pin_memory = True).to(device, non_blocking = True)
    return torch.tensor(experts, dtype = torch.int64, device = device)


def _grouped_mm_out_on(device):
    mode = os.environ.get("UNSLOTH_GGUF_GROUPED_MM_OUT", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "on"):
        return True
    return device.type == "cuda" and not _tensor_core_dot(device.index if device.index is not None else torch.cuda.current_device())


def _chunk_expert_mm(x, w, chunk, trans_b, out):
    """Write each expert's product into its rows of ``out`` (mm out=), bit-identical to the indexed loop. Returns False to decline
    (autograd-tracked inputs: out= is not differentiable). On by default only on CUDA below sm80 (1.1-2.0x on T4, a tie on L4)."""
    if not _grouped_mm_out_on(x.device):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
        return False
    s0, s1 = chunk[0][1], chunk[-1][2]
    sizes = [end - start for _, start, end in chunk]
    weights = (w.transpose(-2, -1) if trans_b else w).unbind(0)
    for xe, we, oe in zip(x[s0:s1].split(sizes), weights, out[s0:s1].split(sizes)):
        torch.mm(xe, we, out = oe)
    return True


def _chunk_grouped_mm(x, w, chunk, trans_b, out):
    """One grouped GEMM over a decoded chunk; False tells the caller to loop over experts instead."""
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or not _env_on("UNSLOTH_GGUF_GROUPED_TORCH_MM"):
        return False
    if not _native_grouped_gemm(x.device.index or 0):
        return False
    if x.device.index in _GROUPED_TORCH_MM_FAILED:
        return False
    try:
        from unsloth_zoo.temporary_patches.moe_utils import _grouped_mm_with_backward_fix
    except Exception:
        _GROUPED_TORCH_MM_FAILED.add(x.device.index)
        return False
    s0, s1 = chunk[0][1], chunk[-1][2]
    offsets = torch.tensor([end - s0 for _, _, end in chunk], dtype = torch.int32, device = x.device)
    # weight[e] is (in, out): the decoded (N, K) rows read transposed for x @ W^T, as they are for x @ W.
    weight = w.transpose(-2, -1) if trans_b else w
    try:
        out[s0:s1] = _grouped_mm_with_backward_fix(x[s0:s1], weight, offsets)
    except Exception as err:
        if not _launch_ok(err):
            raise
        _GROUPED_TORCH_MM_FAILED.add(x.device.index)
        _warn_fallback("grouped GEMM over a decoded chunk", err)
        return False
    return True


@torch.library.custom_op("unsloth_zoo::gguf_grouped_mm", mutates_args = ())
def _grouped_op(x: torch.Tensor, packed: torch.Tensor, ggml_type: int, shape: List[int], counts: torch.Tensor, transpose_b: bool) -> torch.Tensor:
    with _autocast_off(x):
        return _grouped_impl(x, packed, ggml_type, tuple(shape), counts, transpose_b)


@_grouped_op.register_fake
def _grouped_fake(x, packed, ggml_type, shape, counts, transpose_b):
    return x.new_empty((x.shape[0], shape[1] if transpose_b else shape[2]))


def _grouped_setup(ctx, inputs, output):
    x, packed, ggml_type, shape, counts, transpose_b = inputs
    ctx.save_for_backward(packed, counts)
    ctx.ggml_type, ctx.shape, ctx.transpose_b = ggml_type, list(shape), transpose_b


def _grouped_backward(ctx, grad):
    packed, counts = ctx.saved_tensors
    grad_x = None
    if ctx.needs_input_grad[0]:
        grad_x = _grouped_op(grad.contiguous(), packed, ctx.ggml_type, ctx.shape, counts, not ctx.transpose_b)
    return grad_x, None, None, None, None, None


torch.library.register_autograd("unsloth_zoo::gguf_grouped_mm", _grouped_backward, setup_context = _grouped_setup)


def gguf_grouped_mm(x: torch.Tensor, packed: torch.Tensor, ggml_type, shape, counts: torch.Tensor, transpose_b: bool = True) -> torch.Tensor:
    """Grouped GEMM on a packed GGUF expert stack of logical ``shape = (E, N, K)`` (packed ``(E, N, row_bytes)``).
    Rows of ``x`` are sorted by expert, ``counts[e]`` rows each. ``transpose_b``: ``x (M, K) @ W[e]^T -> (M, N)``;
    else ``x (M, N) @ W[e] -> (M, K)``. Differentiable in ``x``."""
    ggml_type = ggml_type_id(ggml_type)
    shape = [int(s) for s in shape]
    if len(shape) != 3:
        raise ValueError(f"Unsloth: gguf_grouped_mm needs an (E, N, K) shape, got {shape}")
    _check(packed, ggml_type, shape, ("x", x), ("counts", counts))
    if x.dim() != 2 or x.shape[1] != (shape[2] if transpose_b else shape[1]):
        raise ValueError(f"Unsloth: x of shape {tuple(x.shape)} does not match the GGUF expert stack {shape}")
    if counts.dim() != 1 or counts.shape[0] != shape[0]:
        raise ValueError(f"Unsloth: counts must be ({shape[0]},), got {tuple(counts.shape)}")
    return _grouped_op(_autocast_input(x), packed.contiguous(), ggml_type, shape, counts, transpose_b)


def gguf_kernels_available(device = None) -> bool:
    """Whether the Triton GGUF kernels can run on ``device`` (else the torch reference is used)."""
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    device = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    return device.type == "cuda"
