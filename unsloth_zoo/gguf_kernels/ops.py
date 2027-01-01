# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Public GGUF kernel entry points: Triton kernels on CUDA / ROCm, torch reference elsewhere."""

import contextlib
import operator
import os
import sys
import threading
from typing import List, Optional

import torch

from unsloth_zoo.rocm_build import is_rocm_torch
from unsloth_zoo.rocm_expert_tiles import _card as _rocm_card, rocm_expert_tile, rocm_tiles_on

from .formats import GGML_BLOCK, GGML_TYPE_NAMES, GGMLType as T, TABLE_OFFSETS, ggml_packed_bytes, ggml_row_bytes, ggml_type_id, table_values
from .reference import dequantize_reference
from unsloth_zoo.out_of_memory import is_out_of_memory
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
# Formats whose tile GEMM indexes the 8-value group fields per group (4-D tile); the rest reshape.
_SPLIT_MM = frozenset((T.IQ2_XXS, T.IQ3_XXS, T.IQ4_XS, T.Q3_K, T.Q6_K))
_NO_SPLIT_GEMV = frozenset()
# Rows up to which the fused tile kernel beats dequantize + cuBLAS; HBM datacenter parts cross over earlier.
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


# Below sm80 tl.dot is CUDA-core FMA, slower than dequantize + cuBLAS: dense calls keep only the one-row GEMV.
_PRE_SM80_MAX_ROWS = 0
_TENSOR_CORE_DOT = {}
# Grouped-fallback chunk budget in values (128 MB in 16-bit).
_GROUPED_CHUNK_ELEMS = 1 << 26
# Rows per expert (M / E) above which grouped calls leave the fused tile kernel, which re-decodes per BLOCK_M.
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
    """Whether to run a grouped GEMM per decoded chunk; on sm86 / sm89 the per-expert cuBLAS loop was as fast."""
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


# Up to this many weight values, the fused custom op's Python launch costs more than it saves when compiled.
_COMPILED_DENSE_ELEMS = 1 << 24
_COMPILED_FUSED_MAX_ROWS = 64


def _linear_fused_rows(x, ggml_type, shape, compiled = False):
    """Must not depend on the row count: a dynamic graph then compiles once per side of the limit."""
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
    # Triton < 3.3 aborts the process (no exception) lowering tl.dot on sm_100 / sm_120.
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
    if is_out_of_memory(err):
        return False
    mod = type(err).__module__ or ""
    return not mod.startswith("torch._dynamo")


_WARNED = set()


def _warn_fallback(what, err):
    if what not in _WARNED:
        _WARNED.add(what)
        import warnings
        warnings.warn(f"Unsloth: GGUF Triton {what} failed ({type(err).__name__}: {err}); using the torch path.")


# Timed on T4, RTX 3090, 4060 Ti and 5060 Ti only; smaller weights got slower on the 4060 Ti.
_DENSE_Q4_K_MIN = 2**25
_DENSE_Q4_K_ARCHS = frozenset(((7, 5), (8, 6), (8, 9), (12, 0)))
_DENSE_Q4_K_CARDS = {}


@torch.compiler.assume_constant_result
def _dense_q4_k_card(index):
    ok = _DENSE_Q4_K_CARDS.get(index)
    if ok is None:
        arch = tuple(torch.cuda.get_device_capability(index))
        ok = arch in _DENSE_Q4_K_ARCHS and (arch != (12, 0) or "GeForce" in torch.cuda.get_device_name(index))
        _DENSE_Q4_K_CARDS[index] = ok
    return ok


def _dense_q4_k(ggml_type, dtype, values, index):
    if not _DENSE_Q4_K or ggml_type != T.Q4_K or dtype not in (torch.float16, torch.bfloat16) or values < _DENSE_Q4_K_MIN:
        return False
    return _dense_q4_k_card(index)


# Measured on a Radeon 8060S (gfx1151), RX 9060 XT (gfx1200) and R9700 (gfx1201): least values of a weight for (256-value blocks, smaller blocks),
# widest tile, row lengths that gained (multiples of), least values of experts (0: no gain).
_ROCM_DEQUANT_TILES = {"gfx1151": (2**20, 2**23, 2048, 1, 2**25), "gfx1200": (2**23, 2**23, 1024, 512, 2**26), "gfx1201": (2**24, 2**24, 1024, 512, 0)}
_ROCM_DEQUANT_CARDS = {}


@torch.compiler.assume_constant_result
def _rocm_dequant_card(index):
    if index not in _ROCM_DEQUANT_CARDS:
        tile = None
        if is_rocm_torch() and _env_on("UNSLOTH_GGUF_DEQUANT_TILES"):
            arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "").split(":")[0]
            tile = _ROCM_DEQUANT_TILES.get(arch)
        _ROCM_DEQUANT_CARDS[index] = tile
    return _ROCM_DEQUANT_CARDS[index]


def _dequant_tile(qk, K, values, index, experts = False):
    """(packed rows, ggml blocks per row) of one program."""
    card = _rocm_dequant_card(index)
    if card is None:
        gains = False
    elif experts:
        gains = 0 < card[4] <= values and K % 512 == 0
    else:
        gains = values >= card[0 if qk == 256 else 1] and K % card[3] == 0 and (qk == 256 or K >= 512)
    if not gains:
        return 16, max(1, 256 // qk)
    wide = min(card[2], max(256, 1 << (K - 1).bit_length()))
    return 2048 // wide, wide // qk


def _dequant_triton(packed, ggml_type, shape, dtype):
    qk, bs = GGML_BLOCK[ggml_type]
    K = shape[-1]
    rows = packed.numel() // ggml_row_bytes(ggml_type, K)
    # sm < 80 has no bf16 conversion instruction: decode to float32, round in torch.
    native = dtype != torch.bfloat16 or is_rocm_torch() or torch.cuda.get_device_capability(packed.device)[0] >= 8
    out = torch.empty(shape, dtype = dtype if native else torch.float32, device = packed.device)
    if out.numel() == 0:
        return out.to(dtype)
    BLOCK_R, NB = _dequant_tile(qk, K, rows * K, packed.device.index or 0)
    grid = (-(-rows // BLOCK_R), -(-(K // qk) // NB))
    args = (packed, out, _table(packed.device), rows, K, ggml_row_bytes(ggml_type, K))
    constexprs = dict(TYPE = ggml_type, QK = qk, BS = bs, BLOCK_R = BLOCK_R, NB = NB, SPLIT = True,
                      PAIR_Q4_K = _dense_q4_k(ggml_type, out.dtype, rows * K, packed.device.index or 0))
    if _GGUF_FAST_LAUNCH:
        # Skips JITFunction's per-call binding.
        index = packed.device.index if packed.device.index is not None else torch.cuda.current_device()
        _fast_launch(_tk.dequantize_kernel, grid, args, constexprs, index, (out,), num_warps = 4, enable_fp_fusion = False)
    else:
        with torch.cuda.device(packed.device):
            _tk.dequantize_kernel[grid](*args, **constexprs, num_warps = 4, enable_fp_fusion = False)
    return out if native else out.to(dtype)


# Before torch 2.14 Inductor drops enable_fp_fusion = False on user kernels: decodes may differ from eager.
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
    """Inductor's FX cache key omits a traced kernel's source: tag it so no cached graph launches an older decoder."""
    try:
        import hashlib
        config = torch.compiler.config
        if not hasattr(config, "cache_key_tag"):
            return
        with open(_tk.__file__, "rb") as f:
            tag = "unsloth_zoo_gguf:" + hashlib.sha256(f.read()).hexdigest()[:16]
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


class _GraphTables:
    """Device index -> decode table, as attributes that a compiled graph reads."""


_GRAPH_TABLES = _GraphTables()


@torch.compiler.assume_constant_result
def _build_graph_table(index):
    # At trace time, never inside the compiled graph.
    if not hasattr(_GRAPH_TABLES, f"cuda_{index}"):
        tab = _table(torch.device("cuda", index))
        # As torch._dynamo.mark_static and mark_static_address, which act on the graph while tracing.
        tab._dynamo_static_indices = {0}
        tab._dynamo_static_input_type = "unguarded"  # or CUDA graphs copy the table at every replay
        setattr(_GRAPH_TABLES, f"cuda_{index}", tab)


def _cuda_table(index):
    # torch 2.15+ puts the address of a constant tensor in the cache key: read as an attribute, a restart finds its graphs.
    _build_graph_table(index)
    return getattr(_GRAPH_TABLES, f"cuda_{index}")


def _compiling():
    try:
        return torch.compiler.is_compiling()
    except Exception:
        return False


def _traced_ok(packed, ggml_type, dtype):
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
    BLOCK_R, NB = _dequant_tile(qk, K, rows * K, packed.device.index or 0)
    grid = (-(-rows // BLOCK_R), -(-(K // qk) // NB))
    _tk.dequantize_kernel[grid](
        packed, out, _cuda_table(packed.device.index or 0), rows, K, row_bytes,
        TYPE = ggml_type, QK = qk, BS = bs, BLOCK_R = BLOCK_R, NB = NB, SPLIT = True,
        PAIR_Q4_K = _dense_q4_k(ggml_type, dtype, rows * K, packed.device.index or 0), num_warps = 4, enable_fp_fusion = False,
    )
    return out


# Doubled for 256-value blocks; on a T4 larger pieces were hardly faster and need more temporary memory.
_TORCH_UNPACK_VALUES = 1 << 21


def _unpack_in_pieces(decode, packed, ggml_type, shape, dtype):
    K, row_bytes = shape[-1], ggml_row_bytes(ggml_type, shape[-1])
    packed = packed.reshape(-1, row_bytes)
    values = _TORCH_UNPACK_VALUES * (2 if GGML_BLOCK[ggml_type][0] == 256 else 1)
    rows, step = packed.shape[0], max(1, values // K)
    if rows <= step:
        return decode(packed, ggml_type, shape, dtype)
    out = torch.empty((rows, K), dtype = dtype, device = packed.device)
    for start in range(0, rows, step):
        part = packed[start:start + step]
        out[start:start + step] = decode(part, ggml_type, (part.shape[0], K), dtype)
    return out.reshape(shape)


def _dequantize_without_triton(packed, ggml_type, shape, dtype):
    """Unsloth's decoders read whole fields of a block: the same bits as one value at a time, in less time and memory."""
    unsloth = sys.modules.get("unsloth.kernels.gguf_reference")
    if unsloth is not None and packed.numel():
        try:
            if unsloth.is_supported(ggml_type):
                return _unpack_in_pieces(unsloth.dequantize_gguf, packed, ggml_type, shape, dtype)
        except Exception as err:  # another Unsloth version: some refuse a weight of one block
            if not _launch_ok(err):
                raise
    return dequantize_reference(packed, ggml_type, shape, dtype)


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
    return _dequantize_without_triton(packed, ggml_type, shape, dtype)


@torch.library.custom_op("unsloth_zoo::gguf_dequantize", mutates_args = ())
def _dequantize_op(packed: torch.Tensor, ggml_type: int, shape: List[int], dtype: torch.dtype) -> torch.Tensor:
    return _dequantize_impl(packed, ggml_type, tuple(shape), dtype)


@_dequantize_op.register_fake
def _dequantize_fake(packed, ggml_type, shape, dtype):
    return packed.new_empty(tuple(shape), dtype = dtype)


def dequantize_gguf(packed: torch.Tensor, ggml_type, shape, dtype = torch.bfloat16) -> torch.Tensor:
    """Dense tensor of dtype from packed GGUF bytes (prod(shape[:-1]) rows of blocks)."""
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
        # tl.dot needs native bf16 (sm80+).
        return _native_bf16(x.device.index or 0)
    return True


# Largest BLOCK_M that fits shared memory per (device, type, direction), learnt from OutOfResources.
_MM_BLOCK_M_CAP = {}


def _out_of_resources(err):
    return type(err).__name__ == "OutOfResources"


# Cards where 64-row, 4-warp tiles win for grouped x @ W, 256-value blocks, above 32 rows per expert.
_DX_FOUR_WARPS_ARCHS = frozenset(((8, 6), (12, 0)))


def _dx_four_warps(device, ggml_type, rows_per_expert):
    if rows_per_expert <= 32 or GGML_BLOCK[ggml_type][0] < 256 or is_rocm_torch():
        return False
    return tuple(torch.cuda.get_device_capability(device.index or 0)) in _DX_FOUR_WARPS_ARCHS


# Fastest tiles by card and direction (True: x @ W^T) on RTX 3090, 4060 Ti and 5060 Ti, kept where a second run at other sizes and rows, also on RTX 4090, was nowhere slower.
# (rows per expert over, up to, (BLOCK_M, packed rows, values, warps, unpacker), types); anything absent keeps the general rule.
_GROUPED_TILES = {
    (8, 6, True): (
        (7, 16, (16, 128, 64, 4, None), (T.Q5_1,)),
        (7, 16, (16, 64, 256, 4, None), (T.Q4_K,)),
        (7, 16, (16, 64, 64, 4, None), (T.IQ4_NL, T.Q4_0, T.Q5_0, T.Q8_0)),
        (7, 16, (16, 64, 64, 4, 2), (T.MXFP4,)),
        (7, 16, (32, 32, 256, 8, 1), (T.IQ1_S, T.IQ2_XXS)),
        (7, 16, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (16, 32, (32, 128, 64, 4, 1), (T.MXFP4,)),
        (16, 32, (32, 32, 256, 8, None), (T.IQ4_XS,)),
        (16, 32, (32, 32, 256, 8, 1), (T.IQ1_S, T.IQ2_S, T.IQ2_XXS)),
        (16, 32, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (16, 32, (32, 64, 256, 4, None), (T.Q4_K,)),
        (16, 32, (32, 64, 64, 4, None), (T.IQ4_NL, T.Q4_0, T.Q5_0, T.Q5_1, T.Q8_0)),
        (16, 32, (64, 64, 64, 4, None), (T.Q2_0,)),
        (32, 48, (32, 32, 256, 8, 1), (T.IQ1_S, T.IQ2_S)),
        (32, 48, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (32, 48, (64, 64, 256, 8, 0), (T.IQ2_XS,)),
        (32, 64, (32, 64, 256, 4, None), (T.Q4_K,)),
        (32, 64, (64, 64, 256, 8, None), (T.Q5_K,)),
        (32, 64, (64, 64, 64, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0, T.Q5_1, T.Q8_0)),
        (32, 64, (64, 64, 64, 4, 2), (T.MXFP4,)),
        (64, 96, (32, 64, 256, 4, None), (T.Q4_K,)),
        (64, 96, (64, 64, 64, 4, None), (T.Q8_0,)),
        (64, 128, (64, 64, 64, 4, 2), (T.MXFP4,)),
    ),
    (8, 6, False): (
        (7, 16, (16, 16, 256, 4, None), (T.Q3_K,)),
        (7, 16, (16, 16, 256, 4, 0), (T.IQ2_XS,)),
        (7, 16, (16, 16, 256, 4, 1), (T.IQ2_XXS,)),
        (7, 16, (16, 16, 256, 4, 2), (T.IQ3_XXS,)),
        (7, 16, (16, 64, 128, 4, None), (T.IQ4_NL, T.Q4_0, T.Q5_0)),
        (7, 16, (16, 64, 128, 4, 2), (T.MXFP4,)),
        (7, 16, (32, 32, 256, 4, None), (T.Q6_K,)),
        (7, 16, (32, 32, 256, 8, 0), (T.IQ1_S,)),
        (7, 16, (32, 32, 256, 8, 1), (T.IQ2_S, T.IQ3_S)),
        (16, 32, (32, 32, 256, 8, 1), (T.IQ2_S, T.IQ2_XXS, T.IQ3_S)),
        (16, 32, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (16, 32, (32, 64, 128, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0)),
        (16, 32, (32, 64, 128, 4, 2), (T.MXFP4,)),
        (32, 48, (32, 32, 256, 4, None), (T.Q4_K,)),
        (32, 48, (32, 32, 256, 8, 0), (T.IQ1_S, T.IQ2_XS)),
        (32, 48, (64, 16, 256, 4, None), (T.Q3_K,)),
        (32, 48, (64, 16, 256, 4, 1), (T.IQ3_S,)),
        (32, 48, (64, 16, 256, 4, 2), (T.IQ3_XXS,)),
        (32, 48, (64, 64, 64, 4, None), (T.Q5_1,)),
        (32, 64, (64, 16, 256, 4, 1), (T.IQ2_XXS,)),
        (32, 64, (64, 64, 128, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q8_0)),
        (32, 64, (64, 64, 128, 4, 2), (T.MXFP4,)),
        (32, 64, (64, 64, 64, 4, None), (T.Q5_0,)),
        (64, 96, (64, 64, 128, 4, None), (T.Q4_0,)),
        (64, 128, (64, 16, 256, 4, None), (T.Q3_K,)),
        (64, 128, (64, 16, 256, 4, 1), (T.IQ2_XXS, T.IQ3_S)),
        (64, 128, (64, 64, 128, 4, None), (T.Q8_0,)),
        (64, 192, (64, 64, 128, 4, 2), (T.MXFP4,)),
    ),
    (8, 9, True): (
        (7, 16, (16, 128, 64, 4, None), (T.Q5_1,)),
        (7, 16, (16, 64, 128, 4, 1), (T.MXFP4,)),
        (7, 16, (16, 64, 64, 4, None), (T.Q5_0,)),
        (7, 16, (32, 32, 256, 8, 1), (T.IQ1_S, T.IQ2_S, T.IQ2_XXS)),
        (16, 32, (32, 128, 64, 4, 1), (T.MXFP4,)),
        (16, 32, (32, 32, 256, 8, None), (T.IQ4_XS,)),
        (16, 32, (32, 32, 256, 8, 1), (T.IQ1_S, T.IQ2_S, T.IQ2_XXS)),
        (16, 32, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (16, 32, (32, 64, 64, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0, T.Q5_1)),
        (32, 64, (32, 128, 64, 4, 1), (T.MXFP4,)),
        (32, 64, (32, 32, 256, 8, 1), (T.IQ2_S, T.IQ2_XXS)),
        (32, 64, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (32, 64, (64, 64, 256, 8, None), (T.Q4_K, T.Q5_K)),
        (32, 64, (64, 64, 256, 8, 0), (T.IQ2_XS,)),
        (32, 64, (64, 64, 64, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0, T.Q5_1)),
        (64, 96, (64, 64, 256, 8, None), (T.Q5_K,)),
        (64, 96, (64, 64, 256, 8, 0), (T.IQ2_XS,)),
        (64, 96, (64, 64, 256, 8, 1), (T.IQ1_S,)),
        (64, 96, (64, 64, 64, 4, None), (T.Q8_0,)),
        (64, 128, (64, 128, 64, 4, None), (T.IQ4_NL,)),
        (64, 128, (64, 64, 256, 8, None), (T.Q4_K,)),
        (64, 128, (64, 64, 64, 4, None), (T.Q2_0, T.Q4_0, T.Q5_0, T.Q5_1)),
        (64, 192, (32, 128, 64, 4, 1), (T.MXFP4,)),
    ),
    (8, 9, False): (
        (7, 16, (16, 16, 256, 4, None), (T.Q3_K,)),
        (7, 16, (16, 16, 256, 4, 1), (T.IQ2_XXS,)),
        (7, 16, (16, 64, 128, 4, None), (T.IQ4_NL, T.Q4_0)),
        (7, 16, (16, 64, 128, 4, 1), (T.MXFP4,)),
        (7, 16, (32, 32, 256, 8, 1), (T.IQ2_S, T.IQ3_S)),
        (7, 16, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (16, 32, (32, 32, 256, 8, None), (T.IQ4_XS,)),
        (16, 32, (32, 32, 256, 8, 0), (T.IQ1_S,)),
        (16, 32, (32, 32, 256, 8, 1), (T.IQ2_S, T.IQ2_XXS, T.IQ3_S)),
        (16, 32, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (16, 32, (32, 64, 128, 4, 1), (T.MXFP4,)),
        (32, 64, (32, 32, 256, 8, 1), (T.IQ2_XXS,)),
        (32, 64, (64, 32, 256, 4, None), (T.IQ4_XS, T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K)),
        (32, 64, (64, 32, 256, 4, 0), (T.IQ1_S, T.IQ2_S, T.IQ2_XS)),
        (32, 64, (64, 32, 256, 4, 1), (T.IQ3_S, T.IQ3_XXS)),
        (32, 64, (64, 32, 256, 8, None), (T.Q5_1,)),
        (32, 64, (64, 64, 128, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0, T.Q8_0)),
        (32, 64, (64, 64, 128, 4, 1), (T.MXFP4,)),
        (64, 96, (64, 16, 256, 4, None), (T.Q2_K,)),
        (64, 96, (64, 32, 256, 4, None), (T.IQ4_XS, T.Q3_K, T.Q6_K)),
        (64, 96, (64, 32, 256, 4, 1), (T.IQ2_XXS, T.IQ3_XXS)),
        (64, 128, (64, 32, 256, 8, None), (T.Q5_1,)),
        (64, 128, (64, 64, 128, 4, None), (T.Q5_0,)),
        (64, 192, (128, 32, 256, 8, 1), (T.IQ3_S,)),
        (64, 192, (64, 32, 256, 4, None), (T.Q4_K, T.Q5_K)),
        (64, 192, (64, 32, 256, 4, 0), (T.IQ1_S, T.IQ2_S, T.IQ2_XS)),
        (64, 192, (64, 64, 128, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q8_0)),
        (64, 192, (64, 64, 128, 4, 1), (T.MXFP4,)),
    ),
    (12, 0, True): (
        (7, 16, (16, 64, 128, 4, 1), (T.MXFP4,)),
        (7, 16, (16, 64, 256, 4, None), (T.Q4_K,)),
        (7, 16, (16, 64, 64, 4, None), (T.Q4_0, T.Q5_0, T.Q5_1, T.Q8_0)),
        (7, 16, (32, 32, 256, 8, 1), (T.IQ2_XXS,)),
        (7, 16, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (16, 32, (32, 32, 256, 8, 1), (T.IQ1_S, T.IQ2_XXS)),
        (16, 32, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (16, 32, (32, 64, 128, 4, 1), (T.MXFP4,)),
        (16, 32, (32, 64, 256, 4, None), (T.Q4_K,)),
        (16, 32, (32, 64, 64, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0, T.Q5_1, T.Q8_0)),
        (32, 64, (32, 32, 256, 8, 1), (T.IQ1_S, T.IQ2_XXS)),
        (32, 64, (32, 32, 256, 8, 2), (T.IQ3_XXS,)),
        (32, 64, (32, 64, 256, 4, None), (T.IQ4_XS, T.Q4_K)),
        (32, 64, (64, 128, 64, 4, 1), (T.MXFP4,)),
        (32, 64, (64, 64, 256, 8, None), (T.Q5_K,)),
        (32, 64, (64, 64, 256, 8, 0), (T.IQ2_XS,)),
        (32, 64, (64, 64, 256, 8, 1), (T.IQ2_S, T.IQ3_S)),
        (32, 64, (64, 64, 64, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0, T.Q5_1, T.Q8_0)),
        (64, 96, (64, 64, 256, 8, None), (T.Q5_K,)),
        (64, 96, (64, 64, 256, 8, 0), (T.IQ2_XS,)),
        (64, 128, (64, 64, 64, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0, T.Q5_1, T.Q8_0)),
        (64, 192, (32, 64, 256, 4, None), (T.Q4_K,)),
        (64, 192, (64, 128, 64, 4, 1), (T.MXFP4,)),
    ),
    (12, 0, False): (
        (7, 16, (16, 16, 256, 4, None), (T.Q3_K,)),
        (7, 16, (16, 16, 256, 4, 1), (T.IQ2_XS, T.IQ2_XXS, T.IQ3_S)),
        (7, 16, (16, 16, 256, 4, 2), (T.IQ3_XXS,)),
        (7, 16, (16, 64, 128, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0)),
        (7, 16, (16, 64, 128, 4, 2), (T.MXFP4,)),
        (7, 16, (16, 64, 64, 4, None), (T.Q5_0, T.Q5_1)),
        (16, 32, (32, 32, 256, 8, None), (T.IQ4_XS,)),
        (16, 32, (32, 32, 256, 8, 0), (T.IQ1_S,)),
        (16, 32, (32, 32, 256, 8, 1), (T.IQ2_S, T.IQ2_XS, T.IQ2_XXS, T.IQ3_S)),
        (16, 32, (32, 64, 128, 4, 2), (T.MXFP4,)),
        (32, 48, (32, 32, 256, 4, None), (T.Q2_K, T.Q4_K)),
        (32, 48, (32, 32, 256, 8, 1), (T.IQ2_XS, T.IQ3_S)),
        (32, 64, (64, 64, 128, 4, None), (T.IQ4_NL, T.Q2_0, T.Q4_0, T.Q5_0, T.Q8_0)),
        (32, 64, (64, 64, 128, 4, 2), (T.MXFP4,)),
        (32, 64, (64, 64, 64, 4, None), (T.Q5_1,)),
        (64, 128, (64, 64, 128, 4, None), (T.IQ4_NL, T.Q5_0)),
        (64, 128, (64, 64, 64, 4, None), (T.Q5_1,)),
        (64, 192, (64, 64, 128, 4, None), (T.Q2_0, T.Q4_0, T.Q8_0)),
        (64, 192, (64, 64, 128, 4, 2), (T.MXFP4,)),
    ),
}
_GROUPED_TILE_FAILED = set()  # (device, type, direction) whose tile does not fit the card


def _grouped_tile(device, ggml_type, rows_per_expert, trans_b):
    """The fastest tile measured on this card for these rows per expert, or None: the general rule."""
    index = device.index or 0
    if (index, ggml_type, trans_b) in _GROUPED_TILE_FAILED:
        return None
    if is_rocm_torch():
        return rocm_expert_tile(index, "gguf", rows_per_expert, trans_b, GGML_TYPE_NAMES[ggml_type]) if _env_on("UNSLOTH_GGUF_GROUPED_TILES") else None
    if not _TILES_ON:
        return None
    for over, most, tile, types in _GROUPED_TILES.get((*torch.cuda.get_device_capability(index), trans_b), ()):
        if over < rows_per_expert <= most and ggml_type in types:
            return tile
    return None


def _mm_launch(x2, packed, ggml_type, out, bias, counts, M, N, K, E, R, trans_b, grouped):
    rows_per_tile = M / E if grouped else M
    tile = _grouped_tile(x2.device, ggml_type, rows_per_tile, trans_b) if grouped else None
    if tile is not None:
        try:
            return _mm_launch_tile(x2, packed, ggml_type, out, bias, counts, M, N, K, E, R, trans_b, True, tile[0], tile = tile)
        except Exception as err:
            if not _out_of_resources(err):
                raise
            _GROUPED_TILE_FAILED.add((x2.device.index or 0, ggml_type, trans_b))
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
            # A smaller tile gives the same product.
            BLOCK_M //= 2
            _MM_BLOCK_M_CAP[key] = BLOCK_M


def _env_triton_38(name):
    if not _HAS_TRITON or is_rocm_torch() or not _env_on(name):
        return False
    try:
        return tuple(int(v) for v in triton.__version__.split(".")[:2]) >= (3, 8)
    except (AttributeError, ValueError):
        return False


_DENSE_Q4_K = _env_triton_38("UNSLOTH_GGUF_TRITON")
_PAIR_Q4_K = _env_triton_38("UNSLOTH_GGUF_Q4_K_PAIRS")
_PAIR_Q5_K = _env_triton_38("UNSLOTH_GGUF_Q5_K_PAIRS")
_ROW_MAP = _env_triton_38("UNSLOTH_GGUF_ROW_MAP")
_MXFP4_WORDS = _env_triton_38("UNSLOTH_GGUF_MXFP4_WORDS")
_TILES_ON = _env_triton_38("UNSLOTH_GGUF_GROUPED_TILES")
_IQ_GROUPS = _env_triton_38("UNSLOTH_GGUF_IQ_GROUPS")
_PAIR_ARCHS = {T.Q4_K: frozenset(((8, 6), (12, 0))), T.Q5_K: frozenset(((8, 6), (8, 9), (12, 0)))}
# {card: {type: (x @ W^T, x @ W)}} per 16/32/64/128-row tile: 0 general, 1 reads what a group shares once, 2 (IQ3_XXS) also grid rows as words.
# Fastest on RTX 3090, 4060 Ti, 4090, 5060 Ti; sm89 keeps only what won on both RTX 40 cards and in training.
_IQ_DECODERS = {
    (8, 6): {
        T.IQ1_S: ((0, 1, 1, 0), (0, 0, 0, 0)),
        T.IQ1_M: ((0, 1, 1, 0), (0, 0, 0, 0)),
        T.IQ2_XXS: ((1, 1, 1, 1), (1, 1, 1, 1)),
        T.IQ2_XS: ((1, 1, 1, 0), (0, 0, 0, 0)),
        T.IQ2_S: ((0, 1, 1, 0), (0, 0, 0, 0)),
        T.IQ3_XXS: ((1, 2, 2, 0), (1, 1, 1, 1)),
        T.IQ3_S: ((1, 1, 1, 0), (0, 0, 1, 0)),
    },
    (8, 9): {
        T.IQ1_S: ((1, 1, 1, 0), (0, 0, 0, 0)),
        T.IQ1_M: ((0, 1, 1, 0), (0, 0, 0, 0)),
        T.IQ2_XXS: ((1, 1, 1, 1), (1, 1, 1, 0)),
        T.IQ2_XS: ((1, 1, 1, 0), (0, 0, 1, 0)),
        T.IQ2_S: ((0, 1, 1, 0), (0, 1, 1, 1)),
        T.IQ3_XXS: ((1, 2, 2, 2), (1, 1, 2, 2)),
        T.IQ3_S: ((1, 1, 1, 0), (0, 0, 1, 0)),
    },
    (12, 0): {
        T.IQ1_S: ((0, 0, 1, 0), (0, 0, 0, 0)),
        T.IQ1_M: ((1, 1, 1, 0), (0, 0, 1, 1)),
        T.IQ2_XXS: ((1, 1, 1, 1), (1, 1, 1, 1)),
        T.IQ2_XS: ((0, 0, 1, 0), (0, 1, 1, 1)),
        T.IQ2_S: ((1, 0, 1, 1), (0, 1, 1, 1)),
        T.IQ3_XXS: ((2, 2, 2, 2), (1, 1, 2, 1)),
        T.IQ3_S: ((0, 1, 1, 0), (0, 0, 1, 0)),
    },
}
# Each row tile's expert and rows are looked up once, not by every program: same bits, 2 to 50% faster on RTX 3090, 4060 Ti, 5060 Ti.
_ROW_MAP_MIN = 2 ** 19  # values of one expert: the smallest that was measured
_ROW_MAP_TYPES = frozenset((T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K, T.IQ1_S, T.IQ2_XXS, T.IQ3_XXS, T.IQ3_S, T.IQ4_XS, T.MXFP4))
_ROW_MAP_LOSES = frozenset((  # (type, x @ W^T, rows per tile) that got slower on one of them
    (T.IQ3_S, True, 16), (T.IQ3_XXS, True, 32), (T.MXFP4, True, 32),
    (T.Q6_K, False, 16), (T.IQ3_S, False, 32), (T.IQ3_S, False, 64), (T.Q3_K, False, 64), (T.MXFP4, False, 64),
))
_IQ_TYPES = frozenset(t for types in _IQ_DECODERS.values() for t in types)


def _unpack_variant(ggml_type, grouped, trans_b, BLOCK_M, device):
    """(PAIR_Q4_K (also for Q5_K), IQ_GROUPS) of a grouped tile: same values, fewer reads per block. Only where it measured faster."""
    pair = (_PAIR_Q4_K and ggml_type == T.Q4_K) or (_PAIR_Q5_K and ggml_type == T.Q5_K)
    groups = _IQ_GROUPS and ggml_type in _IQ_TYPES
    if not grouped or not (pair or groups):
        return False, 0
    arch = tuple(torch.cuda.get_device_capability(device.index or 0))
    if pair:
        return arch in _PAIR_ARCHS[ggml_type] and BLOCK_M <= 32, 0
    decoders = _IQ_DECODERS.get(arch, {}).get(ggml_type)
    return False, 0 if decoders is None else decoders[0 if trans_b else 1][BLOCK_M.bit_length() - 5]


def _words_aligned(packed):
    return not (packed.numel() % 4 or packed.data_ptr() % 4)


def _reads_words(packed, BLOCK_M):
    """Whether MXFP4 blocks are read as words: 5 to 21% faster on RTX 5060 Ti with 64 rows per tile, up to 4% slower with fewer. No gain on RTX 4060 Ti."""
    if BLOCK_M < 64 or not _words_aligned(packed):
        return False
    return tuple(torch.cuda.get_device_capability(packed.device.index or 0)) == (12, 0)


def _mm_launch_tile(x2, packed, ggml_type, out, bias, counts, M, N, K, E, R, trans_b, grouped, BLOCK_M, num_warps = None, tile = None):
    qk, bs = GGML_BLOCK[ggml_type]
    row_bytes = ggml_row_bytes(ggml_type, K if trans_b else N)
    has_bias = _bias_kind(bias)
    if grouped and has_bias == 2 and BLOCK_M > 16:
        # Same sum, but Triton builds a different loop. Starting from the LoRA term is up to 11% faster with 32 rows per tile and more,
        # and up to 39% slower with 16 (RTX 3090, 4060 Ti, 5060 Ti).
        has_bias = 3
    pair_q4_k, iq_groups = _unpack_variant(ggml_type, grouped, trans_b, BLOCK_M, x2.device)
    # Tile configs from an L4 sweep; the value axis must hold whole blocks.
    if BLOCK_M <= 32:
        packed_rows, values, warps, stages = 32, 256, 4, (3 if qk <= 64 else 2)
    elif qk <= 64:
        packed_rows, values, warps, stages = 128, 128, 8, 3
    else:
        packed_rows, values, warps, stages = 32, 256, 8, 2
    warps = num_warps or warps
    if tile is not None:
        _, packed_rows, values, warps, unpacker, *columns_first = tile
        stages = 3 if qk <= 64 else 2
        if ggml_type in _PAIR_ARCHS:
            pair_q4_k = pair_q4_k or bool(unpacker)
        elif unpacker is not None and (_IQ_GROUPS or ggml_type == T.MXFP4 or is_rocm_torch()):
            iq_groups = unpacker
            if ggml_type == T.MXFP4 and unpacker > 2 and not (_words_aligned(packed) and _env_on("UNSLOTH_GGUF_MXFP4_WORDS")):
                iq_groups -= 2
            elif ggml_type == T.MXFP4 and _MXFP4_WORDS and _reads_words(packed, BLOCK_M):
                iq_groups += 2  # the same decoder, but five aligned words instead of 17 bytes
    BLOCK_N, BLOCK_K = (packed_rows, values) if trans_b else (values, packed_rows)
    tiles_m = (-(-M // BLOCK_M) + min(E, M)) if grouped else -(-M // BLOCK_M)
    grid, order = (tiles_m, -(-N // BLOCK_N)), {}
    if tile is not None and any(columns_first) and tiles_m < 1 << 16:  # RDNA4 counts work groups of the second dimension in 16 bits
        grid, order = grid[::-1], {"N_FIRST": True}
    host_sched = grouped and _OLD_TRITON
    sched = None
    mapped = (
        not order and grouped and _ROW_MAP and not has_bias and ggml_type in _ROW_MAP_TYPES and (ggml_type, trans_b, BLOCK_M) not in _ROW_MAP_LOSES
        and BLOCK_M <= 64 and 32 <= E <= 512 and 7 * E < M <= 64 * E and K <= 2048 and N <= 2048 and N * K >= _ROW_MAP_MIN
        and tuple(torch.cuda.get_device_capability(x2.device.index or 0)) in ((8, 6), (8, 9), (12, 0))
    )
    if mapped:
        grid = (grid[1], tiles_m)
        sched = torch.empty((tiles_m, 3), dtype = torch.int32, device = x2.device)
        _tk.grouped_rows_kernel[(tiles_m,)](
            counts, sched, E, E_POW2 = 1 << (E - 1).bit_length(), BLOCK_M = BLOCK_M, num_warps = 1, enable_fp_fusion = True,
        )
    elif host_sched:
        sched = torch.stack((torch.cumsum((counts + BLOCK_M - 1) // BLOCK_M, 0), torch.cumsum(counts, 0))).to(torch.int32)
    _tk.mm_kernel[grid](
        x2, packed, out, x2 if bias is None else bias, x2 if counts is None else counts,
        x2 if sched is None else sched, _table(x2.device),
        M, N, K, E, R, row_bytes, x2.stride(0), out.stride(0),
        TYPE = ggml_type, QK = qk, BS = bs, TRANS_B = trans_b, GROUPED = grouped,
        E_POW2 = 1 << max(E - 1, 0).bit_length(), HAS_BIAS = has_bias, HOST_SCHED = host_sched, ROW_MAP = mapped,
        BLOCK_M = BLOCK_M, BLOCK_N = BLOCK_N, BLOCK_K = BLOCK_K, SPLIT = ggml_type in _SPLIT_MM,
        PAIR_Q4_K = pair_q4_k, IQ_GROUPS = iq_groups, **order,
        num_warps = warps, num_stages = stages, enable_fp_fusion = True,
    )
    return out


def _split_gemv_miscompiled():
    # Triton < 3.7 miscompiles the split one-row GEMV on CUDA too.
    try:
        major, minor = (int(v) for v in triton.__version__.split(".")[:2])
    except Exception:
        return False
    return (major, minor) < (3, 7)


_SPLIT_GEMV_MISCOMPILED = _HAS_TRITON and _split_gemv_miscompiled()
# The only formats wrong when split on Triton < 3.7; the flat layout slows the rest.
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
    """Casts x to the autocast dtype up front, so every route and the fake impl agree on the output dtype."""
    device_type = t.device.type
    try:
        # float64 and other ineligible dtypes stay as given, as autocast leaves them.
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
    # Kernels add a bias per output column, or per output value (a LoRA's part: one rounding); other shapes broadcast through F.linear.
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
            # The kernels read the bias at unit stride: a strided view would add the wrong elements.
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
    """Differentiable calls keep the custom op: an aten matmul would hold the dense weight until backward."""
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
    # The kernel needs constant sizes: index() pins a size that is symbolic while tracing; int() does not.
    one_launch = 0 if ONE_LAUNCH[0] is None else _one_launch_rows(
        x.device.index or 0, ggml_type, operator.index(shape[0]), operator.index(shape[1]))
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
    """x @ W^T + bias, packed W of shape (out_features, in_features); differentiable in x and bias, W is frozen."""
    ggml_type = ggml_type_id(ggml_type)
    shape = [int(s) for s in shape]
    if len(shape) != 2:
        raise ValueError(f"Unsloth: gguf_linear needs a 2-D weight shape, got {shape}")
    _check(packed, ggml_type, shape, ("x", x), ("bias", bias))
    if x.shape[-1] != shape[1]:
        raise ValueError(f"Unsloth: x has {x.shape[-1]} features, the GGUF weight expects {shape[1]}")
    # The kernels address blocks as contiguous rows of row_bytes: a strided view would be misread.
    packed = packed.contiguous()
    x = _autocast_input(x)
    if _traced_linear_ok(x, packed, ggml_type, shape, bias, True):
        w = _dequant_traced(packed, ggml_type, shape, x.dtype)
        return torch.nn.functional.linear(x, w, _bias_like(bias, x))
    return _linear_op(x, packed, ggml_type, shape, bias)


def gguf_linear_backward_input(grad_out: torch.Tensor, packed: torch.Tensor, ggml_type, shape) -> torch.Tensor:
    """grad_out @ W, the input gradient of gguf_linear."""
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
    """True in a CUDA graph capture or a decode step planned for one: warm-up must use the capture's kernels."""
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


def _few_rows_pay_on_rocm(device):
    """RX 9000 / R9700 (major 12): pays off in recorded decode steps; eager ones wait for the CPU and lose 3%."""
    if not is_rocm_torch() or not _no_host_sync(device):
        return False
    return tuple(torch.cuda.get_device_capability(device.index or 0))[0] == 12


def _grouped_gemv_ok(x, ggml_type, M, E, trans_b):
    """Decode with at most one row per two experts: below sm80, where tl.dot is FMA, and see _few_rows_pay_on_rocm."""
    if not (trans_b and 2 * M <= E):
        return False
    mode = os.environ.get("UNSLOTH_GGUF_GROUPED_GEMV", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if not _fused_ok(x, ggml_type):
        return False
    return mode in ("1", "true", "yes", "on") or _fma_dot(x.device) or _few_rows_pay_on_rocm(x.device)


def _gemv_grouped_launch(x2, packed, ggml_type, out, counts, M, N, K, E, addend = None):
    qk, bs = GGML_BLOCK[ggml_type]
    # The one-row GEMV's tile (4 rows x 512 values per step), so each row is that kernel's product.
    BLOCK_N, NB = 4, max(1, 512 // qk)
    # Triton < 3.3 (and gfx1151 Triton 3.2) scan a replicated layout wrongly: row ends come from torch.
    sched = torch.cumsum(counts, 0).to(torch.int32) if (_OLD_TRITON or is_rocm_torch()) else None
    _tk.gemv_grouped_kernel[(M, -(-N // BLOCK_N))](
        x2, packed, out, counts, counts if sched is None else sched, x2 if addend is None else addend, _table(x2.device),
        M, N, K, E, ggml_row_bytes(ggml_type, K), x2.stride(0), out.stride(0), 0 if addend is None else addend.stride(0),
        TYPE = ggml_type, QK = qk, BS = bs, E_POW2 = 1 << max(E - 1, 0).bit_length(), HOST_SCHED = sched is not None,
        BLOCK_N = BLOCK_N, NB = NB, SPLIT = _gemv_split(ggml_type, one_row = True),
        HAS_ADD = addend is not None, num_warps = 4,
        enable_fp_fusion = True,
    )
    return out


# Products that a kernel added to a given tensor (the LoRA term) before it rounded, and those that took it afterwards.
GROUPED_ADDEND_STATS = {"kernel": 0, "after": 0}


def _add_after(out, addend):
    if addend is None:
        return out
    GROUPED_ADDEND_STATS["after"] += 1
    return out.add_(addend)


_FEW_ROWS = None  # unsloth's kernel for a few rows: each routed expert is read once, in one launch


def _few_reads(few, packed):
    """Whether few can read this gapped view: row and expert strides must be multiples of 16 bytes."""
    return getattr(few, "READS_STRIDES", False) and packed.dim() == 3 and not (packed.stride(0) | packed.stride(1)) & 15


def _few_rows(x, ggml_type, shape):
    global _FEW_ROWS
    if _FEW_ROWS is None:
        try:
            from unsloth.kernels import packed_experts_cuda as _FEW_ROWS
        except Exception:  # an older unsloth beside this zoo
            _FEW_ROWS = False
    return _FEW_ROWS if _FEW_ROWS and x.is_cuda and _FEW_ROWS.takes(x, int(ggml_type), shape) else None


_ANY_ROWS = 1 << 30
# On a Radeon AI PRO R9700 the LoRA joins these products in the kernel: {type: most rows per expert for (x @ W^T, x @ W)}.
# With the others and with more rows it took longer than adding it afterwards.
_ROCM_ADDEND_ROWS = {
    T.Q4_K: (_ANY_ROWS, _ANY_ROWS), T.Q5_K: (64, 64), T.Q6_K: (32, _ANY_ROWS), T.Q3_K: (64, 0),
    T.Q8_0: (32, _ANY_ROWS), T.Q5_1: (_ANY_ROWS, 32), T.Q5_0: (128, 0), T.Q4_0: (0, _ANY_ROWS),
    T.MXFP4: (_ANY_ROWS, 0), T.Q2_0: (_ANY_ROWS, _ANY_ROWS), T.IQ4_NL: (0, _ANY_ROWS), T.IQ4_XS: (128, 64),
    T.IQ3_XXS: (_ANY_ROWS, _ANY_ROWS), T.IQ2_XXS: (_ANY_ROWS, _ANY_ROWS), T.IQ1_S: (_ANY_ROWS, _ANY_ROWS),
    T.IQ1_M: (_ANY_ROWS, _ANY_ROWS), T.Q2_K: (_ANY_ROWS, _ANY_ROWS), T.TQ1_0: (_ANY_ROWS, _ANY_ROWS), T.TQ2_0: (_ANY_ROWS, _ANY_ROWS),
}
_RX9000_ADDEND = (T.IQ1_M, T.Q2_K, T.Q3_K, T.TQ1_0, T.TQ2_0)  # not timed on other cards


def _rocm_adds_after(device, ggml_type, rows_per_expert, trans_b):
    if device.type != "cuda" or not is_rocm_torch():
        return False
    if _grouped_tile(device, ggml_type, rows_per_expert, trans_b) is not None:
        return False  # with a measured tile the LoRA costs nothing in the kernel
    if _rocm_card(device.index or 0) == "gfx1151":
        return False  # some products take longer that way, whole steps are still faster than before
    if ggml_type in _RX9000_ADDEND and not rocm_tiles_on(device.index or 0):
        return True
    if ggml_type == T.Q2_K and trans_b and 1 < rows_per_expert <= 16:
        return True  # 6 to 25% slower with the LoRA inside
    return rows_per_expert > _ROCM_ADDEND_ROWS.get(ggml_type, (0, 0))[0 if trans_b else 1]


# Routed rows per expert up to which one launch on the packed blocks beats decoding once.
_SM75_ROWS_PER_EXPERT = dict.fromkeys((
    T.Q4_K, T.Q5_K, T.Q6_K, T.IQ1_S, T.IQ1_M, T.IQ2_XXS, T.IQ2_XS, T.IQ2_S, T.IQ3_XXS, T.IQ3_S, T.IQ4_XS,
), 64)
_SM75_CHECKED = set()
_SM75_FAILED = set()


def _sm75_check(device, ggml_type, block_bytes, trans_b, launch):
    from .reference import dequantize_reference

    g = torch.Generator("cpu").manual_seed(123)
    p = torch.randint(256, (3, 64, block_bytes), generator = g, dtype = torch.uint8, device = "cpu")
    if ggml_type == T.Q6_K:
        p[..., 209] = 0x10
    elif ggml_type == T.IQ1_M:
        # The high byte of a scale that is spread over four words.
        p[..., 53] = (p[..., 53] & 15) | 0x80
        p[..., 55] = (p[..., 55] & 15) | 0x10
    else:
        p[..., 1] = 0x18
        if ggml_type in (T.Q4_K, T.Q5_K):
            p[..., 3] = 0x24
    w = dequantize_reference(p, ggml_type, (3, 64, 256), torch.float16).float()
    if trans_b:
        w = w.transpose(1, 2)
    x = torch.randn(70, w.shape[1], device = "cpu", generator = g).half()
    want = torch.cat((x[:5].float() @ w[0], x[5:].float() @ w[2]))
    out = torch.empty_like(want, device = device, dtype = torch.float16)
    counts = torch.tensor([5, 0, 65], device = device, dtype = torch.int32)
    if not launch(x.to(device), p.to(device), out, counts, trans_b, block_bytes):
        return False
    return bool((out.cpu().float() - want).abs().max() <= 0.002 * want.abs().max())


def _sm75_packed(x, packed, ggml_type, out, counts, trans_b):
    key = (x.device.index, ggml_type, trans_b)
    if key in _SM75_FAILED or not _env_on("UNSLOTH_GGUF_SM75"):
        return False
    try:
        from unsloth_zoo.temporary_patches import moe_grouped_sm75 as sm
        if not sm.sm75_on(x.device.index):
            return False
        block_bytes = GGML_BLOCK[ggml_type][1]
        if key not in _SM75_CHECKED:
            if not _sm75_check(x.device, ggml_type, block_bytes, trans_b, sm.sm75_gguf_mm):
                raise RuntimeError("the packed sm75 product failed its self-check")
            _SM75_CHECKED.add(key)
        return sm.sm75_gguf_mm(x.contiguous(), packed, out, counts, trans_b, block_bytes)
    except Exception as err:
        if not _launch_ok(err):
            raise
        import warnings
        _SM75_FAILED.add(key)
        warnings.warn(f"Unsloth: sm75 packed experts failed ({type(err).__name__}: {err}), using decoded weights.")
        return False


def _cuda_experts(x, packed, ggml_type, shape, counts, trans_b, addend, out):
    from . import cuda_experts as ce

    if not ce.cuda_experts_take(x, packed, ggml_type, shape, trans_b) or not _env_on("UNSLOTH_GGUF_TRITON") or not _env_on("UNSLOTH_GGUF_FUSED"):
        return False
    try:
        return ce.cuda_experts_mm(x.contiguous(), packed, ggml_type, shape, counts, trans_b, addend, out)
    except Exception as err:
        if not _launch_ok(err):
            raise
        ce._FAILED.add((x.device.index, ggml_type, trans_b))
        _warn_fallback("CUDA grouped GEMM", err)
        return False


def _grouped_impl(x, packed, ggml_type, shape, counts, trans_b, addend = None):
    """addend: a tensor of the product's shape and dtype, added to it before the result is rounded."""
    E, N, K = shape
    inner, outer = (K, N) if trans_b else (N, K)
    M = x.shape[0]
    if addend is not None and _rocm_adds_after(x.device, ggml_type, M / max(E, 1), trans_b):
        return _add_after(_grouped_impl(x, packed, ggml_type, shape, counts, trans_b), addend)
    out = torch.empty((M, outer), dtype = x.dtype, device = x.device)
    if M == 0:
        return out
    if addend is not None:
        addend = addend.contiguous()
    few = _few_rows(x, ggml_type, shape) if trans_b else None
    if few is not None and not _few_reads(few, packed):
        packed = packed.contiguous()
    if few is not None and few.grouped_rows(
        x.contiguous(), packed, int(ggml_type), shape, counts.to(torch.int32).contiguous(), addend, out
    ):
        GROUPED_ADDEND_STATS["kernel"] += addend is not None
        return out
    if _grouped_gemv_ok(x, ggml_type, M, E, trans_b):
        try:
            with torch.cuda.device(x.device):
                _gemv_grouped_launch(x.contiguous(), packed.contiguous(), ggml_type, out, counts.to(torch.int32).contiguous(),
                                     M, N, K, E, addend)
            GROUPED_ADDEND_STATS["kernel"] += addend is not None
            return out
        except Exception as err:
            if not _launch_ok(err):
                raise
            _warn_fallback("grouped GEMV", err)
    if _cuda_experts(x, packed, ggml_type, shape, counts, trans_b, addend, out):
        GROUPED_ADDEND_STATS["kernel"] += addend is not None
        return out
    packed = packed.contiguous()
    # FMA tile kernel only under CUDA graph capture, where host counts are unavailable.
    fused = _fused_ok(x, ggml_type) and x.dtype != torch.float32
    if fused and _fma_dot(x.device):
        fused = _no_host_sync(x.device)
        # On Turing tl.dot lowers to FMA. Read the GGUF blocks in the tensor-core kernel instead.
        if (not fused and x.dtype == torch.float16
                and M <= _SM75_ROWS_PER_EXPERT.get(ggml_type, 0) * E and E >= 64 and 0 < N <= 8192 and 0 < K <= 8192 and N % 8 == 0
                and x.data_ptr() % 16 == 0 and packed.data_ptr() % 8 == 0
                and _sm75_packed(x, packed, ggml_type, out, counts, trans_b)):
            return _add_after(out, addend)  # as after a decode
    elif fused and not _no_host_sync(x.device):
        cap = _grouped_row_cap(x.device, ggml_type)
        device_cap = _device_chunk_row_cap(x.device, ggml_type, trans_b)
        if device_cap is not None and min(cap, device_cap) * E < M <= max(cap, device_cap) * E and _device_chunks_ok(x):
            cap = device_cap
        fused = M <= cap * E or not _GROUPED_MAX_ROWS_ENV and _grouped_tile(x.device, ggml_type, M / E, trans_b) is not None
    if fused:
        try:
            with torch.cuda.device(x.device):
                _mm_launch(x.contiguous(), packed, ggml_type, out, addend, counts.to(torch.int32).contiguous(),
                           M, outer, inner, E, N, trans_b, True)
            GROUPED_ADDEND_STATS["kernel"] += addend is not None
            return out
        except Exception as err:
            if not _launch_ok(err):
                raise
            _warn_fallback("grouped GEMM", err)
    per = max(1, _GROUPED_CHUNK_ELEMS // max(N * K, 1))
    packed_in = packed
    packed = packed.reshape(E, N, -1)
    # The Triton grouped GEMM self-checks on first use, which a capture forbids.
    if not _no_host_sync(x.device) and _device_chunks_ok(x):
        try:
            with torch.cuda.device(x.device):
                _grouped_device_chunks(x, packed, ggml_type, (E, N, K), counts, trans_b, out, per, addend)
            GROUPED_ADDEND_STATS["kernel"] += addend is not None
            return out
        except Exception as err:
            if not _launch_ok(err):
                raise
            _DEVICE_CHUNKS_FAILED.add(_device_index(x.device))
            _warn_fallback("grouped GEMM over device-side chunks", err)
        # Retry outside the handler so the failed window's decode is freed; del out keeps the peak at one output.
        del out
        return _grouped_impl(x, packed_in, ggml_type, shape, counts, trans_b, addend)
    if _no_host_sync(x.device):
        # In a capture, or a decode step planned for one, the expert bounds must stay on the device.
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
        return _add_after(out, addend)
    ends = torch.cumsum(counts.to(torch.int64), 0).tolist()
    spans = [(e, ends[e - 1] if e else 0, end) for e, end in enumerate(ends) if end > (ends[e - 1] if e else 0)]
    on_cpu = addend is not None and x.device.type == "cpu"
    for c in range(0, len(spans), per):
        chunk = spans[c:c + per]
        e0, e1 = chunk[0][0], chunk[-1][0] + 1
        if e1 - e0 == len(chunk):
            blocks = packed[e0:e1]
        else:
            blocks = packed.index_select(0, _expert_index([e for e, _, _ in chunk], packed.device))
        w = _dequantize_impl(blocks, ggml_type, (len(chunk), N, K), x.dtype)
        if on_cpu:
            for i, (_, start, end) in enumerate(chunk):
                we = w[i].float()
                out[start:end] = (x[start:end].float() @ (we.t() if trans_b else we)).add_(addend[start:end])
            del we
        elif not _chunk_grouped_mm(x, w, chunk, trans_b, out) and not _chunk_expert_mm(x, w, chunk, trans_b, out):
            for i, (_, start, end) in enumerate(chunk):
                we = w[i]
                out[start:end] = x[start:end] @ (we.t() if trans_b else we)
            del we
        # Free before the next decode allocates, else two chunks are alive at once.
        del w, blocks
    return out if on_cpu else _add_after(out, addend)


_GROUPED_TORCH_MM_FAILED = set()
# sm87 is unmeasured; sm90 / sm100 keep torch's native grouped GEMM, ROCm the fused kernel.
_DEVICE_CHUNK_ARCHS = frozenset(((8, 0), (8, 6), (8, 9)))
_DEVICE_CHUNKS_FAILED = set()
_DEVICE_CHUNKS_DEFAULT = {}
GROUPED_DEVICE_CHUNK_STATS = {"calls": 0, "chunks": 0}
# Row caps (x @ W^T, x @ W) for 32-value-block types, measured on RTX 3090, 4060 Ti, 4090 and 5060 Ti.
_GROUPED_CAP_SMALL_BLOCKS = {
    (8, 6): {T.Q5_1: (16, 32), T.Q5_0: (16, 48), T.Q4_0: (16, 64), T.IQ4_NL: (32, 48)},
    (8, 9): {T.Q5_1: (96, 64), T.Q5_0: (64, 112), T.Q4_0: (96, 112)},
    (12, 0): {T.Q5_1: (64, 32), T.Q5_0: (32, 64), T.Q4_0: (32, 64), T.IQ4_NL: (64, 64), T.Q8_0: (64, 96)},
}


def _small_block_cap(arch, ggml_type, trans_b):
    if not _env_on("UNSLOTH_GGUF_SMALL_BLOCK_ROWS"):
        return None
    caps = _GROUPED_CAP_SMALL_BLOCKS.get(arch, {}).get(ggml_type)
    return None if caps is None else caps[0 if trans_b else 1]


# {trans_b: row caps for (other 256-value blocks, Q6_K, smaller blocks, 256-value i-quants)}
_GROUPED_CAP_DEVICE = {
    (8, 0): {True: (40, 8, 48, 16), False: (80, 24, 48, 40)},
    (8, 6): {True: (72, 24, 64, 48), False: (160, 48, 64, 144)},
    (8, 9): {True: (96, 64, 128, 80), False: (320, 160, 112, 256)},
    (12, 0): {True: (96, 64, 96, 64), False: (224, 96, 96, 224)},
}
_GROUPED_CAP_DEVICE_FORWARD = {
    (8, 6): {T.IQ2_XXS: 32, T.IQ4_XS: 32},
    (8, 9): {T.IQ4_XS: 64},
}
_I_QUANTS_256 = frozenset((T.IQ1_S, T.IQ1_M, T.IQ2_XXS, T.IQ2_XS, T.IQ2_S, T.IQ3_XXS, T.IQ3_S, T.IQ4_XS))
_DEVICE_CHUNK_ROW_CAPS = {}


def _device_chunk_row_cap(device, ggml_type, trans_b):
    if _GROUPED_MAX_ROWS_ENV or is_rocm_torch():
        return None
    key = (device.index or 0, ggml_type, bool(trans_b))
    if key not in _DEVICE_CHUNK_ROW_CAPS:
        arch = tuple(torch.cuda.get_device_capability(key[0]))
        small = _small_block_cap(arch, ggml_type, trans_b)
        if small is not None:
            _DEVICE_CHUNK_ROW_CAPS[key] = small
            return small
        caps = _GROUPED_CAP_DEVICE.get(arch)
        if caps is not None:
            caps = caps[key[2]]
            caps = (caps[1] if ggml_type == T.Q6_K else caps[3] if ggml_type in _I_QUANTS_256 else
                    caps[0] if GGML_BLOCK[ggml_type][0] >= 256 else caps[2])
            if key[2]:
                caps = _GROUPED_CAP_DEVICE_FORWARD.get(arch, {}).get(ggml_type, caps)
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
    # Triton < 3.3 aborts the process lowering tl.dot on sm_100 / sm_120.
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


def _grouped_device_chunks(x, packed, ggml_type, shape, counts, trans_b, out, per, addend = None):
    """Chunked fallback without host reads: each window's GEMM writes only its own experts' rows of out."""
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
                        config = config, backend = "triton", acc_in = addend is not None, acc_src = addend)
        GROUPED_DEVICE_CHUNK_STATS["chunks"] += 1
        # Free before the next decode allocates, else two chunks are alive at once.
        del w
    GROUPED_DEVICE_CHUNK_STATS["calls"] += 1
    return out


def _dequant_window(packed, ggml_type, shape, dtype, counts, e0, out = None):
    """Experts with no rows may be skipped: their slices stay uninitialised and the grouped GEMM never reads them."""
    if ggml_type in _PASSTHROUGH or not _triton_ok(packed):
        return _dequantize_impl(packed, ggml_type, shape, dtype)
    packed = packed.contiguous()
    qk, bs = GGML_BLOCK[ggml_type]
    n_exp, N, K = shape
    if out is None:
        out = torch.empty(shape, dtype = dtype, device = packed.device)
    if out.numel() == 0:
        return out
    rows = n_exp * N
    BLOCK_R, NB = _dequant_tile(qk, K, rows * K, packed.device.index or 0, experts = True)
    grid = (-(-rows // BLOCK_R), -(-(K // qk) // NB))
    with torch.cuda.device(packed.device):
        _tk.dequantize_experts_kernel[grid](
            packed, out, _table(packed.device), counts, rows, K, ggml_row_bytes(ggml_type, K), N, e0,
            TYPE = ggml_type, QK = qk, BS = bs, BLOCK_R = BLOCK_R, NB = NB, SPLIT = True,
            num_warps = 4, enable_fp_fusion = False,
        )
    return out


def _expert_index(experts, device):
    """Pinned, non-blocking upload; the caching host allocator holds the block until the copy runs."""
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
    """Returns False to decline autograd-tracked inputs: mm out= is not differentiable."""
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
    """False tells the caller to loop over experts."""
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
    # weight[e] is (in, out).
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


_GROUPED_ADDEND = threading.local()  # a backward runs in threads of its own


class _Addend:
    __slots__ = ("tensor", "used")

    def __init__(self, tensor):
        self.tensor, self.used = tensor, False


@contextlib.contextmanager
def grouped_addend(tensor):
    """Inside, the next gguf_grouped_mm whose product has this shape and dtype adds the tensor before it rounds, and sets
    .used on what this yields. For callers that reach gguf_grouped_mm through a signature without an addend."""
    previous = getattr(_GROUPED_ADDEND, "value", None)
    _GROUPED_ADDEND.value = box = _Addend(tensor)
    try:
        yield box
    finally:
        _GROUPED_ADDEND.value = previous


def gguf_grouped_mm(x: torch.Tensor, packed: torch.Tensor, ggml_type, shape, counts: torch.Tensor, transpose_b: bool = True) -> torch.Tensor:
    """Grouped GEMM on a packed (E, N, K) stack; x rows sorted by expert, counts[e] each; differentiable in x.
    packed may be a view [E, N, row bytes] with gaps."""
    ggml_type = ggml_type_id(ggml_type)
    shape = [int(s) for s in shape]
    if len(shape) != 3:
        raise ValueError(f"Unsloth: gguf_grouped_mm needs an (E, N, K) shape, got {shape}")
    _check(packed, ggml_type, shape, ("x", x), ("counts", counts))
    if x.dim() != 2 or x.shape[1] != (shape[2] if transpose_b else shape[1]):
        raise ValueError(f"Unsloth: x of shape {tuple(x.shape)} does not match the GGUF expert stack {shape}")
    if counts.dim() != 1 or counts.shape[0] != shape[0]:
        raise ValueError(f"Unsloth: counts must be ({shape[0]},), got {tuple(counts.shape)}")
    x = _autocast_input(x)
    # A trace never comes here with an addend: the stack's own operator runs this eagerly.
    box = None if torch.compiler.is_compiling() else getattr(_GROUPED_ADDEND, "value", None)
    if box is not None and not box.used and not torch.is_grad_enabled() and box.tensor.dtype == x.dtype and \
            tuple(box.tensor.shape) == (x.shape[0], shape[1] if transpose_b else shape[2]):
        box.used = True
        with _autocast_off(x):
            return _grouped_impl(x, packed, ggml_type, tuple(shape), counts, transpose_b, box.tensor)
    return _grouped_op(x, packed, ggml_type, shape, counts, transpose_b)


def gguf_kernels_available(device = None) -> bool:
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    device = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    return device.type == "cuda"
