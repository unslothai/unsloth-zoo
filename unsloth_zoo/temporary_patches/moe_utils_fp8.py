# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import functools
import inspect
import os
from typing import Optional

import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from unsloth_zoo.out_of_memory import out_of_memory_errors


_TORCH_SCALED_GROUPED_MM_AVAILABLE = hasattr(torch, "_scaled_grouped_mm")
_TORCH_SCALED_GROUPED_MM_SUPPORTED = None


def _is_float8_tensor(tensor: Optional[torch.Tensor]) -> bool:
    return tensor is not None and getattr(tensor, "dtype", None) == torch.float8_e4m3fn


def _get_fp8_dequant_target_dtype(hidden_states: torch.Tensor) -> torch.dtype:
    from .moe_utils import moe_compute_dtype
    return moe_compute_dtype(hidden_states)


def _log_moe_fp8_backend_once(experts_module, message: str):
    from .common import logger
    from .moe_utils import _log_info

    if getattr(experts_module, "_unsloth_logged_fp8_backend", None) == message:
        return
    experts_module._unsloth_logged_fp8_backend = message
    logger.info(message)
    _log_info(message)


def _probe_torch_scaled_grouped_mm(device_index: int) -> bool:
    try:
        with torch.cuda.device(device_index):
            device = torch.device("cuda", device_index)
            x = torch.randn((16, 16), device=device, dtype=torch.bfloat16)
            w_hp = torch.randn((1, 16, 16), device=device, dtype=torch.bfloat16)
            x_fp8, x_scale = _manual_fp8_rowwise_quantize(x)
            w_fp8, w_scale = _manual_fp8_rowwise_quantize(w_hp.view(-1, w_hp.shape[-1]))
            w_fp8 = w_fp8.view_as(w_hp)
            w_fp8 = _make_grouped_mm_rhs_column_major(w_fp8)
            w_scale = w_scale.view(w_hp.shape[0], w_hp.shape[1])
            offs = torch.tensor([16], device=device, dtype=torch.int32)
            torch._scaled_grouped_mm(
                x_fp8.contiguous(),
                w_fp8,
                x_scale.contiguous(),
                w_scale.contiguous(),
                offs=offs,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            torch.cuda.synchronize(device)
        return True
    except Exception:
        return False


# Keyed per device: with a multi-GPU device_map, operands may not live on current_device().
_TORCH_SCALED_GROUPED_MM_SUPPORTED_BY_DEVICE = {}


def _check_torch_scaled_grouped_mm_supported(device=None):
    if _TORCH_SCALED_GROUPED_MM_SUPPORTED is not None:
        return _TORCH_SCALED_GROUPED_MM_SUPPORTED

    if not _TORCH_SCALED_GROUPED_MM_AVAILABLE:
        return False
    if not torch.cuda.is_available():
        return False
    if device is not None:
        device = torch.device(device)
        if device.type != "cuda":
            return False
        device_index = device.index if device.index is not None else torch.cuda.current_device()
    else:
        device_index = torch.cuda.current_device()

    supported = _TORCH_SCALED_GROUPED_MM_SUPPORTED_BY_DEVICE.get(device_index)
    if supported is not None:
        return supported

    # Hopper only: on SM100 the probe passes but real MoE kernels poison the CUDA context.
    major, _minor = torch.cuda.get_device_capability(device_index)
    if major != 9:
        supported = False
    # Opt-in until validated end to end on Hopper.
    elif os.environ.get("UNSLOTH_FP8_SCALED_GROUPED_MM", "0") != "1":
        supported = False
    else:
        supported = _probe_torch_scaled_grouped_mm(device_index)
    _TORCH_SCALED_GROUPED_MM_SUPPORTED_BY_DEVICE[device_index] = supported
    return supported


def _slice_fp8_quant_state(weight: torch.Tensor, quant_state, expert_idx: int):
    if quant_state is None or not isinstance(quant_state, torch.Tensor):
        return quant_state

    if quant_state.numel() == 1:
        sliced = quant_state
    elif quant_state.shape[0] == weight.shape[0]:
        sliced = quant_state[expert_idx]
    elif quant_state.shape[0] % weight.shape[0] == 0:
        chunk_size = quant_state.shape[0] // weight.shape[0]
        start = expert_idx * chunk_size
        end = start + chunk_size
        sliced = quant_state[start:end]
    else:
        return None

    block_size = getattr(weight, "block_size", None) or getattr(quant_state, "block_size", None)
    if block_size is not None:
        _try_attach_block_size(sliced, block_size)
    return sliced


# Triton refuses tensors above this numel; fallback for when Triton's own value is unreadable.
_TRITON_MAX_TENSOR_NUMEL = 1048576

_TRITON_MAX_TENSOR_NUMEL_RESOLVED = None


def _triton_max_tensor_numel():
    global _TRITON_MAX_TENSOR_NUMEL_RESOLVED
    if _TRITON_MAX_TENSOR_NUMEL_RESOLVED is None:
        import importlib

        resolved = _TRITON_MAX_TENSOR_NUMEL
        for module_name in ("triton.language", "triton._utils"):
            try:
                value = getattr(
                    importlib.import_module(module_name), "TRITON_MAX_TENSOR_NUMEL", None
                )
            except Exception:
                continue
            # bool is an int, and unsloth's Triton stub hands back placeholders.
            if type(value) is int and value > 0:
                resolved = value
                break
        _TRITON_MAX_TENSOR_NUMEL_RESOLVED = resolved
    return _TRITON_MAX_TENSOR_NUMEL_RESOLVED


def _ceil_div(a, b):
    return (a + b - 1) // b


def _dequantize_expert_slice(
    expert_weight: torch.Tensor,
    expert_quant_state,
    target_dtype: torch.dtype,
    quant_kind=None,
) -> Optional[torch.Tensor]:
    if expert_weight.dtype != torch.float8_e4m3fn:
        return expert_weight.to(target_dtype)

    if expert_quant_state is None:
        return expert_weight.to(target_dtype)

    # `weight_scale_inv` is already the dequant multiplier (w = q * s).
    s = expert_quant_state
    if not isinstance(s, torch.Tensor):
        return expert_weight.to(target_dtype)

    w = expert_weight.to(target_dtype)
    # FP16 flushes small scales: multiply in FP32, mul_ rounds once into w.
    scale_dtype = torch.float32 if target_dtype == torch.float16 else target_dtype

    if s.numel() == 1:
        return w.mul_(s.view(1, 1).to(scale_dtype))

    if s.ndim == 1:
        s = s.view(-1, 1)

    block_size = getattr(expert_weight, "block_size", None) or getattr(s, "block_size", None)
    # A one-column block grid is not a per-row scale: its last row block can be partial.
    one_block_column = (
        block_size is not None and len(block_size) == 2
        and s.ndim == 2 and s.shape[1] == 1 and s.shape[0] > 1
        and int(block_size[0]) > 0 and int(block_size[1]) > 0
        and _ceil_div(w.shape[0], int(block_size[0])) == s.shape[0]
        and w.shape[1] <= int(block_size[1])
    )

    # Per-row scale: (m, 1)
    if s.ndim == 2 and s.shape[1] == 1 and not one_block_column:
        # Per-sub-projection scales, e.g. 2 scales for a stacked gate+up weight.
        if (
            s.shape[0] > 1
            and s.shape[0] < w.shape[0]
            and w.shape[0] % s.shape[0] == 0
        ):
            repeat_factor = w.shape[0] // s.shape[0]
            s = s.repeat_interleave(repeat_factor, dim=0)

        if w.shape[0] == s.shape[0]:
            return w.mul_(s.to(scale_dtype))
        elif w.shape[1] == s.shape[0]:
            return w.t().mul_(s.to(scale_dtype)).t()
        return w.mul_(s.to(scale_dtype))

    # Block scale: (ceil(m/bm), ceil(n/bn))
    if s.ndim == 2:
        M, N = w.shape
        p, q = s.shape

        if block_size is not None and len(block_size) == 2:
            bm, bn = block_size
            if _ceil_div(M, bm) != p or _ceil_div(N, bn) != q:  # scale transposed?
                if _ceil_div(M, bm) == q and _ceil_div(N, bn) == p:
                    s = s.T.contiguous()
                    p, q = s.shape
                else:
                    return expert_weight.to(target_dtype)
        else:
            bm = _ceil_div(M, p)
            bn = _ceil_div(N, q)

        s_expanded = s.to(scale_dtype).repeat_interleave(bm, dim=0)[:M].repeat_interleave(bn, dim=1)[:, :N]
        return w.mul_(s_expanded)

    return expert_weight.to(target_dtype)


def _expert_scale_block(weight, scale, M, N, p, q, gate_up_row_floor = False):
    """Block size of a (E, p, q) scale grid over (E, M, N) weights; p, q > 0."""
    # The grid counts partial tiles, so a declared block size wins, but only when it explains the grid.
    bm, bn = _ceil_div(M, p), _ceil_div(N, q)
    block = getattr(weight, "block_size", None) or getattr(scale, "block_size", None)
    if block is None or len(block) != 2:
        return bm, bn
    tag_bm, tag_bn = int(block[0]), int(block[1])
    if tag_bm <= 0 or tag_bn <= 0 or _ceil_div(N, tag_bn) != q:
        return bm, bn
    row_tiles = _ceil_div(M, tag_bm)
    if row_tiles == p:
        return tag_bm, tag_bn
    if gate_up_row_floor and p == 2 and row_tiles == 1 and M % 2 == 0:
        return M // 2, tag_bn
    # Rows that fit two concatenated gate/up halves still vouch for the tag's columns.
    if gate_up_row_floor and M % 2 == 0 and p % 2 == 0 and 2 * _ceil_div(M // 2, tag_bm) == p:
        return bm, tag_bn
    return bm, bn


# Budget for one chunk's temporaries in the block-scaled vectorized dequant.
_VECTORIZED_DEQUANT_CHUNK_BYTES = 256 * 1024 * 1024

def _dequantize_full_expert_weights_vectorized(weight: torch.Tensor, quant_state, target_dtype: torch.dtype,) -> Optional[torch.Tensor]:
    if weight.ndim != 3 or weight.dtype != torch.float8_e4m3fn:
        return None
    if quant_state is None or not isinstance(quant_state, torch.Tensor):
        return weight.to(target_dtype)

    E, M, N = weight.shape
    s = quant_state

    # FP16 flushes small scales: multiply in FP32 and round once into the target dtype.
    scale_dtype = torch.float32 if target_dtype == torch.float16 else target_dtype

    if s.numel() == 1:
        return weight.to(target_dtype).mul_(s.to(scale_dtype).view(1, 1, 1))

    # 3D block scales: (E, ceil(M/bm), ceil(N/bn))
    if s.ndim == 3 and s.shape[0] == E:
        p, q = s.shape[1], s.shape[2]
        if p == 1 and q == 1:
            return weight.to(target_dtype).mul_(s.to(scale_dtype))
        if p == 0 or q == 0:
            return None
        bm, bn = _expert_scale_block(weight, s, M, N, p, q, gate_up_row_floor = True)
        # Untracked: match Triton's FP32 product. Keyed on requires_grad so checkpoint forward and replay agree.
        tracked = weight.requires_grad or s.requires_grad
        if tracked:
            block_scale_dtype = scale_dtype
        else:
            block_scale_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
        # Chunk over experts: whole-stack expansion peaked at 3x the dequantized size.
        scale_bytes = torch.finfo(block_scale_dtype).bits // 8
        # Converted weight + expanded scale, plus the FP32 copies a CPU mixed-dtype mul_ makes.
        per_expert = M * N * (torch.finfo(target_dtype).bits // 8 + scale_bytes + (0 if tracked or target_dtype == block_scale_dtype else 2 * scale_bytes))
        step = max(1, _VECTORIZED_DEQUANT_CHUNK_BYTES // max(per_expert, 1))
        # Slicing a trainable FP8 bank per chunk yields FP8 slice grads, which autograd cannot add.
        cast_weight = torch.is_grad_enabled() and step < E and weight.requires_grad
        out = weight.to(target_dtype) if cast_weight else torch.empty((E, M, N), dtype=target_dtype, device=weight.device)
        if not tracked and M == p * bm and N == q * bn:
            # Broadcast over complete tiles without expanding the scale grid.
            # Keep the original gradient reduction order for trainable inputs.
            for e0 in range(0, E, step):
                e1 = min(E, e0 + step)
                chunk = out[e0:e1].copy_(weight[e0:e1])
                scales = s[e0:e1].to(block_scale_dtype)
                chunk.view(e1 - e0, p, bm, q, bn).mul_(scales[:, :, None, :, None])
            return out
        for e0 in range(0, E, step):
            e1 = min(E, e0 + step)
            s_expanded = (
                s[e0:e1].to(block_scale_dtype)
                .repeat_interleave(bm, dim=1)[:, :M, :]
                .repeat_interleave(bn, dim=2)[:, :, :N]
            )
            # In place, not mul(out=): autograd rejects out= when the scale requires grad.
            if cast_weight:
                out[e0:e1].mul_(s_expanded)
            else:
                out[e0:e1].copy_(weight[e0:e1]).mul_(s_expanded)
        return out

    # Only materialize a bank for a layout this path handles. A scale per
    # expert (E,) can fall through to the per-expert loop.
    # 2D per-row scales: (E, M) or (E, 1)
    if s.ndim == 2 and s.shape[0] == E:
        if s.shape[1] == 1:
            return weight.to(target_dtype).mul_(s.to(scale_dtype).unsqueeze(-1))
        if s.shape[1] == M:
            return weight.to(target_dtype).mul_(s.to(scale_dtype).unsqueeze(-1))
        if s.shape[1] == N:
            return weight.to(target_dtype).mul_(s.to(scale_dtype).unsqueeze(1))

    # 1D scale shared across experts: (M,) or (N,)
    if s.ndim == 1:
        if s.shape[0] == M:
            return weight.to(target_dtype).mul_(s.to(scale_dtype).view(1, -1, 1))
        if s.shape[0] == N:
            return weight.to(target_dtype).mul_(s.to(scale_dtype).view(1, 1, -1))

    return None


_TRITON_DEQUANT_DEVICES = ("cuda", "xpu")


def _dequantize_full_expert_weights_unsloth(weight, scale, target_dtype):
    """weight (E, M, N), scale (E, ceil(M/bm), ceil(N/bn)); returns None if the layout does not match."""
    if weight.ndim != 3 or weight.dtype != torch.float8_e4m3fn:
        return None
    if not isinstance(scale, torch.Tensor) or scale.ndim != 3 or scale.shape[0] != weight.shape[0]:
        return None
    # Triton has no CPU driver, so launching the kernel on CPU weights would raise.
    if weight.device.type not in _TRITON_DEQUANT_DEVICES:
        return None
    try:
        from unsloth.kernels.fp8 import weight_dequant_block
    except ImportError:
        return None
    try:
        from unsloth.kernels.fp8 import _fp8_kernel_unsupported
    except ImportError:
        _fp8_kernel_unsupported = None
    # fp8e4nv does not compile on pre-sm89 CUDA, nor on most AMD archs with triton < 3.5.
    if _fp8_kernel_unsupported is not None and _fp8_kernel_unsupported(weight):
        return None

    E, M, N = weight.shape
    p, q = scale.shape[1], scale.shape[2]
    if p == 0 or q == 0:
        return None
    bm, bn = _expert_scale_block(weight, scale, M, N, p, q)
    if bm != bn or bm & (bm - 1):
        # weight_dequant_block uses one BLOCK_SIZE for both axes, and tl.arange needs a power of two;
        # fall through to caller.
        return None
    if bm * bn > _triton_max_tensor_numel():
        # The BLOCK_SIZE x BLOCK_SIZE tile would exceed Triton's max tensor numel, e.g. with per-tensor scales.
        return None

    # With M == p*bm, experts flatten to (E*M, N) for one kernel call; scale rows still match the row index.
    if M == p * bm and weight.is_contiguous() and scale.is_contiguous():
        w_flat = weight.view(E * M, N)
        s_flat = scale.view(E * p, q).to(torch.float32).contiguous()
        out_flat = weight_dequant_block(w_flat, s_flat, block_size=bm, dtype=target_dtype)
        return out_flat.view(E, M, N)

    out = torch.empty((E, M, N), dtype=target_dtype, device=weight.device)
    for e in range(E):
        out[e] = weight_dequant_block(
            weight[e].contiguous(),
            scale[e].contiguous().to(torch.float32),
            block_size=bm,
            dtype=target_dtype,
        )
    return out


# E2M1 values, low nibble first, matching transformers' finegrained_fp8 FP4 packing.
_FP4_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_FP4_EXPERT_CHUNK = 16


_FP4_PACKED_DTYPES = frozenset(
    dtype for dtype in (torch.int8, getattr(torch, "float4_e2m1fn_x2", None)) if dtype is not None
)


def _is_fp4_packed_tensor(tensor) -> bool:
    return isinstance(tensor, torch.Tensor) and tensor.dtype in _FP4_PACKED_DTYPES


def _fp4_pair_table(target_dtype, device):
    values = torch.tensor(_FP4_E2M1_VALUES, dtype = torch.float32, device = device)
    codes = torch.arange(256, dtype = torch.int64, device = device)
    return torch.stack([values[codes & 0xF], values[(codes >> 4) & 0xF]], dim = -1).to(target_dtype)


def _fp4_scale_to_float(scale: torch.Tensor) -> torch.Tensor:
    if scale.dtype == torch.uint8:
        return (scale.to(torch.float32) - 127.0).exp2()
    return scale.to(torch.float32)


def _fp4_dequant_whole_stack(packed_u8, scale_f, values, target_dtype):
    E, M, K_packed = packed_u8.shape
    G = scale_f.shape[-1]
    lo = values[(packed_u8 & 0xF).to(torch.int32)]
    hi = values[(packed_u8 >> 4).to(torch.int32)]
    pairs = torch.stack((lo, hi), dim = -1).view(E, M, G, (2 * K_packed) // G)
    return (pairs * scale_f.unsqueeze(-1)).to(target_dtype).view(E, M, 2 * K_packed)


# dynamic=False (automatic-dynamic was slower); shapes capped per device to bound recompiles.
_FP4_COMPILED = {}
_FP4_COMPILED_SHAPES = {}
_FP4_COMPILED_MAX_SHAPES = 6


def _fp4_compiled_for(device):
    compiled = _FP4_COMPILED.get(device)
    if compiled is None:
        body = _fp4_dequant_whole_stack
        body = types.FunctionType(body.__code__.replace(), body.__globals__, body.__name__)
        compiled = _FP4_COMPILED[device] = torch.compile(body, fullgraph = True, dynamic = False)
    return compiled


def _dequantize_fp4_compiled(weight, scale_f, target_dtype):
    device = weight.device
    if _FP4_COMPILED.get(device) is False or device.type not in ("cuda", "xpu") or not weight.is_contiguous():
        return None
    shapes = _FP4_COMPILED_SHAPES.setdefault(device, set())
    key = (tuple(weight.shape), scale_f.shape[-1], target_dtype)
    if key not in shapes and len(shapes) >= _FP4_COMPILED_MAX_SHAPES:
        return None
    from .common import UNSLOTH_COMPILE_DISABLE
    if UNSLOTH_COMPILE_DISABLE:
        return None
    try:
        values = torch.tensor(_FP4_E2M1_VALUES, dtype = torch.float32, device = device)
        with torch.no_grad():
            out = _fp4_compiled_for(device)(weight.view(torch.uint8), scale_f.contiguous(), values, target_dtype)
    except out_of_memory_errors():
        raise
    except Exception as exc:
        _FP4_COMPILED[device] = False
        logger.info(f"Unsloth: compiled FP4 expert dequant unavailable ({type(exc).__name__}); using the eager path.")
        return None
    shapes.add(key)
    return out


def _dequantize_full_expert_weights_fp4(weight: torch.Tensor, scale, target_dtype: torch.dtype):
    """(E, M, K // 2) packed -> (E, M, K); eager fallback chunks experts to bound int index memory."""
    if weight.ndim != 3 or not _is_fp4_packed_tensor(weight):
        return None
    if not isinstance(scale, torch.Tensor) or scale.ndim != 3 or scale.shape[0] != weight.shape[0]:
        return None
    E, M, K_packed = weight.shape
    K = 2 * K_packed
    if scale.shape[1] != M or K % scale.shape[2] != 0:
        return None
    group = K // scale.shape[2]
    scale_f = _fp4_scale_to_float(scale)
    out = _dequantize_fp4_compiled(weight, scale_f, target_dtype)
    if out is not None:
        return out
    # Multiply in fp32 and cast once, as transformers does; bf16 scales would round twice.
    table = _fp4_pair_table(torch.float32, weight.device)
    out = torch.empty(E, M, K, dtype = target_dtype, device = weight.device)
    for start in range(0, E, _FP4_EXPERT_CHUNK):
        stop = min(start + _FP4_EXPERT_CHUNK, E)
        codes = weight[start:stop].contiguous().view(torch.uint8).to(torch.int32)
        values = F.embedding(codes.view(-1), table).view(stop - start, M, K)
        if scale_f.requires_grad:
            values.mul_(scale_f[start:stop].repeat_interleave(group, dim = -1))
        else:
            values.view(stop - start, M, scale.shape[2], group).mul_(scale_f[start:stop].unsqueeze(-1))
        out[start:stop] = values
        del values, codes
    return out


def _dequantize_full_expert_weights(weight: torch.Tensor, quant_state, target_dtype: torch.dtype, quant_kind=None):
    if weight.ndim != 3:
        return None

    result = _dequantize_full_expert_weights_fp4(weight, quant_state, target_dtype)
    if result is not None:
        return result

    block_size = getattr(weight, "block_size", None)
    if block_size is not None and quant_state is not None:
        _try_attach_block_size(quant_state, block_size)
        _try_attach_block_size(weight, block_size)

    result = _dequantize_full_expert_weights_unsloth(weight, quant_state, target_dtype)
    if result is not None:
        return result

    result = _dequantize_full_expert_weights_vectorized(weight, quant_state, target_dtype)
    if result is not None:
        return result

    # Per-expert loop: reachable only for a 2-D scale with an explicit block_size.
    if (
        not isinstance(quant_state, torch.Tensor)
        or quant_state.ndim != 2
        or block_size is None
    ):
        return None
    dequantized = []
    for expert_idx in range(weight.shape[0]):
        expert_weight = weight[expert_idx].contiguous()
        _try_attach_block_size(expert_weight, block_size)
        expert_quant_state = _slice_fp8_quant_state(weight, quant_state, expert_idx)
        expert_dequant = _dequantize_expert_slice(expert_weight, expert_quant_state, target_dtype, quant_kind=quant_kind)
        if expert_dequant is None:
            return None
        dequantized.append(expert_dequant)
    return torch.stack(dequantized, dim=0)


def _make_grouped_mm_rhs_column_major(weight: torch.Tensor) -> torch.Tensor:
    # Same (E, K, N) shape, column-major strides, as _scaled_grouped_mm requires of mat_b.
    return weight.mT.contiguous().mT


def _try_attach_block_size(tensor, block_size):
    """Attach block_size, ignoring failures (e.g. read-only Tensor subclasses)."""
    try:
        setattr(tensor, "block_size", block_size)
    except Exception:
        pass


def _get_moe_weight_and_quant_info(experts_module, param_name: str):
    # FP8-aware unwrap returns the raw FP8 tensor, not a bf16-merged ParamWrapper value.
    weight = _unwrap_param_attr(experts_module, param_name)
    if weight is None:
        weight = getattr(experts_module, param_name, None)
    param = getattr(experts_module, param_name, None)
    quant_state = getattr(weight, "quant_state", None) if weight is not None else None
    quant_kind = "quant_state" if quant_state is not None else None

    if quant_state is None:
        quant_state = getattr(experts_module, f"{param_name}_weight_scale_inv", None)
        if quant_state is not None:
            quant_kind = "weight_scale_inv"
        else:
            quant_state = getattr(experts_module, f"{param_name}_weight_scale", None)
            if quant_state is not None:
                quant_kind = "weight_scale"
        if quant_state is None:
            quant_state = getattr(experts_module, f"{param_name}_scale_inv", None)
            if quant_state is not None:
                quant_kind = "weight_scale_inv"
            else:
                quant_state = getattr(experts_module, f"{param_name}_scale", None)
                if quant_state is not None:
                    quant_kind = "weight_scale"

    block_size = getattr(param, "block_size", None)
    if block_size is None:
        block_size = getattr(experts_module, f"{param_name}_block_size", None)
    if block_size is None:
        # FP8Experts stores block_size on the module itself
        block_size = getattr(experts_module, "block_size", None)
    if block_size is not None:
        _try_attach_block_size(weight, block_size)
        if quant_state is not None:
            _try_attach_block_size(quant_state, block_size)
    return weight, quant_state, quant_kind


def _extract_scaled_grouped_mm_weight_scale(original_weight, processed_weight, quant_state, quant_kind):
    if quant_state is None or not isinstance(quant_state, torch.Tensor):
        return None
    if quant_kind == "quant_state":
        return None
    if getattr(original_weight, "block_size", None) is not None:
        return None
    if getattr(quant_state, "block_size", None) is not None:
        return None

    scale = quant_state
    if scale.ndim == 0:
        scale = scale.view(1, 1).expand(processed_weight.shape[0], processed_weight.shape[-1])
    elif scale.ndim == 1:
        if scale.shape[0] != processed_weight.shape[-1]:
            return None
        scale = scale.view(1, -1).expand(processed_weight.shape[0], -1)
    elif scale.ndim == 3:
        if scale.shape[1] == 1:
            scale = scale.squeeze(1)
        elif scale.shape[2] == 1:
            scale = scale.squeeze(2)
        else:
            return None
    elif scale.ndim != 2:
        return None

    if scale.ndim != 2:
        return None
    if scale.shape[0] != processed_weight.shape[0] or scale.shape[1] != processed_weight.shape[-1]:
        return None

    # `weight_scale_inv` is already the dequant multiplier (w = q * s), like `weight_scale`.
    return scale.to(torch.float32).contiguous()


def _prepare_scaled_grouped_mm_weight(experts_module, param_name: str, proj_type: str, hidden_dim: int, model_type=None):
    from .moe_utils import preprocess_weight

    weight, quant_state, quant_kind = _get_moe_weight_and_quant_info(experts_module, param_name)
    if not _is_float8_tensor(weight):
        return None
    processed_weight = preprocess_weight(weight, proj_type, hidden_dim, model_type, experts_module=experts_module)
    processed_weight = _make_grouped_mm_rhs_column_major(processed_weight)
    scale = _extract_scaled_grouped_mm_weight_scale(weight, processed_weight, quant_state, quant_kind)
    if scale is None:
        return None
    return processed_weight, scale


def _manual_fp8_rowwise_quantize(inputs: torch.Tensor):
    inputs_fp32 = inputs.to(torch.float32)
    max_fp8 = torch.finfo(torch.float8_e4m3fn).max
    amax = inputs_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    quant_scale = max_fp8 / amax
    quantized = (inputs_fp32 * quant_scale).to(torch.float8_e4m3fn)
    decode_scale = quant_scale.reciprocal().squeeze(-1).to(torch.float32)
    return quantized.contiguous(), decode_scale.contiguous()


def _moe_separated_lora_delta(lora_data, permuted_input, offsets, out_dtype):
    """Must mirror the inline LoRA path in moe_utils.forward_native_grouped_mm."""
    if lora_data is None:
        return None
    first_weight, second_weight, scaling = lora_data[:3]
    first_weight = first_weight.to(permuted_input.dtype).contiguous()
    second_weight = second_weight.to(permuted_input.dtype).contiguous()
    lora_out = torch._grouped_mm(permuted_input, first_weight, offs=offsets).contiguous()
    # grouped_mm requires the trailing dim to be a multiple of 8.
    if second_weight.shape[-1] % 8 != 0:
        pad_size = 8 - (second_weight.shape[-1] % 8)
        padded = F.pad(second_weight, (0, pad_size)).contiguous()
        lora_delta = torch._grouped_mm(lora_out, padded, offs=offsets)[:, :-pad_size]
    else:
        lora_delta = torch._grouped_mm(lora_out, second_weight, offs=offsets)
    return (lora_delta * scaling).to(out_dtype)


def _expand_grouped_bias(bias, num_tokens_per_expert):
    """Expand (E, out_dim) to (total_tokens, out_dim), matching grouped_mm's permuted-input layout."""
    num_repeats = num_tokens_per_expert.to(bias.device)
    return bias.repeat_interleave(num_repeats, dim=0)


def _forward_scaled_grouped_mm_fp8(self, hidden_states, top_k_index, top_k_weights):
    if not _check_torch_scaled_grouped_mm_supported(hidden_states.device):
        return None
    # _scaled_grouped_mm has no backward, and GC's no_grad forward must match the dequant recompute.
    if torch.is_grad_enabled() or self.training:
        return None
    if not hasattr(self, "gate_up_proj") or not hasattr(self, "down_proj"):
        return None

    is_2d_input = hidden_states.dim() == 2
    if is_2d_input:
        sequence_length, hidden_dim = hidden_states.shape
        batch_size = 1
    else:
        batch_size, sequence_length, hidden_dim = hidden_states.shape

    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.view(-1, hidden_dim)
    from .moe_utils import gather_routed_rows, moe_routing_sort
    num_tokens_per_expert, sorted_indices, offsets = moe_routing_sort(top_k_index, self.num_experts)
    permuted_input = gather_routed_rows(hidden_states, sorted_indices, top_k_index.shape[-1])
    from .moe_utils import (
        _should_use_separated_lora,
        combine_permuted_moe_outputs,
        take_moe_lora_stash,
    )
    use_separated_lora = _should_use_separated_lora()
    model_type = getattr(self, "_unsloth_model_type", None)

    gate_up_prepared = _prepare_scaled_grouped_mm_weight(self, "gate_up_proj", "gate_up", hidden_dim, model_type)
    down_prepared = _prepare_scaled_grouped_mm_weight(self, "down_proj", "down", hidden_dim, model_type)
    if gate_up_prepared is None or down_prepared is None:
        return None
    gate_up_weight, gate_up_scale = gate_up_prepared
    down_weight, down_scale = down_prepared

    target_dtype = _get_fp8_dequant_target_dtype(permuted_input)
    permuted_input_fp8, input_scale = _manual_fp8_rowwise_quantize(permuted_input.to(target_dtype))
    mm1_out = torch._scaled_grouped_mm(
        permuted_input_fp8,
        gate_up_weight,
        input_scale,
        gate_up_scale,
        offs=offsets,
        out_dtype=target_dtype,
        use_fast_accum=True,
    )

    gate_up_lora = take_moe_lora_stash(self, "gate_up_proj") if use_separated_lora else None
    gate_up_delta = _moe_separated_lora_delta(gate_up_lora, permuted_input, offsets, mm1_out.dtype)
    if gate_up_delta is not None:
        mm1_out = mm1_out + gate_up_delta
    if hasattr(self, "gate_up_proj_bias") and self.gate_up_proj_bias is not None:
        bias_expanded = _expand_grouped_bias(self.gate_up_proj_bias, num_tokens_per_expert)
        mm1_out = mm1_out + bias_expanded.to(mm1_out.dtype)

    if getattr(self, "_unsloth_own_apply_gate", False):
        inter = self._apply_gate(mm1_out)
    elif "GptOssExperts" in self.__class__.__name__:
        gate = mm1_out[..., ::2]
        up = mm1_out[..., 1::2]
        limit = getattr(self, "limit", 7.0)
        alpha = getattr(self, "alpha", 1.702)
        gate = gate.clamp(min=None, max=limit)
        up = up.clamp(min=-limit, max=limit)
        inter = (up + 1.0) * (gate * torch.sigmoid(gate * alpha))
    else:
        gate, up = mm1_out.chunk(2, dim=-1)
        inter = F.silu(gate) * up

    inter_fp8, inter_scale = _manual_fp8_rowwise_quantize(inter)
    mm2_out = torch._scaled_grouped_mm(
        inter_fp8,
        down_weight,
        inter_scale,
        down_scale,
        offs=offsets,
        out_dtype=mm1_out.dtype,
        use_fast_accum=True,
    )

    down_lora = take_moe_lora_stash(self, "down_proj") if use_separated_lora else None
    down_delta = _moe_separated_lora_delta(down_lora, inter, offsets, mm2_out.dtype)
    if down_delta is not None:
        mm2_out = mm2_out + down_delta
    if hasattr(self, "down_proj_bias") and self.down_proj_bias is not None:
        bias_expanded = _expand_grouped_bias(self.down_proj_bias, num_tokens_per_expert).to(mm2_out.device)
        mm2_out = mm2_out + bias_expanded.to(mm2_out.dtype)

    flat_weights = top_k_weights.view(-1)
    permuted_weights = flat_weights[sorted_indices]
    mm2_out = mm2_out * permuted_weights.unsqueeze(-1)
    # See combine_permuted_moe_outputs for why this is not an index_add_.
    final_hidden_states = combine_permuted_moe_outputs(
        mm2_out,
        sorted_indices,
        batch_size * sequence_length,
        top_k_index.shape[-1],
        out_dtype = input_dtype,
    )
    if is_2d_input:
        return final_hidden_states
    return final_hidden_states.view(batch_size, sequence_length, hidden_dim)


def _moe_uses_fp8_expert_weights(self) -> bool:
    if not hasattr(self, "gate_up_proj") or not hasattr(self, "down_proj"):
        return False
    for name in ("gate_up_proj", "down_proj"):
        if _is_float8_tensor(_unwrap_param_attr(self, name)):
            return True
    return False


def _unwrap_param_attr(module, name):
    obj = getattr(module, name, None)
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj
    # Call get_param() before walking base_layer, which points to the experts module, not the tensor.
    while hasattr(obj, "get_param") and callable(obj.get_param):
        try:
            inner = obj.get_param()
        except Exception:
            break
        if isinstance(inner, torch.Tensor):
            return inner
        if inner is obj:
            break
        obj = inner
    seen = set()
    while hasattr(obj, "base_layer") and id(obj) not in seen:
        seen.add(id(obj))
        base = obj.base_layer
        if hasattr(base, name) and isinstance(getattr(base, name), torch.Tensor):
            return getattr(base, name)
        obj = base
    return None


def _slice_fp8_linear_quant_state(experts_module, param_name: str, expert_idx: int):
    weight, quant_state, quant_kind = _get_moe_weight_and_quant_info(experts_module, param_name)
    expert_quant_state = _slice_fp8_quant_state(weight, quant_state, expert_idx)
    if not isinstance(expert_quant_state, torch.Tensor):
        return expert_quant_state
    # fp8_linear multiplies by the scale, and `weight_scale_inv` is that multiplier.
    if expert_quant_state.ndim == 1:
        expert_quant_state = expert_quant_state.view(-1, 1)
    return expert_quant_state


def _forward_native_fp8_expert_loop(self, hidden_states, top_k_index, top_k_weights):
    # This path ignores the LoRA stash, so it refuses rather than train silently without LoRA.
    from .moe_utils import take_moe_lora_stash
    if (
        take_moe_lora_stash(self, "gate_up_proj") is not None
        or take_moe_lora_stash(self, "down_proj") is not None
    ):
        raise RuntimeError(
            "Unsloth: MoE FP8 fell through to the per-expert fp8_linear "
            "fallback while LoRA adapters are attached. This path does not "
            "apply the separated LoRA delta and would silently train without "
            "it. Install unsloth.kernels.fp8 (or a torch with "
            "_scaled_grouped_mm support, or a working FP8 dequant) so a "
            "LoRA-aware backend can be selected."
        )
    try:
        from unsloth.kernels.fp8 import fp8_linear
    except ImportError:
        fp8_linear = None

    original_shape = hidden_states.shape
    hidden_dim = hidden_states.shape[-1]
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.view(-1, hidden_dim)
    top_k_index = top_k_index.view(-1, top_k_index.shape[-1])
    top_k_weights = top_k_weights.view(-1, top_k_weights.shape[-1])
    # Unsloth's native DeepSeek-V4.1 experts sum gate and routed output in fp32, as their own forward does.
    fp32_reference = bool(getattr(type(self), "_unsloth_moe_fp32_reference", False))
    accum_dtype = torch.float32 if fp32_reference else input_dtype
    final_hidden_states = torch.zeros_like(hidden_states, dtype = accum_dtype)

    gate_up_weight, _, _ = _get_moe_weight_and_quant_info(self, "gate_up_proj")
    down_weight, _, _ = _get_moe_weight_and_quant_info(self, "down_proj")

    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    gate_up_bias = getattr(self, "gate_up_proj_bias", None)
    down_bias = getattr(self, "down_proj_bias", None)

    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue

        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]

        expert_gate_up = gate_up_weight[expert_idx]
        gate_up_qstate = _slice_fp8_linear_quant_state(self, "gate_up_proj", expert_idx)
        gate_up_bias_expert = None if gate_up_bias is None else gate_up_bias[expert_idx]
        if _is_float8_tensor(expert_gate_up) and fp8_linear is not None:
            gate_up_out = fp8_linear(current_state, expert_gate_up, gate_up_qstate, gate_up_bias_expert)
        elif _is_float8_tensor(expert_gate_up):
            target_dtype = _get_fp8_dequant_target_dtype(current_state)
            expert_dequant = _dequantize_expert_slice(expert_gate_up, gate_up_qstate, target_dtype)
            gate_up_out = F.linear(
                current_state.to(target_dtype), expert_dequant,
                None if gate_up_bias_expert is None else gate_up_bias_expert.to(target_dtype),
            )
        else:
            gate_up_out = F.linear(current_state, expert_gate_up, gate_up_bias_expert)

        if getattr(self, "_unsloth_own_apply_gate", False):
            if fp32_reference:
                current_hidden_states = self._apply_gate(gate_up_out.float()).to(gate_up_out.dtype)
            else:
                current_hidden_states = self._apply_gate(gate_up_out)
        elif "GptOssExperts" in self.__class__.__name__:
            gate = gate_up_out[..., ::2]
            up = gate_up_out[..., 1::2]
            limit = getattr(self, "limit", 7.0)
            alpha = getattr(self, "alpha", 1.702)
            gate = gate.clamp(min=None, max=limit)
            up = up.clamp(min=-limit, max=limit)
            current_hidden_states = (up + 1.0) * (gate * torch.sigmoid(gate * alpha))
        else:
            gate, up = gate_up_out.chunk(2, dim=-1)
            act_fn = getattr(self, "act_fn", None)
            if act_fn is None:
                act_fn = F.silu
            current_hidden_states = act_fn(gate) * up

        expert_down = down_weight[expert_idx]
        down_qstate = _slice_fp8_linear_quant_state(self, "down_proj", expert_idx)
        down_bias_expert = None if down_bias is None else down_bias[expert_idx]
        if _is_float8_tensor(expert_down) and fp8_linear is not None:
            current_hidden_states = fp8_linear(
                current_hidden_states,
                expert_down,
                down_qstate,
                down_bias_expert,
            )
        elif _is_float8_tensor(expert_down):
            target_dtype = _get_fp8_dequant_target_dtype(current_hidden_states)
            expert_dequant = _dequantize_expert_slice(expert_down, down_qstate, target_dtype)
            current_hidden_states = F.linear(
                current_hidden_states.to(target_dtype), expert_dequant,
                None if down_bias_expert is None else down_bias_expert.to(target_dtype),
            )
        else:
            current_hidden_states = F.linear(current_hidden_states, expert_down, down_bias_expert)

        routing_weights = top_k_weights[token_idx, top_k_pos, None]
        if fp32_reference:
            current_hidden_states, routing_weights = current_hidden_states.float(), routing_weights.float()
        current_hidden_states = current_hidden_states * routing_weights
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(accum_dtype))

    return final_hidden_states.to(input_dtype).view(original_shape)


def _measured_as_kept_layer():
    try:
        from unsloth_zoo.gradient_checkpointing import measured_as_kept_layer
        return measured_as_kept_layer()
    except Exception:
        return False


def _release_dequantized_banks_until_backward(output, inputs, banks):
    """Frees frozen experts' BF16 banks after forward; a prehook refills the same storage before backward."""
    if not torch.is_grad_enabled() or not isinstance(output, torch.Tensor) or output.grad_fn is None:
        return
    # A forward inside backward is a checkpoint recompute: releasing would only re-dequantize.
    _graph_task_id = getattr(torch._C, "_current_graph_task_id", None)
    if _graph_task_id is not None and _graph_task_id() != -1 and not _measured_as_kept_layer():
        return
    # Non-reentrant checkpointing recomputes banks, so a refill would hold two; torch < 2.8 cannot detect it.
    _top_hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if _top_hooks is None:
        return
    hooks = _top_hooks(False)
    if hooks is not None and getattr(hooks[0], "__qualname__", "").startswith("_checkpoint_hook"):
        return
    tracked = []
    for dequantized, base, quant, quant_kind in banks:
        if (
            dequantized is None or base is None or getattr(base, "requires_grad", False)
            or dequantized.requires_grad or not dequantized.is_contiguous()
            or dequantized.storage_offset() != 0 or dequantized.data_ptr() == base.data_ptr()
        ):
            continue
        storage = dequantized.untyped_storage()
        tracked.append((dequantized, storage, storage.nbytes(), base, quant, quant_kind))
    if not tracked:
        return

    keep = []  # set once a backward builds a higher-order graph that saves the refilled banks

    def free():
        if keep:
            return
        for _, storage, _, _, _, _ in tracked:
            storage.resize_(0)

    def refill(*args):
        # Grad mode in backward means create_graph=True: the new graph keeps these banks anyway.
        if torch.is_grad_enabled():
            keep.append(True)
        with torch.no_grad():
            for dequantized, storage, nbytes, base, quant, quant_kind in tracked:
                if storage.nbytes() == nbytes:
                    continue
                storage.resize_(nbytes)
                # .data: a fresh version counter, so the refill does not count as an in-place edit
                target = dequantized.data
                # Slices drop the block_size attribute; without it a non-128-aligned dim infers another block.
                block_size = getattr(base, "block_size", None) or getattr(quant, "block_size", None)
                step = max(1, base.shape[0] // 8)  # bounded transient: an eighth of the bank at a time
                for start in range(0, base.shape[0], step):
                    end = min(start + step, base.shape[0])
                    piece_base = base[start:end]
                    # Per-expert scales follow the chunk; scalar / 1-D shared scales do not.
                    expert_indexed = isinstance(quant, torch.Tensor) and quant.ndim >= 2 and quant.shape[0] == base.shape[0]
                    piece_quant = quant[start:end] if expert_indexed else quant
                    if block_size is not None:
                        _try_attach_block_size(piece_base, block_size)
                        if isinstance(piece_quant, torch.Tensor): _try_attach_block_size(piece_quant, block_size)
                    piece = _dequantize_full_expert_weights(piece_base, piece_quant, target.dtype, quant_kind = quant_kind)
                    target[start:end].copy_(piece)
                    del piece
        # Fallback free at backward end: the input hook never runs for frozen / pruned inputs.
        torch.autograd.Variable._execution_engine.queue_callback(free)
        return None

    def release(grad):
        free()
        return None

    input_hooked = isinstance(inputs, torch.Tensor) and inputs.requires_grad
    output.grad_fn.register_prehook(refill)
    if input_hooked:
        inputs.register_hook(release)
    free()


def _fp8_experts_own_gate(module) -> bool:
    if not getattr(module, "has_gate", True) or "GptOss" in type(module).__name__:
        return False
    apply_gate = getattr(type(module), "_apply_gate", None)
    return apply_gate is not None and getattr(apply_gate, "__name__", "") != "_default_apply_gate"


@torch.compiler.disable
def _refuse_fp4_with_an_unapplied_gate(module, gate_up_weight):
    """A custom `_apply_gate` (DeepSeek-V4 clamped SwiGLU) would silently become plain act_fn(gate) * up."""
    if not _is_fp4_packed_tensor(gate_up_weight):
        return
    if "_fp8_experts_own_gate" in globals() or getattr(module, "_unsloth_own_apply_gate", False):
        return
    apply_gate = getattr(type(module), "_apply_gate", None)
    if apply_gate is None or getattr(apply_gate, "__name__", "") == "_default_apply_gate":
        return
    raise NotImplementedError(
        f"Unsloth: {type(module).__name__} stores FP4 experts with its own gate activation "
        "(clamped SwiGLU), which this unsloth_zoo's MoE backends do not apply yet. "
        "Update unsloth_zoo to train it."
    )


def _ue8m0_codes(scale):
    """uint8 e8m0 codes of a ue8m0 / power-of-two scale tensor, else None."""
    scale = scale.detach()  # FP8Experts registers its float8 scales as parameters that require grad
    if getattr(torch, "float8_e8m0fnu", None) is not None and scale.dtype == torch.float8_e8m0fnu:
        return scale.view(torch.uint8)
    if scale.dtype == torch.uint8:
        return scale
    if not scale.dtype.is_floating_point:
        return None
    s = scale.float()
    exponent = torch.round(torch.log2(s))
    if not bool(torch.isfinite(exponent).all()) or not torch.equal(torch.exp2(exponent), s):
        return None
    codes = exponent + 127
    if bool((codes < 0).any()) or bool((codes > 254).any()):
        return None
    return codes.to(torch.uint8)


def _fp4_experts_as_mxfp4(module):
    """Cached Mxfp4ExpertParam views of frozen FP4 experts: int8 (E, M, K / 2), one ue8m0 scale per 32 along K."""
    if os.environ.get("UNSLOTH_FP8_EXPERTS_MXFP4", "1") == "0":
        return None
    try:
        from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam
    except Exception:
        return None
    views = []
    for name in ("gate_up_proj", "down_proj"):
        weight, scale, _ = _get_moe_weight_and_quant_info(module, name)
        if (
            not _is_fp4_packed_tensor(weight) or weight.ndim != 3 or weight.requires_grad
            or not isinstance(scale, torch.Tensor) or scale.ndim != 3
            or weight.device.type != "cuda" or not weight.is_contiguous()
        ):
            return None
        E, M, half_k = weight.shape
        if half_k % 16 or tuple(scale.shape) != (E, M, half_k // 16):
            return None
        cache = module.__dict__.setdefault("_unsloth_fp4_mxfp4_views", {})
        # _version: an in-place copy_ / load_state_dict keeps the storage but must drop converted scale codes.
        key = (name, weight.data_ptr(), scale.data_ptr(), tuple(weight.shape), weight._version, scale._version)
        view = cache.get(key)
        if view is None:
            # Outside inference mode: a view cached by a generate() must still be savable for a later backward.
            with torch.inference_mode(False):
                codes = _ue8m0_codes(scale)
                if codes is None:
                    return None
                view = Mxfp4ExpertParam(
                    weight.detach().view(torch.uint8).view(E, M, half_k // 16, 16),
                    mxfp4_scales = codes.contiguous(),
                    mxfp4_transposed = False,
                    mxfp4_dtype = torch.bfloat16,
                )
            if len(cache) > 4:  # stale storages (a reload)
                cache.clear()
            # Offloaded experts write other rows to the same address without a new _version: a converted copy goes stale.
            if codes.data_ptr() == scale.data_ptr() or not getattr(scale, "_unsloth_routed_rows_only", False):
                cache[key] = view
        views.append(view)
    return tuple(views)


@torch.compiler.disable
def forward_moe_backend_fp8(self, hidden_states, top_k_index, top_k_weights):
    from .moe_utils import (
        select_moe_backend_without_sonic,
        forward_native_grouped_mm,
        forward_triton_grouped_gemm,
        forward_native_moe_loop,
        swap_moe_weights_for_call,
        _gate_up_is_interleaved,
    )

    # Every backend must call the class's own _apply_gate (clamped / custom SwiGLU), not plain SiLU.
    if not getattr(self, "_unsloth_own_apply_gate", False) and _fp8_experts_own_gate(self):
        self._unsloth_own_apply_gate = True

    backend = select_moe_backend_without_sonic(hidden_states.device)

    # FP4-packed experts are MXFP4: the grouped GEMM decodes them without rebuilding bf16 stacks.
    if backend == "grouped_mm":
        packed = _fp4_experts_as_mxfp4(self)
        if packed is not None:
            _log_moe_fp8_backend_once(self, "Unsloth: MoE FP4 experts are using the fused MXFP4 grouped GEMM.")
            output = swap_moe_weights_for_call(
                self, packed[0], packed[1], forward_native_grouped_mm,
                hidden_states.to(_get_fp8_dequant_target_dtype(hidden_states)), top_k_index, top_k_weights,
            )
            if isinstance(output, torch.Tensor) and output.dtype != hidden_states.dtype:
                output = output.to(hidden_states.dtype)
            return output

    if backend == "grouped_mm" and _check_torch_scaled_grouped_mm_supported(hidden_states.device):
        scaled_grouped_mm_output = _forward_scaled_grouped_mm_fp8(
            self,
            hidden_states,
            top_k_index,
            top_k_weights,
        )
        if scaled_grouped_mm_output is not None:
            _log_moe_fp8_backend_once(
                self,
                "Unsloth: MoE FP8 is using _scaled_grouped_mm.",
            )
            return scaled_grouped_mm_output

    # Block-FP8 experts are decoded inside the grouped GEMM (W8A16), without dequantizing both stacks.
    if backend == "grouped_mm":
        from .moe_fp8_grouped import fp8_experts_as_packed
        packed = fp8_experts_as_packed(self, hidden_states)
        if packed is not None:
            _log_moe_fp8_backend_once(self, "Unsloth: MoE FP8 experts are using the fused W8A16 grouped GEMM.")
            output = swap_moe_weights_for_call(
                self, packed[0], packed[1], forward_native_grouped_mm,
                hidden_states.to(torch.bfloat16), top_k_index, top_k_weights,
            )
            if isinstance(output, torch.Tensor) and output.dtype != hidden_states.dtype:
                output = output.to(hidden_states.dtype)
            return output

    target_dtype = _get_fp8_dequant_target_dtype(hidden_states)
    gate_up_base, gate_up_quant, gate_up_qkind = _get_moe_weight_and_quant_info(self, "gate_up_proj")
    down_base, down_quant, down_qkind = _get_moe_weight_and_quant_info(self, "down_proj")
    _refuse_fp4_with_an_unapplied_gate(self, gate_up_base)
    gate_up_weight = _dequantize_full_expert_weights(gate_up_base, gate_up_quant, target_dtype, quant_kind=gate_up_qkind)
    down_weight = _dequantize_full_expert_weights(down_base, down_quant, target_dtype, quant_kind=down_qkind)

    if gate_up_weight is not None and down_weight is not None:
        if backend == "grouped_mm":
            _log_moe_fp8_backend_once(self, "Unsloth: MoE FP8 is using dequantize-plus-grouped_mm.")
            forward_fn = forward_native_grouped_mm
        elif backend == "unsloth_triton" and not _gate_up_is_interleaved(self):
            _log_moe_fp8_backend_once(self, "Unsloth: MoE FP8 is using dequantize-plus-Triton grouped GEMM.")
            forward_fn = forward_triton_grouped_gemm
        else:
            _log_moe_fp8_backend_once(self, "Unsloth: MoE FP8 is using dequantize-plus-native_torch loop.")
            forward_fn = forward_native_moe_loop

        expert_inputs = hidden_states.to(target_dtype)
        output = swap_moe_weights_for_call(
            self,
            gate_up_weight,
            down_weight,
            forward_fn,
            expert_inputs,
            top_k_index,
            top_k_weights,
        )
        # Restore the caller's dtype, as the eager experts do.
        if isinstance(output, torch.Tensor) and output.dtype != hidden_states.dtype:
            output = output.to(hidden_states.dtype)
        _release_dequantized_banks_until_backward(
            output, expert_inputs,
            ((gate_up_weight, gate_up_base, gate_up_quant, gate_up_qkind),
             (down_weight, down_base, down_quant, down_qkind)),
        )
        return output

    _log_moe_fp8_backend_once(
        self,
        "Unsloth: MoE FP8 is using per-expert fp8_linear loop.",
    )
    # A mixed layout can leave one unused decoded bank alive through the loop.
    del gate_up_weight, down_weight
    return _forward_native_fp8_expert_loop(self, hidden_states, top_k_index, top_k_weights)


# FP8 e4m3 max magnitude; matches transformers' Fp8Quantize.convert and compressed-tensors' encode.
_FP8_E4M3_MAX = 448.0

# Sentinel for a known quant kind with unsafe LoRA merge: expert skipped, fallback recorded.
_MOE_QUANT_UNSAFE = object()


def _fp8_dequant_blockwise(W_fp8: torch.Tensor, scale_inv: torch.Tensor, block_size = None) -> torch.Tensor:
    """W_real = decode_fp8(W) * scale; without block_size, inference is exact only when dims are block multiples."""
    rows, cols = W_fp8.shape
    if scale_inv.dtype == torch.uint8:
        # MXFP8 (compressed-tensors): e8m0 exponent bytes, scale = 2 ** (byte - 127).
        scale_inv = (scale_inv.to(torch.float32) - 127.0).exp2()
    elif scale_inv.dtype == getattr(torch, "float8_e8m0fnu", None):
        # e8m0 scales: exact powers of two; upcast, never compute in the 1-byte dtype.
        scale_inv = scale_inv.to(torch.float32)
    out_dtype = scale_inv.dtype if scale_inv.dtype.is_floating_point else torch.float32
    W = W_fp8.to(out_dtype)
    if scale_inv.numel() == 1:
        return W * scale_inv.reshape(()).to(out_dtype)
    if scale_inv.ndim == 1:
        if scale_inv.shape[0] == rows:
            return W * scale_inv.view(-1, 1).to(out_dtype)
        if scale_inv.shape[0] == cols:
            return W * scale_inv.view(1, -1).to(out_dtype)
        raise RuntimeError(
            f"Unsloth: FP8 1-D scale length {scale_inv.shape[0]} matches neither "
            f"rows ({rows}) nor cols ({cols}); cannot dequantize."
        )
    srows, scols = scale_inv.shape
    bm = bn = None
    # Per-channel 2-D scales, e.g. (rows, 1), do not tile by the configured block size and are inferred.
    if block_size is not None and len(block_size) == 2:
        cand_bm, cand_bn = block_size
        if srows == -(-rows // cand_bm) and scols == -(-cols // cand_bn):
            bm, bn = cand_bm, cand_bn
    if bm is None:
        bm = -(-rows // srows)
        bn = -(-cols // scols)
    scale = scale_inv.to(out_dtype)
    # Exact tiling: in-place broadcast multiply (bitwise identical, no full-size scale). Never mutate W_fp8.
    if (
        srows * bm == rows and scols * bn == cols
        and W is not W_fp8 and W.is_contiguous() and scale.is_contiguous()
        and W.device == scale.device
    ):
        W.view(srows, bm, scols, bn).mul_(scale.view(srows, 1, scols, 1))
        return W
    if bm > 1:
        scale = scale.repeat_interleave(bm, dim = 0)[:rows]
    if bn > 1:
        scale = scale.repeat_interleave(bn, dim = 1)[:, :cols]
    return W * scale


def _fp8_requant_blockwise(W: torch.Tensor, block_shape: tuple, scale_dtype: torch.dtype):
    """Returns (W_fp8, new_scale_inv); partial final blocks are zero-padded to keep the ceil-tiled scale grid."""
    rows, cols = W.shape
    bm, bn = block_shape
    srows, scols = -(-rows // bm), -(-cols // bn)  # ceil
    Wf = W.to(torch.float32)
    if srows * bm != rows or scols * bn != cols:
        Wpad = Wf.new_zeros(srows * bm, scols * bn)
        Wpad[:rows, :cols] = Wf
        Wf = Wpad
    W_blocks = Wf.reshape(srows, bm, scols, bn)
    block_max = W_blocks.abs().amax(dim=(1, 3))
    _e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if scale_dtype == torch.uint8 or (_e8m0 is not None and scale_dtype == _e8m0):
        # Native e8m0 must take this branch: rounding an fp32 scale to e8m0 later desyncs values and exponents.
        e = torch.ceil(torch.log2((block_max / _FP8_E4M3_MAX).clamp_min(2.0 ** -127))).clamp(-127, 127)
        # Never divide by 2**-127: it is subnormal, so denormal flushing turns zero blocks into 0 / 0 = NaN.
        up = torch.exp2((-e).clamp_min(0)).unsqueeze(-1).unsqueeze(1)
        down = torch.exp2(e.clamp_min(0)).unsqueeze(-1).unsqueeze(1)
        W_scaled = (W_blocks * up / down).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        W_fp8 = W_scaled.reshape(srows * bm, scols * bn)[:rows, :cols].to(torch.float8_e4m3fn)
        codes = (e + 127).to(torch.uint8)
        return W_fp8, (codes if scale_dtype == torch.uint8 else codes.view(scale_dtype))
    scale_inv = (block_max / _FP8_E4M3_MAX).clamp_min(1e-12)
    W_scaled = (
        W_blocks / scale_inv.unsqueeze(-1).unsqueeze(1)
    ).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    W_fp8 = W_scaled.reshape(srows * bm, scols * bn)[:rows, :cols].to(torch.float8_e4m3fn)
    return W_fp8, scale_inv.to(scale_dtype)


def _fp8_save_handler(file, header_metadata, weight_key, block_size = None):
    """None if not FP8, (_MOE_QUANT_UNSAFE, None) if the scale is unusable, else (W_bf16, requant_fn)."""
    dtype_str = header_metadata.get(weight_key, {}).get("dtype")
    _e5m2 = getattr(torch, "float8_e5m2", None)
    # e5m2 is FP8, but requant encodes only e4m3: skip merge rather than write stale raw FP8.
    if dtype_str == "F8_E5M2":
        return _MOE_QUANT_UNSAFE, None
    if dtype_str not in ("F8_E4M3",):
        if dtype_str is None:
            # Unknown layout: a full read is needed to learn the dtype.
            W = file.get_tensor(weight_key)
            if _e5m2 is not None and W.dtype == _e5m2:
                return _MOE_QUANT_UNSAFE, None
            if W.dtype != torch.float8_e4m3fn:
                return None
        else:
            return None
    else:
        W = file.get_tensor(weight_key)
        if W.dtype != torch.float8_e4m3fn:
            return None

    base = weight_key[: -len(".weight")] if weight_key.endswith(".weight") else weight_key
    candidate_keys = (base + ".weight_scale_inv", base + ".weight_scale")
    scale_key = next((k for k in candidate_keys if k in header_metadata), None)
    if scale_key is None:
        return _MOE_QUANT_UNSAFE, None
    scale_inv = file.get_tensor(scale_key)
    if scale_inv.ndim != 2 or W.ndim != 2:
        return _MOE_QUANT_UNSAFE, None
    rows, cols = W.shape
    srows, scols = scale_inv.shape
    # Configured block size if its grid tiles the weight (partial blocks ok); else infer.
    block_shape = None
    if block_size is not None and len(block_size) == 2:
        cand_bm, cand_bn = block_size
        if srows == -(-rows // cand_bm) and scols == -(-cols // cand_bn):
            block_shape = (cand_bm, cand_bn)
    if block_shape is None:
        if rows % srows != 0 or cols % scols != 0:
            return _MOE_QUANT_UNSAFE, None
        block_shape = (rows // srows, cols // scols)
    scale_dtype = scale_inv.dtype
    W_bf16 = _fp8_dequant_blockwise(W, scale_inv, block_size = block_shape)

    def _requant(merged_W):
        W_fp8, new_scale = _fp8_requant_blockwise(merged_W, block_shape, scale_dtype)
        return W_fp8, torch.float8_e4m3fn, [(scale_key, new_scale, scale_dtype)]

    return W_bf16, _requant


_MOE_QUANT_HANDLERS = [_fp8_save_handler]


def apply_moe_quant_load(file, header_metadata, key, block_size = None):
    """Returns (W_real, requant_fn or None), or (_MOE_QUANT_UNSAFE, None)."""
    for handler in _MOE_QUANT_HANDLERS:
        result = handler(file, header_metadata, key, block_size = block_size)
        if result is not None:
            return result
    return file.get_tensor(key), None


# Per-arch patches miss FP8Experts; override registry so forwards use forward_moe_backend_fp8.

from .common import (
    TEMPORARY_PATCHES,
    UNSLOTH_ENABLE_LOGGING,
    is_transformers_v5_moe_quantization_available,
)
from .utils import logger


def _experts_are_fp4(module) -> bool:
    if getattr(getattr(module, "config", None), "expert_dtype", "fp8") != "fp4":
        return False
    return globals().get("_dequantize_full_expert_weights_fp4") is None


def _experts_are_expert_parallel(module) -> bool:
    state = getattr(module, "__dict__", None)
    config = state.get("config") if state is not None else None
    cached = state.get("_unsloth_expert_parallel") if state is not None else None
    if cached is not None and cached[0] is config:
        return cached[1]
    try:
        from .moe_experts_interface import _expert_parallel_requested
        answer = bool(_expert_parallel_requested(module))
    except Exception:
        answer = False
    if state is not None:
        state["_unsloth_expert_parallel"] = (config, answer)
    return answer


# FP8Experts keeps the config's key, so the default "unsloth" must resolve here too.
_UNSLOTH_FP8_EXPERTS_KEYS = ("grouped_mm", "batched_mm", "deepgemm", "unsloth", "auto")
# Wrapped only if transformers registers it: adding "auto" to an older registry would make it valid.
_FP8_EXPERTS_KEYS_IF_REGISTERED = ("auto",)


def patch_fp8_experts_interface():
    try:
        from transformers.integrations.finegrained_fp8 import ALL_FP8_EXPERTS_FUNCTIONS
    except ImportError:
        return

    sentinel = "_unsloth_fp8_dispatcher"
    if getattr(ALL_FP8_EXPERTS_FUNCTIONS, sentinel, False):
        return

    def _dispatch_for(original):
        def _unsloth_fp8_dispatch(self, hidden_states, top_k_index, top_k_weights, *args, **kwargs):
            # Entered from FP8Experts.forward, not forward_moe_backend, so checkpoint routing is replayed here.
            try:
                from unsloth_zoo.gradient_checkpointing import moe_checkpoint_routing
            except ImportError:
                moe_checkpoint_routing = None
            if moe_checkpoint_routing is not None:
                top_k_index, top_k_weights = moe_checkpoint_routing(self, top_k_index, top_k_weights)
            # FP4-packed, ungated (up_proj only) and expert-parallel experts keep transformers' own path.
            if (
                _experts_are_fp4(self)
                or getattr(self, "has_gate", True) is False
                or _experts_are_expert_parallel(self)
            ):
                if original is not None:
                    return original(self, hidden_states, top_k_index, top_k_weights, *args, **kwargs)
                # replace_with_fp8_linear re-decorates FP8Experts per layer: unwrap to the eager forward.
                eager = inspect.unwrap(type(self).forward)
                return eager(self, hidden_states, top_k_index, top_k_weights)
            return forward_moe_backend_fp8(self, hidden_states, top_k_index, top_k_weights)
        return _unsloth_fp8_dispatch

    for key in _UNSLOTH_FP8_EXPERTS_KEYS:
        try:
            original = ALL_FP8_EXPERTS_FUNCTIONS[key] if key in ALL_FP8_EXPERTS_FUNCTIONS else None
        except Exception:
            original = None
        if original is None and key in _FP8_EXPERTS_KEYS_IF_REGISTERED:
            continue
        try:
            ALL_FP8_EXPERTS_FUNCTIONS[key] = _dispatch_for(original)
        except Exception:
            pass

    setattr(ALL_FP8_EXPERTS_FUNCTIONS, sentinel, True)
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: routed transformers ALL_FP8_EXPERTS_FUNCTIONS through forward_moe_backend_fp8")


def patch_fp8_validate_quantization_for_training():
    """HF Trainer rejects FP8 bases, but with LoRA they stay frozen, so skip the guard for FP8 models only."""
    try:
        import transformers.trainer as _trainer_mod
        import transformers.trainer_utils as _trainer_utils_mod
    except ImportError:
        return

    _original = getattr(_trainer_utils_mod, "validate_quantization_for_training", None)
    if _original is None:
        return

    sentinel = "_unsloth_fp8_guard_patched"
    if getattr(_original, sentinel, False):
        return

    def _is_fp8_quantized(model):
        hq = getattr(model, "hf_quantizer", None)
        if hq is None:
            return False
        cfg = getattr(hq, "quantization_config", None)
        method = getattr(cfg, "quant_method", None)
        return method is not None and "fp8" in str(method).lower()

    def _patched(model):
        if _is_fp8_quantized(model):
            return None
        return _original(model)

    setattr(_patched, sentinel, True)
    _trainer_utils_mod.validate_quantization_for_training = _patched
    _trainer_mod.validate_quantization_for_training = _patched
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: relaxed HF validate_quantization_for_training for FP8+LoRA")


class _Fp4ParamShapeProxy:
    def __init__(self, param, shape, dtype):
        self._param = param
        self._shape = shape
        self._dtype = dtype

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def dtype(self):
        return self._dtype

    def __getattr__(self, name):
        return getattr(self._param, name)


def fp4_packed_expert_logical_shape(experts_module, parameter_name, param):
    if not _is_fp4_packed_tensor(param) or param.ndim != 3:
        return None
    scale = getattr(experts_module, f"{parameter_name}_scale_inv", None)
    if scale is None:
        scale = getattr(experts_module, f"{parameter_name}_scale", None)
    if not isinstance(scale, torch.Tensor) or scale.ndim != 3 or scale.shape[:2] != param.shape[:2]:
        return None
    return torch.Size((param.shape[0], param.shape[1], 2 * param.shape[2]))


def patch_peft_param_wrapper_fp4_expert_shape():
    """PEFT sizes LoRA from `param.shape`; FP4-packed experts store half of K."""
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except (ImportError, AttributeError):
        return
    if getattr(ParamWrapper.get_param, "_unsloth_fp4_expert_patched", False):
        return

    _original_get_param = ParamWrapper.get_param

    @functools.wraps(_original_get_param)
    def _patched_get_param(self):
        param = _original_get_param(self)
        if getattr(param, "dtype", None) not in _FP4_PACKED_DTYPES:
            return param
        base_layer = self.get_base_layer()
        config = getattr(base_layer, "config", None)
        # Only rerouted implementations read the expert LoRA; eager (grouped_mm fallback) and megamoe drop it.
        experts_impl = getattr(config, "_experts_implementation", None)
        if experts_impl is not None and experts_impl not in _UNSLOTH_FP8_EXPERTS_KEYS:
            raise NotImplementedError(
                "Unsloth: LoRA on FP4 experts is not supported with experts_implementation = "
                f"{experts_impl!r}, whose forward would skip the adapter. Load with "
                "experts_implementation = 'grouped_mm', 'batched_mm' or 'auto' to train them."
            )
        try:
            shape = fp4_packed_expert_logical_shape(base_layer, self.parameter_name, param)
        except Exception:
            shape = None
        if shape is None:
            return param
        try:
            param._original_shape = shape
        except Exception:
            pass
        self.num_experts = shape[0]
        return _Fp4ParamShapeProxy(param, shape, torch.bfloat16)

    _patched_get_param._unsloth_fp4_expert_patched = True
    ParamWrapper.get_param = _patched_get_param
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: ParamWrapper.get_param exposes the logical shape of FP4-packed experts")


def _register_transformers_v5_moe_fp8_patches():
    if not is_transformers_v5_moe_quantization_available():
        return
    TEMPORARY_PATCHES.append(patch_fp8_experts_interface)
    TEMPORARY_PATCHES.append(patch_fp8_validate_quantization_for_training)
    TEMPORARY_PATCHES.append(patch_peft_param_wrapper_fp4_expert_shape)
pass
_register_transformers_v5_moe_fp8_patches()
