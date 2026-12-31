# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Tiled transposes for ROCm expert banks and CUDA rank-major expert LoRA B."""

__all__ = [
    "transpose_expert_bank",
    "transpose_lora_b",
    "MOE_WEIGHT_TRANSPOSE_STATS",
]

import os

import torch
from unsloth_zoo.fake_tensors import is_cpp_fake_tensor
from unsloth_zoo.rocm_build import is_rocm_torch
from unsloth_zoo.out_of_memory import is_out_of_memory

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None

MOE_WEIGHT_TRANSPOSE_STATS = {"triton": 0, "torch": 0}

_BLOCK = 64
_NUM_WARPS = 4
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# grid dim z (experts) cap
_MAX_EXPERTS = 65535


if triton is not None:

    @triton.jit
    def _transpose_last2_kernel(
        src, dst, R, C, stride_se, stride_sr,
        BLOCK_R: tl.constexpr,  # tile rows (source dim -2)
        BLOCK_C: tl.constexpr,  # tile columns (source dim -1)
        INTERLEAVED: tl.constexpr = False,  # batch on the middle axis for rank-major LoRA
    ):
        # int64 offsets: a bank can pass 2**31 elements.
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        e = tl.program_id(2).to(tl.int64)
        offs_r = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        offs_c = (pid_c * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
        mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)
        tile = tl.load(src + e * stride_se + offs_r[:, None] * stride_sr + offs_c[None, :], mask = mask)
        if INTERLEAVED:
            dst_ptrs = dst + (offs_c[:, None] * tl.num_programs(2) + e) * R + offs_r[None, :]
        else:
            dst_ptrs = dst + e * R * C + offs_c[:, None] * R + offs_r[None, :]
        tl.store(dst_ptrs, tl.trans(tile), mask = (offs_c[:, None] < C) & (offs_r[None, :] < R))


# make_fx, export and FakeTensorMode use their own dispatch-mode slots; the stack length misses them.
_MODE_KEYS = getattr(torch._C, "_TorchDispatchModeKey", None)
_INFRA_MODES = tuple(_MODE_KEYS.__members__.values()) if _MODE_KEYS is not None else ()
try:
    from torch.utils._device import DeviceContext as _DeviceContext
except Exception:
    _DeviceContext = ()


def _traced():
    """A tracer or transform is recording this call: it would keep the empty output and miss the raw Triton write."""
    if torch.jit.is_tracing():
        return True
    if torch._C._len_torch_dispatch_stack() or any(torch._C._get_dispatch_mode(k) is not None for k in _INFRA_MODES):
        return True
    if torch._C._is_torch_function_mode_enabled() and any(
        not isinstance(m, _DeviceContext) for m in torch.overrides._get_current_function_mode_stack()
    ):
        return True
    return torch._C._functorch.maybe_current_level() is not None


def _env_choice():
    value = os.environ.get("UNSLOTH_MOE_TRITON_TRANSPOSE", "auto").strip().lower()
    if value in ("0", "false", "off", "no"):
        return False
    if value in ("1", "true", "on", "yes"):
        return True
    return None


def _triton_transpose_applies(w) -> bool:
    if triton is None or type(w) not in (torch.Tensor, torch.nn.Parameter) or is_cpp_fake_tensor(w):
        return False
    if w.device.type != "cuda" or w.dim() != 3 or w.dtype not in _DTYPES or w.numel() == 0:
        return False
    # The kernel reads raw storage: a negative / conjugate view bit would be dropped.
    if w.is_neg() or w.is_conj():
        return False
    # Triton 3.0's interpreter mis-read strided sources.
    if not w.is_contiguous() or w.shape[-1] == 1 or w.shape[0] > _MAX_EXPERTS:
        return False
    choice = _env_choice()
    if choice is None:
        choice = is_rocm_torch(torch)
    return choice


def _launch(w):
    E, R, C = w.shape
    out = torch.empty((E, C, R), dtype = w.dtype, device = w.device)
    grid = (triton.cdiv(R, _BLOCK), triton.cdiv(C, _BLOCK), E)
    with torch.cuda.device(w.device):
        _transpose_last2_kernel[grid](
            w, out, R, C, w.stride(0), w.stride(1),
            BLOCK_R = _BLOCK, BLOCK_C = _BLOCK, num_warps = _NUM_WARPS, enable_fp_fusion = True,
        )
    return out


class _TransposeExpertBank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return _launch(w.detach())

    @staticmethod
    def backward(ctx, grad):
        return grad.transpose(-2, -1)


def _reraise(exc) -> bool:
    if is_out_of_memory(exc):
        return True
    module = type(exc).__module__ or ""
    return module.startswith("torch._dynamo") or module.startswith("torch._inductor")


_TRITON_TRANSPOSE_FAILED = set()


def transpose_expert_bank(w):
    # This Unsloth Zoo code section is licensed under AGPL3
    if torch.compiler.is_compiling() or _traced():
        return w.transpose(-2, -1).contiguous()
    view = w.transpose(-2, -1)
    if view.is_contiguous() or not _triton_transpose_applies(w) or w.device in _TRITON_TRANSPOSE_FAILED:
        MOE_WEIGHT_TRANSPOSE_STATS["torch"] += 1
        return view.contiguous()
    try:
        if torch.is_grad_enabled() and w.requires_grad:
            out = _TransposeExpertBank.apply(w)
        else:
            out = _launch(w)
    except Exception as exc:
        if _reraise(exc):
            raise
        _TRITON_TRANSPOSE_FAILED.add(w.device)
        print(f"Unsloth: Triton expert weight transpose failed ({type(exc).__name__}: {exc}); using the torch copy.")
        MOE_WEIGHT_TRANSPOSE_STATS["torch"] += 1
        return view.contiguous()
    MOE_WEIGHT_TRANSPOSE_STATS["triton"] += 1
    return out


_LORA_B_FAILED = set()
_LORA_B_ROCM = ("gfx1151", "gfx1200", "gfx1201")  # measured: Radeon 8060S; RX 9060 XT; Radeon AI PRO R9700 and RX 9070 series


def _rocm_declines(device, experts):
    """With 32 experts (gpt-oss) the kernel was not always faster on Radeon."""
    if not is_rocm_torch(torch) or _env_choice():
        return False
    if experts < 64:
        return True
    arch = str(getattr(torch.cuda.get_device_properties(device), "gcnArchName", "") or "")
    return arch.split(":")[0].strip().lower() not in _LORA_B_ROCM


def _lora_b_decline(w, rows, rank, cols):
    return (
        triton is None or w.device.type != "cuda" or _rocm_declines(w.device, min(rows, cols))  # the gradient swaps them
        or type(w) not in (torch.Tensor, torch.nn.Parameter) or is_cpp_fake_tensor(w)
        or w.dtype not in _DTYPES or not w.is_contiguous() or w.is_neg() or w.is_conj()
        or min(rows, cols) < 32 or not 1 < rank <= _MAX_EXPERTS or w.numel() != rows * rank * cols
        or w.device in _LORA_B_FAILED or _traced() or _env_choice() is False
    )


def transpose_lora_b(w, rows, rank, cols):
    """(rows, rank, cols) to (cols, rank, rows) for PEFT expert B. Return None to use index_select."""
    if _lora_b_decline(w, rows, rank, cols):
        return None
    try:
        out = torch.empty((cols, rank, rows), dtype = w.dtype, device = w.device)
        grid = (triton.cdiv(rows, _BLOCK), triton.cdiv(cols, _BLOCK), rank)
        with torch.cuda.device(w.device):
            _transpose_last2_kernel[grid](
                w, out, rows, cols, cols, rank * cols, BLOCK_R = _BLOCK, BLOCK_C = _BLOCK,
                INTERLEAVED = True, num_warps = _NUM_WARPS, enable_fp_fusion = True,
            )
        return out
    except Exception as exc:
        if _reraise(exc):
            raise
        _LORA_B_FAILED.add(w.device)
        print(f"Unsloth: Triton expert LoRA transpose failed ({type(exc).__name__}: {exc}); using index_select.")
        return None
