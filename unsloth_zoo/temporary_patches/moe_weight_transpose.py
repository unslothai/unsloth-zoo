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
"""Tiled Triton transpose for input-major MoE expert banks on the unsloth_triton backend.

The Triton grouped GEMM reads expert weights as [E, N, K]. Input-major banks ([E, K, N]: Qwen3-VL-MoE, Llama4, the
grouped_mm layout) are copied with transpose(-2, -1).contiguous() on every forward and every checkpoint replay. ATen's
strided copy reaches about a tenth of memory bandwidth on gfx1151 (2 x 1.21 GB per Qwen3-VL-30B-A3B layer in 87 ms),
about half of the block's fwd + bwd. A tiled transpose reads and writes whole coalesced tiles.

transpose_expert_bank(w) returns exactly w.transpose(-2, -1).contiguous(): a pure data move, so values are bit identical
and the backward is the same view transpose as ATen's. On by default on ROCm; on CUDA only with
UNSLOTH_MOE_TRITON_TRANSPOSE=1. UNSLOTH_MOE_TRITON_TRANSPOSE=0 keeps the ATen copy everywhere.
"""

__all__ = [
    "transpose_expert_bank",
    "MOE_WEIGHT_TRANSPOSE_STATS",
]

import os

import torch
from unsloth_zoo.rocm_build import is_rocm_torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None

# Engagement counter (eager calls only): "triton" = tiled kernel, "torch" = ATen copy.
MOE_WEIGHT_TRANSPOSE_STATS = {"triton": 0, "torch": 0}

_BLOCK = 64
_NUM_WARPS = 4
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# CUDA caps grid dim z (the expert axis) at 65535.
_MAX_EXPERTS = 65535


if triton is not None:

    @triton.jit
    def _transpose_last2_kernel(src, dst, R, C, stride_se, stride_sr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        # src [E, R, C] with unit stride on C; dst [E, C, R] contiguous. int64 offsets: a bank passes 2**31 elements.
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        e = tl.program_id(2).to(tl.int64)
        offs_r = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        offs_c = (pid_c * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
        mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)
        tile = tl.load(src + e * stride_se + offs_r[:, None] * stride_sr + offs_c[None, :], mask = mask)
        dst_ptrs = dst + e * R * C + offs_c[:, None] * R + offs_r[None, :]
        tl.store(dst_ptrs, tl.trans(tile), mask = (offs_c[:, None] < C) & (offs_r[None, :] < R))


def _env_choice():
    value = os.environ.get("UNSLOTH_MOE_TRITON_TRANSPOSE", "auto").strip().lower()
    if value in ("0", "false", "off", "no"):
        return False
    if value in ("1", "true", "on", "yes"):
        return True
    return None


def _triton_transpose_applies(w) -> bool:
    if triton is None or type(w) not in (torch.Tensor, torch.nn.Parameter):
        return False
    if w.device.type != "cuda" or w.dim() != 3 or w.dtype not in _DTYPES or w.numel() == 0:
        return False
    # Contiguous banks only (a parameter as stored): Triton 3.0's interpreter mis-read strided sources, so a sliced
    # bank keeps the ATen copy.
    if not w.is_contiguous() or w.shape[-1] == 1 or w.shape[0] > _MAX_EXPERTS:
        return False
    choice = _env_choice()
    if choice is None:
        # NVIDIA keeps the ATen copy unless opted in (its default MoE backend, grouped_mm, takes the view).
        choice = is_rocm_torch(torch)
    return choice


def _launch(w):
    E, R, C = w.shape
    out = torch.empty((E, C, R), dtype = w.dtype, device = w.device)
    grid = (triton.cdiv(R, _BLOCK), triton.cdiv(C, _BLOCK), E)
    with torch.cuda.device(w.device):
        _transpose_last2_kernel[grid](
            w, out, R, C, w.stride(0), w.stride(1),
            BLOCK_R = _BLOCK, BLOCK_C = _BLOCK, num_warps = _NUM_WARPS,
        )
    return out


class _TransposeExpertBank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return _launch(w.detach())

    @staticmethod
    def backward(ctx, grad):
        # ATen's contiguous() backward passes the gradient through, then TransposeBackward views it back.
        return grad.transpose(-2, -1)


def _reraise(exc) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    module = type(exc).__module__ or ""
    return module.startswith("torch._dynamo") or module.startswith("torch._inductor")


_TRITON_TRANSPOSE_FAILED = set()


def transpose_expert_bank(w):
    """Same result as w.transpose(-2, -1).contiguous(); a tiled Triton copy where it applies."""
    # This Unsloth Zoo code section is licensed under AGPL3
    if torch.compiler.is_compiling():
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
        # A launch that fails once (no Triton backend for this card, compiler error) keeps the ATen copy on that card.
        _TRITON_TRANSPOSE_FAILED.add(w.device)
        print(f"Unsloth: Triton expert weight transpose failed ({type(exc).__name__}: {exc}); using the torch copy.")
        MOE_WEIGHT_TRANSPOSE_STATS["torch"] += 1
        return view.contiguous()
    MOE_WEIGHT_TRANSPOSE_STATS["triton"] += 1
    return out
