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

"""ROCm gfx12 (RDNA4: R9700, RX 9070 / 9060): LoRA weight gradients without a ragged token-count GEMM.

There a bf16 GEMM whose inner dimension is not a multiple of the GEMM library's K tile can read past its operands at
the K tail. A LoRA weight gradient contracts over tokens (any count) against a rank-r operand, the shape that hits it:
garbage or inf LoRA gradients, then a GPU page fault a few steps later (unsloth#22051). Unsloth's fused LoRA kernels
pad those GEMMs; this does the same for the compiled PEFT LoRA forward (`lora_forward` in compiler.py), which every
model outside the fused kernels trains through. Same switch: UNSLOTH_ROCM_GEMM_KTAIL_PAD=0 off, =1 on any device.
"""

__all__ = ["KTAIL_DEVICES", "ktail_pad", "lora_ktail_forward", "tokens_mm"]

import os

import torch

_KTAIL = 64
_MODE = os.environ.get("UNSLOTH_ROCM_GEMM_KTAIL_PAD", "auto").strip().lower()
KTAIL_FORCE = _MODE in ("1", "true", "yes", "on")
KTAIL_OFF = _MODE in ("0", "false", "no", "off")


def _gfx12_device_indices():
    """Visible ROCm gfx12 device indices, read once at import: a lazy fill inside a compiled block is a graph break."""
    if KTAIL_OFF or torch.version.hip is None:
        return frozenset()
    try:
        count = torch.cuda.device_count()
    except Exception:
        return frozenset()
    indices = set()
    for index in range(count):
        try:
            arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", ""))
        except Exception:
            continue
        if arch.startswith("gfx12"):
            indices.add(index)
    return frozenset(indices)


KTAIL_DEVICES = _gfx12_device_indices()


def ktail_pad(x):
    if KTAIL_OFF:
        return False
    if KTAIL_FORCE:
        return True
    return bool(KTAIL_DEVICES) and x.is_cuda and x.device.index in KTAIL_DEVICES


def tokens_mm(a, b, alpha = 1.0):
    """alpha * a @ b for a [m, K], b [K, n] contracting over K = tokens: a zero-padded 64-deep tail GEMM plus the
    64-aligned main GEMM. Branch free on K (traced backward adds no guard on the token count) and no addmm, which
    torch 2.8 / 2.9 inductor miscompiles with alpha (unsloth#3271)."""
    K = a.shape[1]
    K0 = K - K % _KTAIL
    tail_a = a.new_zeros((a.shape[0], _KTAIL))
    tail_a[:, : K - K0] = a[:, K0:]
    tail_b = b.new_zeros((_KTAIL, b.shape[1]))
    tail_b[: K - K0] = b[K0:]
    out = torch.mm(tail_a, tail_b) + torch.mm(a[:, :K0], b[:K0])
    return out if alpha == 1.0 else out * alpha


class _LoRAKTail(torch.autograd.Function):
    """result + scaling * (x @ A.t()) @ B.t(), as lora_forward computes it, with the token-count GEMMs of the A / B
    gradients padded. x [T, in], A [r, in], B [out, r], result [T, out]; all in one dtype."""

    @staticmethod
    def forward(ctx, result, x, A, B, scaling, no_addmm):
        xA = x @ A.t()
        if no_addmm:
            out = result + scaling * (xA @ B.t())
        else:
            out = torch.addmm(result, xA, B.t(), alpha = scaling, beta = 1)
        ctx.save_for_backward(x, A, B, xA)
        ctx.scaling = scaling
        return out

    @staticmethod
    def backward(ctx, grad):
        x, A, B, xA = ctx.saved_tensors
        # Backward runs outside autocast: redo the forward's casts (xA has the compute dtype).
        dt = xA.dtype
        grad, x, A, B = grad.to(dt), x.to(dt), A.to(dt), B.to(dt)
        s = ctx.scaling
        need_result, need_x, need_A, need_B = ctx.needs_input_grad[:4]
        d_xA = torch.mm(grad, B).mul_(s)
        d_B = tokens_mm(grad.t(), xA, s) if need_B else None
        d_A = tokens_mm(d_xA.t(), x) if need_A else None
        d_x = d_xA @ A if need_x else None
        return (grad if need_result else None), d_x, d_A, d_B, None, None


def lora_ktail_forward(result, xd, A, B, scaling, no_addmm = False):
    """lora_forward's LoRA term with padded weight-gradient GEMMs; xd is dropout(x) in result's dtype."""
    shape = result.shape
    out = _LoRAKTail.apply(result.reshape(-1, shape[-1]), xd.reshape(-1, xd.shape[-1]), A, B, scaling, no_addmm)
    return out.view(shape)
