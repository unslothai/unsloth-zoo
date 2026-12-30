# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import itertools
import math
import os

import torch

from .utils import device_guard
from unsloth_zoo.out_of_memory import out_of_memory_errors

__all__ = [
    "fp16_emulation_enabled",
    "pow2_scale",
    "pow2_exponent",
    "split_terms",
    "fp16_split_mm",
    "fp16_split_matmul",
]


def fp16_emulation_enabled() -> bool:
    return os.environ.get("UNSLOTH_FP16_EMULATION", "0") == "1"


_HAS_OUT_DTYPE = None


def _has_out_dtype() -> bool:
    """torch.mm out_dtype needs torch 2.8+."""
    global _HAS_OUT_DTYPE
    if _HAS_OUT_DTYPE is None:
        if not torch.cuda.is_available():
            _HAS_OUT_DTYPE = False
        else:
            try:
                zero = torch.zeros(1, 1, dtype = torch.float16, device = "cuda")
                torch.mm(zero, zero, out_dtype = torch.float32)
                _HAS_OUT_DTYPE = True
            except out_of_memory_errors():
                return False  # Transient, so it is not cached.
            except (TypeError, RuntimeError):
                _HAS_OUT_DTYPE = False
    return _HAS_OUT_DTYPE


def _mm_float32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """torch.mm is autocast-eligible: with autocast on, .float() inputs would be re-cast to float16."""
    with torch.autocast(device_type = a.device.type, enabled = False):
        return torch.mm(a.float(), b.float())


def _mm_f32_accumulate(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Device check first: the probe initialises CUDA, which CPU-only calls and forked workers must not do.
    if a.is_cuda and _has_out_dtype():
        return torch.mm(a, b, out_dtype = torch.float32)
    return _mm_float32(a, b)


def pow2_scale(x: torch.Tensor, target_exp: int = 14) -> float:
    """Default 14 is an octave below float16's max; .item() syncs, so use pow2_exponent under torch.compile."""
    m = x.abs().max().item()
    if m == 0 or not math.isfinite(m):
        return 1.0
    return 2.0 ** (target_exp - math.floor(math.log2(m)))


def pow2_exponent(x: torch.Tensor, target_exp: int = 14) -> torch.Tensor:
    """Returns the exponent for torch.ldexp: a materialised 2**n scale can overflow to inf."""
    if x.numel() == 0:
        return torch.zeros((), device = x.device, dtype = torch.int32)
    m = x.abs().max()
    _, exp = torch.frexp(m)
    n = target_exp - (exp - 1)
    return torch.where(torch.isfinite(m) & (m > 0), n, torch.zeros_like(n))


# Inductor folds x.to(float16).to(float32) to a no-op (split degrades); an opaque op stops it.
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")

if _HAS_CUSTOM_OP:
    @torch.library.custom_op("unsloth_zoo::fp16_emulation_round", mutates_args = ())
    def _round_to(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        # Clone on matching dtype: a custom op may not return its input.
        return x.clone() if x.dtype == dtype else x.to(dtype)

    @_round_to.register_fake
    def _(x, dtype):
        return torch.empty_like(x, dtype = dtype)
else:
    def _round_to(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return x.to(dtype)


def split_terms(x: torch.Tensor, dtype: torch.dtype, terms: int) -> list:
    out, residual = [], x
    for _ in range(terms):
        head = _round_to(residual, dtype)
        out.append(head)
        residual = residual - head.float()
    return out


# Catastrophe guard, not a precision guard: 2**17 would already fire on ordinary tensors.
_SPLIT_RANGE_LIMIT = 2.0 ** 28


def _split_can_represent(x: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return True
    absx = x.abs()
    hi = absx.max()
    if not bool(torch.isfinite(hi)):
        return False
    lo = torch.where(absx == 0, torch.full_like(absx, float("inf")), absx).min()
    if not bool(torch.isfinite(lo)):
        return True
    return bool(hi / lo <= _SPLIT_RANGE_LIMIT)


def fp16_split_mm(
    A: torch.Tensor,
    B: torch.Tensor,
    dtype: torch.dtype = torch.float16,
    terms: int = 2,
    products: int = 3,
    scale: bool = True,
) -> torch.Tensor:
    """products keeps the top cross terms; float16 needs scale=True for magnitudes below 0.125."""
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"fp16_split_mm expects 2D operands, got {A.shape} and {B.shape}")
    if terms < 1 or products < 1:
        raise ValueError(f"terms and products must be positive, got terms={terms} products={products}")
    if products > terms * terms:
        raise ValueError(f"products={products} exceeds terms*terms={terms * terms}")

    A32, B32 = A.float(), B.float()
    # max() in the scale rejects empty tensors, and an empty MoE expert partition is ordinary.
    if A32.numel() == 0 or B32.numel() == 0:
        return _mm_float32(A32, B32)

    if not _split_can_represent(A32) or not _split_can_represent(B32):
        return _mm_float32(A32, B32)

    with device_guard(A32):
        zero = torch.zeros((), device = A32.device, dtype = torch.int32)
        eA = pow2_exponent(A32) if scale else zero
        eB = pow2_exponent(B32) if scale else zero
        a_terms = split_terms(torch.ldexp(A32, eA), dtype, terms)
        b_terms = split_terms(torch.ldexp(B32, eB), dtype, terms)

        pairs = sorted(itertools.product(range(terms), repeat = 2), key = lambda ij: ij[0] + ij[1])
        acc = None
        for i, j in pairs[:products]:
            part = _mm_f32_accumulate(a_terms[i], b_terms[j])
            acc = part if acc is None else acc + part
        # One ldexp with the combined exponent: applying the two scales separately can overflow.
        return torch.ldexp(acc, -(eA + eB))


class _FP16SplitMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B, dtype, terms, products, scale):
        ctx.save_for_backward(A, B)
        ctx.config = (dtype, terms, products, scale)
        return fp16_split_mm(A, B, dtype, terms, products, scale)

    @staticmethod
    def backward(ctx, grad_output):
        A, B = ctx.saved_tensors
        dtype, terms, products, scale = ctx.config
        grad_A = grad_B = None
        if ctx.needs_input_grad[0]:
            grad_A = fp16_split_mm(
                grad_output.contiguous(), B.t().contiguous(), dtype, terms, products, scale,
            ).to(A.dtype)
        if ctx.needs_input_grad[1]:
            grad_B = fp16_split_mm(
                A.t().contiguous(), grad_output.contiguous(), dtype, terms, products, scale,
            ).to(B.dtype)
        return grad_A, grad_B, None, None, None, None
pass


def fp16_split_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    dtype: torch.dtype = torch.float16,
    terms: int = 2,
    products: int = 3,
    scale: bool = True,
) -> torch.Tensor:
    return _FP16SplitMatmul.apply(A, B, dtype, terms, products, scale)
