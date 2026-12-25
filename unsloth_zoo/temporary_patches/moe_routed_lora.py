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
"""A MoE LoRA for a few routed rows, read from the stored factors: out = base + scale * (x @ first[e]) @ second[e].

A generated token visits a few experts per layer. Gathering their factors and multiplying takes about 10 launches per
projection, each some 10 us of Python; here it is two, and nothing is copied. For batches that route fewer rows than the
layer has experts: beyond that the grouped GEMMs read each factor once for all of its rows.

The base product comes in as its float32 sum where its kernel can give it (routed_base_fp32), so the output is rounded
once. Rounded to bf16 first, it swallows a young adapter: a LoRA of 0.02% of the weight kept 12% of its effect."""

__all__ = ["ROUTED_LORA_STATS", "routed_base_fp32", "routed_lora_add"]

import logging

import torch

from unsloth_zoo.temporary_patches.moe_triton_kernels import _autograd_control_flow_errors, moe_triton_kernels_available

logger = logging.getLogger(__name__)
ROUTED_LORA_STATS = {"kernel": 0, "fallback": 0, "base_fp32": 0}
MAX_RANK = 128
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PLAIN = (torch.Tensor, torch.nn.Parameter)     # not a DTensor: its factors are not whole here
_DISABLED_REASON = None

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None

if triton is not None:
    @triton.jit
    def _rank_kernel(x_ptr, w_ptr, e_ptr, t_ptr, D, W_E, W_R, W_D,           # W_*: strides of the factor over expert, rank, width
                     R: tl.constexpr, R2: tl.constexpr, BLOCK: tl.constexpr):  # R2: rank rounded up to a power of 2
        m = tl.program_id(0).to(tl.int64)
        r = tl.arange(0, R2)
        w_ptr += tl.load(e_ptr + m).to(tl.int64) * W_E
        acc = tl.zeros((R2,), dtype = tl.float32)
        for b in range(0, tl.cdiv(D, BLOCK)):
            d = b * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + m * D + d, mask = d < D, other = 0.0).to(tl.float32)
            w = tl.load(w_ptr + r[:, None] * W_R + d[None, :] * W_D, mask = (r[:, None] < R) & (d[None, :] < D), other = 0.0)
            acc += tl.sum(w.to(tl.float32) * x[None, :], axis = 1)
        tl.store(t_ptr + m * R + r, acc, mask = r < R)

    @triton.jit
    def _add_kernel(base_ptr, t_ptr, w_ptr, e_ptr, out_ptr, scale, N, W_E, W_R, W_D,
                    R: tl.constexpr, R2: tl.constexpr, BLOCK: tl.constexpr):  # as in _rank_kernel
        m = tl.program_id(0).to(tl.int64)
        r = tl.arange(0, R2)
        n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        w_ptr += tl.load(e_ptr + m).to(tl.int64) * W_E
        t = tl.load(t_ptr + m * R + r, mask = r < R, other = 0.0)
        w = tl.load(w_ptr + n[:, None] * W_D + r[None, :] * W_R, mask = (n[:, None] < N) & (r[None, :] < R), other = 0.0)
        y = tl.load(base_ptr + m * N + n, mask = n < N, other = 0.0).to(tl.float32)
        y += scale * tl.sum(w.to(tl.float32) * t[None, :], axis = 1)
        tl.store(out_ptr + m * N + n, y.to(out_ptr.dtype.element_ty), mask = n < N)


def _run(base, x, experts, first, second, first_strides, second_strides, rank, scale):   # rounds once, to x's dtype
    M, D = x.shape
    N, R2 = base.shape[1], 1 << (rank - 1).bit_length()
    t = torch.empty((M, rank), dtype = torch.float32, device = x.device)
    out = torch.empty_like(base, dtype = x.dtype)
    with torch.cuda.device(x.device):
        _rank_kernel[(M,)](x, first, experts, t, D, *first_strides, rank, R2, 256, num_warps = 4, enable_fp_fusion = True)
        _add_kernel[(M, triton.cdiv(N, 256))](base, t, second, experts, out, scale, N, *second_strides, rank, R2, 256,
                                              num_warps = 4, enable_fp_fusion = True)
    ROUTED_LORA_STATS["kernel"] += 1
    return out


def _torch_run(base, x, experts, first, second, first_strides, second_strides, rank, scale):
    """The same on any device."""
    def pick(weight, strides, width):
        e = experts.view(-1, 1, 1).long() * strides[0]
        r, d = torch.arange(rank, device = x.device), torch.arange(width, device = x.device)
        return weight.reshape(-1)[e + r.view(1, -1, 1) * strides[1] + d.view(1, 1, -1) * strides[2]].float()

    ROUTED_LORA_STATS["fallback"] += 1
    t = torch.einsum("mrd,md->mr", pick(first, first_strides, x.shape[1]), x.float())
    y = torch.einsum("mrn,mr->mn", pick(second, second_strides, base.shape[1]), t)
    return (base.float() + y * scale).to(x.dtype)


def _impl(*args):
    global _DISABLED_REASON
    x = args[1]
    if triton is not None and _DISABLED_REASON is None and moe_triton_kernels_available(x.device):
        try:
            return _run(*args)
        except (torch.cuda.OutOfMemoryError, *_autograd_control_flow_errors()):
            raise
        except Exception as exc:
            _DISABLED_REASON = f"{type(exc).__name__}: {exc}"
            logger.warning("Unsloth: the routed LoRA kernels failed and are off for this process: %s", _DISABLED_REASON)
    return _torch_run(*args)


def _register():
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:
        return torch.ops.unsloth_zoo.routed_lora_add_v1.default
    except (AttributeError, RuntimeError):
        pass
    from typing import List

    @custom_op("unsloth_zoo::routed_lora_add_v1", mutates_args = ())
    def op(base: torch.Tensor, x: torch.Tensor, experts: torch.Tensor, first: torch.Tensor, second: torch.Tensor,
           first_strides: List[int], second_strides: List[int], rank: int, scale: float) -> torch.Tensor:
        return _impl(base, x, experts, first, second, first_strides, second_strides, rank, scale)

    @op.register_fake
    def _(base, x, *args):
        return torch.empty_like(base, dtype = x.dtype)

    return torch.ops.unsloth_zoo.routed_lora_add_v1.default


try:
    _OP = _register()
except Exception:  # pragma: no cover
    _OP = None


def _strides(weight, expert_rows, num_experts, rank, rank_major):
    """Of a factor in PEFT's packing over (expert, rank, width): [E * r, width] rows, or [width, E * r] columns."""
    rows, cols = weight.stride()
    if expert_rows:
        return [rank * rows, rows, cols]
    return [cols, num_experts * cols, rows] if rank_major else [rank * cols, cols, rows]


def routed_lora_add(base, x, experts, weight_A, weight_B, num_experts, scale, rank_major, a_first):
    """base [M, out] + the LoRA of x [M, in], row m on expert experts[m], in x's dtype. None where it cannot run.
    a_first: lora_A is the factor applied first, else lora_B."""
    if not (x.is_cuda and moe_triton_kernels_available(x.device)) or torch.is_grad_enabled() or triton is None:
        return None
    rank = weight_A.shape[0] // num_experts
    width_in, width_out = x.shape[1], base.shape[1]
    if not 0 < rank <= MAX_RANK or not isinstance(scale, (int, float)) \
            or (weight_A.shape[1], weight_B.shape[0]) != ((width_in, width_out) if a_first else (width_out, width_in)) or x.dtype not in _DTYPES \
            or base.dtype not in _DTYPES or weight_A.dtype not in _DTYPES or weight_B.dtype not in _DTYPES \
            or weight_A.device != x.device or weight_B.device != x.device \
            or type(weight_A) not in _PLAIN or type(weight_B) not in _PLAIN:
        return None
    A = (weight_A, _strides(weight_A, True, num_experts, rank, rank_major))
    B = (weight_B, _strides(weight_B, False, num_experts, rank, rank_major))
    (first, first_strides), (second, second_strides) = (A, B) if a_first else (B, A)
    args = (base.contiguous(), x.contiguous(), experts, first, second, first_strides, second_strides, rank, float(scale))
    if torch.compiler.is_compiling():
        return None if _OP is None else _OP(*args)
    return _impl(*args)


def _base(x, weight, scales, glob, counts, kind, transpose_b, extra):
    """The routed base product as its float32 sum. weight, scales, glob: what the format `kind` stores."""
    fp32 = torch.float32
    if kind in ("nvfp4", "mxfp8"):
        from unsloth_zoo.mxfp4_gemm import packed_grouped_mm
        out = torch.empty((x.shape[0], extra[0]), dtype = fp32, device = x.device)
        return packed_grouped_mm(x, weight, scales, None if glob.numel() == 0 else glob, counts, kind, transpose_b, bool(extra[1]), out = out)
    if kind == "mxfp4":
        from unsloth_zoo.mxfp4_gemm import mxfp4_grouped_mm
        out = torch.empty((x.shape[0], extra[0]), dtype = fp32, device = x.device)
        return mxfp4_grouped_mm(x, weight, scales, counts, transpose_b = transpose_b, out = out)
    if kind == "fp8":
        from unsloth_zoo.temporary_patches.moe_fp8_grouped import _grouped_eager
        return _grouped_eager(x, weight, scales, counts, transpose_b, tuple(extra[1:3]), out_dtype = fp32)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg, moe_utils as mu
    if (mu._triton_grouped_mm_rows_ok_at_run(x, *weight.shape) or mu._cuda_capturing(x.device)) and mg.triton_grouped_available(x.device):
        E, K, N = weight.shape
        config = mg.generic_gemm_config(x.shape[0], E, N, K, x.device, x.dtype)
        return mg.grouped_gemm(x, weight, counts, fp32, b_trans = False, num_experts = E, config = config, backend = "triton", ends = True)
    return mu._grouped_mm_eager_all_rows(x, weight, counts).to(fp32)


def _register_base():
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:
        return torch.ops.unsloth_zoo.routed_base_fp32_v1.default
    except (AttributeError, RuntimeError):
        pass
    from typing import List

    @custom_op("unsloth_zoo::routed_base_fp32_v1", mutates_args = ())
    def op(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, glob: torch.Tensor, counts: torch.Tensor,
           kind: str, transpose_b: bool, extra: List[int]) -> torch.Tensor:
        with torch.no_grad():
            return _base(x, weight, scales, glob, counts, kind, transpose_b, extra)

    @op.register_fake
    def _(x, weight, scales, glob, counts, kind, transpose_b, extra):
        return x.new_empty((x.shape[0], extra[0]), dtype = torch.float32)

    return torch.ops.unsloth_zoo.routed_base_fp32_v1.default


try:
    _BASE_OP = _register_base()
except Exception:  # pragma: no cover
    _BASE_OP = None


def _none(x):
    return x.new_empty((0,), dtype = torch.float32)


def _call_base(x, *args):
    if torch.compiler.is_compiling():
        return None if _BASE_OP is None else _BASE_OP(x, *args)
    ROUTED_LORA_STATS["base_fp32"] += 1
    return _base(x, *args)


def routed_base_fp32(x, offsets, counts, layout = None, source = None, weight_provider = None):
    """x [M, in] @ its expert's frozen weight as a float32 [M, out], or None where the format's own kernel does not run
    (the 16-bit product is then used, as without this file). layout: a packed stack's (param, transpose_b); else source
    and weight_provider give a dense [E, in, out] stack."""
    if torch.is_grad_enabled() or triton is None or x.dtype not in (torch.bfloat16, torch.float16) or not x.is_cuda:
        return None
    x = x.contiguous()
    if layout is None:
        return _dense_base(x, offsets, source, weight_provider)
    param, transpose_b = layout
    counts, transpose_b = counts.to(device = x.device), bool(transpose_b)
    kind = getattr(param, "packed_format", None)
    if kind == "fp8_block":
        from unsloth_zoo.temporary_patches.moe_fp8_grouped import _FP8_DTYPE, _out_cols
        w = param.data.view(_FP8_DTYPE)
        return _call_base(x, w, param.packed_scales.to(w.device), _none(x), counts.to(torch.int32), "fp8", transpose_b,
                          [_out_cols(w, transpose_b), *(int(b) for b in param.packed_block)])
    if kind in ("nvfp4", "mxfp8"):
        from unsloth_zoo.packed_experts import _fused_grouped_ok, _out_dim
        if not _fused_grouped_ok(x, param.data, kind):
            return None
        scales, glob = param._companions()
        return _call_base(x, param.data, scales, _none(x) if glob is None else glob, counts, kind, transpose_b,
                          [_out_dim(param.data, kind, transpose_b), int(param.packed_global_mode == "multiply")])
    if getattr(param, "mxfp4_scales", None) is not None:
        from unsloth_zoo.temporary_patches.moe_utils import _mxfp4_fused_enabled
        if not _mxfp4_fused_enabled(param, x.dtype, x.shape[0]):
            return None
        blocks = param.data
        return _call_base(x, blocks, param.mxfp4_scales.to(blocks.device), _none(x), counts, "mxfp4", transpose_b,
                          [blocks.shape[1] if transpose_b else blocks.shape[2] * 32])
    return None


def _dense_base(x, offsets, source, weight_provider):
    """Where moe_lora_fold would add whole LoRA stacks inside the grouped GEMM's own sum: the same kernel, its sum kept."""
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg, moe_lora_fold as fold, moe_utils as mu
    param = fold._base_param(source)
    if not fold.lora_fold_enabled() or getattr(param, "requires_grad", False) or getattr(param, "device", x.device) != x.device:
        return None
    if not (mu.HAS_BNB and mu.Params4bit is not None and isinstance(param, mu.Params4bit)) and getattr(param, "dtype", None) != x.dtype:
        return None
    index = x.device.index
    if mu._triton_grouped_mm_max_rows(index, "lora") == 0 or mu._triton_grouped_mm_needs_k_major(index):
        return None
    if not torch.compiler.is_compiling() and (mu._raw_triton_launch_traced() or not mg.triton_grouped_available(x.device)):
        return None
    weight = weight_provider()
    if not mu._triton_grouped_mm_rows_ok(x.device, x.shape[0], *weight.shape):
        return mu._grouped_mm_with_backward_fix(x, weight, offsets)     # another kernel's 16-bit product
    return _call_base(x, weight, _none(x), _none(x), offsets, "dense", False, [weight.shape[2]])
