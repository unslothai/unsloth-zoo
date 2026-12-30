# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Folds routed-expert LoRA into the frozen base grouped GEMM: Y = [X | s T] @ [W ; B], T = X @ A."""

__all__ = [
    "LORA_FOLD_STATS",
    "lora_fold_enabled",
    "lora_fold_decline_reason",
    "lora_fold_base_mm",
    "lora_fold_prepare",
    "lora_fold_kept",
]

import collections
import os

import torch

# Eager calls only: traced calls are counted in moe_grouped_fp16.LORA_CALLS.
LORA_FOLD_STATS = {"fold": 0, "kept": 0, "backward": 0, "declined": 0}
LAST_DECLINE = {"reason": None}
DECLINE_REASONS = collections.Counter()


def lora_fold_enabled() -> bool:
    return os.environ.get("UNSLOTH_MOE_LORA_FOLD", "1").strip().lower() not in ("0", "false", "off", "no")


def _mu():
    from unsloth_zoo.temporary_patches import moe_utils
    return moe_utils


def _mg():
    from unsloth_zoo.temporary_patches import moe_grouped_fp16
    return moe_grouped_fp16


def _base_param(source):
    param = source
    while hasattr(param, "base_layer"):
        param = param.base_layer
    return param


def lora_fold_decline_reason(inputs, first, second, source):
    """None when the fold applies, else a short reason. Reads shapes, dtypes and flags only: no host sync."""
    compiling = torch.compiler.is_compiling()
    if compiling and _FOLD_OP is None:
        return "compiling"
    if not lora_fold_enabled():
        return "disabled"
    if not isinstance(inputs, torch.Tensor) or inputs.device.type != "cuda" or inputs.dim() != 2:
        return "device"
    if type(inputs) not in _PLAIN or type(first) not in _PLAIN or type(second) not in _PLAIN:
        return "subclass"   # DTensor / quantized wrappers keep their own dispatch
    dtype = inputs.dtype
    if dtype not in (torch.bfloat16, torch.float16):
        return "dtype"
    if first.dim() != 3 or second.dim() != 3:
        return "shape"
    E, K, r = first.shape
    if second.shape[0] != E or second.shape[1] != r or inputs.shape[1] != K or E == 0 or second.shape[2] == 0:
        return "shape"
    if r > _mg().LORA_FOLD_MAX_RANK:
        return "rank"
    if first.device != inputs.device or second.device != inputs.device:
        return "device"
    param = _base_param(source)
    if getattr(param, "requires_grad", False):
        return "trainable_base"   # the fold returns no dW
    if getattr(param, "device", inputs.device) != inputs.device:
        return "device"           # the kernel reads every operand on this GPU
    mu = _mu()
    if not (mu.HAS_BNB and mu.Params4bit is not None and isinstance(param, mu.Params4bit)):
        if not isinstance(param, torch.Tensor) or param.dtype != dtype:
            return "base_dtype"
    if mu._triton_grouped_mm_max_rows(inputs.device.index, "lora") == 0:
        return "policy"
    if not mu._triton_lora_fold_rows_ok(inputs.device, inputs.shape[0], E, K, second.shape[2]):
        return "policy"
    if not compiling and mu._raw_triton_launch_traced():
        return "traced"
    if mu._triton_grouped_mm_needs_k_major(inputs.device.index):
        # The fold reads both layouts, and N-major is slow on gfx1151; the separated path picks per GEMM.
        return "layout"
    mg = _mg()
    if compiling:
        # Never run the self-check while tracing or key the graph on it: the op body checks at run time.
        if mg.triton is None:
            return "unavailable"
    elif not mg.triton_grouped_available(inputs.device):
        return "unavailable"
    return None


def _fold_mm_impl(inputs, weight, offsets, lora_in, lora_w, scale, part = "fold", experts = None):
    mg = _mg()
    mu = _mu()
    if mu._triton_lora_fold_rows_ok(inputs.device, inputs.shape[0], *weight.shape, part, experts, True) or mu._cuda_capturing(inputs.device):
        if mg.triton_grouped_available(inputs.device):
            return mg.generic_grouped_mm_lora(inputs, weight, offsets, lora_in, lora_w, scale)
        mg.GENERIC_CALLS["fallback"] += 1
    return _separated_mm(inputs, weight, offsets, lora_in, lora_w, scale)


def _separated_mm(inputs, weight, offsets, lora_in, lora_w, scale):
    mu = _mu()
    # Autocast off keeps the inputs' dtype.
    with torch.autocast(device_type = inputs.device.type, enabled = False):
        joins = inputs.dtype == torch.bfloat16 and not mu._cuda_capturing(inputs.device) \
            and mu._grouped_mm_is_a_loop(inputs.device.type, inputs.device.index, inputs.dtype)
        base = None if joins else mu._grouped_mm_eager_all_rows(inputs, weight, offsets)
        E, r, N = lora_w.shape
        if mu._triton_grouped_mm_class_on(inputs.device.index, r, N, E):
            delta = mu._grouped_mm_triton_op_impl(lora_in, lora_w, offsets)
        else:
            delta = mu._grouped_mm_eager_all_rows(lora_in, lora_w, offsets)
        if joins:
            return mu._grouped_addmm_impl(inputs, weight, offsets, delta.mul_(scale), True)   # rounds once
        out = base.add_(delta, alpha = scale)
        # The rank kernel and torch._grouped_mm leave rows past offsets[-1] unwritten: zero them (no host read).
        out.masked_fill_((offsets.new_ones(out.shape[0]).cumsum(0) > offsets[-1]).unsqueeze(-1), 0)
    return out.contiguous()


_PLAIN = (torch.Tensor, torch.nn.Parameter)


def _fold_mm(inputs, weight, offsets, lora_in, lora_w, scale):
    """inputs @ weight[e] + scale * lora_in @ lora_w[e]"""
    if torch.compiler.is_compiling():
        return _FOLD_OP(inputs, weight, offsets, lora_in, lora_w, scale)
    return _mg().generic_grouped_mm_lora(inputs, weight, offsets, lora_in, lora_w, scale)


def _dx_mm(grad, weight_t, offsets, u, first_t, scale, experts = None):
    """The input gradient [dY | s U] @ [W^T ; A^T]: one GEMM, or two where torch's own kernel wins."""
    E, N, K = weight_t.shape
    if _mu()._triton_lora_fold_limit(grad.device.index, "dx", N, K, experts or E) is None:
        return _fold_mm(grad, weight_t, offsets, u, first_t, scale)
    if torch.compiler.is_compiling():
        return _DX_OP(grad, weight_t, offsets, u, first_t, scale, experts or E)
    return _fold_mm_impl(grad, weight_t, offsets, u, first_t, scale, "dx", experts)


def _fold_plan(inputs, weight_of, plan, lora_in, lora_w, scale, dx = False):
    """_fold_mm with only a few experts decoded at a time."""
    out = inputs.new_empty((inputs.shape[0], lora_w.shape[-1])) if len(plan.chunks) > 1 else None
    for experts, lo, hi, offsets in plan.chunks:
        args = inputs[lo:hi], weight_of(experts), offsets, lora_in[lo:hi], lora_w[experts], scale
        part = _dx_mm(*args, lora_w.shape[0]) if dx else _fold_mm(*args)
        if out is None:
            return part
        out[lo:hi] = part
    return out


def _register_fold_op():
    """Never add `from __future__ import annotations` to this module: it breaks torch 2.4 schema inference."""
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.grouped_mm_lora_fold_v1.default
    except (AttributeError, RuntimeError):
        pass
    try:
        @torch.library.custom_op("unsloth_zoo::grouped_mm_lora_fold_v1", mutates_args = ())
        def grouped_mm_lora_fold_v1(inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor,
                                    lora_in: torch.Tensor, lora_w: torch.Tensor, scale: float) -> torch.Tensor:
            return _fold_mm_impl(inputs, weight, offsets, lora_in, lora_w, scale)

        @grouped_mm_lora_fold_v1.register_fake
        def _(inputs, weight, offsets, lora_in, lora_w, scale):
            return inputs.new_empty((inputs.shape[0], lora_w.shape[-1]))

        return torch.ops.unsloth_zoo.grouped_mm_lora_fold_v1.default
    except Exception:
        return None


_FOLD_OP = _register_fold_op()


def _register_dx_op():
    if _FOLD_OP is None:
        return None
    try:
        return torch.ops.unsloth_zoo.grouped_mm_lora_fold_dx_v1.default
    except (AttributeError, RuntimeError):
        pass
    try:
        @torch.library.custom_op("unsloth_zoo::grouped_mm_lora_fold_dx_v1", mutates_args = ())
        def grouped_mm_lora_fold_dx_v1(grad: torch.Tensor, weight_t: torch.Tensor, offsets: torch.Tensor, u: torch.Tensor,
                                       first_t: torch.Tensor, scale: float, experts: int) -> torch.Tensor:
            return _fold_mm_impl(grad, weight_t, offsets, u, first_t, scale, "dx", experts)

        @grouped_mm_lora_fold_dx_v1.register_fake
        def _(grad, weight_t, offsets, u, first_t, scale, experts):
            return grad.new_empty((grad.shape[0], first_t.shape[-1]))

        return torch.ops.unsloth_zoo.grouped_mm_lora_fold_dx_v1.default
    except Exception:
        return None


_DX_OP = _register_dx_op()


def _wgrad(inputs, grad, offsets):
    mu = _mu()
    if torch.compiler.is_compiling():
        return torch.ops.unsloth_zoo.grouped_mm_triton_wgrad(inputs.contiguous(), grad.contiguous(), offsets)
    return mu._grouped_mm_triton_wgrad_impl(inputs.contiguous(), grad.contiguous(), offsets)


def _rank_mm(inputs, weight, offsets):
    # Goes through the dispatcher: Triton or torch._grouped_mm by policy.
    with torch.no_grad():
        return _mu()._grouped_mm_with_backward_fix(inputs, weight, offsets).contiguous()


def _weight_t(provider, weight):
    if weight is not None:
        return weight.transpose(-2, -1)
    transposed = getattr(provider, "transposed", None)
    return transposed() if transposed is not None else provider().transpose(-2, -1)


class _GroupedLoraFold(torch.autograd.Function):
    """Y = X @ W + s (X @ A) @ B; U = dY @ B^T, dX = [dY | s U] @ [W^T ; A^T], dA = s X^T U, dB = s T^T dY."""

    @staticmethod
    def forward(ctx, inputs, first, second, offsets, scaling, weight_provider, recompute, kept, plan = None):
        x = inputs.contiguous()
        t = _rank_mm(x, first, offsets)
        with torch.no_grad():
            if kept is not None:
                out, weight = kept.pop(), None
                LORA_FOLD_STATS["kept"] += 1
            else:
                if plan is None:
                    weight = weight_provider()
                    out = _fold_mm(x, weight, offsets, t, second, scaling)
                else:
                    weight, out = None, _fold_plan(x, weight_provider, plan, t, second, scaling)
                if not torch.compiler.is_compiling():
                    LORA_FOLD_STATS["fold"] += 1
        need_x, need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        keep_weight = need_x and weight is not None and not recompute
        ctx.save_for_backward(
            x if need_a else None, t if need_b else None, first if (need_x or need_a) else None,
            second if (need_x or need_a) else None, weight if keep_weight else None, offsets,
        )
        ctx.weight_provider = weight_provider if (need_x and not keep_weight) else None
        ctx.scaling, ctx.plan = scaling, plan
        return out

    @staticmethod
    def backward(ctx, grad):
        x, t, first, second, weight, offsets = ctx.saved_tensors
        need_x, need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        s = ctx.scaling
        g = grad.contiguous()
        if torch.is_grad_enabled() or (not torch.compiler.is_compiling() and _mu()._raw_triton_launch_traced()):
            return _differentiable_backward(ctx, g, x, t, first, second, weight, offsets, s)
        gx = ga = gb = None
        with torch.no_grad():
            pre, post = _scale_sites(s)
            u = None
            if need_x or need_a:
                u = _rank_mm(g, _scaled(second, pre).transpose(-2, -1), offsets)
            if need_x:
                first_t = first.transpose(-2, -1)
                if ctx.plan is None:
                    gx = _dx_mm(g, _weight_t(ctx.weight_provider, weight), offsets, u, first_t, post)
                else:
                    gx = _fold_plan(g, lambda e: ctx.weight_provider(e).transpose(-2, -1), ctx.plan, u, first_t, post, True)
                if not torch.compiler.is_compiling():
                    LORA_FOLD_STATS["backward"] += 1
            if need_a:
                ga = _wgrad(x, u, offsets)
                if post != 1.0:
                    ga.mul_(post)
            if need_b:
                gb = _wgrad(_scaled(t, pre), g, offsets)
                if post != 1.0:
                    gb.mul_(post)
        return gx, ga, gb, None, None, None, None, None, None


def _scale_sites(s):
    """(pre, post): s on the rank operands for |s| <= 1 (unscaled dY @ B^T could overflow), else on the results."""
    return (s, 1.0) if abs(s) <= 1.0 else (1.0, s)


def _scaled(tensor, s):
    return tensor if s == 1.0 else tensor * s


def _differentiable_backward(ctx, g, x, t, first, second, weight, offsets, s):
    # create_graph=True: torch._grouped_mm terms can be differentiated again.
    mu = _mu()
    need_x, need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
    gx = ga = gb = None
    pre, post = _scale_sites(s)
    u = mu._rows_to(mu._grouped_mm_eager(g, _scaled(second, pre).transpose(-2, -1), offsets), g.shape[0]) \
        if (need_x or need_a) else None
    if need_x:
        gx = mu._rows_to(mu._grouped_mm_eager(g, _weight_t(ctx.weight_provider, weight), offsets)
                         + _scaled(mu._grouped_mm_eager(u, first.transpose(-2, -1), offsets), post), g.shape[0])
    if need_a:
        ga = _scaled(mu._grouped_mm_fp16_wgrad_eager(x, u, offsets), post)
    if need_b:
        gb = _scaled(mu._grouped_mm_fp16_wgrad_eager(_scaled(t, pre), g, offsets), post)
    return gx, ga, gb, None, None, None, None, None, None


_SCALE_MIN, _SCALE_MAX = 2.0 ** -24, 2.0 ** 24


def _scale_folds(scaling, dtype):
    if isinstance(scaling, bool) or not isinstance(scaling, (int, float)):
        return False   # a tensor scaling would need a host read
    if not _SCALE_MIN <= abs(scaling) <= _SCALE_MAX:   # also NaN
        return False
    # fp16, |s| < 1: s * B and s * T would underflow in fp16.
    return not (dtype == torch.float16 and abs(scaling) < 1.0)


def _prepare_lora(inputs, lora):
    first, second, scaling = lora
    if not _scale_folds(scaling, inputs.dtype):
        return None
    first = first.to(inputs.dtype).contiguous()
    second = second.to(inputs.dtype).contiguous()
    first, second = _mu()._pad_lora_rank_for_grouped_mm(first, second, inputs)
    return first, second, float(scaling)


def _decline(reason):
    if not torch.compiler.is_compiling():   # a traced global write would re-trace every call
        LORA_FOLD_STATS["declined"] += 1
        DECLINE_REASONS[reason] += 1
        LAST_DECLINE["reason"] = reason
    return None


def lora_fold_base_mm(inputs, offsets, weight_provider, recompute, lora, source, plan = None):
    """None means the caller keeps the separated path. plan: the experts to decode, in chunks."""
    first, second, scaling = lora
    reason = lora_fold_decline_reason(inputs, first, second, source)
    if reason is not None:
        return _decline(reason)
    prepared = _prepare_lora(inputs, lora)
    if prepared is None:
        return _decline("scaling")
    first, second, scaling = prepared
    return _GroupedLoraFold.apply(inputs, first, second, offsets, scaling, weight_provider, recompute, None, plan)



def lora_fold_prepare(inputs, lora, source):
    first, second, scaling = lora
    reason = lora_fold_decline_reason(inputs, first, second, source)
    if reason is not None:
        return _decline(reason)
    prepared = _prepare_lora(inputs, lora)
    if prepared is None:
        return _decline("scaling")
    return prepared


def lora_fold_kept(inputs, offsets, weight_provider, prepared, slot, proj):
    """The checkpoint keeps the output with the LoRA in it: added to a kept 16-bit base, a small LoRA is rounded away."""
    first, second, scaling = prepared
    proj = f"{proj}_lora"
    kept = slot.take(proj, inputs.shape[0], inputs.dtype, inputs.device) if slot.replaying else None
    # The list hides the kept output from autograd.
    out = _GroupedLoraFold.apply(
        inputs, first, second, offsets, scaling, weight_provider, True, None if kept is None else [kept],
    )
    if not slot.replaying:
        slot.store(proj, out.detach())
    return out
