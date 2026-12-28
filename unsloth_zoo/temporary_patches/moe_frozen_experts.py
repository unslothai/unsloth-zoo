# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""One op for a MoE layer's frozen packed experts, so a compiled layer saves only its input and routing."""

__all__ = ["FROZEN_EXPERTS_STATS", "frozen_experts"]

import collections
import os
import threading

import torch

from unsloth_zoo import kept_outputs
from unsloth_zoo import packed_experts as pe

FROZEN_EXPERTS_STATS = collections.Counter()
_TLS = threading.local()


def _switch():
    value = os.environ.get("UNSLOTH_MOE_FROZEN_EXPERTS_OP", "auto").strip().lower()
    return value not in ("0", "false", "no", "off") and (
        value in ("1", "true", "yes", "on") or kept_outputs.measured_platform())


_ENABLED = [_switch()]   # read again at every eager call; a trace uses the last value


def _enabled():
    if not torch.compiler.is_compiling():
        _ENABLED[0] = _switch()
    return _ENABLED[0]


def _stack(codes, scales, glob, key, meta, ints):
    if pe._is_the_stack(codes, scales, glob, key, meta, ints):
        return codes
    return pe._own_rebuild(key, codes if type(codes) is torch.Tensor else codes.as_subclass(torch.Tensor), scales, glob,
                           meta, ints)


def _swiglu(gate_up, grad = None):
    """silu(gate) * up, or with `grad` its gradient in gate_up. Autograd is off inside an op, so both are spelled out."""
    from . import moe_fused_swiglu as fused
    cfg = (fused.ACT_SILU, False, 1.702, 7.0, True)
    triton = fused.fused_swiglu_supported(gate_up) and fused.fused_swiglu_self_check(
        gate_up.device, gate_up.dtype, *cfg[:4])
    if grad is None:
        return (fused._fwd_impl if triton else fused.moe_swiglu_reference)(gate_up, *cfg)
    return (fused._bwd_impl if triton else fused.moe_swiglu_backward_reference)(grad, gate_up, *cfg)


def _route(index, weights, num_experts):
    from . import moe_utils as mu
    counts, order, _ = mu.moe_routing_sort(index, num_experts)
    rows = weights.reshape(-1)[order]
    if rows.dtype == torch.float16:
        rows = rows.to(torch.float32)
    # As in forward_native_grouped_mm: away from zero, so <y, g> = <a, d(a)> / w holds for every weight.
    floored = torch.where(rows >= 0, rows.clamp(min = 1e-12), rows.clamp(max = -1e-12))
    return counts, order, floored


def _key(hidden, index, gate_up):
    return hidden.data_ptr(), tuple(hidden.shape), index.shape[-1], gate_up.data_ptr()


def _forward(hidden, index, weights, gate_up, down, transposed):
    from . import moe_utils as mu
    T, k = index.shape
    M, inner = T * k, gate_up.packed_dims()[1 if transposed[0] else 2]
    _TLS.gate_up = None
    y = kept_outputs.take("experts", [(T, hidden.shape[1])], hidden.dtype)
    gu = kept_outputs.take("expert_gate_up", [(M, inner)], hidden.dtype)
    if y is not None:
        FROZEN_EXPERTS_STATS["skipped"] += 1
        if gu is not None:
            _TLS.gate_up = (_key(hidden, index, gate_up), gu[0])
        return y[0].read()
    FROZEN_EXPERTS_STATS["ran"] += 1
    counts, order, w = _route(index, weights, gate_up.shape[0])
    if gu is not None:
        gu = gu[0].read()
    else:
        gu = pe._own_grouped_impl(hidden[order // k], gate_up, counts, transposed[0])
    out = pe._own_grouped_impl(_swiglu(gu), down, counts, transposed[1])
    y = mu.weighted_unpermute(out, order, w, T, k, out_dtype = hidden.dtype)
    if y is None:
        y = mu.combine_permuted_moe_outputs(out * w.unsqueeze(-1), order, T, k, out_dtype = hidden.dtype)
    del out
    y = y.contiguous()
    kept_outputs.keep("experts", [y])
    kept_outputs.keep("expert_gate_up", [gu], returned = False)
    if kept_outputs.replaying():
        _TLS.gate_up = (_key(hidden, index, gate_up), gu)   # for this replay's backward
    return y


# Limit each FP32 temporary to 16 MiB (or one full row). The custom op
# runs without autograd, so no chunk is saved for another backward pass.
_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _parts(n, width):
    # Balance chunks to avoid a tiny tail selecting a different reduction kernel.
    rows = max(1, _CHUNK_ELEMENTS // max(1, width))
    return max(1, (n + rows - 1) // rows)


def _router_dots(gu, d):
    # The activation is built per chunk too, so no full [M, I] temporary is live.
    if d.numel() <= _CHUNK_ELEMENTS:
        return (_swiglu(gu).float() * d.float()).sum(-1)
    parts = _parts(*d.shape)
    chunks = zip(gu.tensor_split(parts), d.tensor_split(parts))
    return torch.cat([(_swiglu(x).float() * y.float()).sum(-1) for x, y in chunks])


def _combine_input_grad(d_x, order, T, k):
    from . import moe_utils as mu
    if d_x.numel() <= _CHUNK_ELEMENTS:
        return mu.combine_permuted_moe_outputs(d_x, order, T, k)
    # Gather whole tokens in slot order. No full reordered copy of [T * k, H].
    H = d_x.shape[-1]
    slots = mu._inverse_moe_permutation(order, d_x.shape[0]).view(T, k)
    parts = _parts(T, k * H)
    out = d_x.new_empty((T, H))
    for ids, dst in zip(slots.tensor_split(parts), out.tensor_split(parts)):
        torch.sum(d_x.index_select(0, ids.reshape(-1)).view(-1, k, H), dim = 1, out = dst)
    return out


def _backward(grad, hidden, index, weights, gate_up, down, transposed):
    T, k = index.shape
    counts, order, w = _route(index, weights, gate_up.shape[0])
    rows = order // k
    kept, _TLS.gate_up = getattr(_TLS, "gate_up", None), None
    if kept is not None and kept[0] == _key(hidden, index, gate_up):
        gu = kept[1] if isinstance(kept[1], torch.Tensor) else kept[1].read()
        FROZEN_EXPERTS_STATS["gate_up_reused"] += 1
    else:
        gu = pe._own_grouped_impl(hidden[rows], gate_up, counts, transposed[0])
        FROZEN_EXPERTS_STATS["gate_up_recomputed"] += 1
    kept = None
    d = pe._own_grouped_impl(_scaled_rows(grad, order, w, k), down, counts, not transposed[1])
    # No full activation: the router dots build it per chunk, before the gate/up gradient.
    d_w = (_router_dots(gu, d) / w.float()).to(weights.dtype)
    d_gu = _swiglu(gu, d)
    del d, gu
    d_x = pe._own_grouped_impl(d_gu, gate_up, counts, not transposed[0])
    del d_gu
    d_hidden = _combine_input_grad(d_x, order, T, k)
    d_weights = torch.empty_like(d_w).scatter_(0, order, d_w).view(T, k)
    return d_hidden.contiguous(), d_weights


def _scaled_rows(grad, order, w, k):
    from . import moe_triton_kernels as tk
    if tk.moe_triton_kernels_available(grad.device):
        try:
            triton, _, _, kernel, _ = tk._get_kernels()
            grad = grad.contiguous()
            M, H = order.numel(), grad.shape[1]
            out = torch.empty((M, H), dtype = grad.dtype, device = grad.device)
            with tk._launch_device(grad.device):
                kernel[(triton.cdiv(M, 16), triton.cdiv(H, 512))](
                    grad, order, w, out, M, H, k, 16, 512, num_warps = 4, enable_fp_fusion = False)
            return out
        except Exception as exc:
            tk._disable("frozen experts backward", exc)
    M, H = order.numel(), grad.shape[1]
    if M * H <= _CHUNK_ELEMENTS:
        return (grad.float()[order // k] * w.float().unsqueeze(-1)).to(grad.dtype)
    parts = _parts(M, H)
    out = grad.new_empty((M, H))
    for ids, weights, dst in zip(order.tensor_split(parts), w.tensor_split(parts), out.tensor_split(parts)):
        dst.copy_(grad.index_select(0, ids // k).float().mul_(weights.float().unsqueeze(-1)))
    return out


def _run(fn, grad, hidden, index, weights, g, d, transposed):
    head = () if grad is None else (grad,)
    with torch.no_grad(), pe._autocast_off(hidden.device.type):
        return fn(*head, hidden, index, weights, _stack(*g), _stack(*d), transposed)


def _register():
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None or not hasattr(torch.library, "register_autograd"):
        return None
    try:
        return torch.ops.unsloth_zoo.moe_frozen_experts_v1.default
    except (AttributeError, RuntimeError):
        pass
    from typing import List, Tuple
    # Host copies and what the replay left for backward live outside the tensors: never inside a replayed CUDA graph.
    tag = getattr(getattr(torch, "Tag", None), "cudagraph_unsafe", None)
    import inspect
    kwargs = {"tags": (tag,)} if tag is not None and "tags" in inspect.signature(custom_op).parameters else {}

    @custom_op("unsloth_zoo::moe_frozen_experts_v1", mutates_args = (), **kwargs)
    def op(
        hidden: torch.Tensor, index: torch.Tensor, weights: torch.Tensor, g_codes: torch.Tensor,
        g_scales: torch.Tensor, g_glob: torch.Tensor, d_codes: torch.Tensor, d_scales: torch.Tensor,
        d_glob: torch.Tensor, g_key: str, g_meta: str, g_ints: List[int], d_key: str, d_meta: str, d_ints: List[int],
        g_transpose: bool, d_transpose: bool,
    ) -> torch.Tensor:
        return _run(_forward, None, hidden, index, weights, (g_codes, g_scales, g_glob, g_key, g_meta, g_ints),
                    (d_codes, d_scales, d_glob, d_key, d_meta, d_ints), (g_transpose, d_transpose))

    @op.register_fake
    def _(hidden, *args):
        return hidden.new_empty(hidden.shape)

    @custom_op("unsloth_zoo::moe_frozen_experts_grad_v1", mutates_args = (), **kwargs)
    def grad_op(
        grad: torch.Tensor, hidden: torch.Tensor, index: torch.Tensor, weights: torch.Tensor, g_codes: torch.Tensor,
        g_scales: torch.Tensor, g_glob: torch.Tensor, d_codes: torch.Tensor, d_scales: torch.Tensor,
        d_glob: torch.Tensor, g_key: str, g_meta: str, g_ints: List[int], d_key: str, d_meta: str, d_ints: List[int],
        g_transpose: bool, d_transpose: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _run(_backward, grad, hidden, index, weights, (g_codes, g_scales, g_glob, g_key, g_meta, g_ints),
                    (d_codes, d_scales, d_glob, d_key, d_meta, d_ints), (g_transpose, d_transpose))

    @grad_op.register_fake
    def _(grad, hidden, index, weights, *args):
        return hidden.new_empty(hidden.shape), weights.new_empty(weights.shape)

    def setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:9])
        ctx.rest = inputs[9:]

    def backward(ctx, grad):
        d_hidden, d_weights = torch.ops.unsloth_zoo.moe_frozen_experts_grad_v1(
            grad.contiguous(), *ctx.saved_tensors, *ctx.rest)
        return (d_hidden, None, d_weights, *(None,) * 14)

    op.register_autograd(backward, setup_context = setup)
    return torch.ops.unsloth_zoo.moe_frozen_experts_v1.default


# At import: a trace must never be the first caller.
try:
    _OP = _register()
except Exception:  # pragma: no cover
    _OP = None


def _args(param, device):
    """(codes, scales, global, key, meta, ints) for the op, as packed_experts._own_grouped_linear passes them."""
    key = getattr(type(param), "_unsloth_own_key", None)
    symbolic = pe._symbolic_names(param)
    meta = None if key is None or (symbolic and pe._register_own_op_v2() is None) else pe._own_op_meta(param)
    if meta is None or param.packed_format in pe._BUILTIN_FORMATS or param.packed_format == "fp8_block":
        return None
    if torch.compiler.is_compiling():
        scales, glob = param.packed_scales, param.packed_global
        if scales.device != device or (glob is not None and glob.device != device):
            scales, glob = pe._companions_eagerly(param)
    else:
        scales, glob = param._companions()
    if glob is None:
        glob = scales.new_empty((0,))
    values = getattr(param, "packed_symbolic_values", None)
    ints = [] if not symbolic else list(values()) if values is not None else [getattr(param, n) for n in symbolic]
    return param, scales, glob, key, meta, ints


def _frozen_stack(module, name):
    from . import moe_utils as mu
    param = module._parameters.get(name)
    if param is None or getattr(module, name + "_bias", None) is not None or not mu.is_new_packed_expert_param(param):
        return None
    return param


def frozen_experts(module, hidden, index, weights, model_type):
    """The experts' output for `hidden` [T, H], or None: not such a layer, or not under a checkpoint."""
    from . import moe_utils as mu
    if _OP is None or not getattr(module, "training", False) or not _enabled() or not pe._own_op_enabled():
        return None
    gate_up, down = _frozen_stack(module, "gate_up_proj"), _frozen_stack(module, "down_proj")
    if gate_up is None or down is None or hidden.dtype not in (torch.bfloat16, torch.float32) or index.dim() != 2 \
            or weights.shape != index.shape or mu._uses_own_apply_gate(module) or mu._moe_fp32_reference(module) \
            or mu._gate_up_is_interleaved(module) or not mu._moe_gategrad_enabled():
        return None
    act = getattr(module, "act_fn", None)
    if "GptOssExperts" in type(module).__name__ or (act is not None and not mu._act_fn_is_silu(act)):
        return None
    if mu.take_moe_lora_stash(module, "gate_up_proj") is not None or mu.take_moe_lora_stash(module, "down_proj") is not None:
        return None
    from unsloth_zoo import gradient_checkpointing as gc
    if torch.compiler.is_compiling():
        # The routing op's rule: left out of the trace only where no checkpoint will replay the layer.
        if torch.is_grad_enabled() and gc.MOE_ROUTING_OP_UNUSED[0]:
            return None
    elif gc._current_routing_frame(create = False) is None:
        return None
    H = hidden.shape[-1]
    layouts = (mu._mxfp4_expert_layout(gate_up, "gate_up", H, model_type, module),
               mu._mxfp4_expert_layout(down, "down", H, model_type, module))
    if any(l is None or mu._is_fp8_block_layout(l) or l[0] is not p for l, p in zip(layouts, (gate_up, down))):
        return None
    g, d = _args(gate_up, hidden.device), _args(down, hidden.device)
    if g is None or d is None:
        return None
    dtype = pe._autocast_dtype(hidden)
    x = hidden if dtype is None else hidden.to(dtype)
    y = _OP(x, index, weights, *g[:3], *d[:3], *g[3:], *d[3:], bool(layouts[0][1]), bool(layouts[1][1]))
    return y.to(hidden.dtype)
