# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Inkling 2 MoE experts (transformers >= 5.24) need _apply_gate, else backends use act_fn(gate) * up."""

import contextlib
import functools
from typing import List

import torch

from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING
from .utils import UNSLOTH_DECODE_COMPILE, logger, torch_compiler_disable_unless_decode

__all__ = [
    "patch_inkling2_moe_experts",
    "INKLING2_EXPERT_CLASSES",
    "INKLING2_DEQUANT_SCRATCH_FRACTION",
    "INKLING2_REPLAY_PIN_CAPABILITIES",
    "INKLING2_EXPERT_CACHE_DEFAULT",
    "inkling2_residual_eager_unless_decode",
    "inkling2_block_residual_reference",
    "inkling2_block_residual_op",
]

# A 4-bit expert stack over twice this share of the card that does not fit free memory is read in chunks.
INKLING2_DEQUANT_SCRATCH_FRACTION = 0.025
INKLING2_REPLAY_PIN_CAPABILITIES = ((8, 9),)
INKLING2_EXPERT_CACHE_DEFAULT = True

INKLING2_EXPERT_CLASSES = (
    ("transformers.models.inkling2.modeling_inkling2", "Inkling2Experts"),
    ("transformers.models.inkling2_loop.modeling_inkling2_loop", "Inkling2LoopExperts"),
)


def patch_inkling2_moe_experts():
    import importlib

    for module_name, class_name in INKLING2_EXPERT_CLASSES:
        try:
            klass = getattr(importlib.import_module(module_name), class_name)
        except Exception:
            continue
        if not callable(getattr(klass, "_apply_gate", None)):
            # Layout changed upstream: keep the native forward rather than guess the activation.
            continue
        klass._unsloth_own_apply_gate = True
        klass._unsloth_moe_fp32_reference = True
        klass._unsloth_dequant_scratch_fraction = INKLING2_DEQUANT_SCRATCH_FRACTION
        klass._unsloth_replay_pin_capabilities = INKLING2_REPLAY_PIN_CAPABILITIES
        # 16-bit expert cache defaults on for Linux CUDA cards over 24 GB; UNSLOTH_MOE_EXPERT_CACHE=0 disables it.
        klass._unsloth_expert_cache_default = INKLING2_EXPERT_CACHE_DEFAULT
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: {class_name} uses its own softcapped SwiGLU in the MoE backends.")


TEMPORARY_PATCHES.append(patch_inkling2_moe_experts)


# Inductor (dynamic = True, CUDA) gives wrong input grads for one query over 3+ blocks, so the ops stay eager.
def inkling2_block_residual_reference(block_states, partial_block_states, query, eps, sdpa = False):
    """transformers' BlockAttentionResidual; stacks [..., num_queries, hidden], not unbound."""
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim = -2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim = True) + eps)
    hidden = stacked.shape[-1]
    q = query.float().view(-1, hidden)
    if sdpa:
        # Cast after the expand so grads accumulate in fp32; torch.func.vjp may fail under autocast on torch 2.10.
        q, k, v = q.expand(*stacked.shape[:-2], -1, -1), stacked, stacked
        device_type = stacked.device.type
        autocast, autocast_dtype = _autocast_state(device_type)
        if autocast:
            q, k, v = q.to(autocast_dtype), k.to(autocast_dtype), v.to(autocast_dtype)
        with torch.autocast(device_type, enabled = False):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale = hidden ** -0.5)
    # Scale the fp32 query first, since unscaled fp16 autocast scores could overflow to inf.
    scores = torch.matmul(q * hidden ** -0.5, stacked.transpose(-1, -2))  # [..., num_queries, blocks]
    return torch.matmul(torch.softmax(scores, dim = -1, dtype = torch.float32), stacked)


def _autocast_state(device_type):
    # Autocast state is passed in: compiled op body runs outside the caller's autocast region.
    try:
        return torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type)
    except Exception:  # older torch: per-device getters
        if device_type == "cpu":
            return torch.is_autocast_cpu_enabled(), torch.get_autocast_cpu_dtype()
        return torch.is_autocast_enabled(), torch.get_autocast_gpu_dtype()


def _residual_under(device_type, autocast, autocast_dtype, sdpa, block_states, partial_block_states, query, eps):
    with torch.autocast(device_type, dtype = autocast_dtype, enabled = autocast):
        out = inkling2_block_residual_reference(block_states, partial_block_states, query, eps, sdpa)
    return out.to(autocast_dtype if autocast else torch.float32)  # the dtype the fake promises


@contextlib.contextmanager
def _without_saved_tensors_hooks():
    autograd = torch._C._autograd
    top_hooks = getattr(autograd, "_top_saved_tensors_default_hooks", None)  # torch < 2.7 lacks it
    if top_hooks is None:
        yield
        return
    stack = []
    try:
        while (top := top_hooks(True)) is not None:
            stack.append(top)
            autograd._pop_saved_tensors_default_hooks()
        yield
    finally:
        for pack, unpack in reversed(stack):
            autograd._push_saved_tensors_default_hooks(pack, unpack)


_RESIDUAL_OP = None
try:
    @torch.library.custom_op("unsloth_zoo::inkling2_block_residual", mutates_args = ())
    def _residual_op(block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor,
                     eps: float, device_type: str, autocast: bool, autocast_dtype: torch.dtype,
                     sdpa: bool) -> torch.Tensor:
        with torch.no_grad():
            return _residual_under(
                device_type, autocast, autocast_dtype, sdpa, block_states, partial_block_states, query, eps,
            ).contiguous()

    @_residual_op.register_fake
    def _residual_fake(block_states, partial_block_states, query, eps, device_type, autocast, autocast_dtype, sdpa):
        hidden = partial_block_states.shape[-1]
        return partial_block_states.new_empty(
            (*partial_block_states.shape[:-1], query.numel() // hidden, hidden),
            dtype = autocast_dtype if autocast else torch.float32)

    @torch.library.custom_op("unsloth_zoo::inkling2_block_residual_backward", mutates_args = ())
    def _residual_backward_op(grad: torch.Tensor, block_states: torch.Tensor, partial_block_states: torch.Tensor,
                              query: torch.Tensor, eps: float, device_type: str, autocast: bool,
                              autocast_dtype: torch.dtype, sdpa: bool) -> List[torch.Tensor]:
        # Re-enters the forward's autocast, not the backward's; torch.func refuses saved tensor hooks.
        with _without_saved_tensors_hooks():
            _, vjp = torch.func.vjp(
                lambda b, p, q: _residual_under(device_type, autocast, autocast_dtype, sdpa, b, p, q, eps),
                block_states, partial_block_states, query)
            vjp_grads = vjp(grad)
        taken = {t.untyped_storage().data_ptr() for t in (grad, block_states, partial_block_states, query)}
        grads = []
        for g in vjp_grads:
            # Contiguous, as the fake promises; op outputs may not alias its inputs or each other.
            g = g.contiguous()
            ptr = g.untyped_storage().data_ptr()
            grads.append(g.clone() if ptr in taken else g)
            taken.add(ptr)
        return grads

    @_residual_backward_op.register_fake
    def _residual_backward_fake(grad, block_states, partial_block_states, query, eps, device_type, autocast,
                                autocast_dtype, sdpa):
        return [t.new_empty(t.shape) for t in (block_states, partial_block_states, query)]

    def _residual_setup_context(ctx, inputs, output):
        block_states, partial_block_states, query, eps, device_type, autocast, autocast_dtype, sdpa = inputs
        ctx.save_for_backward(block_states, partial_block_states, query)
        ctx.state = (eps, device_type, autocast, autocast_dtype, sdpa)

    def _residual_backward(ctx, grad):
        block_states, partial_block_states, query = ctx.saved_tensors
        grads = torch.ops.unsloth_zoo.inkling2_block_residual_backward(
            grad.contiguous(), block_states, partial_block_states, query, *ctx.state)
        return grads[0], grads[1], grads[2], None, None, None, None, None

    _residual_op.register_autograd(_residual_backward, setup_context = _residual_setup_context)
    _RESIDUAL_OP = _residual_op
except Exception:  # torch without torch.library.custom_op: the plain compiler boundary stays
    _RESIDUAL_OP = None


def inkling2_block_residual_op(block_states, partial_block_states, query, eps, sdpa = False):
    device_type = partial_block_states.device.type
    autocast, autocast_dtype = _autocast_state(device_type)
    return _RESIDUAL_OP(block_states, partial_block_states, query, eps, device_type, autocast, autocast_dtype,
                        bool(sdpa))


def _residual_inputs(args, kwargs):
    # The compiler's generated forward passes both by name.
    if not kwargs and len(args) == 2:
        return args
    if len(args) + len(kwargs) != 2:
        return None
    names = ("block_states", "partial_block_states")
    got = dict(zip(names, args))
    for name, value in kwargs.items():
        if name not in names or name in got:
            return None
        got[name] = value
    return got["block_states"], got["partial_block_states"]


def _has_hooks(module):
    # The op computes the norm inline, so a hook on it (or a global module hook) would silently not run.
    names = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    if any(len(getattr(module, name, None) or ()) for name in names):
        return True
    names = ("_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks",
             "_global_backward_pre_hooks")
    return any(len(getattr(torch.nn.modules.module, name, None) or ()) for name in names)


def _norm_eps(norm):
    # transformers 5.24 stores `eps`; 5.25+ renamed it to `variance_epsilon`.
    eps = getattr(norm, "variance_epsilon", None)
    return getattr(norm, "eps", None) if eps is None else eps


def _residual_op_eps(module, args):
    # transformers 5.23 has no module config.
    if _RESIDUAL_OP is None or args is None:
        return None
    query, norm = getattr(module, "query", None), getattr(module, "norm", None)
    eps = _norm_eps(norm)
    if not isinstance(query, torch.Tensor) or not type(norm).__name__.endswith("UnweightedRMSNorm"):
        return None
    if not isinstance(eps, float) or len(list(norm.parameters())) != 0 or _has_hooks(norm):
        return None
    config = getattr(module, "config", None)
    if config is not None and getattr(config, "_attn_implementation", None) not in ("eager", "sdpa"):
        return None
    if not all(isinstance(x, torch.Tensor) for x in args) or args[0].shape[-1] != query.shape[-1]:
        return None
    return eps


def inkling2_residual_eager_unless_decode(func):
    """Inside a compiled training graph the residual runs as an opaque op, without a graph break."""
    disabled = torch_compiler_disable_unless_decode(func)
    plain = getattr(func, "_unsloth_undisabled", func)

    @functools.wraps(plain)
    def forward(self, *args, **kwargs):
        if torch.compiler.is_compiling() and not UNSLOTH_DECODE_COMPILE[0]:
            inputs = _residual_inputs(args, kwargs)
            eps = _residual_op_eps(self, inputs)
            if eps is not None:
                config = getattr(self, "config", None)
                sdpa = config is None or config._attn_implementation == "sdpa"
                return inkling2_block_residual_op(inputs[0], inputs[1], self.query, eps, sdpa).unbind(-2)
        return disabled(self, *args, **kwargs)
    forward._unsloth_undisabled = plain
    return forward
