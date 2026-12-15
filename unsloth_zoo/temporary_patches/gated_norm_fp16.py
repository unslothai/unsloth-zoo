# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


"""float16 backward of the gated RMSNorm in Qwen3.5 / Qwen4 gated delta net (linear attention) layers.

The norm runs on core_attn_out rows of shape (tokens * heads, head_v_dim). Rows whose variance is close to zero
amplify the incoming gradient by up to rsqrt(eps) = 1000 (eps 1e-6). transformers already computes the norm in
float32, but its input gradient is cast back to float16 at the norm boundary, so under float16 AMP's GradScaler
(default start 2**16) a few rows of that gradient overflow to +/-inf and become NaN in the gated delta rule
backward. GradScaler then skips the step and halves its scale, repeatedly, during warmup.

The overflow is local to this boundary: the gated delta rule maps those rows back to finite float16 gradients
(the delta rule inputs and the in_proj outputs stay well inside float16). So when a float16 layer would overflow
there, the norm backward (recomputed in float32) hands the delta rule its input gradient divided by an exact power
of two, and the same power of two is multiplied back onto the in_proj_qkv / in_proj_a / in_proj_b output
gradients, before they meet the unscaled in_proj_z branch. Powers of two keep every value bit-exact unless it is
outside float16's range. When nothing would overflow the scale is 1 and the gradients match the unpatched ones
to float16 rounding (closed-form backward, torch.compile'd on CUDA); the forward is the unpatched forward.
bfloat16 / float32 runs, inference and layers whose conv1d / A_log / dt_bias are trainable take the original code.

Opt-in: UNSLOTH_GATED_NORM_FP16=1 (set before importing unsloth) enables it; unset or 0 keeps the original code.
"""

__all__ = [
    "patch_gated_norm_fp16",
]

import os
import sys
import weakref
import importlib
import torch
from .common import (
    TEMPORARY_PATCHES,
    UNSLOTH_ENABLE_LOGGING,
)
from .utils import logger

_PACKAGES = ("qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe", "qwen4")
_MARK = "_unsloth_gated_norm_fp16"
_BOX = "_unsloth_gated_norm_box"
# Rescale only when the float32 input gradient would leave float16 (max 65504); then bring it under 2**13 so the
# delta rule backward has headroom for its own float16 intermediates.
_TRIGGER = 32768.0
_TARGET = 8192.0
_UNSCALED_INPUTS = ("in_proj_qkv", "in_proj_a", "in_proj_b")
_FROZEN_REQUIRED = ("A_log", "dt_bias")
_STATS = {"engaged": 0}
# Per norm class: True once the backward recompute was checked against the original forward, False if it differed.
_RECOMPUTE_OK = {}


def _enabled():
    # Opt-in: on a T4 the patched float16 step is about 2% slower than an unpatched step (no skips vs 8 of 30).
    return os.environ.get("UNSLOTH_GATED_NORM_FP16", "0") == "1"


class _Box:
    # inv: the power of two the norm backward divided out (set in backward); fired: in_proj outputs that carry the
    # unscale hook. Rescaling is allowed only when all of them do, else a scaled gradient could escape.
    __slots__ = ("inv", "fired", "complete")

    def __init__(self):
        self.inv = None
        self.fired = 0
        self.complete = False


def _float16_run(hidden_states):
    if hidden_states.dtype == torch.float16:
        return True
    if hidden_states.dtype != torch.float32:
        return False
    device_type = hidden_states.device.type
    try:
        return torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) == torch.float16
    except Exception:
        return False


_SUPPORTED_ACTIVATIONS = {"silu": "silu", "swish": "silu", "sigmoid": "sigmoid"}


def _activation_name(norm):
    return _SUPPORTED_ACTIVATIONS.get(str(getattr(norm, "activation", "silu")).lower())


def _activation(norm):
    from transformers.activations import ACT2FN
    return ACT2FN[getattr(norm, "activation", "silu")]


def _norm_reference(norm, x_float32, gate, weight, input_dtype):
    """transformers' RMSNormGated forward on an already float32 input (same ops, same order)."""
    variance = x_float32.pow(2).mean(-1, keepdim = True)
    hidden_states = x_float32 * torch.rsqrt(variance + norm.variance_epsilon)
    hidden_states = weight * hidden_states.to(input_dtype)
    hidden_states = hidden_states * _activation(norm)(gate.to(torch.float32))
    return hidden_states.to(input_dtype)


def _gated_norm_backward(x, gate, weight, grad_out, eps: float, sigmoid_gate: bool, need_gate: bool, need_weight: bool):
    """Closed-form backward of transformers' RMSNormGated (norm before gate) for a float16 input, with the input
    gradient divided by 2**k before its float16 cast when it would overflow there. Returns (dx, dgate, dweight, 2**k)."""
    x32 = x.to(torch.float32)
    rstd = torch.rsqrt(x32.pow(2).mean(-1, keepdim = True) + eps)
    normed = x32 * rstd
    product = weight * normed.to(x.dtype)  # forward's `self.weight * hidden_states.to(input_dtype)`
    gate32 = gate.to(torch.float32)
    sig = torch.sigmoid(gate32)
    act = sig if sigmoid_gate else gate32 * sig
    dy = grad_out.to(torch.float32)
    d_product = (dy * act).to(product.dtype)
    d_normed = (d_product * weight).to(torch.float32)
    dx = rstd * (d_normed - normed * (d_normed * normed).mean(-1, keepdim = True))
    # Device-side exponent, no host sync: 0 unless the float32 gradient would leave float16. Capped at 2**15 so the
    # factor itself is a float16 number (the in_proj unscale multiplies in float16).
    amax = dx.abs().amax()
    k = torch.ceil(torch.log2(amax / _TARGET)).clamp(0, 15)
    k = torch.where(torch.isfinite(amax) & (amax > _TRIGGER), k, torch.zeros_like(k))
    dx = (dx * torch.exp2(-k)).to(x.dtype)
    dgate = dweight = None
    if need_gate:
        d_act = sig * (1 - sig) if sigmoid_gate else sig * (1 + gate32 * (1 - sig))
        dgate = (dy * product.to(torch.float32) * d_act).to(gate.dtype)
    if need_weight:
        dweight = (d_product * normed.to(x.dtype)).reshape(-1, x.shape[-1]).sum(0).to(weight.dtype)
    return dx, dgate, dweight, torch.exp2(k)


_COMPILED_BACKWARD = {}


def _backward_impl(device_type):
    """torch.compile'd closed-form backward on CUDA (one fused region instead of ~20 eager kernels), eager elsewhere
    and after any compile failure."""
    if device_type != "cuda" or os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") == "1":
        return _gated_norm_backward
    fn = _COMPILED_BACKWARD.get(device_type)
    if fn is None:
        try:
            from .utils import compile_with_eager_fallback
            fn = compile_with_eager_fallback(_gated_norm_backward, "gated_norm_fp16_backward")
        except Exception:
            fn = _gated_norm_backward
        _COMPILED_BACKWARD[device_type] = fn
    return fn


class _GatedNormFloat16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, box, norm, original_forward):
        with torch.no_grad():
            out = original_forward(norm, x, gate)
        ctx.save_for_backward(x, gate, weight)
        ctx.eps = float(norm.variance_epsilon)
        ctx.sigmoid_gate = _activation_name(norm) == "sigmoid"
        ctx.box = box
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, gate, weight = ctx.saved_tensors
        needs = ctx.needs_input_grad
        args = (x, gate, weight, grad_out.contiguous(), ctx.eps, ctx.sigmoid_gate, bool(needs[1]), bool(needs[2]))
        impl = _backward_impl(x.device.type)
        try:
            grad_x, grad_gate, grad_weight, factor = impl(*args)
        except Exception:
            if impl is _gated_norm_backward:
                raise
            _COMPILED_BACKWARD[x.device.type] = _gated_norm_backward
            grad_x, grad_gate, grad_weight, factor = _gated_norm_backward(*args)
        box = ctx.box
        if box.complete:
            box.inv = factor
        else:
            # A scaled gradient must not escape unscaled: without every hook, undo the division here.
            grad_x = (grad_x.to(torch.float32) * factor).to(x.dtype)
        return grad_x, grad_gate, grad_weight, None, None, None


def _recompute_matches(norm, x, gate, original_forward):
    key = type(norm)
    ok = _RECOMPUTE_OK.get(key)
    if ok is None:
        try:
            with torch.no_grad():
                ref = original_forward(norm, x, gate)
                new = _norm_reference(norm, x.to(torch.float32), gate, norm.weight, x.dtype)
            # Same math, not necessarily the same bits: unsloth may compile the original forward (fused
            # reductions round differently). A different activation / eps / weight use is far outside this.
            err = (ref.float() - new.float()).norm() / ref.float().norm().clamp(min = 1e-12)
            ok = bool(
                _activation_name(norm) is not None
                and ref.dtype == new.dtype and ref.shape == new.shape and float(err) < 1e-2
            )
        except Exception:
            ok = False
        _RECOMPUTE_OK[key] = ok
        if not ok:
            logger.warning(
                f"Unsloth: {key.__name__} differs from the float16 gated norm recompute; "
                "its float16 backward stays unpatched."
            )
    return ok


def _make_norm_forward(original_forward):
    def forward(self, hidden_states, gate = None, *args, **kwargs):
        box = self.__dict__.get(_BOX)
        if (
            box is None
            or args or kwargs
            or gate is None
            or hidden_states.dtype != torch.float16
            or not torch.is_grad_enabled()
            or not (hidden_states.requires_grad or gate.requires_grad or self.weight.requires_grad)
            or not _recompute_matches(self, hidden_states, gate, original_forward)
        ):
            return original_forward(self, hidden_states, gate, *args, **kwargs)
        _STATS["engaged"] += 1
        return _GatedNormFloat16.apply(
            hidden_states, gate, self.weight, box, self, original_forward,
        )

    forward.__wrapped__ = original_forward
    setattr(forward, _MARK, True)
    return forward


def _unscale_hook(owner_ref):
    def hook(module, args, output):
        owner = owner_ref()
        box = owner.__dict__.get(_BOX) if owner is not None else None
        if box is None or not torch.is_tensor(output) or not output.requires_grad:
            return
        def unscale(grad):
            inv = box.inv
            if inv is None:
                return None
            # inv is a power of two <= 2**15, exact in float16: one multiply, no float32 round trip.
            return grad * inv.to(grad.dtype)
        output.register_hook(unscale)
        box.fired += 1
    return hook


def _install_unscale_hooks(layer):
    children = tuple(getattr(layer, name, None) for name in _UNSCALED_INPUTS)
    if any(child is None for child in children):
        return False
    hooked = layer.__dict__.get("_unsloth_gated_norm_hooked")
    if hooked is not None and all(a is b for a, b in zip(hooked[0], children)):
        return True
    if hooked is not None:
        for handle in hooked[1]:
            handle.remove()
    owner_ref = weakref.ref(layer)
    handles = tuple(child.register_forward_hook(_unscale_hook(owner_ref)) for child in children)
    layer.__dict__["_unsloth_gated_norm_hooked"] = (children, handles)
    return True


def _layer_eligible(layer, hidden_states):
    if not _float16_run(hidden_states) or not torch.is_grad_enabled():
        return False
    norm = getattr(layer, "norm", None)
    if norm is None or not getattr(type(norm).forward, _MARK, False):
        return False
    # A trainable conv1d / A_log / dt_bias would get the scaled gradient: keep the original path then.
    conv1d = getattr(layer, "conv1d", None)
    if conv1d is not None and any(p.requires_grad for p in conv1d.parameters()):
        return False
    for name in _FROZEN_REQUIRED:
        param = getattr(layer, name, None)
        if param is not None and param.requires_grad:
            return False
    return _install_unscale_hooks(layer)


def _make_layer_forward(original_forward):
    def forward(self, hidden_states, *args, **kwargs):
        if not _enabled() or not _layer_eligible(self, hidden_states):
            return original_forward(self, hidden_states, *args, **kwargs)
        box = _Box()
        norm = self.norm
        self.__dict__[_BOX] = box
        norm.__dict__[_BOX] = box
        try:
            out = original_forward(self, hidden_states, *args, **kwargs)
            box.complete = box.fired == len(_UNSCALED_INPUTS)
            return out
        finally:
            self.__dict__.pop(_BOX, None)
            norm.__dict__.pop(_BOX, None)

    forward.__wrapped__ = original_forward
    setattr(forward, _MARK, True)
    return forward


def _patch_module(modeling):
    patched = 0
    for name in dir(modeling):
        cls = getattr(modeling, name, None)
        if not isinstance(cls, type) or not issubclass(cls, torch.nn.Module):
            continue
        if getattr(cls, "__module__", None) != modeling.__name__:
            continue
        if name.endswith("RMSNormGated") or name.endswith("GatedDeltaNet"):
            forward = cls.__dict__.get("forward")
            if forward is None or getattr(forward, _MARK, False):
                continue
            make = _make_norm_forward if name.endswith("RMSNormGated") else _make_layer_forward
            cls.forward = make(forward)
            patched += 1
    return patched


def _modeling_names():
    names = [f"transformers.models.{package}.modeling_{package}" for package in _PACKAGES]
    # unsloth's compiled copies of these modeling files (post_compile phase) define their own classes.
    names += sorted(
        name for name in list(sys.modules)
        if name.startswith("unsloth_compiled_module") and any(package in name for package in _PACKAGES)
    )
    return names


def patch_gated_norm_fp16():
    if not _enabled():
        return
    for modname in _modeling_names():
        try:
            modeling = sys.modules.get(modname) or importlib.import_module(modname)
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.info(f"Unsloth: float16 gated norm patch could not import {modname}: {e}")
            continue
        try:
            patched = _patch_module(modeling)
        except Exception as e:
            logger.warning(f"Unsloth: float16 gated norm patch skipped {modname}: {e}")
            continue
        if patched and UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: float16 gated norm backward patched in {modname}.")


TEMPORARY_PATCHES.append(patch_gated_norm_fp16)
