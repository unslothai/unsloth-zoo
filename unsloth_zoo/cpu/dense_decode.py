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

"""generate() on the CPU with packed weights: unpack each one once per call, not once per token.

A packed GGUF projection and a bitsandbytes 4-bit one decode their whole weight in every forward. That is a small part
of a training step (1024 rows share one decode), but a rollout decodes a few rows per token, so unpacking took most of
a GRPO step. Inside `dense_decode(model)` every frozen packed projection keeps the weight its first forward decoded,
in the dtype of that forward, and multiplies with it: the same F.linear on the same values, so the same tokens.

The copies live until the generate call returns, which gives their RAM back, and only use RAM that is free: at most _RAM_SHARE of it, and
_RAM_RESERVE stays free for the KV cache. When not all of them fit, the first projections get one and the others
decode per token as before. UNSLOTH_CPU_DENSE_DECODE=0 turns it off."""

import copy
import os

import torch
import torch.nn.functional as F

__all__ = ["dense_decode", "ENGAGED"]

# Calls answered from a kept weight (tests and benchmarks read it).
ENGAGED = [0]

_RAM_SHARE = 0.5
_RAM_RESERVE = 1 << 30
# Fewer new tokens than this do not repay holding the weights.
_MIN_NEW_TOKENS = 3
_COMPUTE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _enabled():
    return os.environ.get("UNSLOTH_CPU_DENSE_DECODE", "").strip().lower() not in ("0", "false", "no", "off")


def _kind(module):
    """"gguf", "bnb", or None for a module this file leaves alone."""
    if "forward" in module.__dict__:  # an instance forward (a hook that wraps it) would be bypassed
        return None
    if getattr(module, "_unsloth_gguf_packed_linear", False):
        packed = module._parameters.get("weight_packed", None)
        if packed is None or packed.device.type != "cpu" or packed.dim() != 2 or packed.requires_grad \
                or "_unsloth_gguf_packed_home" in module.__dict__:
            return None
        return "gguf"
    if type(module).__name__ == "Linear4bit" and type(module).__module__.startswith("bitsandbytes."):
        weight = module.weight
        state = getattr(weight, "quant_state", None)
        if state is None or weight.device.type != "cpu" or weight.requires_grad or module.compute_dtype is None \
                or getattr(state, "packing_format_for_cpu", False) \
                or tuple(state.shape) != (module.out_features, module.in_features):
            return None
        # Outside training bitsandbytes repacks the weight for its own fused CPU kernel where it has one.
        if not module.training and getattr(module, "support_avx512bf16_for_cpu", False):
            return None
        return "bnb"
    return None


def _packed(module, kind):
    return module._parameters["weight_packed"] if kind == "gguf" else module.weight


def _key(module, kind):
    packed = _packed(module, kind)
    return packed.data_ptr(), packed._version


def _decode(module, kind, dtype):
    if kind == "gguf":
        return module.dequantize_weight(dtype)
    from bitsandbytes.functional import dequantize_4bit
    state = copy.copy(module.weight.quant_state)
    state.dtype = dtype
    return dequantize_4bit(module.weight.data, quant_state = state).reshape(state.shape).to(dtype)


def _autocast_dtype():
    try:
        return torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else None
    except (TypeError, AttributeError):  # torch < 2.4
        return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None


def _dense_forward(module, kind, forward):
    kept = {}

    def wrapped(x, *args, **kwargs):
        if args or kwargs or torch.is_grad_enabled() or x.device.type != "cpu" or not x.numel():
            return forward(x, *args, **kwargs)
        autocast = _autocast_dtype()
        dtype = module.compute_dtype if kind == "bnb" else (autocast or x.dtype)
        # bitsandbytes computes in compute_dtype under autocast too, so another autocast dtype keeps its own path.
        if dtype not in _COMPUTE_DTYPES or autocast not in (None, dtype):
            return forward(x)
        key = (dtype, _key(module, kind))
        weight = kept.get(key, None)
        if weight is None:
            kept.clear()
            weight = kept[key] = _decode(module, kind, dtype)
        ENGAGED[0] += 1
        bias = None if module.bias is None else module.bias.to(dtype)
        y = F.linear(x.to(dtype), weight, bias)
        return y.to(x.dtype) if kind == "bnb" else y
    return wrapped


def _element_size():
    """Bytes per weight a rollout computes in: 2 where the CPU multiplies bf16 itself, else 4."""
    from .runtime import cpu_bf16_supported
    return 2 if cpu_bf16_supported() else 4


class dense_decode:
    """Context manager around one generate() call; `active` counts the projections that may keep their weight."""

    def __init__(self, model, new_tokens = None):
        self.model, self.new_tokens = model, new_tokens
        self.active = 0
        self._patched = []

    def _fitting(self):
        if not _enabled() or not isinstance(self.model, torch.nn.Module) or \
                (self.new_tokens is not None and self.new_tokens < _MIN_NEW_TOKENS):
            return []
        found = [(module, kind) for module in self.model.modules() if (kind := _kind(module)) is not None]
        if not found:
            return []
        from .runtime import _local_world_size, available_ram
        available = available_ram()
        if available is None:
            return []
        # Every training process on this host reads the same free RAM and keeps its own weights.
        room = min(_RAM_SHARE * available, available - _RAM_RESERVE) / _local_world_size()
        size, chosen = _element_size(), []
        for module, kind in found:
            # A model loaded in float32 computes in it on a bf16 CPU too.
            compute = getattr(module, "compute_dtype", None)
            room -= max(size, compute.itemsize if compute is not None else 0) * module.in_features * module.out_features
            if room < 0:
                break
            chosen.append((module, kind))
        return chosen

    def __enter__(self):
        try:
            chosen = self._fitting()
        except Exception:
            chosen = []
        for module, kind in chosen:
            module.forward = _dense_forward(module, kind, module.forward)
            self._patched.append(module)
        self.active = len(self._patched)
        return self

    def __exit__(self, *exc):
        for module in self._patched:
            module.__dict__.pop("forward", None)
        if self._patched:
            from .runtime import _trim_if_idle
            _trim_if_idle()  # glibc keeps freed blocks this size; inside Trainer.train the next step reuses them
        self._patched = []
        return False
