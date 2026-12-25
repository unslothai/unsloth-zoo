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

"""Decode through oneDNN-packed weights: torch.mm would reorder the whole weight for every decoded token."""

import functools
import os
import platform
import weakref

import torch
import torch.nn.functional as F

from .fp16_decode import _MAX_ROWS, _candidates, _key

__all__ = ["onednn_decode", "release_onednn_decode", "ENGAGED"]

ENGAGED = [0]

_RAM_SHARE = 0.25
_PACKS = weakref.WeakKeyDictionary()


def _enabled():
    return os.environ.get("UNSLOTH_CPU_ONEDNN_DECODE", "").strip().lower() not in ("0", "false", "no", "off")


def _pack(weight, dtype, rows):
    return torch.ops.mkldnn._reorder_linear_weight(weight.detach().to(dtype).contiguous(), rows)


def _multiply(x, packed, bias):
    return torch.ops.mkldnn._linear_pointwise(x, packed, bias, "none", [], "")


def _amx():
    try:
        return torch.cpu._is_amx_tile_supported()
    except Exception:
        from .runtime import cpu_flags
        return "amx_tile" in cpu_flags()


@functools.cache
def _available(dtype):
    if platform.system() == "Darwin" or not torch.backends.mkldnn.is_available():
        return False  # macOS multiplies through Accelerate, not measured against oneDNN
    if dtype == torch.bfloat16 and _amx():
        return False  # gains too little there for a second copy of the weights
    try:
        generator = torch.Generator().manual_seed(0)
        weight = torch.randn(48, 40, generator = generator).to(dtype)
        bias = torch.randn(48, generator = generator).to(dtype)
        x = torch.randn(4, 40, generator = generator).to(dtype)
        y = _multiply(x, _pack(weight, dtype, 4), bias)
        want = F.linear(x.double(), weight.double(), bias.double())
        return bool(y.dtype == dtype and y.shape == (4, 48)
                    and torch.allclose(y.double(), want, atol = 1e-5 if dtype == torch.float32 else 0.05, rtol = 1e-2))
    except Exception:
        return False


def _autocast_dtype():
    try:
        return torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else None
    except (TypeError, AttributeError):
        return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None


def _decode_forward(module, owner, key, dtype, packed, forward):
    def wrapped(x, *args, **kwargs):
        rows = x.numel() // x.shape[-1] if x.dim() and x.shape[-1] else 0
        # Key checked per call: PEFT unmerges a disabled adapter inside its forward, right before this call.
        if args or kwargs or not 2 <= rows <= _MAX_ROWS or torch.is_grad_enabled() or x.device.type != "cpu" \
                or (_autocast_dtype() or x.dtype) != dtype or _key(module, owner) != key:
            return forward(x, *args, **kwargs)
        bias = None if module.bias is None else module.bias.to(dtype)
        y = _multiply(x.reshape(rows, x.shape[-1]).to(dtype).contiguous(), packed, bias)
        ENGAGED[0] += 1
        return y.view(*x.shape[:-1], y.shape[-1])
    return wrapped


def _drop(module):
    """The bytes that are free then."""
    entry = _PACKS.pop(module, None)
    return 0 if entry is None else entry[1].itemsize * module.weight.numel()


def release_onednn_decode(model):
    from .runtime import kept_beside_steps
    if isinstance(model, torch.nn.Module):
        kept_beside_steps.changed(-sum(map(_drop, model.modules())))


def _has_packed_layers(model):
    """Packed GGUF or bitsandbytes 4-bit layers: free RAM is worth more there for their unpacked weights."""
    return any(getattr(m, "_unsloth_gguf_packed_linear", False) or type(m).__name__ == "Linear4bit"
               for m in model.modules())


class onednn_decode:

    def __init__(self, model, rows = None, whole = False):
        self.model, self.rows, self.whole = model, rows, whole
        self.active = 0
        self._patched = []

    def _prepare(self):
        model, rows = self.model, self.rows
        if not _enabled() or not isinstance(model, torch.nn.Module) or not model.training \
                or rows is None or not 2 <= rows <= _MAX_ROWS or _has_packed_layers(model):
            return []
        from .runtime import cpu_bf16_supported, kept_beside_steps, ram_is_short, room_for, room_for_copies
        dtype = torch.bfloat16 if cpu_bf16_supported() else torch.float32
        if not _available(dtype):
            return []
        if ram_is_short():
            release_onednn_decode(model)
        kept_beside_steps.shrink(list(model.modules()), _drop)
        from .ops import Bf16StoredLinear
        autocast = _autocast_dtype()
        ready, todo = [], []
        for module, _, owner in _candidates(model):
            if (autocast or (torch.float32 if type(module) is Bf16StoredLinear else module.weight.dtype)) != dtype:
                continue
            key = _key(module, owner)
            cached = _PACKS.get(module, None)
            if cached is not None and cached[:3] == (key, dtype, rows):
                ready.append((module, owner, key, dtype, cached[3]))
                continue
            if cached is not None:
                del _PACKS[module]
            todo.append((module, owner, key))
        if not todo:
            return ready
        held = sum(module.weight.numel() for module, *_ in ready) * dtype.itemsize
        wanted = sum(module.weight.numel() for module, _, _ in todo) * dtype.itemsize
        room = kept_beside_steps.room(room_for(wanted, lambda: room_for_copies(_RAM_SHARE, held)))
        kept_beside_steps.partial |= wanted > room
        if self.whole and wanted > room:
            return []
        for module, owner, key in todo:
            room -= module.weight.numel() * dtype.itemsize
            if room < 0:
                break
            # inference_mode(False): the packs outlive a caller's inference_mode.
            with torch.inference_mode(False), torch.no_grad():
                packed = _pack(module.weight, dtype, rows)
            _PACKS[module] = (key, dtype, rows, packed)
            kept_beside_steps.changed(module.weight.numel() * dtype.itemsize)
            ready.append((module, owner, key, dtype, packed))
        return ready

    def __enter__(self):
        try:
            ready = self._prepare()
        except Exception:
            ready = []
        for module, owner, key, dtype, packed in ready:
            module.forward = _decode_forward(module, owner, key, dtype, packed, module.forward)
            self._patched.append(module)
        self.active = len(self._patched)
        return self

    def __exit__(self, *exc):
        for module in self._patched:  # _candidates leaves modules with an instance forward out
            module.__dict__.pop("forward", None)
        self._patched = []
        return False
