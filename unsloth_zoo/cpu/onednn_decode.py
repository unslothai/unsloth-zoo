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

"""CPU rollouts (generate in train mode): decode through weights kept in oneDNN's packed layout.

torch.mm reorders the whole weight for every decoded token. Packs are bf16 where the CPU multiplies bf16 itself and
fp32 elsewhere, built once per weight and dropped by for_inference; training forwards, gradients and the loss never
read them. UNSLOTH_CPU_ONEDNN_DECODE=0 turns this off."""

import functools
import os
import platform
import weakref

import torch
import torch.nn.functional as F

from .fp16_decode import _MAX_ROWS, _candidates, _key

__all__ = ["onednn_decode", "release_onednn_decode", "ENGAGED"]

# Decode calls answered from a pack.
ENGAGED = [0]

_RAM_SHARE = 0.25
# module -> (weight key, dtype, rows, pack); weak, so a deepcopy or a freed model carries no packs.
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
    except Exception:  # torch < 2.6
        from .runtime import cpu_flags
        return "amx_tile" in cpu_flags()


@functools.cache
def _available(dtype):
    """Whether this torch build and CPU run oneDNN's packed inner product and it agrees with F.linear."""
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
    except (TypeError, AttributeError):  # torch < 2.4
        return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None


def _decode_forward(module, owner, key, dtype, packed, forward):
    def wrapped(x, *args, **kwargs):
        rows = x.numel() // x.shape[-1] if x.dim() and x.shape[-1] else 0
        # The dtype F.linear computes in here. The key again per call: PEFT unmerges a disabled adapter inside its
        # forward, right before this call.
        if args or kwargs or not 2 <= rows <= _MAX_ROWS or torch.is_grad_enabled() or x.device.type != "cpu" \
                or (_autocast_dtype() or x.dtype) != dtype or _key(module, owner) != key:
            return forward(x, *args, **kwargs)
        bias = None if module.bias is None else module.bias.to(dtype)
        y = _multiply(x.reshape(rows, x.shape[-1]).to(dtype).contiguous(), packed, bias)
        ENGAGED[0] += 1
        return y.view(*x.shape[:-1], y.shape[-1])
    return wrapped


def release_onednn_decode(model):
    """Drops the packs of ``model``'s modules (for_inference: eval-mode generate never reads them)."""
    dropped = 0
    for module in model.modules() if isinstance(model, torch.nn.Module) else ():
        if _PACKS.pop(module, None) is not None:
            dropped += 1
    return dropped


def _has_packed_layers(model):
    """Packed GGUF or bitsandbytes 4-bit layers: free RAM is worth more there for their unpacked weights."""
    return any(getattr(m, "_unsloth_gguf_packed_linear", False) or type(m).__name__ == "Linear4bit"
               for m in model.modules())


class onednn_decode:
    """Context manager: inside, frozen projections and the LM head of a train-mode ``model`` answer no-grad calls of 2
    to _MAX_ROWS rows from their packs. ``active`` counts them; on exit each module's own forward is back. ``whole``:
    no packs at all unless every weight fits."""

    def __init__(self, model, rows = None, whole = False):
        self.model, self.rows, self.whole = model, rows, whole
        self.active = 0
        self._patched = []

    def _prepare(self):
        model, rows = self.model, self.rows
        if not _enabled() or not isinstance(model, torch.nn.Module) or not model.training \
                or rows is None or not 2 <= rows <= _MAX_ROWS or _has_packed_layers(model):
            return []
        from .runtime import _local_world_size, available_ram, cpu_bf16_supported
        dtype = torch.bfloat16 if cpu_bf16_supported() else torch.float32
        if not _available(dtype):
            return []
        from .ops import Bf16StoredLinear
        autocast = _autocast_dtype()
        ready, todo = [], []
        for module, _, owner in _candidates(model):
            # A projection computing in another dtype would never read its pack.
            if (autocast or (torch.float32 if type(module) is Bf16StoredLinear else module.weight.dtype)) != dtype:
                continue
            key = _key(module, owner)
            cached = _PACKS.get(module, None)
            if cached is not None and cached[:3] == (key, dtype, rows):
                ready.append((module, owner, key, dtype, cached[3]))
                continue
            if cached is not None:  # another weight (merged, reloaded, edited in place) or batch: pack it again
                del _PACKS[module]
            todo.append((module, owner, key))
        available = available_ram() if todo else None
        if available is None:
            return ready
        # Every training process on this host reads the same free RAM and builds its own packs.
        # The share covers the packs kept from earlier rollouts too, or each rollout would take a share of what is left.
        world = _local_world_size()
        held = sum(module.weight.numel() for module, *_ in ready) * dtype.itemsize
        room = _RAM_SHARE * (available / world + held) - held
        if self.whole and sum(module.weight.numel() for module, _, _ in todo) * dtype.itemsize > room:
            return []
        for module, owner, key in todo:
            room -= module.weight.numel() * dtype.itemsize
            if room < 0:
                break
            # inference_mode(False): the packs outlive a caller's inference_mode.
            with torch.inference_mode(False), torch.no_grad():
                packed = _pack(module.weight, dtype, rows)
            _PACKS[module] = (key, dtype, rows, packed)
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
