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

"""LoRA training on a frozen 4-bit / packed GGUF base unpacks every weight twice per step (forward and input gradient).
While Trainer.train runs and RAM is free, each layer keeps the weight it unpacked at its first forward instead. Rollout
packs (dense_decode.py) and these weights together take at most _KEPT_RAM_SHARE of the free RAM."""

import os

import torch
import torch.nn.functional as F

from .dense_decode import _COMPUTE_DTYPES, _TRAINING_BYTES, _autocast_dtype, _decode, _kept_room, _key, _kind

__all__ = ["kept_training_weights", "ENGAGED"]

ENGAGED = [0]


def _enabled():
    return os.environ.get("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "").strip().lower() not in ("0", "false", "no", "off")


def _drop(kept):
    size = kept[2].numel() * kept[2].element_size()
    _TRAINING_BYTES[0] -= size
    kept[:] = None, None, None
    return size


def _kept_forward(module, kind, own, room):
    numel = module.in_features * module.out_features
    kept = [None, None, None]  # dtype, weight key, weight

    def forward(x, *args, **kwargs):
        if args or kwargs or x.device.type != "cpu":
            return own(x, *args, **kwargs)
        autocast = _autocast_dtype()
        # bitsandbytes picks its compute dtype at the layer's first forward.
        dtype = module.compute_dtype if kind == "bnb" else autocast or x.dtype
        if autocast not in (None, dtype) or not getattr(module, "compute_type_is_set", True):
            return own(x)
        if torch.compiler.is_compiling():
            weight = kept[2] if kept[0] == dtype else None
        else:
            key = _key(module, kind)
            weight = kept[2] if kept[0] == dtype and kept[1] == key else None
            if weight is None:
                if not x.numel() or dtype not in _COMPUTE_DTYPES or not torch.is_grad_enabled():
                    return own(x)
                if room[0] is None:
                    room[0] = _kept_room()
                if kept[2] is not None:
                    room[0] += _drop(kept)
                if numel * dtype.itemsize > room[0]:
                    return own(x)
                with torch.inference_mode(False), torch.no_grad():
                    kept[:] = dtype, key, _decode(module, kind, dtype)
                room[0] -= numel * dtype.itemsize
                _TRAINING_BYTES[0] += numel * dtype.itemsize
                weight = kept[2]
            ENGAGED[0] += 1
        if weight is None:
            return own(x)
        y = F.linear(x.to(dtype), weight, None if module.bias is None else module.bias.to(dtype))
        return y.to(x.dtype) if kind == "bnb" else y
    forward._unsloth_kept_weight = kept
    return forward


class kept_training_weights:
    """Wraps the forwards of the frozen 4-bit / packed GGUF layers of ``model``; leaving frees the weights."""

    def __init__(self, model):
        self.model, self._patched = model, []

    def __enter__(self):
        if _enabled() and isinstance(self.model, torch.nn.Module):
            room = [None]  # bytes left, read at the first forward: activations and rollout packs are planned by then
            for module in self.model.modules():
                kind = _kind(module)
                if kind is not None and "forward" not in module.__dict__:
                    module.forward = _kept_forward(module, kind, module.forward, room)
                    self._patched.append(module)
        return self

    def __exit__(self, *exc):
        for module in self._patched:
            kept = getattr(module.__dict__.get("forward"), "_unsloth_kept_weight", None)
            if kept is not None:
                if kept[2] is not None:
                    _drop(kept)
                del module.__dict__["forward"]
        self._patched = []
        return False
