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
While Trainer.train runs and RAM is free, each layer keeps the weight it unpacked instead, from its third forward on: the
steps before show how much RAM is free at their peak. Rollout packs (dense_decode.py) and these weights together take at
most _KEPT_RAM_SHARE of the free RAM; these weights leave training_ram_reserve() free at the peak of a step."""

import functools
import os
import sys
import threading
import weakref

import torch
import torch.nn.functional as F

from .dense_decode import (
    _COMPUTE_DTYPES, _TRAINING, _TRAINING_BYTES, _autocast_dtype, _decode, _is_current, _kept_room, _key, _kind, _packed,
    release_answer_weights, release_kept_packs,
)

__all__ = ["kept_training_weights", "ENGAGED"]

ENGAGED = [0]

_WATCHED_FORWARDS = 2  # of one layer: a second forward of the same step (checkpoint recompute, rejected answers) counts


def _wanted(kind):
    """bitsandbytes unpacks nf4 so fast on Linux that keeping it gains 0 to 6% of a step: not worth 2 to 4 bytes per weight."""
    setting = os.environ.get("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "").strip().lower()
    if setting in ("0", "false", "no", "off"):
        return False
    return setting in ("1", "true", "yes", "on") or kind != "bnb" or sys.platform == "win32"


class _Room:
    """Bytes the layers may still keep; None while a thread watches the free RAM of the first steps."""

    def __init__(self, every = 0.05):
        self.left, self.low, self.seen, self.thread, self.stop = None, float("inf"), {}, None, threading.Event()
        self.every = every  # seconds between two readings
        self.step = float("nan")  # counted if there is a trainer; nan equals no step

    def _watch(self):
        from .runtime import available_ram
        while True:
            self.low = min(self.low, available_ram() or 0)
            if self.stop.wait(self.every):
                return

    def watch(self):
        self.thread = threading.Thread(target = self._watch, daemon = True)
        self.thread.start()

    def decided(self, module):
        if self.left is not None:
            return True
        self.seen[module] = self.seen.get(module, 0) + 1
        if self.thread is None:
            from .runtime import _trim_reused_heap
            _trim_reused_heap()  # the rollout's freed copies would count as used in the readings
            self.watch()
        if self.seen[module] <= _WATCHED_FORWARDS:
            return False
        self.close()
        from .runtime import _local_world_size, training_ram_reserve
        self.left = max(0, min(_kept_room(), (self.low - training_ram_reserve()) / _local_world_size()))
        return True

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.seen = {}


def _drop(kept):
    size = kept[2].numel() * kept[2].element_size()
    _TRAINING_BYTES[0] -= size
    kept[:] = [None] * 4
    return size


def _kept_forward(module, kind, own, room):
    numel = module.in_features * module.out_features
    kept = [None] * 4  # weight key, dtype, weight, ref to the packed weight
    own_step = None

    def forward(x, *args, **kwargs):
        nonlocal own_step
        if args or kwargs or x.device.type != "cpu":
            return own(x, *args, **kwargs)
        autocast = _autocast_dtype()
        # bitsandbytes picks its compute dtype at the layer's first forward.
        dtype = module.compute_dtype if kind == "bnb" else autocast or x.dtype
        if autocast not in (None, dtype) or not getattr(module, "compute_type_is_set", True):
            return own(x)
        if torch.compiler.is_compiling():
            weight = kept[2] if kept[1] == dtype else None
        else:
            weight = kept[2] if kept[1] == dtype and _is_current(kept, module, kind) else None
            if weight is None:
                if not x.numel() or dtype not in _COMPUTE_DTYPES or not torch.is_grad_enabled():
                    return own(x)
                # A checkpoint recompute must save the same tensors as its forward: a layer changes over between steps.
                if not room.decided(module) or own_step == room.step:
                    own_step = room.step
                    return own(x)
                if kept[2] is not None:
                    room.left += _drop(kept)
                if numel * dtype.itemsize > room.left:
                    own_step = room.step
                    return own(x)
                with torch.inference_mode(False), torch.no_grad():
                    kept[:] = _key(module, kind), dtype, _decode(module, kind, dtype), weakref.ref(_packed(module, kind))
                room.left -= numel * dtype.itemsize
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

    def __init__(self, model, trainer = None):
        self.model, self.trainer, self._patched, self._room = model, trainer, [], _Room()

    def _count_steps(self):
        original, self._own = getattr(self.trainer, "training_step", None), vars(self.trainer).get("training_step")
        if original is None:
            self.trainer = None
            return
        self._room.step = 0

        from .runtime import allow_heap_trim, kept_beside_steps, ram_is_short

        @functools.wraps(original)
        def training_step(*args, **kwargs):
            self._room.step += 1
            allow_heap_trim()
            if ram_is_short():
                self._give_back()
                release_kept_packs(self.model)
            kept_beside_steps.start_step()
            try:
                return original(*args, **kwargs)
            finally:
                kept_beside_steps.end_step()
        self.trainer.training_step = training_step

    def _give_back(self):
        """Between two steps only: a checkpoint recompute must find the weights its forward used."""
        self._room.close()
        self._room.left = 0
        for module in self._patched:
            kept = getattr(module.__dict__.get("forward"), "_unsloth_kept_weight", None)
            if kept is not None and kept[2] is not None:
                _drop(kept)

    def __enter__(self):
        release_answer_weights()
        _TRAINING[0] += 1
        if isinstance(self.model, torch.nn.Module):
            for module in self.model.modules():
                kind = _kind(module)
                if kind is not None and "forward" not in module.__dict__ and _wanted(kind):
                    module.forward = _kept_forward(module, kind, module.forward, self._room)
                    self._patched.append(module)
        else:
            self.trainer = None
        from .runtime import kept_beside_steps
        kept_beside_steps.reset(training = True)
        if self.trainer is not None:
            self._count_steps()
        return self

    def __exit__(self, *exc):
        _TRAINING[0] -= 1
        self._room.close()
        from .runtime import kept_beside_steps
        kept_beside_steps.reset()
        if self.trainer is not None:
            if self._own is None:
                vars(self.trainer).pop("training_step", None)
            else:
                self.trainer.training_step = self._own
        for module in self._patched:
            kept = getattr(module.__dict__.get("forward"), "_unsloth_kept_weight", None)
            if kept is not None:
                if kept[2] is not None:
                    _drop(kept)
                del module.__dict__["forward"]
        self._patched = []
        return False
