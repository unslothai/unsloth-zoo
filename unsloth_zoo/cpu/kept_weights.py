# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Keeps unpacked frozen 4-bit / GGUF weights between training steps while RAM is free."""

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

_WATCHED_FORWARDS = 2  # per layer; a second forward of the same step (checkpoint recompute) counts


def _wanted(kind):
    """bitsandbytes unpacks nf4 so fast on Linux that keeping the weight is not worth the RAM."""
    setting = os.environ.get("UNSLOTH_CPU_KEEP_4BIT_TRAINING_WEIGHTS", "").strip().lower()
    if setting in ("0", "false", "no", "off"):
        return False
    return setting in ("1", "true", "yes", "on") or kind != "bnb" or sys.platform == "win32"


class _Room:
    """Bytes the layers may still keep; None while the free RAM of the first steps is watched."""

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

    def __init__(self, model, trainer = None):
        # train() replaces this model by a new one of model_init: wait for it, and do not hold this one.
        self._waits = getattr(trainer, "model_init", None) is not None
        self.model, self.trainer, self._patched, self._room = None if self._waits else model, trainer, [], _Room()

    def _count_steps(self):
        original, self._own = getattr(self.trainer, "training_step", None), vars(self.trainer).get("training_step")
        if original is None:
            self.trainer = None
            return
        self._room.step = 0

        from .runtime import allow_heap_trim, kept_beside_steps, ram_is_short

        @functools.wraps(original)
        def training_step(*args, **kwargs):
            if self._waits:
                self._waits, self.model = False, getattr(self.trainer, "model", None)
                if isinstance(self.model, torch.nn.Module):
                    self.model.train()  # as the step does first; in eval mode some layers are not ours to keep
                    self._keep_from_now()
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

    def _keep_from_now(self):
        for module in self.model.modules():
            kind = _kind(module)
            if kind is not None and "forward" not in module.__dict__ and _wanted(kind):
                module.forward = _kept_forward(module, kind, module.forward, self._room)
                self._patched.append(module)

    def __enter__(self):
        release_answer_weights()
        _TRAINING[0] += 1
        if isinstance(self.model, torch.nn.Module):
            self._keep_from_now()
        elif not self._waits:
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
