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

"""Gradient clipping folded into the CPU AdamW step.

Trainer's max_grad_norm clip ends in one mul_ per gradient (312 for Qwen3-0.6B), a full extra pass over every
bfloat16 gradient: 14% of a CPU bfloat16 full finetuning step on x86. torch's fused AdamW (and the native stochastic
rounding step, which calls it) already divides every gradient by its grad_scale argument inside its one pass, and
writes the divided gradient back. So the training loop's clip runs as before (the
accelerator, torch's clip_grad_norm_ and its total norm) up to torch's final multiply, which hands 1 / coefficient to
the next optimizer step as grad_scale instead.

What changes: each gradient is grad / (1 / coef) in float32 inside the kernel instead of bfloat16(grad * coef) before
it (rounding only; bit-identical when the norm is below max_grad_norm, coef 1). The returned (logged) norm is the
same tensor. Between the clip and the step gradients are still unclipped, so the fold only applies when nothing can
read them there: the call comes from Trainer's training loop (directly or through Trainer._clip_grad_norm), no callback overrides on_pre_optimizer_step, the
optimizer is a plain torch Adam / AdamW with fused = True in every group and no step pre-hooks, there is no
GradScaler (it owns grad_scale) and no distributed run, and every gradient is a dense CPU one of a parameter the
optimizer steps. After the step the gradients are the clipped ones, as before. Anything else keeps torch's clip.
UNSLOTH_CPU_CLIP_FOLD=0 turns it off.
"""

import functools
import os
import sys
import threading
import types
import weakref

import torch

__all__ = ["cpu_clip_fold_enabled", "enable_cpu_clip_fold_step", "install_cpu_clip_fold"]

_STEP_MARK = "_unsloth_cpu_clip_fold_step"
_PENDING = "_unsloth_cpu_clip_pending"
_LOOPS = frozenset(("_inner_training_loop", "_fast_inner_training_loop", "_run_epoch"))
_SWAP_LOCK = threading.Lock()
_DELEGATE = "_clip_grad_norm"  # transformers 5.x: the loop calls Trainer._clip_grad_norm, which calls the accelerator


def _called_from_training_loop(depth = 2):
    """The clip is the training loop's own: called by it directly, or through Trainer._clip_grad_norm called by it
    (an overriding _clip_grad_norm in between is not the loop's)."""
    frame = sys._getframe(depth)
    if frame is not None and frame.f_code.co_name == _DELEGATE:
        frame = frame.f_back
    return frame is not None and frame.f_code.co_name in _LOOPS


def cpu_clip_fold_enabled():
    return os.environ.get("UNSLOTH_CPU_CLIP_FOLD", "1") != "0"


def _inner_optimizer(optimizer):
    while hasattr(getattr(optimizer, "optimizer", None), "param_groups"):
        optimizer = optimizer.optimizer  # accelerate's AcceleratedOptimizer
    return optimizer


def _explicit(entries, coef):
    """torch's own clip on the gradients still in place (a fold that could not be taken)."""
    with torch.no_grad():
        for p, grad, _ in entries:
            if p.grad is grad:
                grad.mul_(coef.to(grad.device))


def _untouched(entries):
    return all(p.grad is grad and grad._version == version for p, grad, version in entries)


def enable_cpu_clip_fold_step(optimizer):
    """Let optimizer.step take a clip coefficient handed over by the training loop's clip as grad_scale. Plain torch
    Adam / AdamW with fused = True only; returns True when installed (idempotent). Without a pending clip the step
    is the optimizer's own."""
    if getattr(optimizer, _STEP_MARK, False):
        return True
    if type(optimizer) not in (torch.optim.AdamW, torch.optim.Adam):
        return False
    original = optimizer.step

    def step(self, *args, **kwargs):
        pending = self.__dict__.pop(_PENDING, None)
        if pending is None:
            return original(*args, **kwargs)
        scale, coef, entries = pending
        if not _untouched(entries) or getattr(self, "grad_scale", None) is not None \
                or getattr(self, "found_inf", None) is not None:
            _explicit(entries, coef)  # gradients replaced or written since the clip: clip what is there
            return original(*args, **kwargs)
        self.grad_scale = scale
        try:
            result = original(*args, **kwargs)
        finally:
            self.__dict__.pop("grad_scale", None)
        self.__dict__["_unsloth_cpu_clip_fold_steps"] = self.__dict__.get("_unsloth_cpu_clip_fold_steps", 0) + 1
        return result

    # A bound method, as torch's LR schedulers re-wrap `optimizer.step.__func__`.
    optimizer.step = types.MethodType(functools.wraps(original)(step), optimizer)
    setattr(optimizer, _STEP_MARK, True)
    return True


def _foldable_optimizer(optimizer):
    if not getattr(optimizer, _STEP_MARK, False) or type(optimizer) not in (torch.optim.AdamW, torch.optim.Adam):
        return False
    if any(not group.get("fused") or group.get("differentiable", False) for group in optimizer.param_groups):
        return False
    if getattr(optimizer, "grad_scale", None) is not None or getattr(optimizer, "found_inf", None) is not None:
        return False
    if getattr(optimizer, "_optimizer_step_pre_hooks", None):
        return False
    from torch.optim import optimizer as optim_module
    return not getattr(optim_module, "_global_optimizer_pre_hooks", None)


def _callbacks_read_before_step(trainer):
    """A callback that overrides on_pre_optimizer_step could read the gradients between the clip and the step."""
    try:
        from transformers import TrainerCallback
    except Exception:
        return True
    base = getattr(TrainerCallback, "on_pre_optimizer_step", None)
    handler = getattr(trainer, "callback_handler", None)
    for callback in getattr(handler, "callbacks", ()):
        if getattr(type(callback), "on_pre_optimizer_step", base) is not base:
            return True
    return False


def _accelerator_plain(accelerator):
    if getattr(accelerator, "scaler", None) is not None or getattr(accelerator, "num_processes", 1) != 1:
        return False
    kind = getattr(accelerator, "distributed_type", None)
    return kind is None or str(getattr(kind, "value", kind)).upper() == "NO"


def install_cpu_clip_fold(trainer):
    """Route trainer.accelerator.clip_grad_norm_ through the fold. Returns True when installed (idempotent)."""
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None or not hasattr(accelerator, "clip_grad_norm_"):
        return False
    original = accelerator.clip_grad_norm_
    if getattr(original, "_unsloth_cpu_clip_fold", False):
        return True
    try:
        from torch.nn.utils import clip_grad
    except Exception:
        return False
    if not hasattr(clip_grad, "_clip_grads_with_norm_"):  # torch < 2.6
        return False
    trainer_ref = weakref.ref(trainer)

    @functools.wraps(original)
    def clip_grad_norm_(parameters, max_norm, norm_type = 2, *args, **kwargs):
        trainer = trainer_ref()
        optimizer = getattr(trainer, "optimizer", None) if trainer is not None else None
        optimizer = _inner_optimizer(optimizer) if optimizer is not None else None
        stale = optimizer.__dict__.pop(_PENDING, None) if optimizer is not None else None
        if stale is not None and _untouched(stale[2]):
            _explicit(stale[2], stale[1])  # a fold no step took: those gradients are still due their clip
        if args or kwargs or optimizer is None or not cpu_clip_fold_enabled() \
                or not _called_from_training_loop() \
                or not _accelerator_plain(accelerator) or not _foldable_optimizer(optimizer) \
                or _callbacks_read_before_step(trainer):
            return original(parameters, max_norm, norm_type, *args, **kwargs)
        # The accelerator's own clip (and whatever wraps it) runs as before up to torch's multiply, which is taken
        # over: the norm, the parameter list and the coefficient are torch's by construction.
        # accelerate >= 1.16 calls the public torch.nn.utils.clip_grads_with_norm_, older ones clip_grad_norm_ (which
        # calls clip_grad._clip_grads_with_norm_): both are taken over for this call.
        import torch.nn.utils as nn_utils
        real = public = None  # read under the lock: another thread's swap is never taken for torch's own
        thread = threading.get_ident()

        def _clip_grads_with_norm_(parameters, max_norm, total_norm, foreach = None):
            if threading.get_ident() != thread:
                return real(parameters, max_norm, total_norm, foreach)
            earlier = optimizer.__dict__.pop(_PENDING, None)
            if earlier is not None:  # a second parameter group in one clip: no fold for any of them
                _explicit(earlier[2], earlier[1])
                return real(parameters, max_norm, total_norm, foreach)
            parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
            clipped = [p for p in parameters if p.grad is not None]
            stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
            if not clipped or {id(p) for p in clipped} != stepped or not isinstance(total_norm, torch.Tensor) \
                    or total_norm.device.type != "cpu" or any(
                    p.grad.device.type != "cpu" or p.grad.layout != torch.strided or p.grad.is_complex()
                    or type(p.grad) is not torch.Tensor for p in clipped):
                return real(parameters, max_norm, total_norm, foreach)
            with torch.no_grad():
                coef = torch.clamp(max_norm / (total_norm + 1e-6), max = 1.0)  # as torch's _clip_grads_with_norm_
                scale = torch.reciprocal(coef.double()).float().reshape(())
            optimizer.__dict__[_PENDING] = (scale, coef, [(p, p.grad, p.grad._version) for p in clipped])
            optimizer.__dict__["_unsloth_cpu_clip_fold_clips"] = \
                optimizer.__dict__.get("_unsloth_cpu_clip_fold_clips", 0) + 1

        with _SWAP_LOCK:
            real = clip_grad._clip_grads_with_norm_
            public = getattr(nn_utils, "clip_grads_with_norm_", None)
            clip_grad._clip_grads_with_norm_ = _clip_grads_with_norm_
            if public is not None:
                nn_utils.clip_grads_with_norm_ = _clip_grads_with_norm_
            try:
                return original(parameters, max_norm, norm_type)
            finally:
                clip_grad._clip_grads_with_norm_ = real
                if public is not None:
                    nn_utils.clip_grads_with_norm_ = public

    clip_grad_norm_._unsloth_cpu_clip_fold = True
    accelerator.clip_grad_norm_ = clip_grad_norm_
    return True
