# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Keeps frozen base expert outputs, with a folded LoRA in them, from the first pass for the gradient checkpoint replay."""

__all__ = [
    "KEEP_BASE_STATS",
    "keep_base_enabled",
    "keep_base_budget_bytes",
    "keep_base_slot",
    "keep_base_suspended",
    "kept_base_bytes",
    "kept_base_mm",
]

import collections
import contextlib
import os
import sys
import threading
import weakref

import torch

# evicted: dropped for the cap; missing: replay found none (evicted, or a retain_graph second backward).
KEEP_BASE_STATS = collections.Counter()
_AUTO_FRACTION = 0.04
_BUDGET_CACHE = {}
# (frame weakref, key) in store order, per device: the eviction order.
_ORDER = collections.OrderedDict()
# Depth is thread-local but replays run on autograd's thread, so _DECLINED holds the suspended frames.
_SUSPENDED = threading.local()
_DECLINED = weakref.WeakSet()


@contextlib.contextmanager
def keep_base_suspended():
    depth = getattr(_SUSPENDED, "depth", 0)
    _SUSPENDED.depth = depth + 1
    try:
        yield
    finally:
        _SUSPENDED.depth = depth


def keep_base_enabled() -> bool:
    return os.environ.get("UNSLOTH_MOE_GC_KEEP_BASE", "1").strip().lower() not in ("0", "false", "off", "no")


def keep_base_budget_bytes(device) -> int:
    raw = os.environ.get("UNSLOTH_MOE_GC_KEEP_BASE_MB", "auto").strip().lower()
    if raw not in ("", "auto"):
        try:
            return max(int(float(raw) * 2**20), 0)
        except ValueError:
            pass
    key = (device.type, device.index)
    hit = _BUDGET_CACHE.get(key)
    if hit is None:
        hit = 0
        try:
            if device.type == "cuda":
                index = device.index if device.index is not None else torch.cuda.current_device()
                hit = int(torch.cuda.get_device_properties(index).total_memory * _AUTO_FRACTION)
        except Exception:
            hit = 0
        _BUDGET_CACHE[key] = hit
    return hit


def kept_base_bytes(device = None) -> int:
    total = 0
    for (ref, key), (dev, nbytes) in list(_ORDER.items()):
        frame = ref()
        if frame is None or key not in frame.kept:
            _ORDER.pop((ref, key), None)
            continue
        if device is None or dev == device:
            total += nbytes
    return total


class KeepSlot:
    __slots__ = ("frame", "call", "replaying", "module")

    def __init__(self, frame, call, replaying, module):
        self.frame, self.call, self.replaying, self.module = frame, call, replaying, id(module)

    def _key(self, proj):
        return (self.call, proj, self.module)

    def store(self, proj, tensor):
        if (
            self.replaying or torch.is_grad_enabled() != _grad_forward(self.frame)
            or not isinstance(tensor, torch.Tensor)
        ):
            return
        device = (tensor.device.type, tensor.device.index)
        budget = keep_base_budget_bytes(tensor.device)
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes > budget:
            KEEP_BASE_STATS["over_budget"] += 1
            return
        used = kept_base_bytes(device)
        if used + nbytes > budget:
            # Oldest first: the earliest layers, replayed last, give way to later ones.
            for entry, (dev, size) in list(_ORDER.items()):
                if used + nbytes <= budget:
                    break
                if dev != device:
                    continue
                _ORDER.pop(entry, None)
                frame = entry[0]()
                if frame is not None and frame.kept.pop(entry[1], None) is not None:
                    used -= size
                    KEEP_BASE_STATS["evicted"] += 1
        if used + nbytes > budget:
            return
        key = self._key(proj)
        self.frame.kept[key] = tensor
        _ORDER[(weakref.ref(self.frame), key)] = (device, nbytes)
        KEEP_BASE_STATS["stored"] += 1
        KEEP_BASE_STATS["bytes_peak"] = max(KEEP_BASE_STATS["bytes_peak"], used + nbytes)

    def take(self, proj, rows, dtype, device):
        """None means the caller recomputes the base."""
        if not self.replaying or not torch.is_grad_enabled():
            return None
        key = self._key(proj)
        tensor = self.frame.kept.pop(key, None)
        for k in [k for k in _ORDER if k[1] == key and k[0]() is self.frame]:
            _ORDER.pop(k, None)
        if tensor is None:
            KEEP_BASE_STATS["missing"] += 1
            return None
        if tensor.dim() != 2 or tensor.shape[0] != rows or tensor.dtype != dtype or tensor.device != device:
            KEEP_BASE_STATS["mismatch"] += 1
            return None
        KEEP_BASE_STATS["reused"] += 1
        tiling = sys.modules.get("unsloth_zoo.sequence_tiling")
        noted = getattr(tiling, "tile_kept_take", None)
        return tensor if noted is None else noted(self.frame, key, tensor)


def _grad_forward(frame):
    return bool(getattr(frame, "grad_forward", False))


def keep_base_slot(module, found = None):
    """`found` is moe_checkpoint_call()'s answer when the caller already consumed it."""
    if not keep_base_enabled() or torch.compiler.is_compiling() or not getattr(module, "training", False):
        return None
    if found is None:
        try:
            from unsloth_zoo.gradient_checkpointing import moe_checkpoint_call
        except ImportError:
            return None
        found = moe_checkpoint_call()
    if found is None:
        return None
    frame, call, replaying = found
    if not replaying and getattr(_SUSPENDED, "depth", 0) and frame not in _DECLINED:
        _DECLINED.add(frame)
    return KeepSlot(frame, call, replaying, module)


def _unquantized(source) -> bool:
    from unsloth_zoo.temporary_patches import moe_utils as mu
    param = source
    while hasattr(param, "base_layer"):
        param = param.base_layer
    if mu.HAS_BNB and mu.Params4bit is not None and isinstance(param, mu.Params4bit):
        return False
    if mu.is_packed_expert_param(param):
        return False
    return isinstance(param, torch.Tensor) and param.dtype in (torch.bfloat16, torch.float16, torch.float32)


class GroupedMMKeptBase(torch.autograd.Function):
    """box is a list so the output is not an autograd input; backward is dX through the frozen weight. addend: the LoRA
    term that the kept output already has in it, for its gradient."""

    @staticmethod
    def forward(ctx, inputs, offsets, weight_provider, box, addend):
        ctx.weight_provider = weight_provider
        ctx.save_for_backward(offsets)
        return box.pop()

    @staticmethod
    def backward(ctx, grad_output):
        from unsloth_zoo.temporary_patches.moe_utils import _grouped_mm_with_backward_fix
        (offsets,) = ctx.saved_tensors
        grad_addend = grad_output if ctx.needs_input_grad[4] else None
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, grad_addend
        with torch.no_grad():
            transposed = getattr(ctx.weight_provider, "transposed", None)
            weight_t = transposed() if transposed is not None else ctx.weight_provider().transpose(-2, -1)
            grad_input = _grouped_mm_with_backward_fix(grad_output.contiguous(), weight_t, offsets)
        return grad_input, None, None, None, grad_addend


def kept_base_mm(inputs, offsets, weight_provider, recompute, lora, source, slot, proj):
    """Returns (output, LoRA still to add), or None for the normal path; both passes must add LoRA the same way."""
    from unsloth_zoo.temporary_patches import moe_utils as mu
    if not mu._base_is_recomputable(source):
        return None   # a trainable base needs its dW from the GEMM itself
    if slot.frame in _DECLINED and _unquantized(source):
        if not slot.replaying:
            KEEP_BASE_STATS["suspended"] += 1
        return None
    grad = torch.is_grad_enabled()
    grad_forward = _grad_forward(slot.frame)
    if (slot.replaying or grad_forward) != grad:
        return None
    try:
        from unsloth_zoo.temporary_patches.moe_lora_fold import lora_fold_kept, lora_fold_prepare
    except ImportError:
        lora_fold_kept = lora_fold_prepare = None
    prepared = lora_fold_prepare(inputs, lora, source) if (lora is not None and lora_fold_prepare is not None) else None
    if prepared is not None:
        return lora_fold_kept(inputs, offsets, weight_provider, prepared, slot, proj), None
    if lora is not None and mu._lora_starts_base_mm(inputs, source):
        # As in lora_fold_kept: the checkpoint keeps the output with the LoRA in it.
        addend, name = mu._separated_lora_delta(inputs, lora, offsets), f"{proj}_lora"
        out = slot.take(name, inputs.shape[0], inputs.dtype, inputs.device) if slot.replaying else None
        if out is None:
            with torch.no_grad():
                out = mu._grouped_addmm_plan(inputs, offsets, weight_provider, None, addend).detach()   # the addend's memory
        if not slot.replaying:
            slot.store(name, out)
        if not grad:
            return out, None
        # New tensor over the kept storage, so the kept one keeps no autograd history.
        return GroupedMMKeptBase.apply(inputs, offsets, weight_provider, [out.detach()], addend), None
    if slot.replaying:
        base = slot.take(proj, inputs.shape[0], inputs.dtype, inputs.device)
        if base is None:
            with torch.no_grad():
                base = mu._base_grouped_mm(inputs, offsets, weight_provider, recompute, None)
        return GroupedMMKeptBase.apply(inputs, offsets, weight_provider, [base], None), lora
    with torch.no_grad():
        base = mu._base_grouped_mm(inputs, offsets, weight_provider, recompute, None)
    slot.store(proj, base)
    if grad_forward:
        # New tensor over the kept storage, so the kept one keeps no autograd history.
        return GroupedMMKeptBase.apply(inputs, offsets, weight_provider, [base.detach()], None), lora
    return base, lora
