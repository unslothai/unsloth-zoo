# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""VRAM-budgeted cache of dequantized (16-bit) frozen 4-bit expert stacks."""

__all__ = [
    "EXPERT_CACHE_STATS",
    "expert_cache_enabled",
    "expert_cache_lookup",
    "expert_cache_offer",
    "clear_expert_cache",
    "default_allowed",
    "default_requested",
    "note_training_step",
    "parse_expert_cache_mode",
    "with_expert_cache_oom_retry",
]

import os
import threading
import time
import weakref
from collections import OrderedDict

import torch
from unsloth_zoo.out_of_memory import out_of_memory_errors

from unsloth_zoo.memory_budget import windows_spare_bytes

EXPERT_CACHE_STATS = {"hits": 0, "misses": 0, "admits": 0, "evictions": 0, "declined": 0, "oom_clears": 0, "bytes": 0}

ARM_AFTER_STEPS = 2       # optimizer steps measured before anything is cached
MARGIN_MIN_BYTES = 1 << 30
MARGIN_FRAC = 0.05
SLACK_BYTES = 1 << 30     # on top of the margin: allocator rounding / fragmentation once stacks stay resident
DEFAULT_MIN_TOTAL_GIB = 26  # class default only above 24 GB cards
_CHECK_EVERY_S = 0.25      # free-memory check rate per device

# Reentrant: a weakref callback fired by a gc pass under the lock takes it too.
_lock = threading.RLock()
_CACHE = OrderedDict()     # key -> (source token, producing stream id, tensor)
_SEEN = {}
_SIZES = {}                # key -> (device index, bytes, first-seen order, device)
_REFS = {}                 # key -> weakref to the param; its callback drops the key's entries
_LAST_CHECK = {}           # device index -> monotonic time
_PLAN = {}                 # device index -> {"budget", "keys", "capacity", "margin", "peak_seen"}
_STEPS = [0]               # optimizer steps seen since the last full clear
_HOOK = []                 # optimizer step post hook handle
_DEFAULT_OK = {}           # device index -> class default allowed on this card

_OFF = ("", "0", "off", "false", "no")
_ON = ("1", "auto", "on", "true", "yes")


def parse_expert_cache_mode(raw):
    """None is off, inf is auto, else a byte cap. Must not raise: traced callers evaluate it."""
    raw = (raw or "0").strip().lower()
    if raw in _OFF:
        return None
    if raw in _ON:
        return float("inf")
    if not raw.replace(".", "", 1).isdigit():
        return None
    gib = float(raw)
    return gib * 2**30 if gib > 0 else None


def _arm_steps():
    raw = os.environ.get("UNSLOTH_MOE_EXPERT_CACHE_ARM_STEPS", "").strip()
    return max(1, int(raw)) if raw.isdigit() else ARM_AFTER_STEPS


def _base_param(param):
    while hasattr(param, "base_layer"):
        param = param.base_layer
    return param


def default_allowed(device) -> bool:
    """Not WSL, where an overshoot spills to host memory instead of failing, and not ROCm (unmeasured)."""
    try:
        device = torch.device(device)
    except Exception:
        return False
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _DEFAULT_OK.get(idx)
    if ok is None:
        try:
            import platform
            import sys
            linux = sys.platform.startswith("linux") and "microsoft" not in platform.release().lower()
            total = torch.cuda.get_device_properties(idx).total_memory
            ok = bool(linux and getattr(torch.version, "hip", None) is None and total > DEFAULT_MIN_TOTAL_GIB * 2**30)
        except Exception:
            ok = False
        _DEFAULT_OK[idx] = ok
    return ok


def default_requested(param) -> bool:
    if os.environ.get("UNSLOTH_MOE_EXPERT_CACHE") is not None:
        return False
    param = _base_param(param)
    return bool(getattr(param, "_unsloth_expert_cache_default", False)) and default_allowed(getattr(param, "device", None))


def _mode(param = None):
    raw = os.environ.get("UNSLOTH_MOE_EXPERT_CACHE")
    if raw is not None:
        return parse_expert_cache_mode(raw)
    if param is not None and default_requested(param):
        return float("inf")
    return None


def expert_cache_enabled() -> bool:
    return _mode() is not None


def _key(param):
    return id(param)


def _margin(total):
    return max(MARGIN_MIN_BYTES, int(MARGIN_FRAC * total))


def _mem(device):
    """(free incl. cached-unused, total, peak reserved) or None when unmeasurable."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info(device)
        free = windows_spare_bytes(free, device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return free, total, torch.cuda.max_memory_reserved(device)
    except Exception:
        return None


def _capacity(device):
    """Free plus own reserved bytes, under any per-process fraction cap."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info(device)
        free = windows_spare_bytes(free, device)
        cap = int(free) + int(torch.cuda.memory_reserved(device))
        get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        fraction = float(get_fraction(device)) if get_fraction is not None else 1.0
        if fraction < 1.0:
            cap = min(cap, int(total * fraction))
        return cap
    except Exception:
        return None


def _cached_bytes(device = None):
    n = 0
    for _, _, t in list(_CACHE.values()):
        if device is None or t.device == device:
            n += t.numel() * t.element_size()
    return n


def _tensor_token(t):
    if isinstance(t, torch.Tensor):
        # _version counts in-place writes (copy_, load_state_dict); it raises on inference tensors.
        return (id(t), t.data_ptr(), t._version, t.dtype, tuple(t.shape))
    if t is None or isinstance(t, (bool, int, float, str)):
        return t
    return id(t)


def _source_token(param):
    """None when changes cannot be tracked: inference tensors carry no version counter."""
    try:
        qs = getattr(param, "quant_state", None)
        s2 = getattr(qs, "state2", None)
        parts = [param.data_ptr(), getattr(param, "_version", None), id(qs), id(s2),
                 tuple(getattr(param, "_original_shape", None) or ())]
        for st in (qs, s2):
            if st is None:
                continue
            shape = getattr(st, "shape", None)
            parts.append((getattr(st, "dtype", None), getattr(st, "blocksize", None),
                          getattr(st, "quant_type", None), tuple(shape) if shape is not None else None))
            for name in ("absmax", "code", "offset"):
                parts.append(_tensor_token(getattr(st, name, None)))
        return tuple(parts)
    except RuntimeError:
        return None


def _stream_id(t):
    if not t.is_cuda:
        return None
    return torch.cuda.current_stream(t.device).cuda_stream


def _capturing(device = None):
    """is_current_stream_capturing asks the current device only, but the operand may be on another GPU."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None \
            and device.index != torch.cuda.current_device():
        with torch.cuda.device(device):
            return torch.cuda.is_current_stream_capturing()
    return False


def _forget(key, ref):
    with _lock:
        if _REFS.get(key) is not ref:
            return
        _drop(key)
        EXPERT_CACHE_STATS["bytes"] = _cached_bytes()


def _drop(key):
    _CACHE.pop(key, None)
    _SEEN.pop(key, None)
    _SIZES.pop(key, None)
    _REFS.pop(key, None)


def _enforce_margin(device, force = False):
    now = time.monotonic()
    idx = device.index if device.index is not None else -1
    if not force and now - _LAST_CHECK.get(idx, 0.0) < _CHECK_EVERY_S:
        return
    _LAST_CHECK[idx] = now
    while True:
        m = _mem(device)
        if m is None or m[0] >= _margin(m[1]):
            break
        k = next((k for k, v in list(_CACHE.items()) if v[2].device == device), None)
        if k is None:
            break
        _CACHE.pop(k, None)   # its memory returns to the allocator once the caller drops its own reference
        EXPERT_CACHE_STATS["evictions"] += 1
    EXPERT_CACHE_STATS["bytes"] = _cached_bytes()


def expert_cache_lookup(param, count = True):
    if torch.compiler.is_compiling() or _mode(param) is None or _capturing(getattr(param, "device", None)):
        return None
    with _lock:
        k = _key(param)
        hit = _CACHE.get(k)
        if hit is not None:
            ref = _REFS.get(k)
            token = _source_token(param)
            if ref is None or ref() is not param or token is None or token != hit[0]:
                _drop(k)   # reloaded / requantized / edited in place: decode again
                EXPERT_CACHE_STATS["bytes"] = _cached_bytes()
                hit = None
            elif hit[1] != _stream_id(hit[2]):
                hit = None   # another stream: nothing orders it after the producer, so decode there instead
        if hit is None:
            if count:
                EXPERT_CACHE_STATS["misses"] += 1
            return None
        t = hit[2]
        _CACHE.move_to_end(k)
        _enforce_margin(t.device)
        if k not in _CACHE:
            if count:
                EXPERT_CACHE_STATS["misses"] += 1
            return None
        if count:
            EXPERT_CACHE_STATS["hits"] += 1
        return t


def _idx(device):
    return device.index if device.index is not None else -1


def _register_step_hook():
    if _HOOK:
        return
    try:
        from torch.optim.optimizer import register_optimizer_step_post_hook
    except ImportError:
        _HOOK.append(None)   # no step signal: the cache never arms
        return
    _HOOK.append(register_optimizer_step_post_hook(lambda optimizer, args, kwargs: note_training_step()))


def note_training_step():
    with _lock:
        _STEPS[0] += 1
        if _STEPS[0] < _arm_steps():
            return
        devices = {}
        for k, (idx, _, _, device) in list(_SIZES.items()):
            ref = _REFS.get(k)
            if ref is not None and ref() is not None:
                devices.setdefault(idx, device)
        for idx, device in devices.items():
            if idx not in _PLAN:
                _arm(idx, device)
            else:
                _fit_to_peak(idx, device)


def _arm(idx, device):
    m = _mem(device)
    if m is None:
        _PLAN[idx] = {"budget": 0, "keys": frozenset(), "capacity": 0, "margin": 0, "peak_seen": 0}
        return
    _, total, peak = m
    capacity = _capacity(device) or total
    margin = _margin(capacity)
    budget = capacity - peak - margin - SLACK_BYTES
    cap = None
    for k, (i, _, _, _) in _SIZES.items():
        if i == idx:
            ref = _REFS.get(k)
            p = ref() if ref is not None else None
            if p is not None:
                c = _mode(p)
                cap = c if cap is None or (c is not None and c < cap) else cap
    if cap is not None:
        budget = min(budget, cap)
    keys, used = set(), 0
    order = sorted(
        ((k, n, o) for k, (i, n, o, _) in _SIZES.items() if i == idx),
        key = lambda x: (-_SEEN.get(x[0], 0), x[2]),
    )
    for k, n, _ in order:
        if used + n <= budget:
            keys.add(k)
            used += n
    _PLAN[idx] = {"budget": max(0, int(budget)), "keys": frozenset(keys), "capacity": capacity,
                  "margin": margin, "peak_seen": peak}
    EXPERT_CACHE_STATS["planned_bytes"] = EXPERT_CACHE_STATS.get("planned_bytes", 0) + used
    EXPERT_CACHE_STATS["planned_stacks"] = EXPERT_CACHE_STATS.get("planned_stacks", 0) + len(keys)
    if keys and os.environ.get("UNSLOTH_MOE_EXPERT_CACHE_QUIET", "0") != "1":
        print(
            f"Unsloth: MoE expert cache keeps {len(keys)} of {len(order)} 4-bit expert stacks in 16 bit "
            f"({used / 2**30:.2f} GiB of {max(0, budget) / 2**30:.2f} GiB left free after {_STEPS[0]} training "
            f"steps peaked at {peak / 2**30:.2f} GiB). UNSLOTH_MOE_EXPERT_CACHE=0 turns it off."
        )


def _fit_to_peak(idx, device):
    """A longer batch than the measured steps can push the peak into the margin: evict the shortfall."""
    plan = _PLAN[idx]
    m = _mem(device)
    if m is None or not plan["keys"]:
        return
    peak = m[2]
    if peak <= plan["peak_seen"]:
        return
    plan["peak_seen"] = peak
    shortfall = plan["margin"] - (plan["capacity"] - peak)
    if shortfall <= 0:
        return
    freed = 0
    keys = set(plan["keys"])
    for k in [k for k, v in list(_CACHE.items()) if _SIZES.get(k, (None,))[0] == idx]:
        if freed >= shortfall:
            break
        freed += _SIZES[k][1]
        _CACHE.pop(k, None)
        keys.discard(k)
        EXPERT_CACHE_STATS["evictions"] += 1
    plan["keys"] = frozenset(keys)
    plan["budget"] = max(0, plan["budget"] - max(freed, shortfall))
    EXPERT_CACHE_STATS["bytes"] = _cached_bytes()


def expert_cache_offer(param, weight):
    """Keeps a reference to `weight` (a freshly decoded full stack), not a copy, only if the plan picked it."""
    cap = _mode(param)
    if cap is None or torch.compiler.is_compiling() or param.requires_grad:
        return
    # An inference tensor cannot be saved for backward by a later training step.
    if weight.is_inference() or _capturing(weight.device):
        return
    with _lock:
        _register_step_hook()
        k = _key(param)
        ref = _REFS.get(k)
        if ref is None or ref() is not param:
            _drop(k)
            try:
                ref = weakref.ref(param, lambda r, key = k: _forget(key, r))
            except TypeError:
                return
            _REFS[k] = ref
        device = weight.device
        idx = _idx(device)
        need = weight.numel() * weight.element_size()
        plan = _PLAN.get(idx)
        if plan is None:
            _SEEN[k] = _SEEN.get(k, 0) + 1
            if k not in _SIZES:
                _SIZES[k] = (idx, need, len(_SIZES), device)
            return
        if k not in plan["keys"]:
            return
        old = _CACHE.get(k)
        if old is not None:
            if old[2].dtype == weight.dtype:
                return
            _CACHE.pop(k, None)   # the compute dtype changed: the old entry never hits again
        token = _source_token(param)
        if token is None:
            return
        m = _mem(device)
        if m is None:
            EXPERT_CACHE_STATS["declined"] += 1
            return
        free = m[0]
        cached = _cached_bytes(device)
        # `free` was measured with `weight` already allocated: keeping it costs nothing more right now.
        if cached + need > min(plan["budget"], cap) or free < _margin(m[1]):
            EXPERT_CACHE_STATS["declined"] += 1
            return
        # A planned stack invalidated by a lookup lost its size entry: restore it, or _fit_to_peak cannot evict it.
        _SIZES.setdefault(k, (idx, need, len(_SIZES), device))
        _CACHE[k] = (token, _stream_id(weight), weight)
        EXPERT_CACHE_STATS["admits"] += 1
        EXPERT_CACHE_STATS["bytes"] = _cached_bytes()


def clear_expert_cache(oom = False):
    """oom = True (a decode ran out of memory) zeroes every existing plan, so those devices admit nothing more."""
    with _lock:
        _CACHE.clear()
        if oom:
            EXPERT_CACHE_STATS["oom_clears"] += 1
            for plan in _PLAN.values():
                plan["budget"] = 0
                plan["keys"] = frozenset()
        else:
            _SEEN.clear()
            _SIZES.clear()
            _REFS.clear()
            _PLAN.clear()
            _STEPS[0] = 0
        EXPERT_CACHE_STATS["bytes"] = 0


def with_expert_cache_oom_retry(fn):
    """Retry outside the except block, so the failed call's frames and tensors are released first."""
    try:
        return fn()
    except out_of_memory_errors():
        if not EXPERT_CACHE_STATS.get("bytes"):
            raise
        clear_expert_cache(oom = True)
    torch.cuda.empty_cache()
    return fn()
