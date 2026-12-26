# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Train-mode CPU rollouts on x86 without native bf16 decode through FBGEMM fp16 copies of frozen weights."""

import functools
import os
import platform
import weakref

import torch
import torch.nn.functional as F

__all__ = [
    "fp16_decode_available",
    "fp16_decode_wanted",
    "fp16_decode",
    "release_fp16_decode",
    "ENGAGED",
]

ENGAGED = [0]

# Rows of one call (batch x new positions) up to which the fp16 GEMM beats the per-call path.
_MAX_ROWS = 64
# Largest share of the free RAM the packs may take.
_RAM_SHARE = 0.25
# Vocabulary rows per output embedding block; blocks are packed in parallel.
_HEAD_BLOCK = 16384
_FP16_MAX = 65504.0
# Rows per step of the eligibility check, to bound temporaries.
_CHECK_ROWS = 4096
_PROJECTIONS = frozenset((
    "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj",
))
# module -> (key, [(start, stop, packed), ...] or None when not packable); weak, so a deepcopy has no packs.
_PACKS = weakref.WeakKeyDictionary()
# PEFT merges through .data (same storage and version), so merge / unmerge calls are counted for the pack key.
_MERGE_EVENTS = weakref.WeakKeyDictionary()
_COUNTED = set()


def _env():
    return os.environ.get("UNSLOTH_CPU_FP16_DECODE", "").strip().lower()


def _fbgemm_engine():
    """The quantized engine that packs fp16 (x86 / fbgemm), or None: Windows wheels ship only oneDNN, which cannot."""
    try:
        engines = list(torch.backends.quantized.supported_engines)
        current = torch.backends.quantized.engine
    except Exception:
        return None
    if current in ("x86", "fbgemm"):
        return current
    return next((name for name in ("x86", "fbgemm") if name in engines), None)


class _quantized_engine:
    def __init__(self, name):
        self.name, self.previous = name, None

    def __enter__(self):
        self.previous = torch.backends.quantized.engine
        if self.previous != self.name:
            torch.backends.quantized.engine = self.name
        return self

    def __exit__(self, *exc):
        if torch.backends.quantized.engine != self.previous:
            torch.backends.quantized.engine = self.previous
        return False


@functools.cache
def fp16_decode_available():
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    engine = _fbgemm_engine()
    if engine is None:
        return False
    try:
        generator = torch.Generator().manual_seed(0)
        weight = torch.randn(48, 40, generator = generator).bfloat16().float()
        bias = torch.randn(48, generator = generator)
        x = torch.randn(3, 40, generator = generator)
        with _quantized_engine(engine):
            packed = torch.ops.quantized.linear_prepack_fp16(weight, bias)
        y = torch.ops.quantized.linear_dynamic_fp16(x, packed)
        return bool(y.dtype == torch.float32 and y.shape == (3, 48)
                    and torch.allclose(y, F.linear(x, weight, bias), rtol = 1e-5, atol = 1e-5))
    except Exception:
        return False


def fp16_decode_wanted(model, rows = None):
    """UNSLOTH_CPU_FP16_DECODE=0 turns it off, =1 skips the native bf16 check."""
    setting = _env()
    if setting in ("0", "false", "no", "off"):
        return False
    if not isinstance(model, torch.nn.Module) or not model.training:
        return False
    if rows is not None and rows > _MAX_ROWS:
        return False
    if setting not in ("1", "true", "yes", "on"):
        from .runtime import cpu_bf16_supported
        if cpu_bf16_supported():
            return False
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    return fp16_decode_available()


def _base_name(name):
    return name.replace(".base_layer", "").rsplit(".", 1)[-1]


def _candidates(model):
    """Frozen Linear projections and the output embedding: (module, is_head, adapter layer or None)."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if not isinstance(head, torch.nn.Linear):
        head = None
    owners = {id(module.base_layer): module for module in model.modules()
              if isinstance(getattr(module, "base_layer", None), torch.nn.Linear)}
    from .ops import Bf16StoredLinear
    found, seen = [], set()
    for name, module in model.named_modules():
        # Other Linear subclasses do more than F.linear, and an instance forward (hooks) would be bypassed.
        if type(module) not in (torch.nn.Linear, Bf16StoredLinear) or "forward" in module.__dict__ or id(module) in seen:
            continue
        is_head = module is head
        if not is_head and _base_name(name) not in _PROJECTIONS:
            continue
        weight, bias = module.weight, module.bias
        if weight is None or weight.device.type != "cpu" or weight.dtype not in (torch.bfloat16, torch.float32) \
                or weight.requires_grad or weight.dim() != 2:
            continue
        if bias is not None and (bias.requires_grad or bias.dtype not in (torch.bfloat16, torch.float32)):
            continue
        seen.add(id(module))
        owner = owners.get(id(module))
        if owner is not None:
            _count_merges(type(owner))
        found.append((module, is_head, owner))
    return found


def _count_merges(owner_type):
    if owner_type in _COUNTED:
        return
    _COUNTED.add(owner_type)
    for name in ("merge", "unmerge"):
        original = getattr(owner_type, name, None)
        if not callable(original) or getattr(original, "_unsloth_counts_merges", False):
            continue

        def counted(self, *args, _original = original, **kwargs):
            _MERGE_EVENTS[self] = _MERGE_EVENTS.get(self, 0) + 1
            return _original(self, *args, **kwargs)
        functools.update_wrapper(counted, original)
        counted._unsloth_counts_merges = True
        setattr(owner_type, name, counted)


def _key(module, owner):
    """PEFT merges write through .data, which moves neither storage nor version, so merges are part of the key."""
    weight, bias = module.weight, module.bias
    key = (weight.data_ptr(), weight._version, weight.dtype, tuple(weight.shape))
    if bias is not None:
        key += (bias.data_ptr(), bias._version)
    if owner is not None:
        key += (tuple(getattr(owner, "merged_adapters", ()) or ()), _MERGE_EVENTS.get(owner, 0))
    return key


def _packable(weight):
    """Only bf16 values within fp16 range: other fp32 values would round."""
    w = weight.detach()
    for start in range(0, w.shape[0], _CHECK_ROWS):
        part = w[start:start + _CHECK_ROWS]
        if part.dtype == torch.float32 and not torch.equal(part.bfloat16().float(), part):
            return False
        low, high = torch.aminmax(part)
        if not bool(low >= -_FP16_MAX and high <= _FP16_MAX):  # NaN compares False
            return False
    return True


def _prepare(model, partial = False):
    from .runtime import kept_beside_steps, ram_is_short, room_for_copies
    if ram_is_short():
        release_fp16_decode(model)
    kept_beside_steps.shrink(list(model.modules()), _drop)
    stale, ready = [], []
    for module, is_head, owner in _candidates(model):
        key = _key(module, owner)
        cached = _PACKS.get(module, None)
        if cached is not None and cached[0] == key:
            if cached[1] is not None:  # None: checked before and not packable
                ready.append((module, owner, key, cached[1]))
            continue
        kept_beside_steps.changed(-_drop(module))
        stale.append((module, is_head, key, owner))
    if stale:
        # Check RAM before any check or pack allocates.
        held = 2 * sum(module.weight.numel() for module, *_ in ready)
        stale.sort(key = lambda entry: entry[1])  # the output layer last: it saves the least per byte
        fitting = kept_beside_steps.fitting([(entry[0], 2 * entry[0].weight.numel()) for entry in stale], held,
                                            lambda temporary: room_for_copies(_RAM_SHARE, held, temporary = temporary), partial)
        stale = [entry for entry in stale if entry[0] in fitting]
        if not stale:
            return ready or None
    todo = []
    for entry in stale:
        if _packable(entry[0].weight):
            todo.append(entry)
        else:
            _PACKS[entry[0]] = (entry[2], None)
            kept_beside_steps.changed(-2 * entry[0].weight.numel())
    if todo:
        jobs = []
        for module, is_head, _, _ in todo:
            if is_head and module.weight.shape[0] > _HEAD_BLOCK:
                jobs.extend((module, True, start) for start in range(0, module.weight.shape[0], _HEAD_BLOCK))
            else:
                jobs.append((module, False, 0))
        packed = _pack_parallel(jobs)
        for module, _, key, owner in todo:
            parts = sorted(packed[id(module)], key = lambda part: part[0])
            _PACKS[module] = (key, parts)
            ready.append((module, owner, key, parts))
    return ready


def _pack_parallel(jobs):
    """{id(module): [(start, stop, packed), ...]}; threads help because the prepack op releases the GIL."""
    prepack = torch.ops.quantized.linear_prepack_fp16

    def work(job):
        module, is_block, start = job
        weight, bias = module.weight.detach(), module.bias
        stop = min(start + _HEAD_BLOCK, weight.shape[0]) if is_block else weight.shape[0]
        w = weight[start:stop].float()
        b = None if bias is None else bias.detach()[start:stop].float()
        return id(module), (start, stop, prepack(w, b))
    workers = max(1, min(len(jobs), torch.get_num_threads()))
    out = {}
    with _quantized_engine(_fbgemm_engine()):
        if workers == 1:
            results = [work(job) for job in jobs]
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as pool:
                results = list(pool.map(work, jobs))
    for key, part in results:
        out.setdefault(key, []).append(part)
    return out


def _cpu_autocast():
    try:
        return torch.is_autocast_enabled("cpu")
    except TypeError:  # torch < 2.4
        return torch.is_autocast_cpu_enabled()


def _decode_forward(module, owner, key, parts, forward):
    run = torch.ops.quantized.linear_dynamic_fp16
    out_features = module.weight.shape[0]

    def wrapped(x, *args, **kwargs):
        if args or kwargs or x.dtype != torch.float32 or x.device.type != "cpu" or torch.is_grad_enabled() \
                or x.shape[-1] != module.weight.shape[1] or _cpu_autocast() or _key(module, owner) != key:
            # Key checked per call: PEFT unmerges a disabled adapter inside its forward, right before this call.
            return forward(x, *args, **kwargs)
        rows = x.numel() // x.shape[-1] if x.shape[-1] else 0
        if rows == 0 or rows > _MAX_ROWS:
            return forward(x)
        x2 = x.reshape(rows, x.shape[-1]).contiguous()
        if len(parts) == 1:
            y = run(x2, parts[0][2])
        else:
            y = torch.cat([run(x2, packed) for _, _, packed in parts], dim = -1)
        ENGAGED[0] += 1
        return y.view(*x.shape[:-1], out_features)
    return wrapped


def _drop(module):
    """Returns the bytes freed."""
    entry = _PACKS.pop(module, None)
    return 0 if entry is None or entry[1] is None else 2 * module.weight.numel()


def release_fp16_decode(model):
    from .runtime import kept_beside_steps
    if isinstance(model, torch.nn.Module):
        kept_beside_steps.changed(-sum(map(_drop, model.modules())))


class fp16_decode:
    """No-grad calls of at most _MAX_ROWS rows use the fp16 packs inside; exit restores each forward."""

    def __init__(self, model, partial = False):
        self.model, self.partial = model, partial
        self.active = False
        self._patched = []

    def __enter__(self):
        try:
            ready = _prepare(self.model, self.partial) if fp16_decode_wanted(self.model) else None
        except Exception:
            ready = None
        from .runtime import WRAP_LOCK
        with WRAP_LOCK:
            for module, owner, key, parts in ready or ():
                if "forward" not in module.__dict__:  # else another thread has wrapped it
                    module.forward = _decode_forward(module, owner, key, parts, module.forward)
                    self._patched.append(module)
        self.active = bool(ready)  # also on another thread's wrappers: the fp32 copy would change weights it reads
        return self

    def __exit__(self, *exc):
        from .runtime import WRAP_LOCK
        with WRAP_LOCK:
            for module in self._patched:  # _candidates leaves modules with an instance forward out
                module.__dict__.pop("forward", None)
        self._patched = []
        return False
