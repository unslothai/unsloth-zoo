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

import copy
import os
import weakref

import torch
import torch.nn.functional as F

__all__ = ["dense_decode", "ENGAGED"]

ENGAGED = [0]

_RAM_SHARE = 0.5
_MIN_NEW_TOKENS = 3
_COMPUTE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _enabled():
    return os.environ.get("UNSLOTH_CPU_DENSE_DECODE", "").strip().lower() not in ("0", "false", "no", "off")


def _kind(module):
    # An instance forward (a hook that wraps it) would be bypassed; kept_weights' only answers from the same weight.
    if "forward" in module.__dict__ and not hasattr(module.__dict__["forward"], "_unsloth_kept_weight"):
        return None
    if getattr(module, "_unsloth_gguf_packed_linear", False):
        packed = module._parameters.get("weight_packed", None)
        if packed is None or packed.device.type != "cpu" or packed.dim() != 2 or packed.requires_grad \
                or packed.is_inference() \
                or "_unsloth_gguf_packed_home" in module.__dict__:
            return None
        return "gguf"
    if type(module).__name__ == "Linear4bit" and type(module).__module__.startswith("bitsandbytes."):
        weight = module.weight
        state = getattr(weight, "quant_state", None)
        if state is None or weight.device.type != "cpu" or weight.requires_grad or module.compute_dtype is None \
                or weight.is_inference() \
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
    if kind == "head":
        return module.weight.detach().to(dtype)
    import bitsandbytes.functional as bnb_functional
    # Unsloth's own bitsandbytes hands over a decode it keeps, so that the weight is not in RAM twice.
    hand_over = getattr(bnb_functional, "dequantize_4bit_to_keep", None)
    if hand_over is not None:
        return hand_over(module.weight.data, module.weight.quant_state, dtype).reshape(module.weight.quant_state.shape)
    state = copy.copy(module.weight.quant_state)
    state.dtype = dtype
    return bnb_functional.dequantize_4bit(module.weight.data, quant_state = state).reshape(state.shape).to(dtype)


# layer -> (key, library, pack, ref to the weight); a None pack means fp16 cannot hold the weight.
_KEPT = weakref.WeakKeyDictionary()
_KEPT_RAM_SHARE = 0.35  # below _RAM_SHARE: the rollout's unpacked float32 weights also sit in RAM at the peak
_FBGEMM_MAX_ROWS = 256
_FP16_ROW_ERROR = 2 ** -10  # fp16 rounds within 2^-11 relative; more row error means values underflow


_TRAINING_BYTES = [0]  # held by kept_weights.py while a model trains: both share _KEPT_RAM_SHARE


def _kept_room(temporary = False):
    from .runtime import room_for_copies
    held = _TRAINING_BYTES[0] + sum(2 * module.in_features * module.out_features
                                    for module, entry in _KEPT.items() if entry[2] is not None)
    return room_for_copies(_KEPT_RAM_SHARE, held, temporary = temporary)


def _numel(found):
    return sum(module.in_features * module.out_features for module, _ in found)


def _temporary_room(found):
    """For the float32 weights of the layers without a pack, which one rollout unpacks."""
    from .runtime import kept_beside_steps, room_for, room_for_copies
    without = [(module, kind) for module, kind in found if module not in _KEPT and kind != "head"]
    return kept_beside_steps.temporary_room(room_for(4 * _numel(without), lambda: room_for_copies(_RAM_SHARE, temporary = True)))


def _kept_enabled():
    return os.environ.get("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS", "").strip().lower() not in ("0", "false", "no", "off")


def _keep(module, key, library, pack, weight):
    _KEPT[module] = (key, library, pack, weakref.ref(weight))


def _is_current(entry, module, kind):
    """Checks the weight ref too: PEFT merge/unmerge makes a new weight, often at a freed address."""
    return entry[3]() is _packed(module, kind) and entry[0] == _key(module, kind)


def _drop(module):
    """The bytes that are free then."""
    entry = _KEPT.pop(module, None)
    return 0 if entry is None or entry[2] is None else 2 * module.in_features * module.out_features


def release_kept_packs(model):
    from .runtime import kept_beside_steps
    freed = sum(map(_drop, model.modules()))
    kept_beside_steps.changed(-freed)
    return freed


def _fits_fp16(weight):
    for rows in weight.split(64):  # in the cache: over ten times faster than the whole weight at once
        error = rows.half().float().sub_(rows)
        if not bool((error.norm(dim = 1) <= _FP16_ROW_ERROR * rows.norm(dim = 1)).all()):  # an infinity gives NaN
            return False
    return True


def _pack_library(dtype, model, rows):
    if not _kept_enabled() or not model.training or rows is None or not 1 <= rows <= 64:
        return None
    from .runtime import cpu_bf16_supported
    if cpu_bf16_supported():
        from .onednn_decode import _available
        return "onednn" if dtype == torch.bfloat16 and rows >= 2 and _available(torch.bfloat16) else None
    from .fp16_decode import fp16_decode_available
    return "fbgemm" if dtype == torch.float32 and fp16_decode_available() else None


def _dense_head(model):
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if type(head) is not torch.nn.Linear or "forward" in head.__dict__:
        return []
    weight = head.weight
    return [(head, "head")] if weight.dtype == torch.bfloat16 and weight.device.type == "cpu" and not weight.requires_grad \
        and not weight.is_inference() else []


def _kept_packs(found, library, rows):
    from .runtime import kept_beside_steps
    kept_beside_steps.shrink([module for module, _ in found], _drop)
    missing = [(module, kind) for module, kind in found
               if (entry := _KEPT.get(module)) is None or entry[1] != library or not _is_current(entry, module, kind)]
    if missing:
        kept_beside_steps.changed(-sum(_drop(module) for module, _ in missing))
        # The output layer is the last one: it saves the least per byte.
        layers = kept_beside_steps.fitting([(entry[0], 2 * _numel([entry])) for entry in missing],
                                           2 * (_numel(found) - _numel(missing)), _kept_room)
        fitting = [entry for entry in missing if entry[0] in layers]
        # inference_mode(False): the packs outlive a caller's inference_mode.
        with torch.inference_mode(False), torch.no_grad():
            (_build_onednn if library == "onednn" else _build_fbgemm)(fitting, rows)
        # fp16 cannot hold these: they have no pack.
        kept_beside_steps.changed(-2 * _numel([entry for entry in fitting if entry[0] in _KEPT and _KEPT[entry[0]][2] is None]))
    return {module: _KEPT[module] for module, _ in found if module in _KEPT}


def _build_onednn(missing, rows):
    from .onednn_decode import _pack
    for module, kind in missing:
        pack = _pack(_decode(module, kind, torch.bfloat16), torch.bfloat16, rows)
        _keep(module, _key(module, kind), "onednn", pack, _packed(module, kind))


def _build_fbgemm(missing, rows):
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from .fp16_decode import _fbgemm_engine, _quantized_engine
    workers, waiting = max(1, torch.get_num_threads()), deque()

    def finish():
        module, key, source, result = waiting.popleft()
        _keep(module, key, "fbgemm", result.result(), source)
    with _quantized_engine(_fbgemm_engine()), ThreadPoolExecutor(workers) as pool:
        for module, kind in missing:
            weight, key, source = _decode(module, kind, torch.float32), _key(module, kind), _packed(module, kind)
            if not _fits_fp16(weight):
                _keep(module, key, "fbgemm", None, source)
                continue
            waiting.append((module, key, source, pool.submit(torch.ops.quantized.linear_prepack_fp16, weight, None)))
            if len(waiting) > workers:
                finish()
        while waiting:
            finish()


class _rollout_packs:
    """Looks up or builds the packs at the first call: only then is the autocast dtype known."""

    def __init__(self, model, found, rows, room):
        self.model, self.found, self.rows, self.room = model, found, rows, room
        self.dtype, self.library, self.packs = None, None, {}

    def get(self, module, dtype):
        if self.dtype is None:
            self.dtype = dtype
            try:
                self.library = _pack_library(dtype, self.model, self.rows)
                if self.library is not None:
                    found = self.found if self.library == "onednn" else [f for f in self.found if f[1] != "head"]
                    self.packs = _kept_packs(found, self.library, self.rows)
                    self.room[0] = min(self.room[0], _temporary_room(self.found))
            except Exception:
                self.packs = {}
        return self.packs.get(module) if dtype == self.dtype else None


def _kept_forward(module, kind, own, dense, packs):
    """Long fbgemm prompts go to ``own`` (the layer's forward), so no unpacked copy stays beside the pack."""
    def wrapped(x, *args, **kwargs):
        if args or kwargs or torch.is_grad_enabled() or x.device.type != "cpu" or not x.numel():
            return own(x, *args, **kwargs)
        autocast = _autocast_dtype()
        dtype = module.compute_dtype if kind == "bnb" else autocast or x.dtype
        entry = packs.get(module, dtype) if autocast in (None, dtype) else None
        rows = x.numel() // x.shape[-1]
        if entry is None or entry[2] is None or not _is_current(entry, module, kind):
            return dense(x)
        if entry[1] == "fbgemm" and rows > _FBGEMM_MAX_ROWS:
            return own(x)
        flat = x.reshape(rows, x.shape[-1]).to(dtype).contiguous()
        bias = None if module.bias is None else module.bias.to(dtype)
        if entry[1] == "onednn":
            from .onednn_decode import _multiply
            y = _multiply(flat, entry[2], bias)
        else:
            y = torch.ops.quantized.linear_dynamic_fp16(flat, entry[2])
            if bias is not None:
                y += bias
        ENGAGED[0] += 1
        y = y.view(*x.shape[:-1], y.shape[-1])
        return y.to(x.dtype) if kind == "bnb" else y
    return wrapped


def _autocast_dtype():
    try:
        return torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else None
    except (TypeError, AttributeError):  # torch < 2.4
        return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None


def _dense_forward(module, kind, forward, room):
    """``room``: bytes that may still be unpacked, bytes that are."""
    kept = {}
    numel = module.in_features * module.out_features

    def wrapped(x, *args, **kwargs):
        if args or kwargs or torch.is_grad_enabled() or x.device.type != "cpu" or not x.numel():
            return forward(x, *args, **kwargs)
        autocast = _autocast_dtype()
        dtype = module.compute_dtype if kind == "bnb" else (autocast or x.dtype)
        # bitsandbytes computes in compute_dtype under autocast too; another autocast dtype falls back to forward.
        if dtype not in _COMPUTE_DTYPES or autocast not in (None, dtype):
            return forward(x)
        key = (dtype, _key(module, kind))
        weight = kept.get(key, None)
        if weight is None:
            if kept:
                size = numel * next(iter(kept))[0].itemsize
                room[:] = room[0] + size, room[1] - size
                kept.clear()
            if numel * dtype.itemsize > room[0]:
                return forward(x)
            room[:] = room[0] - numel * dtype.itemsize, room[1] + numel * dtype.itemsize
            weight = kept[key] = _decode(module, kind, dtype)
        ENGAGED[0] += 1
        bias = None if module.bias is None else module.bias.to(dtype)
        y = F.linear(x.to(dtype), weight, bias)
        return y.to(x.dtype) if kind == "bnb" else y
    return wrapped


class dense_decode:
    def __init__(self, model, new_tokens = None, rows = None):
        self.model, self.new_tokens, self.rows = model, new_tokens, rows
        self.active = 0
        self._patched, self._room = [], [0, 0]

    def _eligible(self):
        if not _enabled() or not isinstance(self.model, torch.nn.Module) or \
                (self.new_tokens is not None and self.new_tokens < _MIN_NEW_TOKENS):
            return [], 0
        found = [(module, kind) for module in self.model.modules() if (kind := _kind(module)) is not None]
        if not found:
            return [], 0
        from .runtime import allow_heap_trim, kept_beside_steps, ram_is_short
        if ram_is_short():
            release_kept_packs(self.model)
            allow_heap_trim()  # the packs are free now, but still in the heap
        room = _temporary_room(found)
        if kept_beside_steps.as_before and room <= 0 and not any(module in _KEPT for module, _ in found):
            return [], 0
        return found, room

    def __enter__(self):
        try:
            found, room = self._eligible()
        except Exception:
            found, room = [], 0
        room = self._room = [room, 0]
        head = _dense_head(self.model) if found and _kept_enabled() and self.model.training else []
        packs = _rollout_packs(self.model, found + head, self.rows, room)
        from .runtime import WRAP_LOCK
        with WRAP_LOCK:
            for module, kind in found + head:
                before = module.__dict__.get("forward")
                if _kind(module) is None if kind != "head" else before is not None:
                    continue  # another thread has wrapped it
                unpacked = kind == "head" or getattr(before, "_unsloth_kept_weight", (None,) * 3)[2] is not None
                dense = module.forward if unpacked else _dense_forward(module, kind, module.forward, room)
                module.forward = _kept_forward(module, kind, module.forward, dense, packs)
                self._patched.append((module, before))
        self.active = len(self._patched)
        return self

    def __exit__(self, *exc):
        from .runtime import WRAP_LOCK, _trim_if_idle, kept_beside_steps
        with WRAP_LOCK:
            for module, before in self._patched:
                module.__dict__.pop("forward", None)
                if before is not None:
                    module.forward = before
        if self._patched:
            kept_beside_steps.unpacked = self._room[1]
            _trim_if_idle()  # glibc keeps freed blocks this size; inside Trainer.train the next step reuses them
        self._patched = []
        return False
