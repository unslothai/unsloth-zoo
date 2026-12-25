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
_RAM_RESERVE = 1 << 30
_MIN_NEW_TOKENS = 3
_COMPUTE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _enabled():
    return os.environ.get("UNSLOTH_CPU_DENSE_DECODE", "").strip().lower() not in ("0", "false", "no", "off")


def _kind(module):
    if "forward" in module.__dict__:  # an instance forward (a hook that wraps it) would be bypassed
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
    from bitsandbytes.functional import dequantize_4bit
    state = copy.copy(module.weight.quant_state)
    state.dtype = dtype
    return dequantize_4bit(module.weight.data, quant_state = state).reshape(state.shape).to(dtype)


# module -> (weight key, kind of pack, pack): the unpacked weights of 4-bit layers in the matmul library's own 16-bit
# layout, kept between rollouts (the base is frozen). Weak, so a deepcopy or a freed model carries none.
_KEPT = weakref.WeakKeyDictionary()
_KEPT_RAM_SHARE = 0.25


def _kept_enabled():
    return os.environ.get("UNSLOTH_CPU_KEEP_4BIT_ROLLOUT_PACKS", "").strip().lower() not in ("0", "false", "no", "off")


def release_kept_packs(model):
    return sum(_KEPT.pop(module, None) is not None for module in model.modules())


def _pack_kind(rows, found, model):
    """The library that packs this model's 4-bit weights here: "onednn" (bf16), "fbgemm" (fp16, fp32 maths) or None."""
    if not _kept_enabled() or not model.training or rows is None or not 1 <= rows <= 64:
        return None
    module, kind = found[0]
    if kind == "bnb":
        dtype = module.compute_dtype
    else:
        dtype = _autocast_dtype() or next((p.dtype for p in model.parameters() if p.requires_grad), None)
    from .runtime import cpu_bf16_supported
    if dtype == torch.bfloat16 and cpu_bf16_supported():
        from .onednn_decode import _available
        return "onednn" if rows >= 2 and _available(torch.bfloat16) else None
    if dtype == torch.float32 and not cpu_bf16_supported():
        from .fp16_decode import fp16_decode_available
        return "fbgemm" if fp16_decode_available() else None
    return None


def _build_packs(found, how, rows):
    """{module: (key, how, pack)} for every 4-bit layer, from _KEPT or new; None when they do not fit in RAM."""
    from .runtime import _local_world_size, available_ram
    missing = [(module, kind) for module, kind in found
               if (_KEPT.get(module) or (None, None))[:2] != (_key(module, kind), how)]
    if missing:
        size = 2 * sum(module.in_features * module.out_features for module, _ in missing)
        available = available_ram()
        if available is None or size * _local_world_size() > _KEPT_RAM_SHARE * available:
            return None
    if how == "onednn":
        from .onednn_decode import _pack
        with torch.inference_mode(False), torch.no_grad():
            for module, kind in missing:
                _KEPT[module] = (_key(module, kind), how, _pack(_decode(module, kind, torch.bfloat16), torch.bfloat16, rows))
    elif missing:
        import collections
        from concurrent.futures import ThreadPoolExecutor
        from .fp16_decode import _fbgemm_engine, _quantized_engine
        workers, waiting = max(1, torch.get_num_threads()), collections.deque()
        with torch.inference_mode(False), torch.no_grad(), _quantized_engine(_fbgemm_engine()), ThreadPoolExecutor(workers) as pool:
            for module, kind in missing:
                weight = _decode(module, kind, torch.float32)
                waiting.append((module, _key(module, kind), pool.submit(torch.ops.quantized.linear_prepack_fp16, weight, None)))
                if len(waiting) > workers:
                    done, key, result = waiting.popleft()
                    _KEPT[done] = (key, how, result.result())
            for done, key, result in waiting:
                _KEPT[done] = (key, how, result.result())
    return {module: _KEPT[module] for module, _ in found}


def _kept_forward(module, kind, forward, entry):
    key, how, pack = entry
    dtype = torch.bfloat16 if how == "onednn" else torch.float32
    multiply, fp16 = torch.ops.mkldnn._linear_pointwise, torch.ops.quantized.linear_dynamic_fp16

    def wrapped(x, *args, **kwargs):
        if args or kwargs or torch.is_grad_enabled() or x.device.type != "cpu" or not x.numel() or _key(module, kind) != key \
                or (_autocast_dtype() or dtype) != dtype or (kind == "gguf" and (_autocast_dtype() or x.dtype) != dtype) \
                or (kind == "bnb" and module.compute_dtype != dtype):
            return forward(x, *args, **kwargs)
        ENGAGED[0] += 1
        bias = None if module.bias is None else module.bias.to(dtype)
        rows = x.to(dtype).reshape(-1, x.shape[-1]).contiguous()
        if how == "onednn":
            y = multiply(rows, pack, bias, "none", [], "")
        else:
            y = fp16(rows, pack)
            if bias is not None:
                y += bias
        y = y.view(*x.shape[:-1], y.shape[-1])
        return y.to(x.dtype) if kind == "bnb" else y
    return wrapped


def _autocast_dtype():
    try:
        return torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else None
    except (TypeError, AttributeError):  # torch < 2.4
        return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None


def _dense_forward(module, kind, forward, room):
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
                room[0] += numel * next(iter(kept))[0].itemsize
                kept.clear()
            if numel * dtype.itemsize > room[0]:
                return forward(x)
            room[0] -= numel * dtype.itemsize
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
        self._patched = []

    def _eligible(self):
        if not _enabled() or not isinstance(self.model, torch.nn.Module) or \
                (self.new_tokens is not None and self.new_tokens < _MIN_NEW_TOKENS):
            return [], [0]
        found = [(module, kind) for module in self.model.modules() if (kind := _kind(module)) is not None]
        if not found:
            return [], [0]
        from .runtime import _local_world_size, available_ram
        available = available_ram()
        if available is None:
            return [], [0]
        # Every training process on this host reads the same free RAM and keeps its own weights.
        room = min(_RAM_SHARE * available, available - _RAM_RESERVE) / _local_world_size()
        return (found if room > 0 else []), [room]

    def __enter__(self):
        try:
            found, room = self._eligible()
        except Exception:
            found, room = [], [0]
        packs = None
        if found:
            try:
                how = _pack_kind(self.rows, found, self.model)
                packs = _build_packs(found, how, self.rows) if how else None
            except Exception:
                packs = None
        for module, kind in found:
            module.forward = _dense_forward(module, kind, module.forward, room) if packs is None else \
                _kept_forward(module, kind, module.forward, packs[module])
            self._patched.append(module)
        self.active = len(self._patched)
        return self

    def __exit__(self, *exc):
        for module in self._patched:
            module.__dict__.pop("forward", None)
        if self._patched:
            from .runtime import _trim_if_idle
            _trim_if_idle()  # glibc keeps freed blocks this size; inside Trainer.train the next step reuses them
        self._patched = []
        return False
