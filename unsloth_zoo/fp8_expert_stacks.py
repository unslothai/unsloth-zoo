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

"""FP8 expert stacks of compressed-tensors checkpoints, multiplied by their scales as read: transformers reads Linear scales only."""

import json
import os
import threading

import torch

__all__ = ["fp8_expert_stacks", "decode_fp8_expert_stacks"]

_LOCK = threading.RLock()
_FILES = {}


def _header(file):
    with open(file, "rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    header.pop("__metadata__", None)
    return header


def _is_compressed_tensors(model):
    config = getattr(model, "config", None)
    quant = getattr(config, "quantization_config", None)
    quant = quant.to_dict() if hasattr(quant, "to_dict") else quant
    return isinstance(quant, dict) and str(getattr(quant.get("quant_method"), "value", quant.get("quant_method"))) == "compressed-tensors"


class _Stacks:
    def __init__(self, files):
        where = {key: (os.path.abspath(file), info) for file in files for key, info in _header(file).items()}
        self.weights, self.scales, self.handles, self.decoded = {}, set(), {}, set()
        for key, (file, info) in where.items():
            shape, (scale_file, scale) = info["shape"], where.get(key + "_scale", (None, {}))
            if key.endswith(".weight") and str(info["dtype"]).startswith("F8_E4M3") and len(shape) == 3 \
                    and scale.get("shape") == [*shape[:2], 1]:
                self.weights[key] = (file, scale_file)
                self.scales.add(key + "_scale")

    def _read(self, file, key, opener):
        with _LOCK:
            if file not in self.handles:
                self.handles[file] = opener(file, framework = "pt", device = "cpu")
            return self.handles[file].get_tensor(key)

    def decode(self, key, opener):
        file, scale_file = self.weights[key]
        self.decoded.add(key)
        out = self._read(file, key, opener).to(torch.float32)
        return out.mul_(self._read(scale_file, key + "_scale", opener).to(torch.float32))

    def unread(self):
        """Scales of the stacks this load never decoded: their weights were loaded without a scale."""
        return sorted(key + "_scale" for key in self.weights if key not in self.decoded)


class _Slice:
    def __init__(self, stacks, key, opener, plain):
        self.stacks, self.key, self.opener, self.plain = stacks, key, opener, plain

    def get_dtype(self):
        return "F32"

    def get_shape(self):
        return self.plain.get_shape()

    def __getitem__(self, index):
        return self.stacks.decode(self.key, self.opener)[index]


class _File:
    def __init__(self, handle, stacks, opener):
        self._handle, self._stacks, self._opener = handle, stacks, opener

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *args):
        return self._handle.__exit__(*args)

    def keys(self):
        return [key for key in self._handle.keys() if key not in self._stacks.scales]

    def offset_keys(self):
        return [key for key in self._handle.offset_keys() if key not in self._stacks.scales]

    def get_slice(self, key):
        plain = self._handle.get_slice(key)
        return _Slice(self._stacks, key, self._opener, plain) if key in self._stacks.weights else plain

    def get_tensor(self, key):
        return self._stacks.decode(key, self._opener) if key in self._stacks.weights else self._handle.get_tensor(key)


def _install():
    from transformers import modeling_utils

    original = modeling_utils.safe_open
    if getattr(original, "_unsloth_fp8_expert_stacks", False):
        return

    def safe_open(filename, *args, **kwargs):
        handle, entry = original(filename, *args, **kwargs), _FILES.get(os.path.abspath(os.fspath(filename)))
        return handle if entry is None else _File(handle, entry[0], original)

    safe_open._unsloth_fp8_expert_stacks = True
    modeling_utils.safe_open = safe_open


def fp8_expert_stacks(model, checkpoint_files):
    files = [str(file) for file in checkpoint_files or () if str(file).endswith(".safetensors")]
    if not files or not _is_compressed_tensors(model):
        return None
    stacks = _Stacks(files)
    return stacks if stacks.weights else None


class decode_fp8_expert_stacks:
    def __init__(self, stacks):
        self.files = [] if stacks is None else sorted({file for pair in stacks.weights.values() for file in pair})
        self.stacks = stacks

    def __enter__(self):
        if self.files:
            with _LOCK:
                _install()
                for file in self.files:
                    entry = _FILES.setdefault(file, [self.stacks, 0])
                    entry[1] += 1
                    # Overlapping loads read through the first one's stacks: without this the others count as undecoded.
                    self.stacks.decoded = entry[0].decoded
        return self

    def __exit__(self, *exc):
        with _LOCK:
            for file in self.files:
                _FILES[file][1] -= 1
                if not _FILES[file][1]:
                    del _FILES[file]
        if self.stacks is not None:
            self.stacks.handles.clear()
        return False
