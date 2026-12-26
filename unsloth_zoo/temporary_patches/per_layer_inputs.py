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

"""Gemma 3n and Gemma 4 E2B / E4B read `per_layer_inputs[:, :, i, :]` per layer, and autograd answers each read with a
full-size zero tensor and adds them all up. As slices of one `unbind` the gradients are stacked once, bit for bit the same."""

import functools

import torch

# Only TEMPORARY_PATCHES: cpu/runtime.py loads this file with a stand-in .common.
from .common import TEMPORARY_PATCHES

__all__ = ["patch_per_layer_input_gradient"]

_ALL = slice(None)


class _PerLayerInputs:
    """`tensor`, but `[:, :, i, :]` is slice i of one unbind."""

    __slots__ = ("tensor", "slices")

    def __init__(self, tensor):
        self.tensor, self.slices = tensor, tensor.unbind(2)

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 4 and type(key[1]) is slice and key[0] == _ALL and key[3] == _ALL:
            if type(key[2]) is int and key[1] == _ALL:
                return self.slices[key[2]]
            if key[2] == _ALL:
                # Transformers >= 5.23 slices the tokens in front of the KV-shared layers, in training down to all of them.
                tensor = self.tensor[key]
                return self if tensor.shape == self.tensor.shape else _PerLayerInputs(tensor)
        return self.tensor[key]

    def __getattr__(self, name):
        if name in ("tensor", "slices"):
            raise AttributeError(name)
        return getattr(self.tensor, name)

    @classmethod
    def __torch_function__(cls, func, types, args = (), kwargs = None):
        args, kwargs = torch.utils._pytree.tree_map_only(cls, lambda x: x.tensor, (args, kwargs or {}))
        return func(*args, **kwargs)


def _read_as_slices(original):
    @functools.wraps(original)
    def project_per_layer_inputs(self, inputs_embeds, per_layer_inputs = None, *args, **kwargs):
        out = original(self, inputs_embeds, per_layer_inputs, *args, **kwargs)
        # Without per_layer_inputs the caller (pipeline parallel) mixes them in itself.
        if (
            per_layer_inputs is None or type(out) is not torch.Tensor or out.dim() != 4 or not out.requires_grad
            or torch.compiler.is_compiling()
        ):
            return out
        return _PerLayerInputs(out)

    project_per_layer_inputs._unsloth_slices = True
    return project_per_layer_inputs


def patch_per_layer_input_gradient():
    import importlib
    patched = False
    for family, name in (("gemma4", "Gemma4TextModel"), ("gemma3n", "Gemma3nTextModel")):
        try:
            cls = getattr(importlib.import_module(f"transformers.models.{family}.modeling_{family}"), name)
        except (ImportError, AttributeError):
            continue
        original = cls.__dict__.get("project_per_layer_inputs")
        if original is None or getattr(original, "_unsloth_slices", False):
            continue
        cls.project_per_layer_inputs = _read_as_slices(original)
        patched = True
    return patched


TEMPORARY_PATCHES.append(patch_per_layer_input_gradient)
