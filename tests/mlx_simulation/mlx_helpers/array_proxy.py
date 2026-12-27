# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Call before importing any unsloth_zoo MLX module."""

from __future__ import annotations

import torch


_PATCHED = False


class _AtProxy:
    __slots__ = ("_tensor", "_idx")

    def __init__(self, tensor, idx):
        self._tensor = tensor
        self._idx = idx

    def set(self, value):
        out = self._tensor.clone()
        out[self._idx] = value
        return out

    def add(self, value):
        out = self._tensor.clone()
        out[self._idx] = out[self._idx] + value
        return out

    def multiply(self, value):
        out = self._tensor.clone()
        out[self._idx] = out[self._idx] * value
        return out

    def divide(self, value):
        out = self._tensor.clone()
        out[self._idx] = out[self._idx] / value
        return out

    def maximum(self, value):
        out = self._tensor.clone()
        out[self._idx] = torch.maximum(out[self._idx], value)
        return out

    def minimum(self, value):
        out = self._tensor.clone()
        out[self._idx] = torch.minimum(out[self._idx], value)
        return out


class _AtAccessor:
    __slots__ = ("_tensor",)

    def __init__(self, tensor):
        self._tensor = tensor

    def __getitem__(self, idx):
        return _AtProxy(self._tensor, idx)


def patch_tensor_with_mlx_methods():
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    def astype(self, dtype):
        return self.to(dtype)
    torch.Tensor.astype = astype

    def expand_dims(self, axis):
        return self.unsqueeze(axis)
    torch.Tensor.expand_dims = expand_dims

    if not hasattr(torch.Tensor, "_orig_transpose_for_mlx_shim"):
        torch.Tensor._orig_transpose_for_mlx_shim = torch.Tensor.transpose

        def transpose(self, *args):
            if len(args) >= 3:
                return self.permute(*args)
            if len(args) == 1 and isinstance(args[0], (list, tuple)):
                seq = args[0]
                if len(seq) >= 3:
                    return self.permute(*seq)
                return torch.Tensor._orig_transpose_for_mlx_shim(self, *seq)
            if len(args) == 0:
                # MLX no-arg transpose reverses all axes
                return self.permute(*reversed(range(self.ndim)))
            return torch.Tensor._orig_transpose_for_mlx_shim(self, *args)

        torch.Tensor.transpose = transpose

    if not hasattr(torch.Tensor, "at"):
        @property
        def at(self):
            return _AtAccessor(self)
        torch.Tensor.at = at
