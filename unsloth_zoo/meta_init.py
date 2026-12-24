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

"""Build a model on the meta device without touching RAM for its large tables."""

import contextlib

import torch
from torch.overrides import TorchFunctionMode

__all__ = ["init_empty_weights_no_alloc"]

_META_EMPTY_MIN_BYTES = 256 << 20


class _LargeEmptyOnMeta(TorchFunctionMode):
    """`torch.empty` without a device builds large tensors on meta (this thread only)."""

    def __torch_function__(self, func, types, args = (), kwargs = None):
        kwargs = dict(kwargs or {})
        if func is torch.empty and kwargs.get("device") is None and kwargs.get("out") is None:
            meta = func(*args, **{**kwargs, "device": "meta", "pin_memory": False})
            if meta.numel() * meta.element_size() >= _META_EMPTY_MIN_BYTES:
                return meta
        return func(*args, **kwargs)


@contextlib.contextmanager
def init_empty_weights_no_alloc():
    """accelerate's `init_empty_weights(include_buffers = False)`, which allocates each parameter in RAM before moving
    it to meta, except that large parameters skip the RAM. Buffers and small tensors stay real."""
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers = False), _LargeEmptyOnMeta():
        yield
