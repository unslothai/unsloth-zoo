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

# Tensors of at least this many bytes are created on meta by `init_empty_weights_no_alloc`.
_META_EMPTY_MIN_BYTES = 256 << 20


class _LargeEmptyOnMeta(TorchFunctionMode):
    """`torch.empty` without a device builds large tensors on meta. Thread local, as every torch function mode."""

    def __torch_function__(self, func, types, args = (), kwargs = None):
        kwargs = dict(kwargs or {})
        if func is torch.empty and kwargs.get("device") is None and kwargs.get("out") is None:
            meta = func(*args, **{**kwargs, "device": "meta", "pin_memory": False})
            if meta.numel() * meta.element_size() >= _META_EMPTY_MIN_BYTES:
                return meta
        return func(*args, **kwargs)


@contextlib.contextmanager
def init_empty_weights_no_alloc():
    """accelerate's `init_empty_weights(include_buffers = False)` without its CPU allocations: it creates every
    parameter in RAM before it moves it to meta, which the OS refuses for a table larger than the RAM (the n-gram table
    of Qwen3.8-Flash-Next is 102 GB in 16 bit, 205 GB in float32). Buffers and small tensors stay real."""
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers = False), _LargeEmptyOnMeta():
        yield
