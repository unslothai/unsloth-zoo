# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib

import torch
from torch.overrides import TorchFunctionMode

__all__ = ["init_empty_weights_no_alloc"]

_META_EMPTY_MIN_BYTES = 256 << 20


class _LargeEmptyOnMeta(TorchFunctionMode):
    """torch.empty without a device builds large tensors on meta, in this thread only."""

    def __torch_function__(self, func, types, args = (), kwargs = None):
        kwargs = dict(kwargs or {})
        if func is torch.empty and kwargs.get("device") is None and kwargs.get("out") is None:
            meta = func(*args, **{**kwargs, "device": "meta", "pin_memory": False})
            if meta.numel() * meta.element_size() >= _META_EMPTY_MIN_BYTES:
                return meta
        return func(*args, **kwargs)


@contextlib.contextmanager
def init_empty_weights_no_alloc():
    """Large parameters are never allocated in RAM; buffers stay real."""
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers = False), _LargeEmptyOnMeta():
        yield
