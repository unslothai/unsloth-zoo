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

"""Card memory to ordinary RAM through one small page-locked buffer.

A plain `.to("cpu")` goes through one small buffer of the driver, emptied by one thread. Here the card fills one part
of a page-locked buffer while torch's CPU threads empty another. The buffer exists only inside `fast_copies_to_ram()`
and is unlocked and freed when the last load or save that uses it ends."""

import os
import threading
from contextlib import contextmanager

import torch
from torch.utils._python_dispatch import TorchDispatchMode

__all__ = ["fast_copies_to_ram", "model_to_ram", "to_ram"]

_PART = 8 << 20
_PARTS = 4  # 32 MiB in all
_SMALLEST = 2 << 20
_FREE_RAM = 1 << 30  # what must be free beside the buffer

_LOCK = threading.Lock()
_COPYING = threading.Lock()
_USERS = 0
_BUFFER = None  # (page-locked bytes, registration), or False once refused


@contextmanager
def fast_copies_to_ram():
    """`to_ram` may use the shared buffer inside: made at the first large copy, freed by the last user."""
    global _USERS, _BUFFER
    with _LOCK:
        _USERS += 1
    try:
        yield
    finally:
        with _LOCK:
            _USERS -= 1
            if _USERS == 0:
                _BUFFER = None


def _buffer():
    global _BUFFER
    with _LOCK:
        if _USERS == 0:
            return None
        if _BUFFER is None:
            _BUFFER = _lock_pages() or False
        return _BUFFER or None


def _lock_pages():
    if (os.environ.get("UNSLOTH_FAST_RAM_COPIES", "1") == "0"
            or os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY", "0") == "1"):
        return None
    from . import block_swap
    try:
        if not block_swap._can_register() or block_swap._host_memory()[1] < _FREE_RAM + _PART * _PARTS:
            return None
        with torch.inference_mode(False):  # it outlives the load or save that makes it
            pages = torch.empty(_PART * _PARTS, dtype = torch.uint8)
        return pages, block_swap._Registered(pages, pages.numel())
    except Exception:
        return None  # no room for page-locked memory, or a driver without it


def _copy_in_parts(out, src, pages, event):
    """Bytes of `src` into `out`: one part of `pages` is emptied while the next ones fill."""
    size = pages.numel() // _PARTS
    waiting = []

    def empty_oldest():
        done, start, part = waiting.pop(0)
        done.synchronize()
        out[start:start + part.numel()].copy_(part)

    try:
        for i, start in enumerate(range(0, src.numel(), size)):
            if len(waiting) == _PARTS:
                empty_oldest()
            piece = src[start:start + size]
            part = pages[i % _PARTS * size:][:piece.numel()]
            part.copy_(piece, non_blocking = True)
            done = event()
            done.record()
            waiting.append((done, start, part))
        while waiting:
            empty_oldest()
    finally:
        for done, _, _ in waiting:
            done.synchronize()  # after an error: nothing may still write the shared buffer


def to_ram(t, out = None):
    """`t` in ordinary RAM (in `out` when given): `t.to("cpu")` or `out.copy_(t)`, faster where that is possible."""
    def plain():
        return t.to("cpu") if out is None else out.copy_(t)
    if (t.device.type != "cuda" or type(t) is not torch.Tensor or t.nbytes < _SMALLEST or not t.is_contiguous()
            or (out is not None and (type(out) is not torch.Tensor or out.device.type != "cpu" or out.dtype != t.dtype
                                     or out.shape != t.shape or not out.is_contiguous() or out.is_pinned()))):
        return plain()
    held = _buffer()
    if held is None or not _COPYING.acquire(blocking = False):
        return plain()
    try:
        with torch.no_grad(), torch.cuda.device(t.device):
            host = torch.empty_like(t, device = "cpu") if out is None else out
            _copy_in_parts(host.reshape(-1).view(torch.uint8), t.detach().reshape(-1).view(torch.uint8), held[0],
                           torch.cuda.Event)
        return host
    except RuntimeError:
        return plain()
    finally:
        _COPYING.release()


class _MovesThroughBuffer(TorchDispatchMode):
    """Every `.to("cpu")` below it takes `to_ram`: quantized parameters rebuild themselves around that call."""

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        kwargs = kwargs or {}
        if func is torch.ops.aten._to_copy.default:
            t = args[0]
            own = getattr(type(t), "__torch_dispatch__", None)
            if (t.device.type == "cuda" and str(kwargs.get("device")) == "cpu"
                    and own in (torch.Tensor.__torch_dispatch__, torch._C._disabled_torch_dispatch_impl)
                    and t.layout == torch.strided and kwargs.get("dtype") in (None, t.dtype)
                    and kwargs.get("layout") in (None, torch.strided)
                    and kwargs.get("memory_format") in (None, torch.preserve_format)):
                return to_ram(t.detach().as_subclass(torch.Tensor))
        return func(*args, **kwargs)


def model_to_ram(model):
    """`model.to("cpu")`."""
    with fast_copies_to_ram():
        if _buffer() is None:
            return model.to("cpu")
        with _MovesThroughBuffer():
            return model.to("cpu")
