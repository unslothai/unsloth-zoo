# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Copies card memory to RAM through a small page-locked buffer; own threads, as torch's wait for the slowest."""

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

__all__ = ["Parts", "fast_copies_to_ram", "model_to_ram", "threads_within_cpu_limit", "to_ram"]

_PART = 8 << 20
_PARTS = 4  # 32 MiB in all
_SMALLEST = 2 << 20
_FREE_RAM = 1 << 30  # beside the buffer

_LOCK = threading.Lock()
_COPYING = threading.Lock()
_USERS = 0
_BUFFER = None  # (page-locked bytes, registration, threads), or False once refused


_OMP_BINDING = ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY")


@contextmanager
def threads_within_cpu_limit():
    """For copies from RAM to RAM: torch takes a thread per core, and above a container's CPU limit they only wait."""
    from .dataset_num_proc import _cgroup_cpu_quota, _usable_cpus
    threads = torch.get_num_threads()
    if any(os.environ.get(name) for name in _OMP_BINDING):
        # OpenMP pins this thread to one place, so its affinity hides the other CPUs.
        usable = max(1, int(_cgroup_cpu_quota() or threads))
    else:
        usable = _usable_cpus() or threads
    if threads <= usable:
        yield
        return
    torch.set_num_threads(usable)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@contextmanager
def fast_copies_to_ram():
    """The shared buffer is made at the first large copy and freed by the last user."""
    global _USERS, _BUFFER
    with _LOCK:
        _USERS += 1
    try:
        yield
    finally:
        with _LOCK:
            _USERS -= 1
            if _USERS == 0:
                if _BUFFER:
                    _BUFFER[2].shutdown()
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
        return pages, block_swap._Registered(pages, pages.numel()), ThreadPoolExecutor(_PARTS, "unsloth-to-ram")
    except Exception:
        return None


def _fill(src, pages, event):
    """Yields (offset, part, done); a part is refilled `_PARTS` parts later, so its user must be finished by then."""
    size = pages.numel() // _PARTS
    for i, start in enumerate(range(0, src.numel(), size)):
        piece = src[start:start + size]
        part = pages[i % _PARTS * size:][:piece.numel()]
        part.copy_(piece, non_blocking = True)
        done = event()
        done.record(torch.cuda.current_stream(src.device)) if src.is_cuda else done.record()
        yield start, part, done


def _copy_in_parts(out, src, held, event):
    pages, _, threads = held
    out, working = out.numpy(), []

    def empty(start, part, done):
        done.synchronize()
        np.copyto(out[start:start + part.numel()], part.numpy())

    parts = _fill(src, pages, event)
    try:
        while True:
            if len(working) == _PARTS:
                working.pop(0).result()
            filled = next(parts, None)
            if filled is None:
                break
            try:
                working.append(threads.submit(empty, *filled))
            except RuntimeError:
                filled[2].synchronize()
                raise
        while working:
            working.pop(0).result()
    finally:
        for work in working:
            work.exception()  # after an error: nothing may still use the shared buffer


def _takes_the_buffer(t):
    return t.device.type == "cuda" and type(t) is torch.Tensor and t.nbytes >= _SMALLEST and t.is_contiguous()


class Parts:
    """Yields (offset, numpy bytes) in order, each valid only until the next one."""

    def __init__(self, t):
        self.t = t.detach()
        self.nbytes = t.nbytes

    def __iter__(self):
        src, event, at, waiting = self.t.reshape(-1).view(torch.uint8), torch.cuda.Event, 0, []
        held = _buffer() if _takes_the_buffer(self.t) else None
        if held is not None and _COPYING.acquire(blocking = False):
            try:
                parts = _fill(src, held[0], event)
                while True:
                    if len(waiting) < _PARTS and (filled := next(parts, None)) is not None:
                        waiting.append(filled)
                        continue
                    if not waiting:
                        break
                    waiting[0][2].synchronize()
                    yield waiting[0][0], waiting[0][1].numpy()
                    start, part, _ = waiting.pop(0)
                    at = start + part.numel()
            except RuntimeError:
                pass  # the rest goes the plain way
            finally:
                try:
                    for _, _, done in waiting:
                        done.synchronize()  # nothing may still write the shared buffer
                finally:
                    _COPYING.release()
        if at < src.numel():
            yield at, src[at:].to("cpu").numpy()


def to_ram(t, out = None):
    """`t` in ordinary RAM (in `out` when given), through the shared buffer where possible."""
    def plain():
        return t.to("cpu") if out is None else out.copy_(t)
    if (not _takes_the_buffer(t)
            or (out is not None and (type(out) is not torch.Tensor or out.device.type != "cpu" or out.dtype != t.dtype
                                     or out.shape != t.shape or not out.is_contiguous() or out.is_pinned()))):
        return plain()
    held = _buffer()
    if held is None or not _COPYING.acquire(blocking = False):
        return plain()
    try:
        with torch.no_grad():
            host = torch.empty_like(t, device = "cpu") if out is None else out
            _copy_in_parts(host.detach().reshape(-1).view(torch.uint8), t.detach().reshape(-1).view(torch.uint8), held,
                           torch.cuda.Event)
        return host
    except RuntimeError:
        return plain()
    finally:
        _COPYING.release()


class _MovesThroughBuffer(TorchDispatchMode):
    """Quantized parameters rebuild themselves around `.to("cpu")`, so that call is redirected to `to_ram`."""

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
    with fast_copies_to_ram():
        if _buffer() is None:
            return model.to("cpu")
        with _MovesThroughBuffer():
            return model.to("cpu")
