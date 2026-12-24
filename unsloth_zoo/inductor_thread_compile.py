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

"""Compile a graph's Triton kernels on threads where Inductor has one compile worker (Windows, whose worker pool needs
fork; a container pinned to one GPU, whose workers cannot find it).

Inductor then builds the kernels of a graph one after the other in this process. Triton releases the GIL in LLVM and
ptxas, so threads can fill Triton's disk cache for all of them first; Inductor's own code runs unchanged afterwards and
finds every binary there. A thread that fails changes nothing: Inductor compiles that kernel and raises its own error.

UNSLOTH_THREADED_KERNEL_COMPILE=0 turns it off, a number above 1 sets the thread count (and turns it on wherever
Inductor has one worker). UNSLOTH_COMPILE_THREADS=1 / TORCHINDUCTOR_COMPILE_THREADS=1 set by the user turn it off."""

__all__ = ["patch_inductor_threaded_kernels", "threaded_kernel_count"]

import contextvars
import functools
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor

_FLAG = "_unsloth_threaded_kernels"
_MAX_THREADS = 8  # more is not faster and takes more memory
_COUNT = [0]


def threaded_kernel_count():
    """Kernels handed to threads so far in this process."""
    return _COUNT[0]


def _cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return getattr(os, "process_cpu_count", os.cpu_count)() or 1


def _thread_count():
    """Threads to use now; 1 = leave the compile to Inductor."""
    value = os.environ.get("UNSLOTH_THREADED_KERNEL_COMPILE", "").strip().lower()
    if value in ("0", "off", "false", "no") or os.environ.get("TRITON_INTERPRET", "0") == "1":
        return 1
    import torch._inductor.config as inductor_config

    if (getattr(inductor_config, "compile_threads", 1) or 2) > 1:
        return 1  # Inductor's worker pool is on
    if getattr(inductor_config.triton, "proton_profiling", False):
        return 1
    if value.isdigit() and int(value) > 1:
        return int(value)
    if os.environ.get("UNSLOTH_FORCE_SINGLE_COMPILE_WORKER", "0") == "1":
        # unsloth sets TORCHINDUCTOR_COMPILE_THREADS=1 itself here, so only Unsloth's own variable is the user's word.
        requested = os.environ.get("UNSLOTH_COMPILE_THREADS", "").strip()
        requested = int(requested) if requested.isdigit() and int(requested) > 0 else None
    elif sys.platform == "win32":
        from unsloth_zoo.temporary_patches.common import requested_compile_threads

        requested = requested_compile_threads()
    else:
        return 1
    return min(_MAX_THREADS, _cpu_count() if requested is None else requested)


@functools.lru_cache(1)
def _pool(threads):
    return ThreadPoolExecutor(threads, thread_name_prefix = "unsloth_kernel_compile")


def _load_kernel(kernel_name, source_code):
    """The generated kernel from a module object of our own: Inductor keeps and later uses the one it loads itself."""
    from torch._inductor.codecache import PyCodeCache

    key, path = PyCodeCache.write(source_code)
    with open(path) as file:
        code = compile(file.read(), path, "exec", dont_inherit = True)
    module = types.ModuleType(f"unsloth_kernel_compile.{key}")
    module.__file__ = path
    exec(code, module.__dict__, module.__dict__)
    return getattr(module, kernel_name)


def _fill_cache(kernel_name, source_code, device):
    try:
        import torch

        if device is not None and torch.cuda.current_device() != device:
            torch.cuda.set_device(device)
        _load_kernel(kernel_name, source_code).precompile(warm_cache_only = True)
        return True
    except Exception:
        return False


@functools.lru_cache(1)
def _pending_class():
    """A subclass of Inductor's own future: MultiKernelCall and the lazy compile of AOT packages take kernels that
    async_compile.wait() never sees, and accept only a kernel or that type (TritonFuture on torch 2.6)."""
    from torch._inductor import codecache

    class Pending(getattr(codecache, "TritonFuture", codecache.CodeCacheFuture)):
        def __init__(self, future, build):
            self.future, self.build, self.built = future, build, None

        def result(self, *args, **kwargs):
            if self.build is not None:
                self.future.result()
                self.built = self.build()
                self.build = None
            return self.built

    return Pending


def patch_inductor_threaded_kernels():
    """Idempotent. False when this torch has no AsyncCompile to patch."""
    try:
        from torch._inductor import async_compile
        from torch._inductor.codecache import PyCodeCache
    except Exception:
        return False
    return hasattr(PyCodeCache, "write") and _patch_class(getattr(async_compile, "AsyncCompile", None))


def _patch_class(cls):
    triton, wait = getattr(cls, "triton", None), getattr(cls, "wait", None)
    if triton is None or wait is None:
        return False
    if getattr(triton, _FLAG, False):
        return True

    @functools.wraps(triton)
    def threaded_triton(self, kernel_name, source_code, *args, **kwargs):
        def build():
            return triton(self, kernel_name, source_code, *args, **kwargs)

        try:
            threads = _thread_count()
            device = kwargs.get("device_str", args[0] if args else "cuda")
            if threads <= 1 or not str(device).startswith("cuda"):
                return build()
            pending = _pending_class()
            submitted = self.__dict__.setdefault("_unsloth_kernels", {})
            future = submitted.get(source_code)
            if future is None:
                import torch
                from torch._inductor import async_compile

                # Inductor names Triton's ptxas and libdevice in the environment first; both are part of the cache key.
                for name in ("_set_triton_ptxas_path", "_set_triton_libdevice_path"):
                    getattr(async_compile, name, lambda: None)()
                index = torch.cuda.current_device() if torch.cuda.is_available() else None
                # The caller's context carries Inductor's per thread config (torch 2.12+).
                future = submitted[source_code] = _pool(threads).submit(
                    contextvars.copy_context().run, _fill_cache, kernel_name, source_code, index
                )
                _COUNT[0] += 1
        except Exception:
            return build()
        return pending(future, build)

    @functools.wraps(wait)
    def threaded_wait(self, scope):
        submitted = self.__dict__.pop("_unsloth_kernels", None)
        if submitted:
            try:
                for name, value in list(scope.items()):
                    if isinstance(value, _pending_class()):
                        scope[name] = value.result()
            finally:
                # After an error or Ctrl-C the queued kernels would still compile, and hold up the exit.
                for future in submitted.values():
                    future.cancel()
        return wait(self, scope)

    setattr(threaded_triton, _FLAG, True)
    cls.triton, cls.wait = threaded_triton, threaded_wait
    return True


try:
    patch_inductor_threaded_kernels()
except Exception as error:
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        from unsloth_zoo.log import logger

        logger.warning(f"Unsloth: Could not compile Triton kernels on threads: {error}")
