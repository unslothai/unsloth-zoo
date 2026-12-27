# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ctypes
import functools
import threading
import weakref

import mlx.core as mx


_PRESSURE_WARN, _PRESSURE_CRITICAL = 2, 4
_WIRED_FACTOR = 3  # measured up to 2.7 times a program's int8 weights
_FILE_SHARE = 10 / 27  # xnu's vm_page_filecache_min: below this share of pageable memory it compresses before it evicts files
_BANKS = weakref.WeakSet()
_BANK_LOCK = threading.Lock()


@functools.cache
def _libc():
    libc = ctypes.CDLL(None)
    libc.mach_host_self.restype = ctypes.c_uint32
    return libc


def _sysctl(name, default = 0):
    value, size = ctypes.c_uint64(), ctypes.c_size_t(8)
    if _libc().sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0)):
        return default
    return value.value


class _VMStatistics(ctypes.Structure):  # vm_statistics64
    _fields_ = ([(name, ctypes.c_uint32) for name in ("free", "active", "inactive", "wire")]
                + [("events", ctypes.c_uint64 * 9)] + [(name, ctypes.c_uint32) for name in ("purgeable", "speculative")]
                + [(name, ctypes.c_uint64) for name in ("decompressions", "compressions", "swapins", "swapouts")]
                + [(name, ctypes.c_uint32) for name in ("compressor", "throttled", "external", "internal")]
                + [("in_compressor", ctypes.c_uint64)])


def _vm_statistics():
    libc = _libc()
    stats, count = _VMStatistics(), ctypes.c_uint32(ctypes.sizeof(_VMStatistics) // 4)
    if libc.host_statistics64(libc.mach_host_self(), 4, ctypes.byref(stats), ctypes.byref(count)):   # HOST_VM_INFO64
        return None
    return stats, ctypes.c_size_t.in_dll(libc, "vm_kernel_page_size").value


def _squeezed_bytes():
    found = _vm_statistics()
    return 0 if found is None else found[0].compressions * found[1]


def _swapped_bytes():
    found = _vm_statistics()
    return 0 if found is None else found[0].swapouts * found[1]


def _pressure_level():
    return _sysctl(b"kern.memorystatus_vm_pressure_level", 1)


def _working_set():
    info = mx.device_info()
    if "memory_size" not in info:  # a CPU stream can change the default device across threads
        info = mx.device_info(mx.gpu)
    return 0.85 * info["memory_size"]


def _available():
    """Bytes macOS can hand out before it compresses; negative when it already would."""
    found = _vm_statistics()
    if found is None:
        return 0
    stats, page = found
    # Read directly: the statistics can be a second old.
    free, files, purgeable = map(_sysctl, (b"vm.page_free_count", b"vm.page_pageable_external_count", b"vm.page_purgeable_count"))
    # Metal buffers are wired only while the GPU serves; between replies they get compressed.
    metal = min(stats.wire * page, mx.get_active_memory() + mx.get_cache_memory())
    kept = _FILE_SHARE * ((free + files + stats.internal) * page + metal)
    with _BANK_LOCK:
        pending = sum(_WIRED_FACTOR * b.bytes for b in _BANKS if not hasattr(b, "program"))
    return int((free + files + purgeable) * page - kept) - pending


def _cache_room():
    with _BANK_LOCK:
        wired = sum(_WIRED_FACTOR * bank.bytes for bank in _BANKS)
    limit = min(_working_set(), mx.get_memory_limit())
    return limit - mx.get_active_memory() - mx.get_cache_memory() - wired
