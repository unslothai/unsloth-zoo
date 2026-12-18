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

"""Memory shared by Metal, Neural Engine programs and host caches."""

import ctypes
import functools
import threading
import weakref

import mlx.core as mx


_PRESSURE_WARN, _PRESSURE_CRITICAL = 2, 4
_WIRED_FACTOR = 3  # measured up to 2.7 times a program's int8 weights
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


def _pressure_level():
    return _sysctl(b"kern.memorystatus_vm_pressure_level", 1)


def _working_set():
    info = mx.device_info()
    if "memory_size" not in info:  # a CPU stream can change the default device across threads
        info = mx.device_info(mx.gpu)
    return 0.85 * info["memory_size"]


def _available():
    pages = sum(_sysctl(name) for name in (b"vm.page_free_count", b"vm.page_pageable_external_count",
                                            b"vm.page_purgeable_count"))
    with _BANK_LOCK:
        pending = sum(_WIRED_FACTOR * b.bytes for b in _BANKS if not hasattr(b, "program"))
    return pages * ctypes.c_size_t.in_dll(_libc(), "vm_kernel_page_size").value - pending


def _cache_room():
    if _pressure_level() >= _PRESSURE_WARN:
        return 0
    with _BANK_LOCK:
        wired = sum(_WIRED_FACTOR * bank.bytes for bank in _BANKS)
    limit = min(_working_set(), mx.get_memory_limit())
    return limit - mx.get_active_memory() - mx.get_cache_memory() - wired
