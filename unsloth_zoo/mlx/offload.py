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

"""Serves per-layer embedding tables and quantized MoE experts from checkpoint safetensors on disk; offload_ple replaces
tables before the load evaluates anything; disk rows can be cached without conversion; plan_offload prices
splits from safetensors headers first."""

import contextlib
import copy
import ctypes
import fcntl
import glob
import inspect
import json
import logging
import math
import mmap
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import types
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from time import monotonic, sleep

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import _memory
from ._memory import _available, _cache_room

logger = logging.getLogger(__name__)

__all__ = [
    "CheckpointTensors",
    "DiskEmbedding",
    "OffloadSwitchGLU",
    "SAFETY_MARGIN",
    "context_bytes",
    "offload_experts",
    "offload_footprint",
    "offload_inventory",
    "offload_ple",
    "offload_setting",
    "offloadable",
    "plan_offload",
    "read_ranges",
]

_DTYPES = {
    "BF16": (np.uint16, mx.bfloat16),
    "F16": (np.float16, mx.float16),
    "F32": (np.float32, mx.float32),
    "U32": (np.uint32, mx.uint32),
    "U8": (np.uint8, mx.uint8),
    "I32": (np.int32, mx.int32),
}
_TRANSPORT = {np.dtype(np.uint16): mx.uint16, np.dtype(np.float16): mx.float16, np.dtype(np.float32): mx.float32,
              np.dtype(np.uint32): mx.uint32, np.dtype(np.uint8): mx.uint8, np.dtype(np.int32): mx.int32}
# A forward that lists its fills here gets a lookup of at most this many rows staged instead of read at once, and
# lists in `held` the submissions it defers until they are read.
STAGED_FILLS = threading.local()
_STAGED_ROWS = 1024
_STAGING = threading.local()


def _staged_ids(x):
    ids = x.astype(mx.int64)
    ids = ids.reshape(-1)
    # Evaluate IDs during the forward build; read_staged fills row buffers before submitting their consumers.
    mx.async_eval(ids)
    return ids


# A GPU idling through every verify round's staged read makes Apple's power controller drop its clock after some
# seconds (M3 Max: 1372 to ~500 MHz), so one GPU thread spins until the read ends. A running kernel sees a CPU store
# only behind a system-scope fence, which Metal's public headers leave out.
_AWAKE_HEADER = """
#pragma METAL internals : enable
constexpr constant metal::thread_scope unsloth_system_scope = static_cast<metal::thread_scope>(3);
"""
_AWAKE_SOURCE = """
    volatile coherent(system) device const uint* released = (volatile coherent(system) device const uint*)(&flag[0]);
    uint loads = 0;
    for (; loads < LOADS; ++loads) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, unsloth_system_scope);
        if (released[0] != 0u) break;
    }
    out[0] = loads;
"""
_AWAKE_LOADS = 40000
_AWAKE_MISSES = 3
_AWAKE_SHORT = 0.005
_AWAKE_OFF = []
_AWAKE = threading.local()


def _awake_kernel():
    if not hasattr(_awake_kernel, "kernel"):
        _awake_kernel.kernel = mx.fast.metal_kernel(
            name = "unsloth_ple_awake", input_names = ["flag"], output_names = ["out"], source = _AWAKE_SOURCE,
            header = _AWAKE_HEADER)
    return _awake_kernel.kernel


def _awake():
    if _AWAKE_OFF or not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return None
    state = _AWAKE.__dict__
    ring = state.setdefault("ring", [])
    if len(ring) < 4:
        flag = mx.zeros((64,), dtype = mx.uint32)  # too small an input would bind as a constant
        mx.eval(flag)
        ring.insert(0, [flag, np.asarray(flag), None, 0.0])
    slot = ring.pop(0)
    ring.append(slot)
    try:
        if slot[2] is not None:
            # Waiting for the slot's last spin before resetting its flag, which that spin would read as unreleased.
            missed = int(np.asarray(slot[2])[0]) >= _AWAKE_LOADS and slot[3] < _AWAKE_SHORT
            state["misses"] = state.get("misses", 0) + 1 if missed else 0
            if state["misses"] >= _AWAKE_MISSES:
                raise RuntimeError("spins miss their release")
        slot[1][0], slot[3] = 0, _AWAKE_SHORT
        slot[2] = _awake_kernel()(inputs = [slot[0]], template = [("LOADS", _AWAKE_LOADS)], grid = (1, 1, 1),
                                  threadgroup = (1, 1, 1), output_shapes = [(1,)], output_dtypes = [mx.uint32])[0]
        mx.async_eval(slot[2])
    except (RuntimeError, ValueError) as error:
        _AWAKE_OFF.append(True)
        logger.warning("the GPU idles through staged PLE reads from now on: %s", error)
        return None
    return slot


def read_staged():
    """Fill staged rows, submit what it held; call before host reads, as rows may be unfilled."""
    fills = getattr(STAGED_FILLS, "fills", None)
    if not fills:
        return
    held, STAGED_FILLS.fills, STAGED_FILLS.held = getattr(STAGED_FILLS, "held", None), None, None
    start, spin = time.perf_counter(), None
    try:
        plain = getattr(STAGED_FILLS, "plain_step", True)
        early = None
        if held and not plain and len(fills) == 1:
            early = getattr(fills[0], "early", None)
        spin = None if plain else _awake()
        for fill in fills:
            fill()
    except BaseException:
        for fill in fills:
            fill.abandon()
        raise
    finally:
        if spin is not None:
            spin[1][0] = 1
            spin[3] = time.perf_counter() - start
    # Start PLE while the host encodes the held layers that consume it.
    if held:
        if early is not None:
            mx.async_eval(early)
        ready = []
        for fill in fills:
            output = getattr(fill, "ready", None)
            if output is not None:
                ready.append(output)
        if ready:
            mx.async_eval(*ready)
    for arrays in held or ():
        mx.async_eval(*arrays)

_READ_THREADS = 16
# Below this many reads a pool round trip costs more than it overlaps.
_SERIAL_READS = 8
_pool = None
_pool_lock = threading.Lock()


def _reader_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(_READ_THREADS, thread_name_prefix = "unsloth-offload-read")
        return _pool


def _receive_exactly(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return data


def _serve_rows(sock):
    size, = struct.unpack("I", _receive_exactly(sock, 4))
    tables = json.loads(_receive_exactly(sock, size))
    files = {fd: mmap.mmap(fd, 0, access = mmap.ACCESS_READ) for fd in {f for table in tables for f, _, _ in table}}
    span = struct.Struct("qi4x")
    advise = getattr(fcntl, "F_RDADVISE", 44)
    while batch := sock.recv(1):
        rows = list(struct.iter_unpack("qq", _receive_exactly(sock, batch[0] * 16)))
        ranges = [(fd, offset + width * row, width) for shard, row in rows for fd, offset, width in tables[shard]]
        for fd, offset, width in ranges:
            fcntl.fcntl(fd, advise, span.pack(offset, width))
        sock.sendall(b"".join(files[fd][offset:offset + width] for fd, offset, width in ranges))


def _row_reader_source():
    # The reader runs isolated, without site-packages, so it gets only these stdlib functions.
    return "\n".join((
        "import fcntl, json, mmap, socket, struct, sys",
        inspect.getsource(_receive_exactly),
        inspect.getsource(_serve_rows),
        "with socket.socket(fileno = int(sys.argv[1])) as channel:\n"
        "    try:\n"
        "        _serve_rows(channel)\n"
        "    except (EOFError, OSError):\n"
        "        pass  # The host retries on EOF.\n",
    ))


def _stop_row_reader(sock, process):
    sock.close()
    try:
        process.wait(timeout = 1)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


# A cold row costs its reader about 30 us of kernel time, which two processes overlap; a third gains nothing.
_ROW_READERS = 2


class _RowReader:
    """A single outstanding batch of mapped PLE rows, read in separate processes outside this one's GIL."""

    def __init__(self):
        self.lock = threading.Lock()
        self.socks, self.stops, self.counts = [], [], []
        self.disabled = False

    def _start(self, tables):
        fields = [[(field.fd if i else table.cached_fd, field.offset, field.row_bytes)
                   for i, field in enumerate(table.fields)] for table in tables]
        fds = {fd for table in fields for fd, _, _ in table}
        info = json.dumps(fields).encode()
        source = _row_reader_source()
        for _ in range(_ROW_READERS):
            parent, child = socket.socketpair()
            try:
                with child:
                    process = subprocess.Popen([sys.executable, "-I", "-S", "-c", source, str(child.fileno())],
                                               pass_fds = (*fds, child.fileno()), stdin = subprocess.DEVNULL)
            except BaseException:
                parent.close()
                raise
            self.stops.append(weakref.finalize(self, _stop_row_reader, parent, process))
            self.socks.append(parent)
            parent.settimeout(5)
            parent.sendall(struct.pack("I", len(info)) + info)

    def _release(self, complete):
        # A partial message would shift every subsequent reply, even after an interrupt.
        try:
            if not complete:
                self.disabled = True
                for sock in self.socks:   # every reader sees EOF before the first wait
                    sock.close()
                for stop in self.stops:
                    stop()
        finally:
            self.lock.release()

    def submit(self, tables, pairs):
        if self.disabled or not self.lock.acquire(blocking = False):
            return False
        sent = False
        try:
            if self.disabled:
                return False
            if not self.socks:
                self._start(tables)
            parts = np.array_split(pairs, len(self.socks))
            self.counts = [len(part) for part in parts]
            for sock, part in zip(self.socks, parts):
                sock.sendall(bytes([len(part)]) + part.tobytes())
            sent = True
            return True
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        finally:
            if not sent:
                self._release(False)

    def receive(self, row_bytes):
        data = None
        try:
            data = b"".join([_receive_exactly(sock, count * row_bytes) for sock, count in zip(self.socks, self.counts)])
            return data
        except (OSError, EOFError):
            return None
        finally:
            self._release(data is not None)


# F_NOCACHE descriptors, read in whole 4 KiB blocks: on macOS a cold block read skips the page cache's 16 KiB page
# fill, which halves a verify round's PLE row reads from an external NVMe disk.
_UNCACHED = set()
_BLOCK = 4096
_blocks = threading.local()


def _read_all(fd, view, offset):
    if fd in _UNCACHED and len(view):
        start = offset // _BLOCK * _BLOCK
        need = offset + len(view) - start
        size = -(-need // _BLOCK) * _BLOCK
        block = getattr(_blocks, "buffer", None)
        if block is None or len(block) < size:
            block = _blocks.buffer = mmap.mmap(-1, size)
        _pread_into(fd, memoryview(block)[:size], start, need)
        view[:] = block[offset - start:need]
        return
    _pread_into(fd, view, offset, len(view))


def _pread_into(fd, view, offset, need):
    done = 0
    while done < need:
        got = os.preadv(fd, [view[done:]], offset + done)
        if got <= 0:
            raise OSError(f"short read at byte {offset + done}")
        done += got


def read_ranges(jobs, alongside = ()):
    """Fill each (fd, offset, view) job on the pool past _SERIAL_READS; this thread runs ``alongside`` (jobs or a callable) meanwhile or after."""

    def run(part):
        for fd, offset, view in part:
            _read_all(fd, view, offset)

    beside = alongside if callable(alongside) else lambda: run(alongside)
    if len(jobs) <= _SERIAL_READS:
        run(jobs)
        beside()
        return
    parts = min(_READ_THREADS, len(jobs))
    pool = _reader_pool()
    futures = [pool.submit(run, jobs[i::parts]) for i in range(parts)]
    try:
        beside()
    finally:
        # Every worker is done with the views before a failure is raised: their caller may then reuse them.
        wait(futures)
    for future in futures:
        future.result()


class CheckpointTensors:
    """Where each tensor of a checkpoint directory lies, from the safetensors headers alone."""

    def __init__(self, model_dir):
        self.specs = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            path = os.path.realpath(path)
            with open(path, "rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                header = json.loads(stream.read(size))
            for name, spec in header.items():
                if name != "__metadata__":
                    self.specs[name] = (path, spec["dtype"], tuple(spec["shape"]), 8 + size + spec["data_offsets"][0])
        self._fds = {}
        self._maps = {}
        self._lock = threading.RLock()

    def map(self, path):
        with self._lock:
            if path not in self._maps:
                self._maps[path] = np.frombuffer(mmap.mmap(self.fd(path), 0, access = mmap.ACCESS_READ), dtype = np.uint8)
            return self._maps[path]

    def fd(self, path, uncached = False):
        with self._lock:
            if (path, uncached) not in self._fds:
                fd = os.open(path, os.O_RDONLY)
                if uncached:
                    try:
                        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                        fcntl.fcntl(fd, _F_RDAHEAD, 0)
                    except (AttributeError, OSError) as error:
                        os.close(fd)
                        raise OSError(f"cannot read {path} uncached") from error
                    _UNCACHED.add(fd)
                self._fds[(path, uncached)] = fd
            return self._fds[(path, uncached)]

    def close(self):
        with self._lock:
            fds, self._fds, self._maps = list(self._fds.values()), {}, {}
        _UNCACHED.difference_update(fds)
        for fd in fds:
            os.close(fd)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def offload_setting(value):
    """from_pretrained's offload: a callable kept as given, or a dict {'ple': knob, 'experts': knob} where each knob is
    None, 'auto' or a fraction in (0, 1]; one knob sets both, a missing key is off."""
    if callable(value):
        return value
    if isinstance(value, dict):
        if set(value) - {"ple", "experts"}:
            raise ValueError(f"Unsloth: offload takes the parts 'ple' and 'experts', got {sorted(value)}.")
        return {part: _knob(f"offload[{part!r}]", value.get(part)) for part in ("ple", "experts")}
    knob = _knob("offload", value)
    return {"ple": knob, "experts": knob}


def _knob(name, value):
    if value is None or value is False or value == 0 or value == "off":
        return None
    if value is True or value == "auto":
        return "auto"
    fraction = None
    if not isinstance(value, (bool, str)):
        try:
            fraction = float(value)
        except (TypeError, ValueError):
            pass
    if fraction is None or not 0 < fraction <= 1:
        raise ValueError(
            f"Unsloth: {name} must be 'off', 'auto' or the fraction to offload in (0, 1], got {value!r}."
        )
    return fraction


class _Field:
    """One checkpoint tensor read by its leading index (a table row or an expert), or one tensor per expert for experts the checkpoint stores apart."""

    __slots__ = ("name", "fd", "offset", "row_bytes", "transport", "dtype", "shape", "cast", "map", "base", "file", "apart", "parts")

    def __init__(self, store, name, tensor, cast, mapped = False):
        tensors = tensor if isinstance(tensor, list) else [tensor]
        path, dtype, shape, offset = store.specs[tensors[0]]
        self.transport, self.dtype = _DTYPES[dtype]
        self.name, self.fd, self.offset, self.cast = name, store.fd(path), offset, cast
        self.shape = tuple(shape[1:]) if tensor is tensors[0] else tuple(shape)
        self.row_bytes = int(np.prod(self.shape)) * np.dtype(self.transport).itemsize
        self.map = self.base = self.file = None
        if mapped:
            # A plain view of the file's one mapping: np.memmap's subclass hooks make each fancy-indexed gather cost a third more.
            self.file = store.map(path)
            self.map = self.file[offset:offset + shape[0] * self.row_bytes].reshape(shape[0], self.row_bytes)
            self.base = self.map.ctypes.data  # read per advised row; `ctypes.data` builds an object each time
        self.parts = 1  # tables the model splits each stored expert's columns into
        self.apart = None
        if tensor is not tensors[0]:
            self.apart = [(store.fd(store.specs[t][0]), store.specs[t][3]) for t in tensors]

    def location(self, index):
        """``(fd, offset)`` of row or expert ``index``."""
        if self.apart is not None:
            return self.apart[index]
        return self.fd, self.offset + index * self.row_bytes

    def to_mx(self, buffer):
        return self._typed(mx.array(buffer.view(self.transport).reshape(-1, *self.shape)))

    def split(self, rows):
        """Rows of whole experts (numpy or MLX) as ``[parts, experts, ...]``, mlx-vlm's partitioned layout."""
        return rows.reshape(rows.shape[0], self.shape[0], self.parts, -1).transpose(2, 0, 1, 3)

    def staged(self, rows):
        """What ``to_mx`` makes of the bytes ``rows`` (one uint8 row per table row) will hold, read lazily."""
        return self._typed(rows.view(_TRANSPORT[np.dtype(self.transport)]).reshape(-1, *self.shape))

    def _typed(self, array):
        if array.dtype != self.dtype:
            array = array.view(self.dtype)  # bf16 travels as uint16
        return array if self.cast is None else array.astype(self.cast)


_mincore = None


def _in_core(mapped, row, row_bytes):
    global _mincore
    if _mincore is None:
        try:
            libc = ctypes.CDLL(None, use_errno = True)
            libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            _mincore = libc.mincore
        except (OSError, AttributeError):
            _mincore = False
    if not _mincore:
        return True
    start = mapped.ctypes.data + row * row_bytes
    first = start // mmap.PAGESIZE * mmap.PAGESIZE
    pages = (ctypes.c_uint8 * ((start + row_bytes - 1 - first) // mmap.PAGESIZE + 1))()
    if _mincore(first, len(pages) * mmap.PAGESIZE, pages) != 0:
        return True
    return all(page & 1 for page in pages)


_madvise = None
_ADVISED_READS = 32
_MAPPED_READS = 128
_F_RDADVISE = getattr(fcntl, "F_RDADVISE", 44)  # Darwin sys/fcntl.h
_F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45)  # CPython exposes the Darwin constant from 3.13.
_RADVISORY = struct.Struct("qi4x")
_MS_INVALIDATE = 2  # Darwin sys/mman.h
_CALIBRATION_ROWS, _CALIBRATION_WARM, _CALIBRATION_REPEATS, _CALIBRATION_GAP, _CALIBRATION_MARGIN = (64, 112), 16, 3, 0.01, 0.85


def _advise(base, row, row_bytes):
    global _madvise
    if _madvise is None:
        try:
            libc = ctypes.CDLL(None, use_errno = True)
            libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            _madvise = libc.madvise
        except (OSError, AttributeError):
            _madvise = False
    if not _madvise:
        return False
    start = base + row * row_bytes
    first = start - start % mmap.PAGESIZE
    return _madvise(first, start + row_bytes - first, mmap.MADV_WILLNEED) == 0


def _advise_rows(tables, found, here, planes = False):
    # One resident scale page does not imply the other scales and biases survived eviction.
    if planes:
        try:
            for _, index, row in found:
                table = tables[index]
                for i, field in enumerate(table.fields):
                    span = _RADVISORY.pack(field.offset + row * field.row_bytes, field.row_bytes)
                    fcntl.fcntl(field.fd if i else table.cached_fd, _F_RDADVISE, span)
            return True
        except OSError:
            pass
    return all(_advise(field.base, row, field.row_bytes)
               for _, index, row in found for field in tables[index].fields[:1 if here else None])


def _prefers_advised(tables):
    try:
        msync = ctypes.CDLL(None).msync
        msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    except (OSError, AttributeError):
        return False
    rng, disk = np.random.default_rng(), [table for table in tables if table.rows > table.resident]
    need, picks, pages = 2 * (_CALIBRATION_REPEATS * sum(_CALIBRATION_ROWS) + _CALIBRATION_WARM), [], set()
    for _ in range(4 * need if disk else 0):
        table = disk[int(rng.integers(len(disk)))]
        field, row = table.fields[0], int(rng.integers(table.resident, table.rows))
        start = field.base + row * field.row_bytes
        page, at = divmod(start, mmap.PAGESIZE)
        if page in pages or at + field.row_bytes > mmap.PAGESIZE:  # a row across two pages could share one with another sample
            continue
        if _in_core(field.map, row, field.row_bytes):
            msync(page * mmap.PAGESIZE, mmap.PAGESIZE, _MS_INVALIDATE)  # evicts the page; unwritten data is flushed first
            if _in_core(field.map, row, field.row_bytes):
                continue
        pages.add(page)
        picks.append((field, row))
        if len(picks) == need:
            break
    if len(picks) < need:
        return False
    picks, times = iter(picks), {}
    buffer = np.empty((max(_CALIBRATION_ROWS), tables[0].fields[0].row_bytes), dtype = np.uint8)

    def read(advised, count):
        rows = [next(picks) for _ in range(count)]
        if not advised:
            read_ranges([(field.fd, field.offset + row * field.row_bytes, memoryview(buffer[position]))
                         for position, (field, row) in enumerate(rows)])
            return True
        if not all(_advise(field.base, row, field.row_bytes) for field, row in rows):
            return False
        for position, (field, row) in enumerate(rows):
            buffer[position] = field.map[row]
        return True

    try:
        if not (read(True, _CALIBRATION_WARM) and read(False, _CALIBRATION_WARM)):
            return False
        for repeat in range(_CALIBRATION_REPEATS):
            for count in _CALIBRATION_ROWS:
                for advised in (repeat % 2 == 0, repeat % 2 == 1):
                    # Spin, not sleep: idling slows the machine and hides the difference a decode step sees.
                    gap = time.perf_counter() + _CALIBRATION_GAP
                    while (start := time.perf_counter()) < gap:
                        pass
                    if not read(advised, count):
                        return False
                    times.setdefault((advised, count), []).append(time.perf_counter() - start)
    except OSError:  # a row that fails to read fails its lookup later, not the load
        return False
    return all(np.median(times[True, count]) <= _CALIBRATION_MARGIN * np.median(times[False, count])
               for count in _CALIBRATION_ROWS)


class _RowTable:
    """A [rows, ...] tensor and its quantization siblings, read by row: the first `resident` rows are held in memory, the rest with pread."""

    def __init__(self, store, names, resident, casts):
        self.store = store  # owns the file descriptors
        self.fields = []
        rows = None
        for field, name in names.items():
            shape = store.specs[name][2]
            if rows is not None and shape[0] != rows:
                raise ValueError(f"{name} has {shape[0]} rows, its table {rows}")
            rows = shape[0]
            self.fields.append(_Field(store, field, name, casts.get(field), mapped = True))
        self.rows = rows
        self._first_path = store.specs[names[self.fields[0].name]][0]
        self.seen = np.zeros((rows + 7) // 8, dtype = np.uint8)
        self.resident = min(int(resident), rows)
        self.held = []
        if self.resident:
            from .generate import shared_wired_limit

            # Copied from the map, a field at a time: a staging buffer would hold the prefix twice.
            with shared_wired_limit(), hold_ram_fills():
                for field in self.fields:
                    self.held.append(field.to_mx(field.map[:self.resident]))
                    mx.eval(self.held[-1])

    def uncache(self):
        """Read the first field (a quantized table's codes) uncached; scales and biases stay in the page cache."""
        self.cached_fd = self.fields[0].fd
        self.fields[0].fd = self.store.fd(self._first_path, uncached = True)

    def buffers(self, count):
        return [np.empty((count, field.row_bytes), dtype = np.uint8) for field in self.fields]

    def bytes(self, rows):
        return rows * sum(field.row_bytes for field in self.fields)


def _by_shard(shard):
    """``(shard, positions)`` per run of equal values in the non-decreasing ``shard``."""
    starts = np.concatenate([[0], np.flatnonzero(np.diff(shard)) + 1, [shard.size]])
    for start, end in zip(starts[:-1].tolist(), starts[1:].tolist()):
        if start < end:
            yield int(shard[start]), np.arange(start, end)


_ROW_CACHE_BYTES = 144 << 20
_SMALL_ADVICE_ROWS = 16


class _SmallFieldAdvice:
    _PERIOD = 64
    _SAMPLES = 8

    def __init__(self):
        self.preferred = False
        self.step = 0
        self.samples = ([], [])

    def choose(self):
        period, position = divmod(self.step, self._PERIOD)
        self.step += 1
        if position == 0:
            self.samples = ([], [])
        if position < 2 * self._SAMPLES:
            return position % 4 in (1, 2), period
        return self.preferred, None

    def observe(self, period, planes, elapsed):
        if period != (self.step - 1) // self._PERIOD:
            return
        self.samples[planes].append(elapsed)
        mapping, fields = self.samples
        if len(mapping) == len(fields) == self._SAMPLES:
            self.preferred = bool(np.median(fields) < 0.97 * np.median(mapping))


class _RowCache:
    def __init__(self, row_bytes):
        self.bits = min(21, max(1, (_ROW_CACHE_BYTES // row_bytes).bit_length() - 1))
        self.rows = np.zeros((1 << self.bits, row_bytes), dtype = np.uint8)
        self.ids = np.full(1 << self.bits, -1, dtype = np.int64)
        self.lock = threading.Lock()
        self.small_advice = _SmallFieldAdvice()


_RAM_CHUNK = 512 << 20
_RAM_HYSTERESIS = 256 << 20
_RAM_IDLE = 0.25
_RAM_BACKOFF = 30
_SQUEEZE = 64 << 20  # bytes compressed within a second that take the cache back
_ram_caches = weakref.WeakSet()
_ram_lock = threading.Lock()
_ram_worker = None
_ram_holds = 0


@contextlib.contextmanager
def hold_ram_fills():
    """Keep the RAM row cache from growing while a model loads or warms up."""
    global _ram_holds
    with _ram_lock:
        _ram_holds += 1
    try:
        yield
    finally:
        with _ram_lock:
            _ram_holds -= 1


class _RamCache:
    def __init__(self, tables):
        self.tables = tables
        self.width = tables[0].bytes(1)
        self.step = _RAM_CHUNK // self.width
        self.ends = np.cumsum([t.rows - t.resident for t in tables])
        self.offsets = self.ends - [t.rows for t in tables]
        self.total = int(self.ends[-1])
        self.chunks = ()
        self.copying = threading.Lock()
        self.readers = set()
        self.last = None
        self.retry = self.watermark = 0
        self.pressured = False

    def gather(self, shard, local, views):
        global _ram_worker
        if self.last is None:
            with _ram_lock:
                _ram_caches.add(self)
                if _ram_worker is None:
                    try:
                        worker = threading.Thread(target = _maintain_ram, name = "unsloth-ple-cache", daemon = True)
                        worker.start()
                    except (RuntimeError, MemoryError):
                        return None
                    _ram_worker = worker
        self.last = monotonic()
        if not self.chunks or not self.copying.acquire(blocking = False):
            return None
        try:
            return self._copy(shard, local, views)
        finally:
            self.copying.release()

    def finished(self, ticket):
        if self.last is not None:
            self.last = monotonic()
        self.readers.remove(ticket)

    def _copy(self, shard, local, views):
        chunks = self.chunks
        ids = self.offsets[shard] + local
        groups, rows = np.divmod(ids, self.step)
        for index, fields in enumerate(chunks):
            at = np.flatnonzero(groups == index)
            if at.size:
                take = rows[at]
                for view, field in zip(views, fields):
                    view[at] = field[take]
        return groups < len(chunks)

    @property
    def size(self):
        return min(len(self.chunks) * self.step, self.total) * self.width

    def next_chunk(self, used):
        last = self.last
        if last is None or _ram_holds or self.readers or monotonic() < max(self.retry, last + _RAM_IDLE):
            return None
        start = len(self.chunks) * self.step
        count = min(self.step, self.total - start)
        if count <= 0 or count * self.width + _RAM_HYSTERESIS > _ram_room(used, floor = self.watermark):
            return None
        return _RamFill(self, start, count, used, last)


class _RamFill(threading.Thread):
    def __init__(self, cache, start, count, used, last):
        super().__init__(name = "unsloth-ple-fill", daemon = True)
        self.owner = weakref.ref(cache)
        self.start_row, self.count, self.used = start, count, used
        self.last, self.fields = last, None
        self.nbytes = count * cache.width

    def run(self):
        try:
            self.fields = self._read()
        except (MemoryError, OSError):
            logger.warning("Could not warm disk PLE rows", exc_info = True)
            if (cache := self.owner()) is not None:
                cache.retry = monotonic() + _RAM_BACKOFF

    def _read(self):
        cache = self.owner()
        if cache is None or self.last != cache.last:
            return
        start, count, width = self.start_row, self.count, cache.width
        # malloc can retain gigabytes of discarded rows. Unmap each chunk on its last reader.
        data = mmap.mmap(-1, self.nbytes, flags = mmap.MAP_PRIVATE)
        fields, offset = [], 0
        for field in cache.tables[0].fields:
            fields.append(np.ndarray((count, field.row_bytes), np.uint8, buffer = data, offset = offset))
            offset += count * field.row_bytes
        done = 0
        while done < count:
            index = int(np.searchsorted(cache.ends, start + done, side = "right"))
            row = start + done - int(cache.offsets[index])
            table = cache.tables[index]
            n = min(table.rows - row, count - done, (32 << 20) // width)
            source, store = table.fields, table.store  # keep descriptors open without retaining resident prefixes
            del cache, table
            for field, buffer in zip(source, fields):
                view = memoryview(buffer[done:done + n]).cast("B")
                _pread_into(field.fd, view, field.offset + row * field.row_bytes, len(view))
            done += n
            cache = self.owner()
            if cache is None or cache.last != self.last or monotonic() < cache.retry or _ram_room(self.used + done * width, (cache,), cache.watermark) < 0:
                return
        return fields

    def publish(self, used):
        cache = self.owner()
        # A fill starts only once `retry` has passed, so a later one means the rows were given back meanwhile.
        if (self.fields is not None and cache is not None and self.last == cache.last and monotonic() >= cache.retry
                and cache.size == self.start_row * cache.width and _ram_room(used + self.nbytes, (cache,), cache.watermark) >= 0):
            cache.chunks += (self.fields,)
            if self.start_row + self.count == cache.total:
                logger.info("PLE RAM cache holds all %d disk rows (%d MiB)", cache.total, cache.size >> 20)
            return self.nbytes
        return 0


def _ram_room(used, caches = (), floor = 0):
    try:
        available = _available()
        if _memory._pressure_level() >= _memory._PRESSURE_WARN:
            # Releasing our mappings can clear the warning without reducing competing demand.
            for cache in caches:
                cache.watermark = max(cache.watermark, available + (1 << 30))
                cache.pressured = True
            return -used
        for cache in caches:
            cache.pressured = False
        return min(_cache_room() - used - _TRANSIENT_RESERVE, available - max(floor, _TRANSIENT_RESERVE))
    except (RuntimeError, AttributeError, KeyError, OSError):
        return -used


def _balance_ram(caches, pending = None, *, reserving = False):
    # Leave room for the fixed row cache and bitmaps as well as prefill transients.
    used = sum(cache.size + (256 << 20) for cache in caches)
    if reserving:
        used += _RAM_CHUNK  # a fill may still be writing its mapping
    if pending is not None:
        if pending.is_alive():
            used += pending.nbytes
        else:
            used += pending.publish(used)
            pending = None
    room = _ram_room(used, caches if pending or any(c.chunks or c.pressured for c in caches) else ())
    if room < 0:
        for cache in reversed(caches):
            if not cache.copying.acquire(blocking = reserving):
                continue
            before = cache.size
            try:
                while cache.chunks and room < 0:
                    size = cache.size
                    cache.chunks = cache.chunks[:-1]
                    room += size - cache.size
            finally:
                cache.copying.release()
            if before != cache.size:
                logger.info("PLE RAM cache reduced from %d to %d MiB", before >> 20, cache.size >> 20)
        return pending
    if pending is not None or reserving:
        return pending
    for cache in caches:
        try:
            if (fill := cache.next_chunk(used)) is not None:
                fill.start()
                return fill
        except (RuntimeError, MemoryError):
            cache.retry = monotonic() + _RAM_BACKOFF


def _yield_ram(caches, filling):
    """Give every row back once macOS compresses, long before it reports pressure."""
    floor = _available() + (1 << 30)
    for cache in caches:
        cache.retry = monotonic() + _RAM_BACKOFF
        if cache.chunks or filling:
            cache.watermark = max(cache.watermark, floor)
            with cache.copying:
                cache.chunks = ()


def _reserve_ane_memory():
    with _ram_lock:
        if _ram_caches:
            _balance_ram(list(_ram_caches), reserving = True)


def _maintain_ram():
    global _ram_worker
    pending = None
    since, before = monotonic(), _memory._squeezed_bytes()
    while True:
        now = _memory._squeezed_bytes()
        squeezed = now - before >= _SQUEEZE
        if squeezed or monotonic() - since >= 1:
            since, before = monotonic(), now
        with _ram_lock:
            caches = list(_ram_caches)
            if not caches and (pending is None or not pending.is_alive()):
                _ram_worker = None
                return
            if squeezed:
                _yield_ram(caches, pending is not None)
            pending = _balance_ram(caches, pending)
        del caches
        if pending is None:
            sleep(0.1)
        else:
            pending.join(0.1)


def _plane_files(tables):
    planes = []
    for position in range(1, len(tables[0].fields)):
        files = {}
        for index, table in enumerate(tables):
            field = table.fields[position]
            if id(field.file) not in files:
                files[id(field.file)] = (field.file, np.full(len(tables), -1, dtype = np.int64))
            files[id(field.file)][1][index] = field.offset
        planes.append(list(files.values()))
    return planes


class DiskEmbedding(nn.Module):
    """Stand-in for nn.Embedding, nn.QuantizedEmbedding or sharded; same dequantize, bit-exact."""

    def __init__(self, tables, quantization, dims, normalize_zero):
        super().__init__()
        offsets = np.cumsum([0] + [table.rows for table in tables]).astype(np.int64)
        # Plain attributes: containers or arrays here would register as children or parameters.
        object.__setattr__(self, "_tables", tuple(tables))
        object.__setattr__(self, "_offsets", offsets)
        object.__setattr__(self, "quantization", quantization)
        cache, widths = None, {tuple(field.row_bytes for field in table.fields) for table in tables}
        if sys.platform == "darwin" and len(widths) == 1 and sum(next(iter(widths))) <= _BLOCK:
            fds = [table.fields[0].fd for table in tables]
            try:
                for table in tables:
                    table.uncache()
                cache = _RowCache(sum(next(iter(widths))))
            except OSError:
                for table, fd in zip(tables, fds):
                    table.fields[0].fd = fd
        object.__setattr__(self, "_cache", cache)
        ram = _RamCache(tuple(tables)) if cache is not None else None
        object.__setattr__(self, "_ram", ram)
        object.__setattr__(self, "_advised_decode", False)
        object.__setattr__(self, "_tree_reader", None)
        object.__setattr__(self, "_stageable", len(widths) == 1 and all(
            not table.resident and all(field.apart is None for field in table.fields) for table in tables))
        object.__setattr__(self, "_planes", None)
        object.__setattr__(self, "_plane_start", 0)
        object.__setattr__(self, "_plane_files", None if cache is None else _plane_files(tables))
        self.dims = dims
        self.normalize_zero = normalize_zero

    def __call__(self, x):
        fills = getattr(STAGED_FILLS, "fills", None)
        if fills is not None and (staged := self._staged(x)) is not None:
            fills.append(staged[1])
            return staged[0]
        ids = np.asarray(x.astype(mx.int64)).reshape(-1)
        if ids.size and (ids.min() < 0 or ids.max() >= self._offsets[-1]):
            raise IndexError("embedding index is outside the table")
        unique, inverse = np.unique(ids, return_inverse = True)
        values = self._lookup(unique)
        if unique.size != ids.size or not np.array_equal(unique, ids):
            values = values[mx.array(inverse.reshape(-1).astype(np.int32))]
        return self._shaped(values, x)

    def _shaped(self, values, x):
        if self.normalize_zero:
            # The stock sharded embedding scatter-adds rows into zeros, turning -0.0 into +0.0; adding zeros reproduces that bit for bit.
            values = mx.zeros(values.shape, dtype = values.dtype) + values
        return values.reshape(*x.shape, self.dims)

    def _can_stage(self, count):
        return count <= _STAGED_ROWS and self._stageable

    def _staged(self, x, *, submitted = None):
        """(lookup, fill): fill runs first; None when x is too big or a table is resident."""
        if not self._can_stage(x.size):
            return None
        fields, offsets = self._tables[0].fields, self._offsets
        # A thread's own slots: their last reader is a graph on that thread's stream.
        slots = _STAGING.__dict__.setdefault("slots", {})
        key = (id(self), x.size, tuple(field.row_bytes for field in fields))
        slot = slots.get(key)
        if slot is not None and slot[3]:
            return None  # its rows await the fill of a lookup built earlier
        if slot is None:
            slot = slots[key] = [[mx.zeros((x.size, field.row_bytes), dtype = mx.uint8) for field in fields], None, None, False]
        slot[3] = True
        try:
            if slot[1] is None:
                mx.eval(slot[0])
                slot[1] = [np.asarray(array) for array in slot[0]]
            if slot[2] is not None:
                mx.eval(slot[2])  # the graph that read these rows last has run before they change
            # Dequantizing writes its own buffer; a bare table's lookup would alias the rows the next fill overwrites.
            rows = slot[0] if self.quantization is not None else [array + 0 for array in slot[0]]
            slot[2] = values = self._dequantized([field.staged(array) for field, array in zip(fields, rows)])
            # A sized tree has already submitted all offered ids. Slice on the host to avoid waiting behind layer zero.
            staged_ids = _staged_ids(x) if submitted is None else np.asarray(submitted).reshape(-1)[:x.size]
            decode = bool(getattr(STAGED_FILLS, "decode", False))
        except BaseException:
            slot[3] = False
            raise

        def read(reader = None):
            ids = np.asarray(staged_ids)
            if ids.size and (ids.min() < 0 or ids.max() >= offsets[-1]):
                raise IndexError("embedding index is outside the table")
            shard = np.searchsorted(offsets, ids, side = "right") - 1
            if reader is not None:
                return self._read_uncached(shard, ids - offsets[shard], slot[1], decode, reader)
            self._read(shard, ids - offsets[shard], slot[1], decode)

        reader = self._tree_reader if decode and submitted is not None and _SERIAL_READS < x.size <= _MAPPED_READS else None
        try:
            lookup = self._shaped(values, x)
            pending = read(reader) if reader is not None and not reader.disabled else None
        except BaseException:
            slot[3] = False
            raise

        def release(abandon):
            nonlocal pending
            try:
                if pending is not None:
                    collect, pending = pending, None
                    collect(abandon)
                elif not abandon:
                    read()
            finally:
                slot[3] = False

        def fill():
            release(False)

        fill.abandon = lambda: release(True)
        if self.quantization is not None:
            fill.lookup = lookup
        return lookup, fill

    def _read(self, shard, local, views, decode = False):
        """Read row ``local[i]`` of table ``shard[i]`` into ``views[f][i]``; with a row cache, misses are advised or pooled, else rows read before run on this thread."""
        if self._cache is not None:
            return self._read_uncached(shard, local, views, decode)
        new, seen, fresh, sample = [], [], [], None
        for position, (index, row) in enumerate(zip(shard.tolist(), local.tolist())):
            table = self._tables[index]
            if table.seen[row >> 3] >> (row & 7) & 1:
                jobs, sample = seen, sample or (table.fields[0], row)
            else:
                jobs = new
                fresh.append((table, row))
            for field, view in zip(table.fields, views):
                jobs.append((field.fd, field.offset + row * field.row_bytes, memoryview(view[position])))
        if sample is not None and not _in_core(sample[0].map, sample[1], sample[0].row_bytes):
            new, seen = new + seen, []
        read_ranges(new, seen)
        for table, row in fresh:
            table.seen[row >> 3] |= 1 << (row & 7)

    def _read_uncached(self, shard, local, views, decode = False, reader = None):
        ram = self._ram
        if ram is None:
            return self._read_rows(shard, local, views, decode, reader)
        ticket = object()
        ram.readers.add(ticket)
        collect = None
        try:
            collect = self._read_rows(shard, local, views, decode, reader)
        finally:
            if collect is None:
                ram.finished(ticket)
        if collect is not None:
            def finish(abandon):
                try:
                    collect(abandon)
                finally:
                    ram.finished(ticket)
            return finish

    def _read_rows(self, shard, local, views, decode, reader):
        cached = self._ram.gather(shard, local, views) if self._ram is not None else None
        if cached is not None and cached.all():
            return None if reader is None else lambda abandon: None
        cache, ids = self._cache, self._offsets[shard] + local
        slots = ((ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - cache.bits)).astype(np.int64)
        ends = np.cumsum([field.row_bytes for field in self._tables[0].fields]).tolist()
        with cache.lock:
            hit = cache.ids[slots] == ids
            if hit.any():
                at, rows = np.flatnonzero(hit), cache.rows[slots[hit]]
                for view, start, end in zip(views, [0] + ends, ends):
                    view[at] = rows[:, start:end]
        if cached is not None:
            hit |= cached
        miss = np.flatnonzero(~hit)
        shards, rows = shard[miss], local[miss]
        if reader is not None:
            if miss.size <= _SERIAL_READS or not reader.submit(
                self._tables, np.column_stack((shards, rows)).astype(np.int64, copy = False)
            ):
                return None  # leave ordinary reads for the fill

            def collect(abandon):
                data = reader.receive(ends[-1])
                if abandon:
                    return
                if data is None:
                    return self._read_uncached(shard, local, views, decode)
                batch = np.frombuffer(data, np.uint8).reshape(len(miss), ends[-1])
                for view, start, end in zip(views, [0] + ends, ends):
                    view[miss] = batch[:, start:end]
                with cache.lock:
                    cache.rows[slots[miss]] = batch
                    cache.ids[slots[miss]] = ids[miss]
            return collect
        planes = decode and self._advised_decode and len(miss) > _SERIAL_READS
        trial = None
        with cache.lock:
            warming = self._planes
            plane_start = self._plane_start
            if miss.size and warming is None:
                object.__setattr__(self, "_planes", _warm_planes(self._tables))
            if decode and not self._advised_decode and _SERIAL_READS < miss.size <= min(_SMALL_ADVICE_ROWS, _ADVISED_READS):
                planes, trial = cache.small_advice.choose()
        first = self._tables[int(shards[0])].fields if miss.size else ()
        # Warm planes are gathered here while the pool reads the codes: one pool job a row, not three.
        settled = warming if warming is not None and not warming.is_alive() else None
        here = (len(first) > 1 and settled is not None and settled.complete
                and (not plane_start or shards.min() >= plane_start)
                and _in_core(first[1].map, int(rows[0]), first[1].row_bytes))
        found = list(zip(miss.tolist(), shards.tolist(), rows.tolist()))
        limit = _MAPPED_READS if decode and self._advised_decode else _ADVISED_READS
        start = time.perf_counter() if trial is not None else None
        if (not here and len(first) > 1 and len(found) > _STAGED_ROWS
                and self._read_bulk(shards, rows, miss, views, settled)):
            found = ()
        elif 0 < len(found) <= limit and _advise_rows(self._tables, found, here, planes):
            for position, index, row in found:
                for field, view in zip(self._tables[index].fields, views):
                    view[position] = field.map[row]
            found, here = (), False
        jobs = []
        for position, index, row in found:
            table = self._tables[index]
            for field, view in zip(table.fields[:1] if here else table.fields, views):
                jobs.append((field.fd, field.offset + row * field.row_bytes, memoryview(view[position])))

        def gather():
            for view, files in zip(views[1:], self._plane_files):
                span = np.arange(view.shape[1])
                for flat, offsets in files:
                    starts = offsets[shards]
                    at = np.flatnonzero(starts >= 0)
                    view[miss[at]] = flat[(starts[at] + rows[at] * view.shape[1])[:, None] + span]

        read_ranges(jobs, gather if here else ())
        if miss.size:
            elapsed = time.perf_counter() - start if start is not None else None
            with cache.lock:
                if elapsed is not None:
                    cache.small_advice.observe(trial, planes, elapsed)
                cache.rows[slots[miss]] = np.concatenate([view[miss] for view in views], axis = 1)
                cache.ids[slots[miss]] = ids[miss]

    def _rewarm(self, start, settled):
        with self._cache.lock:
            if self._planes is settled or start < self._plane_start:
                object.__setattr__(self, "_planes", _warm_planes(self._tables[start:]))
                object.__setattr__(self, "_plane_start", start)
            return self._planes

    def _read_bulk(self, shards, rows, miss, views, settled):
        # The sharded pipeline advises only requested ranges. Price a whole-plane scan separately.
        fields = self._tables[0].fields[1:]
        start = int(shards.min())
        tables = self._tables[start:]
        size = sum(t.rows - t.resident for t in tables) * sum(f.row_bytes for f in fields)
        scan = size <= 2 * miss.size * len(fields) * mmap.PAGESIZE
        spans = list(_by_shard(shards))
        if len(spans) > _READ_THREADS:
            gathered = self._pipeline_rows(spans, rows, miss, views)
            if gathered and scan:
                self._rewarm(start, settled)
            return gathered
        if not scan:
            return False
        warmer = self._rewarm(start, settled)
        try:
            for index, row in zip(shards.tolist(), rows.tolist()):
                table = self._tables[index]
                codes = table.fields[0]
                span = _RADVISORY.pack(codes.offset + row * codes.row_bytes, codes.row_bytes)
                fcntl.fcntl(table.cached_fd, _F_RDADVISE, span)
        except OSError:
            return False
        warmer.join()
        if not warmer.complete:
            return False
        for index, at in spans:
            for field, view in zip(self._tables[index].fields, views):
                view[miss[at]] = field.map[rows[at]]
        return True

    def _pipeline_rows(self, spans, rows, miss, views):
        # Advise small nearby plane ranges together. Gather earlier shards while the SSD reads the next ones.
        def gather(index, at):
            for field, view in zip(self._tables[index].fields, views):
                view[miss[at]] = field.map[rows[at]]

        pool = _reader_pool()
        reads = []
        try:
            for pos, (index, at) in enumerate(spans):
                table = self._tables[index]
                local = rows[at]
                for i, field in enumerate(table.fields):
                    offsets = field.offset + field.row_bytes * local
                    last = offsets + field.row_bytes - 1
                    page_gap = 4 if i else 1
                    gaps = np.flatnonzero(offsets[1:] // mmap.PAGESIZE - last[:-1] // mmap.PAGESIZE > page_gap)
                    starts = [int(offsets[0])] + offsets[gaps + 1].tolist()
                    stops = last[gaps].tolist() + [int(last[-1])]
                    fd = field.fd if i else table.cached_fd
                    for start, end in zip(starts, stops):
                        fcntl.fcntl(fd, _F_RDADVISE, _RADVISORY.pack(start, end - start + 1))
                if pos >= _READ_THREADS:
                    reads.append(pool.submit(gather, *spans[pos - _READ_THREADS]))
            for index, at in spans[-_READ_THREADS:]:
                gather(index, at)
        except (OSError, struct.error):
            return False
        finally:
            wait(reads)
        for task in reads:
            task.result()
        return True

    def prefetch(self, ids):
        if self._cache is None:
            return
        ids = np.unique(np.asarray(ids, dtype = np.int64).reshape(-1))
        ids = ids[(ids >= 0) & (ids < self._offsets[-1])]
        shard = np.searchsorted(self._offsets, ids, side = "right") - 1
        local = ids - self._offsets[shard]
        on_disk = local >= np.asarray([table.resident for table in self._tables], dtype = np.int64)[shard]
        if on_disk.any():
            self._read_uncached(shard[on_disk], local[on_disk], self._tables[0].buffers(int(on_disk.sum())))

    def prepare(self, ids):
        """`prefetch` ``ids``; with every table on disk, also return their rows for `prepared`."""
        ids = np.array(ids, dtype = np.int64).reshape(-1)
        if (self._cache is None or not ids.size or ids.min() < 0 or ids.max() >= self._offsets[-1]
                or any(table.resident for table in self._tables)):
            self.prefetch(ids)
            return None
        unique, inverse = np.unique(ids, return_inverse = True)
        shard = np.searchsorted(self._offsets, unique, side = "right") - 1
        buffers = self._tables[0].buffers(unique.size)
        self._read(shard, unique - self._offsets[shard], buffers)
        return ids, unique, inverse, buffers

    def prepared(self, held, ids):
        """Look up a matching prefix of the prepared rows. Prefill can leave the last token for sampling."""
        flat = ids.reshape(-1)
        if held is None or not np.array_equal(held[0][:ids.size], flat):
            return None
        _, unique, inverse, buffers = held
        values = self._dequantized([field.to_mx(buffer) for field, buffer in zip(self._tables[0].fields, buffers)])
        if not np.array_equal(unique, flat):
            values = values[mx.array(inverse.reshape(-1)[:ids.size].astype(np.int32))]
        return self._shaped(values, ids)

    def _lookup(self, unique):
        tables, offsets = self._tables, self._offsets
        shard = np.searchsorted(offsets, unique, side = "right") - 1
        local = unique - offsets[shard]
        resident = np.asarray([table.resident for table in tables], dtype = np.int64)[shard]
        on_disk = np.flatnonzero(local >= resident)
        pieces = []  # (positions in ``unique``, one array per field)
        if on_disk.size or not unique.size:  # an empty lookup still yields the right dtype
            buffers = tables[0].buffers(on_disk.size)
            self._read(shard[on_disk], local[on_disk], buffers)
            pieces.append((on_disk, [field.to_mx(buffer) for field, buffer in zip(tables[0].fields, buffers)]))
        held = np.flatnonzero(local < resident)
        for index, chosen in _by_shard(shard[held]):
            rows = mx.array(local[held[chosen]].astype(np.int32))
            pieces.append((held[chosen], [column[rows] for column in tables[index].held]))
        positions = np.concatenate([at for at, _ in pieces])
        columns = [
            arrays[0] if len(arrays) == 1 else mx.concatenate(arrays)
            for arrays in zip(*(columns for _, columns in pieces))
        ]
        if np.any(positions[1:] < positions[:-1]):
            order = mx.array(np.argsort(positions, kind = "stable").astype(np.int32))
            columns = [column[order] for column in columns]
        return self._dequantized(columns)

    def _dequantized(self, columns):
        if self.quantization is None:
            return columns[0]
        group_size, bits, mode = self.quantization
        return mx.dequantize(
            columns[0],
            scales = columns[1],
            biases = columns[2] if len(columns) > 2 else None,
            group_size = group_size,
            bits = bits,
            mode = mode,
        )

    def offload_bytes(self):
        """``(on disk, resident)`` bytes of the tables this stands in for."""
        return (
            sum(table.bytes(table.rows - table.resident) for table in self._tables),
            sum(column.nbytes for table in self._tables for column in table.held),
        )


# (attribute name, module types) of PLE sites: Gemma 3n / Gemma 4 per-layer token embeddings, and Qwen4-Exp's row-sharded n-gram table.
_PLE_SITES = (
    ("embed_tokens_per_layer", ("Embedding", "QuantizedEmbedding")),
    ("ngram_embedding", ("ShardedEmbedding",)),
)


def _stages_lookups(module):
    from . import inference

    return (os.environ.get("UNSLOTH_MLX_STAGED_PLE_ROWS") != "0" and not inference._STAGED_ROWS_OFF
            and type(module).__module__ in inference._STAGED_ROWS_CONTRACT)


def ple_sites(model):
    """``(path, module)`` of every PLE table in ``model``."""
    for path, module in model.named_modules():
        key = path.rsplit(".", 1)[-1]
        if any(key == name and type(module).__name__ in kinds for name, kinds in _PLE_SITES):
            yield path, module


def _checkpoint_name(store, name):
    """Checkpoint name for a parameter in its MLX, Hugging Face or mlx-lm (one n-gram table per head) layout, or omlx's `experts.` stack."""
    if name in store.specs:
        return name
    prefix = "language_model.model."
    if name.startswith(prefix):
        tail = name[len(prefix):]
        hf_shards = re.sub(r"(^|\.)ngram_embedding\.shards\.(\d+)\.", r"\1ngram_embedding.shard_\2.", tail)
        alternates = [layout + spelling for layout in ("model.language_model.", "model.", prefix) for spelling in (tail, hf_shards)]
        for alternate in alternates + ["model." + tail.replace(".ngram_embedding.shards.", ".ngram_embedding.")]:
            if alternate in store.specs:
                return alternate
    stacked = re.search(r"\.switch_mlp\.(gate_proj|up_proj|down_proj)\.(\w+)$", name)
    if stacked is not None:
        for projection in (stacked[1], _REFERENCE_NAMES[stacked[1]]):
            alternate = f"{name[:stacked.start()]}.experts.{projection}.{stacked[2]}"
            if alternate in store.specs:
                return alternate
    alternate = name.replace(".ffn.experts.fc", ".mlp.switch_mlp.w")  # omlx's Mistral 5
    return alternate if alternate in store.specs else None


def _quantization_of(module):
    if type(module).__name__ != "QuantizedEmbedding":
        return None
    return (module.group_size, module.bits, module.mode)


def _checkpoint_tensor(store, parameter, expected):
    """``(name, None)`` when the checkpoint stores ``parameter`` as the model holds it, else ``(None, reason)``."""
    name = _checkpoint_name(store, parameter)
    if name is None:
        return None, f"the checkpoint has no tensor for {parameter}"
    _, dtype, shape, _ = store.specs[name]
    if dtype not in _DTYPES or shape != tuple(expected.shape) or _DTYPES[dtype][1] != expected.dtype:
        return None, (
            f"{name} is {dtype} {list(shape)} in the checkpoint, "
            f"{expected.dtype} {list(expected.shape)} in the model"
        )
    return name, None


def _cast_rule(model, cast_dtype):
    """The cast the load gives a float parameter: ``cast_dtype`` under the model's ``cast_predicate``."""
    cast_predicate = getattr(model, "cast_predicate", lambda _: True)

    def cast_for(parameter, dtype):
        if cast_dtype is None or not mx.issubdtype(dtype, mx.floating) or dtype == cast_dtype:
            return None
        return cast_dtype if cast_predicate(parameter) else None

    return cast_for


def _table_fields(store, module, path, cast_for):
    """The checkpoint names and casts of ``module``'s tensors, or the reason they cannot be read."""
    fields = ["weight"]
    if _quantization_of(module) is not None:
        fields += ["scales"] + (["biases"] if module.get("biases") is not None else [])
    names, casts = {}, {}
    for field in fields:
        parameter = f"{path}.{field}"
        name, reason = _checkpoint_tensor(store, parameter, module[field])
        if reason is not None:
            return None, reason
        names[field] = name
        casts[field] = cast_for(parameter, module[field].dtype)
    return (names, casts), None


def _ple_parts(store, path, module, cast_for):
    """``[(part, (names, casts))]`` and the quantization of a PLE table, or why it stays in memory."""
    if type(module).__name__ == "ShardedEmbedding":
        parts = [(f"{path}.shards.{i}", shard) for i, shard in enumerate(module.shards)]
    else:
        parts = [(path, module)]
    quantizations = {_quantization_of(part) for _, part in parts}
    if len(quantizations) != 1:
        return None, None, "its shards are quantized differently"
    found = []
    for part_path, part in parts:
        fields, reason = _table_fields(store, part, part_path, cast_for)
        if reason is not None:
            return None, None, reason
        found.append((part, fields))
    return found, quantizations.pop(), None


_PLANE_CHUNK = 8 << 20


def _warm_planes(tables):
    """Warm the page cache with the on-disk rows' scales and biases on a background thread: a new row then costs one storage read, not three."""
    spans = [(field.fd, field.offset + table.resident * field.row_bytes, field.offset + table.rows * field.row_bytes)
             for table in tables for field in table.fields if field.name != "weight"]

    def run(stores):  # held so their descriptors stay open until the reads finish
        buffer = memoryview(bytearray(_PLANE_CHUNK))
        try:
            for fd, offset, end in spans:
                while offset < end:
                    got = os.preadv(fd, [buffer[:min(len(buffer), end - offset)]], offset)
                    if got <= 0:
                        return
                    offset += got
            threading.current_thread().complete = True
        except OSError:
            pass

    thread = threading.Thread(target = run, args = ({table.store for table in tables},), name = "unsloth-ple-planes", daemon = True)
    thread.complete = False
    if spans:
        thread.start()
    return thread


def offload_ple(model, model_dir, fraction, *, cast_dtype = None):
    """Replace every PLE table of model with one read from model_dir's shards, keeping the first 1-fraction of rows
    resident; must run before anything evaluates them; cast_dtype is the load's float cast, applied to offloaded
    float tensors too; returns {tables, on_disk_bytes, resident_bytes, skipped}."""
    cast_for = _cast_rule(model, cast_dtype)
    store = CheckpointTensors(model_dir)
    report = {"tables": 0, "on_disk_bytes": 0, "resident_bytes": 0, "skipped": []}
    for path, module in list(ple_sites(model)):
        parts, quantization, reason = _ple_parts(store, path, module, cast_for)
        if reason is not None:
            report["skipped"].append((path, reason))
            continue
        tables = [
            _RowTable(store, names, int(part["weight"].shape[0] * (1 - fraction)), casts)
            for part, (names, casts) in parts
        ]
        sharded = type(module).__name__ == "ShardedEmbedding"
        dims = module.dims if sharded or quantization is not None else module["weight"].shape[-1]
        replacement = DiskEmbedding(tables, quantization, dims, normalize_zero = sharded)
        if replacement._cache is None:  # with a row cache, the first read warms them: the weight load would evict them
            object.__setattr__(replacement, "_planes", _warm_planes(tables))
        elif _stages_lookups(module) and not any(table.resident for table in tables):
            object.__setattr__(replacement, "_advised_decode", _prefers_advised(tables))
            if replacement._advised_decode and quantization is not None:
                object.__setattr__(replacement, "_tree_reader", _RowReader())
        _replace_module(model, path, replacement)
        on_disk, resident = replacement.offload_bytes()
        report["tables"] += 1
        report["on_disk_bytes"] += on_disk
        report["resident_bytes"] += resident
    return report


def _replace_module(model, path, replacement):
    parent = model
    keys = path.split(".")
    for key in keys[:-1]:
        parent = parent[int(key)] if isinstance(parent, list) else parent[key]
    setattr(parent, keys[-1], replacement)


# Follows oMLX's MoE expert offload (Apache-2.0); eviction spares the call's own experts.

_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
# DeepSeek's reference names for them, which DeepSeek V4.1 checkpoints keep.
_REFERENCE_NAMES = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
# Mistral 5's experts have no gate.
_PACKED_PROJECTIONS = ("fc1", "fc2")
# DeepSeek V4.1's also takes each route's weight into its activation.
_SWITCH_GLUS = ("SwitchGLU", "DeepseekV41SwitchGLU")
_EXPERT_FIELDS = ("weight", "scales", "biases", "bias")
# The stock SwitchGLU sorts a call's routes from this many on.
_SORT_ROUTES = 64
# Largest single read when a full table reads runs of adjacent experts.
_RUN_BYTES = 8 << 20
# The prefill step a wide decoder layer call runs in: mlx-vlm's and mlx-lm's default.
_PREFILL_STEP = 2048


def _deepseek_v4_step_mask(layer, arguments):
    """Mask is rebuilt per step from the rotating cache; image-token calls are not causal."""
    if not arguments.get("causal") or arguments.get("position_offset") is not None:
        return None
    from mlx_vlm.models.base import create_attention_mask
    from mlx_vlm.models.cache import CacheList

    cache = arguments["cache"]
    local = cache[0] if isinstance(cache, CacheList) else cache
    window = layer.attn.config.sliding_window
    return lambda h: create_attention_mask(h[:, :, 0, :], local, window_size = window, return_array = True)


class _DeepseekV41Steps:
    """V4.1 blocks share one cache only the model advances: each step sets its offset and replays the previous block's handoff."""

    @staticmethod
    def applies(cache):
        # A batch cache's offset is its rows': runs whole.
        return type(cache).__name__ == "DeepseekV41Cache"

    def __init__(self, layer, cache):
        self.cache, self.offset, self.layer = cache, cache.offset, layer.layer_idx
        self.last = self.layer == cache.n_layers - 1
        if self.layer == 0:
            cache.unsloth_wide_steps = {}
        self.records = cache.unsloth_wide_steps

    def begin(self, start):
        self.cache.offset = self.offset + start
        for name, value in self.records.get(start, {}).items():
            setattr(self.cache, name, value)

    def end(self, start):
        self.records[start] = {name: getattr(self.cache, name) for name in self.cache.HANDOFF}
        return self.records[start]

    def finish(self, done):
        self.cache.offset = self.offset
        if self.last or not done:
            self.cache.__dict__.pop("unsloth_wide_steps", None)

    @staticmethod
    def _layer_lists(cache):
        return [name for name, value in vars(cache).items() if isinstance(value, list) and len(value) == cache.n_layers]

    @staticmethod
    def _snapshot(cache, offset, lists):
        snapshot = copy.copy(cache)
        snapshot.__dict__.pop("unsloth_wide_steps", None)
        snapshot.__dict__.update(lists, offset = offset)
        if cache.engram is not None:  # the model hashes a whole call's tokens before its blocks run
            snapshot.engram = cache.engram[:, :offset]
        return snapshot

    def capture(self, rows, copy_cache, captured):
        # Copies: later steps write the cache's buffers in place. The last block files the chunked-prefill snapshot.
        held = self.records.setdefault("captured", {})
        held[self.layer] = {name: None if (value := getattr(self.cache, name)[self.layer]) is None else mx.contiguous(value)
                            for name in self._layer_lists(self.cache)}
        mx.eval(list(held[self.layer].values()))
        if self.last:
            lists = {name: [held[layer][name] for layer in range(self.cache.n_layers)] for name in held[self.layer]}
            captured[id(self.cache)] = copy_cache(self._snapshot(self.cache, self.offset + rows, lists))

    @classmethod
    def capture_whole(cls, layer, cache, rows):
        if not cls.applies(cache) or layer.layer_idx != cache.n_layers - 1:
            return None
        return cls._snapshot(cache, cache.offset + rows, {name: list(getattr(cache, name)) for name in cls._layer_lists(cache)})


_engram_steps = threading.local()


class _SteppedEngram:
    """DeepSeek V4.1's model runs a block's Engram over the whole call, before the block; its output rows depend on the
    call's row count (mlx 0.33.0), so where the blocks step it steps with them."""

    def __call__(self, x, hash_ids, token_mask = None):
        step = super().__call__
        if x.shape[0] != 1 or x.shape[1] <= _PREFILL_STEP or not getattr(_engram_steps, "active", False):
            return step(x, hash_ids, token_mask)
        return mx.concatenate([step(x[:, s:s + _PREFILL_STEP], hash_ids[:, s:s + _PREFILL_STEP],
                                    None if token_mask is None else token_mask[:, s:s + _PREFILL_STEP])
                               for s in range(0, x.shape[1], _PREFILL_STEP)], axis = 1)


class _EngramSteps:
    """The model call, whose cache decides whether its blocks, and so its Engrams, step (None: the model makes one that does)."""

    def __call__(self, *args, **kwargs):
        cache = kwargs.get("cache", args[2] if len(args) > 2 else None)
        previous = getattr(_engram_steps, "active", False)
        _engram_steps.active = not cache or _DeepseekV41Steps.applies(cache[0])
        try:
            return super().__call__(*args, **kwargs)
        finally:
            _engram_steps.active = previous


_STEPPED_CLASSES = {}


# Wider-than-prefill calls step on its cache. Entries: token axes; masks (causal, 'array' for array
# caches, or a (layer, arguments) function, None if not causal); optional stepping class.
_WIDE_LAYERS = {
    "mlx_vlm.models.deepseek_v41.language.DeepseekV41Block": (
        {"h": 1, "pre_mix": 1, "image_mask": 1}, (None,), _DeepseekV41Steps),
    "mlx_vlm.models.glm5_next.language.DecoderLayer": ({"x": 1, "prev_topk_indices": 1}, (None,)),
    "mlx_vlm.models.minimax_m3_vl.language.MiniMaxDecoderLayer": ({"x": 1, "position_ids": -1}, ("causal",)),
    "mlx_vlm.models.qwen4_exp.language.Qwen4ExpDecoderLayer": (
        {"hidden_states": 1, "input_ids": 1, "position_ids": -1}, (None, "causal")),
    "mlx_vlm.models.deepseek_v4.language.DeepseekV4Block": ({"h": 1, "input_ids": 1}, _deepseek_v4_step_mask),
    "mlx_vlm.models.qwen3_5_moe.language.Qwen3_5MoeDecoderLayer": (
        {"x": 1, "position_ids": -1, "position_embeddings": -2}, (None, "causal")),
    "mlx_vlm.models.qwen3_vl_moe.language.Qwen3VLMoEDecoderLayer": (
        {"x": 1, "position_ids": -1, "position_embeddings": -2}, ("causal",)),
    **{
        f"{module}.{layer}": ({"x": 1}, masks)
        for family, layer, masks in (
            ("qwen3_next", "Qwen3NextDecoderLayer", (None, "causal")), ("qwen3_moe", "Qwen3MoeDecoderLayer", ("causal",)),
            ("minimax", "MiniMaxDecoderLayer", ("causal",)), ("mixtral", "MixtralDecoderLayer", ("causal",)),
            ("glm4_moe", "DecoderLayer", ("causal",)), ("deepseek_v3", "DeepseekV3DecoderLayer", ("array",)),
        )
        for module in (f"mlx_lm.models.{family}", f"mlx_vlm.models.{family}.language")
    },
}
_table_reader_pool = None


def _projections_of(glu):
    return _PACKED_PROJECTIONS if type(glu).__name__ == "PackedExperts" else _PROJECTIONS


def _runs(field, experts):
    """Runs ``[fd, offset, first expert, count]`` covering the sorted experts; consecutive experts stored back to back in one file merge into one run."""
    runs = []
    for expert in experts.tolist():
        fd, offset = field.location(expert)
        last = runs[-1] if runs else None
        if last and last[0] == fd and last[2] + last[3] == expert and last[1] + last[3] * field.row_bytes == offset:
            last[3] += 1
        else:
            runs.append([fd, offset, expert, 1])
    return runs


def _table_reader():
    """Fills read-ahead tables one at a time (each spreads its reads over the reader pool)."""
    global _table_reader_pool
    with _pool_lock:
        if _table_reader_pool is None:
            _table_reader_pool = ThreadPoolExecutor(1, thread_name_prefix = "unsloth-offload-table")
        return _table_reader_pool


_SCORE_DECAY, _SCORE_DECAY_EVERY = 0.7, 4
# DeepSeek V4.1's decode reuses an expert over a longer span than the stock rule keeps: half-life of 16 calls.
_SCORE_DECAYS = {"DeepseekV41SwitchGLU": (0.5 ** (1 / 16), 1)}
# Pending outputs a slot table keeps before evaluating them (decode has evaluated them by then).
_PENDING_READERS, _PENDING_BYTES = 8, 32 << 20


def _picks_rhs(rows, routes, experts):
    """Whether MLX runs a sorted ``gather_qmm`` as ``gather_qmm_rhs`` (``GatherQMM::eval_gpu``)."""
    return rows == 1 and routes >= 16 and routes // experts >= 4


class _FullTableKernels:
    """Sorted-call kernels depend on table size, so per-route full-table calls run unsorted."""

    def __call__(self, x, indices, sorted_indices = False):
        if sorted_indices and not _picks_rhs(x.shape[-2], indices.size, self.full_experts):
            sorted_indices = False
        return super().__call__(x, indices, sorted_indices = sorted_indices)

    def gather(self, x, indices, sorted_indices):
        return super().__call__(x, indices, sorted_indices = sorted_indices)


_SLOT_CLASSES = {}


def slot_class(base):
    if base not in _SLOT_CLASSES:
        _SLOT_CLASSES[base] = type(f"Slot{base.__name__}", (_FullTableKernels, base), {})
    return _SLOT_CLASSES[base]


def _slot_projection(projection, arrays, full_experts):
    slot = copy.copy(projection)
    if type(projection).__name__ == "QuantizedSwitchLinear":
        slot.__class__ = slot_class(type(projection))
    for name, array in arrays.items():
        slot[name] = array
    slot.full_experts = full_experts
    if getattr(slot, "parts", 1) > 1:
        slot.count = slot["weight"].shape[0] // slot.parts
    return slot


class _ExpertSlots:
    """Experts in capacity slots; misses evict lowest decayed route count not used by the call."""

    def __init__(self, fields, experts, capacity, decay = (_SCORE_DECAY, _SCORE_DECAY_EVERY)):
        self.fields = fields  # [(projection, name, _Field)]
        self.capacity = capacity
        self.arrays = {
            (projection, name): mx.zeros((capacity * field.parts, *field.shape[:-1], field.shape[-1] // field.parts), dtype = field.cast or field.dtype)
            for projection, name, field in fields
        }
        self.map = mx.zeros((experts,), dtype = mx.int32)  # expert -> slot, valid while resident
        # Built here: MLX streams are thread-bound, so a lazy table would fail on any other thread.
        mx.eval(list(self.arrays.values()), self.map)
        self.views = None if any(field.cast is not None for _, _, field in fields) else [
            memoryview(self.arrays[projection, name]).cast("B") for projection, name, _ in fields
        ]
        # Outputs computed from the slots that may still be pending; evaluated before a read overwrites them.
        self.readers, self.reader_thread = [], None
        self.slot_of = np.full(experts, -1, dtype = np.int64)
        self.expert_of = np.full(capacity, -1, dtype = np.int64)
        self.score = np.zeros(experts, dtype = np.float32)
        self.expert_bytes = sum(field.row_bytes for _, _, field in fields)
        self.calls = self.hits = self.misses = 0
        self.decay = decay

    def ensure(self, routes, experts):
        """Make ``experts`` (unique, at most ``capacity``) resident; ``routes`` are the call's routes."""
        np.add.at(self.score, routes, 1.0)
        self.calls += 1
        if self.calls % self.decay[1] == 0:
            self.score *= self.decay[0]
        missing = experts[self.slot_of[experts] < 0]
        self.hits += experts.size - missing.size
        if not missing.size:
            return
        self.misses += missing.size
        slots = self._reserve(missing.size, experts)
        if self.views is not None:
            self._settle_readers()
            split = {i: np.empty((missing.size, field.row_bytes), dtype = np.uint8) for i, (_, _, field) in enumerate(self.fields) if field.parts > 1}
            read_ranges([
                (*field.location(expert), memoryview(split[i][at]) if i in split else view[slot * field.row_bytes:(slot + 1) * field.row_bytes])
                for i, ((_, _, field), view) in enumerate(zip(self.fields, self.views))
                for at, (expert, slot) in enumerate(zip(missing.tolist(), slots.tolist()))
            ])
            for i, rows in split.items():
                field = self.fields[i][2]
                rows = field.split(rows)
                np.frombuffer(self.views[i], dtype = np.uint8).reshape(field.parts, self.capacity, *rows.shape[2:])[:, slots] = rows
        else:
            buffers = [np.empty((missing.size, field.row_bytes), dtype = np.uint8) for _, _, field in self.fields]
            read_ranges([
                (*field.location(expert), memoryview(buffer[i]))
                for (_, _, field), buffer in zip(self.fields, buffers)
                for i, expert in enumerate(missing.tolist())
            ])
            at = mx.array(slots.astype(np.int32))
            for (projection, name, field), buffer in zip(self.fields, buffers):
                rows = field.to_mx(buffer)
                for part, rows in enumerate(field.split(rows) if field.parts > 1 else [rows]):
                    self.arrays[projection, name][at + part * self.capacity] = rows
        self.slot_of[missing] = slots
        self.expert_of[slots] = missing
        # Rebuilt from the host copy, not scattered: a lazy update would tie the next call to this thread's stream.
        self.map = mx.array(np.maximum(self.slot_of, 0).astype(np.int32))

    def slot_indices(self, indices):
        return self.map[indices].astype(indices.dtype)

    def read_by(self, *outputs):
        """Keep ``outputs`` (slot readers) for the next miss to evaluate; too many or too large: now."""
        if self.views is None:  # misses scatter into new arrays: nothing pending can see them
            return
        if self.reader_thread is not threading.current_thread():
            self._settle_readers()
            self.reader_thread = threading.current_thread()
        self.readers.extend(outputs)
        large = sum(reader.nbytes for reader in self.readers) > _PENDING_BYTES
        if large or len(self.readers) > _PENDING_READERS:
            self._settle_readers()

    def _settle_readers(self):
        # Another thread's lazy readers cannot be evaluated here (thread-local MLX encoders, >= 0.31.2): drop them.
        if self.readers and self.reader_thread is threading.current_thread():
            mx.eval(self.readers)
        self.readers.clear()

    def _reserve(self, count, protected):
        free = np.flatnonzero(self.expert_of < 0)
        if free.size >= count:
            return free[:count]
        held = np.flatnonzero((self.expert_of >= 0) & ~np.isin(self.expert_of, protected))
        victims = held[np.argsort(self.score[self.expert_of[held]], kind = "stable")[:count - free.size]]
        self.slot_of[self.expert_of[victims]] = -1
        return np.concatenate([free, victims])


class _GLUPart:
    """The up_proj, gate_proj, activation or down_proj of an OffloadSwitchGLU, for callers (mlx-vlm's batch-invariant verifier) that run the GLU's steps themselves."""

    def __init__(self, owner, name):
        self._owner, self._name = owner, name

    def __call__(self, *args, **kwargs):
        return self._owner._part(self._name, *args, **kwargs)


class OffloadSwitchGLU(nn.Module):
    """Stand-in for a SwitchGLU of quantized checkpoint experts: reads routed experts into slots and
    runs a copy of the original module; over capacity, expert by expert, once per position."""

    def __init__(self, glu, slots, experts):
        super().__init__()
        object.__setattr__(self, "_glu", glu)
        object.__setattr__(self, "_slots", slots)
        object.__setattr__(self, "_parts", None)
        object.__setattr__(self, "_full", None)  # the stock module on a full table, while a wide layer runs
        object.__setattr__(self, "_ahead", None)  # (future, module) of a table being read ahead
        object.__setattr__(self, "_next", None)  # the next offloaded layer a wide prefill reaches
        object.__setattr__(self, "_spare", None)  # a table the previous offloaded layer is done with
        self.experts = experts
        for name in ("up_proj", "gate_proj", "activation", "down_proj"):
            object.__setattr__(self, name, _GLUPart(self, name))

    def _stock(self):
        glu = self._glu
        if glu.training != self.training:
            glu.train(self.training)
        return glu

    def _routes(self, indices):
        object.__setattr__(self, "_spare", None)
        read_staged()
        routes = np.asarray(indices).reshape(-1).astype(np.int64)
        return routes, np.unique(routes)

    def _table(self, spare = None):
        """Stock module with resident-expert fill; None if cast at load (disk bytes differ)."""
        slots = self._slots
        if any(field.cast is not None for _, _, field in slots.fields):
            return None
        arrays = spare
        if arrays is None:
            arrays = {key: mx.zeros(shape, dtype = dtype) for key, (shape, dtype) in self._layout().items()}
            mx.eval(list(arrays.values()))
        # Taken here: buffers of evaluated arrays, which the filling thread only copies into.
        views = [
            (field, memoryview(arrays[projection, name]).cast("B"), memoryview(slots.arrays[projection, name]).cast("B"))
            for projection, name, field in slots.fields
        ]
        held = np.flatnonzero(slots.slot_of >= 0)
        where, missing = slots.slot_of[held], np.flatnonzero(slots.slot_of < 0)

        def fill():
            jobs = []
            for field, table, resident in views:
                row = field.row_bytes
                rows = np.frombuffer(table, dtype = np.uint8).reshape(self.experts, row)
                rows[held] = np.frombuffer(resident, dtype = np.uint8).reshape(-1, row)[where]
                for fd, offset, first, count in _runs(field, missing):
                    start, size = first * row, count * row
                    jobs += [(fd, offset + at, table[start + at:start + min(size, at + _RUN_BYTES)])
                             for at in range(0, size, _RUN_BYTES)]
            read_ranges(jobs)

        glu = copy.copy(self._glu)
        for projection in _PROJECTIONS:
            linear = copy.copy(getattr(self._glu, projection))
            for (owner, name), array in arrays.items():
                if owner == projection:
                    linear[name] = array
            setattr(glu, projection, linear)
        return glu, fill

    def _join_ahead(self):
        """The module a read-ahead filled, once it is filled; ``None`` when none was started."""
        ahead = self._ahead
        if ahead is None:
            return None
        object.__setattr__(self, "_ahead", None)
        ahead[0].result()
        return ahead[1]

    def _wide(self, read_next):
        """Run calls on a full table until ``_narrow``, reading the next offloaded layer's ahead."""
        spare = self._spare
        object.__setattr__(self, "_spare", None)
        glu = self._join_ahead()
        if glu is None:
            # A pass starts here: an unfitting spare, and any table an aborted pass left further on, go before a new one.
            layer = self._next
            while layer is not None:
                object.__setattr__(layer, "_spare", None)
                layer._join_ahead()
                layer = layer._next
            spare = self._fits(spare)
            made, spare = self._table(spare), None
            if made is None:
                return False
            glu, fill = made
            fill()
        glu.train(self.training)
        following = self._next
        if read_next and following is not None and following._ahead is None:
            spare = following._fits(spare)
            made = following._table(spare)
            if made is not None:
                object.__setattr__(following, "_ahead", (_table_reader().submit(made[1]), made[0]))
        # Set last: a failure above leaves this layer on its slots.
        object.__setattr__(self, "_full", glu)
        return True

    def _layout(self):
        return {(projection, name): ((self.experts, *field.shape), field.dtype) for projection, name, field in self._slots.fields}

    def _fits(self, spare):
        if spare is not None and {key: (tuple(array.shape), array.dtype) for key, array in spare.items()} == self._layout():
            return spare
        return None

    def _narrow(self):
        # Every step on the table was evaluated and a fill rewrites every row, so the next layer may refill it.
        glu = self._full
        object.__setattr__(self, "_full", None)
        if glu is not None and self._next is not None:
            object.__setattr__(self._next, "_spare", {
                (projection, name): getattr(glu, projection)[name] for projection, name, _ in self._slots.fields})

    def __call__(self, x, indices, *weights):
        if self._full is not None:
            return self._full(x, indices, *weights)
        # A read-ahead nothing used must finish before the slots change under its copy.
        self._join_ahead()
        glu = self._stock()
        routes, experts = self._routes(indices)
        slots = self._slots
        if experts.size <= slots.capacity:
            slots.ensure(routes, experts)
            out = glu(x, slots.slot_indices(indices), *weights)
            slots.read_by(out)
            return out
        # Over the slots: expert by expert, each route computed as the stock call computes it.
        rows = x.reshape(-1, x.shape[-1])
        token = np.arange(routes.size) // indices.shape[-1]
        block = _decode_block(glu, x)
        if block and x.shape[0] * indices.shape[-1] >= _SORT_ROUTES:  # stock runs the block one position at a time
            return mx.concatenate([self(x[:, i:i + 1], indices[:, i:i + 1]) for i in range(x.shape[1])], axis = 1)
        if block and x.shape[0] == 1:
            run = self._block_run(glu, rows, indices.dtype)
        else:  # mlx-vlm computes a batch's decode block one route at a time, as an unsorted gather does
            sort = not block and indices.size >= _SORT_ROUTES and _picks_rhs(1, indices.size, self.experts)
            run = self._gather_run(rows, lambda r, s, srt, *w: (self._glu_rows(glu, r, s, srt, *w)[3],), sort, *weights)
        (routed,) = self._by_expert(np.arange(routes.size) if weights else token, routes, run)
        return routed.reshape(*indices.shape, -1)

    @staticmethod
    def _glu_rows(glu, rows, slots, sort, *weights):
        """``(up, gate, activated, down)`` of one route per row, by the stock projections' kernels."""
        up = glu.up_proj.gather(rows, slots, sort)
        gate = glu.gate_proj.gather(rows, slots, sort)
        activated = glu.activation(up, gate, *weights)
        return up, gate, activated, glu.down_proj.gather(activated, slots, sort)

    def _by_expert(self, row_of_route, routes, run):
        """Slot-size chunks, each evaluated before next; outputs [routes, dims] in route order."""
        slots = self._slots
        resident = slots.slot_of[routes] >= 0
        # Resident experts first, so a chunk's misses evict only experts already used.
        order = np.lexsort((routes, ~resident))
        ordered = routes[order]
        starts = np.flatnonzero(np.concatenate([[True], ordered[1:] != ordered[:-1]]))
        bounds = list(starts[::slots.capacity]) + [routes.size]
        outputs = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            chunk = ordered[start:end]
            slots.ensure(chunk, np.unique(chunk))
            parts = run(chunk, row_of_route[order[start:end]])
            mx.eval(parts)
            outputs.append(parts)
        inverse = mx.array(np.argsort(order, kind = "stable").astype(np.int32))
        return tuple(mx.concatenate(column)[inverse] for column in zip(*outputs))

    def _gather_run(self, rows, compute, sort, weights = None):
        """One route per row, as stock; sort keeps each on gather_qmm_rhs, sorted and padded to the
        slot table's minimum; with weights ([..., top_k]), sources and compute get routes."""
        slots = self._slots
        floor = max(16, 4 * slots.capacity)

        def run(chunk, source):
            count = chunk.size
            if sort and count < floor:
                chunk, source = (np.pad(a, (0, floor - count), mode = "edge") for a in (chunk, source))
            index = slots.map[mx.array(chunk.astype(np.int32))]
            source = mx.array(source.astype(np.int32))
            if weights is None:
                taken, weight = rows[source], ()
            else:
                taken, weight = rows[source // weights.shape[-1]], (weights.reshape(-1)[source],)
            if sort:  # the stock sorted layout: one [1, dims] row per route, flat indices
                index_order = mx.argsort(index)
                weight = tuple(w[index_order][:, None, None] for w in weight)
                parts = compute(mx.expand_dims(taken[index_order], -2), index[index_order], True, *weight)
                inverse = mx.argsort(index_order)
                parts = tuple(part[inverse] for part in parts)
            else:
                weight = tuple(w[:, None, None, None] for w in weight)
                parts = compute(mx.expand_dims(taken, (-2, -3)), index.reshape(-1, 1), False, *weight)
            return tuple(part.reshape(part.shape[0], -1)[:count] for part in parts)

        return run

    def _block_run(self, glu, rows, dtype):
        """Chunks run as mlx-vlm decode blocks: each token's routes form a position, padded by
        repeating one to at least two per block, since a route's result ignores other positions."""
        slots = self._slots
        from mlx_vlm.models.linear import DECODE_BLOCK_SIZE

        def run(chunk, source):
            tokens, position = np.unique(source, return_inverse = True)
            by_position = np.argsort(position, kind = "stable")
            first = np.searchsorted(position[by_position], np.arange(tokens.size))
            column = np.empty(chunk.size, dtype = np.int64)
            column[by_position] = np.arange(chunk.size) - first[position[by_position]]
            grid = np.repeat(chunk[by_position[first]][:, None], column.max() + 1, axis = 1)
            grid[position, column] = chunk
            outputs = []
            for at in range(0, tokens.size, DECODE_BLOCK_SIZE):
                block_tokens, block_grid = tokens[at:at + DECODE_BLOCK_SIZE], grid[at:at + DECODE_BLOCK_SIZE]
                size = block_tokens.size
                if size == 1:  # the decode-block path needs two positions
                    block_tokens, block_grid = np.repeat(block_tokens, 2), np.repeat(block_grid, 2, axis = 0)
                index = slots.map[mx.array(block_grid.astype(np.int32))].astype(dtype)
                block = rows[mx.array(block_tokens.astype(np.int32))]
                outputs.append(glu(block[None], index[None])[0][:size])
            routed = mx.concatenate(outputs)
            return (routed[mx.array(position.astype(np.int32)), mx.array(column.astype(np.int32))],)

        return run

    def _part(self, name, *args, **kwargs):
        self._join_ahead()
        glu = self._stock()
        if name == "activation":
            up, gate = args
            parts = self._parts
            if parts is not None and parts[1] is up and parts[2] is gate:
                return parts[3]
            return glu.activation(up, gate)
        x, indices = args[:2]
        sorted_indices = kwargs.get("sorted_indices", args[2] if len(args) > 2 else False)
        parts = self._parts
        if name != "up_proj" and parts is not None:
            if name == "gate_proj" and parts[0][0] is x and parts[0][1] is indices:
                return parts[2]
            if name == "down_proj" and parts[3] is x and parts[0][1] is indices:
                return parts[4]
        routes, experts = self._routes(indices)
        slots = self._slots
        if experts.size <= slots.capacity:
            slots.ensure(routes, experts)
            index = slots.slot_indices(indices)
            if name != "up_proj":
                out = getattr(glu, name)(x, index, sorted_indices = sorted_indices)
                slots.read_by(out)
                return out
            up = glu.up_proj(x, index, sorted_indices = sorted_indices)
            gate = glu.gate_proj(x, index, sorted_indices = sorted_indices)
            activated = glu.activation(up, gate)
            down = glu.down_proj(activated, index, sorted_indices = sorted_indices)
            slots.read_by(up, gate, down)
        else:
            # Over the slots: one unsorted row per route, as the caller's per-route kernels compute it.
            if sorted_indices:
                raise ValueError("Unsloth: a sorted call over more experts than the offload slots hold")
            per_route = x.shape[-3] == indices.shape[-1]
            rows = x.reshape(-1, x.shape[-1])
            row_of_route = np.arange(routes.size) // (1 if per_route else indices.shape[-1])
            shape = (*indices.shape, 1, -1)
            if name != "up_proj":
                (out,) = self._by_expert(row_of_route, routes, self._gather_run(
                    rows, lambda r, s, srt: (getattr(glu, name).gather(r, s, srt),), False))
                return out.reshape(shape)
            up, gate, activated, down = (part.reshape(shape) for part in self._by_expert(
                row_of_route, routes, self._gather_run(rows, lambda r, s, srt: self._glu_rows(glu, r, s, srt), False)))
        object.__setattr__(self, "_parts", ((x, indices), up, gate, activated, down))
        return up

    def projections(self):
        """The slot table's expert projections, then any full or read-ahead table's: calls run on them, outside the module tree."""
        full, ahead = self._full, self._ahead   # each read once: another thread may consume them
        tables = (self._glu, full, ahead and ahead[1])
        return [getattr(glu, name) for glu in tables if glu is not None for name in _projections_of(glu)]

    def offload_bytes(self):
        """``(on disk, resident)`` bytes of the experts this stands in for."""
        slots = self._slots
        return self.experts * slots.expert_bytes, sum(array.nbytes for array in slots.arrays.values())


class OffloadPackedExperts(OffloadSwitchGLU):
    """The same for Mistral 5's ``PackedExperts``, which weighs and sums each token's routes itself."""

    def weighted(self, x, indices, weights):
        glu, slots = self._stock(), self._slots
        routes, experts = self._routes(indices)
        sort = routes.size >= _SORT_ROUTES and x.shape[1] > 8  # as the stock call sorts
        if not sort and experts.size <= slots.capacity:
            slots.ensure(routes, experts)
            out = glu.weighted(x, slots.slot_indices(indices), weights)
            slots.read_by(out)
            return out
        rows = x.reshape(-1, x.shape[-1])
        token = np.arange(routes.size) // indices.shape[-1]
        (routed,) = self._by_expert(token, routes, self._packed_run(glu, rows, routes.size, sort))
        if glu.parts > 1:
            from mlx_vlm.models.mistral5.language import reduce_experts

            return reduce_experts(mx.contiguous(mx.moveaxis(routed, 1, 0)), weights)
        return (routed.reshape(*weights.shape, -1) * weights[..., None]).sum(axis = -2).astype(routed.dtype)

    def _sorts(self, linear, dtype, routes):
        """Whether the stock projection computes a sorted call of ``routes`` with a sorted kernel. mlx-vlm's and MLX's
        agree bit for bit; other sorted calls agree with the unsorted gather."""
        custom = type(linear).__name__ in ("ExpertLinear", "PartitionedDown") and linear.mode == "mxfp4" and dtype == mx.bfloat16
        width = linear["weight"].shape[-1] * 32 // linear.bits
        return custom and (width >= 1024 or routes < self.experts) or _picks_rhs(1, routes, self.experts)

    def _packed_run(self, glu, rows, routes, sort):
        slots = self._slots
        down = glu.fc2.partials if glu.parts > 1 else glu.fc2.gather
        up_sorts, down_sorts = (sort and self._sorts(linear, rows.dtype, routes) for linear in (glu.fc1, glu.fc2))

        def run(chunk, source):
            count = chunk.size
            if (up_sorts or down_sorts) and count < (floor := max(16, 4 * slots.capacity)):  # where MLX's sorted kernel starts
                chunk, source = (np.pad(a, (0, floor - count), mode = "edge") for a in (chunk, source))
            index = slots.slot_of[chunk]
            order = np.argsort(index, kind = "stable")
            index = mx.array(index[order].astype(np.uint32))
            x = mx.expand_dims(rows[mx.array(source[order].astype(np.int32))], -2)
            hidden = glu.activation(glu.fc1(x, index, sorted_indices = up_sorts))
            out = down(hidden, index, down_sorts)
            out = mx.moveaxis(out, 0, 1) if glu.parts > 1 else out
            return (out.squeeze(-2)[mx.array(np.argsort(order)[:count].astype(np.int32))],)

        return run


def _token_slice(value, axis, start, end):
    if isinstance(value, tuple):  # rotary (cos, sin)
        return tuple(_token_slice(part, axis, start, end) for part in value)
    index = [slice(None)] * value.ndim
    index[axis] = slice(start, end)
    return value[tuple(index)]


def _cache_mask(cache, rows, as_array = False):
    if not hasattr(cache, "make_mask"):
        return None
    try:
        return cache.make_mask(rows, return_array = as_array, window_size = None)
    except TypeError:  # a linear-attention cache, masked as create_ssm_mask does
        return cache.make_mask(rows)


def _is_cache_mask(mask, built):
    return (
        isinstance(mask, mx.array) and isinstance(built, mx.array)
        and mask.shape == built.shape and mask.dtype == built.dtype and mx.array_equal(mask, built).item()
    )


class _WideLayer:
    """Mixed into a _WIDE_LAYERS layer of an offloaded stack: a call wider than _PREFILL_STEP runs
    as steps on its cache, reading all experts once per call; decode slots left alone."""

    def __call__(self, *args, **kwargs):
        axes = self._wide_axes
        first = next(iter(axes))
        hidden = args[0] if args else kwargs.get(first)
        if not isinstance(hidden, mx.array) or hidden.ndim < 2 or hidden.shape[0] != 1 or hidden.shape[1] <= _PREFILL_STEP:
            return self._whole(hidden, args, kwargs)
        bound = self._wide_signature.bind(self, *args, **kwargs)
        cache, mask, masks = bound.arguments.get("cache"), bound.arguments.get("mask"), self._wide_masks
        if callable(masks):
            step_mask = masks(self, bound.arguments) if cache is not None else None
            causal = step_mask is not None
        elif isinstance(mask, mx.array) and _is_cache_mask(mask, _cache_mask(cache, hidden.shape[1], "array" in masks)):
            step_mask, causal = (lambda h: _cache_mask(cache, h.shape[1], "array" in masks)), True
        else:
            # Only the mask the cache itself builds steps: None over a KV cache is full attention.
            built = _cache_mask(cache, hidden.shape[1]) if hasattr(cache, "make_mask") else mask
            step_mask = None
            causal = (mask is None or isinstance(mask, str)) and mask in masks and not isinstance(built, mx.array) and mask == built
        if cache is None or not causal or self._wide_steps is not None and not self._wide_steps.applies(cache):
            return self._whole(hidden, args, kwargs)
        switch = self._offload_switch
        table = switch is not None and switch._wide(read_next = True)
        given = {name: bound.arguments.get(name) for name in axes}
        capture = getattr(_prefill_capture, "request", None)
        shared = self._wide_steps(self, cache) if self._wide_steps is not None else None
        outputs, done = [], False
        try:
            for start in range(0, hidden.shape[1], _PREFILL_STEP):
                for name, axis in axes.items():
                    if given[name] is not None:
                        bound.arguments[name] = _token_slice(given[name], axis, start, start + _PREFILL_STEP)
                if step_mask is not None:
                    bound.arguments["mask"] = step_mask(bound.arguments[first])
                if shared is not None:
                    shared.begin(start)
                output = super().__call__(*bound.args[1:], **bound.kwargs)
                mx.eval(output, cache.state, shared.end(start) if shared is not None else ())
                outputs.append(output)
                if capture is not None and min(start + _PREFILL_STEP, hidden.shape[1]) == capture[0]:
                    if shared is not None:
                        shared.capture(capture[0], capture[1], capture[2])
                    else:
                        capture[2][id(cache)] = capture[1](cache)
            done = True
        finally:
            if shared is not None:
                shared.finish(done)
            if table:
                switch._narrow()
        if isinstance(outputs[0], tuple):
            return tuple(None if parts[0] is None else mx.concatenate(parts, axis = axes[first]) for parts in zip(*outputs))
        return mx.concatenate(outputs, axis = axes[first])

    def _whole(self, hidden, args, kwargs):
        output = super().__call__(*args, **kwargs)
        capture = getattr(_prefill_capture, "request", None)
        if capture is not None and isinstance(hidden, mx.array) and hidden.ndim >= 2 and hidden.shape[1] == capture[0]:
            cache = self._wide_signature.bind(self, *args, **kwargs).arguments.get("cache")
            if cache is not None:
                mx.eval(output, cache.state)
                if self._wide_steps is None:
                    capture[2][id(cache)] = capture[1](cache)
                elif (snapshot := self._wide_steps.capture_whole(self, cache, hidden.shape[1])) is not None:
                    capture[2][id(cache)] = capture[1](snapshot)
        return output


_WIDE_CLASSES = {}
_prefill_capture = threading.local()


def wide_prefill_step(model):
    """Step for wide single-row prefill; None for unregistered layer or DeepSeek V4 image rows."""
    modules = dict(model.named_modules())
    switches = [module for module in modules.values() if isinstance(module, OffloadSwitchGLU)]
    wide = {path for path, layer in modules.items() if isinstance(layer, _WideLayer)}
    stacks = {path.rpartition(".")[0] for path in wide}
    stacked = {path for path in modules if path.rpartition(".")[0] in stacks and path.rpartition(".")[2].isdigit()}
    held = {id(modules[path]._offload_switch) for path in wide if not callable(modules[path]._wide_masks)}
    if not switches or stacked - wide or any(id(switch) not in held for switch in switches):
        return None
    return _PREFILL_STEP


@contextlib.contextmanager
def capture_prefill_rows(rows, copy):
    """Yields {id(cache): copy(cache)}, filled in this thread by each wide layer of a prefill call once its first rows (a multiple of wide_prefill_step) are cached."""
    captured = {}
    _prefill_capture.request = (rows, copy, captured)
    try:
        yield captured
    finally:
        _prefill_capture.request = None


def _widen_layers(model, switches):
    """Gives each _WIDE_LAYERS layer of a stack with switches (path -> OffloadSwitchGLU) its wide calls; chains each offloaded layer to the next for read-ahead."""
    layers, modules = [], dict(model.named_modules())
    for path, layer in modules.items():
        base = type(layer)
        spec = _WIDE_LAYERS.get(f"{base.__module__}.{base.__qualname__}")
        if spec is not None:
            layers.append((path, layer, base, spec, [s for inner, s in switches.items() if inner.startswith(path + ".")]))
    offloaded = {path.rpartition(".")[0] for path, *_, held in layers if held}
    stacks = {}
    for path, layer, base, spec, held in layers:
        if len(held) > 1 or not held and path.rpartition(".")[0] not in offloaded:
            continue
        if base not in _WIDE_CLASSES:
            _WIDE_CLASSES[base] = type(base.__name__, (_WideLayer, base), {
                "_wide_axes": spec[0], "_wide_masks": staticmethod(spec[1]) if callable(spec[1]) else spec[1], "_wide_signature": inspect.signature(base.__call__),
                "_wide_steps": spec[2] if len(spec) > 2 else None,
            })
        layer.__class__ = _WIDE_CLASSES[base]
        object.__setattr__(layer, "_offload_switch", held[0] if held else None)
        engram = getattr(layer, "engram", None)
        if spec[2:] == (_DeepseekV41Steps,) and engram is not None and not isinstance(engram, _SteppedEngram):
            kind = type(engram)
            if kind not in _STEPPED_CLASSES:
                _STEPPED_CLASSES[kind] = type(kind.__name__, (_SteppedEngram, kind), {})
            engram.__class__ = _STEPPED_CLASSES[kind]
            owner = modules[path.rpartition(".")[0].rpartition(".")[0]]
            if not isinstance(owner, _EngramSteps):
                kind = type(owner)
                if kind not in _STEPPED_CLASSES:
                    _STEPPED_CLASSES[kind] = type(kind.__name__, (_EngramSteps, kind), {})
                owner.__class__ = _STEPPED_CLASSES[kind]
        parent, _, index = path.rpartition(".")
        if held and index.isdigit():
            stacks.setdefault(parent, []).append((int(index), held[0]))
    for stack in stacks.values():
        stack.sort(key = lambda item: item[0])
        for (_, switch), (_, following) in zip(stack, stack[1:]):
            object.__setattr__(switch, "_next", following)


def _decode_block(glu, x):
    """Whether the stock call takes mlx-vlm's decode-block path (from 0.7.1; none before)."""
    if type(glu).__module__ != "mlx_vlm.models.switch_layers":
        return False
    size = getattr(sys.modules[type(glu).__module__], "DECODE_BLOCK_SIZE", 0)
    return not glu.training and x.ndim == 3 and 1 < x.shape[1] <= size


def expert_sites(model):
    """``(path, module)`` of every ``SwitchGLU`` of quantized experts, and ``PackedExperts``, in ``model``."""
    for path, module in model.named_modules():
        if type(module).__name__ == "PackedExperts" or (type(module).__name__ in _SWITCH_GLUS and all(
            type(getattr(module, name, None)).__name__ == "QuantizedSwitchLinear" for name in _PROJECTIONS
        )):
            yield path, module


def _expert_count(glu):
    return getattr(glu, _projections_of(glu)[0])["weight"].shape[0]


def _top_k(model, path):
    parent = model
    for key in path.split(".")[:-1]:
        parent = parent[int(key)] if isinstance(parent, list) else parent[key]
    # On the MoE block, or on its router (GLM-5, DeepSeek V4).
    for holder in (parent, getattr(parent, "gate", None)):
        for name in ("top_k", "topk", "num_experts_per_tok", "n_activated_experts", "experts_per_token"):
            value = getattr(holder, name, None)
            if isinstance(value, int):
                return value
    return None


def _expert_tensors(store, path, projection, name, expected):
    """(names, None) of apart-stored experts; (None, reason) on mismatch; None if absent."""
    if not path.endswith(".switch_mlp"):
        return None
    base = path[:-len("switch_mlp")] + "experts."
    for key in (projection, _REFERENCE_NAMES[projection]):
        names = [_checkpoint_name(store, f"{base}{expert}.{key}.{name}") for expert in range(expected.shape[0])]
        if None not in names:
            break
    else:
        return None
    for tensor in names:
        _, dtype, shape, _ = store.specs[tensor]
        if dtype not in _DTYPES or shape != tuple(expected.shape[1:]) or _DTYPES[dtype][1] != expected.dtype:
            return None, (
                f"{tensor} is {dtype} {list(shape)} in the checkpoint, "
                f"{expected.dtype} {list(expected.shape[1:])} an expert in the model"
            )
    return names, None


def _expert_fields(model, store, path, glu, cast_for):
    """``(fields, top_k)`` of a ``SwitchGLU`` whose experts can be read from disk, or why not."""
    top_k = _top_k(model, path)
    if top_k is None:
        return None, None, "its routing top-k is unknown"
    fields = []
    for projection in _projections_of(glu):
        linear = getattr(glu, projection)
        parts = getattr(linear, "parts", 1)
        if getattr(linear, "global_scale", None) is not None:
            return None, None, "its experts have global scales"
        for name in _EXPERT_FIELDS:
            if linear.get(name) is None:
                continue
            parameter = f"{path}.{projection}.{name}"
            expected = linear[name]
            if parts > 1:
                stacked, *inner, width = expected.shape
                expected = types.SimpleNamespace(shape = (stacked // parts, *inner, width * parts), dtype = expected.dtype)
            tensor, reason = _checkpoint_tensor(store, parameter, expected)
            if reason is not None:
                tensor, reason = _expert_tensors(store, path, projection, name, linear[name]) or (tensor, reason)
            if reason is not None:
                return None, None, reason
            field = _Field(store, name, tensor, cast_for(parameter, linear[name].dtype))
            field.parts = parts
            fields.append((projection, name, field))
    return fields, top_k, None


def offloadable(model, model_dir, *, cast_dtype = None):
    """What offload_ple and offload_experts could take from the unevaluated model at the load's cast: bytes, experts
    kept at full offload, and ple / experts, None or why not."""
    cast_for = _cast_rule(model, cast_dtype)
    store = CheckpointTensors(model_dir)
    loaded = lambda array, cast: array.size * (cast or array.dtype).size
    found = {
        "ple_bytes": 0, "expert_bytes": 0, "expert_floor_bytes": 0, "experts_per_layer": 0,
        "expert_layer_bytes": 0, "ple": "the model has no per-layer embedding table",
        "experts": "the model has no stacked quantized routed experts",
    }
    skipped = {"ple": None, "experts": None}
    for path, module in ple_sites(model):
        parts, _, reason = _ple_parts(store, path, module, cast_for)
        if reason is not None:
            skipped["ple"] = skipped["ple"] or reason
            continue
        found["ple_bytes"] += sum(loaded(part[field], casts[field]) for part, (names, casts) in parts for field in names)
    for path, glu in expert_sites(model):
        fields, top_k, reason = _expert_fields(model, store, path, glu, cast_for)
        experts = _expert_count(glu)
        if reason is None and max(8, top_k) >= experts:
            reason = f"its {experts} experts per layer all stay resident"
        if reason is not None:
            skipped["experts"] = skipped["experts"] or reason
            continue
        size = sum(loaded(getattr(glu, projection)[name], field.cast) for projection, name, field in fields)
        found["expert_bytes"] += size
        found["expert_floor_bytes"] += size * max(8, top_k) // experts
        found["experts_per_layer"] = max(found["experts_per_layer"], experts)
        found["expert_layer_bytes"] = max(found["expert_layer_bytes"], size)
    for key, size in (("ple", "ple_bytes"), ("experts", "expert_bytes")):
        found[key] = None if found[size] else skipped[key] or found[key]
    return found


def offload_experts(model, model_dir, fraction, *, cast_dtype = None):
    """Offloads quantized SwitchGLU; run before any evaluation; slots at least max(8, top_k)."""
    cast_for = _cast_rule(model, cast_dtype)
    store = CheckpointTensors(model_dir)
    report = {"layers": 0, "on_disk_bytes": 0, "resident_bytes": 0, "skipped": []}
    replaced = {}
    for path, glu in list(expert_sites(model)):
        experts = _expert_count(glu)
        fields, top_k, reason = _expert_fields(model, store, path, glu, cast_for)
        if reason is not None:
            report["skipped"].append((path, reason))
            continue
        capacity = max(8, top_k, experts - math.ceil(experts * fraction - 1e-9))
        if capacity >= experts:
            report["skipped"].append((path, f"{experts} experts fit in {capacity} slots"))
            continue
        slots = _ExpertSlots(fields, experts, capacity, _SCORE_DECAYS.get(type(glu).__name__, (_SCORE_DECAY, _SCORE_DECAY_EVERY)))
        stock = copy.copy(glu)
        for projection in _projections_of(glu):
            arrays = {name: slots.arrays[p, name] for p, name, _ in fields if p == projection}
            setattr(stock, projection, _slot_projection(getattr(glu, projection), arrays, experts))
        slots.store = store
        replacement = (OffloadPackedExperts if type(glu).__name__ == "PackedExperts" else OffloadSwitchGLU)(stock, slots, experts)
        replacement.train(glu.training)
        _replace_module(model, path, replacement)
        replaced[path] = replacement
        on_disk, resident = replacement.offload_bytes()
        report["layers"] += 1
        report["on_disk_bytes"] += on_disk
        report["resident_bytes"] += resident
    _widen_layers(model, replaced)
    return report


OFFLOAD_CONTEXT_STEP = 256
_PLE_TENSOR = re.compile(r"\.embed_tokens_per_layer\.|\.ngram_embedding\.(?:shards\.|shard_)?\d+\.")
# Tables mlx-vlm always reads row by row from the checkpoint, never resident: DeepSeek V4.1's Engram.
_MAPPED_TENSORS = (".engram.embed.",)
_EXPERT_TENSOR = re.compile(r"\.(?:switch_mlp|experts)\.(gate_proj|up_proj|down_proj|w1|w2|w3|fc1|fc2)\.(weight|scales|biases|bias|global_scale)$")
_EXPERT_APART = re.compile(r"\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.(weight|scales|biases|bias|global_scale)$")
_FLOAT_BYTES = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}
_NESTED_CONFIGS = ("text_config", "thinker_config", "language_config", "llm_config")
_TOP_K = ("num_experts_per_tok", "top_k", "n_activated_experts", "experts_per_token")
_CACHE_CAP = 1 << 30
# The seen-row bitmaps and read buffers of offloaded PLE tables, and the capped cache.
_PLE_OVERHEAD = (256 << 20) + _CACHE_CAP
PREFILL_STEPS = (2048, 4096, 8192)
# Kept free on top of the estimate (max of 2 GiB and 3%): it is fitted to measured peaks.
SAFETY_MARGIN = (2 << 30, 0.03)
# Disk experts cost ~4x decode at any fraction, so (as llama.cpp's fitter) an unset context shrinks first.
_OFFLOAD_CONTEXT = 8192
_TRANSIENT_RESERVE = 2 << 30


def _text_config(model_dir):
    """The first config, breadth first through the nested text configs, that sizes the decoder."""
    from .loader import _mistral5_params_config

    config = _mistral5_params_config(model_dir)
    if not config:
        with open(os.path.join(model_dir, "config.json")) as stream:
            config = json.load(stream)
    queue = [config]
    while queue:
        current = queue.pop(0)
        if "num_hidden_layers" in current:
            return current
        queue += [current[key] for key in _NESTED_CONFIGS if isinstance(current.get(key), dict)]
    return config.get("text_config") or config


def _tensors(model_dir, dtype_bytes):
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(path, "rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(length))
        for name, spec in header.items():
            if name != "__metadata__":
                start, end = spec["data_offsets"]
                size = end - start
                width = _FLOAT_BYTES.get(spec["dtype"])
                if dtype_bytes and width:
                    size = size // width * dtype_bytes
                yield name, spec["shape"], size


def offload_inventory(model_dir, dtype_bytes = None):
    """offloadable's sizes plus total_bytes, from the safetensors headers alone (floats at dtype_bytes each), to price a
    load first; may count experts a loaded model keeps, never an MTP head's."""
    total = ple = 0
    layers = {}  # prefix -> [bytes, experts, quantized projections, global scales, projections]
    tensors = list(_tensors(model_dir, dtype_bytes))
    fp8_widened_at_load = tuple(n[: -len("weight_scale")] + "shard_" for n, _, _ in tensors
                                if n.endswith(".ngram_embedding.weight_scale"))
    for name, shape, size in tensors:
        if any(part in name for part in _MAPPED_TENSORS):
            continue
        total += size
        if name.startswith(("mtp.", "language_model.mtp.")):
            continue
        if _PLE_TENSOR.search(name):
            ple += 0 if name.startswith(fp8_widened_at_load) else size
            continue
        match = _EXPERT_TENSOR.search(name)
        apart = None if match is not None else _EXPERT_APART.search(name)
        if match is not None or apart is not None:
            layer = layers.setdefault(name[:(match or apart).start()], [0, 0, set(), False, set()])
            layer[0] += size
            projection, field = match.groups() if match is not None else apart.groups()[1:]
            if match is not None and field == "weight":
                layer[1] = shape[0]
            if apart is not None:
                layer[1] = max(layer[1], int(apart.group(1)) + 1)
            layer[4].add(projection)
            if field == "scales":
                layer[2].add(projection)
            layer[3] |= field == "global_scale"
    config = _text_config(model_dir)
    holders = (config, config.get("moe") or {})
    top_k = next((holder[key] for holder in holders for key in _TOP_K if isinstance(holder.get(key), int)), None)
    # Three projections an expert, or Mistral 5's two under omlx's or mlx-vlm's names.
    complete = lambda scaled, stored: len(scaled) == 3 or (scaled == stored and scaled in ({"w1", "w2"}, {"fc1", "fc2"}))
    quantized = [layer[:2] for layer in layers.values() if complete(layer[2], layer[4]) and layer[1] and not layer[3]]
    experts = sum(size for size, _ in quantized)
    floor = sum(size * min(count, max(8, top_k or 0)) // count for size, count in quantized)
    if not layers:
        reason = "the model has no stacked routed experts"
    elif not quantized:
        reason = (
            "its experts have global scales" if any(layer[3] for layer in layers.values())
            else "its routed experts are not quantized"
        )
    elif top_k is None:
        reason = "its routing top-k is unknown"
    elif floor >= experts:
        reason = f"its {max(count for _, count in quantized)} experts per layer all stay resident"
    else:
        reason = None
    return {
        "total_bytes": total,
        "ple_bytes": ple,
        "expert_bytes": experts if reason is None else 0,
        "expert_floor_bytes": floor if reason is None else 0,
        "experts_per_layer": max((count for _, count in quantized), default = 0),
        "expert_layer_bytes": max((size for size, _ in quantized), default = 0) if reason is None else 0,
        "ple": None if ple else "the model has no per-layer embedding table",
        "experts": reason,
    }


def _expert_overhead(inventory):
    """One layer's reads, a slot array's copy a pending computation holds, and the capped cache."""
    return 2 * inventory["expert_layer_bytes"] + _CACHE_CAP


def offload_footprint(inventory, ple, experts):
    """Memory the offloadable PLE tables and experts hold with ple / experts offloaded (None for off), working memory included; other weights are unchanged."""
    ple_bytes = inventory["ple_bytes"] if inventory["ple"] is None else 0
    held = ple_bytes * (1 - (ple or 0))
    working = _PLE_OVERHEAD if ple and ple_bytes else 0
    if experts and inventory["expert_bytes"]:
        kept = max(inventory["expert_floor_bytes"], inventory["expert_bytes"] * (1 - experts))
        working += _expert_overhead(inventory)
        if ple and ple_bytes:
            working -= _CACHE_CAP
        return held + kept + working
    return held + inventory["expert_bytes"] + working


def context_bytes(model_dir, tokens, prefill_step = PREFILL_STEPS[0], dtype_bytes = 2):
    """Context bytes from config: attention KV cache doubled (with transients), prefill logits, a
    reserve; fitted above Qwen3.8-Flash-Next's peaks (13.7 GiB over weights at 262K tokens)."""
    config = _text_config(model_dir)
    layers = config.get("num_hidden_layers", 0)
    types = config.get("layer_types")
    pattern = config.get("hybrid_layer_pattern")
    if not types and isinstance(pattern, str):  # Mistral 5: M is linear, * is full; MiMo's pattern is a list.
        types = ["linear_attention" if mixer == "M" else "full_attention" for mixer in re.findall(r"[M*]", pattern)]
    if not types:
        interval = config.get("full_attention_interval")
        types = ["full_attention" if not interval or (i + 1) % interval == 0 else "linear_attention" for i in range(layers)]
    heads = config.get("num_key_value_heads") or config.get("num_attention_heads", 0)
    head_dim = config.get("head_dim") or config.get("hidden_size", 0) // max(1, config.get("num_attention_heads", 1))
    if not (types and heads and head_dim):
        raise ValueError("Unsloth: this model's config does not size its attention, so its context cannot be priced.")
    window = config.get("sliding_window") or tokens
    held = sum(tokens if kind == "full_attention" else min(tokens, window) for kind in types if "attention" in kind and kind != "linear_attention")
    index_dim = 0
    if isinstance(pattern, str):  # Mistral 5 also caches its sparse attention's index keys.
        index_dim = config.get("index_head_dim") or config["dsa"]["head_dim"]
    return 2 * (2 * heads * head_dim + index_dim) * dtype_bytes * held + 4 * prefill_step * config.get("vocab_size", 0) + _TRANSIENT_RESERVE


def _largest_context(cost, limit, low, high):
    """The largest context in ``[low, high]`` costing at most ``limit``, or ``None``."""
    if cost(low) > limit:
        return None
    if cost(high) <= limit:
        return high
    lo, hi = 0, (high - low) // OFFLOAD_CONTEXT_STEP
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(low + mid * OFFLOAD_CONTEXT_STEP) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return low + lo * OFFLOAD_CONTEXT_STEP


def _offload_room(budget, resident):
    return min(budget - SAFETY_MARGIN[0], budget / (1 + SAFETY_MARGIN[1])) - resident


def prefill_step_limit(*, budget, resident, inventory, context_cost, context, ple, experts):
    """Largest fitting prefill width at fixed residency; widths beyond the context cannot add prompt rows."""
    weights = resident + offload_footprint(inventory, ple, experts)
    room = _offload_room(budget, weights)
    if context_cost(context, 0) > room:
        return None
    low, high = 0, max(context, PREFILL_STEPS[-1])
    while low < high:
        middle = (low + high + 1) // 2
        if context_cost(context, middle) <= room:
            low = middle
        else:
            high = middle - 1
    return low


def plan_offload(
    *,
    budget,
    resident,
    inventory,
    context_cost,
    ceiling,
    minimum = 4096,
    context = None,
    prefill_step = None,
    offload = "auto",
):
    """Context gets at most half of leftover budget less SAFETY_MARGIN, more only to hit minimum; least offload that
    fits (none, PLE, experts); experts only if _OFFLOAD_CONTEXT tokens do not fit; re-read per prefill step, so
    fewest offloaded bytes per prompt token; non-auto parts kept; None if none fit."""
    offload = offload_setting(offload)
    ple_offload, expert_offload = offload["ple"], offload["experts"]
    ple_bytes = inventory["ple_bytes"] if inventory["ple"] is None else 0
    expert_bytes, floor = inventory["expert_bytes"], inventory["expert_floor_bytes"]
    per_layer = inventory["experts_per_layer"]
    room = _offload_room(budget, resident)
    nothing = {"ple": None, "experts": None, "context": None, "prefill_step": None}

    def footprint(ple, experts):
        return offload_footprint(inventory, ple, experts)

    ple_choices = [ple_offload] if ple_offload != "auto" else ([None, 1.0] if ple_bytes else [None])
    expert_auto = expert_offload == "auto" and expert_bytes > 0
    expert_fixed = None if expert_offload == "auto" else expert_offload

    def choose(weights_room):
        for ple in ple_choices:
            if footprint(ple, expert_fixed) <= weights_room:
                return ple, expert_fixed
        if not expert_auto:
            return None
        ple = ple_choices[-1]
        keep = weights_room - footprint(ple, 1.0) + floor
        kept = min(per_layer, int(keep * per_layer // expert_bytes)) if keep > 0 else 0
        if kept * expert_bytes // per_layer < floor:
            return None
        return ple, (per_layer - kept) / per_layer

    first = prefill_step or PREFILL_STEPS[0]
    if context is None:
        target = _largest_context(lambda t: context_cost(t, first), room / 2, minimum, ceiling) or minimum
        if choose(room - context_cost(target, first)) is None:
            smallest = footprint(ple_choices[-1], 1.0 if expert_auto else expert_fixed)
            target = _largest_context(lambda t: context_cost(t, first), room - smallest, minimum, ceiling)
            if target is None:
                return nothing
    else:
        target = context
    chosen = choose(room - context_cost(target, first))
    if chosen is None:
        return nothing
    if context is None and expert_auto and chosen[1]:
        useful = min(max(minimum, _OFFLOAD_CONTEXT), ceiling)
        at_useful = choose(room - context_cost(useful, first))
        if at_useful is not None:
            chosen, target = at_useful, useful
    step = first
    if prefill_step is None and chosen[1]:
        # Offloaded expert bytes re-read per prompt token; disk speed scales every step alike.
        def per_token(candidate):
            return expert_bytes * candidate[1][1] / candidate[0] if candidate[1] and candidate[1][1] else 0

        best = (first, chosen)
        for candidate_step in PREFILL_STEPS[1:]:
            if candidate_step > target:
                break
            candidate = choose(room - context_cost(target, candidate_step))
            if candidate is not None and per_token((candidate_step, candidate)) < per_token(best):
                best = (candidate_step, candidate)
        step, chosen = best
    ple, experts = chosen
    if context is not None:
        return {"ple": ple, "experts": experts, "context": context, "prefill_step": step}
    fitted = _largest_context(lambda t: context_cost(t, step), room - footprint(ple, experts), target, ceiling)
    return {"ple": ple, "experts": experts, "context": fitted or target, "prefill_step": step}
