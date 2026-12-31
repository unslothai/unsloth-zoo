# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Private AppleNeuralEngine runtime: undocumented, may change per macOS."""

import collections
import concurrent.futures
import ctypes
import ctypes.util
import functools
import json
import logging
import math
import os
import platform
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
import weakref
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ._memory import (_BANKS, _BANK_LOCK, _PRESSURE_CRITICAL, _PRESSURE_WARN, _WIRED_FACTOR,
                      _pressure_level, _vm_statistics, _working_set)

__all__ = ["AneError", "available", "Surface", "Program", "Blob", "Function",
           "AnePrefillStatus", "prepare_ane_prefill", "release_ane_prefill", "ane_prefill_mlp"]

_FRAMEWORK = "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine"
_QOS = 21  # user-interactive
_COMPILE_TRIES = 5
_WEIGHT_FILE = "@model_path/weights/weight.bin"


class AneError(RuntimeError):
    pass


class _Runtime:
    """ctypes bindings to the Objective-C runtime, IOSurface and the private framework."""

    def __init__(self):
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
        objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
        self.objc = objc
        self.send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        surface = ctypes.CDLL("/System/Library/Frameworks/IOSurface.framework/IOSurface")
        surface.IOSurfaceCreate.restype = ctypes.c_void_p
        surface.IOSurfaceCreate.argtypes = [ctypes.c_void_p]
        surface.IOSurfaceGetBaseAddress.restype = ctypes.c_void_p
        surface.IOSurfaceGetBaseAddress.argtypes = [ctypes.c_void_p]
        self.surface = surface
        foundation = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        foundation.CFRelease.argtypes = [ctypes.c_void_p]
        self.cf_release = foundation.CFRelease
        ctypes.CDLL(_FRAMEWORK)
        self._prototypes = {}
        self._selectors = {}

    def cls(self, name):
        found = self.objc.objc_getClass(name.encode())
        if not found:
            raise AneError(f"the AppleNeuralEngine runtime has no class {name}")
        return found

    # A call is cast to its exact prototype: arm64 passes variadic arguments differently.
    def call(self, receiver, selector, *args, restype = ctypes.c_void_p, argtypes = None):
        argtypes = tuple(argtypes) if argtypes is not None else (ctypes.c_void_p,) * len(args)
        function = self._prototypes.get((restype, argtypes))
        if function is None:
            function = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(self.send)
            self._prototypes[(restype, argtypes)] = function
        sel = self._selectors.get(selector)
        if sel is None:
            sel = self._selectors[selector] = self.objc.sel_registerName(selector.encode())
        return function(receiver, sel, *args)

    def pool(self):
        return _Pool(self.objc)

    def string(self, text):
        return self.call(self.cls("NSString"), "stringWithUTF8String:", text.encode(), argtypes = [ctypes.c_char_p])

    def number(self, value):
        return self.call(self.cls("NSNumber"), "numberWithUnsignedLongLong:", value, argtypes = [ctypes.c_ulonglong])

    def data(self, payload):
        return self.call(self.cls("NSData"), "dataWithBytes:length:", payload, len(payload),
                         argtypes = [ctypes.c_char_p, ctypes.c_ulong])

    def dictionary(self, pairs):
        keys = (ctypes.c_void_p * len(pairs))(*(k for k, _ in pairs))
        values = (ctypes.c_void_p * len(pairs))(*(v for _, v in pairs))
        return self.call(self.cls("NSDictionary"), "dictionaryWithObjects:forKeys:count:", values, keys, len(pairs),
                         argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong])

    def array(self, items):
        values = (ctypes.c_void_p * len(items))(*items)
        return self.call(self.cls("NSArray"), "arrayWithObjects:count:", values, len(items),
                         argtypes = [ctypes.c_void_p, ctypes.c_ulong])

    def text(self, obj):
        if not obj:
            return "no error object"
        described = self.call(obj, "description")
        return ctypes.string_at(self.call(described, "UTF8String")).decode(errors = "replace")

    def retain(self, obj):
        return self.call(obj, "retain")

    def release(self, obj):
        self.call(obj, "release", restype = None)


class _Pool:
    def __init__(self, objc):
        self.objc = objc

    def __enter__(self):
        self.token = self.objc.objc_autoreleasePoolPush()

    def __exit__(self, *exc):
        self.objc.objc_autoreleasePoolPop(self.token)


@functools.cache
def _runtime():
    return _Runtime()


@functools.cache
def available():
    """True when the private runtime loads and reports a Neural Engine."""
    if sys.platform != "darwin":   # the framework lives in the dyld shared cache, not at its path on disk
        return False
    try:
        rt = _runtime()
        for name in ("_ANEInMemoryModelDescriptor", "_ANEInMemoryModel", "_ANERequest", "_ANEIOSurfaceObject"):
            rt.cls(name)
        return bool(rt.call(rt.cls("_ANEDeviceInfo"), "hasANE", restype = ctypes.c_bool))
    except (OSError, AneError):
        return False


class Surface:
    """An IOSurface the Neural Engine reads or writes, mapped into this process."""

    def __init__(self, nbytes, *, layout = None):
        rt = _runtime()
        self.nbytes = -(-nbytes // 16384) * 16384
        with rt.pool():
            keys = ("kIOSurfaceWidth", "kIOSurfaceHeight", "kIOSurfaceBytesPerElement", "kIOSurfaceBytesPerRow",
                    "kIOSurfaceAllocSize", "kIOSurfacePixelFormat")
            values = (*layout[:4], self.nbytes, layout[4]) if layout else (self.nbytes, 1, 1, self.nbytes, self.nbytes, 0)
            properties = rt.dictionary([(ctypes.c_void_p.in_dll(rt.surface, key).value, rt.number(value))
                                        for key, value in zip(keys, values)])
            self.ref = rt.surface.IOSurfaceCreate(properties)
            if not self.ref:
                raise AneError(f"IOSurfaceCreate failed for {self.nbytes} bytes")
            self.base = rt.surface.IOSurfaceGetBaseAddress(self.ref)
            self.handle = rt.retain(rt.call(rt.cls("_ANEIOSurfaceObject"), "objectWithIOSurface:", self.ref))
        self._finalizer = weakref.finalize(self, _free_surface, self.handle, self.ref)

    def array(self, dtype, shape):
        """A numpy view of the surface's memory; valid while this Surface is alive."""
        count = int(np.prod(shape))
        nbytes = np.dtype(dtype).itemsize * count
        if nbytes > self.nbytes:
            raise ValueError(f"{shape} {dtype} needs {nbytes} bytes, the surface holds {self.nbytes}")
        return np.frombuffer((ctypes.c_char * nbytes).from_address(self.base), dtype, count).reshape(shape)

    def write(self, source):
        """Copy a C-contiguous buffer (numpy, or an evaluated `mx.array` through `np.asarray`) to the surface."""
        source = np.asarray(source)
        if not source.flags.c_contiguous or source.nbytes > self.nbytes:
            raise ValueError("the source must be C-contiguous and fit the surface")
        ctypes.memmove(self.base, source.ctypes.data, source.nbytes)


def _free_surface(handle, ref):
    rt = _runtime()
    rt.release(handle)
    rt.cf_release(ref)


class Program:
    """Runtime stages the program under $TMPDIR while loaded, so its directory lives until close()."""

    def __init__(self, mil, weights):
        rt = _runtime()
        if not available():
            raise AneError("no Neural Engine runtime on this machine")
        started = time.perf_counter()
        with rt.pool():
            files = rt.dictionary([(rt.string(_WEIGHT_FILE), rt.dictionary([
                (rt.string("offset"), rt.number(0)), (rt.string("data"), rt.data(weights))]))])
            descriptor = rt.call(rt.cls("_ANEInMemoryModelDescriptor"), "modelWithMILText:weights:optionsPlist:",
                                 rt.data(mil.encode()), files, None)
            model = descriptor and rt.call(rt.cls("_ANEInMemoryModel"), "inMemoryModelWithDescriptor:", descriptor)
            if not model:
                raise AneError("the runtime rejected the program description")
            identifier = ctypes.string_at(rt.call(rt.call(model, "hexStringIdentifier"), "UTF8String")).decode()
            self.directory = os.path.join(os.environ.get("TMPDIR", "/tmp"), identifier)
            # Shared by identical programs; each marks it, and the last one removes it.
            with _directory_lock(self.directory):
                self.cached = self._compiled(model)
                self.marker = self._mark() if self.cached else self._compile(model, mil, weights)
            try:
                self._invoke(model, "loadWithQoS:options:error:", "load")
            except BaseException:
                if self.marker is not None:
                    with _directory_lock(self.directory):
                        _release_directory(self.directory, self.marker)
                raise
            self.model = rt.retain(model)
        self.seconds = time.perf_counter() - started
        self._finalizer = weakref.finalize(self, _unload, self.model, self.directory, self.marker)

    @staticmethod
    def _compiled(model):
        return bool(_runtime().call(model, "compiledModelExists", restype = ctypes.c_bool))

    def _mark(self):
        """This program's owner marker in its directory. Called with the lock held."""
        marker = os.path.join(self.directory, f".unsloth-{os.getpid()}-{id(self)}")
        os.makedirs(os.path.join(self.directory, "weights"), exist_ok = True)
        open(marker, "w").close()
        return marker

    def _compile(self, model, mil, weights):
        """Stage the sources, compile and drop them; returns this program's owner marker. Called with the lock held."""
        marker = self._mark()
        sources = (os.path.join(self.directory, "model.mil"), os.path.join(self.directory, "weights", "weight.bin"))
        try:
            with open(sources[0], "w") as file:
                file.write(mil)
            with open(sources[1], "wb") as file:
                file.write(weights)
            self._invoke(model, "compileWithQoS:options:error:", "compile")
        except BaseException:
            _release_directory(self.directory, marker)
            raise
        for source in sources:
            os.remove(source)
        return marker

    @staticmethod
    def _invoke(model, selector, what):
        rt = _runtime()
        for attempt in range(_COMPILE_TRIES):
            error = ctypes.c_void_p()
            if rt.call(model, selector, _QOS, rt.dictionary([]), ctypes.byref(error), restype = ctypes.c_bool,
                       argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]):
                return
            message = rt.text(error.value)
            # The compiler fails some programs nondeterministically; the same program builds on a retry.
            if "Compiler internal error" not in message and attempt:
                break
            time.sleep(0.2)
        raise AneError(f"{what} failed: {message}")

    def request(self, inputs, outputs, procedure = 0):
        """A reusable request binding `inputs` and `outputs` (Surfaces) to procedure `procedure`'s tensors in order."""
        return _Request(self, inputs, outputs, procedure)

    def close(self):
        self._finalizer()


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


@contextmanager
def _directory_lock(directory):
    import fcntl  # POSIX only; importing at module level breaks `unsloth_zoo.mlx.inference` on Windows

    # O_NOFOLLOW and no truncation: the lock sits in TMPDIR, which may be the shared /tmp.
    fd = os.open(f"{directory}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _release_directory(directory, marker):
    """Drop `marker`; remove the directory once no live process marks it. Called with its lock held."""
    try:
        os.remove(marker)
        owners = [name for name in os.listdir(directory) if name.startswith(".unsloth-")]
    except OSError:
        return
    if not any(_alive(int(name.split("-")[1])) for name in owners):
        shutil.rmtree(directory, ignore_errors = True)


def _unload(model, directory, marker):
    rt = _runtime()
    error = ctypes.c_void_p()
    with rt.pool():
        rt.call(model, "unloadWithQoS:error:", _QOS, ctypes.byref(error), restype = ctypes.c_bool,
                argtypes = [ctypes.c_uint, ctypes.c_void_p])
    rt.release(model)
    if marker is not None:
        with _directory_lock(directory):
            _release_directory(directory, marker)


class _Request:
    def __init__(self, program, inputs, outputs, procedure = 0):
        rt = _runtime()
        self.program, self.surfaces = program, (tuple(inputs), tuple(outputs))  # kept alive with the request
        with rt.pool():
            # Each procedure's tensors are numbered among all of the program's: its own start after the earlier ones'.
            model = rt.call(program.model, "model")
            first = [rt.call(rt.call(model, f"{kind}SymbolIndicesForProcedureIndex:", procedure,
                                     argtypes = [ctypes.c_uint]), "firstIndex", restype = ctypes.c_ulong)
                     for kind in ("input", "output")]
            request = rt.call(
                rt.cls("_ANERequest"),
                "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:",
                rt.array([s.handle for s in inputs]), rt.array([rt.number(first[0] + i) for i in range(len(inputs))]),
                rt.array([s.handle for s in outputs]), rt.array([rt.number(first[1] + i) for i in range(len(outputs))]),
                None, None, rt.number(procedure))
            if not request:
                raise AneError("the runtime rejected the request")
            self.handle = rt.retain(request)
        self._finalizer = weakref.finalize(self, rt.release, self.handle)

    def run(self):
        """Evaluate once, blocking until the outputs are written. ctypes drops the GIL for the call."""
        rt = _runtime()
        error = ctypes.c_void_p()
        with rt.pool():
            ok = rt.call(self.program.model, "evaluateWithQoS:options:request:error:", _QOS, rt.dictionary([]),
                         self.handle, ctypes.byref(error), restype = ctypes.c_bool,
                         argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])
            if not ok:
                raise AneError(f"evaluate failed: {rt.text(error.value)}")


class Blob:
    """A program's weight file: a 64-byte header, then each tensor after its own 64-byte header, 64-byte aligned."""

    def __init__(self):
        header = bytearray(64)
        header[0], header[4] = 1, 2
        self.chunks, self.size = [bytes(header)], 64

    def add(self, array):
        """Append a tensor; returns the offset a MIL BLOBFILE reference names."""
        payload = np.ascontiguousarray(array).tobytes()
        offset, pad = self.size, -len(payload) % 64
        self.chunks += [struct.pack("<IIQQ", 0xDEADBEEF, 1, len(payload), offset + 64) + bytes(40), payload, bytes(pad)]
        self.size += 64 + len(payload) + pad
        return offset

    def bytes(self):
        return b"".join(self.chunks)


def _shape(*dims):
    return ", ".join(map(str, dims))


class Function:
    """Builds one MIL function: values are named in order of definition and typed fp16 unless stated."""

    def __init__(self, name, **inputs):
        self.name, self.inputs, self.lines, self.count = name, inputs, [], 0

    def value(self, type_, expression):
        self.count += 1
        name = f"v{self.count}"
        tag = 'name=string("%s")' % name
        self.lines.append(f"    {type_} {name} = {expression.format(name = tag)};")
        return name

    def const(self, type_, literal):
        return self.value(type_, f"const()[{{name}}, val={type_}({literal})]")

    def op(self, op, shape, **operands):
        args = ", ".join(f"{key}={value}" for key, value in operands.items())
        return self.value(f"tensor<fp16, [{_shape(*shape)}]>", f"{op}({args})[{{name}}]")

    def int8_weight(self, rows, cols, codes_at, scales_at):
        """A [rows, cols, 1, 1] fp16 weight stored as int8 `codes` with one fp16 scale per row."""
        return self.value(
            f"tensor<fp16, [{_shape(rows, cols, 1, 1)}]>",
            "constexpr_affine_dequantize()[axis=int32(0), {name}, "
            f"quantized_data=tensor<int8, [{_shape(rows, cols, 1, 1)}]>(BLOBFILE(path=string(\"{_WEIGHT_FILE}\"), "
            f"offset=uint64({codes_at}))), scale=tensor<fp16, [{rows}]>(BLOBFILE(path=string(\"{_WEIGHT_FILE}\"), "
            f"offset=uint64({scales_at}))), zero_point=int8(0)]")

    def conv1x1(self, x, weight, channels, rows):
        """`weight @ x` for x laid out [1, in_channels, 1, rows]."""
        if not hasattr(self, "_conv"):
            self._conv = dict(
                dilations = self.const("tensor<int32, [2]>", "[1, 1]"), groups = self.const("int32", "1"),
                pad = self.const("tensor<int32, [4]>", "[0, 0, 0, 0]"), pad_type = self.const("string", '"valid"'),
                strides = self.const("tensor<int32, [2]>", "[1, 1]"))
        return self.op("conv", (1, channels, 1, rows), **self._conv, weight = weight, x = x)

    def slice_channels(self, x, start, channels, rows):
        begin = self.const("tensor<int32, [4]>", f"[0, {start}, 0, 0]")
        size = self.const("tensor<int32, [4]>", f"[1, {channels}, 1, {rows}]")
        return self.op("slice_by_size", (1, channels, 1, rows), x = x, begin = begin, size = size)

    def function(self, outputs):
        arguments = ", ".join(f"{type_} {name}" for name, type_ in self.inputs.items())
        return (f"  func {self.name}<ios18>({arguments}) {{\n" + "\n".join(self.lines) +
                f"\n  }} -> ({', '.join(outputs)});\n")

    def program(self, outputs):
        return mil_program([self.function(outputs)])


def mil_program(functions):
    """A program of several functions; a request selects one by its index, its procedure."""
    return ('program(1.3)\n[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, '
            '{"coremlc-version", "3505.4.1"}})]\n{\n' + "".join(functions) + "}\n")


logger = logging.getLogger(__name__)

OPT_IN = "UNSLOTH_MLX_ANE_PREFILL"
_TILE = 2048
_ALIGN = 128            # channel granularity of the split
_DOWN_SLAB = 4608       # widest down-projection K the Neural Engine runs at full rate
_ACT_SCALE = 1 / 16     # keeps the fp16 activation and its down projection in range
_MIN_GAIN = 0.05        # below this the split is not worth its approximation
_WATCHDOG = 5.0         # seconds a Neural Engine evaluation may take before the split is abandoned
_MEMORY_SHARE = 0.5     # of the memory the model leaves free; the rest stays for the KV cache and activations
_BANK_BYTES = 2 << 30   # int8 weights per program; 1-4 GB banks load on M3 Max, and 2 GB ones on M5 Pro
_STATE = "_unsloth_ane_split"
_PREPARED = "_unsloth_ane_status"   # the model's last prepare
_DECISION = "_unsloth_ane_prefill_scope"   # (depth, the outermost scope's decision)
_CACHE_VERSION = 3      # bump when what calibration times changes, so older entries are not reused
_CACHE_PATH = os.path.join(os.path.expanduser("~"), ".cache", "unsloth", "mlx_ane_prefill.json")
_LOCK = threading.RLock()
_CLASSES = {}
_ABANDONED = []


class AnePrefillStatus(NamedTuple):
    layers: int
    share: float = 0.0
    gpu_ms: float = 0.0
    split_ms: float = 0.0
    seconds: float = 0.0
    reason: str = ""
    # System wired memory each program load added, over its int8 weight bytes (median); noisy, so only reported.
    wired_factor: float = 0.0
    code: str = ""


class AnePrefillAvailability(NamedTuple):
    available: bool
    reason: str
    layers: int   # MLPs the split takes: eligible ones before a prepare (approximate from a checkpoint), attached after

    def __bool__(self):
        return self.available


class _Worker:
    """The thread Neural Engine evaluations run on; a daemon, so a hung evaluation cannot hold up interpreter exit."""

    def __init__(self):
        self.jobs = queue.SimpleQueue()
        threading.Thread(target = self._serve, name = "unsloth-ane", daemon = True).start()

    def _serve(self):
        while True:
            function, future = self.jobs.get()
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(function())
                except BaseException as error:
                    future.set_exception(error)
            del function, future   # a finished job would otherwise keep its program loaded until the next one

    def run(self, function):
        """`function()` on the worker; raises `concurrent.futures.TimeoutError` after the watchdog."""
        future = concurrent.futures.Future()
        self.jobs.put((function, future))
        return future.result(timeout = _WATCHDOG)


@functools.cache
def _worker():
    return _Worker()


def _projections(mlp):
    return tuple(getattr(mlp, name, None) for name in ("gate_proj", "up_proj", "down_proj"))


def _logical_shape(p):
    from . import repack

    if (record := repack.read_record(p)) is not None:
        return record.shape[:2]

    with repack.read_repacked(p) as owner:
        if owner is not None:
            return owner.logical_shape
    return p.weight.shape[0], p.scales.shape[1] * p.group_size


def _dtype(p):
    from . import repack

    if (record := repack.read_record(p)) is not None:
        return record.shape[2]

    with repack.read_repacked(p) as owner:
        return owner.dtype if owner is not None else p.scales.dtype


def _eligible(mlp):
    from .repack import RepackedRecordLinear

    gate, up, down = _projections(mlp)
    # Subclasses too: the dense-prefill and NAX scopes swap the projections' classes while they are entered.
    if mlp.training or not all(isinstance(p, (nn.QuantizedLinear, RepackedRecordLinear)) for p in (gate, up, down)):
        return False
    if any("bias" in p or getattr(p, "mode", "affine") != "affine" for p in (gate, up, down)):
        return False
    # Bits may differ (mixed-precision checkpoints raise single projections): each is requantized on its own.
    if len({p.group_size for p in (gate, up, down)}) != 1:
        return False
    channels, hidden = _logical_shape(gate)
    return (_logical_shape(up)[0] == channels and _logical_shape(down) == (hidden, channels) and channels % _ALIGN == 0)


def _bits(mlp):
    return tuple(p.bits for p in _projections(mlp))


def _mlp_shape(mlp):
    gate = _projections(mlp)[0]
    return _logical_shape(gate)[::-1]


def _computes_swiglu(mlp):
    """The module's own call is exactly down(silu(gate(x)) * up(x)), checked bit for bit on its own projections."""
    gate, up, down = _projections(mlp)
    x = mx.random.normal((1, 8, _logical_shape(gate)[1]), key = mx.random.key(0)).astype(_dtype(gate))
    return mx.array_equal(mlp(x), down(nn.silu(gate(x)) * up(x))).item()


def _dequantized(source, rows = None, columns = None):
    _, weight = source
    group, bits = weight.group_size, weight.bits
    rows = slice(0, weight.arrays[0].shape[0]) if rows is None else rows
    if weight.encoding is not None:
        from .repack import repacked_dequantize_slice

        tile, = weight.arrays
        if columns is None:
            k = tile.size * tile.itemsize // (tile.shape[0] * (group * bits // 8 + 4)) * group
            columns = slice(0, k)
        if weight.simd:
            from . import matmul

            words = matmul._LaneRecord(bits, group).words
            start = rows.start // 32
            first = columns.start // group
            pages = tile.reshape(tile.shape[0] // 32, -1, 32 * words)[start:-(-rows.stop // 32), first:-(-columns.stop // group)]
            slab = pages.reshape(pages.shape[0] * 32, -1, *tile.shape[2:])
            dense, = matmul.simd_record_unpack(slab, bits, group, dense=True)
            return dense[rows.start % 32:rows.stop - start * 32, columns.start % group:columns.stop - first * group].astype(mx.float32)
        return repacked_dequantize_slice(tile, group, bits, weight.encoding, weight.dtype, rows, columns).astype(mx.float32)
    w, s, b = weight.arrays
    columns = slice(0, s.shape[1] * group) if columns is None else columns
    first, last = columns.start // group, -(-columns.stop // group)
    w = w[rows, first * group * bits // 32:last * group * bits // 32]
    dequantized = mx.dequantize(w, s[rows, first:last], b[rows, first:last], group_size = group, bits = bits)
    return dequantized[:, columns.start - first * group:columns.stop - first * group].astype(mx.float32)


@mx.compile
def _int8_rows(w):
    scales = mx.maximum(mx.abs(w).max(axis = 1), 1e-8) / 127
    codes = mx.clip(mx.round(w / scales[:, None]), -127, 127).astype(mx.int8)
    return codes, scales.astype(mx.float16)


def _down_slabs(k):
    return next(n for n in range(1, k // _ALIGN + 1) if k % n == 0 and k // n <= _DOWN_SLAB)


def _rotate(x):
    # Spread outliers before int8 quantization. Apply the same orthogonal blocks to both operands.
    n = x.shape[-1]
    return mx.hadamard_transform(x.reshape(-1, min(1024, n & -n))).reshape(x.shape)


def _bank_program(layers, tile, sources, short = False):
    blob = Blob()

    def weight(w):
        codes, scales = _int8_rows(w)
        mx.eval(codes, scales)
        return (*codes.shape, blob.add(codes), blob.add(scales))

    procedures, halves = [], []
    for i, ((_, k), (gate, up, down)) in enumerate(zip(layers, sources)):
        hidden = down[1].arrays[0].shape[0]
        top = weight(mx.concatenate([_rotate(_dequantized(part, rows = slice(0, k))) for part in (gate, up)]))
        width = k // _down_slabs(k)
        bottom = [weight(_dequantized(down, columns = slice(j, j + width))) for j in range(0, k, width)]
        procedures.append(_slice(i, hidden, k, tile, top, bottom))
        if short:
            halves.append(_slice(i + len(layers), hidden, k, tile // 2, top, bottom))
    return mil_program(procedures + halves), blob.bytes()


def _quantize_tokens(fn, x, shape, axis):
    per_token = (1, 1, 1, shape[-1])
    peak = fn.op("reduce_max", per_token, x = fn.op("abs", shape, x = x),
                 axes = fn.const("tensor<int32, [1]>", f"[{axis}]"), keep_dims = fn.const("bool", "true"))
    peak = fn.op("maximum", per_token, x = peak, y = fn.const("fp16", "0.0001"))
    unit = fn.op("real_div", shape, x = x, y = peak)
    scale = fn.const("fp16", repr(1 / 127))
    dtype = fn.const("string", '"int8"')
    codes = fn.value(f"tensor<int8, [{_shape(*shape)}]>",
                     f"quantize(input={unit}, scale={scale}, output_dtype={dtype})[{{name}}]")
    return fn.op("dequantize", shape, input = codes, scale = scale), peak


def _scaled_swiglu(fn, g, u, shape):
    # silu(g) = g * (1 + tanh(g / 2)) / 2: the Neural Engine's tanh is more accurate than its sigmoid.
    half = fn.const("fp16", "0.5")
    sig = fn.op("add", shape, x = fn.op("mul", shape, x = fn.op("tanh", shape, x = fn.op("mul", shape, x = g, y = half)),
                                        y = half), y = half)
    scaled_up = fn.op("mul", shape, x = u, y = fn.const("fp16", repr(_ACT_SCALE)))
    return fn.op("mul", shape, x = fn.op("mul", shape, x = g, y = sig), y = scaled_up)


def _slice(index, hidden, k, tile, top, bottom):
    fn = Function(f"procedure{index:03d}", x = f"tensor<fp16, [1, {hidden}, 1, {tile}]>")
    x, peak = _quantize_tokens(fn, "x", (1, hidden, 1, tile), 1)
    gate_up = fn.conv1x1(x, fn.int8_weight(*top), 2 * k, tile)
    gate_up = fn.op("mul", (1, 2 * k, 1, tile), x = gate_up, y = peak)
    g, u = fn.slice_channels(gate_up, 0, k, tile), fn.slice_channels(gate_up, k, k, tile)
    act = _scaled_swiglu(fn, g, u, (1, k, 1, tile))
    width, total = k // len(bottom), None
    for i, slab in enumerate(bottom):
        weight = fn.int8_weight(*slab)
        part = fn.conv1x1(fn.slice_channels(act, i * width, width, tile), weight, hidden, tile)
        total = part if total is None else fn.op("add", (1, hidden, 1, tile), x = total, y = part)
    y = fn.op("mul", (1, hidden, 1, tile), x = total, y = fn.const("fp16", repr(1 / _ACT_SCALE)))
    return fn.function([y])


def _split_bytes(mlp, k):
    """Bytes the Neural Engine wires for int8 weights off-process; GPU remainders are views."""
    return _WIRED_FACTOR * 3 * k * _logical_shape(_projections(mlp)[2])[0]


def _wired_bytes():
    """System-wide wired memory (Neural Engine buffers show); None if the kernel is silent."""
    found = _vm_statistics()
    return None if found is None else found[0].wire * found[1]


def _memory_budget():
    return int(_MEMORY_SHARE * (_working_set() - mx.get_active_memory()))


class _Attached:
    """Attached MLPs, so pressure releases from the end; weak refs keep no other layer alive."""

    def __init__(self, mlps):
        self.mlps, self.warned, self.rerouted = [weakref.ref(m) for m in mlps], False, False
        self.projections = {}


def _relieve(group):
    """Release programs from `group`'s end until memory fits the working set, or all at critical pressure."""
    level = _pressure_level()
    attached = [m for m in map(lambda ref: ref(), group.mlps)
                if m is not None and getattr(m.__dict__.get(_STATE), "group", None) is group]
    banks = {id(s.bank): s.bank for s in (m.__dict__[_STATE] for m in attached)}.values()
    over = mx.get_active_memory() - _working_set() + sum(_WIRED_FACTOR * bank.bytes for bank in banks)
    if level < _PRESSURE_CRITICAL and over <= 0:
        if level >= _PRESSURE_WARN and not group.warned:
            group.warned = True
            logger.warning("Neural Engine prefill: memory pressure is elevated; the split keeps its layers")
        return
    total, freed, group.warned = len(attached), 0, True
    while attached and (level >= _PRESSURE_CRITICAL or freed < over):
        bank = attached[-1].__dict__[_STATE].bank   # with every layer it serves, wherever a later prepare put them
        for mlp in [m for m in attached if m.__dict__[_STATE].bank is bank]:
            mlp.__dict__.pop(_STATE).close()
        attached = [m for m in attached if _STATE in m.__dict__]
        freed += _WIRED_FACTOR * bank.bytes
    logger.warning("Neural Engine prefill: memory pressure released %d of %d layers (%.1f GB priced); they use the GPU until "
                   "prepare_ane_prefill(model) runs again", total - len(attached), total, freed / 2**30)


def _remainder(source, rows = None, columns = None):
    _, weight = source
    if any(a is None for a in weight.arrays):
        raise AneError("the source of the prepared split changed")
    if weight.encoding is not None:
        return _PackedRemainder(weight, rows, columns)
    codes, scales, biases = weight.arrays
    if rows is not None:
        codes, scales, biases = codes[rows:], scales[rows:], biases[rows:]
    if columns is not None:
        # Strided views: the matmul copies them per call, a temporary instead of a resident copy per layer.
        groups = columns // weight.group_size
        codes, scales, biases = codes[:, columns * weight.bits // 32:], scales[:, groups:], biases[:, groups:]
    return _piece(weight, codes, scales, biases)


def _piece(p, weight, scales, biases):
    piece = nn.QuantizedLinear(p.group_size, 1, bias = False, group_size = p.group_size, bits = p.bits)
    piece.weight, piece.scales, piece.biases = weight, scales, biases
    piece.freeze()
    return piece.eval()   # the prefill routes skip training modules


class _PackedRemainder:
    def __init__(self, weight, rows, columns):
        self.bits, self.group_size = weight.bits, weight.group_size
        self.simd = weight.simd
        self.encoding, self.dtype = weight.encoding, weight.dtype
        self.rows, self.columns = rows or 0, columns or 0

    def __call__(self, x, tile, int8 = False, *, checks = None):
        from . import inference, matmul, nax, repack

        if tile is None:
            raise AneError("the packed source of the prepared split changed")
        tile = tile[self.rows:]
        if self.simd:
            return matmul.simd_record_prefill(x, tile, self.bits, self.group_size)
        if x.dtype != self.dtype:
            x = x.astype(mx.result_type(x, self.dtype))
        n, k = tile.shape[0], x.shape[1]
        if (int8 and not inference._ONE_TOKEN_FORWARD.get() and x.dtype == self.encoding and nax._int8_dtype_ok(x.dtype)
                and (low := nax.int8_prefill_dense_min_rows(n, k, self.bits, self.group_size)) and len(x) >= low
                and nax.int8_qmm_supported(n, k, self.group_size, self.bits, "affine")):
            result = repack._repacked_int8_qmm(x, tile, self.group_size, self.bits, check_finite = True)
            y = inference._checked_int8_result(result, checks = checks)
            if y is not None:
                return y
        y = repack.sliced_qmm(x, tile, k + self.columns, self.group_size, self.bits, self.encoding)
        if y is None:
            raise AneError("the packed GPU remainder could not match stock dispatch")
        return y


def _sources(mlp):
    from . import repack

    return tuple((p, repack.capture_source(p)) for p in _projections(mlp))


def _weak_source(p, weight):
    return weakref.ref(p), weight._replace(arrays=tuple(weakref.ref(a) for a in weight.arrays))


def prepared_source(p):
    with _LOCK:
        return any(id(p) in bank.source_ids for bank in _BANKS if bank.users)


class _Surfaces:
    def __init__(self, hidden, tile):
        self.input, self.output = Surface(hidden * tile * 2), Surface(hidden * tile * 2)


class _Bank:
    """One program per run of layers, since the system loads at most 127; unloads with its last split."""

    def __init__(self, layers, tile, short = False, *, reserved = None):
        from .offload import _reserve_ane_memory
        from .repack import publication_lock
        with publication_lock:
            sources = [_sources(mlp) for mlp, _ in layers]
        self.sources = [tuple(_weak_source(*group) for group in layer) for layer in sources]
        self.source_ids = {id(group[0]) for layer in sources for group in layer}
        self.bytes = reserved or sum(3 * k * source[2][1].arrays[0].shape[0] for (_, k), source in zip(layers, sources))
        self.users = 0
        with _BANK_LOCK:
            _BANKS.add(self)
        try:
            _reserve_ane_memory()
            self._load(layers, tile, sources, short)
        except BaseException:
            with _BANK_LOCK:
                _BANKS.discard(self)
            raise

    def _load(self, layers, tile, sources, short):
        source, before = _bank_program(layers, tile, sources, short), _wired_bytes()
        self.program = Program(*source)
        after = _wired_bytes()
        self.wired = None if before is None or after is None else after - before

    def matches(self, mlp, procedure):
        from .repack import publication_lock

        with publication_lock:
            projections = _projections(mlp)
            if any(owner() is not p for p, (owner, _) in zip(projections, self.sources[procedure])):
                return False
            current = _sources(mlp)
        return all(owner() is p and weight[1:] == snapshot[1:] and len(weight.arrays) == len(snapshot.arrays)
                   and all(ref() is a for ref, a in zip(snapshot.arrays, weight.arrays))
                   for (p, weight), (owner, snapshot) in zip(current, self.sources[procedure]))

    def release(self):
        self.users -= 1
        if not self.users and not any(split.bank is self for split in _ABANDONED):
            self._close()
            with _BANK_LOCK:
                _BANKS.discard(self)

    def _close(self):
        self.program.close()


@mx.compile
def _all_finite(x):
    return mx.all(mx.isfinite(x))


@functools.cache
def _surface_kernel(merge):
    source = """
        threadgroup half tile[32][33];
        uint i = thread_index_in_threadgroup, x = i % 32, y = i / 32;
        uint col = threadgroup_position_in_grid.x * 32, row = threadgroup_position_in_grid.y * 32;
        uint width = threadgroups_per_grid.x * 32, height = threadgroups_per_grid.y * 32;
        bool ok = true;
        for (uint j = y; j < 32; j += 8) {
            half v = src[(row + j) * width + col + x];
            ok &= (as_type<ushort>(v) & 0x7c00) != 0x7c00;
            tile[j][x] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = y; j < 32; j += 8) {
            uint k = (col + j) * height + row + x;
            dst[k] = VALUE;
        }
        bool good = simd_all(ok);
        if (x == 0) valid[(row / 32 * (width / 32) + col / 32) * 8 + y] = good;
    """
    value = "T(float(gpu[k]) + float(tile[x][j]))" if merge else "tile[x][j]"
    return mx.fast.metal_kernel(name = "unsloth_ane_merge" if merge else "unsloth_ane_transpose",
                                input_names = ["src", "gpu"] if merge else ["src"], output_names = ["dst", "valid"],
                                source = source.replace("VALUE", value))


def _surface_transpose(src, gpu = None):
    h, w = src.shape
    dtype = src.dtype if gpu is None else gpu.dtype
    if h % 32 or w % 32 or mx.default_device() != mx.gpu:
        out = mx.contiguous(src.T) if gpu is None else (gpu.astype(mx.float32) + src.T.astype(mx.float32)).astype(dtype)
        return out, _all_finite(src)
    out, valid = _surface_kernel(gpu is not None)(
        inputs = [src] if gpu is None else [src, gpu], template = [("T", dtype)],
        grid = (w * 8, h // 32, 1), threadgroup = (256, 1, 1),
        output_shapes = [(w, h), (src.size // 128,)], output_dtypes = [dtype, mx.bool_])
    return out, mx.all(valid)


def _merge(y, partial):
    result, finite = _surface_transpose(partial, y)
    if not finite.item():
        raise AneError("the Neural Engine produced a non-finite partial output")
    return result


class _Split:
    def __init__(self, mlp, k, tile, surfaces, bank = None, procedure = 0):
        self.bank = bank or _Bank([(mlp, k)], tile)
        self.procedure = procedure
        gate, up, down = self.sources
        self.rest = (_remainder(gate, rows = k), _remainder(up, rows = k), _remainder(down, columns = k))
        self.k, self.tile, self.hidden, self.surfaces = k, tile, down[1].arrays[0].shape[0], surfaces
        self.program = self.bank.program
        self.request = self._request(surfaces, procedure)
        self.bank.users += 1
        self.packed_rest = any(isinstance(p, _PackedRemainder) for p in self.rest)
        mx.eval([p.parameters() for p in self.rest if not isinstance(p, _PackedRemainder)])
        self.failed, self.pad_from, self.group = False, tile, None
        self.route = self.short_request = self.short_from = self.pair_dtype = self.overlap = None

    def _request(self, surfaces, procedure):
        return self.program.request([surfaces.input], [surfaces.output], procedure)

    @property
    def sources(self):
        return tuple((owner(), weight._replace(arrays=tuple(ref() for ref in weight.arrays)))
                     for owner, weight in self.bank.sources[self.procedure])

    def serves(self, mlp):
        """Whether `mlp` still has the projections and quantized tensors this split was built from."""
        # The object first: an adapter's replacement may have no quantized tensors at all.
        return self.bank.matches(mlp, self.procedure)

    def close(self):
        self.bank.release()

    def evaluate(self, request = None):
        """Run the Neural Engine half on the worker. After a timeout its native objects are never released and every split stops."""
        request = request or self.request
        try:
            _worker().run(request.run)
        except concurrent.futures.TimeoutError:
            for owner in (request.program, request, *request.surfaces[0], *request.surfaces[1]):
                owner._finalizer.detach()
            _ABANDONED.append(self)
            raise

    def _packed_gpu(self, x, routes = (), checks = None):
        tiles = [source[1].arrays[0] for source in self.sources]

        def project(i, value):
            p = self.rest[i]
            if isinstance(p, _PackedRemainder):
                return p(value, tiles[i], checks is not None and routes[i] == "int8", checks = checks)
            return p(value)

        return project(2, nn.silu(project(0, x)) * project(1, x))

    def __call__(self, x, route = None, halves = None):
        from .inference import _int8_checks_pass

        def prepare(rows):
            return _surface_transpose(_rotate(rows.astype(mx.float16)))

        def write(planes, finite):
            if not finite.item():
                raise FloatingPointError("non-finite Neural Engine input after rotation")
            self.surfaces.input.write(planes)

        def run(rows):
            self.evaluate(self.short_request if rows < self.tile else self.request)
            return mx.array(self.surfaces.output.array(np.float16, (self.hidden, rows)))

        write(*prepare(x if halves is None else halves[0]))
        if halves is not None:
            second = prepare(halves[1])
            mx.async_eval(*second)
        routes = (route or self.route or "").split("/")
        checks = [] if self.packed_rest and "int8" in routes else None
        if self.packed_rest:
            y = self._packed_gpu(x, routes, checks)
        else:
            gate, up, down = self.rest
            y = down(nn.silu(gate(x)) * up(x))
        mx.async_eval(y, *(checks or ()))
        if halves is None:
            partial = run(len(x))
        else:
            first = run(len(halves[0]))
            write(*second)
            partial = mx.concatenate([first, run(len(halves[1]))], axis = 1)
        if checks and not _int8_checks_pass(checks):
            y = self._packed_gpu(x)
        return _merge(y, partial)


def _split_call(base):
    def call(self, x):
        with _LOCK:   # held from the lookup on, so a release cannot unload the split under this call
            return routed(self, x)

    def fallback(self, x):
        lane = self.__dict__.get("_unsloth_lane_block")
        return (base if lane is None else lane).__call__(self, x)

    def routed(self, x):
        from .inference import _INT8_PREFILL_CHECKS, _CENTERED_NATIVE, _ProjectedHalves

        if _INT8_PREFILL_CHECKS.get() is False:
            return fallback(self, x)
        split = self.__dict__.get(_STATE)
        rows = x.size // x.shape[-1]
        if split is None or split.failed or _ABANDONED or self.training:
            return fallback(self, x)
        tile, pad_from = split.tile, split.pad_from
        if rows < tile and split.short_from is not None:
            # In GPU rows, a short tile saves half a tile minus its own cost.
            pad_from += tile // 2 - split.short_from
        if rows < pad_from:
            if split.short_from is None or rows < split.short_from:
                return fallback(self, x)
            tile, pad_from = tile // 2, split.short_from
        if not split.serves(self):   # e.g. an adapter replaced a projection
            self.__dict__.pop(_STATE, None)
            split.close()
            return fallback(self, x)
        if _rerouted(route := _route(self, tile), split.route):
            if not split.group.rerouted:
                split.group.rerouted = True
                logger.warning("Neural Engine prefill: the GPU route is %s and the split was tuned on %s; the native "
                               "MLP runs until release_ane_prefill and prepare_ane_prefill", route, split.route)
            return fallback(self, x)
        if split.group is not None:
            _relieve(split.group)
            if self.__dict__.get(_STATE) is not split:
                return fallback(self, x)
        if (rows == split.tile and split.short_from is not None and split.pair_dtype is not None and x.dtype == split.pair_dtype
                and route == split.route == _route(self, tile // 2)):
            tile //= 2
        flat, tiles = x.reshape(rows, x.shape[-1]), rows // tile
        tail = rows - tiles * tile
        padded = tail >= pad_from
        try:
            if rows == split.tile and route == split.route:
                pair = getattr(_CENTERED_NATIVE, "block", None)
                if isinstance(pair, _ProjectedHalves) and pair.split is split and pair.joined is x:
                    return split(flat, route, tuple(p[0] for p in pair.parts)).reshape(x.shape)
            parts = [split(flat[i * tile:(i + 1) * tile], route) for i in range(tiles)]
            if rows > split.tile and split.short_from is not None and tail >= split.short_from:
                return mx.concatenate(parts + [routed(self, flat[-tail:][None])[0]]).reshape(x.shape)
            if padded:   # the MLP is token-local, so zero rows cannot change the tail's own
                rest = mx.concatenate([flat[tiles * tile:], mx.zeros((tile - tail, x.shape[-1]), x.dtype)])
                parts.append(split(rest, route)[:tail])
        except FloatingPointError:
            return fallback(self, x)
        except (AneError, concurrent.futures.TimeoutError) as error:
            split.failed = True
            logger.warning("Neural Engine prefill split failed (%s); this layer uses the GPU from now on", error)
            return fallback(self, x)
        if tail and not padded:
            parts.append(fallback(self, flat[tiles * tile:][None]).reshape(-1, x.shape[-1]))
        return mx.concatenate(parts).reshape(x.shape)
    return call


def _split_class(base):
    cls = _CLASSES.get(base)
    if cls is None:
        cls = _CLASSES[base] = type(f"_AneSplit{base.__name__}", (base,), {"__call__": _split_call(base)})
        cls._unsloth_ane_native = base
    return cls


def _machine_key(mlp, tile, route):
    from .repack import RepackedAffineProjection

    gate, up, down = _projections(mlp)
    packed = tuple(i for i, p in enumerate((gate, up, down)) if isinstance(p, RepackedAffineProjection))
    dtypes = tuple(map(_dtype, (gate, up, down)))
    dtype = dtypes[0] if dtypes[0] == dtypes[1] == dtypes[2] else "/".join(map(str, dtypes))
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output = True, text = True,
                              timeout = 5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        chip = platform.machine()
    build = platform.mac_ver()[0]
    return (f"{chip}|macOS {build}|mlx {mx.__version__}|{_logical_shape(down)[0]}x{_logical_shape(gate)[0]}|"
            f"q{gate.bits}/{up.bits}/{down.bits}g{gate.group_size}|{dtype}|tile {tile}|{route}|v{_CACHE_VERSION}"
            + (f"|packed {packed}" if packed else ""))


def _load_cache():
    try:
        with open(_CACHE_PATH) as file:
            return json.load(file)
    except (OSError, ValueError):
        return {}


def _store_cache(key, entry):
    """Best effort: an unwritable cache only means the next prepare calibrates again."""
    cache = _load_cache()
    cache[key] = entry
    temporary = f"{_CACHE_PATH}.{os.getpid()}"
    try:
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok = True)
        with open(temporary, "w") as file:
            json.dump(cache, file, indent = 1, sort_keys = True)
        os.replace(temporary, _CACHE_PATH)
    except OSError as error:
        logger.warning("Neural Engine prefill: could not store calibration in %s: %s", _CACHE_PATH, error)
        try:
            os.remove(temporary)
        except OSError:
            pass


def _median_ms(function, repeats = 7, warm_seconds = 1.0):
    started = time.perf_counter()
    while time.perf_counter() - started < warm_seconds:   # an idle GPU needs a moment to reach its clocks
        mx.eval(function())
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        mx.eval(function())
        times.append(time.perf_counter() - started)
    return float(np.median(times) * 1e3)


def _aligned(channels, share):
    return int(min(max(round(channels * share / _ALIGN), 1), channels // _ALIGN - 1)) * _ALIGN


def _route(mlp, tile):
    from .inference import prefill_route

    return "/".join(prefill_route(p, tile) for p in _projections(mlp))


def _rerouted(now, tuned):
    """True if a projection's route is faster than tuned, or Int8 Prefill is off for an int8-tuned share."""
    rank = {"stock": 0, "tiled": 1, "dense": 1, "staged": 1, "compact": 1, "int8": 2}
    return (any(rank[a] > rank[b] for a, b in zip(now.split("/"), tuned.split("/")))
            or _int8(tuned) and not _int8(now))


def _int8(route):
    return "int8" in route.split("/")


@contextmanager
def _generation_routes(model):
    from .inference import dense_prefill_linear, nax_quantized_linear

    with nax_quantized_linear(model), dense_prefill_linear(model):
        yield


@contextmanager
def _remainder_routes(model, splits):
    """GPU remainders are outside the parameter tree, so the generation's route scopes never reach them."""
    with _gpu_routes(model, [p for s in splits if _int8(s.route) for p in s.rest if not isinstance(p, _PackedRemainder)]):
        yield


@contextmanager
def _gpu_routes(model, projections):
    if not projections:
        yield
        return
    from .inference import dense_prefill_linear, nax_quantized_linear

    modules = tuple(("", p) for p in projections)
    with nax_quantized_linear(model, _modules = modules), dense_prefill_linear(model, _modules = modules):
        yield


def _calibrate(model, mlp, tile, surfaces):
    """At share s a tile costs about max(g (1 - s), a s), g GPU and a ANE ms; lowest at s = g / (g + a)."""
    gate = _projections(mlp)[0]
    channels, hidden = _logical_shape(gate)
    x = (mx.random.normal((tile, hidden), key = mx.random.key(1)) * 0.5).astype(_dtype(gate))
    gpu = _median_ms(lambda: mlp(x[None]))   # on the GPU route prepare holds
    probe = _Split(mlp, _aligned(channels, 0.5), tile, surfaces)

    def neural_engine():
        probe.evaluate()
        return mx.array(0)

    per_share = _median_ms(neural_engine) / (probe.k / channels)
    k = _aligned(channels, gpu / (gpu + per_share))
    split = probe if k == probe.k else _Split(mlp, k, tile, surfaces)
    split.route = _route(mlp, tile)
    with _remainder_routes(model, [split]):
        split_ms = _median_ms(lambda: split(x))
    return k / channels, gpu, split_ms, split


def _short_tile(model, mlp, k, tile, surfaces, key):
    from .inference import forward_tokens

    rows = tile // 2
    route = _route(mlp, rows)
    key = f"{key}|short {k}|{route}"
    sample = rows + 64

    def floor(gpu, split):
        return min(rows, math.ceil(sample * split / gpu)) if split <= gpu * (1 - _MIN_GAIN) else None

    if (entry := _load_cache().get(key)) is not None:
        return floor(entry["gpu_ms"], entry["split_ms"])
    # Include the cost of dispatching a GPU tail after a complete half tile.
    x = mx.random.normal((sample, _mlp_shape(mlp)[0]), key = mx.random.key(1)).astype(_dtype(mlp.gate_proj))
    try:
        probe = _Split(mlp, k, rows, surfaces)
        probe.route = route
        try:
            with forward_tokens(None), _remainder_routes(model, [probe]):
                gpu = _median_ms(lambda: mlp(x[None]))
                split = _median_ms(lambda: mx.concatenate([probe(x[:rows]), mlp(x[None, rows:])[0]]))
        finally:
            probe.close()
    except AneError:
        return None
    pad_from = floor(gpu, split)
    _store_cache(key, {"pad_from": pad_from, "gpu_ms": gpu, "split_ms": split})
    return pad_from


def _pair_policy(split, key, dtype):
    from .inference import forward_tokens

    if (entry := _load_cache().get(key)) is not None:
        return entry["paired"], entry["equal"]
    x = mx.random.normal((split.tile, split.hidden), key = mx.random.key(2)).astype(dtype)
    halves = mx.split(x, 2)

    def pair():
        return mx.concatenate([split(part) for part in halves])

    paired = False
    with forward_tokens(None):
        equal = mx.array_equal(split(x).view(mx.uint8), pair().view(mx.uint8)).item()
        if equal:
            full = _median_ms(lambda: split(x), repeats = 5, warm_seconds = 0.1)
            paired = _median_ms(pair, repeats = 5, warm_seconds = 0.1) < full * (1 - _MIN_GAIN)
    _store_cache(key, {"paired": paired, "equal": equal})
    return paired, equal


def _overlap_wins(split, proj, paired, key):
    from .inference import forward_tokens

    if (entry := _load_cache().get(key)) is not None:
        return entry["overlap"]
    x = mx.random.normal((split.tile, _logical_shape(proj)[1]), key = mx.random.key(3)).astype(split.rest[0].dtype)
    halves = mx.split(x, 2)

    def separate():
        y = proj(x)
        return mx.concatenate([split(h) for h in mx.split(y, 2)]) if paired else split(y)

    def overlap():
        parts = tuple(proj(h) for h in halves)
        return split(mx.concatenate(parts), halves = parts)

    with forward_tokens(None):
        faster = False
        if mx.array_equal(separate().view(mx.uint8), overlap().view(mx.uint8)).item():
            full = _median_ms(separate, repeats = 3, warm_seconds = 0.01)
            faster = _median_ms(overlap, repeats = 3, warm_seconds = 0.01) < full
    _store_cache(key, {"overlap": faster})
    return faster


def _pair_policy_for_layer(split, key, pairs, proj):
    from .inference import _projection_format

    if not all(isinstance(p, _PackedRemainder) for p in split.rest):
        return None, None
    layout = tuple(w[1:] for _, w in split.sources)
    dtype = split.rest[0].dtype
    key = f"{key}|pair-v2 {split.k}|{layout}"
    if layout not in pairs:
        pairs[layout] = False, False
        with suppress(FloatingPointError):
            pairs[layout] = _pair_policy(split, key, dtype)
    paired, equal = pairs[layout]
    overlap = None
    if equal and not _int8(split.route) and (fmt := _projection_format(proj, dtype)) is not None:
        if (layout, fmt) not in pairs:
            pairs[layout, fmt] = False
            with suppress(FloatingPointError):
                pairs[layout, fmt] = _overlap_wins(split, proj, paired, f"{key}|overlap-v2 {paired} {fmt}")
        if pairs[layout, fmt]:
            overlap = fmt
    return dtype if paired else None, overlap


_ONE_COMPONENT_8 = 0x4C303038
_ONE_COMPONENT_HALF = 0x4C303068


class _Matrix(Surface):
    def __init__(self, rows, cols, codes = False):
        self.rows, self.cols = rows, cols
        self.kind = "int8" if codes else "fp16"
        size = 1 if codes else 2
        stride = -(-cols * size // 64) * 64
        self.step = stride // size
        plane = rows * self.step
        self.shape = (1, 1, rows, cols)
        self.strides = f"[{plane}, {plane}, {self.step}, 1]"
        self.buffer = (f"tensor_buffer<{self.kind}, shape=[{_shape(*self.shape)}], strides={self.strides}, "
                       "interleave_factors=[1, 1, 1, 1]>")
        super().__init__(rows * stride, layout = (cols, rows, size, stride, _ONE_COMPONENT_8 if codes else _ONE_COMPONENT_HALF))

    def write(self, source):
        values = np.asarray(source)
        self.array(values.dtype, (self.rows, self.step))[:, :self.cols] = values.reshape(self.rows, self.cols)


def _stream_program(hidden, k, rows, weights):
    inputs = dict(weights, x = _Matrix(hidden, rows))
    out = _Matrix(hidden, rows)
    fn = Function("main", **{name: s.buffer for name, s in inputs.items()})
    values = {name: fn.value(f"tensor<{s.kind}, [{_shape(*s.shape)}]>",
                             f"tensor_buffer_to_tensor<ios17>(input={name})[{{name}}]") for name, s in inputs.items()}
    no = fn.const("bool", "false")
    one = fn.const("fp16", "1.0")

    def cut(v, i, j, height, width):
        begin = fn.const("tensor<int32, [4]>", f"[0, 0, {i}, {j}]")
        size = fn.const("tensor<int32, [4]>", f"[1, 1, {height}, {width}]")
        return fn.op("slice_by_size", (1, 1, height, width), x = v, begin = begin, size = size)

    def project(name, x):
        matrix = inputs[name]
        w = fn.op("dequantize", matrix.shape, input = values[name], scale = one)
        height, width = matrix.rows, matrix.cols
        shape = (1, 1, height, rows)
        step = width if width <= _DOWN_SLAB else width // _down_slabs(width)
        total = None
        for j in range(0, width, step):
            left = w if step == width else cut(w, 0, j, height, step)
            right = x if step == width else cut(x, j, 0, step, rows)
            part = fn.op("matmul", shape, x = left, y = right, transpose_x = no, transpose_y = no)
            total = part if total is None else fn.op("add", shape, x = total, y = part)
        return fn.op("mul", shape, x = total, y = values[name + "s"])

    x, peak = _quantize_tokens(fn, values["x"], out.shape, 2)
    shape = (1, 1, k, rows)
    g, u = (fn.op("mul", shape, x = project(name, x), y = peak) for name in ("g", "u"))
    act = _scaled_swiglu(fn, g, u, shape)
    y = fn.op("mul", out.shape, x = project("d", act), y = fn.const("fp16", repr(1 / _ACT_SCALE)))
    interleave = fn.const("tensor<uint8, [4]>", "[1, 1, 1, 1]")
    strides = fn.const("tensor<int64, [4]>", out.strides)
    buf = fn.value(out.buffer, f"tensor_to_tensor_buffer<ios17>(input={y}, interleave_factors={interleave}, "
                               f"strides={strides})[{{name}}]")
    program = Program(fn.program([buf]), Blob().bytes())
    return program.request(list(inputs.values()), [out])


@functools.cache
def _pack_kernel():
    # Loop unrolling alone still leaves expensive dynamic indices on some Metal compilers.
    rotate = "".join(
        f"{{ float a = v[{i}], b = v[{i + d}]; v[{i}] = a + b; v[{i + d}] = a - b; }}\n"
        for d in (1, 2, 4, 8) for i in range(16) if not i & d
    )
    for d in (1, 2, 4, 8, 16):
        rotate += f"""
            _Pragma("unroll")
            for (uint i = 0; i < 16; i++) {{
                float a = v[i], b = simd_shuffle_xor(a, {d});
                v[i] = (lane & {d}) ? b - a : a + b;
            }}
        """
    # One SIMD group rotates 512 values, one threadgroup finds the row scale.
    source = """
        constexpr uint CB = GS * BITS / 8, BLOCK = 32 * CB + 64 * sizeof(E);
        uint n = threadgroup_position_in_grid.x, t = thread_index_in_threadgroup;
        uint col = t * 16, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const auto block = (const device uchar*)w + (ulong(n / 32) * GROUPS + col / GS) * BLOCK;
        const auto meta = (const device E*)(block + 32 * CB) + n % 32;
        const auto codes = block + n % 32 * CB + col % GS * BITS / 8;
        float v[16];
        _Pragma("unroll")
        for (uint i = 0; i < 16; i++) {
            uint b = i * BITS / 8, sh = i * BITS % 8;
            uint u = uint(codes[b]) >> sh;
            if (sh + BITS > 8) u |= uint(codes[b + 1]) << (8 - sh);
            uchar q = u & ((1u << BITS) - 1);
            v[i] = float(E(meta[0] * q + meta[32]));
        }
        if constexpr (ROTATE) {
    """ + rotate + """
        }
        threadgroup float peaks[32];
        float p = 0;
        for (uint i = 0; i < 16; i++) p = max(p, abs(v[i]));
        p = simd_max(p);
        if (!lane) peaks[sg] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p = simd_max(lane < K / 512 ? peaks[lane] : 0.f);
        p = max(p, 1e-8f) / 127.f;
        if (!t) sc[n] = half(p * (ROTATE ? 0.04419417382415922f : 1.f));
        char4 r[4];
        _Pragma("unroll")
        for (uint i = 0; i < 16; i++) r[i / 4][i % 4] = char(rint(v[i] / p));
        _Pragma("unroll")
        for (uint i = 0; i < 4; i++) ((device char4*)out)[(n * K + col) / 4 + i] = r[i];
    """
    return mx.fast.metal_kernel(name = "unsloth_ane_pack", input_names = ["w"], output_names = ["out", "sc"], source = source)


def _stream_pack(w, rows, cols, width, rotate):
    if any(a is None for a in w.arrays):
        raise AneError("the source of the prepared split changed")
    if (w.simd or w.encoding is None or w.encoding != w.dtype or w.dtype not in (mx.float16, mx.bfloat16)
            or w.group_size not in (32, 64, 128) or cols > 16384 or cols % 512 or (rotate and cols % 1024 != 512)):
        values = _dequantized((None, w), slice(0, rows), slice(0, cols))
        return _int8_rows(_rotate(values) if rotate else values)
    return _pack_kernel()(
        inputs = [w.arrays[0]], template = [("GROUPS", width // w.group_size), ("GS", w.group_size),
            ("BITS", w.bits), ("E", w.encoding), ("ROTATE", rotate), ("K", cols)],
        grid = (rows * (cols // 16), 1, 1), threadgroup = (cols // 16, 1, 1),
        output_shapes = [(rows, cols), (rows,)], output_dtypes = [mx.int8, mx.float16])


class _StreamBank(_Bank):
    def _load(self, layers, tile, sources, short):
        hidden, self.width = _mlp_shape(layers[0][0])
        k = layers[0][1]
        weights = {}
        for name, height, width in (("d", hidden, k), ("g", k, hidden), ("u", k, hidden)):
            weights[name] = _Matrix(height, width, True)
            weights[name + "s"] = _Matrix(height, 1)
        self.full = _stream_program(hidden, k, tile, weights)
        self.half = _stream_program(hidden, k, tile // 2, weights)
        self.program = self.full.program
        self.wired = None

    def _close(self):
        self.half.program.close()
        self.full.program.close()


class _StreamSplit(_Split):
    def _request(self, surfaces, procedure):
        return self.bank.full

    def __call__(self, x, route = None):
        request = self.short_request if len(x) < self.tile else self.request
        (d, ds, g, gs, u, us, inputs), (out,) = request.surfaces
        (_, gate), (_, up), (_, down) = self.sources
        h, k = self.hidden, self.k
        weights = [*_stream_pack(down, h, k, self.bank.width, False), *_stream_pack(gate, k, h, h, True), *_stream_pack(up, k, h, h, True)]
        # Submit packing first so the CPU copies overlap the lazy attention graph.
        mx.async_eval(weights)
        planes, finite = _surface_transpose(_rotate(x.astype(mx.float16)))
        mx.async_eval(planes, finite)
        mx.eval(weights)
        for surface, value in zip((d, ds, g, gs, u, us), weights):
            surface.write(value)
        if not finite.item():
            raise FloatingPointError("non-finite Neural Engine input after rotation")
        inputs.write(planes)
        y = self._packed_gpu(x)
        mx.async_eval(y)
        self.evaluate(request)
        return _merge(y, mx.array(out.array(np.float16, (h, len(x)))))


def _stream_savings(calls, repeats):
    for call in calls:
        mx.eval(call())
    times = np.empty((repeats, len(calls)))
    order = range(len(calls))
    for row, sample in enumerate(times):
        for i in order if row % 2 == 0 else reversed(order):
            started = time.perf_counter()
            mx.eval(calls[i]())
            sample[i] = (time.perf_counter() - started) * 1e3
    # Compare each alternative with the stream in the same round, before taking medians.
    return np.median(times[:, 1:] - times[:, :1], axis = 0).tolist()


def _stream_floors(tile, gpu, savings):
    half = tile // 2
    gpu_h, gpu_f = gpu
    save_h, save_f = savings[0][0], savings[1][0]
    short_from = min(half, max(1, math.ceil(half * (1 - save_h / gpu_h)))) if gpu_h > 0 else half
    stream_h, stream_f = gpu_h - save_h, gpu_f - save_f
    if save_f <= 0 or gpu_h <= 0 or gpu_f <= 0 or (short_from < half and stream_f >= 2 * stream_h):
        return short_from, tile
    full_from = min(tile, max(half + 1, math.ceil(half + half * (stream_f - stream_h) / gpu_h)))
    return short_from, tile if full_from >= tile else full_from - (half - short_from)


def _stream_times(mlp, split, resident, attention, key):
    from copy import copy

    from .inference import _CENTERED_NATIVE, forward_tokens

    rows, dtype = split.tile // 2, _dtype(mlp.gate_proj)
    with forward_tokens(None):
        if (cached := _load_cache().get(key)) is not None:
            mx.eval(split(mx.zeros((rows, split.hidden), dtype)))
            return cached
        costs, gpus = [], []
        x = mx.random.normal((1, split.tile, split.hidden), key = mx.random.key(4)).astype(dtype)
        if resident is not None:
            owner, old = resident
            baked = copy(owner)
            baked.__class__ = _split_class(vars(type(owner)).get("_unsloth_lane_native") or type(owner))
            vars(baked)[_STATE] = old = copy(old)
            old.group, old.close = _Attached([]), lambda: None   # the original holds the bank
        for n in (rows, split.tile):
            def route(f, block = None):
                def call():
                    _CENTERED_NATIVE.block = block
                    v = x[:, :n]
                    return f(attention(v, mask = "causal") if attention is not None else v)
                return call

            calls = [route(lambda v: split(v[0])), route(mlp)]
            if resident is not None:
                calls.append(route(baked, baked if n == split.tile else None))
            outer = getattr(_CENTERED_NATIVE, "block", None)
            try:
                costs.append(_stream_savings(calls, 9 if n == rows else 3))
            finally:
                _CENTERED_NATIVE.block = outer
            if resident is not None and (old.failed or vars(baked).get(_STATE) is not old):
                raise AneError("resident split failed during calibration")
            gpus.append(_median_ms(lambda: mlp(x[:, :n]), repeats = 3, warm_seconds = 0))
    result = {"savings": costs, "gpu": gpus}
    _store_cache(key, result)
    return result


def _stream_refusal(costs, replaced):
    for size, sample in zip(("short", "full"), zip(*costs)):
        saved = sum(layer[1] for layer in sample[:replaced]) + sum(layer[0] for layer in sample[replaced:])
        if saved <= 0:
            return f"{size} tile loses {-saved:.2f} ms across {len(sample)} layers"


def _stream_reserve(hidden, k, tile):
    # Both requests share weights. Reserve twice the surfaces for staging and program overhead.
    raw = 3 * hidden * k
    surfaces = raw + 64 * (2 * k + hidden) + 6 * tile * hidden
    return -(-(2 * surfaces) // raw)


def _stream_layout(mlp, attention, route):
    from .inference import _projection_format

    proj = getattr(attention, "o_proj", None)
    dtype = _dtype(mlp.gate_proj)
    return route, tuple(w[1:] for _, w in _sources(mlp)), dtype, attention is not None, _projection_format(proj, dtype)


def _attach_stream(mlps, count, k, tile, key, attention, attached, configure):
    from .repack import publication_lock

    routes = [_route(m, tile) for m in mlps]
    for m, route in zip(mlps, routes):
        short = _route(m, tile // 2)
        if short != route or _int8(route):
            return f"unsupported GPU routes {short} (short) and {route} (full)"
    pending, times, costs = [], {}, []
    try:
        hidden = _mlp_shape(mlps[0])[0]
        bank = _StreamBank([(m, k) for m in mlps], tile, reserved = count * 3 * hidden * k)
        residents = {_stream_layout(m, attention.get(id(m)), vars(m)[_STATE].route): (m, vars(m)[_STATE])
                     for m in attached}
        for i, mlp in enumerate(mlps):
            split = _StreamSplit(mlp, k, tile, None, bank, i)
            pending.append(split)
            split.short_request, split.short_from, split.route = bank.half, tile // 2, routes[i]
            attn = attention.get(id(mlp))
            layout = _stream_layout(mlp, attn, split.route)
            if layout not in times:
                resident = residents.get(layout) if i < count else None
                temporary = None
                try:
                    if i < count and resident is None:
                        temporary = configure(mlp, _Bank([(mlp, k)], tile, True), 0)
                        resident = mlp, temporary
                    policy = None
                    if resident is not None:
                        old = resident[1]
                        policy = old.pad_from, old.short_from, old.pair_dtype, old.overlap
                    times[layout] = _stream_times(mlp, split, resident, attn, f"{key}|stream-v5 {k} {layout} {policy}")
                finally:
                    if temporary is not None:
                        temporary.close()
            entry = times[layout]
            costs.append(entry["savings"])
            split.short_from, split.pad_from = _stream_floors(tile, entry["gpu"], entry["savings"])
        if reason := _stream_refusal(costs, count):
            return reason
        # Outside the publication lock: a route takes the projection's storage lock, which writers take first.
        if not all(s.route == _route(m, tile) == _route(m, tile // 2) for m, s in zip(mlps, pending)):
            return "GPU routes changed during calibration"
        with publication_lock:
            if not all(s.serves(m) for m, s in zip(mlps, pending)):
                return "weights changed during calibration"
            for m, s in zip(mlps, pending):
                vars(m)[_STATE] = s
            pending.clear()
    except (AneError, FloatingPointError) as error:
        return f"calibration failed ({error})"
    finally:
        for split in pending:
            split.close()


def _attention_layers(model):
    from .inference import _gated_attention_class

    for _, layer in model.named_modules():
        attn = getattr(layer, "self_attn", None)
        if (attn is not None and hasattr(layer, "mlp")
                and _gated_attention_class(getattr(type(attn), "_unsloth_centered_native", type(attn))) is not None):
            yield id(layer.mlp), attn


def _candidates(model):
    """Unattached eligible SwiGLU MLPs of the most common shape, which share one calibration (a vision tower's stay native)."""
    mlps = []
    for _, module in model.named_modules():
        if module.__dict__.get(_STATE) is None and _projections(module)[0] is not None and _eligible(module):
            if all(m is not module for m in mlps):
                mlps.append(module)
    mlps = [m for m in mlps if _computes_swiglu(m)]
    if not mlps:
        return mlps
    shape = collections.Counter(map(_mlp_shape, mlps)).most_common(1)[0][0]
    return [m for m in mlps if _mlp_shape(m) == shape]


def prepare_ane_prefill(model, *, tile = _TILE, share = None):
    """Splits dense SwiGLU MLPs onto the Neural Engine if 5%+ faster than GPU; share is the channel fraction."""
    started = time.perf_counter()
    try:
        status = _prepare(model, tile, share)
    except AneError as error:   # e.g. no IOSurface for the probe: the GPU keeps every layer
        logger.warning("Neural Engine prefill: prepare failed: %s", error)
        status = AnePrefillStatus(0, seconds = time.perf_counter() - started, reason = str(error), code = "failed")
    model.__dict__[_PREPARED] = status
    return status


def _prepare(model, tile, share):
    started = time.perf_counter()
    if not available():
        return AnePrefillStatus(0, reason = "no Neural Engine runtime", code = "no_neural_engine")
    if mx.default_device() != mx.gpu:
        return AnePrefillStatus(0, reason = "the default device is not the GPU", code = "not_gpu")
    if _ABANDONED:
        return AnePrefillStatus(0, reason = "a Neural Engine evaluation timed out in this process", code = "timed_out")
    if tile % 32:
        raise ValueError("tile must be a multiple of 32 rows")
    # Calibration and splits record GPU routes a generation would take; its scopes hold them.
    with _LOCK, _generation_routes(model):
        mlps = _candidates(model)
        if not mlps:
            return AnePrefillStatus(0, reason = "no dense SwiGLU MLP with affine quantized projections",
                                    code = "no_eligible_mlps")
        shape = _mlp_shape(mlps[0])
        # Calibrate on the most common quantization: one share serves every layer.
        bits = collections.Counter(_bits(m) for m in mlps).most_common(1)[0][0]
        probe = next(m for m in mlps if _bits(m) == bits)
        # Repack warm-up leaves reusable GPU buffers that compete with ANE's wired memory.
        mx.clear_cache()
        surfaces = _Surfaces(shape[0], tile)
        route = _route(probe, tile)
        key, first = _machine_key(probe, tile, route), None
        cached = _load_cache().get(key) if share is None else None
        if share is not None:
            gpu = split_ms = 0.0
        elif cached is not None:
            share, gpu, split_ms = cached["share"], cached["gpu_ms"], cached["split_ms"]
        else:
            from .inference import forward_tokens

            try:
                # Timed as a prefill whatever forward this was entered from: the result is cached under the route.
                with forward_tokens(None):
                    share, gpu, split_ms, first = _calibrate(model, probe, tile, surfaces)
            except (AneError, concurrent.futures.TimeoutError) as error:
                return AnePrefillStatus(0, seconds = time.perf_counter() - started, reason = f"calibration failed: {error}",
                                        code = "calibration_failed")
            if split_ms > gpu * (1 - _MIN_GAIN):
                share = 0.0
                first.close()
            _store_cache(key, {"share": share, "gpu_ms": gpu, "split_ms": split_ms})
        if not share:
            return AnePrefillStatus(0, 0.0, gpu, split_ms, time.perf_counter() - started,
                                    f"the split ({split_ms:.1f} ms) is not 5% faster than the GPU ({gpu:.1f} ms)", code = "no_gain")
        free, admitted = _memory_budget(), []
        for mlp in mlps:   # layers may be quantized differently, so each is costed on its own
            free -= _split_bytes(mlp, _aligned(shape[1], share))
            if free < 0:
                break
            admitted.append(mlp)
        if first is not None:   # the layers' banks hold their own copy of it
            first.close()
        spill, mlps = mlps[len(admitted):], admitted
        if not mlps:
            return AnePrefillStatus(0, share, gpu, split_ms, time.perf_counter() - started, "not enough free memory",
                                    code = "not_enough_memory")
        sample = mx.zeros((32, 32), mx.float16)
        mx.eval(_surface_transpose(sample),
                [_surface_transpose(sample, sample.astype(t)) for t in (mx.float16, mx.bfloat16, mx.float32)])
        # A partial tile padded to a full one costs the split's time, so it pays once the GPU would take longer.
        pad_from = min(tile, math.ceil(tile * split_ms / gpu)) if gpu else tile
        k = _aligned(shape[1], share)
        short = None
        if tile == _TILE and gpu and _route(probe, tile // 2) == route:
            try:
                short = _short_tile(model, probe, k, tile, surfaces, key)
                if short is not None and short >= pad_from:
                    short = None
            except concurrent.futures.TimeoutError:
                return AnePrefillStatus(0, seconds = time.perf_counter() - started, code = "timed_out")
        per_bank, attached = max(1, _BANK_BYTES // (3 * k * shape[0])), []
        pairs = {}
        attention = dict(_attention_layers(model)) if short is not None and not _int8(route) else {}

        def configure(mlp, bank, procedure):
            split = _Split(mlp, k, tile, surfaces, bank, procedure)
            try:
                split.pad_from, split.route = pad_from, _route(mlp, tile)
                if short is not None and split.route == route == _route(mlp, tile // 2):
                    with suppress(AneError):
                        split.short_request = bank.program.request([surfaces.input], [surfaces.output], procedure + len(bank.sources))
                        split.short_from = short
                        split.pair_dtype, split.overlap = _pair_policy_for_layer(
                            split, key, pairs, getattr(attention.get(id(mlp)), "o_proj", None))
                return split
            except BaseException:
                split.close()
                raise

        total = len(mlps) + len(spill)
        count = _stream_reserve(shape[0], k, tile)
        boundary = len(mlps) - count
        refusal = None
        try:
            for start in range(0, len(mlps), per_bank):
                if len(spill) > 1 and short and start <= boundary < start + per_bank and not _int8(route):
                    # MLX visits layers in reverse. Keep the first layer on the GPU for accuracy.
                    candidates = mlps[boundary:] + spill[:-1]
                    refusal = _attach_stream(candidates, count, k, tile, key, attention, attached, configure)
                    if not refusal:
                        attached.extend(candidates)
                        mlps = mlps[:boundary]
                layers = mlps[start:start + per_bank]
                if not layers:
                    break
                specs = [(mlp, k) for mlp in layers]
                try:
                    bank = _Bank(specs, tile, short is not None)
                except AneError:
                    if short is None:
                        raise
                    short = None
                    bank = _Bank(specs, tile)
                pending = []
                try:
                    for procedure, mlp in enumerate(layers):
                        pending.append(configure(mlp, bank, procedure))
                    from .repack import publication_lock
                    with publication_lock:
                        if all(split.serves(mlp) for mlp, split in zip(layers, pending)):
                            for mlp, split in zip(layers, pending):
                                mlp.__dict__[_STATE] = split
                                attached.append(mlp)
                            pending.clear()
                finally:
                    for split in pending:
                        split.close()
        except concurrent.futures.TimeoutError:
            for mlp in attached:
                mlp.__dict__.pop(_STATE).close()
            return AnePrefillStatus(0, seconds = time.perf_counter() - started, code = "timed_out")
        except AneError as error:
            logger.warning("Neural Engine prefill stopped after %d of %d layers: %s", len(attached), total, error)
        except Exception:
            for mlp in attached:
                if (split := mlp.__dict__.pop(_STATE, None)) is not None:
                    split.close()
            raise
        if spill and len(attached) <= len(mlps):
            logger.warning("Neural Engine prefill: free memory admits %d of %d layers%s", len(mlps), total,
                           f", streaming declined: {refusal}" if refusal else "")
        # One group per model, so a second prepare's layers and the earlier ones share one shortfall.
        group = _Attached({id(m): m for _, m in model.named_modules() if m.__dict__.get(_STATE) is not None}.values())
        for mlp in group.mlps:
            mlp().__dict__[_STATE].group = group
        banks = {id(b): b for b in (m.__dict__[_STATE].bank for m in attached)}.values()
        loads = [bank.wired / bank.bytes for bank in banks if bank.wired is not None]
        status = AnePrefillStatus(len(attached), share, gpu, split_ms, time.perf_counter() - started,
                                  wired_factor = float(np.median(loads)) if loads else 0.0,
                                  code = "" if attached else "load_failed")
        logger.info("Neural Engine prefill: %d layers at a %.0f%% channel share (one-tile MLP %.1f -> %.1f ms), "
                    "prepared in %.1f s; program loads wired %.2fx their int8 weights", status.layers, 100 * share,
                    gpu, split_ms, status.seconds, status.wired_factor)
        return status


def release_ane_prefill(model):
    """Detach and unload every Neural Engine split in `model`; the next generation with the split on prepares again."""
    from .inference import invalidate_inference_scopes

    invalidate_inference_scopes(model)
    with _LOCK:
        model.__dict__.pop(_PREPARED, None)
        model.__dict__.pop("_unsloth_ane_prepared", None)
        for _, module in model.named_modules():
            split = module.__dict__.pop(_STATE, None)
            if split is not None:
                split.close()


def ane_prefill_available(model):
    """Ignores the ane_prefill flag and the env switch, and changes nothing."""
    if not available():
        return AnePrefillAvailability(False, "no_neural_engine", 0)
    if mx.default_device() != mx.gpu:
        return AnePrefillAvailability(False, "not_gpu", 0)
    if getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
        return AnePrefillAvailability(False, "distributed", 0)
    if _ABANDONED:   # a timed-out evaluation holds the worker, so no split runs again in this process
        return AnePrefillAvailability(False, "timed_out", 0)
    with _LOCK:
        splits = {id(m): m.__dict__[_STATE] for _, m in model.named_modules() if m.__dict__.get(_STATE) is not None}
        running = sum(not split.failed for split in splits.values())
        status = model.__dict__.get(_PREPARED)
        if splits or status is not None:
            # Attached layers that all failed, or all since detached by memory pressure or replaced projections
            reason = "" if running else "failed" if splits else status.code or "released"
            return AnePrefillAvailability(bool(running), reason, running)
        layers = len(_candidates(model))
    return AnePrefillAvailability(bool(layers), "" if layers else "no_eligible_mlps", layers)


def ane_prefill_checkpoint_available(model_dir):
    """Headers cannot show activation, gain or free memory, so layers counts MLPs prepare would try."""
    if not available():
        return AnePrefillAvailability(False, "no_neural_engine", 0)
    model_dir = Path(model_dir)
    shards = list(model_dir.glob("*.safetensors"))
    if not (model_dir / "config.json").is_file() or not shards:
        return AnePrefillAvailability(False, "not_downloaded", 0)
    quantization = json.loads((model_dir / "config.json").read_text()).get("quantization") or {}
    tensors = {}
    for shard in shards:
        with open(shard, "rb") as file:
            tensors.update(json.loads(file.read(struct.unpack("<Q", file.read(8))[0])))

    def projection(prefix):
        """(out, in, group size) of an affine quantized linear without bias, else None."""
        weight, scales = tensors.get(f"{prefix}.weight"), tensors.get(f"{prefix}.scales")
        # Per-layer settings are keyed by module path, which mlx-vlm also matches without "language_model."
        layer = next((quantization[key] for key in (prefix, prefix.removeprefix("language_model."))
                      if key in quantization), quantization)
        if (weight is None or scales is None or f"{prefix}.biases" not in tensors or f"{prefix}.bias" in tensors
                or not isinstance(layer, dict) or layer.get("mode", "affine") != "affine"
                or len(weight["shape"]) != 2):
            return None
        rows, columns = weight["shape"][0], weight["shape"][1] * 32 // layer.get("bits", 4)
        return rows, columns, columns // scales["shape"][-1]

    shapes = collections.Counter()
    for name in tensors:
        if not name.endswith(".gate_proj.weight"):
            continue
        prefix = name.removesuffix(".gate_proj.weight")
        gate, up, down = (projection(f"{prefix}.{p}_proj") for p in ("gate", "up", "down"))
        if (gate and up and down and gate == up and down == (gate[1], gate[0], gate[2])
                and gate[0] % _ALIGN == 0):
            shapes[gate[:2]] += 1
    layers = max(shapes.values(), default = 0)
    return AnePrefillAvailability(bool(layers), "" if layers else "no_eligible_mlps", layers)


@contextmanager
def ane_prefill_mlp(model, ane_prefill = None, *, _modules = None):
    changed, tracked = [], hasattr(model, "__dict__")
    try:
        with _LOCK:
            depth, outer = getattr(model, "__dict__", {}).get(_DECISION, (0, None))
            if outer is not None:
                ane_prefill = outer
            elif ane_prefill is None:
                ane_prefill = os.environ.get(OPT_IN, "0") == "1"
            if tracked:
                model.__dict__[_DECISION] = (depth + 1, bool(ane_prefill))
            modules = ()
            if ane_prefill and not getattr(model, "_unsloth_mlx_distributed_parallel_mode", None):
                modules = _modules if _modules is not None else tuple(model.named_modules())
            if modules and not getattr(model, "_unsloth_ane_prepared", False):
                status = prepare_ane_prefill(model)
                model.__dict__["_unsloth_ane_prepared"] = True
                if not status.layers:
                    logger.info("Neural Engine prefill is off: %s", status.reason)
            for _, module in modules:
                if module.__dict__.get(_STATE) is None or any(module is m for m in changed):
                    continue
                if module.__dict__.get("_unsloth_ane_scopes"):
                    module._unsloth_ane_scopes += 1
                else:
                    module.__class__ = _split_class(vars(type(module)).get("_unsloth_lane_native") or type(module))
                    module._unsloth_ane_scopes = 1
                changed.append(module)
            splits = [m.__dict__[_STATE] for m in changed]
        with _remainder_routes(model, splits):
            yield model
    finally:
        with _LOCK:
            for module in changed:
                module._unsloth_ane_scopes -= 1
                if not module._unsloth_ane_scopes:
                    module.__class__ = module.__dict__.get("_unsloth_lane_block") or type(module)._unsloth_ane_native
                    module.__dict__.pop("_unsloth_ane_scopes")
            if tracked:
                depth, decision = model.__dict__.pop(_DECISION)
                if depth > 1:
                    model.__dict__[_DECISION] = (depth - 1, decision)
