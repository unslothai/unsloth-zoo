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

__all__ = [
    "cpu_flags",
    "cpu_bf16_crashes",
    "cpu_bf16_supported",
    "cpu_fp16_supported",
    "cpu_autocast_dtype",
    "cpu_bnb_4bit_supported",
    "patch_bnb_cpu_dequant_4bit",
    "cpu_capabilities",
    "apply_cpu_security_patches",
    "cpu_compute_cores",
    "cpu_performance_cores",
    "fit_cpu_threads",
    "fit_cpu_allocator",
    "cpu_heap_reuse",
    "trim_heap_when_freed",
    "available_ram",
]

import contextlib
import functools
import itertools
import os
import platform
import sys
import threading
import time
import warnings
import weakref


_WINDOWS_BUILD_MACHINE = {"win-amd64": "amd64", "win-arm64": "arm64", "win32": "x86"}


@functools.cache
def cpu_machine():
    """CPU architecture this interpreter runs as. Windows' platform.machine() names the physical CPU (an emulated x64
    Python on Windows on ARM reads arm64), so there sysconfig's build tag decides."""
    if sys.platform == "win32":
        import sysconfig
        try:
            build = _WINDOWS_BUILD_MACHINE.get(sysconfig.get_platform().strip().lower())
        except Exception:
            build = None
        if build is not None:
            return build
    return platform.machine().strip().lower()


@functools.cache
def cpu_flags():
    """Lower-cased ISA feature flags of the host CPU (empty when unreadable)."""
    flags = set()
    try:
        with open("/proc/cpuinfo", "r", encoding = "utf-8", errors = "ignore") as f:
            for line in f:
                key = line.split(":", 1)[0].strip().lower()
                if key in ("flags", "features"):
                    flags.update(line.split(":", 1)[1].lower().split())
                    break
    except OSError:
        pass
    if not flags and platform.system() == "Darwin":
        try:
            import subprocess
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
                capture_output = True, text = True, timeout = 5,
            ).stdout
            flags.update(out.lower().split())
        except Exception:
            pass
    return frozenset(flags)


@functools.cache
def cpu_bf16_supported():
    """bfloat16 compute in hardware: AMX / AVX512-BF16 on x86, the BF16 extension on Arm.

    Without it torch emulates bf16 matmuls and bf16 training is several times slower than fp32,
    so this is the answer to "should CPU training default to bf16". UNSLOTH_CPU_BF16=0/1 overrides.
    """
    override = os.environ.get("UNSLOTH_CPU_BF16", "").strip().lower()
    if override in ("0", "false", "no", "off"):
        return False
    if override in ("1", "true", "yes", "on"):
        return True
    flags = cpu_flags()
    if not flags:
        # No /proc/cpuinfo (Windows, macOS on Arm): time it instead.
        return _bf16_autocast_is_fast()
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64", "i686", "x86"):
        native = bool(flags & {"amx_bf16", "avx512_bf16"})
    elif machine in ("aarch64", "arm64"):
        native = "bf16" in flags
    else:
        return False
    if native and _onednn_isa_capped():
        return _bf16_autocast_is_fast()
    return native


def cpu_bf16_crashes():
    """The bf16 probe died with an illegal instruction, so not even emulated bf16 may run. False under
    UNSLOTH_CPU_BF16, which skips the probe."""
    return not cpu_bf16_supported() and _BF16_CRASHES[0]


_BF16_CRASHES = [False]
_ONEDNN_ISA_CAP_VARS = ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")


def _onednn_isa_capped():
    return any(
        os.environ.get(name, "").strip().upper() not in ("", "ALL", "DEFAULT")
        for name in _ONEDNN_ISA_CAP_VARS
    )


# Child interpreter: bf16 matmul on unsupported instructions (exit 132) would kill the user.
_BF16_PROBE_CODE = """
import time
import torch
a = torch.randn(512, 512)
b = torch.randn(512, 512)

def best(dtype):
    times = []
    for _ in range(8):
        start = time.perf_counter()
        with torch.autocast("cpu", dtype = dtype, enabled = dtype is not None):
            a @ b
        times.append(time.perf_counter() - start)
    return min(times[1:])  # each matmul is ~1 ms: the minimum of 7 drops runs a busy host preempted

ratio = best(torch.bfloat16) / max(best(None), 1e-9)
print("UNSLOTH_BF16_RATIO=%.4f" % ratio)
print("UNSLOTH_BF16_FAST=" + str(int(ratio < 1.5)))
"""
# Native bf16 measures 0.25-0.5x fp32, the fallback 30-200x: a ratio between these bounds is noise and is not cached.
_PROBE_CACHE_RATIO_BOUNDS = (1.0, 3.0)
_BF16_PROBE_TIMEOUT = 180
_ILLEGAL_INSTRUCTION_CODES = (132, -4, 0xC000001D, -1073741795)
_ILLEGAL_INSTRUCTION_WARNING = (
    "Unsloth: the bfloat16 matmul probe crashed with an illegal instruction; training in float32."
)
_PROBE_CACHE_NAME = "cpu_bf16_probe.json"
_PROBE_CACHE_MAX = 64


def _probe_cache_path():
    if os.environ.get("UNSLOTH_CPU_PROBE_CACHE", "").strip().lower() in ("0", "false", "no", "off"):
        return None
    root = os.path.expanduser(os.environ.get("UNSLOTH_CPU_PROBE_CACHE_DIR", "").strip())
    if root == "":
        home = os.path.expanduser("~")
        # No resolvable home (restricted containers): skip the cache rather than write a literal ~ into the CWD.
        if home == "~" or not os.path.isdir(home):
            return None
        root = os.path.join(home, ".cache", "unsloth")
    return os.path.join(root, _PROBE_CACHE_NAME)


def _probe_cache_key():
    import hashlib
    import json
    import sys
    torch = sys.modules.get("torch")
    torch_version = getattr(torch, "__version__", None)
    if not isinstance(torch_version, str):
        try:
            import importlib.metadata
            torch_version = importlib.metadata.version("torch")
        except Exception:
            torch_version = None
    system = platform.system()
    cpu = ""
    if system == "Windows":
        cpu = os.environ.get("PROCESSOR_IDENTIFIER", "").strip() or platform.processor()
    elif system == "Darwin":
        try:
            import subprocess
            cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output = True, text = True, timeout = 5,
            ).stdout.strip()
        except Exception:
            pass
    # The child inherits the environment, and oneDNN / ATen read these to pick (or cap) the bf16 kernels:
    # ONEDNN_MAX_CPU_ISA=AVX2 on an AMX CPU turns a 0.4x bf16 matmul into an 85x one.
    dispatch_env = sorted(
        (name, value) for name, value in os.environ.items()
        if name.startswith(("ONEDNN_", "DNNL_", "TORCH_MKLDNN_")) or name == "ATEN_CPU_CAPABILITY"
    )
    # Same version string, different build (a reinstall, conda vs pip variants): torch rewrites version.py on install.
    torch_stamp = None
    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec is not None and spec.origin:
            version_file = os.path.join(os.path.dirname(spec.origin), "version.py")
            torch_stamp = [spec.origin, os.path.getmtime(version_file), os.path.getsize(version_file)]
    except Exception:
        pass
    identity = [
        sys.executable, list(sys.version_info[:3]), torch_version, system, platform.machine(),
        platform.node(), cpu, _BF16_PROBE_CODE, dispatch_env, torch_stamp,
    ]
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()


def _probe_cache_read(path):
    import json
    try:
        with open(path, "r", encoding = "utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _probe_cache_lookup(path, key):
    entry = _probe_cache_read(path).get(key)
    if isinstance(entry, dict) and isinstance(entry.get("fast"), bool):
        return entry["fast"], bool(entry.get("illegal_instruction"))
    return None


def _probe_cache_store(path, key, fast, illegal_instruction):
    """Atomic via os.replace; concurrent writers may drop each other's entry, which only costs a later probe."""
    import json
    import tempfile
    tmp = None
    try:
        data = _probe_cache_read(path)
        data.pop(key, None)
        data[key] = {"fast": bool(fast), "illegal_instruction": bool(illegal_instruction)}
        while len(data) > _PROBE_CACHE_MAX:
            data.pop(next(iter(data)))
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok = True)
        fd, tmp = tempfile.mkstemp(prefix = ".cpu_bf16_probe_", suffix = ".tmp", dir = directory)
        with os.fdopen(fd, "w", encoding = "utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
        tmp = None
    except Exception:
        pass
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _bf16_autocast_is_fast():
    """Probes bf16 autocast matmul vs fp32: native bf16 (AVX512-BF16, AMX, Arm BF16 via oneDNN or ACL) runs 2-3x faster,
    the reference fallback 30-200x slower; a 1.5x threshold separates them. Only reached where /proc/cpuinfo is
    unreadable, or under a oneDNN ISA cap. Any probe failure means not fast (fp32); settled answers are kept on disk
    across processes (UNSLOTH_CPU_PROBE_CACHE=0 disables, UNSLOTH_CPU_PROBE_CACHE_DIR moves it)."""
    try:
        path = _probe_cache_path()
        key = _probe_cache_key() if path is not None else None
    except Exception:
        path = key = None
    if path is not None:
        cached = _probe_cache_lookup(path, key)
        if cached is not None:
            fast, illegal_instruction = cached
            _BF16_CRASHES[0] = illegal_instruction
            if illegal_instruction:
                warnings.warn(_ILLEGAL_INSTRUCTION_WARNING)
            return fast
    verdict = _run_bf16_probe()
    if verdict is None:
        return False
    fast, illegal_instruction, settled = verdict
    _BF16_CRASHES[0] = illegal_instruction
    if settled and path is not None:
        _probe_cache_store(path, key, fast, illegal_instruction)
    return fast


def _run_bf16_probe():
    """(fast, illegal_instruction, settled), or None when the child gave no verdict."""
    import subprocess
    import sys
    import tempfile
    command = [sys.executable]
    if sys.version_info >= (3, 11):
        command.append("-P")  # do not put the working directory on sys.path
    command += ["-c", _BF16_PROBE_CODE]
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")  # one thread is enough to tell 2x faster from 30x slower
    try:
        done = subprocess.run(
            command, capture_output = True, text = True, timeout = _BF16_PROBE_TIMEOUT, env = env,
            cwd = tempfile.gettempdir(), creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None
    if done.returncode != 0:
        if done.returncode in _ILLEGAL_INSTRUCTION_CODES:
            warnings.warn(_ILLEGAL_INSTRUCTION_WARNING)
            return False, True, True
        return None
    lines = (done.stdout or "").splitlines()
    fast = True if "UNSLOTH_BF16_FAST=1" in lines else False if "UNSLOTH_BF16_FAST=0" in lines else None
    if fast is None:
        return None
    ratio = None
    for line in lines:
        if line.startswith("UNSLOTH_BF16_RATIO="):
            try:
                ratio = float(line.split("=", 1)[1])
            except ValueError:
                pass
    low, high = _PROBE_CACHE_RATIO_BOUNDS
    settled = ratio is not None and (ratio <= low or ratio >= high)
    return fast, False, settled


@functools.cache
def cpu_fp16_supported():
    """float16 matmuls in hardware fast enough to train with fp16 autocast: AMX-FP16 (Granite Rapids).
    Measured fp16 autocast vs fp32 for a LoRA MLP fwd+bwd: AVX512-FP16 without AMX-FP16 1.1-1.2x
    (those CPUs have AMX-BF16 at 1.9-2.7x), Arm Neoverse N2 FP16 0.91x, AVX2 / Zen 4 / Windows on Arm
    50-200x slower. Only consulted when bf16 is not native. UNSLOTH_CPU_FP16=0/1 overrides.
    """
    override = os.environ.get("UNSLOTH_CPU_FP16", "").strip().lower()
    if override in ("0", "false", "no", "off"):
        return False
    if override in ("1", "true", "yes", "on"):
        return True
    # No fp16 probe: under a oneDNN ISA cap AMX-FP16 may be excluded and fp16 emulated, so stay fp32.
    return "amx_fp16" in cpu_flags() and not _onednn_isa_capped()


def cpu_autocast_dtype():
    """Mixed-precision dtype for CPU training: bf16 when native, else fp16 when native, else None (fp32)."""
    import torch
    if cpu_bf16_supported():
        return torch.bfloat16
    if cpu_fp16_supported():
        return torch.float16
    return None


# bitsandbytes' CPU 4-bit dequant entry points: (A, absmax, out, blocksize, m, n), out is m x n.
_BNB_CPU_DEQUANT_4BIT = {
    f"cdequantize_blockwise_cpu_{quant}_{dtype}": size
    for quant in ("nf4", "fp4") for dtype, size in (("fp32", 4), ("bf16", 2), ("fp16", 2))
}
# First bitsandbytes release whose CPU 4-bit dequant is right for any width (0.50.2 is the last bad one).
_BNB_CPU_DEQUANT_FIXED = (0, 50, 3)
# Values per flat dequant call: the native loops count packed bytes in 32-bit ints.
_FLAT_DEQUANT_CHUNK = 1 << 28


def _bnb_release(version):
    """Release tuple of a bitsandbytes version string, None when unparsable (a dev build counts as its release)."""
    try:
        from packaging.version import Version
        return tuple(Version(str(version)).release)
    except Exception:
        return None


def _flat_dequant_4bit(native, element_size):
    """Wrap one native CPU 4-bit dequant symbol so it always runs on a single flat row.

    bitsandbytes <= 0.50.2 takes absmax per row (``row * (n / blocksize) + col / blocksize``) on
    its AVX512 (and NEON) path, which is wrong once a row is not a whole number of blocks:
    in_features % blocksize != 0 (80, 1040, 4304 wide with blocksize 64) dequantizes with
    another block's scale. Quantization blocks, packed bytes and the output are all flat, so the
    same call over rows of ``n = m * n`` values is exact: the vector path then sees whole blocks,
    and bnb's scalar loop takes a tail block. Calls go in chunks of whole blocks so the
    kernel's 32-bit loop counters never overflow."""
    import ctypes as ct

    def call(*args):
        if len(args) != 6 or not all(isinstance(a, ct.c_longlong) for a in args[3:]):
            return native(*args)
        A, absmax, out, blocksize, m, n = args
        bs, total = blocksize.value, m.value * n.value
        if bs <= 0 or n.value % bs == 0 or total <= 0:
            return native(*args)
        step = bs * 16  # whole blocks and a multiple of 16 values, so each chunk but the last is vectorised
        chunk = max(step, _FLAT_DEQUANT_CHUNK // step * step)
        a0 = A.value if isinstance(A, ct.c_void_p) else ct.cast(A, ct.c_void_p).value
        s0 = absmax.value if isinstance(absmax, ct.c_void_p) else ct.cast(absmax, ct.c_void_p).value
        o0 = out.value if isinstance(out, ct.c_void_p) else ct.cast(out, ct.c_void_p).value
        result = None
        for start in range(0, total, chunk):
            count = min(chunk, total - start)
            result = native(
                ct.c_void_p(a0 + start // 2), ct.c_void_p(s0 + (start // bs) * 4),
                ct.c_void_p(o0 + start * element_size), blocksize, ct.c_longlong(1), ct.c_longlong(count),
            )
        return result

    call._unsloth_flat_dequant_4bit = True
    return call


class _FlatDequantLib:
    """bitsandbytes' native library with its CPU 4-bit dequant symbols routed through _flat_dequant_4bit."""

    def __init__(self, lib):
        self._unsloth_lib = lib
        self._unsloth_wrapped = {}

    def __getattr__(self, name):
        attr = getattr(self._unsloth_lib, name)
        size = _BNB_CPU_DEQUANT_4BIT.get(name)
        if size is None or not callable(attr):
            return attr
        wrapped = self._unsloth_wrapped.get(name)
        if wrapped is None:
            wrapped = self._unsloth_wrapped[name] = _flat_dequant_4bit(attr, size)
        return wrapped


def patch_bnb_cpu_dequant_4bit():
    """Make bitsandbytes' CPU NF4 / FP4 dequant exact for in_features % blocksize != 0 on releases
    before 0.50.3. Every CPU 4-bit matmul (QLoRA forward, backward, no-grad gemm) dequantizes
    through these symbols, so the wrong scale lands in every such layer (relative weight error
    0.34-0.75 instead of NF4's 0.09). Returns True when the fix is (now) installed."""
    try:
        import bitsandbytes as bnb
        from bitsandbytes.backends.cpu import ops as cpu_ops
    except Exception:
        return False
    release = _bnb_release(getattr(bnb, "__version__", ""))
    if release is not None and release >= _BNB_CPU_DEQUANT_FIXED:
        return False
    lib = getattr(cpu_ops, "lib", None)
    if lib is None:
        return False
    if isinstance(lib, _FlatDequantLib):
        return True
    if not any(hasattr(lib, name) for name in _BNB_CPU_DEQUANT_4BIT):
        return False
    cpu_ops.lib = _FlatDequantLib(lib)
    return True


def _nf4_reference_dequant(packed, absmax, blocksize, shape, torch):
    """Flat-block NF4 dequant in torch (high nibble first), the layout bitsandbytes quantizes to."""
    import bitsandbytes.functional as F
    code = F.get_4bit_type("nf4", device = "cpu").float()
    data = packed.reshape(-1).view(torch.uint8)
    idx = torch.stack([data >> 4, data & 0xF], dim = -1).reshape(-1)[: shape[0] * shape[1]].long()
    values = code[idx]
    scale = absmax.float().repeat_interleave(blocksize)[: values.numel()]
    return (values * scale).reshape(shape)


def _bnb_cpu_dequant_4bit_correct(torch, bnb, dtype):
    """A Linear4bit whose rows are not whole blocks (80 = 64 + 16 wide) must match a torch dequant of
    its own packed weight: the width-128 probe below cannot see a per-row absmax mistake."""
    in_features, out_features = 80, 32
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(out_features, in_features, generator = generator) * torch.linspace(0.05, 2.0, in_features)
    layer = bnb.nn.Linear4bit(in_features, out_features, bias = False, compute_dtype = dtype,
                              quant_type = "nf4", compress_statistics = False)
    layer.weight = bnb.nn.Params4bit(weight.to(dtype), requires_grad = False, quant_type = "nf4",
                                     compress_statistics = False)._quantize("cpu")
    if hasattr(layer, "support_avx512bf16_for_cpu"):
        layer.support_avx512bf16_for_cpu = False
    state = layer.weight.quant_state
    reference = _nf4_reference_dequant(layer.weight.data, state.absmax, state.blocksize,
                                       (out_features, in_features), torch)
    x = torch.randn(8, in_features, generator = generator).to(dtype)
    y = layer(x).float()
    expected = x.float() @ reference.to(dtype).float().t()
    error = float((y - expected).norm() / expected.norm().clamp_min(1e-12))
    return error < (2e-2 if dtype != torch.float32 else 1e-4)


@functools.cache
def cpu_bnb_4bit_supported():
    """A real NF4 Linear4bit forward + backward on CPU, not an import check: bitsandbytes resolves
    every native symbol to a raising stub when its library is dead, so only a call proves it.
    A second, 80-wide layer is checked against a torch dequant of its packed weight, after the
    bitsandbytes <= 0.50.2 dequant fix is installed, so a wrong-scale dequant falls back to 16-bit."""
    if os.environ.get("UNSLOTH_CPU_LOAD_IN_4BIT", "").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        import torch
        # Cached for the process: the first caller's no_grad / inference_mode and RNG must not leak in or out.
        with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices = []):
            return _probe_cpu_bnb_4bit(torch)
    except Exception:
        return False


def _probe_cpu_bnb_4bit(torch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import bitsandbytes as bnb
        patch_bnb_cpu_dequant_4bit()
        dtype = torch.bfloat16 if cpu_bf16_supported() else torch.float32
        layer = bnb.nn.Linear4bit(128, 64, bias = False, compute_dtype = dtype, quant_type = "nf4")
        weight = layer.weight
        if not getattr(weight, "bnb_quantized", False):
            layer.weight = weight._quantize("cpu")
        x = torch.randn(4, 128, dtype = dtype, requires_grad = True)
        y = layer(x)
        y.float().sum().backward()
        if not (bool(torch.isfinite(y).all()) and x.grad is not None and bool(torch.isfinite(x.grad).all())):
            return False
    if not _bnb_cpu_dequant_4bit_correct(torch, bnb, dtype):
        warnings.warn(
            "Unsloth: bitsandbytes' CPU 4-bit dequant gives wrong weights for layers whose width is not "
            "a multiple of 64 here; loading 16-bit weights instead. Upgrading bitsandbytes may fix it."
        )
        return False
    return True


def _linux_physical_cores(cpus, root = "/sys/devices/system/cpu"):
    """Distinct (package, core) pairs among ``cpus``; None when sysfs topology is unreadable."""
    cores = set()
    try:
        for cpu in cpus:
            base = f"{root}/cpu{cpu}/topology/"
            with open(base + "core_id") as f:
                core = f.read().strip()
            with open(base + "physical_package_id") as f:
                package = f.read().strip()
            # Negative package/core: unknown topology; callers count CPUs, not one merged core.
            if int(package) < 0 or int(core) < 0:
                return None
            cores.add((package, core))
    except (OSError, ValueError):
        return None
    return len(cores) or None


def _cgroup_cpu_limit(proc_cgroup = "/proc/self/cgroup", root = "/sys/fs/cgroup"):
    """CPUs the cgroup quota allows (cgroup v2 cpu.max up the hierarchy, else v1 cfs), None when unlimited."""
    from unsloth_zoo_downloads.hf_xet_tuning import cgroup_path_in_mount

    limits = []
    try:
        with open(proc_cgroup) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in lines:
        hierarchy, _, path = line.partition(":")[2].partition(":")
        # Own cgroup and ancestors up to the mount root bound it; absent paths are skipped.
        if hierarchy == "":  # v2 unified
            parts = [p for p in cgroup_path_in_mount(root, path).split("/") if p]
            for depth in range(len(parts), -1, -1):
                try:
                    with open(os.path.join(root, *parts[:depth], "cpu.max")) as f:
                        quota, period = (f.read().split() + ["100000"])[:2]
                except OSError:
                    continue
                if quota != "max" and int(period) > 0:
                    limits.append(int(quota) / int(period))
        elif "cpu" in hierarchy.split(","):
            for v1 in (f"{root}/cpu,cpuacct", f"{root}/cpu"):
                if not os.path.isdir(v1):
                    continue
                parts = [p for p in cgroup_path_in_mount(v1, path).split("/") if p]
                for depth in range(len(parts), -1, -1):
                    try:
                        with open(os.path.join(v1, *parts[:depth], "cpu.cfs_quota_us")) as f:
                            quota = int(f.read())
                        with open(os.path.join(v1, *parts[:depth], "cpu.cfs_period_us")) as f:
                            period = int(f.read())
                    except (OSError, ValueError):
                        continue
                    if quota > 0 and period > 0:
                        limits.append(quota / period)
                break
    if not limits:
        return None
    import math
    return max(1, math.ceil(min(limits)))


# OpenMP thread binding. With any of these set, the OpenMP runtime binds the main thread to its first place when torch
# loads (OMP_PLACES=cores: one core and its SMT sibling), so the main thread's affinity no longer shows the CPUs the
# process was given; the pool's worker threads hold the other places.
_OMP_BIND_ENV = ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY")


def _omp_binding_requested():
    for name in _OMP_BIND_ENV:
        value = os.environ.get(name, "").strip().lower()
        if value and not (name == "OMP_PROC_BIND" and value == "false") and \
                not (name == "KMP_AFFINITY" and value in ("disabled", "none")):
            return True
    return False


_OMP_RUNTIMES = ("libgomp", "libiomp", "libomp")
_OMP_SONAMES = ("libgomp.so.1", "libiomp5.so", "libomp.so", "libomp.so.5")


def _torch_omp_runtime(paths):
    """The loaded OpenMP runtime that is torch's own, or None when that is ambiguous. Another wheel can bundle its own
    copy (auditwheel renames it libgomp-<hash>.so.1 under <package>.libs); its place list is not torch's."""
    if len(paths) == 1:
        return paths[0]
    try:
        import torch
        torch_dir = os.path.dirname(os.path.realpath(torch.__file__))
    except Exception:
        return None
    # pip wheels: torch/lib (x86) or torch.libs (aarch64)
    own = [p for p in paths if os.path.realpath(p).startswith((torch_dir + os.sep, torch_dir + ".libs" + os.sep))]
    if own:
        return own[0] if len(own) == 1 else None
    # conda / distro torch links the system runtime by its soname
    plain = [p for p in paths if os.path.basename(p) in _OMP_SONAMES]
    return plain[0] if len(plain) == 1 else None


def _omp_place_cpus():
    """CPUs in the place list of torch's OpenMP runtime, which it built from the process mask before binding the main
    thread (OMP_PLACES / GOMP_CPU_AFFINITY narrow it to what the user listed). Empty when unknown."""
    import ctypes
    try:
        with open("/proc/self/maps") as f:
            paths = sorted({line.split()[-1] for line in f if "/" in line
                            and os.path.basename(line.split()[-1]).startswith(_OMP_RUNTIMES)})
    except OSError:
        return set()
    path = _torch_omp_runtime(paths)
    if path is None:
        return set()
    try:
        lib = ctypes.CDLL(path)
        cpus = set()
        for place in range(int(lib.omp_get_num_places())):
            count = int(lib.omp_get_place_num_procs(place))
            if count <= 0:
                continue
            ids = (ctypes.c_int * count)()
            lib.omp_get_place_proc_ids(place, ids)
            cpus.update(int(cpu) for cpu in ids)
    except (OSError, AttributeError, ValueError):
        return set()
    return cpus


def _process_affinity():
    """CPUs this process may run on. Under OpenMP binding the main thread's mask is only its own place, so the place
    list of torch's OpenMP runtime is used; when that runtime is ambiguous, the union of every thread's mask after one
    small op has started torch's pool (never wider than where the pool runs)."""
    cpus = set(os.sched_getaffinity(0))
    if not _omp_binding_requested():
        return cpus
    try:
        import torch
        places = _omp_place_cpus()
        if places:
            return cpus | places
        threads = torch.get_num_threads()
        if threads > 1:
            torch.ones(threads * 65536).add_(1)
        for entry in os.listdir("/proc/self/task"):
            try:
                cpus |= set(os.sched_getaffinity(int(entry)))
            except (OSError, ValueError):
                pass
    except Exception:
        pass
    return cpus


def _binding_narrowed_default(current):
    """torch sized its default pool from the main thread's bound mask (aarch64 wheels: 1 thread under OMP_PROC_BIND)."""
    if not sys.platform.startswith("linux") or not _omp_binding_requested():
        return False
    try:
        return current <= len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return False


def cpu_compute_cores():
    """Physical cores (SMT siblings share units), affinity mask, quota-capped; None off Linux."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        cpus = sorted(_process_affinity())
    except (AttributeError, OSError):
        return None
    if not cpus:
        return None
    cores = _linux_physical_cores(cpus) or len(cpus)
    try:
        quota = _cgroup_cpu_limit()
    except Exception:
        quota = None
    return max(1, min(cores, quota) if quota else cores)


# Hybrid CPUs: torch's default pool counts every core type (only its Apple build reads hw.perflevel0), so each OpenMP
# barrier waits on the efficiency cores. Default on for non-x86 only: x86 hybrids (many E cores) are unmeasured, opt in
# with UNSLOTH_CPU_HYBRID_THREADS=1; =0 turns it off everywhere.
_HYBRID_ENV = "UNSLOTH_CPU_HYBRID_THREADS"
# Prime and big Arm cores group together at >= 0.8 of the top capacity / frequency; little cores do not.
_FAST_CORE_RATIO = 0.8
# Below this many fast cores (2 P + 8 E laptops) the slow cores add more than their barrier waits cost.
_MIN_FAST_CORES = 4
_X86_MACHINES = ("x86_64", "amd64", "i386", "i686", "x86")


def _hybrid_threads_enabled():
    return os.environ.get(_HYBRID_ENV, "").strip().lower() not in ("0", "false", "no", "off")


def _hybrid_threads_forced():
    return os.environ.get(_HYBRID_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _parse_cpu_list(text):
    """'0-3,8,10-11' -> {0, 1, 2, 3, 8, 10, 11}; empty set when unparseable."""
    cpus = set()
    try:
        for part in text.strip().split(","):
            if not part:
                continue
            low, _, high = part.partition("-")
            cpus.update(range(int(low), int(high or low) + 1))
    except ValueError:
        return set()
    return cpus


def _fast_tier(values):
    """CPUs whose value is within _FAST_CORE_RATIO of the largest, or None when every CPU is in that tier."""
    if not values:
        return None
    top = max(values.values())
    if top <= 0:
        return None
    fast = {cpu for cpu, value in values.items() if value >= _FAST_CORE_RATIO * top}
    return fast if len(fast) < len(values) else None


def _read_per_cpu(cpus, root, name):
    values = {}
    for cpu in cpus:
        try:
            with open(f"{root}/cpu{cpu}/{name}") as f:
                values[cpu] = int(f.read().strip())
        except (OSError, ValueError):
            return None
    return values


_SYSFS_CPU, _SYSFS_DEVICES = "/sys/devices/system/cpu", "/sys/devices"


def _linux_fast_cpus(cpus, root = None, pmu_root = None, machine = None):
    """The fast CPUs among ``cpus`` on a hybrid Linux host, None when they are all one class or the topology is
    unknown. Arm / RISC-V: the scheduler's cpu_capacity. Intel hybrid: the cpu_core PMU's CPUs (E cores are on
    cpu_atom). Other non-x86: cpufreq max-frequency tiers (not on x86, where Turbo Boost Max favoured cores of a
    one-class part also read higher)."""
    root, pmu_root = root or _SYSFS_CPU, pmu_root or _SYSFS_DEVICES
    cpus = set(cpus)
    if not cpus:
        return None
    capacity = _read_per_cpu(cpus, root, "cpu_capacity")
    fast = _fast_tier(capacity)
    if fast:
        return fast
    try:
        with open(f"{pmu_root}/cpu_core/cpus") as f:
            core = _parse_cpu_list(f.read())
        with open(f"{pmu_root}/cpu_atom/cpus") as f:
            atom = _parse_cpu_list(f.read())
    except OSError:
        core = atom = set()
    if core and atom & cpus:
        fast = core & cpus
        return fast if fast and fast != cpus else None
    if (machine or platform.machine()).lower() in _X86_MACHINES:
        return None
    return _fast_tier(_read_per_cpu(cpus, root, "cpufreq/cpuinfo_max_freq"))


# One PROCESSOR_RELATIONSHIP per physical core; byte 9 is EfficiencyClass (higher = faster, all 0 on one-class CPUs).
_RELATION_PROCESSOR_CORE = 0


def _parse_windows_core_classes(buf):
    """EfficiencyClass of each physical core in a RelationProcessorCore buffer; None when malformed."""
    import struct
    offset, classes = 0, []
    while offset + 10 <= len(buf):
        relationship, size = struct.unpack_from("<II", buf, offset)
        if size <= 0:
            return None
        if relationship == _RELATION_PROCESSOR_CORE:
            classes.append(buf[offset + 9])
        offset += size
    return classes or None


def _windows_core_classes():
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    size = wintypes.DWORD(0)
    kernel32.GetLogicalProcessorInformationEx(_RELATION_PROCESSOR_CORE, None, ctypes.byref(size))
    if not size.value:
        return None
    buf = ctypes.create_string_buffer(size.value)
    if not kernel32.GetLogicalProcessorInformationEx(_RELATION_PROCESSOR_CORE, buf, ctypes.byref(size)):
        return None
    return _parse_windows_core_classes(buf.raw[:size.value])


def _darwin_sysctl_int(name):
    import ctypes
    import ctypes.util
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno = True)
    value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    if libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        return None
    return int(value.value)


def cpu_performance_cores():
    """Physical performance cores on a hybrid CPU, None on a one-class CPU, unknown topology, below _MIN_FAST_CORES,
    x86 Linux / Windows unless UNSLOTH_CPU_HYBRID_THREADS=1, or with it =0. Linux counts only the affinity mask."""
    if not _hybrid_threads_enabled():
        return None
    try:
        if (sys.platform != "darwin" and not _hybrid_threads_forced()
                and platform.machine().lower() in _X86_MACHINES):
            return None
        if sys.platform.startswith("linux"):
            allowed = sorted(_process_affinity())
            fast = _linux_fast_cpus(allowed)
            cores = (_linux_physical_cores(sorted(fast), root = _SYSFS_CPU) or len(fast)) if fast else None
        elif sys.platform == "win32":
            classes = _windows_core_classes()
            cores = classes.count(max(classes)) if classes and len(set(classes)) > 1 else None
        elif sys.platform == "darwin":
            levels = _darwin_sysctl_int("hw.nperflevels") or 0
            cores = _darwin_sysctl_int("hw.perflevel0.physicalcpu") if levels > 1 else None
        else:
            cores = None
    except Exception:
        return None
    if not cores or cores < _MIN_FAST_CORES:
        return None
    return cores


def _affinity_split_per_rank(ranks):
    """True if torchrun --numa-binding or mpirun --bind-to gave the rank a slice; not taskset."""
    if ranks <= 1 or not sys.platform.startswith("linux"):
        return False
    try:
        mine = _process_affinity()
        parent = os.sched_getaffinity(os.getppid())
    except (AttributeError, OSError):
        return False
    return bool(mine) and mine < parent and len(mine) * ranks <= len(parent)


def _local_world_size():
    # The variables Accelerate's get_cpu_distributed_information reads (torchrun, Intel MPI, Open MPI, MVAPICH).
    for name in ("LOCAL_WORLD_SIZE", "MPI_LOCALNRANKS", "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE"):
        try:
            value = int(os.environ.get(name, ""))
        except ValueError:
            continue
        if value >= 1:
            return value
    return 1


def _launcher_set_one_thread():
    """torchrun (nproc > 1) and accelerate launch export OMP_NUM_THREADS=1 when the user did not set it, so CPU ranks
    run single-threaded; a 1 next to their markers is the launcher's, not the user's (UNSLOTH_CPU_THREADS=1 keeps 1)."""
    if os.environ.get("OMP_NUM_THREADS", "").strip() != "1":
        return False
    if os.environ.get("TORCHELASTIC_RUN_ID") and _local_world_size() > 1:
        return True
    return "ACCELERATE_MIXED_PRECISION" in os.environ


_THREADS_FITTED = None
# Default ceiling on the fitted count. A training step is thousands of small ops (a 0.6B LoRA step at 2 x 128 tokens
# is ~3000 GEMMs plus elementwise ops), each an OpenMP fork / join: past ~16 threads the barriers cost more than the
# cores add, and oneDNN's AMX bf16 matmul for 256 x 3072 x 1024 runs 10-15x slower at 32+ threads than at 16. Xeon
# 8559C (48 cores per node), Qwen3-0.6B: SFT LoRA 0.25 s/step at 16 threads vs 24-50 s at 48; GRPO and full
# finetuning best or within spread at 16 too. UNSLOTH_CPU_THREADS / OMP_NUM_THREADS still set any count.
_DEFAULT_THREAD_CAP = 16


def fit_cpu_threads():
    """Sizes torch's intra-op pool for CPU training. Idempotent; returns (threads, reason).
    UNSLOTH_CPU_THREADS wins; a user's OMP_NUM_THREADS / MKL_NUM_THREADS is kept; otherwise one thread per physical
    core in the affinity mask / cgroup quota (only the performance cores of a non-x86 hybrid CPU), split across the
    local ranks of torchrun / accelerate, and at most _DEFAULT_THREAD_CAP. Never raises the count above torch's
    default except to undo a launcher's OMP_NUM_THREADS=1
    or an OpenMP binding (OMP_PROC_BIND / OMP_PLACES) that sized torch's default from the main thread's one place."""
    global _THREADS_FITTED
    import torch
    if _THREADS_FITTED is not None:
        return _THREADS_FITTED
    current = torch.get_num_threads()
    reason = "default"
    target = None
    explicit = os.environ.get("UNSLOTH_CPU_THREADS", "").strip()
    if explicit:
        try:
            target = max(1, int(explicit))
            reason = "UNSLOTH_CPU_THREADS"
        except ValueError:
            warnings.warn(f"Unsloth: UNSLOTH_CPU_THREADS = {explicit!r} is not an integer; ignoring it.")
    if target is None:
        launcher = _launcher_set_one_thread()
        # A launcher only ever exports OMP_NUM_THREADS, so an MKL_NUM_THREADS next to it is still the user's.
        user_mkl = bool(os.environ.get("MKL_NUM_THREADS", "").strip())
        user_set = user_mkl or bool(os.environ.get("OMP_NUM_THREADS", "").strip())
        if user_set and (user_mkl or not launcher):
            _THREADS_FITTED = (current, "OMP_NUM_THREADS / MKL_NUM_THREADS")
            _pin_omp_env(current)
            return _THREADS_FITTED
        cores = cpu_compute_cores()
        performance = cpu_performance_cores()
        hybrid = performance is not None and (cores is None or performance < cores)
        if hybrid:
            cores = performance
        ranks = _local_world_size()
        if cores is None:
            if launcher:
                target, reason = max(1, (os.cpu_count() or 1) // ranks), "launcher OMP_NUM_THREADS=1 undone"
        else:
            fitted = max(1, cores // ranks)
            if _affinity_split_per_rank(ranks):
                # cores already counts this rank's own CPUs; only a cgroup quota is still shared by the ranks.
                try:
                    quota = _cgroup_cpu_limit() if sys.platform.startswith("linux") else None
                except Exception:
                    quota = None
                fitted = max(1, min(cores, quota // ranks) if quota else cores)
            capped = fitted > _DEFAULT_THREAD_CAP
            fitted = min(fitted, _DEFAULT_THREAD_CAP)
            if launcher:
                target, reason = fitted, "launcher OMP_NUM_THREADS=1 undone"
            elif fitted > current and _binding_narrowed_default(current):
                target, reason = fitted, "OpenMP binding narrowed torch's default"
            elif fitted < current:
                try:
                    quota = _cgroup_cpu_limit() if sys.platform.startswith("linux") else None
                except Exception:
                    quota = None
                if hybrid and (quota is None or quota > cores):
                    basis = "performance cores of a hybrid CPU"
                else:
                    basis = "cgroup CPU quota" if quota is not None and quota <= cores else "physical cores"
                target, reason = fitted, basis + (f" / {ranks} local ranks" if ranks > 1 else "")
                if capped:
                    reason += f", capped at {_DEFAULT_THREAD_CAP}"
    if target is not None and target != current:
        try:
            torch.set_num_threads(target)
            note = f", {_HYBRID_ENV}=0 uses every core" if "hybrid" in reason else ""
            print(f"Unsloth (CPU): {current} -> {target} torch threads ({reason}); UNSLOTH_CPU_THREADS overrides{note}.")
        except Exception:
            target = current
    _THREADS_FITTED = (torch.get_num_threads(), reason)
    _pin_omp_env(_THREADS_FITTED[0])
    return _THREADS_FITTED


_ALLOCATOR_FITTED = None
_ALLOCATOR_ELIGIBLE = None
_M_TRIM_THRESHOLD, _M_MMAP_MAX = -1, -4  # glibc mallopt parameter numbers (malloc.h)
# glibc's own values (malloc.h: DEFAULT_TRIM_THRESHOLD, DEFAULT_MMAP_MAX), restored when a scope ends.
_GLIBC_TRIM_THRESHOLD, _GLIBC_MMAP_MAX = 128 * 1024, 65536
# Another allocator preloaded: glibc's mallopt would tune a heap nothing allocates from.
_PRELOADED_ALLOCATORS = ("jemalloc", "tcmalloc", "mimalloc", "hoard", "snmalloc")
_GLIBC_MALLOC_ENV = ("MALLOC_MMAP_MAX_", "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_", "MALLOC_TOP_PAD_")
_HEAP_REUSE_LOCK = threading.Lock()
# Two threads that answer at once must not wrap the same layer: the second would put the first one's wrapper back at its
# end, and the layer would stay wrapped, with its unpacked weight in RAM.
WRAP_LOCK = threading.Lock()
_ELIGIBLE_LOCK = threading.Lock()
_HEAP_REUSE_DEPTH = 0


def _heap_reuse_eligible():
    """(libc handle or None, reason): whether glibc heap reuse may be applied in this process. Cached; computed
    once under a lock and published only when complete, so a thread entering its first scope while another is
    still probing never reads a provisional answer."""
    global _ALLOCATOR_ELIGIBLE
    cached = _ALLOCATOR_ELIGIBLE
    if cached is not None:
        return cached
    with _ELIGIBLE_LOCK:
        if _ALLOCATOR_ELIGIBLE is None:
            _ALLOCATOR_ELIGIBLE = _probe_heap_reuse()
        return _ALLOCATOR_ELIGIBLE


def _probe_heap_reuse():
    if not sys.platform.startswith("linux"):
        return (None, "not Linux")
    if os.environ.get("UNSLOTH_CPU_HEAP_REUSE", "1").strip() == "0":
        return (None, "UNSLOTH_CPU_HEAP_REUSE=0")
    if any(os.environ.get(k, "").strip() for k in _GLIBC_MALLOC_ENV) or "glibc.malloc." in os.environ.get("GLIBC_TUNABLES", ""):
        return (None, "glibc malloc tuned by the environment")
    preload = os.environ.get("LD_PRELOAD", "").lower()
    if any(name in preload for name in _PRELOADED_ALLOCATORS):
        return (None, "another allocator is preloaded")
    try:
        if platform.libc_ver()[0] != "glibc":
            return (None, "not glibc")
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt.argtypes, libc.mallopt.restype = (ctypes.c_int, ctypes.c_int), ctypes.c_int
        libc.malloc_trim.argtypes, libc.malloc_trim.restype = (ctypes.c_size_t,), ctypes.c_int
    except Exception as e:
        return (None, f"mallopt unavailable: {type(e).__name__}")
    return (libc, "glibc heap reuse")


def _engage_heap_reuse(libc):
    # Trim threshold first: if M_MMAP_MAX were refused, glibc's defaults would only be left without trimming.
    # -1 disables trimming (glibc reads it as the largest size); INT_MAX would still trim a top above 2 GiB.
    return libc.mallopt(_M_TRIM_THRESHOLD, -1) == 1 and libc.mallopt(_M_MMAP_MAX, 0) == 1


def _restore_glibc_defaults(libc):
    # The mmap threshold stays where it was (glibc stops adjusting it once any of these is set), so large blocks
    # are mmapped and unmapped on free again, and a freed heap top above 128 KB is trimmed.
    libc.mallopt(_M_MMAP_MAX, _GLIBC_MMAP_MAX)
    libc.mallopt(_M_TRIM_THRESHOLD, _GLIBC_TRIM_THRESHOLD)


def fit_cpu_allocator():
    """Linux glibc: keep freed CPU tensor memory in the heap for the rest of the process. Idempotent; returns
    (engaged, reason).

    glibc serves every allocation above its mmap threshold (at most 32 MB) with a fresh mmap and unmaps it on free.
    A training step allocates and frees the same large buffers every step (weight gradients, the [V, H] head
    gradient, its bf16 cast, logit chunks, autocast weight casts), so each one comes back as fresh pages that the
    kernel faults in and zero fills on first touch: hundreds of thousands of page faults per step. M_MMAP_MAX = 0
    serves them from the heap instead, and M_TRIM_THRESHOLD = -1 (no trimming) keeps the freed top of the heap
    mapped whatever its size, so a buffer freed in one step is the next step's buffer.

    Process-wide and permanent: memory freed after the peak never goes back to the OS, so everything the process
    does afterwards (evaluation, export, another model, the next test in a pytest worker) keeps the training peak
    resident. The CPU trainer does not call this; it scopes the same settings to Trainer.train with
    cpu_heap_reuse(). Call it only for a process that does nothing but train. UNSLOTH_CPU_HEAP_REUSE=0 keeps
    glibc's defaults. Skipped when the user tuned glibc malloc (MALLOC_*_ / GLIBC_TUNABLES) or preloaded another
    allocator."""
    global _ALLOCATOR_FITTED
    if _ALLOCATOR_FITTED is not None:
        return _ALLOCATOR_FITTED
    libc, reason = _heap_reuse_eligible()
    if libc is None:
        _ALLOCATOR_FITTED = (False, reason)
        return _ALLOCATOR_FITTED
    # Published under the lock: a scope ending in another thread then either restores before this engages, or
    # sees the permanent opt-in and leaves it alone.
    with _HEAP_REUSE_LOCK:
        if _ALLOCATOR_FITTED is None:
            ok = _engage_heap_reuse(libc)
            _ALLOCATOR_FITTED = (ok, "glibc heap reuse" if ok else "mallopt refused")
    return _ALLOCATOR_FITTED


@contextlib.contextmanager
def cpu_heap_reuse():
    """Linux glibc heap reuse (see fit_cpu_allocator) for the duration of the block only. Yields (engaged, reason).

    On exit of the outermost block glibc's default mmap count and trim threshold come back and malloc_trim(0)
    returns the heap's free pages to the OS, so the training peak does not stay resident for whatever the process
    does next. Blocks nest and may be entered from several threads: settings change only at the outermost entry
    and exit. A no-op when fit_cpu_allocator() made reuse permanent, or reuse is not eligible."""
    global _HEAP_REUSE_DEPTH
    libc, reason = _heap_reuse_eligible()
    if libc is None:
        yield (False, reason)
        return
    with _HEAP_REUSE_LOCK:
        permanent = _ALLOCATOR_FITTED is not None and _ALLOCATOR_FITTED[0]
        engaged = permanent or _HEAP_REUSE_DEPTH > 0 or _engage_heap_reuse(libc)
        if not permanent:
            if engaged:
                _HEAP_REUSE_DEPTH += 1
            else:
                _restore_glibc_defaults(libc)
    if permanent:
        yield _ALLOCATOR_FITTED
        return
    if not engaged:
        yield (False, "mallopt refused")
        return
    try:
        yield (True, reason)
    finally:
        with _HEAP_REUSE_LOCK:
            _HEAP_REUSE_DEPTH -= 1
            if _HEAP_REUSE_DEPTH == 0 and not (_ALLOCATOR_FITTED is not None and _ALLOCATOR_FITTED[0]):
                _restore_glibc_defaults(libc)
                libc.malloc_trim(0)
                _install_gc_trim()


_TRIM_DELAY_S = 0.2
_TRIM_PENDING = False
_GC_TRIM_INTERVAL_S = 1.0
_GC_TRIM_INSTALLED = False
_GC_TRIM_LAST = 0.0


def _trim_if_idle():
    """malloc_trim(0), unless a heap reuse scope is open (its steps reuse that memory) or reuse is permanent."""
    global _TRIM_PENDING
    _TRIM_PENDING = False
    libc, _ = _heap_reuse_eligible()
    if libc is None:
        return
    with _HEAP_REUSE_LOCK:
        if _HEAP_REUSE_DEPTH > 0 or (_ALLOCATOR_FITTED is not None and _ALLOCATOR_FITTED[0]):
            return
        libc.malloc_trim(0)


_TRIM_ALLOWED = [True]


def allow_heap_trim():
    """At the start of a rollout or a training step: each may trim once, also when free RAM stays short."""
    _TRIM_ALLOWED[0] = not kept_beside_steps.as_before


def _trim_reused_heap():
    """Inside a heap reuse scope: whether malloc_trim(0) gave the system memory that nobody uses, but that counts as used."""
    libc, _ = _heap_reuse_eligible()
    if libc is None or not _TRIM_ALLOWED[0]:
        return False
    with _HEAP_REUSE_LOCK:
        if _HEAP_REUSE_DEPTH == 0 and not (_ALLOCATOR_FITTED is not None and _ALLOCATOR_FITTED[0]):
            return False
        _TRIM_ALLOWED[0] = False
        return libc.malloc_trim(0) == 1


def _schedule_heap_trim():
    # Weakref callback, run mid-dealloc, maybe from gc under _HEAP_REUSE_LOCK: take no lock, trim later on a timer.
    # Never at interpreter shutdown (its last gc runs _gc_trim): Python 3.10 / 3.11 wait forever for the thread to start.
    global _TRIM_PENDING
    if _TRIM_PENDING or sys.is_finalizing():
        return
    _TRIM_PENDING = True
    try:
        timer = threading.Timer(_TRIM_DELAY_S, _trim_if_idle)
        timer.daemon = True
        timer.start()
    except Exception:
        _TRIM_PENDING = False


def _trim_enabled():
    return os.environ.get("UNSLOTH_CPU_HEAP_TRIM", "1").strip() != "0"


def _gc_trim(phase, info):
    global _GC_TRIM_LAST
    if phase != "stop" or info.get("generation") != 2 or _HEAP_REUSE_DEPTH > 0:
        return
    now = time.monotonic()
    if now - _GC_TRIM_LAST < _GC_TRIM_INTERVAL_S:
        return
    _GC_TRIM_LAST = now
    _schedule_heap_trim()


def _install_gc_trim():
    global _GC_TRIM_INSTALLED
    if _GC_TRIM_INSTALLED or not _trim_enabled():
        return
    _GC_TRIM_INSTALLED = True
    import gc
    gc.callbacks.append(_gc_trim)


def trim_heap_when_freed(obj):
    """Return memory freed after a reuse scope to the OS once obj is freed; free() alone only trims the heap top."""
    if obj is None or not _trim_enabled():
        return
    if _heap_reuse_eligible()[0] is None or getattr(obj, "_unsloth_heap_trim", False):
        return
    try:
        weakref.finalize(obj, _schedule_heap_trim).atexit = False
    except TypeError:
        return
    try:
        obj._unsloth_heap_trim = True
    except Exception:
        pass


def _pin_omp_env(threads):
    """Exports the fitted count as OMP_NUM_THREADS, since Accelerate's PartialState sets torch
    threads when unset (mpirun), undoing this fit and UNSLOTH_CPU_THREADS; workers inherit it."""
    if not os.environ.get("OMP_NUM_THREADS", "").strip():
        os.environ["OMP_NUM_THREADS"] = str(max(1, int(threads)))


@functools.cache
def _cpu_vendor():
    """Lower-cased CPU vendor string ("authenticamd", "genuineintel", ...; "" when unknown)."""
    try:
        with open("/proc/cpuinfo", "r", encoding = "utf-8", errors = "ignore") as f:
            for line in f:
                key, _, value = line.partition(":")
                if key.strip().lower() == "vendor_id":
                    return value.strip().lower()
    except OSError:
        pass
    # Windows: "AMD64 Family 25 Model 1 Stepping 1, AuthenticAMD".
    return (platform.processor() or "").lower()


@functools.cache
def _cpu_family_model():
    """(x86 family, model) from /proc/cpuinfo or the Windows processor string; None when unknown."""
    family = model = None
    try:
        with open("/proc/cpuinfo", "r", encoding = "utf-8", errors = "ignore") as f:
            for line in f:
                key, _, value = line.partition(":")
                key = key.strip().lower()
                if key == "cpu family" and family is None:
                    family = int(value)
                elif key == "model" and model is None:
                    model = int(value)
                if family is not None and model is not None:
                    return family, model
    except (OSError, ValueError):
        pass
    import re
    found = re.search(r"family\s+(\d+)\s+model\s+(\d+)", platform.processor() or "", re.I)
    return (int(found.group(1)), int(found.group(2))) if found else None


# Zen 4 models of family 25 (Genoa / Raphael / Phoenix / Bergamo / Siena): kept at the training count like Zen 5
# (family 26, EPYC 9V45), whose siblings slowed decode by 4-13%; Zen 4 itself was not measured.
_ZEN4_MODELS = (range(0x10, 0x20), range(0x60, 0x80), range(0xA0, 0xB0))


def _zen3():
    """Family 25 outside the Zen 4 models (Milan, Vermeer, Cezanne, Rembrandt): the class the decode SMT gain was
    measured on. A cloud VM can hide a Zen 4 part's AVX-512 / bf16 (an EPYC 9V74 runner exposing only AVX2), so the
    family / model decides, not the flags."""
    fm = _cpu_family_model()
    return fm is not None and fm[0] == 25 and not any(fm[1] in r for r in _ZEN4_MODELS)


def _logical_cpus():
    """Logical CPUs (SMT siblings counted) in the affinity mask, quota-capped on Linux; os.cpu_count() elsewhere."""
    if sys.platform.startswith("linux"):
        try:
            cpus = len(_process_affinity())
        except (AttributeError, OSError):
            return None
        try:
            quota = _cgroup_cpu_limit()
        except Exception:
            quota = None
        return max(1, min(cpus, quota) if quota else cpus)
    return os.cpu_count()


# Fitted counts a rollout may widen: the defaults, not a user's, a launcher's or a quota's.
_ROLLOUT_WIDEN_REASONS = ("default", "physical cores")


def rollout_threads():
    """torch threads for CPU generate (decode, GRPO rollouts), or None to keep the training count.

    Training uses one thread per physical core (SMT siblings made SFT and GRPO 13-20% slower). Decoding is batched
    GEMVs that stream every weight per token, and on AMD Zen 3 without native bf16 (EPYC 7763) the siblings help it:
    2-core x 2-SMT EPYC 7763 runners decoded Qwen3-0.6B GRPO rollouts about 35% faster on 4 threads with training
    left at 2 (step -19 to -21% on Windows, -10% on Linux), while Zen 5 (EPYC 9V45) was 4-13% slower and Intel and
    Zen 4 were not measured, so only Zen 3 widens. UNSLOTH_CPU_ROLLOUT_THREADS=N sets the count for every host, 0 keeps the training count."""
    import torch
    explicit = os.environ.get("UNSLOTH_CPU_ROLLOUT_THREADS", "").strip().lower()
    current = torch.get_num_threads()
    if explicit:
        try:
            target = int(explicit)
        except ValueError:
            return None
        return target if target > 0 and target != current else None
    fitted = _THREADS_FITTED
    if fitted is None or fitted[1] not in _ROLLOUT_WIDEN_REASONS or fitted[0] != current or _local_world_size() > 1:
        return None
    if platform.machine().lower() not in ("x86_64", "amd64") or "authenticamd" not in _cpu_vendor() or not _zen3():
        return None
    if cpu_bf16_supported():
        return None
    logical = _logical_cpus()
    if not logical:
        return None
    target = min(logical, 2 * current, _DEFAULT_THREAD_CAP)
    return target if target > current else None


_CGROUP_ROOT = "/sys/fs/cgroup"
_PROC_SELF_CGROUP = "/proc/self/cgroup"


def _cgroup_memory_headroom():
    """Min memory.max - memory.current over cgroup v2 and ancestors; None if no finite limit. Files read once and not
    used since (inactive_file, such as the model file) are no use: the kernel drops them before it ends a process."""
    try:
        with open(_PROC_SELF_CGROUP) as f:
            path = next((line.split(":", 2)[2].strip() for line in f if line.startswith("0::")), None)
    except OSError:
        return None
    if path is None:
        return None
    from unsloth_zoo_downloads.hf_xet_tuning import cgroup_path_in_mount

    headroom = None
    parts = [part for part in cgroup_path_in_mount(_CGROUP_ROOT, path).split("/") if part]
    for depth in range(len(parts), -1, -1):
        base = os.path.join(_CGROUP_ROOT, *parts[:depth])
        try:
            with open(os.path.join(base, "memory.max")) as f:
                limit = f.read().strip()
            if limit == "max":
                continue
            with open(os.path.join(base, "memory.current")) as f:
                used = int(f.read())
            try:
                with open(os.path.join(base, "memory.stat")) as f:
                    used -= next((int(line.split()[1]) for line in f if line.startswith("inactive_file ")), 0)
            except OSError:
                pass
            room = max(0, int(limit) - max(0, used))
        except (OSError, ValueError):
            continue  # not mounted here (container without a cgroup namespace) or the root, which has no limit
        headroom = room if headroom is None else min(headroom, room)
    return headroom


def available_ram():
    """Bytes of RAM still available to this process, or None: MemAvailable capped by the cgroup v2 memory.max headroom
    of its cgroup and every ancestor, and by memory_budget's reading (cgroup v1, memory.high), whichever is lower."""
    available = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except OSError:
        try:
            import psutil
            available = psutil.virtual_memory().available
        except Exception:
            return None
    try:
        headroom = _cgroup_memory_headroom()
    except Exception:
        headroom = None
    if headroom is not None:
        available = min(available or 1 << 62, headroom)
    # memory_budget reads cgroup v1 and memory.high (v1 sees host MemAvailable); stricter wins.
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
        budget = host_memory_bytes()[1]
        if isinstance(budget, int) and not isinstance(budget, bool) and budget >= 0:
            available = budget if available is None else min(available, budget)
    except Exception:
        pass
    return available


_COPY_RESERVE_MAX, _TRAINING_RESERVE_MAX, _COPY_RESERVE_MIN, _COPY_RESERVE_SHARE = 2 << 30, 3 << 30, 1 << 30, 0.2
_COPY_GIVE_BACK = 3 << 29  # 1.5 GB
_FEW_COPIES = 0.1  # of the wanted bytes


def _usable_ram():
    from unsloth_zoo.memory_budget import host_memory_bytes
    return host_memory_bytes()[0]


def _reserve(most):
    try:
        return int(min(most, max(_COPY_RESERVE_MIN, _COPY_RESERVE_SHARE * _usable_ram())))
    except Exception:
        return most


def copy_ram_reserve():
    """Bytes that weights kept for rollouts leave free: 1.6 GB on an 8 GB laptop, 2 GB from 10 GB of RAM on. More would
    cost RAM instead of saving it: the temporary float32 copy that replaces them is twice as large."""
    return _reserve(_COPY_RESERVE_MAX)


def training_ram_reserve():
    """Bytes that weights kept for training leave free at the peak of a step: 1.6 GB on an 8 GB laptop, at most 3 GB."""
    return _reserve(_TRAINING_RESERVE_MAX)


def room_for_copies(share, held = 0, available = None, temporary = False):
    """Bytes for second copies of frozen weights; a ``temporary`` one, gone after the rollout, leaves 1 GB free."""
    available = available_ram() if available is None else available
    if available is None:
        return 0
    world = _local_world_size()  # every training process on this host reads the same free RAM
    reserve = min(_COPY_RESERVE_MIN, copy_ram_reserve()) if temporary else copy_ram_reserve()
    return max(0, min(share * (available / world + held) - held, (available - reserve) / world))


def room_for(wanted, read):
    """The room ``read()`` finds; if ``wanted`` bytes do not fit, once more after the unused heap went to the system."""
    room = read()
    return read() if room < wanted and _trim_reused_heap() else room


def _step_leaves():
    """Bytes that a training step should leave free at its lowest moment: 0.5 GB with 4 GB of RAM, 1 GB from 10 GB on."""
    return copy_ram_reserve() // 2


class _KeptBesideSteps:
    """Free RAM before a rollout does not tell what the training after it needs. Where RAM is tight, the lowest free RAM
    of each training step is noted, without its rollout: a GRPO trainer generates inside of the step. The next rollout
    keeps as many layers as would have left the training ``_step_leaves()``. In the same way the lowest free RAM of a
    rollout decides how much the next one may unpack for its own length.

    If hardly any copy fits (``_FEW_COPIES``), all of this costs more than it saves. Until the training ends, copies are
    then made ``as_before`` it existed: all or none, within their share of the free RAM, and they stay."""

    def __init__(self):
        self.watcher = None
        self.reset()

    def reset(self, training = False):
        self._stop()
        self.training = training
        self.low, self.new, self.partial, self.in_step = None, True, False, False
        self.expected, self.futile = None, False
        self.rollout_low, self.unpacked, self.depth, self.as_before = None, 0, 0, False

    def _stop(self):
        watcher, self.watcher = self.watcher, None
        if watcher is not None:
            watcher.close()
        return watcher

    def _watch_if_tight(self, every = 0.05):
        """Some layers did not fit, or it starts with less than twice the RAM that copies leave free."""
        if self.as_before:
            return False
        available = None if self.partial else available_ram()
        if self.partial or available is not None and available < 2 * copy_ram_reserve():
            _trim_reused_heap()  # the rollout's freed copies would count as used in the readings
            from .kept_weights import _Room
            self.watcher = _Room(every)
            self.watcher.watch()
        return self.watcher is not None

    def start_step(self):
        self._stop()
        self.in_step = True
        self._watch_step()

    def _watch_step(self):
        if not self._watch_if_tight() and self.new:
            self.low = None

    def end_step(self):
        self.in_step, watcher = False, self._stop()
        if watcher is not None:
            self.note(watcher.low)

    def start_rollout(self):
        self.depth += 1
        if self.depth > 1:  # PEFT's generate calls the model's
            return
        self._stop()
        self.as_before &= self.training
        if self.in_step:
            self._watch_if_tight(0.25)  # what a rollout unpacks stays until its end
        self.new, self.partial = True, False

    def end_rollout(self):
        self.depth = max(0, self.depth - 1)
        if self.depth:
            return
        watcher = self._stop()
        self.rollout_low = None if watcher is None else watcher.low
        if self.in_step:
            allow_heap_trim()
            self._watch_step()

    def temporary_room(self, room):
        """Of the ``room`` for weights unpacked for one rollout, what would have left the last one ``_step_leaves()``."""
        if self.rollout_low is None:
            return room
        return max(0, min(room, self.unpacked + (self.rollout_low - _step_leaves()) / _local_world_size()))

    def note(self, low):  # gradient accumulation: several steps between two rollouts
        self.low = low if self.new else min(self.low, low)
        self.new = False
        if self.expected is not None and low < self.expected:
            self.futile = True  # something else took the RAM of the dropped copies: dropping more only costs time
        self.expected = None

    def changed(self, size):
        """Copies of ``size`` bytes were made, or dropped if negative, since that step: by each local process."""
        size *= _local_world_size()
        if self.low is not None:
            self.low -= size
        if self.rollout_low is not None:
            self.rollout_low -= size

    def room(self, room):
        return room if self.low is None else max(0, min(room, (self.low - _step_leaves()) / _local_world_size()))

    def fitting(self, missing, held, room, partly = True, partly_before = False):
        """The layers of ``missing``, (layer, bytes), that get a copy beside ``held`` bytes: all or none if not
        ``partly``. ``room(temporary)`` reads the room for them, with only 1 GB left free if ``temporary``."""
        wanted = sum(size for _, size in missing)

        def fit(left, partly):
            found = set()
            for layer, size in missing if partly or wanted <= left else ():
                if size <= left:
                    left -= size
                    found.add(layer)
            return found, sum(size for layer, size in missing if layer in found)
        if not self.as_before:
            found, made = fit(self.room(room_for(wanted, lambda: room(False))), partly)
            self.partial |= made < wanted
            # A single one, the output layer, decides only before the first measured step: it is also dropped first.
            if held + made < _FEW_COPIES * (held + wanted) and \
                    (len(missing) > 1 or self.low is None and wanted <= room(True)):
                self._stop()
                self.as_before, self.low, self.rollout_low, _TRIM_ALLOWED[0] = True, None, None, False
        if self.as_before:
            found, made = fit(room(True), partly and partly_before)
        self.changed(made)
        return found

    def shrink(self, modules, drop):
        """Drops copies, the last layer first, until the last step would have left enough."""
        if self.low is None or self.futile:
            return
        before = self.low
        for module in reversed(modules):
            if self.low >= _step_leaves():
                break
            self.changed(-drop(module))
        if self.low > before:
            self.expected = (before + self.low) / 2


kept_beside_steps = _KeptBesideSteps()


def ram_is_short():
    """Free RAM fell since the copies were made: they are given back. Always under the reserve, or copies churn."""
    if kept_beside_steps.as_before:
        return False
    line = min(_COPY_GIVE_BACK, 0.9 * copy_ram_reserve())
    return room_for(line, lambda: line if (available := available_ram()) is None else available) < line


def cpu_capabilities():
    import torch
    return {
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "bf16": cpu_bf16_supported(),
        "fp16": cpu_fp16_supported(),
        "amx": "amx_bf16" in cpu_flags(),
        "bnb_4bit": cpu_bnb_4bit_supported(),
    }


def apply_cpu_security_patches():
    """Installs device-independent security guards from temporary_patches; each guard file loads alone, with a private
    TEMPORARY_PATCHES list standing in for .common, since the package also pulls GPU kernels. Idempotent."""
    import importlib.util
    import sys
    import types

    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temporary_patches")
    applied = []
    # Guards: deepseek_v41 (DeepSeek-V4.1 port fixes; no-op without it), fp8_partial_block_dequant
    # and hybrid_sliding_masks, fp8_unscaled_guard, nvfp4_expert_global_scale, gemma3_text_rows and per_layer_inputs (only once the module
    # they patch, or import, is imported).
    names = ["datasets_folder_metadata", "datasets_same_rows", "datasets_batched_tokenize", "datasets_token_columns", "deepseek_v41", "fp8_partial_block_dequant", "hybrid_sliding_masks"]
    if "transformers.modeling_utils" in sys.modules:
        names += ["fp8_unscaled_guard", "nvfp4_expert_global_scale"]
    if "transformers.models.gemma3.modeling_gemma3" in sys.modules:
        names.append("gemma3_text_rows")
    if any(f"transformers.models.{m}.modeling_{m}" in sys.modules for m in ("gemma4", "gemma3n")):
        names.append("per_layer_inputs")
    for name in names:
        module_name = f"{__package__}._guard_{name}"
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, os.path.join(root, f"{name}.py"))
            if spec is None:
                continue
            common_name = f"{__package__}.common"
            common = types.ModuleType(common_name)
            common.TEMPORARY_PATCHES = []
            previous = sys.modules.get(common_name)
            sys.modules[common_name] = common
            try:
                module = importlib.util.module_from_spec(spec)
                module.__package__ = __package__
                spec.loader.exec_module(module)
            except Exception:
                continue
            finally:
                if previous is None:
                    sys.modules.pop(common_name, None)
                else:
                    sys.modules[common_name] = previous
            sys.modules[module_name] = module
            module._unsloth_cpu_patches = list(common.TEMPORARY_PATCHES)
        for patch in getattr(module, "_unsloth_cpu_patches", []):
            try:
                patch()
                applied.append(patch.__name__)
            except Exception:
                pass
    return applied



_MADV_DONTNEED = 4
_SMALL_TENSOR_BYTES = 1 << 20
_PAGE_PRESENT = 1 << 63
_PAGE_SWAPPED = 1 << 62
_PAGE_FILE = 1 << 61


def _checkpoint_mappings(starts):
    """Linux: the non-executable file mappings that hold one of ``starts`` (tensor storage addresses), as
    (start, end). torch maps safetensors files private and writable."""
    found = []
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split(None, 5)
            if len(fields) < 6 or not fields[5].startswith("/") or fields[1][0] != "r" or fields[1][2] != "-":
                continue
            start, end = (int(x, 16) for x in fields[0].split("-"))
            if any(start <= s < end for s in starts):
                found.append((start, end))
    return found


def _file_page_runs(pagemap, start, end, page):
    """Runs of pages in [start, end) holding no copy-on-write copy (resident or swapped out): MADV_DONTNEED on
    them is lossless, the next read faults the file's bytes back in."""
    import array
    pagemap.seek(start // page * 8)
    entries = array.array("Q")
    entries.frombytes(pagemap.read((end - start) // page * 8))
    run = None
    for i, entry in enumerate(entries):
        clean = bool(entry & _PAGE_FILE) if entry & _PAGE_PRESENT else not (entry & _PAGE_SWAPPED)
        if clean and run is None:
            run = start + i * page
        elif not clean and run is not None:
            yield run, start + i * page
            run = None
    if run is not None:
        yield run, end


def _release_mapped_files_windows(pointers):
    """Drops mappings holding ``pointers`` from the working set; VirtualUnlock's ERROR_NOT_LOCKED failure is expected."""
    import ctypes
    from ctypes import wintypes

    class Region(ctypes.Structure):
        _fields_ = [("base", ctypes.c_void_p), ("allocation", ctypes.c_void_p), ("allocation_protect", wintypes.DWORD),
                    ("partition", wintypes.WORD), ("size", ctypes.c_size_t), ("state", wintypes.DWORD),
                    ("protect", wintypes.DWORD), ("type", wintypes.DWORD)]
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.VirtualQuery.argtypes = (ctypes.c_void_p, ctypes.POINTER(Region), ctypes.c_size_t)
    kernel32.VirtualQuery.restype = ctypes.c_size_t
    kernel32.VirtualUnlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)

    def query(address):
        region = Region()
        return region if kernel32.VirtualQuery(address, ctypes.byref(region), ctypes.sizeof(region)) else None
    committed, mapped, released = 0x1000, 0x40000, 0
    files = set()
    for pointer in pointers:
        region = query(pointer)
        if region is not None and region.type == mapped:
            files.add(region.allocation)
    for start in files:
        region = query(start)
        while region is not None and region.allocation == start:
            if region.state == committed:
                kernel32.VirtualUnlock(region.base, region.size)
                released += region.size
            region = query(region.base + region.size)
    return released


def release_checkpoint_pages(model):
    """Linux: MADV_DONTNEED the clean safetensors mmap pages no tensor of ``model`` still covers; returns the bytes
    released. A 4-bit load reads the whole file to quantize it, and the 16-bit embeddings keep the mapping alive.
    Copy-on-write pages are skipped, so no reader of the mapping sees different bytes."""
    if sys.platform == "win32":
        try:
            return _release_mapped_files_windows({
                tensor.untyped_storage().data_ptr() for tensor in itertools.chain(model.parameters(), model.buffers())
                if tensor.device.type == "cpu" and tensor.numel()})
        except Exception:
            return 0
    if not sys.platform.startswith("linux"):
        return 0
    try:
        import ctypes
        def storages():
            found = {}
            for tensor in itertools.chain(model.parameters(), model.buffers()):
                if tensor.device.type == "cpu":
                    storage = tensor.untyped_storage()
                    if storage.data_ptr() and storage.nbytes():
                        found.setdefault(storage.data_ptr(), []).append((tensor, storage.nbytes()))
            return found
        spans = storages()
        mappings = _checkpoint_mappings(list(spans)) if spans else []
        if not mappings:
            return 0
        # Small tensors (norms, biases) between quantized weights would each keep the kernel's fault-around window
        # of neighbouring pages mapped: copy them out, so only the large 16-bit tensors (embeddings) stay mapped.
        import torch
        with torch.no_grad():
            for pointer, users in spans.items():
                if len(users) == 1 and users[0][1] < _SMALL_TENSOR_BYTES and \
                        any(start <= pointer < end for start, end in mappings):
                    users[0][0].data = users[0][0].data.clone()
        spans = {pointer: max(size for _, size in users) for pointer, users in storages().items()}
        page = os.sysconf("SC_PAGE_SIZE")
        libc = ctypes.CDLL(None, use_errno = True)
        libc.madvise.argtypes, libc.madvise.restype = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int), ctypes.c_int
        live = sorted((s, s + n) for s, n in spans.items())
        released = 0
        with open("/proc/self/pagemap", "rb", buffering = 0) as pagemap:
            for start, end in mappings:
                cursor = start
                for lo, hi in live + [(end, end)]:
                    if hi <= start or lo > end:
                        continue
                    # Whole pages strictly between live storages: a page shared with a live tensor stays.
                    a, b = -(-cursor // page) * page, min(lo, end) // page * page
                    for x, y in (_file_page_runs(pagemap, a, b, page) if b > a else ()):
                        if libc.madvise(x, y - x, _MADV_DONTNEED) == 0:
                            released += y - x
                    cursor = max(cursor, hi)
        return released
    except Exception:
        return 0
