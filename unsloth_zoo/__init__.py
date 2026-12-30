# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

# Evaluating `str | Path` annotations is a TypeError on Python 3.9.
from __future__ import annotations

__version__ = "2026.12.14"

import os
import multiprocessing
import platform
import sys
import warnings
import re
# Stops the tokenizers fork warning; Windows never forks and keeps the threads.
_TOKENIZER_THREADS_OFF = sys.platform != "win32" and "TOKENIZERS_PARALLELISM" not in os.environ
# A forked child inherits a dead thread pool and would hang on it.
_TOKENIZER_THREADS_PID = os.getpid() if multiprocessing.parent_process() is None else None
if _TOKENIZER_THREADS_OFF:
    # "False", so that a "false" the user sets later is told apart; the tokenizers read both alike.
    os.environ["TOKENIZERS_PARALLELISM"] = "False"

# Detect offline mode first: hf_transfer bypasses huggingface_hub's offline guard.
_OFFLINE_TRUE = {"1", "true", "yes", "on"}
_offline_env = (
    os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in _OFFLINE_TRUE
    or os.environ.get("TRANSFORMERS_OFFLINE", "").strip().lower() in _OFFLINE_TRUE
    or os.environ.get("HF_DATASETS_OFFLINE", "").strip().lower() in _OFFLINE_TRUE
)

# hf_transfer cannot complete downloads on Windows on ARM.
def _detect_windows_on_arm() -> bool:
    if sys.platform != "win32":
        return False
    if platform.machine().lower() in ("arm64", "aarch64"):
        return True
    # Python < 3.12 reports AMD64 under x64 emulation; IsWow64Process2 gives the real host.
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        process, native = ctypes.c_ushort(), ctypes.c_ushort()
        if kernel32.IsWow64Process2(
            kernel32.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(native)
        ):
            return native.value == 0xAA64  # IMAGE_FILE_MACHINE_ARM64
    except Exception:
        pass
    return False


_windows_on_arm = _detect_windows_on_arm()

# huggingface_hub below 1.0 refuses every download when the flag is set without the package.
import importlib.util as _importlib_util


def _hf_transfer_importable() -> bool:
    try:
        return _importlib_util.find_spec("hf_transfer") is not None
    except (ImportError, ValueError):
        # A sys.modules stub without __spec__ makes find_spec raise.
        return False


_hf_transfer_installed = _hf_transfer_importable()


def _hub_supports_hf_transfer() -> bool:
    # Read metadata: importing huggingface_hub freezes its env settings.
    from importlib.metadata import PackageNotFoundError, version
    from packaging.version import InvalidVersion, Version

    try:
        return Version(version("huggingface_hub")).major == 0
    except (PackageNotFoundError, InvalidVersion):
        return False


if (
    "HF_HUB_ENABLE_HF_TRANSFER" not in os.environ
    and not _offline_env
    and not _windows_on_arm
    and _hf_transfer_installed
    and _hub_supports_hf_transfer()
):
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
elif (
    not _hf_transfer_installed
    and os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "").upper() in ("1", "ON", "YES", "TRUE")
    and _hub_supports_hf_transfer()
):
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    if "huggingface_hub.constants" in sys.modules:
        sys.modules["huggingface_hub.constants"].HF_HUB_ENABLE_HF_TRANSFER = False

if os.environ.get("UNSLOTH_STABLE_DOWNLOADS", "0") == "1":
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "0" # This causes "429 Too Many Requests"

# load_dataset() still hits the network for metadata without HF_DATASETS_OFFLINE.
if _offline_env:
    for _v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[_v] = "1"
del _OFFLINE_TRUE, _offline_env

# A 429 is an account limit, so it lowers the stream ceiling, not the memory caps.
from pathlib import Path
def has_429_exact_full_read(log_dir: str | Path) -> bool:
    import json
    import os
    import stat
    log_dir = Path(log_dir).expanduser()
    marker = b"429 Too Many Requests"
    keep = len(marker) - 1
    # hf_xet keeps about 250 MB of logs; logs past the total are read by later imports.
    max_file, max_total, max_manifest = 64 << 20, 256 << 20, 4 << 20
    manifest_path = log_dir / ".unsloth_429_scan.json"
    try:
        with os.scandir(log_dir) as entries:
            paths = {e.name: e.path for e in entries if e.name.endswith(".log")}
    except OSError:
        return False
    # In a shared HF cache another account can plant a FIFO here, and open() would hang every import.
    def open_regular(path):
        f = open(path, "rb", buffering = 0, opener = lambda p, fl: os.open(p, fl | getattr(os, "O_NONBLOCK", 0)))
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            f.close()
            raise OSError(f"{path} is not a regular file")
        return f
    try:
        with open_regular(manifest_path) as f:
            if os.fstat(f.fileno()).st_size > max_manifest:
                raise ValueError("oversized manifest")
            previous = json.loads(f.read(max_manifest).decode("utf-8"))
        if not isinstance(previous, dict):
            previous = {}
    except Exception:
        previous = {}
    seen, todo = {}, []
    for name, path in paths.items():
        try:
            st = os.stat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        key = [st.st_ino, st.st_size, st.st_mtime_ns]
        cached = previous.get(name)
        start = 0
        if isinstance(cached, list) and len(cached) == 4:
            grown = cached[0] == key[0] and type(cached[1]) is int and 0 < cached[1] < key[1]
            if cached[:3] == key or grown:
                if cached[3]:
                    return True
                if not grown:
                    seen[name] = cached
                    continue
                # Logs are append-only: resume at the old end, overlapping for a split marker.
                start = max(0, cached[1] - keep)
        todo.append((st.st_mtime_ns, name, path, key, start))
    if not todo:
        return False
    buf = bytearray(keep + (1 << 18))
    view = memoryview(buf)
    def scan(f, start, size):
        buf[:keep] = bytes(keep)
        f.seek(start)
        while size > 0 and (n := f.readinto(view[keep : keep + min(size, len(buf) - keep)])):
            if buf.find(marker, 0, keep + n) >= 0:
                return True
            buf[:keep] = buf[n : n + keep]
            size -= n
        return False
    found = False
    for _, name, path, key, start in sorted(todo, reverse = True):
        size = key[1] - start
        try:
            with open_regular(path) as f:
                max_total -= min(size, max_file)
                if max_total < 0:
                    break
                if size <= max_file:
                    found = scan(f, start, size)
                else:
                    half = max_file // 2
                    found = scan(f, key[1] - half, half) or scan(f, start, half)
        except OSError:
            continue
        seen[name] = key + [found]
        if found:
            break
    seen = {**{k: v for k, v in previous.items() if k in paths}, **seen}
    tmp = None
    try:
        # mkstemp, not a fixed name: in a shared HF cache another account could pre-plant a symlink.
        import tempfile
        fd, tmp = tempfile.mkstemp(prefix = f"{manifest_path.name}.", suffix = ".tmp", dir = str(log_dir))
        with os.fdopen(fd, "w", encoding = "utf-8") as f:
            f.write(json.dumps(seen))
        os.replace(tmp, manifest_path)
    except Exception:
        try:
            if tmp is not None:
                os.unlink(tmp)
        except Exception:
            pass
    return found

# Must run before any huggingface_hub import.
from .hf_cache import redirect_hf_cache_if_readonly, _active_caches
redirect_hf_cache_if_readonly()

# HF_XET_HIGH_PERFORMANCE=1 stays opt-in: it can spike RSS by several GB.
from .hf_xet_tuning import apply_xet_env
_, _, xet_cache = _active_caches()
apply_xet_env(throttled = has_429_exact_full_read(xet_cache / "logs") if xet_cache is not None else False)
del has_429_exact_full_read, xet_cache, redirect_hf_cache_if_readonly, _active_caches, apply_xet_env

# NVRTC finds its builtins DLL through PATH, so this must run before torch loads.
from .windows_nvrtc import expose_torch_lib_to_nvrtc as _expose_torch_lib_to_nvrtc

_expose_torch_lib_to_nvrtc()
del _expose_torch_lib_to_nvrtc

if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
    os.environ["HF_HUB_VERBOSITY"] = "info"

os.environ.setdefault("TRITON_DISABLE_LINE_INFO", "1")
os.environ.setdefault("TRITON_FRONT_END_DEBUGGING", "0")

if (os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1") or \
    (os.environ.get("UNSLOTH_COMPILE_DEBUG", "0") == "1"):
    os.environ["TRITON_PRINT_AUTOTUNING"] = "1"
    os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
    os.environ["TRITON_FRONT_END_DEBUGGING"] = "0"
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    os.environ["NCCL_DEBUG"] = "WARN"

if (os.environ.get("UNSLOTH_COMPILE_DEBUG", "0") == "1"):
    # Kept at 0: LLVM debug blocks torch.compile.
    os.environ["TRITON_ENABLE_LLVM_DEBUG"] = "0"
    # Kept at 0: the interpreter is slower and fails on bool types (get_int1_ty).
    os.environ["TRITON_INTERPRET"] = "0"
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


from importlib.util import find_spec
from unsloth_zoo.mlx.runtime import is_mlx_available
from .model_lists import FORCE_FLOAT32

if os.environ.get("UNSLOTH_ZOO_DISABLE_GPU_INIT", "0") != "1":
    from .version_check import warn_about_versions
    warn_about_versions(__version__)
    del warn_about_versions

# Import-time fixes live in unsloth/import_fixes.py and run at import unsloth.

# Apple Silicon MLX mode: torch is absent or unsloth detected MLX.
_is_mlx_only = is_mlx_available()

if _is_mlx_only:
    os.environ["UNSLOTH_ZOO_IS_PRESENT"] = "1"
    UNSLOTH_ZOO_IS_PRESENT = True
    DEVICE_TYPE = "mlx"
    DEVICE_TYPE_TORCH = "mps"
    DEVICE_COUNT = 1
    ALLOW_PREQUANTIZED_MODELS = True
    # MLX skips temporary_patches, so its security guards are installed here.
    from unsloth_zoo.mlx.runtime import install_mlx_security_patches
    install_mlx_security_patches()
    del install_mlx_security_patches
    del _is_mlx_only, is_mlx_available, find_spec
    _SKIP_GPU_INIT = True
else:
    # UNSLOTH_ZOO_DISABLE_GPU_INIT=1 (off by default) is for download-only children like hf_xet_fallback.
    _SKIP_GPU_INIT = os.environ.get("UNSLOTH_ZOO_DISABLE_GPU_INIT", "0") == "1"
    del _is_mlx_only, is_mlx_available
    if _SKIP_GPU_INIT:
        # compiler.py imports DEVICE_TYPE at module scope.
        DEVICE_TYPE = "cpu"
        DEVICE_TYPE_TORCH = "cpu"
        DEVICE_COUNT = 0
        ALLOW_PREQUANTIZED_MODELS = False

_IS_CPU_BACKEND = False

if _SKIP_GPU_INIT:
    from unsloth_zoo.stubs.triton_stub import inject_into_sys_modules as _inject_triton
    _inject_triton()
    # Shadowing a real bitsandbytes install makes bnb-quantized checkpoints unloadable.
    from unsloth_zoo.stubs.bitsandbytes_stub import (
        inject_into_sys_modules as _inject_bnb,
        real_bitsandbytes_available as _real_bnb,
    )
    if not _real_bnb():
        _inject_bnb()
    del _inject_triton, _inject_bnb, _real_bnb

# Old flat MLX module names for downstream code; mlx is imported on first attribute access.
import importlib as _importlib
import sys as _sys
import types as _types

class _LazyMLXAlias(_types.ModuleType):
    __slots__ = ()
    _LEGACY_TO_NEW = {
        "unsloth_zoo.mlx_loader": "unsloth_zoo.mlx.loader",
        "unsloth_zoo.mlx_trainer": "unsloth_zoo.mlx.trainer",
        "unsloth_zoo.mlx_utils": "unsloth_zoo.mlx.utils",
        "unsloth_zoo.mlx_compile": "unsloth_zoo.mlx.compile",
        "unsloth_zoo.mlx_cce": "unsloth_zoo.mlx.cce",
        "unsloth_zoo.mlx_cce.runtime_cce": "unsloth_zoo.mlx.cce.runtime_cce",
    }

    def _resolve(self):
        import importlib, sys
        target = self._LEGACY_TO_NEW[self.__name__]
        real = importlib.import_module(target)
        sys.modules[self.__name__] = real
        return real

    def __getattr__(self, name):
        # Dunder lookups raise AttributeError so torch's sys.modules walk does not import mlx.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        try:
            real = self._resolve()
        except ModuleNotFoundError:
            # torch._inductor's FX hash pickler skips this stub on AttributeError.
            raise AttributeError(name)
        return getattr(real, name)

for _old_name in _LazyMLXAlias._LEGACY_TO_NEW:
    if _old_name in _sys.modules:
        continue
    _sys.modules[_old_name] = _LazyMLXAlias(_old_name)

del _old_name, _importlib, _sys, _types

if not _SKIP_GPU_INIT:
    if find_spec("unsloth") is None:
        raise ImportError("Please install Unsloth via `pip install unsloth`!")
    if find_spec("torch") is None:
        raise ImportError(
            "Unsloth: Pytorch is not installed. Go to https://pytorch.org/.\n"\
            "We also have some installation instructions on our Github page."
        )

if not _SKIP_GPU_INIT:
    _ORIGINAL_PYTORCH_CUDA_ALLOC_CONF = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    _ORIGINAL_PYTORCH_HIP_ALLOC_CONF = os.environ.get("PYTORCH_HIP_ALLOC_CONF")
    _HAS_ORIGINAL_PYTORCH_ALLOC_CONF = "PYTORCH_ALLOC_CONF" in os.environ

    from importlib.metadata import version as importlib_version
    torch_version_raw = str(importlib_version("torch"))
    torch_version = str(re.match(r"[0-9\.]{3,}", torch_version_raw).group(0)).split(".")
    major_torch, minor_torch = torch_version[0], torch_version[1]
    major_torch, minor_torch = int(major_torch), int(minor_torch)
    # Unified PYTORCH_ALLOC_CONF is only read from torch 2.10; <= 2.9.x reads the legacy vars.
    IS_TORCH_2_10_OR_NEWER = (major_torch > 2) or (major_torch == 2 and minor_torch >= 10)
    IS_TORCH_ROCM_BUILD = "+rocm" in torch_version_raw.lower()
    # expandable_segments is unsupported on Windows/WSL.
    def _is_wsl():
        if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
            return True
        # WSL2 Docker sets no WSL_* variables (unslothai/unsloth issue 3511).
        try:
            return "microsoft" in os.uname().release.lower()
        except Exception:
            return False
    IS_WSL_OR_WINDOWS = os.name == "nt" or _is_wsl()
    del _is_wsl

    # Tegra also fails CUDA VMM (unslothai/unsloth issue 2401).
    from .integrated_device import expandable_segments_unsupported
    EXPANDABLE_SEGMENTS_UNSUPPORTED = expandable_segments_unsupported()

    if os.environ.get("UNSLOTH_VLLM_STANDBY", "0") == "0" and not EXPANDABLE_SEGMENTS_UNSUPPORTED:
        if IS_TORCH_2_10_OR_NEWER:
            if "PYTORCH_ALLOC_CONF" not in os.environ:
                os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        else:
            if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = \
                    "expandable_segments:True,"\
                    "roundup_power2_divisions:[32:256,64:128,256:64,>:32]"
            if "PYTORCH_HIP_ALLOC_CONF" not in os.environ:
                os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"
            if "PYTORCH_ALLOC_CONF" not in os.environ:
                os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    elif os.environ.get("UNSLOTH_VLLM_STANDBY", "0") == "1":
        for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF",):
            if "expandable_segments:True" in os.environ.get(key, ""):
                warnings.warn(
                    "Unsloth: `UNSLOTH_VLLM_STANDBY` is on, but requires `expandable_segments` to be off. "\
                    "We will remove `expandable_segments`.",
                    stacklevel = 2,
                )
                os.environ[key] = re.sub(r"expandable\_segments\:True\,?", "", os.environ[key])

    def delete_key(key):
        if key in os.environ: del os.environ[key]


    def remove_expandable_segments(key):
        value = os.environ.get(key, "")
        if "expandable_segments" not in value:
            return
        parts = []
        for part in value.split(","):
            part = part.strip()
            if not part:
                continue
            if part.startswith("expandable_segments:"):
                continue
            parts.append(part)
        if parts:
            os.environ[key] = ",".join(parts)
        else:
            delete_key(key)


    def clean_expandable_segments_value(value):
        if value is None or "expandable_segments" not in value:
            return value
        parts = []
        for part in value.split(","):
            part = part.strip()
            if not part:
                continue
            if part.startswith("expandable_segments:"):
                continue
            parts.append(part)
        return ",".join(parts) if len(parts) else None


    if (major_torch < 2):
        raise ImportError("Unsloth only supports Pytorch 2 for now. Please update your Pytorch to 2.1.\n"\
                          "We have some installation instructions on our Github page.")
    elif (major_torch == 2) and (minor_torch < 2):
        delete_key("PYTORCH_CUDA_ALLOC_CONF")
        delete_key("PYTORCH_HIP_ALLOC_CONF")
        delete_key("PYTORCH_ALLOC_CONF")
    elif IS_WSL_OR_WINDOWS:
        remove_expandable_segments("PYTORCH_CUDA_ALLOC_CONF")
        remove_expandable_segments("PYTORCH_HIP_ALLOC_CONF")
        remove_expandable_segments("PYTORCH_ALLOC_CONF")

    # No roundup fallback on unified memory (wastes shared RAM); must run before torch import.
    if EXPANDABLE_SEGMENTS_UNSUPPORTED:
        remove_expandable_segments("PYTORCH_CUDA_ALLOC_CONF")
        remove_expandable_segments("PYTORCH_HIP_ALLOC_CONF")
        remove_expandable_segments("PYTORCH_ALLOC_CONF")

    # Must run before device_type imports torch, whose init can read HIP allocator settings.
    if IS_TORCH_ROCM_BUILD:
        remove_expandable_segments("PYTORCH_CUDA_ALLOC_CONF")
        remove_expandable_segments("PYTORCH_HIP_ALLOC_CONF")
        remove_expandable_segments("PYTORCH_ALLOC_CONF")
        delete_key("PYTORCH_CUDA_ALLOC_CONF")
        delete_key("PYTORCH_HIP_ALLOC_CONF")

    # Skipping import of cpp extensions due to incompatible torch version https://github.com/pytorch/ao/issues/2919
    import logging
    torchao_logger = logging.getLogger("torchao")
    class HideLoggingMessage(logging.Filter):
        __slots__ = "text",
        def __init__(self, text): self.text = text
        def filter(self, x): return not (self.text in x.getMessage())

    torchao_logger.addFilter(HideLoggingMessage("Skipping import"))
    del logging, torchao_logger, HideLoggingMessage

    from .device_type import (
        is_hip,
        get_device_type,
        DEVICE_TYPE,
        DEVICE_TYPE_TORCH,
        DEVICE_COUNT,
        ALLOW_PREQUANTIZED_MODELS,
    )

    # RTX Spark and DGX Spark: bf16 products of a few rows (batch decode) are wrong with cuBLASLt before 13.11.
    from unsloth_zoo_downloads.biased_linear import register_reduction as _register_reduction
    _register_reduction()
    del _register_reduction
    IS_HIP_RUNTIME = (DEVICE_TYPE == "hip") or bool(is_hip())
    _IS_CPU_BACKEND = DEVICE_TYPE == "cpu"

    if IS_TORCH_2_10_OR_NEWER:
        if not _HAS_ORIGINAL_PYTORCH_ALLOC_CONF:
            promoted = _ORIGINAL_PYTORCH_CUDA_ALLOC_CONF
            if promoted is None:
                promoted = _ORIGINAL_PYTORCH_HIP_ALLOC_CONF
            # UNSLOTH_DISABLE_ALLOC_FALLBACK=1 skips the later strip on Windows and WSL.
            if (
                os.environ.get("UNSLOTH_VLLM_STANDBY", "0") == "1"
                or IS_TORCH_ROCM_BUILD
                or EXPANDABLE_SEGMENTS_UNSUPPORTED
                or IS_WSL_OR_WINDOWS
            ):
                promoted = clean_expandable_segments_value(promoted)
            if promoted is not None:
                os.environ["PYTORCH_ALLOC_CONF"] = promoted
        delete_key("PYTORCH_CUDA_ALLOC_CONF")
        delete_key("PYTORCH_HIP_ALLOC_CONF")

    if IS_HIP_RUNTIME:
        if IS_TORCH_2_10_OR_NEWER:
            # expandable_segments is unsupported on HIP.
            remove_expandable_segments("PYTORCH_ALLOC_CONF")
            delete_key("PYTORCH_CUDA_ALLOC_CONF")
            delete_key("PYTORCH_HIP_ALLOC_CONF")
        else:
            if "PYTORCH_HIP_ALLOC_CONF" not in os.environ and "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
                os.environ["PYTORCH_HIP_ALLOC_CONF"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"]
                delete_key("PYTORCH_CUDA_ALLOC_CONF")
            if "PYTORCH_HIP_ALLOC_CONF" not in os.environ and "PYTORCH_ALLOC_CONF" in os.environ:
                os.environ["PYTORCH_HIP_ALLOC_CONF"] = os.environ["PYTORCH_ALLOC_CONF"]
                delete_key("PYTORCH_ALLOC_CONF")
            # expandable_segments is not supported on ROCm/HIP
            remove_expandable_segments("PYTORCH_HIP_ALLOC_CONF")
            remove_expandable_segments("PYTORCH_ALLOC_CONF")
            delete_key("PYTORCH_CUDA_ALLOC_CONF")
    elif DEVICE_TYPE == "cuda" and not IS_HIP_RUNTIME and not IS_TORCH_2_10_OR_NEWER:
        delete_key("PYTORCH_HIP_ALLOC_CONF")
        delete_key("PYTORCH_ALLOC_CONF")

    # torch has started the driver by now, so ask it (unslothai/unsloth issue 1446: NVIDIA vGPU).
    _alloc_key = "PYTORCH_ALLOC_CONF" if IS_TORCH_2_10_OR_NEWER else "PYTORCH_CUDA_ALLOC_CONF"
    _CUDA_VMM_REFUSED = False
    if (
        DEVICE_TYPE == "cuda" and not IS_HIP_RUNTIME and not IS_WSL_OR_WINDOWS
        and "expandable_segments:True" in os.environ.get(_alloc_key, "")
    ):
        from .integrated_device import cuda_vmm_refused
        _CUDA_VMM_REFUSED = cuda_vmm_refused()
        del cuda_vmm_refused
        if _CUDA_VMM_REFUSED:
            remove_expandable_segments(_alloc_key)

    # Windows, WSL and vGPU lack expandable_segments; this limits fragmentation (unslothai/unsloth#7203).
    if (
        (IS_WSL_OR_WINDOWS or _CUDA_VMM_REFUSED)
        and DEVICE_TYPE == "cuda" and not IS_HIP_RUNTIME
        and os.environ.get("UNSLOTH_VLLM_STANDBY", "0") == "0"
        and os.environ.get("UNSLOTH_DISABLE_ALLOC_FALLBACK", "0") == "0"
        and not (major_torch == 2 and minor_torch < 2)
    ):
        remove_expandable_segments(_alloc_key)
        # An explicit empty value opts out, as gradient_checkpointing.py advises.
        if _alloc_key not in os.environ:
            os.environ[_alloc_key] = "roundup_power2_divisions:[32:256,64:128,256:64,>:32]"

    if _CUDA_VMM_REFUSED:
        # torch may have read the variable already.
        import torch as _torch
        _setter = getattr(_torch._C, "_accelerator_setAllocatorSettings", None) or getattr(
            _torch._C, "_cuda_cudaCachingAllocator_set_allocator_settings", None
        )
        if _setter is not None:
            _setter(",".join(x for x in (os.environ.get(_alloc_key), "expandable_segments:False") if x))
        del _torch, _setter
    del _alloc_key, _CUDA_VMM_REFUSED

    # CCE fails on torch 2.8 and above with OutOfResources on shared memory.
    if (major_torch >= 2 and minor_torch >= 8) or (major_torch > 2):
        os.environ["UNSLOTH_ENABLE_CCE"] = "0"
    elif DEVICE_TYPE == "hip":
        os.environ["UNSLOTH_ENABLE_CCE"] = "0"

    # DISABLE_ADDMM_HIP_LT is read at addmm dispatch, so it acts even where the setter is a no-op (Windows).
    if IS_HIP_RUNTIME:
        import sys as _sys
        from . import rocm_blas as _rocm_blas
        try:
            import torch as _torch
        except Exception:
            _torch = None
        _rocm_arch = _rocm_blas.rocm_arch(_torch) if _torch is not None else ""
        _rocm_blas.ROCM_BLAS_STATE["arch"] = _rocm_arch
        if _torch is not None:
            # RX 9070 / R9700: some matmul kernels of both libraries return wrong numbers now and then.
            from . import rocm_gemm_tables as _rocm_gemm_tables
            _rocm_gemm_tables.protect(_torch, _rocm_blas.visible_archs(_torch))
        # Before the setdefaults below, which training must not read as a user pin.
        _rocm_blas.ROCM_BLAS_STATE["user_pinned"] = _rocm_blas.user_pinned()
        _backend = _rocm_blas.import_backend(_rocm_arch)
        _rocm_blas.ROCM_BLAS_STATE["import"] = _backend
        if _torch is not None:
            from .rocm_sdpa_layout import fix_flash_backward_layout as _fix_flash_backward_layout
            _fix_flash_backward_layout(_torch)
            del _fix_flash_backward_layout
        _user_wants_lt = any(
            os.environ.get(_k, "").strip().lower() in ("1", "on", "true", "yes")
            for _k in _rocm_blas.USER_PINS
        )
        if _backend == "rocblas" or (
            _backend is None and _rocm_arch in _rocm_blas.RDNA_ARCHES and not _user_wants_lt
            and _rocm_blas.prefer_rocblas_flag() is not False
        ):
            os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
            os.environ.setdefault("TORCH_BLAS_PREFER_CUBLASLT", "0")
            os.environ.setdefault("DISABLE_ADDMM_HIP_LT", "1")
        if _backend == "rocblas" and _sys.platform != "win32" and _torch is not None:
            _rocm_blas.set_blas_backend(_torch, "rocblas")
        elif _backend == "hipblaslt" and _torch is not None:
            _rocm_blas.ROCM_BLAS_STATE["applied"] = _rocm_blas.set_blas_backend(_torch, "hipblaslt")
            if not _rocm_blas.ROCM_BLAS_STATE["applied"]:
                _rocm_blas._warn_not_applied("hipblaslt")
        if _torch is not None:
            _rocm_gemm_tables.check_late(_torch)
            del _rocm_gemm_tables
        del _torch, _rocm_arch, _sys, _rocm_blas, _backend, _user_wants_lt
    del remove_expandable_segments, delete_key, IS_HIP_RUNTIME, IS_TORCH_2_10_OR_NEWER, IS_WSL_OR_WINDOWS, IS_TORCH_ROCM_BUILD, major_torch, minor_torch, torch_version, torch_version_raw, importlib_version, find_spec
    del clean_expandable_segments_value
    del expandable_segments_unsupported, EXPANDABLE_SEGMENTS_UNSUPPORTED
    del _ORIGINAL_PYTORCH_CUDA_ALLOC_CONF, _ORIGINAL_PYTORCH_HIP_ALLOC_CONF, _HAS_ORIGINAL_PYTORCH_ALLOC_CONF

    if not ("UNSLOTH_IS_PRESENT" in os.environ):
        raise ImportError("Please install Unsloth via `pip install unsloth`!")

    if not _IS_CPU_BACKEND:
        try:
            print("🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.")
        except:
            print("Unsloth: Will patch your computer to enable 2x faster free finetuning.")

    os.environ["UNSLOTH_ZOO_IS_PRESENT"] = "1"

if not _SKIP_GPU_INIT and not _IS_CPU_BACKEND:
    # Before vLLM imports flashinfer, which can point Triton at an older system ptxas for sm_100+.
    from .triton_ptxas import keep_newest_blackwell_ptxas as _keep_newest_blackwell_ptxas
    _keep_newest_blackwell_ptxas()
    del _keep_newest_blackwell_ptxas
    # After the pin, which picks the ptxas this one wraps.
    from .triton_ptxas import fix_sm120_division as _fix_sm120_division
    _fix_sm120_division()
    del _fix_sm120_division

    try:
        from .triton_autotune_lock import install_autotune_lock as _install_autotune_lock
        _install_autotune_lock()
        del _install_autotune_lock
    except Exception:
        pass
    try:
        from .triton_kernel_load import install_kernel_load_retry as _install_kernel_load_retry
        _install_kernel_load_retry()
        del _install_kernel_load_retry
    except Exception:
        pass

    from unsloth_zoo.temporary_patches import (
        encode_conversations_with_harmony,
    )

    try:
        from unsloth_zoo.fused_losses.forward_install import install_modeling_import_hook as _install_fused_forward
        _install_fused_forward()
        del _install_fused_forward
    except Exception:
        pass
    from .rl_environments import (
        check_python_modules,
        create_locked_down_function,
        execute_with_time_limit,
        Benchmarker,
        is_port_open,
        launch_openenv,
    )

    try:
        # Pydantic warns that frozen=True has no effect in type-statement aliases or union members.
        from pydantic.warnings import UnsupportedFieldAttributeWarning
        warnings.filterwarnings(action = "ignore", category = UnsupportedFieldAttributeWarning)
        del UnsupportedFieldAttributeWarning
    except:
        pass
elif not _SKIP_GPU_INIT and _IS_CPU_BACKEND:
    from .rl_environments import (
        check_python_modules,
        create_locked_down_function,
        execute_with_time_limit,
        Benchmarker,
        is_port_open,
        launch_openenv,
    )

if not _SKIP_GPU_INIT:
    del os, warnings, re


# Lazy: .device_type imports torch, which the download-only child never needs.
_LAZY_DEVICE_CONSTANTS = frozenset((
    "DEVICE_TYPE",
    "DEVICE_TYPE_TORCH",
    "DEVICE_COUNT",
    "ALLOW_PREQUANTIZED_MODELS",
))


def __getattr__(name):
    if name not in _LAZY_DEVICE_CONSTANTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import device_type as _device_type
    value = getattr(_device_type, name)
    globals()[name] = value
    return value
