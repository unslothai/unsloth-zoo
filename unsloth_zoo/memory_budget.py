# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import functools
import math
import os
import sys

import torch

from unsloth_zoo.device_type import DEVICE_TYPE

__all__ = [
    "get_max_flat_qlen",
    "_default_target_gb",
    "_loss_target_gb",
    "_host_target_gb",
    "windows_spare_bytes",
    "cuda_free_bytes",
    "cuda_usable_bytes",
    "cuda_reusable_bytes",
    "host_memory_bytes",
    "spare_host_ram_bytes",
]

def _max_flat_qlen(
    hd = 4096,
    mlp_size = 14336,
    nbytes = 2,
    target_gb = 0.5,
    padded_length = 64,
):
    # Saved tensors are 10*hd per token (2 norms, 2 residual, 4 QKVO, 2 attention); MLP terms added.
    numerator = target_gb * 1024 * 1024 * 1024 / nbytes - (3*hd*mlp_size)
    denominator = (10*hd + 3*mlp_size + hd)
    max_flat_qlen = math.ceil(numerator / denominator)
    max_flat_qlen = max(padded_length, (max_flat_qlen // padded_length) * padded_length)
    return max_flat_qlen
pass

get_max_flat_qlen = functools.cache(_max_flat_qlen)


def _default_target_gb(device = None):
    # Current device, never GPU 0: under torchrun GPU 0 is the wrong card and opens a CUDA context.
    index = None
    if device is not None:
        if not isinstance(device, torch.device):
            device = torch.device(device)
        if device.type in ("cpu", "meta", "mps"):
            return _host_target_gb()
        index = device.index
    if DEVICE_TYPE in ("cuda", "hip") and torch.cuda.is_available():
        return cuda_usable_bytes(index) / 1024 / 1024 / 1024 * 0.5
    if DEVICE_TYPE == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        # torch.xpu.mem_get_info raises on some Intel GPUs; host RAM would overshoot VRAM, so use a small default.
        try:
            free = torch.xpu.mem_get_info(index)[0]
            return free / 1024 / 1024 / 1024 * 0.5
        except Exception:
            return 4.0
    if DEVICE_TYPE == "npu" and hasattr(torch, "npu"):
        try:
            free = torch.npu.mem_get_info(index)[0]
            return free / 1024 / 1024 / 1024 * 0.5
        except Exception:
            return 4.0
    return _host_target_gb()
pass

# Below Unsloth's 4 GiB reserve for Windows: at 0 the fused loss raises and chunks fall back to their full size.
_SMALLEST_WINDOWS_BUDGET = 1 << 30

def windows_spare_bytes(free, index = None):
    """Caps `free` where Windows charges card memory to its own limit (RTX Spark); Unsloth knows that limit."""
    limit = sys.modules.get("unsloth._windows_commit")
    return free if limit is None else limit.spare_gpu_bytes(free, index)
pass

def cuda_free_bytes(index = None):
    """(free, total) as torch.cuda.mem_get_info gives them, with `free` capped at what Windows can still give."""
    free, total = torch.cuda.mem_get_info(index)
    return min(free, max(windows_spare_bytes(free, index), _SMALLEST_WINDOWS_BUDGET)), total
pass

def cuda_usable_bytes(index = None):
    """Free bytes on the device, capped by set_per_process_memory_fraction when it is set."""
    free, total = cuda_free_bytes(index)
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if get_fraction is None:
        return free
    try:
        fraction = float(get_fraction(index))
        if not (0.0 < fraction < 1.0):
            return free
        allocated = int(torch.cuda.memory_allocated(index))
        return max(0, min(free, int(total * fraction) - allocated))
    except Exception:
        return free
pass

def cuda_reusable_bytes(index = None, windows_limit = False):
    """(usable, total) bytes: free plus cached unallocated blocks, capped by set_per_process_memory_fraction."""
    # Without windows_limit for offloading decisions: on a shared-memory card host copies count against it too.
    free, total = cuda_free_bytes(index) if windows_limit else torch.cuda.mem_get_info(index)
    allocated = int(torch.cuda.memory_allocated(index))
    usable = int(free) + max(int(torch.cuda.memory_reserved(index)) - allocated, 0)
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    try:
        fraction = float(get_fraction(index)) if get_fraction is not None else 1.0
    except Exception:
        fraction = 1.0
    if 0.0 < fraction < 1.0:
        usable = max(0, min(usable, int(total * fraction) - allocated))
    return usable, int(total)
pass

# On a full card a loss chunk of this size costs nothing: the backward of the first layer needs far more than that.
_LEAST_LOSS_GB = 1 / 32
# What torch holds unused can be in pieces: a larger share of it makes torch give its blocks back and ask for new ones.
_UNUSED_LOSS_GB = 1 / 4

def _loss_target_gb(device = None):
    """_default_target_gb, or part of what torch holds unused: on a nearly full card the driver has nothing left."""
    target = _default_target_gb(device)
    if DEVICE_TYPE not in ("cuda", "hip") or (device is not None and torch.device(device).type != "cuda"):
        return target
    if target >= _UNUSED_LOSS_GB:
        return target
    try:
        index = None if device is None else torch.device(device).index
        unused = int(torch.cuda.memory_reserved(index)) - int(torch.cuda.memory_allocated(index))
    except Exception:
        return target
    return max(target, min(unused / 1024 / 1024 / 1024 * 0.5, _UNUSED_LOSS_GB), _LEAST_LOSS_GB)
pass

def _host_target_gb():
    try:
        return host_memory_bytes()[1] / 1024 / 1024 / 1024 * 0.5
    except Exception:
        return 4.0
pass


# psutil reports the whole machine inside a container; 0 restores that reading.
HOST_BUDGET_CGROUP_ENV = "UNSLOTH_HOST_BUDGET_CGROUP"


def _cgroup_memory_bounds():
    """(smallest limit, smallest headroom); file LRU pages count as free because they are reclaimable."""
    if os.environ.get(HOST_BUDGET_CGROUP_ENV, "").strip().lower() in ("0", "off", "false", "no"):
        return None, None
    try:
        from unsloth_zoo.hf_xet_tuning import (
            _cgroup_v1_dirs,
            _cgroup_v2_dirs,
            _parse_limit,
            _read_first_line,
        )
    except Exception:
        return None, None

    def _int(raw):
        try: return int(raw.strip()) if raw else None
        except ValueError: return None

    def _file_lru(directory, names):
        try:
            with open(directory / "memory.stat", "r") as f:
                stat = dict(line.split()[:2] for line in f if len(line.split()) >= 2)
        except OSError:
            return 0
        return sum(_int(stat.get(name)) or 0 for name in names)

    limits, headroom = [], []
    dirs = [(d, ("memory.max", "memory.high"), "memory.current", ("active_file", "inactive_file"))
            for d in _cgroup_v2_dirs()]
    dirs += [(d, ("memory.limit_in_bytes",), "memory.usage_in_bytes", ("total_active_file", "total_inactive_file"))
             for d in _cgroup_v1_dirs("memory")]
    for directory, limit_names, usage_name, lru_names in dirs:
        found = [_parse_limit(_read_first_line(directory / name)) for name in limit_names]
        found = [value for value in found if value is not None]
        if not found:
            continue
        limit = min(found)
        used = _int(_read_first_line(directory / usage_name))
        limits.append(limit)
        headroom.append(limit if used is None else limit - max(0, used - _file_lru(directory, lru_names)))
    if not limits:
        return None, None
    return min(limits), max(0, min(headroom))
pass


# Windows fails an allocation once the commit charge reaches the commit limit, however much RAM is free.
HOST_BUDGET_COMMIT_ENV = "UNSLOTH_HOST_BUDGET_COMMIT"


def _windows_commit_headroom():
    if os.name != "nt" or os.environ.get(HOST_BUDGET_COMMIT_ENV, "").strip().lower() in ("0", "off", "false", "no"):
        return None
    from unsloth_zoo.integrated_device import _windows_memory_status
    status = _windows_memory_status()
    # ullAvailPageFile is the commit headroom, not the page file's free space.
    return int(status.ullAvailPageFile) if status is not None and status.ullTotalPageFile else None
pass


def host_memory_bytes():
    """(total, available) host RAM in bytes, capped by cgroup limits and the Windows commit headroom."""
    import psutil
    vm = psutil.virtual_memory()
    total, available = getattr(vm, "total", None), vm.available
    limit, headroom = _cgroup_memory_bounds()
    if limit is not None and total is not None:
        total = min(total, limit)
    if headroom is not None:
        available = min(available, headroom)
    commit = _windows_commit_headroom()
    if commit is not None:
        available = min(available, commit)
    return total, available
pass

def spare_host_ram_bytes(keep_free = 0.25, held = 0):
    """Host RAM this process may take for optional copies while keep_free of it stays free, plus the bytes `held` for them. Ask right before each allocation."""
    total, available = host_memory_bytes()
    try:
        ranks = max(1, int(os.environ.get("LOCAL_WORLD_SIZE") or 1))
    except ValueError:
        ranks = 1
    return max(0, int(available - total * keep_free) // ranks + held)
pass
