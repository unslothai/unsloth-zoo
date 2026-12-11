# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

__all__ = [
    "Version",
    "_get_dtype",
    "device_guard",
    "is_main_process",
    "is_distributed",
    "current_rank",
    "distributed_function",
    "distributed_any",
    "torch_distributed_get_rank",
    "is_activation_checkpointing",
]

from packaging.version import Version as TrueVersion
from importlib.metadata import version as importlib_version, PackageNotFoundError
import torch
import torch.distributed as dist
import os
import time
import contextlib
import traceback
import re
import pathlib
from typing import Optional
from filelock import FileLock
import ast
import inspect
import linecache
import sys

# file -> (linecache lines, {qualname: 0-based line}); valid while linecache keeps the same list.
_CLASS_LINES = {}


def _class_lines(lines):
    # Same walk and first-match-wins as inspect._ClassFinder (identical on 3.9 - 3.12).
    found = {}
    stack = []

    def visit(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stack.extend((child.name, "<locals>"))
                visit(child)
                del stack[-2:]
            elif isinstance(child, ast.ClassDef):
                stack.append(child.name)
                first = child.decorator_list[0] if child.decorator_list else child
                found.setdefault(".".join(stack), first.lineno - 1)
                visit(child)
                stack.pop()
            else:
                visit(child)

    visit(ast.parse("".join(lines)))
    return found


def _class_source(cls):
    """inspect.getsource(cls), parsing each module once instead of per class on Python < 3.13."""
    if sys.version_info >= (3, 13) or not isinstance(cls, type) or hasattr(cls, "__wrapped__"):
        return inspect.getsource(cls)
    try:
        file = inspect.getsourcefile(cls)
        if not file:
            return inspect.getsource(cls)
        linecache.checkcache(file)
        module = inspect.getmodule(cls, file)
        lines = linecache.getlines(file, module.__dict__ if module else None)
        entry = _CLASS_LINES.get(file)
        if entry is None or entry[0] is not lines:
            entry = _CLASS_LINES[file] = (lines, _class_lines(lines))
        lnum = entry[1].get(cls.__qualname__)
    except Exception:
        lnum = None
    if lnum is None:
        return inspect.getsource(cls)
    return "".join(inspect.getblock(lines[lnum:]))

# Precompiled: torch 2.11 Dynamo tracing re.match through re._compile corrupts Python's regex cache.
_PACKAGE_NAME_RE = re.compile(r'^[A-Za-z](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$')
_VERSION_NUMBER_RE = re.compile(r"[0-9]+(?:\.[0-9]+)*")


def Version(version):
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        if isinstance(version, TrueVersion):
            return version

        raw = None
        package_name = None

        if isinstance(version, str):
            # Treat as a package name (e.g. "trl") if it matches the pattern,
            # else as a literal version string.
            if _PACKAGE_NAME_RE.match(version):
                try:
                    raw = importlib_version(version)
                    package_name = version
                except PackageNotFoundError:
                    raw = version  # Fall back to treating as version string
            else:
                raw = version
        else:
            package_name = getattr(version, "__name__", None) or getattr(version, "__package__", None)
            raw = getattr(version, "__version__", None)
            if raw in (None, "", "unknown") and package_name:
                try:
                    raw = importlib_version(package_name)
                except PackageNotFoundError:
                    raw = None

        if raw in (None, ""):
            raw = str(version)

        raw = str(raw)

        if raw == "unknown" and package_name:
            try:
                raw = importlib_version(package_name)
            except PackageNotFoundError:
                pass

        # First try matching from the start, then search anywhere in the string.
        match = _VERSION_NUMBER_RE.match(raw)
        match_at_start = match is not None
        if match is None:
            match = _VERSION_NUMBER_RE.search(raw)
            match_at_start = False
        if match is None:
            raise ValueError(f"Invalid version format: {raw}")

        new_version = match.group(0).rstrip(".")
        if match_at_start and new_version != raw:
            new_version += ".1" # for dev / alpha / beta / rc
        return TrueVersion(new_version)
    except:
        from inspect import getframeinfo, stack
        caller = getframeinfo(stack()[1][0])
        raise RuntimeError(
            f"Unsloth: Could not get version for `{version}`\n"\
            f"File name = [{caller.filename}] Line number = [{caller.lineno}]"
        )
pass


__DTYPE_MAP = {
    "float32": torch.float32,
    torch.float32: torch.float32,
    "float16": torch.float16,
    torch.float16: torch.float16,
    "bfloat16": torch.bfloat16,
    torch.bfloat16: torch.bfloat16,
}
def _get_dtype(dtype):
    try:
        return __DTYPE_MAP[dtype]
    except:
        if type(dtype) is str:
            dtype = dtype.lower()
            return getattr(torch, dtype, None)
        elif isinstance(dtype, torch.dtype):
            return dtype
    return None
pass


def device_guard(tensor):
    """Make tensor's device current: torch.ldexp (>= 2.12) launches on the current device."""
    device = tensor.device
    backend = getattr(torch, device.type, None) if device.type in ("cuda", "xpu") else None
    guard = getattr(backend, "device", None)
    if guard is None or device.index is None:
        return contextlib.nullcontext()
    return guard(device)
pass


import functools


def _config_get(config, name, default = None):
    """getattr, but a per-layer attribute of a heterogeneous config (Gemma-4 head_dim) gives its largest layer's
    value: transformers >= 5.15 raises on the global read, or returns one layer's value under
    allow_global_per_layer_attribute_access."""
    try:
        value, per_layer = getattr(config, name), False
    except AttributeError:
        value, per_layer = None, False
    except Exception:
        value, per_layer = None, True
    if not per_layer:
        try:
            per_layer = name in (getattr(config, "per_layer_attributes", None) or ())
        except Exception:
            per_layer = False
    values = []
    if per_layer:
        try:
            layers = getattr(config, "per_layer_config", None)
            layers = list(layers) if layers is not None else []
            values = [v for v in (getattr(layer, name, None) for layer in layers) if v is not None]
        except Exception:
            values = []
    if not values and value is not None:   # the global value only when no layer gives one
        values = [value]
    try:
        return max(values) if values else default
    except Exception:
        return default if value is None else value
pass


# ROCm on Windows ships a torch.distributed stub missing these attributes
# (https://github.com/ROCm/TheRock/issues/3284), so only the stub takes the AttributeError path.
try:
    torch_distributed_is_initialized = dist.is_initialized
    torch_distributed_is_torchelastic_launched = dist.is_torchelastic_launched
    torch_distributed_get_rank = dist.get_rank
except AttributeError:
    torch_distributed_is_initialized = lambda *args, **kwargs: False
    torch_distributed_is_torchelastic_launched = lambda *args, **kwargs: False
    torch_distributed_get_rank = lambda *args, **kwargs: 0

def is_main_process():
    if torch_distributed_is_initialized():
        return torch_distributed_get_rank() == 0
    elif torch_distributed_is_torchelastic_launched():
        # accelerate launch calls init_process_group later
        return os.environ.get("RANK", "0") == "0"
    return True
pass

def is_distributed():
    return torch_distributed_is_initialized() or torch_distributed_is_torchelastic_launched()
pass

def current_rank():
    """Best effort rank, for diagnostics only. RANK is unset outside a launcher."""
    if torch_distributed_is_initialized():
        return torch_distributed_get_rank()
    return os.environ.get("RANK", "0")
pass

def distributed_function(n = 1, function = None, *args, **kwargs):
    assert function is not None

    # Runs without an initialized process group (not distributed, or torchrun before
    # init_process_group(), e.g. at import); see https://github.com/unslothai/unsloth/issues/3703
    if not torch_distributed_is_initialized():
        out = function(*args, **kwargs)
        return out if n == 1 else out

    # (ok, value) envelope: a raise on main must reach peers, else they hang until PG timeout.
    error = None
    if is_main_process():
        try:
            out = function(*args, **kwargs)
            envelope = (True, out if n == 1 else list(out))
        except BaseException as exception:
            error = exception
            message = "".join(traceback.format_exception_only(type(exception), exception)).strip()
            envelope = (False, message)
    else:
        envelope = None
    obj_list = [envelope]

    device = _collective_device()
    dist.broadcast_object_list(obj_list, src = 0, device = device)
    ok, value = obj_list[0]
    if not ok:
        if error is not None: raise error
        raise RuntimeError(
            f"Unsloth: distributed_function `{getattr(function, '__name__', function)}` "
            f"failed on rank 0: {value}"
        )
    if device.type == "cuda" and device.index is not None:
        dist.barrier(device_ids = [device.index])
    else:
        dist.barrier()

    return value
pass

def _collective_device():
    """This rank's device: NCCL object collectives default to cuda:0 until set_device.
    Prefer the bound device, then the caller's current device, then LOCAL_RANK."""
    try:
        device_type = dist.distributed_c10d._get_object_coll_device()
    except Exception:
        device_type = "cuda" if "nccl" in str(dist.get_backend()).lower() else "cpu"
    if device_type != "cuda":
        if device_type == "cpu" or not hasattr(torch, device_type):
            return torch.device("cpu")
        return torch.device(device_type, getattr(torch, device_type).current_device())

    try:
        bound = dist.distributed_c10d._get_default_group().bound_device_id
    except Exception:
        bound = None
    if bound is not None:
        return bound
    if torch.cuda.is_initialized() and torch.cuda.current_device() != 0:
        return torch.device("cuda", torch.cuda.current_device())
    try:
        local_rank = int(os.environ.get("LOCAL_RANK", ""))
    except ValueError:
        local_rank = -1
    if 0 <= local_rank < torch.cuda.device_count():
        return torch.device("cuda", local_rank)
    return torch.device("cuda", torch.cuda.current_device())
pass

def distributed_any(value):
    """True when `value` is truthy on any rank. Every rank has to call this.

    distributed_function() only mirrors rank 0, which is wrong when the condition
    is rank-local and guards a collective.
    """
    if not torch_distributed_is_initialized():
        return bool(value)

    # Not all_gather_object: its NCCL buffers land on cuda:0 before set_device.
    flag = torch.tensor([1 if value else 0], dtype = torch.int32, device = _collective_device())
    dist.all_reduce(flag, op = dist.ReduceOp.MAX)
    return bool(flag.item())
pass

def _lock_path_for(target: str) -> str:
    """ str needs to be a valid file path """
    locks_dir = pathlib.Path(target).parent / ".locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    return str(locks_dir / f".lock.{pathlib.Path(target).name}")

def get_lock(target: str, timeout: Optional[int] = None) -> FileLock:
    """Get a FileLock for `target`.

    timeout defaults to env UNSLOTH_LOCK_TIMEOUT, otherwise 10 seconds.
    """
    lock_path = _lock_path_for(target)
    if timeout is None:
        timeout = int(os.environ.get("UNSLOTH_LOCK_TIMEOUT", "10"))
    return FileLock(lock_path, timeout=timeout)


def get_quant_type(config):
    quant_config = getattr(config, 'quantization_config', None)
    if quant_config:
        if isinstance(quant_config, dict):
            return quant_config.get('quant_method', None)
        # A config object (BitsAndBytesConfig, TorchAoConfig, ...) holds the method as an enum; its value is the
        # same string a checkpoint's config.json stores, and unlike the enum it hashes like that string.
        quant_method = getattr(quant_config, 'quant_method', None)
        return getattr(quant_method, 'value', quant_method)
    return None

# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


def _is_out_of_memory(error):
    """True for a device or host out-of-memory error, also when a compile error carries it (inner_exception /
    __cause__). An out-of-memory capability probe says nothing about the capability: record no verdict."""
    oom = getattr(torch, "OutOfMemoryError", None)
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, MemoryError) or (isinstance(oom, type) and isinstance(error, oom)):
            return True
        if "out of memory" in str(error).lower():
            return True
        error = getattr(error, "inner_exception", None) or error.__cause__
    return False


def is_activation_checkpointing(model, default = False):
    """Whether activation (gradient) checkpointing is on for ``model``, read quietly.

    transformers 5.23 renamed ``PreTrainedModel.is_gradient_checkpointing`` to
    ``is_activation_checkpointing`` and left the old name as a property that emits a
    FutureWarning on every read (removed in v6). Read the new name first and fall back
    to the old one (transformers 4.57.6 .. 5.22, TRL wrappers that set it as a plain
    attribute), then ``default`` when the object has neither.
    """
    for name in ("is_activation_checkpointing", "is_gradient_checkpointing"):
        try:
            return getattr(model, name)
        except AttributeError:
            continue
    return default
