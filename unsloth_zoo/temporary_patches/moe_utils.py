# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import torch
import torch.nn.functional as F
from collections import OrderedDict
import contextlib
import inspect
import json
import math
import operator
import os
import shutil
import stat
import tempfile
import sys
import threading
import time
import types
import warnings
import importlib
import importlib.util
from typing import Optional, Tuple
from torch.autograd import Function
from unsloth_zoo.mlx import is_mlx_available
from unsloth_zoo.fake_tensors import dispatch_modes_active, is_cpp_fake_tensor
from unsloth_zoo.memory_budget import cuda_free_bytes
from unsloth_zoo.rocm_build import is_rocm_torch
from unsloth_zoo.out_of_memory import is_out_of_memory, out_of_memory_errors
from unsloth_zoo.rocm_gemm_ktail import ktail_pad, spare_rows
from unsloth_zoo.mxfp4_dequant import is_mxfp4_expert_param
from unsloth_zoo.packed_experts import is_new_packed_expert_param, is_packed_expert_param, packed_param_transposed
from unsloth_zoo.packed_experts import CPU_BF16_NATIVE as _CPU_BF16_NATIVE

UNSLOTH_COMPILE_LOCATION = os.environ.get(
    "UNSLOTH_COMPILE_LOCATION", "unsloth_compiled_cache"
)

try:
    import bitsandbytes as bnb
    from bitsandbytes.nn import Params4bit
    # The zoo's bitsandbytes stub has placeholder objects, not classes: a non-class means no bitsandbytes.
    HAS_BNB = isinstance(Params4bit, type)
    if not HAS_BNB:
        Params4bit = None
except Exception:
    # A bitsandbytes mismatched with torch can fail its own import with AttributeError.
    HAS_BNB = False
    Params4bit = None

if not isinstance(Params4bit, type):
    # The macOS bitsandbytes build may expose a non-class Params4bit, which makes isinstance raise TypeError.
    HAS_BNB = False
    Params4bit = None


def _get_compile_location() -> str:
    return os.path.abspath(
        os.environ.get("UNSLOTH_COMPILE_LOCATION", UNSLOTH_COMPILE_LOCATION)
    )


def _log_info(message: str):
    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        print(message)


def _warn_without_raising(message):
    """Runs at import, where simplefilter('error') would turn the warning into a raise."""
    try:
        warnings.warn(message)
    except Exception:
        print(message)


def _read_file_bytes(path):
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError:
        return None


def _replace_with_copy(current_file, destination):
    """os.replace, not shutil.copy: copy fails on read-only files and is not atomic across ranks."""
    directory = os.path.dirname(destination) or "."
    descriptor, temporary = tempfile.mkstemp(
        prefix = f".{os.path.basename(destination)}.", suffix = ".tmp", dir = directory,
    )
    try:
        # Write through the descriptor: reopening the name could follow a planted file in a shared directory.
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            with open(current_file, "rb") as source:
                shutil.copyfileobj(source, handle)
            handle.flush()
            # mkstemp is owner-only; keep the mode shutil.copy() would have left.
            mode = stat.S_IMODE(os.stat(current_file).st_mode)
            if hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), mode)
            else:
                os.chmod(temporary, mode)
        os.replace(temporary, destination)
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


def install_to_cache(source_path, destination_filename=None):
    """Returns whether the cache copy is known to match source_path."""
    compile_location = _get_compile_location()
    if not os.path.exists(compile_location):
        try:
            os.makedirs(compile_location)
        except:
            pass

    current_file = os.path.abspath(source_path)
    if destination_filename is None:
        destination_filename = os.path.basename(current_file)

    destination = os.path.abspath(os.path.join(compile_location, destination_filename))

    if current_file == destination:
        return True

    current = _read_file_bytes(current_file)
    if current is not None and _read_file_bytes(destination) == current:
        return True

    try:
        _replace_with_copy(current_file, destination)
    except Exception as replace_error:
        # A plain copy is not atomic, so the readback below guards against partial copies.
        try:
            # Writing through a planted symlink would clobber whatever it targets.
            if os.path.islink(destination) or os.path.isdir(destination):
                raise OSError("destination is a symlink or directory")
            shutil.copy(current_file, destination)
        except Exception as copy_error:
            _log_info(
                f"Unsloth: Could not install {destination}: "
                f"{replace_error}; {copy_error}"
            )

    current = _read_file_bytes(current_file)
    installed = _read_file_bytes(destination)
    if installed is None or current is None:
        return False
    if installed == current:
        return True
    _warn_without_raising(
        f"Unsloth: {destination} does not match {current_file} and could not be "
        "replaced, so it will not be used. Delete it to restore the compiled "
        "cache copy."
    )
    return False


install_to_cache(__file__, "moe_utils.py")

_CACHED_FORWARD_MOE_BACKEND = None
_CACHED_MOE_UTILS_MODULE = None


_WARNED_STALE_CACHE = set()


def _cached_copy_is_current(cache_file, current_file) -> bool:
    """A failed write could leave an older unsloth_zoo copy in the cache, so compare the bytes."""
    cached = _read_file_bytes(cache_file)
    current = _read_file_bytes(current_file)
    if cached is None or current is None:
        return False
    if cached == current:
        return True

    if cache_file not in _WARNED_STALE_CACHE:
        _WARNED_STALE_CACHE.add(cache_file)
        logger = _moe_utils_logger()
        if logger is not None:
            logger.warning(
                f"Unsloth: {cache_file} is from a different version of unsloth_zoo and "
                f"could not be refreshed, so it is being ignored. Delete that directory "
                f"if MoE behaviour looks stale."
            )
    return False


def _remove_cached_bytecode(source_file):
    """CPython can run an unchecked-hash .pyc unseen, so an undroppable one means falling back to our own defs."""
    try:
        bytecode_location = importlib.util.cache_from_source(source_file)
    except NotImplementedError:
        return True
    # A symlinked __pycache__ would send this unlink outside the cache; sys.pycache_prefix is the user's own.
    if not getattr(sys, "pycache_prefix", None):
        try:
            if os.path.islink(os.path.dirname(bytecode_location)):
                return False
        except OSError:
            return False
    try:
        os.remove(bytecode_location)
    except FileNotFoundError:
        pass
    except OSError:
        return not os.path.isfile(bytecode_location)
    return True


def cached_copy_is_importable(directory) -> bool:
    """Callers must first run compiler._reject_shadowing_import_candidates: True alone is not sufficient."""
    try:
        # zipimport could import from an existing non-directory; a missing path imports nothing.
        if os.path.exists(directory) and not os.path.isdir(directory):
            return False
        cache_file = os.path.abspath(os.path.join(directory, "moe_utils.py"))
    except Exception:
        return False
    current_file = os.path.abspath(__file__)
    if cache_file == current_file or not os.path.isfile(cache_file):
        return True
    if not _cached_copy_is_current(cache_file, current_file):
        return False
    return _remove_cached_bytecode(cache_file)


def _load_cached_moe_utils_module():
    global _CACHED_MOE_UTILS_MODULE

    cache_file = os.path.abspath(os.path.join(_get_compile_location(), "moe_utils.py"))
    current_file = os.path.abspath(__file__)
    if not os.path.isfile(cache_file) or cache_file == current_file:
        return None
    if not _cached_copy_is_current(cache_file, current_file):
        _CACHED_MOE_UTILS_MODULE = None
        return None

    cached_bytes = _read_file_bytes(cache_file)
    if cached_bytes is None or cached_bytes != _read_file_bytes(current_file):
        return None

    try:
        module_name = "unsloth_cached_moe_utils"
        module = sys.modules.get(module_name, None)
        if module is not None and os.path.abspath(getattr(module, "__file__", "")) == cache_file:
            _CACHED_MOE_UTILS_MODULE = module
            return module

        if not _remove_cached_bytecode(cache_file):
            return None

        spec = importlib.util.spec_from_file_location(module_name, cache_file)
        if spec is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            # Execute the bytes compared above: exec_module would reopen a file that may have been replaced since.
            exec(compile(cached_bytes, cache_file, "exec"), module.__dict__)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        _CACHED_MOE_UTILS_MODULE = module
        return module
    except Exception:
        return None


def _select_moe_backend_eagerly(module):
    # Selecting inside a trace forces a recompile; during import it could open a CUDA context on the wrong GPU.
    if torch.compiler.is_compiling() or _unsloth_importing():
        return
    try:
        module.select_moe_backend()
    except Exception:
        pass


def warm_moe_backend_selection():
    """Call at model load, before any trace; never during import."""
    module = _load_cached_moe_utils_module()
    for target in (module, sys.modules[__name__]):
        if target is not None and hasattr(target, "select_moe_backend"):
            _select_moe_backend_eagerly(target)


def get_forward_moe_backend():
    global _CACHED_FORWARD_MOE_BACKEND
    module = _load_cached_moe_utils_module()
    if module is not None and hasattr(module, "forward_moe_backend"):
        _select_moe_backend_eagerly(module)
        _CACHED_FORWARD_MOE_BACKEND = module.forward_moe_backend
        return _CACHED_FORWARD_MOE_BACKEND

    _select_moe_backend_eagerly(sys.modules[__name__])
    _CACHED_FORWARD_MOE_BACKEND = forward_moe_backend
    return _CACHED_FORWARD_MOE_BACKEND

# Dynamo calls a function decorated with this eagerly at trace time and bakes in its result.
_assume_constant_result = getattr(torch.compiler, "assume_constant_result", None) or \
    getattr(torch._dynamo, "assume_constant_result", lambda fn: fn)


def _match_grouped_mm_dtypes(inputs, weight):
    """torch._grouped_mm needs equal dtypes and autocast skips it: use the autocast dtype, else the wider one."""
    if inputs.dtype == weight.dtype or not (inputs.is_floating_point() and weight.is_floating_point()):
        return inputs, weight
    device_type = inputs.device.type
    try:
        autocast_dtype = (
            torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None
        )
    except (AttributeError, RuntimeError, TypeError):
        autocast_dtype = None
    if autocast_dtype in (torch.float16, torch.bfloat16):
        return inputs.to(autocast_dtype), weight.to(autocast_dtype)
    dtype = torch.promote_types(inputs.dtype, weight.dtype)
    return inputs.to(dtype), weight.to(dtype)


def grouped_mm_backend_reads_host_offsets(inputs, weight) -> bool:
    """Keep in step with the dispatch below, Triton kernels first; not for use in a capture, as probes may run."""
    if torch.compiler.is_compiling():
        return True
    device = inputs.device
    if device.type != "cuda" or weight.device != device or inputs.dtype != weight.dtype:
        return True
    if inputs.dim() != 2 or weight.dim() != 3:
        return True
    if _triton_grouped_mm_wanted(inputs, weight):
        if _sm75_takes(inputs, *weight.shape):
            from unsloth_zoo.temporary_patches import moe_grouped_sm75
            if moe_grouped_sm75.sm75_ready(inputs, weight):   # also loads the kernel, which a capture cannot
                return False
        from unsloth_zoo.temporary_patches import moe_grouped_fp16
        if moe_grouped_fp16.triton_grouped_available(device):
            return False
    if not _grouped_mm_supported_on(device):
        return True
    if _torch_grouped_mm_takes_fallback(device, inputs.dtype, weight.dtype, weight.shape[0]):
        return True
    elem = inputs.element_size()
    return (inputs.shape[1] * elem) % 16 != 0 or (weight.shape[-1] * elem) % 16 != 0


def _grouped_mm_with_backward_fix(
    inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """Passes the weight as a non-contiguous view if a per-device probe matches the contiguous copy, else copies or falls back per group."""
    if _triton_grouped_mm_wanted(inputs, weight):
        return _triton_grouped_mm(inputs, weight, offsets)
    if inputs.dtype != weight.dtype:
        # Cast first so fp16 x fp32 masters reaches the compile-safe fp16 op below.
        inputs, weight = _match_grouped_mm_dtypes(inputs, weight)
    if (
        inputs.dtype == torch.float16
        and weight.dtype == torch.float16
        and _GROUPED_MM_FP16_OP is not None
        and torch.compiler.is_compiling()
    ):
        return _GROUPED_MM_FP16_OP(inputs, weight, offsets)
    return _grouped_mm_eager(inputs, weight, offsets)


def _grouped_mm_eager(inputs, weight, offsets):
    if inputs.dtype != weight.dtype:
        inputs, weight = _match_grouped_mm_dtypes(inputs, weight)
    inputs = inputs.contiguous()
    # The separated LoRA delta also routes here, even where torch lacks or refuses _grouped_mm.
    if inputs.dtype == torch.float64 or not _grouped_mm_supported_on(inputs.device):
        return _manual_grouped_mm(inputs, weight, offsets)
    try:
        return _grouped_mm_native(inputs, weight, offsets)
    except RuntimeError as exc:
        refusal = _grouped_mm_refusal(exc)
        if refusal is None:
            raise
    # Outside the except: the traceback no longer pins this call's frames while the fallback runs.
    _latch_grouped_mm_refused(inputs.device, f"{str(inputs.dtype).replace('torch.', '')} call: {refusal}")
    if _triton_grouped_mm_wanted(inputs, weight):
        return _triton_grouped_mm(inputs, weight, offsets)
    return _manual_grouped_mm(inputs, weight, offsets)


_GROUPED_MM_REFUSALS = ("not supported on your system", "is only supported on cuda devices", "not supported on rocm")


def _grouped_mm_refusal(exc):
    """The message when torch refuses grouped_mm for good, else None: an OOM or a shape error must not latch."""
    if is_out_of_memory(exc) or torch.compiler.is_compiling():
        return None
    message = str(exc).strip()
    lowered = message.lower()
    if not any(refusal in lowered for refusal in _GROUPED_MM_REFUSALS):
        return None
    return (message.splitlines() or [""])[0][:240]


def _latch_grouped_mm_refused(device, reason):
    """A real call refused what the probe passed: latch grouped_mm off for this GPU model."""
    global _TORCH_GROUPED_MM_SUPPORTED, _TRANSPOSED_VIEW_GROUPED_MM_SAFE
    kind = _grouped_mm_foreign_kind(device)
    if kind is None:
        _TORCH_GROUPED_MM_SUPPORTED = False
        _TRANSPOSED_VIEW_GROUPED_MM_SAFE = False
    else:
        _TORCH_GROUPED_MM_SUPPORTED_BY_KIND[kind] = False
        _TRANSPOSED_VIEW_SAFE_BY_KIND[kind] = False
    _GROUPED_MM_RUNTIME_REFUSALS[0] += 1
    # grouped_mm stays selected: later forwards run on Triton or the per-expert loop.
    _GROUPED_MM_RUNTIME_LATCHED[0] = True
    _use_grouped_mm_triton_standin(device, reason)


_GROUPED_MM_RUNTIME_REFUSALS = [0]
_GROUPED_MM_RUNTIME_LATCHED = [False]


# Grouped GEMMs that sync on host offsets; compiled_sites counts once per trace, not per run.
GROUPED_MM_SYNC_CALLS = {"torch_fallback": 0, "loop": 0, "compiled_sites": 0}
_GROUPED_MM_SYNC_LOGGED = [False]
_TORCH_GROUPED_MM_FALLBACK_BY_KEY = {}


def grouped_mm_sync_calls():
    return dict(GROUPED_MM_SYNC_CALLS)


def _torch_grouped_mm_takes_fallback(device, dtype, weight_dtype, groups):
    """Whether torch._grouped_mm uses its synced per-expert loop; mirrors GroupedBlas.cpp's dispatch."""
    key = (device.type, device.index, dtype, weight_dtype, groups <= 1024)
    takes = _TORCH_GROUPED_MM_FALLBACK_BY_KEY.get(key)
    if takes is not None:
        return takes
    takes = True
    try:
        if device.type == "cuda":
            index = device.index if device.index is not None else torch.cuda.current_device()
            if is_rocm_torch(torch):
                arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "")).split(":")[0]
                ck = os.environ.get("ROCM_ALLOW_GROUP_GEMM_CK", "0") == "1"
                takes = not (ck and arch in ("gfx942", "gfx950", "gfx90a"))
            else:
                major, minor = torch.cuda.get_device_capability(index)
                bf16 = dtype == weight_dtype == torch.bfloat16
                cuda = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
                # bf16 takes cuBLASLt only behind an opt-in flag, so only fp16 is counted as served there.
                cublaslt = cuda >= (13, 3) and 9 <= major <= 11 and dtype == weight_dtype == torch.float16 \
                    and key[-1]
                takes = not (cublaslt or (bf16 and ((major, minor) == (9, 0) or major == 10)))
    except Exception:
        takes = True
    _TORCH_GROUPED_MM_FALLBACK_BY_KEY[key] = takes
    return takes


@_assume_constant_result
def _note_compiled_grouped_mm_site(device_type, device_index, dtype, weight_dtype):
    device = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    if _torch_grouped_mm_takes_fallback(device, dtype, weight_dtype, 1):
        _record_grouped_mm_sync("compiled_sites")
    return True


@_assume_constant_result
def _note_compiled_loop_site():
    _record_grouped_mm_sync("compiled_sites")
    return True


def _count_grouped_mm_sync(kind, inputs = None, weight = None, groups = 0):
    if torch.compiler.is_compiling():
        if kind == "opaque_loop":
            _note_compiled_loop_site()
        elif kind == "torch_fallback":
            # A symbolic expert count cannot reach the constant helper, so traced calls are classified at 1 group.
            _note_compiled_grouped_mm_site(inputs.device.type, inputs.device.index, inputs.dtype, weight.dtype)
        return
    if kind == "torch_fallback" and not _torch_grouped_mm_takes_fallback(inputs.device, inputs.dtype, weight.dtype, groups):
        return
    # "opaque_loop" is a caller's per-expert loop op, such as transformers' grouped_mm_fallback.
    _record_grouped_mm_sync("loop" if kind == "opaque_loop" else kind)


def _record_grouped_mm_sync(kind):
    # Shared with the compiled-cache copy of this module, so the package's counters see every call.
    package = sys.modules.get("unsloth_zoo.temporary_patches.moe_utils")
    calls = getattr(package, "GROUPED_MM_SYNC_CALLS", GROUPED_MM_SYNC_CALLS)
    logged = getattr(package, "_GROUPED_MM_SYNC_LOGGED", _GROUPED_MM_SYNC_LOGGED)
    calls[kind] += 1
    if not logged[0] and os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        logged[0] = True
        where = "Unsloth's per-expert loop" if kind == "loop" else "torch._grouped_mm's per-expert fallback"
        print(
            f"Unsloth: MoE expert GEMMs run on {where}, one host sync per call. "
            "Per-step counts: unsloth_zoo.temporary_patches.moe_utils.grouped_mm_sync_calls()."
        )


def _spare_rows_for_matmul(x):
    """For `@`: under autocast it would cast a padded copy once more, into memory with no room behind it."""
    dtype = _autocast_dtype(x.device.type) if ktail_pad(x) else None
    if dtype is not None and x.dtype not in (dtype, torch.float64):
        x = x.to(dtype)
    return spare_rows(x)


def _contiguous_grad(grad):
    return spare_rows(grad.contiguous())


class _ContiguousGrad(torch.autograd.Function):
    """For compiled code: torch < 2.11 cannot trace a hook. Clone, as a view from a Function rejects in-place ops."""
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return _contiguous_grad(grad)


def _torch_grouped_mm(inputs, weight, offsets):
    """torch._grouped_mm's own backward raises "Invalid strides/sizes" for an expanded gradient."""
    if weight.requires_grad and torch.is_grad_enabled():
        inputs = spare_rows(inputs)  # torch saves this tensor for its own weight gradient
    out = torch._grouped_mm(inputs, weight, offs=offsets)
    if out.requires_grad:
        if torch.compiler.is_compiling():
            return _ContiguousGrad.apply(out)
        out.register_hook(_contiguous_grad)
    return out


def _grouped_mm_native(inputs, weight, offsets):
    _count_grouped_mm_sync("torch_fallback", inputs, weight, offsets.shape[0])
    pad = _native_backward_pad(inputs, weight)
    if pad:
        if _is_transposed_stack(weight) and _transposed_view_safe_on(inputs.device):
            # Pad the stored [E, N, K] rows: padding the view itself copies the whole stack transposed.
            padded = F.pad(weight.transpose(-2, -1), (0, 0, 0, pad)).transpose(-2, -1)
        else:
            padded = F.pad(weight, (0, pad))
        try:
            return _torch_grouped_mm(inputs, padded, offsets)[:, :weight.shape[-1]]
        except RuntimeError as exc:
            if "strides should be multiple of 16 bytes" not in str(exc):
                raise
            return _manual_grouped_mm(inputs, weight, offsets)
    if not _transposed_view_safe_on(inputs.device):
        weight = weight.contiguous()   # view path unproven on this device -> safe copy
    try:
        return _torch_grouped_mm(inputs, weight, offsets)
    except RuntimeError as exc:
        if "strides should be multiple of 16 bytes" not in str(exc):
            raise
    weight = weight.contiguous()
    try:
        return _torch_grouped_mm(inputs, weight, offsets)
    except RuntimeError as exc:
        if "strides should be multiple of 16 bytes" not in str(exc):
            raise
        return _manual_grouped_mm(inputs, weight, offsets)


def _native_backward_pad(inputs, weight):
    """Zero columns making N a 16-byte row: torch._grouped_mm's backward raises on an unaligned grad [M, N]."""
    if not (torch.is_grad_enabled() and (inputs.requires_grad or weight.requires_grad)):
        return 0
    return -weight.shape[-1] % (16 // weight.element_size())


def _grouped_mm_fp16_wgrad_eager(inputs, grad_output, offsets):
    """dW[g] = inputs[g]^T @ grad_output[g] per group, as [G, K, N]; empty groups are zero."""
    # torch._grouped_mm rejects stride-0 (grad of y.sum()) or unaligned operands.
    inputs = spare_rows(inputs.contiguous())
    grad_output = spare_rows(grad_output.contiguous())
    try:
        if _grouped_mm_supported_on(inputs.device):
            _count_grouped_mm_sync("torch_fallback", inputs, grad_output, offsets.shape[0])
            return torch._grouped_mm(inputs.transpose(-2, -1), grad_output, offs = offsets).contiguous()
    except out_of_memory_errors():
        raise   # the dense loop below needs as much memory again
    except RuntimeError:
        pass
    if _offsets_traced_here():
        return _grouped_wgrad_traced(inputs, grad_output, offsets)
    _count_grouped_mm_sync("loop")
    out = inputs.new_zeros((offsets.shape[0], inputs.shape[1], grad_output.shape[1]))
    inputs, grad_output = _spare_rows_for_matmul(inputs), _spare_rows_for_matmul(grad_output)
    start = 0
    for g, end in enumerate(offsets.tolist()):
        if end > start:
            out[g] = inputs[start:end].transpose(0, 1) @ grad_output[start:end]
        start = end
    return out


def _is_transposed_stack(weight):
    # [E, K, N] view of a contiguous [E, N, K] parameter, as HF stores gate_up_proj / down_proj.
    return weight.dim() == 3 and not weight.is_contiguous() and weight.transpose(-2, -1).is_contiguous()


def _wgrad_in_weight_layout(wgrad, inputs, grad, offsets, transposed):
    # dW^T built contiguous and returned as its view: the leaf's layout, so AccumulateGrad does not copy it.
    if transposed:
        return wgrad(grad, inputs, offsets).transpose(-2, -1)
    return wgrad(inputs, grad, offsets)


def _register_grouped_mm_fp16_op():
    """Opaque op so compiled fp16 MoE frames trace: torch._grouped_mm's meta/fake impl may reject fp16."""
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.grouped_mm_fp16.default
    except (AttributeError, RuntimeError):
        pass
    try:
        @torch.library.custom_op("unsloth_zoo::grouped_mm_fp16", mutates_args = ())
        def grouped_mm_fp16(inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            # contiguous: the real kernel pads the row stride to 16 bytes, the fake below does not.
            return _grouped_mm_eager(inputs, weight, offsets).contiguous()

        @grouped_mm_fp16.register_fake
        def _(inputs, weight, offsets):
            return inputs.new_empty((inputs.shape[0], weight.shape[-1]))

        @torch.library.custom_op("unsloth_zoo::grouped_mm_fp16_wgrad", mutates_args = ())
        def grouped_mm_fp16_wgrad(inputs: torch.Tensor, grad_output: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            return _grouped_mm_fp16_wgrad_eager(inputs, grad_output, offsets)

        @grouped_mm_fp16_wgrad.register_fake
        def _(inputs, grad_output, offsets):
            return inputs.new_empty((offsets.shape[0], inputs.shape[1], grad_output.shape[1]))

        def _setup_context(ctx, inputs, output):
            x, w, offs = inputs
            ctx.save_for_backward(x, w, offs)
            ctx.w_transposed = _is_transposed_stack(w)

        def _backward(ctx, grad):
            x, w, offs = ctx.saved_tensors
            grad = grad.contiguous()
            gx = gw = None
            if ctx.needs_input_grad[0]:
                gx = torch.ops.unsloth_zoo.grouped_mm_fp16(grad, w.transpose(-2, -1), offs)
            if ctx.needs_input_grad[1]:
                gw = _wgrad_in_weight_layout(
                    torch.ops.unsloth_zoo.grouped_mm_fp16_wgrad, x.contiguous(), grad, offs, ctx.w_transposed,
                )
            return gx, gw, None

        grouped_mm_fp16.register_autograd(_backward, setup_context = _setup_context)
        return torch.ops.unsloth_zoo.grouped_mm_fp16.default
    except Exception:
        return None


_GROUPED_MM_FP16_OP = _register_grouped_mm_fp16_op()


# Max average rows per expert for Triton, by arch; -1 no limit, 0 off. LoRA limits count rows at rank 16.
_TRITON_GROUPED_MM_AUTO_ROWS = {
    (8, 0):  {"lora": -1, "many": 2048, "mid": 4096, "few": 512, "dw": 128, "dw_few": 128},
    (12, 0): {"lora": -1, "many": 2048, "mid": 1024, "few": 256, "dw": 256, "dw_few": 64},
    (12, 1): {"lora": -1, "many": 2048, "mid": 256,  "few": 256, "dw": 64,  "dw_few": 64},
    (8, 9):  {"lora": -1, "many": 1024, "mid": 2048, "few": 32,  "dw": 0,   "dw_few": 0},
    (8, 6):  {"lora": -1, "many": 2048, "mid": 2048, "few": 32,  "dw": 0,   "dw_few": 0},
    (7, 5):  {"lora": 128, "many": 0,   "mid": 0,    "few": 0,   "dw": 0,   "dw_few": 0},
    # torch has a kernel of its own here: the base GEMM alone stays on it, base + LoRA in one GEMM is faster than two.
    # "lora_few": the LoRA products of a layer with under 64 experts. Past 256 rows, base and LoRA are both torch's.
    (9, 0):  {"lora": -1, "lora_few": 256, "many": 0, "mid": 0, "few": 0, "dw": 0, "dw_few": 0,
              "fold_many": -1, "fold_mid": 256, "fold_few": 256, "dx_many": -1, "dx_mid": 64, "dx_few": 32},
}
# Limits for cards with at most this many processors: torch's loop catches up earlier on an RTX 5060 Ti (36).
_TRITON_GROUPED_MM_SMALL_CARD_ROWS = {(12, 0): (36, {"dw": 128})}
_TRITON_GROUPED_MM_LARGE_EXPERT = 24 << 20
# (12,) is every gfx12 card: LoRA only. Auto base GEMMs also need K-major weights; Triton loses on N-major.
_TRITON_GROUPED_MM_AUTO_ROWS_ROCM = {
    (11, 5): {"lora": -1, "many": 64, "mid": 0, "few": 0, "dw": 0, "dw_few": 0},
    (12,): {"lora": -1, "many": 0, "mid": 0, "few": 0, "dw": 0, "dw_few": 0},
}
_TRITON_GROUPED_MM_CAPABILITY = {}
_TRITON_GROUPED_MM_POLICY = {}
_GROUPED_MM_TRITON_STANDIN = False


def _triton_grouped_mm_capability(index):
    cap = _TRITON_GROUPED_MM_CAPABILITY.get(index)
    if cap is None:
        cap = _TRITON_GROUPED_MM_CAPABILITY[index] = tuple(torch.cuda.get_device_capability(index))
    return cap


def _processors(index):
    """Streaming multiprocessors: 36 on an RTX 5060 Ti, 170 on an RTX 5090; 0 where unknown."""
    try:
        return int(torch.cuda.get_device_properties(index).multi_processor_count)
    except Exception:
        return 0


@_assume_constant_result
def _triton_grouped_mm_max_rows(index, kind = "lora"):
    """Row limit (0 off, -1 none); baked in under torch.compile, so an env change needs torch._dynamo.reset()."""
    environ = os.environ
    key = (
        index, kind, environ.get("UNSLOTH_MOE_GROUPED_TRITON"), environ.get("UNSLOTH_DISABLE_MOE_TRITON"),
        environ.get("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS"), _GROUPED_MM_TRITON_STANDIN,
    )
    limit = _TRITON_GROUPED_MM_POLICY.get(key)
    if limit is None:
        limit = _TRITON_GROUPED_MM_POLICY[key] = _triton_grouped_mm_policy(index, kind, *key[2:])
    return limit


@_assume_constant_result
def _triton_grouped_mm_lora_rank_scaled():
    """Auto LoRA limits count rows at rank 16; an explicit MAX_ROWS override is taken as given."""
    return not os.environ.get("UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS")


def _triton_grouped_mm_policy(index, kind, mode, disabled, override, standin = False):
    mode = (mode or "auto").strip().lower()
    if standin and mode == "auto":
        mode = "1"
    if mode in ("0", "false", "off") or disabled == "1":
        return 0
    if _GROUPED_MM_TRITON_OP is None or index is None:
        return 0
    rocm = is_rocm_torch(torch)
    try:
        from unsloth_zoo.temporary_patches.moe_grouped_fp16 import triton as _triton
        if _triton is None:
            return 0
        cap = _triton_grouped_mm_capability(index)
    except Exception:
        return 0
    if mode in ("1", "true", "on"):
        # Below sm80 Triton has no MMA: forcing it on still keeps base-sized GEMMs on cuBLAS.
        limit = -1 if rocm or cap >= (8, 0) or (cap >= (7, 5) and kind == "lora") else 0
    else:
        if rocm:
            table = {} if sys.platform == "win32" else _TRITON_GROUPED_MM_AUTO_ROWS_ROCM
        else:
            table = _TRITON_GROUPED_MM_AUTO_ROWS
        limit = (table.get(cap) or table.get(cap[:1]) or {}).get(kind, 0)
        most, rows = (None, {}) if rocm else _TRITON_GROUPED_MM_SMALL_CARD_ROWS.get(cap, (None, {}))
        if kind in rows and 0 < _processors(index) <= most:
            limit = rows[kind]
    if limit != 0 and override:
        try:
            limit = int(override)
        except ValueError:
            pass
    return limit


@_assume_constant_result
def _triton_grouped_mm_lora_max_rank(index):
    """128 on Radeon RX 9000 (gfx1200, gfx1201: the per-expert loop is 1.1 to 40 times slower at every rank), else 32."""
    if index is None or os.environ.get("UNSLOTH_ROCM_WIDE_LORA", "1") == "0" or not is_rocm_torch(torch):
        return 32
    try:
        arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "")
    except Exception:
        return 32
    return 128 if arch.split(":")[0].strip().lower() in ("gfx1200", "gfx1201") else 32


def _triton_grouped_mm_kind(K, N, E, index = None):
    rank = min(K, N)
    if rank <= 32 or (rank <= 128 and rank <= _triton_grouped_mm_lora_max_rank(index)):
        return "lora"
    if E >= 64:
        return "many"
    return "few" if K * N >= _TRITON_GROUPED_MM_LARGE_EXPERT else "mid"


def _rows_within(limit, M, E):
    return limit != 0 and (limit < 0 or M <= limit * E)


_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)
_FUNCTION_STACK_LEN = getattr(torch._C, "_len_torch_function_stack", None)
_FUNCTION_STACK_AT = getattr(torch._C, "_get_function_stack_at", None)
_DISPATCH_STACK_LENS = tuple(probe for probe in (
    dispatch_modes_active,
    getattr(getattr(torch, "_ops", None), "_len_torch_dispatch_stack_pre_dispatch", None),
) if probe is not None)


_DeviceContext = None


def _raw_triton_launch_traced():
    """Under a trace or a non-device mode, where a raw Triton launch would record an unwritten output."""
    if torch.jit.is_tracing():
        return True
    for probe in _DISPATCH_STACK_LENS:
        if probe():
            return True
    n = _FUNCTION_STACK_LEN() if _FUNCTION_STACK_LEN is not None else 0
    if not n:
        return False
    if _FUNCTION_STACK_AT is None:
        return True
    global _DeviceContext
    if _DeviceContext is None:
        from torch.utils._device import DeviceContext as _DeviceContext
    return any(not isinstance(_FUNCTION_STACK_AT(i), _DeviceContext) for i in range(n))


@_assume_constant_result
def _sm75_grouped_on(index):
    if _GROUPED_MM_TRITON_OP is None or index is None or _triton_grouped_mm_capability(index) != (7, 5):
        return False
    from unsloth_zoo.temporary_patches import moe_grouped_sm75
    return moe_grouped_sm75.sm75_on(index)


def _sm75_grouped_mm_on(inputs):
    """Triton has no MMA on sm75, so fp16 grouped GEMMs there take moe_grouped_sm75's tensor-core kernel."""
    return inputs.dtype == torch.float16 and inputs.device.type == "cuda" and _sm75_grouped_on(inputs.device.index)


@_assume_constant_result
def _sm75_traced_limits():
    from unsloth_zoo.temporary_patches import moe_grouped_sm75
    return moe_grouped_sm75.sm75_limits()


def _sm75_takes(inputs, E, K, N):
    """Traced sizes can be symbolic: rank and expert count decide there, and the op's body checks rows at run time."""
    if not _sm75_grouped_mm_on(inputs):
        return False
    M = inputs.shape[0]
    if torch.compiler.is_compiling() or not isinstance(M, int):
        max_rank, min_experts = _sm75_traced_limits()
        return E >= min_experts and (K <= max_rank or N <= max_rank)
    from unsloth_zoo.temporary_patches import moe_grouped_sm75
    return moe_grouped_sm75.sm75_worth(M, E, K, N)


def _sm75_mm(inputs, weight, offsets):
    if not _sm75_takes(inputs, *weight.shape):
        return None
    from unsloth_zoo.temporary_patches import moe_grouped_sm75
    return moe_grouped_sm75.sm75_mm_or_none(inputs, weight, offsets)


def _sm75_wgrad(inputs, grad, offsets):
    if not _sm75_takes(inputs, offsets.shape[0], inputs.shape[1], grad.shape[1]):
        return None
    from unsloth_zoo.temporary_patches import moe_grouped_sm75
    return moe_grouped_sm75.sm75_wgrad_or_none(inputs, grad, offsets)


def _sm75_loops(device, M, E, K, N):
    """After the sm75 kernel declines: loop or Triton. A capture keeps Triton: the loop reads offsets on the host."""
    return device.type == "cuda" and _triton_grouped_mm_capability(device.index) == (7, 5) \
        and not _triton_grouped_mm_rows_ok(device, M, E, K, N) and not _cuda_capturing(device)


def _triton_grouped_mm_wanted(inputs, weight) -> bool:
    """Static gate: never reads offsets' values."""
    device = inputs.device
    if device.type != "cuda":
        return False
    sm75 = weight.dim() == 3 and _sm75_takes(inputs, *weight.shape)
    if (not sm75 and _triton_grouped_mm_max_rows(device.index, "lora") == 0) or inputs.dim() != 2 or weight.dim() != 3 \
            or weight.device != device:
        return False
    dtype = inputs.dtype
    if weight.dtype != dtype or (dtype != torch.bfloat16 and dtype != torch.float16):
        return False
    # Tensor subclasses (DTensor, float8 / quantized wrappers) keep torch._grouped_mm's own dispatch.
    if type(inputs) not in _PLAIN_TENSOR_TYPES or type(weight) not in _PLAIN_TENSOR_TYPES:
        return False
    if is_cpp_fake_tensor(inputs):
        return False
    E, K, N = weight.shape
    if E == 0 or inputs.shape[1] != K or N == 0:
        return False
    if not sm75:
        if _triton_grouped_mm_layout_declines(device, weight):
            return False
        if not _triton_grouped_mm_rows_ok(device, inputs.shape[0], E, K, N):
            return False
    return torch.compiler.is_compiling() or not _raw_triton_launch_traced()


@_assume_constant_result
def _triton_grouped_mm_needs_k_major(index):
    """ROCm auto mode: base-sized GEMMs take Triton only on a K-major weight."""
    mode = (os.environ.get("UNSLOTH_MOE_GROUPED_TRITON") or "auto").strip().lower()
    return mode == "auto" and not _GROUPED_MM_TRITON_STANDIN and is_rocm_torch(torch)


def _triton_grouped_mm_layout_declines(device, weight):
    E, K, N = weight.shape
    if _triton_grouped_mm_kind(K, N, E, device.index) == "lora" or not _triton_grouped_mm_needs_k_major(device.index):
        return False
    # is_contiguous, not a stride compare: traced dynamic-shape backward graphs then see a plain bool.
    return not weight.transpose(-2, -1).is_contiguous()


def _triton_grouped_mm_rows_ok(device, M, E, K, N):
    kind = _triton_grouped_mm_kind(K, N, E, device.index)
    if kind == "lora" and E < 64 and not is_rocm_torch(torch) \
            and "lora_few" in _TRITON_GROUPED_MM_AUTO_ROWS.get(_triton_grouped_mm_capability(device.index), ()):
        kind = "lora_few"
    if not isinstance(M, int) or (torch.compiler.is_compiling() and kind != "lora_few"):   # a SymInt: AOT / make_fx too
        return _triton_grouped_mm_class_on(device.index, K, N, E)
    limit = _triton_grouped_mm_max_rows(device.index, kind)
    if kind in ("lora", "lora_few") and limit > 0 and _triton_grouped_mm_lora_rank_scaled():
        # Triton's LoRA cost grows with the rank, the per-expert loop's does not; ceil so no row is over budget.
        M = (M * max(min(K, N), 16) + 15) // 16
    return _rows_within(limit, M, E)


@_assume_constant_result
def _triton_lora_fold_limit(index, part, K, N, E):
    """Row limit of the LoRA fold (part "fold") or its input gradient ("dx"); None: the card uses the base GEMM's."""
    if index is None or is_rocm_torch(torch):
        return None
    kind = f"{part}_{_triton_grouped_mm_kind(K, N, E, index)}"
    if kind not in _TRITON_GROUPED_MM_AUTO_ROWS.get(_triton_grouped_mm_capability(index), ()):
        return None
    if os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") == "0":
        return 0
    return _triton_grouped_mm_max_rows(index, kind)


def _triton_lora_fold_rows_ok(device, M, E, K, N, part = "fold", experts = None, at_run = False):
    """M rows for E experts; experts: of the whole layer, when only E are decoded now. at_run: in a traced op's body."""
    limit = _triton_lora_fold_limit(device.index, part, K, N, experts or E)
    if limit is not None:
        # A length known at trace time picks the route; else the op's body checks the rows.
        return _rows_within(limit, M, E) if isinstance(M, int) else limit != 0
    if at_run and _triton_grouped_mm_max_rows(device.index, _triton_grouped_mm_kind(K, N, E, device.index)) == 0:
        return True   # the traced gate has checked the class
    return _triton_grouped_mm_rows_ok(device, M, E, K, N)


def _triton_grouped_mm_class_on(index, K, N, E):
    if _triton_grouped_mm_kind(K, N, E, index) == "lora":
        return _triton_grouped_mm_max_rows(index, "lora") != 0
    if E >= 64:
        return _triton_grouped_mm_max_rows(index, "many") != 0
    mid = _triton_grouped_mm_max_rows(index, "mid") != 0
    if mid == (_triton_grouped_mm_max_rows(index, "few") != 0):
        return mid
    return _triton_grouped_mm_max_rows(index, _triton_grouped_mm_kind(K, N, E, index)) != 0


def _triton_grouped_mm_rows_ok_at_run(inputs, E, K, N, rows = None):
    """The row cutoff in a traced op's body (concrete shapes); the traced gate has already checked the class."""
    index = inputs.device.index
    if _triton_grouped_mm_max_rows(index, _triton_grouped_mm_kind(K, N, E, index)) == 0:
        return True
    return _triton_grouped_mm_rows_ok(inputs.device, inputs.shape[0] if rows is None else rows, E, K, N)


def _grouped_mm_triton_op_impl(inputs, weight, offsets):
    out = _sm75_mm(inputs, weight, offsets)
    if out is not None:
        return out
    E, K, N = weight.shape
    # Under CUDA graph capture keep the kernel: the eager route may read offsets on the host.
    if not _triton_grouped_mm_rows_ok_at_run(inputs, E, K, N) and not _cuda_capturing(inputs.device):
        return _grouped_mm_eager_all_rows(inputs, weight, offsets)
    return _grouped_mm_triton_impl(inputs, weight, offsets)


def _grouped_mm_triton_wgrad_op_impl(inputs, grad, offsets):
    out = _sm75_wgrad(inputs, grad, offsets)
    if out is not None:
        return out
    if not _triton_grouped_mm_rows_ok_at_run(inputs, offsets.shape[0], inputs.shape[1], grad.shape[1]) \
            and not _cuda_capturing(inputs.device):
        return _grouped_mm_fp16_wgrad_eager(inputs, grad, offsets).contiguous()
    return _grouped_mm_triton_wgrad_impl(inputs, grad, offsets)


def _grouped_mm_triton_impl(inputs, weight, offsets):
    out = _sm75_mm(inputs, weight, offsets)
    if out is not None:
        return out
    if _sm75_loops(inputs.device, inputs.shape[0], *weight.shape):
        return _grouped_mm_eager_all_rows(inputs, weight, offsets)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    if not mg.triton_grouped_available(inputs.device):
        mg.GENERIC_CALLS["fallback"] += 1
        return _grouped_mm_eager_all_rows(inputs, weight, offsets)
    if _triton_grouped_mm_layout_declines(inputs.device, weight) and not _cuda_capturing(inputs.device):
        # Inside the opaque op so traced graphs never branch on it; a capture keeps the kernel (the loop syncs).
        return _grouped_mm_eager_all_rows(inputs, weight, offsets)
    return mg.generic_grouped_mm(inputs, weight, offsets)


def _grouped_mm_eager_all_rows(inputs, weight, offsets):
    # The loop stops at offsets[-1] but the op promises M rows; autocast off keeps the inputs' dtype.
    with torch.autocast(device_type = inputs.device.type, enabled = False):
        out = _grouped_mm_eager(inputs, weight, offsets)
        if out.shape[0] != inputs.shape[0]:
            out = torch.cat((out, out.new_zeros((inputs.shape[0] - out.shape[0], out.shape[1]))))
    return out.contiguous()


def _grouped_mm_triton_wgrad_impl(inputs, grad, offsets):
    out = _sm75_wgrad(inputs, grad, offsets)
    if out is not None:
        return out
    if _sm75_loops(inputs.device, inputs.shape[0], offsets.shape[0], inputs.shape[1], grad.shape[1]):
        return _grouped_mm_fp16_wgrad_eager(inputs, grad, offsets).contiguous()
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    if not mg.triton_grouped_available(inputs.device):
        mg.GENERIC_CALLS["fallback"] += 1
        return _grouped_mm_fp16_wgrad_eager(inputs, grad, offsets).contiguous()
    E, K, N = offsets.shape[0], inputs.shape[1], grad.shape[1]
    dw_kind = "dw" if E >= 64 else "dw_few"
    if _triton_grouped_mm_kind(K, N, E, inputs.device.index) != "lora" \
            and not _rows_within(_triton_grouped_mm_max_rows(inputs.device.index, dw_kind), inputs.shape[0], E) \
            and not _cuda_capturing(inputs.device):   # a capture keeps the kernel: the eager dW can read offsets
        # A trainable base stack's dW (full finetuning): cuBLAS beats the Triton reduction at these sizes.
        return _grouped_mm_fp16_wgrad_eager(inputs, grad, offsets).contiguous()
    return mg.generic_grouped_wgrad(inputs, grad, offsets, E)


class _GroupedMMTriton(torch.autograd.Function):
    """Eager twin of unsloth_zoo::grouped_mm_triton that skips the custom op's dispatch cost."""

    @staticmethod
    def forward(ctx, inputs, weight, offsets):
        ctx.save_for_backward(
            inputs if ctx.needs_input_grad[1] else None, weight if ctx.needs_input_grad[0] else None, offsets,
        )
        ctx.w_transposed = _is_transposed_stack(weight)
        return _grouped_mm_triton_impl(inputs, weight, offsets)

    @staticmethod
    def backward(ctx, grad):
        x, w, offs = ctx.saved_tensors
        if torch.is_grad_enabled() or _raw_triton_launch_traced():
            return _grouped_mm_differentiable_backward(ctx, x, w, offs, grad)
        gx = gw = None
        if ctx.needs_input_grad[0]:
            gx = _grouped_mm_triton_impl(grad, w.transpose(-2, -1), offs)
        if ctx.needs_input_grad[1]:
            gw = _wgrad_in_weight_layout(_grouped_mm_triton_wgrad_impl, x, grad, offs, ctx.w_transposed)
        return gx, gw, None


def _rows_to(out, rows):
    # The per-expert loop stops at offsets[-1]; autograd needs dX to keep every input row.
    return out if out.shape[0] == rows else F.pad(out, (0, 0, 0, rows - out.shape[0]))


def _grouped_mm_differentiable_backward(ctx, x, w, offs, grad):
    # create_graph=True: the raw kernels would detach the grads, so take torch._grouped_mm.
    gx = _rows_to(_grouped_mm_eager(grad, w.transpose(-2, -1), offs), grad.shape[0]) if ctx.needs_input_grad[0] else None
    gw = _grouped_mm_fp16_wgrad_eager(x, grad, offs) if ctx.needs_input_grad[1] else None
    return gx, gw, None


def _triton_grouped_mm(inputs, weight, offsets):
    """torch._grouped_mm on the Triton kernels: custom op when traced, autograd.Function in eager."""
    if torch.compiler.is_compiling():
        return _GROUPED_MM_TRITON_OP(inputs, weight, offsets)
    return _GroupedMMTriton.apply(inputs, weight, offsets)


def _register_grouped_mm_triton_op():
    """inputs [M, K], weight [E, K, N], offsets int32 cumulative ends; rows past offsets[-1] stay unwritten."""
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.grouped_mm_triton.default
    except (AttributeError, RuntimeError):
        pass
    try:
        @torch.library.custom_op("unsloth_zoo::grouped_mm_triton", mutates_args = ())
        def grouped_mm_triton(inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            return _grouped_mm_triton_op_impl(inputs, weight, offsets)

        @grouped_mm_triton.register_fake
        def _(inputs, weight, offsets):
            return inputs.new_empty((inputs.shape[0], weight.shape[-1]))

        @torch.library.custom_op("unsloth_zoo::grouped_mm_triton_wgrad", mutates_args = ())
        def grouped_mm_triton_wgrad(inputs: torch.Tensor, grad: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            return _grouped_mm_triton_wgrad_op_impl(inputs, grad, offsets)

        @grouped_mm_triton_wgrad.register_fake
        def _(inputs, grad, offsets):
            return inputs.new_empty((offsets.shape[0], inputs.shape[1], grad.shape[1]))

        def _setup_context(ctx, inputs, output):
            x, w, offs = inputs
            # Only what each gradient reads: a frozen base keeps no activation alive for a dW it never takes.
            ctx.save_for_backward(x if w.requires_grad else None, w if x.requires_grad else None, offs)
            ctx.w_transposed = _is_transposed_stack(w)

        def _backward(ctx, grad):
            x, w, offs = ctx.saved_tensors
            if torch.is_grad_enabled():
                return _grouped_mm_differentiable_backward(ctx, x, w, offs, grad)
            gx = gw = None
            if ctx.needs_input_grad[0]:
                gx = torch.ops.unsloth_zoo.grouped_mm_triton(grad, w.transpose(-2, -1), offs)
            if ctx.needs_input_grad[1]:
                gw = _wgrad_in_weight_layout(
                    torch.ops.unsloth_zoo.grouped_mm_triton_wgrad, x, grad, offs, ctx.w_transposed,
                )
            return gx, gw, None

        grouped_mm_triton.register_autograd(_backward, setup_context = _setup_context)
        return torch.ops.unsloth_zoo.grouped_mm_triton.default
    except Exception:
        return None


_GROUPED_MM_TRITON_OP = _register_grouped_mm_triton_op()


def _grouped_matmul_loop(inputs, weight, offsets, bounds = None):
    """bounds are pre-decoded group ends: re-reading offsets would add a second stream sync."""
    _count_grouped_mm_sync("loop")
    outputs = []
    start = 0
    if bounds is None: bounds = offsets.detach().cpu().tolist()
    for expert_idx, end in enumerate(bounds):
        if start < end:
            outputs.append(torch.matmul(inputs[start:end], weight[expert_idx]))
        start = end
    if outputs:
        return torch.cat(outputs, dim=0)
    return inputs.new_empty((0, weight.shape[-1]))


# Projection strides: a checksum, not an identity, which would copy the [T, hidden] input.
_SIGNATURE_STRIDES = (12.9898, 78.233, 43.7585, 96.4271)

# Row 2-norm beside the projections: it is not linear, so their null space does not reach it.
_SIGNATURE_EXTRA = 1

# Trailing checksum entries of a packed signature, not group boundaries.
_SIGNATURE_WIDTH = len(_SIGNATURE_STRIDES) + _SIGNATURE_EXTRA

_ROUTING_SIG_CACHE_ENABLED = os.environ.get("UNSLOTH_ROUTING_SIG_CACHE", "1") != "0"
_ROUTING_SIG_CACHE_MAX = 32
_ROUTING_SIG_MAX_HIDDEN = 65536
_ROUTING_SIG_CACHE_LOCK = threading.Lock()
_ROUTING_SIG_WEIGHTS_CACHE = OrderedDict()


def _clear_routing_signature_cache():
    with _ROUTING_SIG_CACHE_LOCK:
        _ROUTING_SIG_WEIGHTS_CACHE.clear()


def _routing_signature_weights(hidden, device, dtype):
    hidden = int(hidden)
    dev_index = device.index
    if device.type == "cuda" and dev_index is None:
        dev_index = torch.cuda.current_device()
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    can_read = (
        _ROUTING_SIG_CACHE_ENABLED
        and 0 < hidden <= _ROUTING_SIG_MAX_HIDDEN
        and device.type != "meta"
        and not torch.compiler.is_compiling()
        and not dispatch_modes_active()
    )
    can_write = can_read and not capturing
    key = (hidden, device.type, dev_index, dtype)
    if can_read:
        with _ROUTING_SIG_CACHE_LOCK:
            cached = _ROUTING_SIG_WEIGHTS_CACHE.get(key)
            if cached is not None:
                if not capturing:
                    _ROUTING_SIG_WEIGHTS_CACHE.move_to_end(key)
                return cached
    with torch.no_grad():
        ramp = torch.linspace(1.0, 2.0, hidden, device = device, dtype = torch.float32)
        if capturing:
            # Avoid unpinned host-to-device copy during CUDA graph capture; bit-identical to broadcast multiply.
            weights = torch.stack([torch.sin(ramp * s) for s in _SIGNATURE_STRIDES], dim = 1).to(dtype)
        else:
            # Irrational stride: a linear ramp alone sums the same under a reversal.
            strides = torch.tensor(_SIGNATURE_STRIDES, device = device, dtype = torch.float32)
            weights = torch.sin(ramp.unsqueeze(1) * strides).to(dtype)
    if can_write and type(weights) is torch.Tensor and not is_cpp_fake_tensor(weights):
        with _ROUTING_SIG_CACHE_LOCK:
            existing = _ROUTING_SIG_WEIGHTS_CACHE.get(key)
            if existing is not None:
                _ROUTING_SIG_WEIGHTS_CACHE.move_to_end(key)
                return existing
            while len(_ROUTING_SIG_WEIGHTS_CACHE) >= _ROUTING_SIG_CACHE_MAX:
                _ROUTING_SIG_WEIGHTS_CACHE.popitem(last = False)
            _ROUTING_SIG_WEIGHTS_CACHE[key] = weights
    return weights


def _routing_signature(inputs, offsets):
    """Offsets plus an order-sensitive checksum: a fixed pseudo-random projection of the sorted rows (not a sum) so
    swaps between equal-sized experts show; it depends only on hidden size, so forward and recompute agree; the
    matvec runs in the input dtype with no FP32 copy."""
    inputs = inputs.detach()
    hidden = inputs.shape[-1]
    # Autocast off: only one of forward/backward may see it, which would raise a spurious routing error.
    with torch.autocast(device_type = inputs.device.type, enabled = False):
        weights = _routing_signature_weights(hidden, inputs.device, inputs.dtype)
        # Several projections: a single dot maps rows orthogonal to it to zero, hiding their swaps.
        rows = (inputs @ weights).float()
        # vector_norm accumulates in fp32 without an x.float() copy; dtype is promoted as it rejects narrowing.
        norm = torch.linalg.vector_norm(
            inputs, dim = -1, keepdim = True,
            dtype = torch.promote_types(inputs.dtype, torch.float32))
        rows = torch.cat((rows, norm.to(rows.dtype)), -1)
        ramp = torch.arange(
            1, rows.shape[0] + 1, device = rows.device, dtype = rows.dtype)
        checksum = (rows * ramp.unsqueeze(1)).sum(0)
    packed = torch.cat((
        offsets.detach().reshape(-1).to(torch.int64),
        checksum.view(torch.int32).to(torch.int64),
    ))
    return packed.cpu().tolist()


class _ManualGroupedMM(torch.autograd.Function):
    """No per-group slices saved: non-reentrant checkpoint replay raises CheckpointError if their shapes change."""
    @staticmethod
    def forward(ctx, inputs, weight, offsets):
        # A plain list: non-reentrant checkpointing swaps saved tensors for the replay's, losing the forward's routing.
        ctx.forward_routing = routing = _routing_signature(inputs, offsets)
        ctx.save_for_backward(inputs, weight, offsets)
        with torch.no_grad():
            return _grouped_matmul_loop(
                inputs, weight, offsets, routing[:-_SIGNATURE_WIDTH])

    @staticmethod
    def backward(ctx, grad_output):
        inputs, weight, offsets = ctx.saved_tensors
        routing = _routing_signature(inputs, offsets)
        if routing != ctx.forward_routing:
            # Shape-stable saves would let a reroute pass silently and give gradients for the wrong routing.
            were = ctx.forward_routing[:-_SIGNATURE_WIDTH]
            now = routing[:-_SIGNATURE_WIDTH]
            how = ("the same experts in a different order"
                   if were == now else f"expert ends {were} then {now}")
            raise RuntimeError(
                "Unsloth: the MoE router assigned tokens differently in the "
                f"activation-checkpoint replay than in the forward ({how}), so "
                "the gradients would belong to a routing that never produced "
                "the loss. Turn gradient checkpointing off for this run, or "
                "make the router deterministic."
            )
        bounds = routing[:-_SIGNATURE_WIDTH]
        _count_grouped_mm_sync("loop")
        need_x, need_w, _ = ctx.needs_input_grad
        grad_output = grad_output.contiguous()
        # Backward runs outside the forward's autocast, so grad_output can be bf16 while saved tensors are fp32.
        compute_dtype = grad_output.dtype
        grad_inputs = torch.zeros_like(inputs) if need_x else None
        grad_weight = torch.zeros_like(weight) if need_w else None
        # out= needs matching dtypes and a contiguous destination, and raises under create_graph=True.
        direct = (
            not torch.is_grad_enabled()
            and inputs.dtype == weight.dtype == compute_dtype
            and (grad_inputs is None or grad_inputs.is_contiguous())
            and (grad_weight is None or grad_weight.is_contiguous())
        )
        if need_w and direct:
            inputs, grad_output = spare_rows(inputs), spare_rows(grad_output)
        start = 0
        for expert_idx, end in enumerate(bounds):
            if start < end:
                g = grad_output[start:end]
                if need_x:
                    w = weight[expert_idx]
                    if direct:
                        torch.matmul(g, w.transpose(-2, -1),
                                     out = grad_inputs[start:end])
                    else:
                        grad_inputs[start:end] = (
                            g @ w.to(compute_dtype).transpose(-2, -1)
                        ).to(inputs.dtype)
                if need_w:
                    if direct:
                        torch.matmul(inputs[start:end].transpose(-2, -1), g,
                                     out = grad_weight[expert_idx])
                    else:
                        x = _spare_rows_for_matmul(inputs[start:end].to(compute_dtype))
                        grad_weight[expert_idx] = (
                            x.transpose(-2, -1) @ _spare_rows_for_matmul(g)).to(weight.dtype)
            start = end
        return grad_inputs, grad_weight, None


def _manual_grouped_mm(
    inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """Needs torch.compiler.disable: group bounds are data-dependent; the break is fatal under fullgraph=True."""
    # KNOWN GAP: a reentrant checkpoint runs its forward with grad off, so a reroute in its replay passes silently.
    if not torch.is_grad_enabled():
        return _grouped_matmul_loop(inputs, weight, offsets)
    return _ManualGroupedMM.apply(inputs, weight, offsets)


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _manual_grouped_mm = torch.compiler.disable(_manual_grouped_mm)
_manual_grouped_mm_eager = _manual_grouped_mm


def _manual_grouped_mm_dtype(inputs, weight, autocast_dtype):
    """The dtype the loop's matmuls return: autocast casts floating operands except float64."""
    def cast(t):
        if autocast_dtype is not None and t.is_floating_point() and t.dtype != torch.float64:
            return autocast_dtype
        return t.dtype
    return torch.promote_types(cast(inputs), cast(weight))


def _register_manual_grouped_mm_op():
    """Opaque custom op so no-grad compiled frames do not graph break."""
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.manual_grouped_mm.default
    except (AttributeError, RuntimeError):
        pass
    # The op reads group bounds on the host (a sync), so a CUDA graph must not capture it.
    tags = {}
    if hasattr(torch, "Tag") and hasattr(torch.Tag, "cudagraph_unsafe"):
        import inspect
        if "tags" in inspect.signature(torch.library.custom_op).parameters:
            tags = {"tags": (torch.Tag.cudagraph_unsafe,)}
    try:
        @torch.library.custom_op("unsloth_zoo::manual_grouped_mm", mutates_args = (), **tags)
        def manual_grouped_mm(
            inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, autocast_dtype: Optional[torch.dtype],
        ) -> torch.Tensor:
            ctx = (
                torch.autocast(inputs.device.type, dtype = autocast_dtype)
                if autocast_dtype is not None else contextlib.nullcontext()
            )
            with torch.no_grad(), ctx:
                out = _grouped_matmul_loop(inputs, weight, offsets)
                if out.shape[0] != inputs.shape[0]:  # rows past the last group: zero, as torch._grouped_mm
                    out = torch.cat((out, out.new_zeros((inputs.shape[0] - out.shape[0], out.shape[1]))))
            # All-empty groups run no matmul; match the fake's dtype.
            return out.to(_manual_grouped_mm_dtype(inputs, weight, autocast_dtype))

        @manual_grouped_mm.register_fake
        def _(inputs, weight, offsets, autocast_dtype):
            dtype = _manual_grouped_mm_dtype(inputs, weight, autocast_dtype)
            return inputs.new_empty((inputs.shape[0], weight.shape[-1]), dtype = dtype)

        return torch.ops.unsloth_zoo.manual_grouped_mm.default
    except Exception:
        return None


_MANUAL_GROUPED_MM_OP = _register_manual_grouped_mm_op()


def _autocast_dtype(device_type):
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
    except (AttributeError, RuntimeError, TypeError):
        pass
    return None


def _offsets_read_is_traced():
    """Under a recording trace, a host read of offsets would bake expert boundaries into every replay."""
    if torch.jit.is_tracing():
        return True
    keys = getattr(torch._C, "_TorchDispatchModeKey", None)
    get_mode = getattr(torch._C, "_get_dispatch_mode", None)
    if keys is None or get_mode is None:
        return _raw_triton_launch_traced()
    get_pre = getattr(getattr(torch, "_ops", None), "_get_dispatch_mode_pre_dispatch", None)
    for name in ("PROXY", "FAKE", "FUNCTIONAL"):
        key = getattr(keys, name, None)
        if key is None:
            continue
        if get_mode(key) is not None:
            return True
        if get_pre is not None and name != "FAKE" and get_pre(key) is not None:
            return True
    return False


def _exporting():
    # Flag first: Dynamo on torch < 2.12 folds is_exporting() to True inside torch.compile.
    flag = getattr(torch.compiler, "_is_exporting_flag", None)
    if isinstance(flag, bool):
        return flag
    return torch.compiler.is_exporting() if hasattr(torch.compiler, "is_exporting") else False


def _offsets_traced_here():
    if _exporting():
        return True
    return not torch.compiler.is_compiling() and _offsets_read_is_traced()


def _grouped_mm_traced(inputs, weight, offsets):
    # torch.func: the opaque op has no forward-AD rule, so jvp tangents would read as zero.
    functorch = _functorch_transform_active()
    if not functorch and not (torch.is_grad_enabled() and (inputs.requires_grad or weight.requires_grad)):
        if _MANUAL_GROUPED_MM_OP is not None:
            return _MANUAL_GROUPED_MM_OP(inputs, weight, offsets, _autocast_dtype(inputs.device.type))
    if weight.shape[0] == 0:
        return inputs.new_zeros((inputs.shape[0], weight.shape[-1]))
    # Strict export drops a Function's grad_fn, jit cannot record one, an inference tensor cannot be saved.
    if (
        functorch or torch.jit.is_tracing() or _exporting()
        or (weight.requires_grad and inputs.is_inference())
        or (inputs.requires_grad and weight.is_inference())
    ):
        return _grouped_mm_traced_loop(inputs, weight, _row_experts(inputs, offsets))
    return _TracedGroupedMM.apply(inputs, weight, offsets)


def _functorch_transform_active():
    try:
        return torch._C._functorch.peek_interpreter_stack() is not None
    except Exception:
        return False


def _grouped_mm_traced_loop(inputs, weight, expert):
    out = None
    for e in range(weight.shape[0]):
        # where on both sides (not a 0 * y product): another expert's nonfinite rows, weights or grads stay out.
        mask = (expert == e).unsqueeze(-1)
        y = torch.matmul(torch.where(mask, inputs, inputs.new_zeros(())), weight[e])
        y = torch.where(mask, y, y.new_zeros(()))
        out = y if out is None else out + y
    return out


class _TracedGroupedMM(torch.autograd.Function):
    """Saves inputs and weight once each: autograd through the masked loop would keep an [M, K] copy per expert."""

    @staticmethod
    def forward(ctx, inputs, weight, offsets):
        expert = _row_experts(inputs, offsets)
        out = _grouped_mm_traced_loop(inputs, weight, expert)
        ctx.save_for_backward(
            inputs if weight.requires_grad else None, weight if inputs.requires_grad else None, expert,
        )
        ctx.compute_dtype = out.dtype
        ctx.input_dtype, ctx.weight_dtype = inputs.dtype, weight.dtype
        ctx.experts = weight.shape[0]
        return out

    @staticmethod
    def backward(ctx, grad):
        inputs, weight, expert = ctx.saved_tensors
        dtype = ctx.compute_dtype
        want_dx = ctx.needs_input_grad[0] and weight is not None
        want_dw = ctx.needs_input_grad[1] and inputs is not None
        # Only with autocast on: a disabled context still looks up the device's autocast dtype, which meta lacks.
        off = _autocast_dtype(grad.device.type) is not None
        with torch.autocast(grad.device.type, enabled = False) if off else contextlib.nullcontext():
            g = grad.to(dtype)
            x = inputs.to(dtype) if want_dw else None
            w = weight.to(dtype) if want_dx else None
            zero_g = g.new_zeros(())
            zero_x = g.new_zeros(()) if x is None else x.new_zeros(())
            dx = None
            dw = [] if want_dw else None
            for e in range(ctx.experts):
                mask = (expert == e).unsqueeze(-1)
                ge = torch.where(mask, g, zero_g)
                if want_dx:
                    d = torch.where(mask, ge @ w[e].transpose(0, 1), zero_x)
                    dx = d if dx is None else dx + d
                if dw is not None:
                    dw.append(spare_rows(torch.where(mask, x, zero_x)).transpose(0, 1) @ spare_rows(ge))
            if dx is not None:
                dx = dx.to(ctx.input_dtype)
            if dw is not None:
                dw = torch.stack(dw).to(ctx.weight_dtype)
        return dx, dw, None


def _row_experts(inputs, offsets):
    # Rows past offsets[-1] get index E, which matches no expert.
    rows = offsets.new_ones(inputs.shape[0]).cumsum(0) - 1
    return torch.searchsorted(offsets.contiguous(), rows.to(offsets.dtype), right = True)


def _grouped_wgrad_traced(inputs, grad_output, offsets):
    expert = _row_experts(inputs, offsets)
    zero_x, zero_g = inputs.new_zeros(()), grad_output.new_zeros(())
    masks = [(expert == e).unsqueeze(-1) for e in range(offsets.shape[0])]
    # Cast after the stack: CPU autocast's stack promotion rejects a list in the other 16-bit dtype.
    return torch.stack([
        _spare_rows_for_matmul(torch.where(m, inputs, zero_x)).transpose(0, 1)
        @ _spare_rows_for_matmul(torch.where(m, grad_output, zero_g))
        for m in masks
    ]).to(inputs.dtype) if masks else inputs.new_zeros((0, inputs.shape[1], grad_output.shape[1]))


def _manual_grouped_mm(inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """The eager loop's ctx-held routing list survives non-reentrant checkpoint replay, so rerouting still raises."""
    if _offsets_traced_here():
        return _grouped_mm_traced(inputs, weight, offsets)
    if (
        _MANUAL_GROUPED_MM_OP is not None
        and torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and (inputs.requires_grad or weight.requires_grad))
    ):
        if inputs.shape[0] == 0:  # eager keeps the input dtype
            return inputs.new_empty((0, weight.shape[-1]))
        return _MANUAL_GROUPED_MM_OP(inputs, weight, offsets, _autocast_dtype(inputs.device.type))
    return _manual_grouped_mm_eager(inputs, weight, offsets)



def _base_is_recomputable(source) -> bool:
    """Only a frozen base on the grouped-mm path can be rebuilt in backward."""
    try:
        if not _should_use_separated_lora():          # merged LoRA folds the delta into base
            return False
        if not _check_torch_grouped_mm_supported():
            return False
        param = source
        while hasattr(param, "base_layer"):
            param = param.base_layer
        if HAS_BNB and Params4bit is not None and isinstance(param, Params4bit):
            if getattr(param, "quant_state", None) is None:
                return False
            return not param.requires_grad
        if is_packed_expert_param(param):
            return not param.requires_grad
        if isinstance(param, torch.Tensor):
            return (not param.requires_grad) and param.dtype in (
                torch.bfloat16, torch.float16, torch.float32,
            )
    except Exception:
        return False
    return False


def _moe_recompute_default(prefer_memory: bool = False) -> bool:
    """Without an override or prefer_memory, pins only in a checkpoint replay, where the pin is momentary."""
    override = os.environ.get("UNSLOTH_MOE_RECOMPUTE")
    if override == "1":
        return True
    if override == "0":
        return False
    if prefer_memory:
        return True
    try:
        from unsloth_zoo.gradient_checkpointing import in_gradient_checkpoint_recompute
        return not in_gradient_checkpoint_recompute()
    except Exception:
        return True


def _source_pins_large_dequant(source) -> bool:
    """True for a bnb 4-bit base, where pinning would hold a full dense dequant."""
    if not (HAS_BNB and Params4bit is not None):
        return False
    try:
        param = source
        while hasattr(param, "base_layer"):
            param = param.base_layer
        return isinstance(param, Params4bit) and getattr(param, "quant_state", None) is not None
    except Exception:
        return False


def _in_gc_recompute() -> bool:
    try:
        from unsloth_zoo.gradient_checkpointing import in_gradient_checkpoint_recompute
        return bool(in_gradient_checkpoint_recompute())
    except Exception:
        return False


_MOMENTARY_PIN_HEADROOM = 2.0   # free memory must cover this many copies of one layer's stack


def _momentary_pin_fits(source, dtype = None) -> bool:
    """Whether one layer's dequantized stack fits in free + cached-unused memory; unmeasurable means False."""
    try:
        param = source
        while hasattr(param, "base_layer"):
            param = param.base_layer
        device = param.device
        backend = getattr(torch, device.type, None) if device.type in ("cuda", "xpu") else None
        if backend is None or not callable(getattr(backend, "mem_get_info", None)):
            return False
        shape = _logical_expert_shape(param)
        if not shape:
            return False
        dtype = dtype or getattr(getattr(param, "quant_state", None), "dtype", None) or torch.bfloat16
        need = math.prod(int(d) for d in shape) * dtype.itemsize
        # Cached briefly: mem_get_info per source per replay costs more than the dequant it saves.
        key = (device.type, device.index, need, _MOMENTARY_PIN_HEADROOM)
        now = time.monotonic()
        hit = _MOMENTARY_PIN_FITS_CACHE.get(key)
        if hit is not None and now - hit[1] < _MOMENTARY_PIN_FITS_TTL_S:
            return hit[0]
        free, _ = cuda_free_bytes(device) if device.type == "cuda" else backend.mem_get_info(device)
        free += backend.memory_reserved(device) - backend.memory_allocated(device)
        fits = free >= _MOMENTARY_PIN_HEADROOM * need
        _MOMENTARY_PIN_FITS_CACHE[key] = (fits, now)
        return fits
    except Exception:
        return False


_MOMENTARY_PIN_FITS_CACHE = {}
_MOMENTARY_PIN_FITS_TTL_S = 0.5


def _moe_recompute_enabled(source, dtype = None, replay_pin_default = False) -> bool:
    """True recomputes the dequantized base stack in backward; False pins it."""
    if not _base_is_recomputable(source):
        return False
    override = os.environ.get("UNSLOTH_MOE_RECOMPUTE")
    if override == "1":
        return True
    if override == "0":
        return False
    if _source_pins_large_dequant(source):
        pin = os.environ.get("UNSLOTH_MOE_GC_REPLAY_PIN")
        if (
            (pin == "1" or (pin is None and replay_pin_default))
            and _in_gc_recompute()
            and _momentary_pin_fits(source, dtype = dtype)
        ):
            return False
        return True
    return _moe_recompute_default()


def _replay_pin_default(experts_module, top_k_index, device) -> bool:
    """When UNSLOTH_MOE_GC_REPLAY_PIN is unset, pins only where the fused NF4 GEMM declines."""
    if os.environ.get("UNSLOTH_MOE_GC_REPLAY_PIN") is not None:
        return False
    capabilities = getattr(type(experts_module), "_unsloth_replay_pin_capabilities", None)
    if not capabilities or torch.compiler.is_compiling() or not _in_gc_recompute():
        return False
    try:
        device = torch.device(device)
        if device.type != "cuda" or _cuda_capturing(device):
            return False
        if tuple(torch.cuda.get_device_capability(device)) not in tuple(capabilities):
            return False
    except Exception:
        return False
    try:
        from unsloth_zoo.temporary_patches.moe_nf4_grouped import nf4_auto_fused, nf4_fused_mode
    except Exception:
        return True
    mode = nf4_fused_mode(device)
    if mode in ("1", "force"):
        return False
    num_experts = getattr(experts_module, "num_experts", None)
    if mode == "auto" and (
        num_experts is None or nf4_auto_fused(int(top_k_index.numel()), int(num_experts), device)
    ):
        return False
    return True


class _GroupedMMRecompute(torch.autograd.Function):
    """Saves only offsets and rebuilds W in backward (dX only), so the dense stack is not pinned."""

    @staticmethod
    def forward(ctx, inputs, offsets, weight_provider):
        ctx.weight_provider = weight_provider
        ctx.save_for_backward(offsets)   # inputs is unused in backward (frozen base -> dX only)
        with torch.no_grad():
            out = _grouped_mm_with_backward_fix(inputs, weight_provider(), offsets)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (offsets,) = ctx.saved_tensors
        with torch.no_grad():
            transposed = getattr(ctx.weight_provider, "transposed", None)
            # The view, not a copy: _grouped_mm_with_backward_fix copies only where the view path is unproven.
            weight_t = transposed() if transposed is not None else ctx.weight_provider().transpose(-2, -1)
            grad_input = _grouped_mm_with_backward_fix(grad_output.contiguous(), weight_t, offsets)
        return grad_input, None, None


_EXPERT_BIAS_ONE_HOT_ELEMENTS = 1 << 24


class _ExpertBiasGather(torch.autograd.Function):
    """Backward is a one-hot GEMM: a 16-bit index_add_ is CAS-emulated on sm80 and rounds each partial sum."""

    @staticmethod
    def forward(ctx, bias, expert_ids):
        ctx.save_for_backward(expert_ids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, expert_ids)

    @staticmethod
    def backward(ctx, grad):
        (expert_ids,) = ctx.saved_tensors
        experts = torch.arange(ctx.num_experts, device = expert_ids.device, dtype = expert_ids.dtype).unsqueeze(1)
        # Row chunks cap the one-hot at _EXPERT_BIAS_ONE_HOT_ELEMENTS.
        chunk = max(1, _EXPERT_BIAS_ONE_HOT_ELEMENTS // ctx.num_experts)
        rows = grad.shape[0]
        # Autocast off: under fp16 autocast mm rounds the per-expert sum to fp16 and overflows past 65504.
        with torch.autocast(device_type = grad.device.type, enabled = False):
            if rows <= chunk:
                return (expert_ids.unsqueeze(0) == experts).to(grad.dtype) @ grad, None
            # GEMMs only: index_add_ atomics are not reproducible, and 16-bit chunk sums can overflow.
            if torch.compiler.is_compiling():
                if _EXPERT_BIAS_GRAD_OP is not None and grad.dtype in (torch.float16, torch.bfloat16) \
                        and not _mm_fp32_out_ok(grad):
                    # The opaque op keeps the fallback's fp32 grad copy capped without specializing the row count.
                    return _EXPERT_BIAS_GRAD_OP(expert_ids, grad, ctx.num_experts), None
                # A loop over symbolic rows would specialize them: one uncapped GEMM instead.
                return _one_hot_mm_fp32(expert_ids.unsqueeze(0) == experts, grad).to(grad.dtype), None
            return _expert_bias_grad_chunked(expert_ids, grad, ctx.num_experts), None


def _expert_bias_grad_chunked(expert_ids, grad, num_experts):
    """one_hot(expert_ids) @ grad in row chunks, summed in fp32; the one-hot and any fp32 grad copy stay capped."""
    experts = torch.arange(num_experts, device = expert_ids.device, dtype = expert_ids.dtype).unsqueeze(1)
    chunk = max(1, _EXPERT_BIAS_ONE_HOT_ELEMENTS // num_experts)
    if not _mm_fp32_out_ok(grad):
        # The fallback upcasts each grad chunk to fp32: cap that copy too.
        chunk = max(1, _EXPERT_BIAS_ONE_HOT_ELEMENTS // max(num_experts, grad.shape[1]))
    out = torch.zeros(num_experts, grad.shape[1], dtype = torch.float32, device = grad.device)
    with torch.autocast(device_type = grad.device.type, enabled = False):
        for start in range(0, grad.shape[0], chunk):
            out += _one_hot_mm_fp32(expert_ids[start : start + chunk].unsqueeze(0) == experts, grad[start : start + chunk])
    return out.to(grad.dtype)


def _register_expert_bias_grad_op():
    """Opaque op: chunks over the real row count, so tracing neither specializes rows nor copies grad to fp32."""
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.expert_bias_grad.default
    except (AttributeError, RuntimeError):
        pass
    try:
        @torch.library.custom_op("unsloth_zoo::expert_bias_grad", mutates_args = ())
        def expert_bias_grad(expert_ids: torch.Tensor, grad: torch.Tensor, num_experts: int) -> torch.Tensor:
            return _expert_bias_grad_chunked(expert_ids, grad, num_experts)

        @expert_bias_grad.register_fake
        def _(expert_ids, grad, num_experts):
            return grad.new_empty((num_experts, grad.shape[1]))

        return torch.ops.unsloth_zoo.expert_bias_grad.default
    except Exception:
        return None


# aten::mm.dtype (CUDA only, torch 2.9+) takes 16-bit inputs with fp32 output.
_MM_OUT_DTYPE = "dtype" in torch.ops.aten.mm.overloads()


def _mm_fp32_out_ok(grad):
    return _MM_OUT_DTYPE and grad.is_cuda and not is_rocm_torch(torch) and grad.dtype in (torch.float16, torch.bfloat16)


def _one_hot_mm_fp32(one_hot, grad):
    """one_hot (bool [E, rows]) @ grad as fp32 [E, D], with no 16-bit rounding of the sum."""
    if grad.dtype == torch.float32:
        return one_hot.to(grad.dtype) @ grad
    if _mm_fp32_out_ok(grad):
        return torch.mm(one_hot.to(grad.dtype), grad, out_dtype = torch.float32)
    return one_hot.to(torch.float32) @ grad.float()


_EXPERT_BIAS_GRAD_OP = _register_expert_bias_grad_op()


def _gather_expert_bias(bias, expert_ids):
    expert_ids = expert_ids.to(bias.device)
    if bias.requires_grad and torch.is_grad_enabled() and bias.dim() == 2:
        return _ExpertBiasGather.apply(bias, expert_ids)
    return bias.index_select(0, expert_ids)


def _add_expert_bias(output, bias, expert_ids):
    """output + bias[expert_ids], summed into the gathered rows to avoid an extra buffer."""
    # A trainable bias keeps its dtype so _ExpertBiasGather.backward reduces in it.
    if not torch.compiler.is_compiling() and not bias.requires_grad and expert_ids.numel() > bias.shape[0]:
        bias = bias.to(output.dtype)
    rows = _gather_expert_bias(bias, expert_ids).to(device = output.device, dtype = output.dtype)
    if torch.compiler.is_compiling() or rows.shape != output.shape:
        return output + rows
    # Safe in place: both gathers return fresh index_select storage.
    return rows.add_(output)


def _triton_takes_addend(inputs, weight):
    """Unsloth's Triton grouped kernel runs this product anyway, and it can start from the LoRA term."""
    return (
        inputs.device.type == "cuda" and not _triton_grouped_mm_layout_declines(inputs.device, weight)
        and _triton_grouped_mm_max_rows(inputs.device.index, "lora") != 0
        and (_triton_lora_fold_rows_ok(inputs.device, inputs.shape[0], *weight.shape) or _cuda_capturing(inputs.device))
    )


def _grouped_addmm_impl(inputs, weight, offsets, addend, in_place = False):
    """addend + inputs @ weight[expert] for rows sorted by expert, rounded once. in_place: into the addend's memory."""
    weight = weight.to(inputs.dtype)
    addend = addend.to(inputs.dtype).contiguous()
    if _triton_takes_addend(inputs, weight):
        from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
        if mg.triton_grouped_available(inputs.device):
            return mg.generic_grouped_addmm(inputs.contiguous(), weight, offsets, addend, in_place)
    _count_grouped_mm_sync("loop")
    rows, start = [], 0
    for end in offsets.tolist():
        rows.append(max(end - start, 0))
        start = max(start, end)
    rows.append(addend.shape[0] - start)
    with torch.no_grad(), torch.autocast(device_type = inputs.device.type, enabled = False):
        out = addend if in_place else addend.clone()
        # Views made in one call each: a Python slice per expert costs more than the launch.
        for n, x, w, y in zip(rows, inputs.split(rows), weight.unbind(0), out.split(rows)):
            if n:
                y.addmm_(x, w)
        if rows[-1]:
            out[start:] = 0
    return out


def _register_grouped_addmm_op():
    """Opaque for torch.compile: the loop reads the expert bounds on the host, so CUDA graphs must not capture it."""
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.grouped_addmm_v1.default
    except (AttributeError, RuntimeError):
        pass
    tags = {}
    if hasattr(torch, "Tag") and hasattr(torch.Tag, "cudagraph_unsafe"):
        import inspect
        if "tags" in inspect.signature(torch.library.custom_op).parameters:
            tags = {"tags": (torch.Tag.cudagraph_unsafe,)}
    try:
        @torch.library.custom_op("unsloth_zoo::grouped_addmm_v1", mutates_args = (), **tags)
        def grouped_addmm_v1(
            inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, addend: torch.Tensor,
        ) -> torch.Tensor:
            return _grouped_addmm_impl(inputs, weight, offsets, addend)

        @grouped_addmm_v1.register_fake
        def _(inputs, weight, offsets, addend):
            return inputs.new_empty((inputs.shape[0], weight.shape[-1]))

        return torch.ops.unsloth_zoo.grouped_addmm_v1.default
    except Exception:
        return None


_GROUPED_ADDMM_OP = _register_grouped_addmm_op()


def _grouped_addmm(inputs, weight, offsets, addend):
    """Outside torch.compile the result takes the addend's place, so that no second output is held beside the weight."""
    if torch.compiler.is_compiling():
        return _GROUPED_ADDMM_OP(inputs, weight, offsets, addend)
    return _grouped_addmm_impl(inputs, weight, offsets, addend, True)


def _grouped_addmm_plan(inputs, offsets, weight_provider, plan, addend):
    if plan is None:
        return _grouped_addmm(inputs, weight_provider(), offsets, addend)
    if not torch.compiler.is_compiling():
        addend = addend.to(inputs.dtype).contiguous()
        for experts, lo, hi, ends in plan.chunks:
            _grouped_addmm(inputs[lo:hi], weight_provider(experts), ends, addend[lo:hi])
        return addend
    parts = [_grouped_addmm(inputs[lo:hi], weight_provider(experts), ends, addend[lo:hi])
             for experts, lo, hi, ends in plan.chunks]
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class _GroupedAddMM(torch.autograd.Function):
    """addend + inputs @ frozen weight[expert]; backward is dX and the gradient of the addend, which is overwritten."""

    @staticmethod
    def forward(ctx, inputs, addend, offsets, weight_provider, recompute, plan):
        with torch.no_grad():
            weight = None if recompute else weight_provider()
            out = _grouped_addmm_plan(
                inputs, offsets, weight_provider if weight is None else lambda: weight, plan if recompute else None, addend,
            )
        if out is addend:
            ctx.mark_dirty(addend)
        ctx.save_for_backward(offsets, weight if ctx.needs_input_grad[0] else None)
        ctx.weight_provider, ctx.plan = weight_provider if weight is None else None, plan if recompute else None
        return out

    @staticmethod
    def backward(ctx, grad):
        offsets, weight = ctx.saved_tensors
        to_inputs = None
        if ctx.needs_input_grad[0]:
            if ctx.plan is not None:
                to_inputs = _selective_grouped_mm(grad.contiguous(), ctx.weight_provider, ctx.plan, True)
            else:
                transposed = getattr(ctx.weight_provider, "transposed", None)
                weight_t = weight.transpose(-2, -1) if weight is not None else (
                    transposed() if transposed is not None else ctx.weight_provider().transpose(-2, -1)
                )
                to_inputs = _grouped_mm_with_backward_fix(grad.contiguous(), weight_t, offsets)
        return to_inputs, grad if ctx.needs_input_grad[1] else None, None, None, None, None


@_assume_constant_result
def _grouped_mm_is_a_loop(device_type, device_index, dtype):
    """torch._grouped_mm (or its stand-in here) multiplies one expert after the other on this device."""
    device = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    return _torch_grouped_mm_takes_fallback(device, dtype, dtype, 1) or not _check_torch_grouped_mm_supported()


def _lora_starts_base_mm(inputs, source) -> bool:
    """Whether the base product may start from the LoRA term, so that a small LoRA is not rounded away: bf16 products
    that run expert by expert or on Unsloth's Triton kernel. float16 is 8 times finer, and torch's own grouped kernels
    (H100) cannot do it. UNSLOTH_LORA_FIRST_PEFT=0 adds the term to the rounded product."""
    if inputs.dtype != torch.bfloat16 or os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") == "0":
        return False
    if inputs.device.type not in ("cpu", "cuda") or type(inputs) not in _PLAIN_TENSOR_TYPES:
        return False
    param = source
    while hasattr(param, "base_layer"):
        param = param.base_layer
    if getattr(param, "requires_grad", True):
        return False   # a trained base needs its own gradient
    if torch.compiler.is_compiling():
        if _GROUPED_ADDMM_OP is None or _exporting():
            return False
    elif _raw_triton_launch_traced() or _functorch_transform_active() or _cuda_capturing(inputs.device):
        return False
    return _grouped_mm_is_a_loop(inputs.device.type, inputs.device.index, inputs.dtype)


def base_mm_from_lora(inputs, offsets, weight_provider, recompute, plan, lora_term, source, N):
    """lora_term() + base product of N columns, rounded once, or None where that would be slower: the caller adds the term."""
    if _lora_starts_base_mm(inputs, source):
        return _GroupedAddMM.apply(inputs, lora_term(), offsets, weight_provider, recompute, plan)
    if (
        torch.compiler.is_compiling() or inputs.device.type != "cuda" or inputs.dtype not in (torch.bfloat16, torch.float16)
        or os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") == "0" or not _base_is_recomputable(source)
        or type(inputs) not in _PLAIN_TENSOR_TYPES or _raw_triton_launch_traced() or _functorch_transform_active()
        or _triton_grouped_mm_max_rows(inputs.device.index, "lora") == 0
        or _triton_grouped_mm_needs_k_major(inputs.device.index)
    ):
        return None
    parts = [(inputs.shape[0], offsets.shape[0])]
    if recompute and plan is not None:
        parts = [(hi - lo, ends.shape[0]) for _, lo, hi, ends in plan.chunks]
    if not all(_triton_lora_fold_rows_ok(inputs.device, rows, experts, inputs.shape[1], N) for rows, experts in parts):
        return None
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    if not mg.triton_grouped_available(inputs.device):
        return None
    return _GroupedAddMM.apply(inputs, lora_term(), offsets, weight_provider, recompute, plan)


def _base_grouped_mm(inputs, offsets, weight_provider, recompute, plan = None):
    if recompute:
        if plan is not None:
            return _GroupedMMSelectiveRecompute.apply(inputs, weight_provider, plan)
        return _GroupedMMRecompute.apply(inputs, offsets, weight_provider)
    return _grouped_mm_with_backward_fix(inputs, weight_provider(), offsets)


def _lora_fold_base_mm(inputs, offsets, weight_provider, recompute, lora, source, plan = None):
    """Base grouped GEMM with the separated LoRA folded in (moe_lora_fold), or None to keep the separated path."""
    try:
        from unsloth_zoo.temporary_patches.moe_lora_fold import lora_fold_base_mm
    except ImportError:
        return None
    return lora_fold_base_mm(inputs, offsets, weight_provider, recompute, lora, source, plan)


def _gc_moe_checkpoint_call():
    """(routing frame, entry index, replaying) inside an Unsloth checkpoint, else None."""
    if torch.compiler.is_compiling():
        return None
    try:
        from unsloth_zoo.gradient_checkpointing import moe_checkpoint_call
    except ImportError:
        return None
    return moe_checkpoint_call()


def _gc_keep_base_slot(module, checkpoint_call = None):
    if torch.compiler.is_compiling() or checkpoint_call is None:
        return None
    try:
        from unsloth_zoo.temporary_patches.moe_gc_keep_base import keep_base_slot
    except ImportError:
        return None
    return keep_base_slot(module, checkpoint_call)


def _moe_base_and_lora(inputs, offsets, weight_provider, recompute, plan, lora, source, keep_slot, proj):
    """Traced code never keeps the base: the checkpoint state would be frozen at trace time."""
    if keep_slot is not None and plan is None and not torch.compiler.is_compiling():
        try:
            from unsloth_zoo.temporary_patches.moe_gc_keep_base import kept_base_mm
        except ImportError:
            kept_base_mm = None
        found = None if kept_base_mm is None else kept_base_mm(
            inputs, offsets, weight_provider, recompute, lora, source, keep_slot, proj,
        )
        if found is not None:
            return found
    if lora is not None:
        out = _lora_fold_base_mm(inputs, offsets, weight_provider, recompute, lora, source, plan)
        if out is not None:
            return out, None
        if _lora_starts_base_mm(inputs, source):
            delta = _separated_lora_delta(inputs, lora, offsets)
            return _GroupedAddMM.apply(inputs, delta, offsets, weight_provider, recompute, plan), None
    return _base_grouped_mm(inputs, offsets, weight_provider, recompute, plan), lora


def _nf4_fused_base_mm(inputs, offsets, source, proj_type, hidden_dim, model_type, experts_module, lora = None, keep_slot = None):
    """UNSLOTH_MOE_NF4_FUSED grouped GEMM on a frozen NF4 stack; None keeps the dequant path."""
    if os.environ.get("UNSLOTH_MOE_NF4_FUSED", None) in ("", "0"):
        return None   # explicit off: never import the kernel module
    param = source
    while hasattr(param, "base_layer"):
        param = param.base_layer
    if Params4bit is None or not isinstance(param, Params4bit):
        return None   # 16-bit / packed stacks: no shape guard or fallback count under the sm120 default
    if getattr(getattr(param, "quant_state", None), "quant_type", "nf4") != "nf4":
        return None
    try:
        from unsloth_zoo.temporary_patches.moe_nf4_grouped import maybe_nf4_grouped_mm, nf4_auto_fused, nf4_fused_mode
    except Exception:
        return None
    # Unset means the per-device default (fused auto on sm120), not off.
    if nf4_fused_mode(inputs.device) == "0" or not _base_is_recomputable(source):
        return None
    cache = _expert_cache_module(param)
    if cache is not None:
        if _expert_cache_get(cache, param, inputs.dtype, count = False) is not None:
            return None   # a cached 16-bit stack makes the dequant path's decode free
    if (
        not torch.compiler.is_compiling() and nf4_fused_mode(inputs.device) == "auto"
        and not nf4_auto_fused(inputs.shape[0], offsets.shape[0], inputs.device)
    ):
        # Eager has no recompile to avoid: above the cap the dequant path allows the LoRA fold and kept base.
        return None
    preprocess = lambda w: preprocess_weight(w, proj_type, hidden_dim, model_type, experts_module = experts_module)
    addend = None if lora is None else lambda: _separated_lora_delta(inputs, lora, offsets)
    return maybe_nf4_grouped_mm(inputs, offsets, source, preprocess, addend = addend, keep_slot = keep_slot, proj = proj_type)


# UNSLOTH_MOE_SELECTIVE_DEQUANT: auto = num_rows experts if rows <= 7/8 E; 1 = routed set; 0 = full stack.
SELECTIVE_DEQUANT_STATS = {"plans": 0, "dequant_calls": 0, "experts_dequantized": 0, "experts_total": 0}


class _SelectiveDequantPlan:
    __slots__ = ("num_experts", "num_rows", "chunks")

    def __init__(self, num_experts, num_rows, chunks):
        self.num_experts = num_experts
        self.num_rows = num_rows
        self.chunks = chunks   # [(expert slice or int64 ids, row_lo, row_hi, offsets relative to row_lo)]


def _selective_dequant_chunk_experts() -> int:
    try:
        return max(int(os.environ.get("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "0")), 0)
    except ValueError:
        return 0


_DEVICE_TOTAL_BYTES = {}


def _cuda_capturing(device):
    """is_current_stream_capturing alone asks the current device, which may not be the operand's."""
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _auto_dequant_cap_source(experts_module):
    """(cap in bytes or None, class scratch fraction or None); both None means no automatic cap."""
    if "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS" in os.environ:
        return None, None   # an explicit chunk setting wins, 0 included
    raw = os.environ.get("UNSLOTH_MOE_DEQUANT_MAX_MB", "auto").strip().lower()
    if raw not in ("", "auto"):
        try:
            cap = float(raw) * 2**20
        except ValueError:
            return None, None
        return (cap if cap > 0 else None), None
    fraction = getattr(experts_module, "_unsloth_dequant_scratch_fraction", None)
    return None, (float(fraction) if fraction else None)


def _device_headroom_bytes(index):
    """(driver free bytes, callable adding the allocator's reserved but unused blocks); neither syncs the device."""
    free = cuda_free_bytes(index)[0]
    return free, lambda: free + max(torch.cuda.memory_reserved(index) - torch.cuda.memory_allocated(index), 0)


class _TorchCheckpointRecord:
    """Chunk decisions keyed (nth call, module); call counts keyed by graph task id, None for the forward."""
    def __init__(self):
        self.dequant_chunks = {}
        self.counts = {}


def _torch_checkpoint_call(experts_module):
    """Reads torch's non-reentrant hooks: `frame` in the forward, `target_frame_ref`/`gid` in recompute."""
    top = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    if top is None:
        return None
    try:
        hooks = top(True)
        if not hooks:
            return None
        pack = inspect.unwrap(hooks[0])
        cells = dict(zip(pack.__code__.co_freevars, pack.__closure__ or ()))
        if "frame" in cells:
            frame, gid = cells["frame"].cell_contents, None
        elif "target_frame_ref" in cells and "gid" in cells:
            frame, gid = cells["target_frame_ref"].cell_contents(), cells["gid"].cell_contents
        else:
            return None
    except (AttributeError, TypeError, ValueError):
        return None
    if frame is None or not hasattr(frame, "weak_holders"):
        return None
    record = getattr(frame, "_unsloth_dequant_record", None)
    if record is None:
        record = frame._unsloth_dequant_record = _TorchCheckpointRecord()
    counts = record.counts.setdefault(gid, {})
    call = counts.get(id(experts_module), 0)
    counts[id(experts_module)] = call + 1
    return record, call, gid is not None


def _auto_dequant_chunk_experts(splits, dtype, experts_module, device, experts_needed = None, checkpoint_call = None) -> int:
    """A checkpoint replay reuses its first pass's chunk decision, so both run the same plan."""
    record = key = None
    if checkpoint_call is None:
        checkpoint_call = _torch_checkpoint_call(experts_module)
    if checkpoint_call is not None:
        frame, call, replaying = checkpoint_call
        record = getattr(frame, "dequant_chunks", None)
        key = (call, id(experts_module))
        if record is not None and replaying and key in record:
            return record[key]
        if replaying:
            record = None   # never let a replay overwrite (or create) its first pass's decision
    chunk = _auto_dequant_decide_chunk(splits, dtype, experts_module, device, experts_needed)
    if record is not None:
        record[key] = chunk
    return chunk


def _auto_dequant_decide_chunk(splits, dtype, experts_module, device, experts_needed = None) -> int:
    """Experts per chunk, 0 = unchunked. Chunking costs a host sync and disables the kept checkpoint base."""
    cap, fraction = _auto_dequant_cap_source(experts_module)
    if cap is None and fraction is None:
        return 0
    if cap is None and device.type != "cuda":
        return 0
    element = torch.empty((), dtype = dtype).element_size()
    E = splits[0][0]
    needed = E if experts_needed is None else min(max(int(experts_needed), 0), E)
    per_expert = max(inner[0] * inner[1] for _, inner in splits) * element
    scratch = needed * per_expert
    if cap is not None:
        return 0 if scratch <= cap else max(1, int(cap // per_expert))
    index = device.index if device.index is not None else torch.cuda.current_device()
    total = _DEVICE_TOTAL_BYTES.get(index)
    if total is None:
        total = _DEVICE_TOTAL_BYTES[index] = torch.cuda.get_device_properties(index).total_memory
    cap = fraction * total
    if cap <= 0 or scratch <= 2 * cap:
        return 0
    want = 2 * scratch + cap
    free, with_cached = _device_headroom_bytes(index)
    if free >= want or with_cached() >= want:
        return 0
    return max(1, int(cap // per_expert))


def _bnb4bit_expert_split(param):
    """None unless every expert owns whole packed elements and absmax blocks, so gathering experts is exact."""
    while hasattr(param, "base_layer"):
        param = param.base_layer
    if not (HAS_BNB and isinstance(param, Params4bit)):
        return None
    qs = getattr(param, "quant_state", None)
    if qs is None or param.requires_grad:
        return None
    shape = getattr(param, "_original_shape", None) or qs.shape
    if shape is None or len(shape) != 3:
        return None
    E, per_expert = int(shape[0]), int(shape[1]) * int(shape[2])
    weights_per_element = 2 * param.data.element_size()
    if E == 0 or per_expert == 0 or per_expert % qs.blocksize or per_expert % weights_per_element:
        return None
    if param.data.numel() * weights_per_element != E * per_expert or qs.absmax.numel() != E * (per_expert // qs.blocksize):
        return None
    return E, tuple(int(x) for x in shape[1:])


# Gathered ids decode in pieces of at least _SELECTIVE_GATHER_MIN experts and at most 1/8 of the request.
_SELECTIVE_GATHER_PIECES = 8
_SELECTIVE_GATHER_MIN = 32


def _dequantize_bnb4bit_experts(param, experts, target_dtype = None):
    cache = _expert_cache_module(param)
    if cache is None:
        return _dequantize_bnb4bit_experts_once(param, experts, target_dtype)
    # The expert cache may hold the memory this read needs: drop it once and retry.
    return cache.with_expert_cache_oom_retry(lambda: _dequantize_bnb4bit_experts_once(param, experts, target_dtype))


def _dequantize_bnb4bit_experts_once(param, experts, target_dtype = None):
    from bitsandbytes.functional import QuantState

    while hasattr(param, "base_layer"):
        param = param.base_layer
    cache = _expert_cache_module(param)
    cached = _expert_cache_get(cache, param, target_dtype)
    if cached is not None:
        out = cached[experts] if isinstance(experts, slice) else cached.index_select(0, experts)
        return out.to(target_dtype) if target_dtype is not None else out
    E, inner = _bnb4bit_expert_split(param)
    qs = param.quant_state
    blocks = inner[0] * inner[1] // qs.blocksize
    packed_all = param.data.reshape(E, -1)
    absmax_all, offset, absmax2_all = qs.absmax, qs.offset, None
    if qs.nested:
        s2 = qs.state2
        if blocks % s2.blocksize == 0:
            absmax2_all = s2.absmax.reshape(E, -1)
        else:
            # Second-level blocks straddle experts: denest as bitsandbytes does, adding the offset in fp32.
            absmax_all = (bnb.functional.dequantize_blockwise(absmax_all, s2) + offset).float()
            offset = None
    absmax_all = absmax_all.reshape(E, blocks)

    if isinstance(experts, slice):
        n = len(range(*experts.indices(E)))
        pieces = [experts]
    else:
        n = int(experts.numel())
        pieces = list(experts.split(max(_SELECTIVE_GATHER_MIN, -(-n // _SELECTIVE_GATHER_PIECES))))

    def take(t, piece):
        return t[piece] if isinstance(piece, slice) else t.index_select(0, piece)

    out = None
    if len(pieces) > 1:
        out = torch.empty((n,) + inner, dtype = qs.dtype, device = packed_all.device)
    row = 0
    for piece in pieces:
        packed = take(packed_all, piece)
        k = packed.shape[0]
        dest = out[row : row + k] if out is not None else None
        state2 = None
        if absmax2_all is not None:
            state2 = QuantState(
                absmax = take(absmax2_all, piece).reshape(-1), code = qs.state2.code,
                blocksize = qs.state2.blocksize, quant_type = qs.state2.quant_type, dtype = qs.state2.dtype,
            )
        piece_shape = (k,) + inner
        sub = QuantState(
            absmax = take(absmax_all, piece).reshape(-1), shape = torch.Size(piece_shape), code = qs.code,
            blocksize = qs.blocksize, quant_type = qs.quant_type, dtype = qs.dtype, offset = offset, state2 = state2,
        )
        weight = None
        try:
            from unsloth_zoo.temporary_patches.moe_triton_kernels import nf4_dequant_triton
            weight = nf4_dequant_triton(packed, sub, piece_shape, out = dest)
        except ImportError:
            pass
        if weight is None:
            sub_param = torch.Tensor._make_subclass(Params4bit, packed.reshape(-1, 1))
            sub_param.quant_state = sub
            sub_param._original_shape = torch.Size(piece_shape)
            slicer = _get_dequantize_4bit_in_slices()
            weight = slicer(sub_param) if slicer is not None else None
            if weight is None:
                weight = bnb.functional.dequantize_4bit(packed.reshape(-1, 1), sub)
        del packed, sub, state2
        if dest is None:
            out = weight.reshape(piece_shape)
        elif weight.data_ptr() != dest.data_ptr():
            dest.copy_(weight.reshape(piece_shape))
        row += k
        del weight, dest
    if not torch.compiler.is_compiling():   # a traced global write re-traces every call
        SELECTIVE_DEQUANT_STATS["dequant_calls"] += 1
        SELECTIVE_DEQUANT_STATS["experts_dequantized"] += n
        SELECTIVE_DEQUANT_STATS["experts_total"] += E
    return out.to(target_dtype) if target_dtype is not None else out


def _selective_dequant_plan(sources, num_tokens_per_expert, num_rows, experts_module = None, checkpoint_call = None):
    """Expert chunks to dequantize, or None for the full-stack path."""
    mode = os.environ.get("UNSLOTH_MOE_SELECTIVE_DEQUANT", "auto")
    selective = mode == "1"
    chunk = _selective_dequant_chunk_experts()
    capped_scratch = False
    if (
        chunk == 0 and mode != "0" and experts_module is not None
        and _auto_dequant_cap_source(experts_module) != (None, None)   # flag / env first: unflagged models stop here
        and not torch.compiler.is_compiling()
        and not _cuda_capturing(num_tokens_per_expert.device)
    ):
        splits = [_bnb4bit_expert_split(source) for source in sources]
        E = int(num_tokens_per_expert.numel())
        if splits and all(split is not None and split[0] == E for split in splits):
            param = sources[0]
            while hasattr(param, "base_layer"):
                param = param.base_layer
            capped = not selective and 0 < num_rows and 8 * num_rows <= 7 * E
            chunk = _auto_dequant_chunk_experts(
                splits, param.quant_state.dtype, experts_module, num_tokens_per_expert.device,
                experts_needed = num_rows if capped else E, checkpoint_call = checkpoint_call,
            )
            capped_scratch = chunk > 0
    if not selective and chunk == 0:
        if mode == "0":
            return None
        return _capped_dequant_plan(sources, num_tokens_per_expert, num_rows)
    if torch.compiler.is_compiling():
        return None
    device = num_tokens_per_expert.device
    if _cuda_capturing(device):
        return None
    E = int(num_tokens_per_expert.numel())
    for source in sources:
        split = _bnb4bit_expert_split(source)
        if split is None or split[0] != E:
            return None
    counts = num_tokens_per_expert.tolist()
    experts = [e for e, c in enumerate(counts) if c > 0] if (selective or capped_scratch) else list(range(E))
    if not experts:
        return None
    if not chunk and 8 * len(experts) > 7 * E:
        return None   # under 1/8 of the stack to save, not worth the gathers
    chunk = chunk or len(experts)
    ends = []
    total = 0
    for c in counts:
        total += c
        ends.append(total)
    chunks = []
    for i in range(0, len(experts), chunk):
        ids = experts[i : i + chunk]
        row_lo = ends[ids[0]] - counts[ids[0]]
        row_hi = ends[ids[-1]]
        if row_hi == row_lo:
            continue
        contiguous = ids[-1] - ids[0] + 1 == len(ids)
        chunks.append((
            slice(ids[0], ids[-1] + 1) if contiguous else torch.tensor(ids, dtype = torch.int64, device = device),
            row_lo,
            row_hi,
            torch.tensor([ends[e] - row_lo for e in ids], dtype = torch.int32, device = device),
        ))
    if not chunks:
        return None
    SELECTIVE_DEQUANT_STATS["plans"] += 1
    return _SelectiveDequantPlan(E, num_rows, chunks)


def _capped_dequant_plan(sources, num_tokens_per_expert, num_rows):
    """Sync-free plan from shapes only: num_rows experts, routed ids ascending, then unrouted padding."""
    E = int(num_tokens_per_expert.numel())
    if num_rows <= 0 or 8 * num_rows > 7 * E:
        return None
    for source in sources:
        split = _bnb4bit_expert_split(source)
        if split is None or split[0] != E:
            return None
    counts = num_tokens_per_expert
    unrouted_last = (counts == 0).to(torch.int64) * E + torch.arange(E, device = counts.device)
    experts = torch.argsort(unrouted_last)[:num_rows]
    offsets = torch.cumsum(counts.index_select(0, experts), dim = 0, dtype = torch.int32)
    if not torch.compiler.is_compiling():
        SELECTIVE_DEQUANT_STATS["plans"] += 1
    return _SelectiveDequantPlan(E, num_rows, [(experts, 0, num_rows, offsets)])


def _slice_takes_triton(inputs, weight, plan):
    E, K, N = weight.shape
    if not (
        _GROUPED_MM_TRITON_OP is not None
        and inputs.device.type == "cuda"
        and inputs.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == inputs.dtype
        and _triton_grouped_mm_rows_ok(inputs.device, plan.num_rows, plan.num_experts, K, N)
    ):
        return False
    if not torch.compiler.is_compiling() and _raw_triton_launch_traced():
        return False
    # When traced, the slice op's body applies the ROCm layout rule.
    if _triton_grouped_mm_layout_declines(inputs.device, weight) and not torch.compiler.is_compiling() \
            and not _cuda_capturing(inputs.device):
        return False
    if torch.compiler.is_compiling():
        # The self-check launches kernels and syncs: evaluate it outside the trace.
        return _triton_grouped_self_check_passed(inputs.device.type, inputs.device.index)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    return mg.triton_grouped_available(inputs.device)


def _grouped_mm_slice(inputs, weight, offsets, plan):
    """Triton choice and tiles follow the whole (rows, experts) problem so each slice matches it."""
    if _slice_takes_triton(inputs, weight, plan):
        if torch.compiler.is_compiling() and _GROUPED_MM_SLICE_TRITON_OP is not None:
            return _GROUPED_MM_SLICE_TRITON_OP(inputs, weight, offsets, plan.num_rows, plan.num_experts)
        from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
        return mg.generic_grouped_mm(
            inputs.contiguous(), weight, offsets, config_rows = (plan.num_rows, plan.num_experts),
        )
    if weight.dtype == inputs.dtype and not torch.compiler.is_compiling() and not _raw_triton_launch_traced():
        out = _sm75_mm(inputs, weight, offsets)
        if out is not None:
            return out
    return _grouped_mm_eager(inputs, weight, offsets)


def _grouped_mm_slice_triton_impl(inputs, weight, offsets, num_rows, num_experts):
    if _triton_grouped_mm_layout_declines(inputs.device, weight) and not _cuda_capturing(inputs.device):
        return _grouped_mm_eager_all_rows(inputs, weight, offsets)
    if not _triton_grouped_mm_rows_ok_at_run(inputs, num_experts, weight.shape[1], weight.shape[2], rows = num_rows):
        return _grouped_mm_eager_all_rows(inputs, weight, offsets)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    return mg.generic_grouped_mm(inputs.contiguous(), weight, offsets, config_rows = (num_rows, num_experts))


def _register_grouped_mm_slice_triton_op():
    """No autograd formula: _GroupedMMSelectiveRecompute runs this op under no_grad."""
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None
    try:
        return torch.ops.unsloth_zoo.grouped_mm_slice_triton.default
    except (AttributeError, RuntimeError):
        pass
    try:
        @torch.library.custom_op("unsloth_zoo::grouped_mm_slice_triton", mutates_args = ())
        def grouped_mm_slice_triton(
            inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, num_rows: int, num_experts: int,
        ) -> torch.Tensor:
            return _grouped_mm_slice_triton_impl(inputs, weight, offsets, num_rows, num_experts)

        @grouped_mm_slice_triton.register_fake
        def _(inputs, weight, offsets, num_rows, num_experts):
            return inputs.new_empty((inputs.shape[0], weight.shape[-1]))

        return torch.ops.unsloth_zoo.grouped_mm_slice_triton.default
    except Exception:
        return None


_GROUPED_MM_SLICE_TRITON_OP = _register_grouped_mm_slice_triton_op()


def _slice_reads_views(inputs, weight, plan):
    # Views match the copy's bits only on Triton and sm90/sm100 grouped GEMMs, not a per-expert cuBLAS loop.
    if _slice_takes_triton(inputs, weight, plan):
        # Traced, a ROCm layout decline passes the gate but the op body loops: copy, as eager does.
        return not (torch.compiler.is_compiling() and _triton_grouped_mm_layout_declines(inputs.device, weight))
    device = inputs.device
    if device.type != "cuda" or is_rocm_torch(torch):
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _triton_grouped_mm_capability(index)[0] in (9, 10) and _grouped_mm_supported_on(device)


def _transposed_for_slice(weight, inputs, plan):
    weight = weight.transpose(-2, -1)
    return weight if _slice_reads_views(inputs, weight, plan) else weight.contiguous()


def _selective_grouped_mm(inputs, weight_provider, plan, transpose):
    if len(plan.chunks) == 1:
        experts, _, _, offsets = plan.chunks[0]
        weight = weight_provider(experts)
        if transpose:
            weight = _transposed_for_slice(weight, inputs, plan)
        return _grouped_mm_slice(inputs, weight, offsets, plan)
    out = None
    for experts, row_lo, row_hi, offsets in plan.chunks:
        weight = weight_provider(experts)
        if transpose:
            weight = _transposed_for_slice(weight, inputs, plan)
        rows = inputs[row_lo : row_hi]
        if rows.data_ptr() % 16:
            rows = rows.clone()   # grouped GEMMs want 16-byte aligned operands
        part = _grouped_mm_slice(rows, weight, offsets, plan)
        del weight
        if out is None:
            out = inputs.new_empty((inputs.shape[0], part.shape[-1]))
        out[row_lo : row_hi] = part
        del part
    return out


class _GroupedMMSelectiveRecompute(torch.autograd.Function):

    @staticmethod
    def forward(ctx, inputs, weight_provider, plan):
        ctx.weight_provider = weight_provider
        ctx.plan = plan
        with torch.no_grad():
            return _selective_grouped_mm(inputs, weight_provider, plan, False)

    @staticmethod
    def backward(ctx, grad_output):
        with torch.no_grad():
            grad_input = _selective_grouped_mm(grad_output.contiguous(), ctx.weight_provider, ctx.plan, True)
        return grad_input, None, None


def _mxfp4_expert_layout(source, proj_type, hidden_dim, model_type, experts_module):
    """(packed param, transpose_b: weight is P^T of the packed rows) for a frozen packed MXFP4 stack, else None."""
    param = source
    while hasattr(param, "base_layer"):
        param = param.base_layer
    if not is_packed_expert_param(param) or param.requires_grad:
        return None
    transposed = packed_param_transposed(param)
    key = (proj_type, hidden_dim, model_type, transposed, tuple(param._original_shape), type(param).__name__)
    # Dynamo cannot trace a module __dict__ method: use getattr / setattr.
    cache = getattr(experts_module, "_unsloth_mxfp4_layout", None)
    if _TRACE_MXFP4_LAYOUT and torch.compiler.is_compiling():
        # Read only: creating the cache in-graph makes each block recompile on call 2.
        if cache is not None and key in cache:
            transpose_b = cache[key]
        else:
            transpose_b = _mxfp4_layout_transpose(param, proj_type, hidden_dim, model_type, transposed, experts_module)
        return None if transpose_b is None else (param, transpose_b)
    if cache is None:
        cache = {}
        experts_module._unsloth_mxfp4_layout = cache
    if key not in cache:
        cache[key] = _mxfp4_layout_transpose(param, proj_type, hidden_dim, model_type, transposed, experts_module)
    transpose_b = cache[key]
    return None if transpose_b is None else (param, transpose_b)


def _mxfp4_layout_transpose(param, proj_type, hidden_dim, model_type, transposed, experts_module):
    meta = torch.empty(tuple(param._original_shape), device = "meta")
    try:
        weight = preprocess_weight(meta, proj_type, hidden_dim, model_type, experts_module = experts_module)
    except Exception:
        weight = None
    flipped = meta.transpose(-2, -1)
    if weight is meta or (weight is not None and weight.shape == meta.shape and weight.stride() == meta.stride()):
        return transposed
    if weight is not None and weight.shape == flipped.shape and weight.stride() == flipped.stride():
        return not transposed
    return None


# Unpack first from this many rows per expert on. Untimed cards, RTX 30 laptops included, keep 192.
_MXFP4_AUTO_MAX_ROWS = {(12, 0): 768, (8, 9): 384, (8, 6): 320}
_MXFP4_AUTO_NAMES = {(8, 9): "NVIDIA GeForce RTX 40", (8, 6): "NVIDIA GeForce RTX 30"}


def _mxfp4_default_max_rows(capability, name = ""):
    if not name.startswith(_MXFP4_AUTO_NAMES.get(tuple(capability), "")) or (tuple(capability) == (8, 6) and "Laptop" in name):
        return 192
    return _MXFP4_AUTO_MAX_ROWS.get(tuple(capability), 192)


@_assume_constant_result
def _mxfp4_auto_max_rows(device):
    """Constant under torch.compile, as the capability dict fills mid-trace."""
    if is_rocm_torch(torch):
        from unsloth_zoo.rocm_expert_tiles import KERNEL_MAX_ROWS, rocm_tiles_on
        return KERNEL_MAX_ROWS if rocm_tiles_on(device.index) else 192
    capability = _triton_grouped_mm_capability(device.index)
    name = torch.cuda.get_device_name(device.index) if tuple(capability) in _MXFP4_AUTO_NAMES else ""
    return _mxfp4_default_max_rows(capability, name)


def _mxfp4_fused_max_rows(device):
    value = os.environ.get("UNSLOTH_MXFP4_FUSED_MAX_ROWS")
    if value is not None:
        return int(value)
    if device.type != "cuda":
        return 192
    if device.index is None:
        # Traced, current_device() is guarded here, so a device switch recompiles.
        device = torch.device("cuda", torch.cuda.current_device())
    return _mxfp4_auto_max_rows(device)


def _mxfp4_fused_enabled(param, dtype, rows = None) -> bool:
    """UNSLOTH_MXFP4_FUSED_GEMM: auto fuses below the row cutoff, 1 always, dequant and 0 never."""
    if dtype != torch.bfloat16 or param.device.type != "cuda":
        return False
    mode = os.environ.get("UNSLOTH_MXFP4_FUSED_GEMM", "auto")
    if mode in ("0", "dequant"):
        return False
    if mode != "1" and rows is not None:
        if rows >= _mxfp4_fused_max_rows(param.device) * param.shape[0]:
            return False
    from unsloth_zoo.mxfp4_gemm import mxfp4_grouped_mm_available
    return mxfp4_grouped_mm_available(param.device)


@_assume_constant_result
def _rocm_joins_lora(index, gguf = False):
    arch = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "") or "")
    return arch.split(":")[0].strip().lower() in (("gfx1151", "gfx1200", "gfx1201") if gguf else ("gfx1200", "gfx1201"))


def _lora_joins_packed_base(inputs, param = None) -> bool:
    """The kernels add the LoRA term to a packed product before it is rounded, so that a small LoRA is not rounded away.
    UNSLOTH_LORA_FIRST_PEFT=0 adds it to the rounded product. Other Radeon cards are not measured and keep that order."""
    if inputs.dtype not in (torch.bfloat16, torch.float16) or os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") == "0":
        return False
    if inputs.device.type == "cuda" and is_rocm_torch(torch) and not _rocm_joins_lora(
        inputs.device.index or 0, getattr(param, "packed_format", None) == "gguf",
    ):
        return False
    utils = sys.modules.get("unsloth.kernels.utils")
    return utils is None or bool(getattr(utils, "LORA_FUSED_PASSES", True))


def _mxfp4_base_grouped_mm(inputs, offsets, counts, weight_provider, recompute, layout, addend = None):
    """addend: the LoRA term, added to the product before it is rounded."""
    param, transpose_b = layout
    if is_new_packed_expert_param(param):
        from unsloth_zoo.packed_experts import packed_expert_grouped_linear
        if (
            inputs.dtype == torch.float32 and inputs.device.type == "cuda"
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
        ):
            inputs = inputs.to(torch.get_autocast_dtype("cuda"))
        return packed_expert_grouped_linear(inputs, param, counts, transpose_b, addend)
    scales = param.mxfp4_scales
    if scales.device != param.device:
        scales = param.mxfp4_scales = scales.to(param.device)
    if (
        inputs.dtype == torch.float32 and inputs.device.type == "cuda"
        and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        inputs = inputs.to(torch.bfloat16)  # what autocast does to torch._grouped_mm's operands
    if _mxfp4_fused_enabled(param, inputs.dtype, inputs.shape[0]):
        from unsloth_zoo.mxfp4_gemm import mxfp4_expert_grouped_mm
        return mxfp4_expert_grouped_mm(inputs, param.data, scales, counts, transpose_b = transpose_b, addend = addend)
    if recompute and os.environ.get("UNSLOTH_MXFP4_FUSED_GEMM") != "0":
        weight_provider.transposed = lambda: param.dequantize(
            inputs.dtype, token_counts = counts, transpose = not transpose_b,
        )
    # From _mxfp4_fused_max_rows rows per expert on: unpacked first.
    if addend is not None and _lora_starts_base_mm(inputs, param):
        return _GroupedAddMM.apply(inputs, addend, offsets, weight_provider, recompute, None)
    out = _base_grouped_mm(inputs, offsets, weight_provider, recompute)
    return out if addend is None else out + addend


def _gguf_width(layout, inputs):
    """Output width of GGUF experts whose kernel adds the LoRA output before it rounds, else None."""
    param, transpose_b = layout
    if getattr(param, "packed_format", None) != "gguf" or not _lora_joins_packed_base(inputs, param):
        return None
    return int(param.packed_dims()[1 if transpose_b else 2])


def _is_fp8_block_layout(layout) -> bool:
    return layout is not None and getattr(layout[0], "packed_format", None) == "fp8_block"


def _fp8_block_base_mm(inputs, offsets, counts, layout, lora, keep_slot, proj):
    from unsloth_zoo.temporary_patches.moe_fp8_grouped import fp8_block_base_and_lora
    param, transpose_b = layout
    if (
        inputs.dtype == torch.float32 and inputs.device.type == "cuda"
        and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        inputs = inputs.to(torch.bfloat16)
    return fp8_block_base_and_lora(inputs, param, counts, offsets, transpose_b, lora, keep_slot = keep_slot, proj = proj)


_GROUPED_GEMM_AVAILABLE = None
_TORCH_GROUPED_MM_AVAILABLE = hasattr(torch, "_grouped_mm")

_TORCH_GROUPED_MM_SUPPORTED = None


@torch.compiler.disable
def _run_probe_eagerly(probe):
    """Lazy probes must not run on FakeTensors: a meta check can reject and latch the cached flag False."""
    return probe()


def _grouped_mm_probe_device():
    # Typed device: a bare int resolves to the default accelerator.
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu", torch.xpu.current_device())
    return None


def _grouped_mm_device_kind(backend, index):
    try:
        p = backend.get_device_properties(index)
        return (p.name, getattr(p, "major", None), getattr(p, "minor", None), getattr(p, "gcnArchName", None))
    except Exception:
        return index


_GROUPED_MM_FOREIGN = {}   # (type, index) -> None if same GPU model as the probe device, else its model
# (type, index) the process-wide flags were probed on; a device switch must not move it.
_GROUPED_MM_HOME = None
_GROUPED_MM_HOME_LOCK = threading.Lock()
# Every visible accelerator is the home card's model.
_GROUPED_MM_HOMOGENEOUS = False


def _grouped_mm_home():
    """Locked so concurrent first callers on different cards agree."""
    global _GROUPED_MM_HOME, _GROUPED_MM_HOMOGENEOUS
    if _GROUPED_MM_HOME is None:
        device = _grouped_mm_probe_device()
        anchored = False
        with _GROUPED_MM_HOME_LOCK:
            if _GROUPED_MM_HOME is None and device is not None and device.index is not None:
                _GROUPED_MM_HOME = (device.type, device.index)
                _GROUPED_MM_FOREIGN.setdefault(_GROUPED_MM_HOME, None)
                anchored = True
        # Classify other cards now so a traced first use never reaches the compiler-disabled resolver.
        if anchored:
            try:
                count = getattr(torch, device.type).device_count()
            except Exception:
                count = 0
            for i in range(count):
                if (device.type, i) not in _GROUPED_MM_FOREIGN:
                    _resolve_grouped_mm_foreign_kind(torch.device(device.type, i), (device.type, i))
            _GROUPED_MM_HOMOGENEOUS = _grouped_mm_all_cards_alike(device.type, count)
    return torch.device(*_GROUPED_MM_HOME) if _GROUPED_MM_HOME is not None else _grouped_mm_probe_device()


def _grouped_mm_all_cards_alike(home_type, count):
    if count < 1 or any(_GROUPED_MM_FOREIGN.get((home_type, i), 0) is not None for i in range(count)):
        return False
    other = "xpu" if home_type == "cuda" else "cuda"
    try:
        backend = getattr(torch, other, None)
        return not (backend is not None and backend.is_available() and backend.device_count() > 0)
    except Exception:
        return False


def _grouped_mm_traced_kind(device):
    # None = the home model (or not a GPU), False = never seen eagerly.
    if device is None or device.type not in ("cuda", "xpu") or device.index is None: return None
    return _GROUPED_MM_FOREIGN.get((device.type, device.index), False)


def _grouped_mm_foreign_kind(device):
    if device is None or device.type not in ("cuda", "xpu") or device.index is None: return None
    key = (device.type, device.index)
    if key in _GROUPED_MM_FOREIGN: return _GROUPED_MM_FOREIGN[key]
    return _run_probe_eagerly(lambda: _resolve_grouped_mm_foreign_kind(device, key))


def _resolve_grouped_mm_foreign_kind(device, key):
    home = _grouped_mm_home()
    kind = None
    if home is not None and (home.type, home.index) != (device.type, device.index):
        # Typed: a CUDA home must not answer for an XPU card on a host with both.
        kind = (device.type, _grouped_mm_device_kind(getattr(torch, device.type), device.index))
        if home.type == device.type and kind == (home.type, _grouped_mm_device_kind(getattr(torch, home.type), home.index)):
            kind = None
    _GROUPED_MM_FOREIGN[key] = kind
    return kind


_TORCH_GROUPED_MM_SUPPORTED_BY_KIND = {}


def _check_torch_grouped_mm_supported(device = None):
    global _TORCH_GROUPED_MM_SUPPORTED
    if device is not None:
        kind = _grouped_mm_foreign_kind(device)
        if kind is not None:
            supported = _TORCH_GROUPED_MM_SUPPORTED_BY_KIND.get(kind)
            if supported is not None: return supported
            if not _TORCH_GROUPED_MM_AVAILABLE: return False
            return _run_probe_eagerly(lambda: _probe_torch_grouped_mm_supported(device))
    if _TORCH_GROUPED_MM_SUPPORTED is not None: return _TORCH_GROUPED_MM_SUPPORTED
    # Deferred by an OOM: a trace takes the fallback, since a probe there breaks the graph.
    if _GROUPED_MM_SUPPORT_DEFERRED[0] and torch.compiler.is_compiling(): return False
    # Definitive negatives stay traceable so fullgraph traces don't break.
    if not _TORCH_GROUPED_MM_AVAILABLE or _grouped_mm_probe_device() is None:
        _TORCH_GROUPED_MM_SUPPORTED = False
        return False
    return _run_probe_eagerly(_probe_torch_grouped_mm_supported)


def _torch_version_tuple():
    try:
        return tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    except Exception:
        return (0, 0)


# CUDA torch 2.8 raises unless sm90 (Blas.cpp); 2.9+ falls back (GroupedBlas.cpp).
_TORCH_IS_CUDA_BUILD = not is_rocm_torch(torch)
_TORCH_GROUPED_MM_SM90_ONLY = _TORCH_IS_CUDA_BUILD and _torch_version_tuple() == (2, 8)
_TORCH_GROUPED_MM_FALLS_BACK = _TORCH_IS_CUDA_BUILD and _torch_version_tuple() >= (2, 9)
# torch 2.6 Dynamo raises InternalTorchDynamoError tracing the packed layout derivation.
_TRACE_MXFP4_LAYOUT = _torch_version_tuple() >= (2, 7)


def _grouped_mm_falls_back_internally(device_type, kind):
    """ROCm (some cards crash, unsloth#12391) and XPU do not promise a fallback on unprobed cards."""
    if device_type != "cuda": return False
    if _TORCH_GROUPED_MM_FALLS_BACK: return True
    info = kind[1] if isinstance(kind, tuple) and len(kind) == 2 else None
    return _TORCH_GROUPED_MM_SM90_ONLY and isinstance(info, tuple) and info[1] == 9


def _grouped_mm_supported_on(device):
    if _GROUPED_MM_HOMOGENEOUS or not _TORCH_GROUPED_MM_AVAILABLE:
        return _check_torch_grouped_mm_supported()
    if torch.compiler.is_compiling():
        return _grouped_mm_supported_while_tracing(device)
    kind = _grouped_mm_foreign_kind(device)
    if kind is None:
        return _check_torch_grouped_mm_supported()
    return _check_torch_grouped_mm_supported(device)


def _grouped_mm_supported_while_tracing(device):
    # Never probes while tracing: a probe breaks the graph or errors under fullgraph.
    home = _check_torch_grouped_mm_supported()
    kind = _grouped_mm_traced_kind(device)
    if kind is None or _GROUPED_MM_HOMOGENEOUS: return home
    known = None if kind is False else _TORCH_GROUPED_MM_SUPPORTED_BY_KIND.get(kind)
    if known is not None: return known
    return home and _grouped_mm_falls_back_internally(device.type, kind)


# Some ROCm GPUs segfault in grouped_mm (unsloth#12391): run it in a throwaway interpreter first.
_GROUPED_MM_CRASH_PROBE = r"""
import sys
if sys.platform == "win32":   # no "python.exe has stopped working" dialog when the kernel faults
    import ctypes; ctypes.windll.kernel32.SetErrorMode(0x0003)
import torch
d = torch.device("cuda", int(sys.argv[1]))
def probe(x, w, offs):
    offs = torch.tensor(offs, device = d, dtype = torch.int32)
    try: torch._grouped_mm(x, w, offs = offs); torch.cuda.synchronize(d)
    except Exception: pass   # a Python error is caught in-process too; only a crash or hang matters here
half = dict(device = d, dtype = torch.float16)
bf16 = dict(device = d, dtype = torch.bfloat16)
w_t  = torch.ones(4, 64, 32, **bf16).transpose(-2, -1)
probe(torch.ones(1, 8, **half), torch.ones(1, 8, 8, **half), [1])
probe(torch.ones(32, 32, **bf16), w_t, [8, 16, 24, 32])
probe(torch.ones(32, 32, **bf16), w_t.contiguous(), [8, 16, 24, 32])
# The in-process training probe's backward (dX and the 2D x 2D dW) runs here first too.
try:
    x = torch.ones(32, 32, **bf16).requires_grad_(); w = torch.ones(4, 32, 48, **bf16).requires_grad_()
    offs = torch.tensor([8, 8, 13, 32], device = d, dtype = torch.int32)
    torch._grouped_mm(x, w, offs = offs).backward(torch.ones(32, 48, **bf16)); torch.cuda.synchronize(d)
except Exception: pass
"""
_GROUPED_MM_SURVIVES = None
_GROUPED_MM_SURVIVES_BY_KIND = {}
_GROUPED_MM_SURVIVES_LOCK = threading.Lock()


def _grouped_mm_survives_out_of_process(device):
    global _GROUPED_MM_SURVIVES
    kind = _grouped_mm_foreign_kind(device)
    if kind is not None:
        with _GROUPED_MM_SURVIVES_LOCK:
            if kind not in _GROUPED_MM_SURVIVES_BY_KIND:
                _GROUPED_MM_SURVIVES_BY_KIND[kind] = _run_grouped_mm_crash_probe(device)
        return _GROUPED_MM_SURVIVES_BY_KIND[kind]
    if _GROUPED_MM_SURVIVES is not None: return _GROUPED_MM_SURVIVES
    # Publish once known: concurrent first callers wait for the child, never run the kernel.
    with _GROUPED_MM_SURVIVES_LOCK:
        if _GROUPED_MM_SURVIVES is None: _GROUPED_MM_SURVIVES = _run_grouped_mm_crash_probe(device)
    return _GROUPED_MM_SURVIVES


def _run_grouped_mm_crash_probe(device):
    if not is_rocm_torch(torch) or device.type != "cuda": return True
    # Studio's Python _grouped_mm fallback is active: this process never runs the native kernel.
    try:
        dump = torch._C._dispatch_dump("aten::_grouped_mm").splitlines()
        if any(l.startswith("CUDA:") and ".cpp:" not in l for l in dump): return True
    except Exception:
        pass
    import subprocess
    index, env = device.index, None
    # ROCr / ordinal selectors compose with the HIP mask in ways we cannot mirror: keep the parent's env and index.
    layered = any((os.environ.get(var) or "").strip() for var in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"))
    if torch.cuda.device_count() > 1 and not layered:
        # Child sees only this card; HIP indexes into the inherited mask.
        mask = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
        mask = (mask or "").strip()
        if len(mask) >= 2 and mask[0] == mask[-1] == '"': mask = mask[1:-1]
        # clr keeps the first of a repeated entry.
        mask = list(dict.fromkeys(m.strip() for m in mask.split(","))) if mask else None
        # Only plain ordinals map token to logical index (UUIDs alias them); PAL (Windows) uses physical order.
        plain = mask is None or (
            all(m.isdigit() for m in mask) and (sys.platform != "win32" or mask == sorted(mask, key = int))
        )
        if plain and (mask is None or index < len(mask)):
            visible = mask[index] if mask else str(index)
            index, env = 0, dict(os.environ, HIP_VISIBLE_DEVICES = visible, CUDA_VISIBLE_DEVICES = visible)
    # Not multiprocessing: spawn re-imports the caller's __main__.
    try:
        result = subprocess.run(
            [sys.executable, "-c", _GROUPED_MM_CRASH_PROBE, str(index)], env = env,
            stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL, timeout = 180,
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).returncode
    except Exception as e:
        result = type(e).__name__
    if result == 0: return True
    _log_info(f"Unsloth: torch._grouped_mm probe crashed on ROCm GPU {device.index} ({result}); disabling grouped_mm.")
    return False


def _grouped_mm_runs_on(device):
    """None means the probe ran out of memory: callers must not cache it."""
    _GROUPED_MM_LAST_REFUSAL[0] = None
    try:
        dtype = torch.float16

        x = torch.ones((1, 8), device=device, dtype=dtype)
        w = torch.ones((1, 8, 8), device=device, dtype=dtype)
        offs = torch.tensor([1], device=device, dtype=torch.int32)

        torch._grouped_mm(x, w, offs=offs)
        del x, w, offs
    except Exception as exc:
        return None if is_out_of_memory(exc) else False
    refusal = _grouped_mm_trains_on(device)
    if refusal is _PROBE_OUT_OF_MEMORY: return None
    _GROUPED_MM_LAST_REFUSAL[0] = refusal
    return refusal is None


_GROUPED_MM_PROBE_COUNTS = (8, 0, 5, 19)
_GROUPED_MM_TRAINING_PROBE_FAILURE = None
_GROUPED_MM_LAST_REFUSAL = [None]
_GROUPED_MM_SUPPORT_DEFERRED = [False]
# Out of memory is no verdict; None from _grouped_mm_trains_on means it trains.
_PROBE_OUT_OF_MEMORY = "out of memory"
_PROVISIONAL_MOE_BACKEND = [None]


def _grouped_mm_probe_dtype(device):
    if device.type == "cuda" and not is_rocm_torch(torch):
        try:
            if torch.cuda.get_device_capability(device)[0] < 8: return torch.float16
        except Exception:
            return torch.float16
    return torch.bfloat16


def _grouped_mm_on_device(device):
    # torch picks the kernel from the current device, not the operands'.
    backend = getattr(torch, device.type, None) if device.type in ("cuda", "xpu") else None
    context = getattr(backend, "device", None)
    return context(device) if context is not None else contextlib.nullcontext()


def _probe_pack_identity(tensor):
    return tensor


def _probe_saved_tensors_scope():
    # Identity hooks keep probe tensors out of an outer non-reentrant checkpoint, else CheckpointError.
    enabled = getattr(torch._C._autograd, "_saved_tensors_hooks_is_enabled", None)
    if enabled is not None and not enabled(): return contextlib.nullcontext()
    return torch.autograd.graph.saved_tensors_hooks(_probe_pack_identity, _probe_pack_identity)


def _grouped_mm_trains_on(device):
    """Checks forward, dX and dW against per-expert matmuls; None when it trains, else the reason."""
    if os.environ.get("UNSLOTH_MOE_GROUPED_MM_PROBE", "1") == "0": return None
    dtype = _grouped_mm_probe_dtype(device)
    counts = _GROUPED_MM_PROBE_COUNTS
    try:
        with _grouped_mm_on_device(device), torch.inference_mode(False), torch.enable_grad(), _probe_saved_tensors_scope():
            # CPU generator: the global RNG stays untouched.
            gen = torch.Generator(device = "cpu").manual_seed(0)
            E, M, K, N = len(counts), sum(counts), 32, 48
            # torch.set_default_device("cuda") must not move the reference off the CPU generator.
            x, w, dy = (torch.randint(-2, 3, shape, generator = gen, device = "cpu").double()
                        for shape in ((M, K), (E, K, N), (M, N)))
            ends = torch.tensor(counts, device = "cpu").cumsum(0).tolist()
            x_d = x.to(device = device, dtype = dtype).requires_grad_()
            w_d = w.to(device = device, dtype = dtype).requires_grad_()
            offs = torch.tensor(ends, device = device, dtype = torch.int32)
            y = torch._grouped_mm(x_d, w_d, offs = offs)
            dx, dw = torch.autograd.grad(y, (x_d, w_d), dy.to(device = device, dtype = dtype))
            spans = list(zip([0] + ends[:-1], ends))
            # Not on CPU: host-BLAS matmuls SIGILL on AMD ROCm wheels when the CPU lacks AVX2.
            x, w, dy = (t.to(device = device, dtype = torch.float32) for t in (x, w, dy))
            want = (
                ("forward", y, torch.cat([x[s:e] @ w[g] for g, (s, e) in enumerate(spans)])),
                ("dX", dx, torch.cat([dy[s:e] @ w[g].T for g, (s, e) in enumerate(spans)])),
                ("dW", dw, torch.stack([x[s:e].T @ dy[s:e] for s, e in spans])),
            )
            for name, got, ref in want:
                # Exact answers are integers; correct kernels may leave fp32 residue, and `not <=` also rejects NaN.
                if got.shape != ref.shape or not float((got.detach().float() - ref).abs().max()) <= 0.5:
                    raise RuntimeError(f"{name} differs from per-expert matmuls")
        return None
    except Exception as exc:
        if is_out_of_memory(exc): return _PROBE_OUT_OF_MEMORY
        reason = f"{str(dtype).replace('torch.', '')}, {len(counts)} experts: {type(exc).__name__}: {exc}"
        return reason.splitlines()[0][:240]


def _probe_torch_grouped_mm_supported(device = None):
    global _TORCH_GROUPED_MM_SUPPORTED, _TRANSPOSED_VIEW_GROUPED_MM_SAFE, _GROUPED_MM_TRAINING_PROBE_FAILURE
    kind = _grouped_mm_foreign_kind(device)
    if kind is not None:
        supported = _TORCH_GROUPED_MM_SUPPORTED_BY_KIND.get(kind)
        if supported is None:
            supported = _TORCH_GROUPED_MM_AVAILABLE and _grouped_mm_survives_out_of_process(device) and _grouped_mm_runs_on(device)
            if supported is None: return False  # out of memory: probe again next call
            _TORCH_GROUPED_MM_SUPPORTED_BY_KIND[kind] = supported
            # Probe the view here too, so a traced first use does not graph-break on it.
            if kind not in _TRANSPOSED_VIEW_SAFE_BY_KIND:
                safe = supported and _transposed_view_probe(device)
                if safe is not None: _TRANSPOSED_VIEW_SAFE_BY_KIND[kind] = safe  # None = out of memory: ask again
        return supported
    if _TORCH_GROUPED_MM_SUPPORTED is not None: return _TORCH_GROUPED_MM_SUPPORTED

    # The anchored card, not the current one: the flags must describe one card.
    device = _grouped_mm_home() if _TORCH_GROUPED_MM_AVAILABLE else None
    _GROUPED_MM_LAST_REFUSAL[0] = None
    if device is None or not _grouped_mm_survives_out_of_process(device):
        _TORCH_GROUPED_MM_SUPPORTED = False
    else:
        supported = _grouped_mm_runs_on(device)
        _GROUPED_MM_SUPPORT_DEFERRED[0] = supported is None
        if supported is None: return False  # out of memory: probe again next call
        _TORCH_GROUPED_MM_SUPPORTED = supported
    _GROUPED_MM_TRAINING_PROBE_FAILURE = _GROUPED_MM_LAST_REFUSAL[0]
    # Answer the view check here so a cold compiled block does not graph-break on it.
    if _TRANSPOSED_VIEW_GROUPED_MM_SAFE is None:
        _TRANSPOSED_VIEW_GROUPED_MM_SAFE = _TORCH_GROUPED_MM_SUPPORTED and _transposed_view_probe(device)
    return _TORCH_GROUPED_MM_SUPPORTED


def _warm_grouped_mm_devices(devices):
    """Probe only devices this process uses: torchrun ranks would pile CUDA contexts onto one card."""
    if _GROUPED_MM_HOMOGENEOUS or torch.compiler.is_compiling(): return
    seen = set()
    for device in devices:
        try:
            if device is None or device.type not in ("cuda", "xpu") or device.index is None: continue
            kind = _grouped_mm_foreign_kind(device)
            if kind is None or kind in seen: continue
            seen.add(kind)
            # An OOM'd view probe leaves the verdict unset, and a trace copies while it is unset.
            if _check_torch_grouped_mm_supported(device): _transposed_view_safe_on(device)
        except Exception:
            pass


# View check is insurance only: pytorch issue 186365 was a usage error (offs must be cumulative group ends).
_TRANSPOSED_VIEW_GROUPED_MM_SAFE = None


def _transposed_view_grouped_mm_is_safe():
    global _TRANSPOSED_VIEW_GROUPED_MM_SAFE
    if _TRANSPOSED_VIEW_GROUPED_MM_SAFE is not None:
        return _TRANSPOSED_VIEW_GROUPED_MM_SAFE
    # Re-probe in the trace after an OOM: an eager probe would graph-break.
    if _TORCH_GROUPED_MM_SUPPORTED is not None and torch.compiler.is_compiling(): return _view_verdict_at_trace()
    return _resolve_transposed_view_verdict()


def _resolve_transposed_view_verdict():
    global _TRANSPOSED_VIEW_GROUPED_MM_SAFE
    if not _TORCH_GROUPED_MM_AVAILABLE or _grouped_mm_probe_device() is None:
        _TRANSPOSED_VIEW_GROUPED_MM_SAFE = False
        return False
    return _run_probe_eagerly(_probe_transposed_view_grouped_mm_is_safe)


def _probe_card_capturing():
    """The view probe syncs, so it must not run during a CUDA / XPU graph capture."""
    for backend in (getattr(torch, "cuda", None), getattr(torch, "xpu", None)):
        capturing = getattr(backend, "is_current_stream_capturing", None)
        if capturing is None or not backend.is_available(): continue
        if capturing(): return True
        home = _GROUPED_MM_HOME
        if home is not None and home[0] == ("cuda" if backend is torch.cuda else "xpu"):
            with backend.device(home[1]):
                if capturing(): return True
    return False


@_assume_constant_result
def _view_verdict_at_trace():
    # Frozen per trace; fake/proxy tracing and graph capture cannot probe, so they copy.
    try:
        modes = torch._C._TorchDispatchModeKey
        if any(torch._C._get_dispatch_mode(key) is not None for key in (modes.FAKE, modes.PROXY)): return False
        if _exporting(): return False
        if _probe_card_capturing(): return False
    except Exception:
        return False
    return bool(_resolve_transposed_view_verdict())


_TRANSPOSED_VIEW_SAFE_BY_KIND = {}


def _transposed_view_safe_on(device):
    if _GROUPED_MM_HOMOGENEOUS or not _TORCH_GROUPED_MM_AVAILABLE: return _transposed_view_grouped_mm_is_safe()
    if torch.compiler.is_compiling():
        kind = _grouped_mm_traced_kind(device)
        if kind is None: return _transposed_view_grouped_mm_is_safe()
        # Unprobed card: use the contiguous copy, never the home card's verdict.
        return False if kind is False else bool(_TRANSPOSED_VIEW_SAFE_BY_KIND.get(kind, False))
    kind = _grouped_mm_foreign_kind(device)
    if kind is None: return _transposed_view_grouped_mm_is_safe()
    safe = _TRANSPOSED_VIEW_SAFE_BY_KIND.get(kind)
    if safe is not None: return safe
    return _run_probe_eagerly(lambda: _probe_transposed_view_grouped_mm_is_safe(device))


def _probe_transposed_view_grouped_mm_is_safe(device = None):
    global _TRANSPOSED_VIEW_GROUPED_MM_SAFE
    kind = _grouped_mm_foreign_kind(device)
    if kind is not None:
        if kind not in _TRANSPOSED_VIEW_SAFE_BY_KIND:
            safe = _transposed_view_probe(device)
            if safe is None: return False  # out of memory: copy now, probe again next call
            _TRANSPOSED_VIEW_SAFE_BY_KIND[kind] = safe
        return _TRANSPOSED_VIEW_SAFE_BY_KIND[kind]
    if _TRANSPOSED_VIEW_GROUPED_MM_SAFE is not None:
        return _TRANSPOSED_VIEW_GROUPED_MM_SAFE
    _TRANSPOSED_VIEW_GROUPED_MM_SAFE = _transposed_view_probe(_grouped_mm_home())
    return bool(_TRANSPOSED_VIEW_GROUPED_MM_SAFE)  # None (out of memory) stays unlatched


def _transposed_view_probe(device):
    """None means out of memory: callers must not cache it, or every later call copies the experts."""
    safe = False
    try:
        if _TORCH_GROUPED_MM_AVAILABLE and device is not None and _grouped_mm_survives_out_of_process(device):
            E, N, K, M = 4, 64, 32, 32
            # Local generator: manual_seed on the global RNG would shift training.
            gen = torch.Generator(device=device).manual_seed(0)
            A = torch.randn(M, K, dtype=torch.bfloat16, device=device, generator=gen)
            w = torch.randn(E, N, K, dtype=torch.bfloat16, device=device, generator=gen)
            w_t = w.transpose(-2, -1)
            w_tc = w_t.contiguous()
            per = M // E
            offs = torch.arange(per, M + 1, per, dtype=torch.int32, device=device)[:E]
            offs[-1] = M
            ok, ref = True, None
            for _ in range(6):
                row_wise_max = A.abs().amax(dim=-1, keepdim=True)
                _ = A / (row_wise_max / 448.0)     # allocator churn from the #186365 report
                r_view = torch._grouped_mm(A, w_t, offs=offs)
                r_contig = torch._grouped_mm(A, w_tc, offs=offs)
                if (r_view - r_contig).abs().max().item() > 1e-2:
                    ok = False; break
                if ref is None:
                    ref = r_view
                elif (r_view - ref).abs().max().item() > 1e-2:
                    ok = False; break
            safe = ok
    except Exception as exc:
        safe = None if is_out_of_memory(exc) else False
    return safe


_TRITON_ALLOCATOR_INITIALIZED = False
_PERSISTENT_BUFFER = {}   # per device index: a card must never be handed another card's scratch
_original_peft_get_peft_model = None


def _init_triton_allocator():
    global _TRITON_ALLOCATOR_INITIALIZED
    if _TRITON_ALLOCATOR_INITIALIZED: return

    try:
        import triton

        def persistent_alloc_fn(size: int, alignment: int, stream):
            # Triton launches on, and asks for scratch on, the current device.
            device = torch.cuda.current_device()
            buffer = _PERSISTENT_BUFFER.get(device)
            rounded_size = ((size + 128 - 1) // 128) * 128

            if (
                buffer is None
                or buffer.numel() * buffer.element_size()
                < rounded_size
            ):
                buffer = _PERSISTENT_BUFFER[device] = torch.empty(
                    int(rounded_size * 1.1), device=torch.device("cuda", device), dtype=torch.uint8
                )
                buffer.__hibernate__ = {"type": "ignore"}
            return buffer

        triton.set_allocator(persistent_alloc_fn)
        triton._unsloth_allocator_set = True
        _TRITON_ALLOCATOR_INITIALIZED = True
    except Exception:
        pass


def _check_grouped_gemm_available():
    if os.environ.get("UNSLOTH_DISABLE_MOE_TRITON", "0") == "1": return False
    if is_mlx_available(): return False

    global _GROUPED_GEMM_AVAILABLE
    if _GROUPED_GEMM_AVAILABLE is not None: return _GROUPED_GEMM_AVAILABLE

    # The kernel asserts CUDA inputs, so importable does not mean usable on a CPU box.
    if not torch.cuda.is_available():
        _GROUPED_GEMM_AVAILABLE = False
        return False

    # Triton 3.3 (torch 2.7) lacks tl.make_tensor_descriptor, which the JIT resolves while hashing.
    try:
        import triton.language as tl
        if not hasattr(tl, "make_tensor_descriptor"):
            _GROUPED_GEMM_AVAILABLE = False
            return False
    except Exception:
        _GROUPED_GEMM_AVAILABLE = False
        return False

    try:
        from unsloth.kernels.moe.grouped_gemm.interface import grouped_gemm, supports_tma
        _GROUPED_GEMM_AVAILABLE = True
        _init_triton_allocator()
    except (ImportError, ModuleNotFoundError):
        # Circular import while unsloth itself loads, not absent: decide later.
        if _unsloth_importing():
            return False
        _GROUPED_GEMM_AVAILABLE = False
    return _GROUPED_GEMM_AVAILABLE


from functools import lru_cache, wraps


def _unsloth_importing():
    from unsloth_zoo.model_patches_on_import import is_patching

    return is_patching() or bool(getattr(getattr(sys.modules.get("unsloth"), "__spec__", None), "_initializing", False))


_SELECTED_MOE_BACKEND = None
CUBLASLT_GROUPED_GEMM_STATE = {"applied": False}


def apply_cublaslt_grouped_gemm_preference():
    """UNSLOTH_MOE_CUBLASLT_GROUPED_GEMM=1: bf16 _grouped_mm uses cuBLASLt (CUDA 13.3+ builds, sm90 - sm110 only)."""
    # This Unsloth Zoo code section is licensed under AGPL3
    if os.environ.get("UNSLOTH_MOE_CUBLASLT_GROUPED_GEMM", "0").strip().lower() not in ("1", "true", "on", "yes"):
        return False
    matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    try:
        if not matmul.prefer_cublaslt_grouped_gemm:
            matmul.prefer_cublaslt_grouped_gemm = True
            CUBLASLT_GROUPED_GEMM_STATE["applied"] = True
        return bool(matmul.prefer_cublaslt_grouped_gemm)
    except Exception:
        return False  # torch < 2.14 has no such flag


def select_moe_backend():
    # This Unsloth Zoo code section is licensed under AGPL3
    global _SELECTED_MOE_BACKEND
    if _SELECTED_MOE_BACKEND is not None:
        return _SELECTED_MOE_BACKEND
    if _PROVISIONAL_MOE_BACKEND[0] is not None and torch.compiler.is_compiling():
        return _PROVISIONAL_MOE_BACKEND[0]
    backend = _select_moe_backend()
    # Not cached while unsloth imports (its Triton kernels cannot load yet) or in a trace (it would recompile).
    if not _unsloth_importing() and not torch.compiler.is_compiling():
        if _GROUPED_MM_SUPPORT_DEFERRED[0]:
            _PROVISIONAL_MOE_BACKEND[0] = backend
        else:
            _PROVISIONAL_MOE_BACKEND[0] = None
            _SELECTED_MOE_BACKEND = backend
            apply_cublaslt_grouped_gemm_preference()
    return backend


def _clear_selected_moe_backend():
    global _SELECTED_MOE_BACKEND
    _SELECTED_MOE_BACKEND = None
    _PROVISIONAL_MOE_BACKEND[0] = None


select_moe_backend.cache_clear = _clear_selected_moe_backend


def select_moe_backend_for_interleaved_gate_up():
    """Triton cannot run interleaved gate_up (GPT-OSS), so prefer grouped_mm over the loop."""
    # This Unsloth Zoo code section is licensed under AGPL3
    backend = select_moe_backend()
    if backend in ("unsloth_triton", "sonic_moe") and _check_torch_grouped_mm_supported():
        return "grouped_mm"
    return backend


def select_moe_backend_without_sonic(device = None):
    # This Unsloth Zoo code section is licensed under AGPL3
    backend = select_moe_backend()
    if backend == "sonic_moe":
        # On a mixed host the expert's card may lack torch._grouped_mm.
        if getattr(device, "type", None) == "cuda" and not _grouped_mm_supported_on(device):
            return "native_torch"
        return "grouped_mm"
    return backend


def _check_sonic_moe_available():
    if os.environ.get("UNSLOTH_DISABLE_MOE_SONIC", "0") == "1":
        return False
    try:
        from unsloth_zoo.temporary_patches.moe_utils_sonic import sonic_moe_available
        # Probes must not run under Dynamo tracing.
        return _run_probe_eagerly(sonic_moe_available)
    except Exception:
        return False


def _grouped_mm_triton_standin_available(device):
    if os.environ.get("UNSLOTH_MOE_GROUPED_TRITON", "auto").strip().lower() in ("0", "false", "off"): return False
    if os.environ.get("UNSLOTH_DISABLE_MOE_TRITON", "0") == "1": return False
    if _GROUPED_MM_TRITON_OP is None or is_rocm_torch(torch) or getattr(device, "type", None) != "cuda": return False
    try:
        if _triton_grouped_mm_capability(device.index) < (8, 0): return False
        from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
        return bool(mg.triton_grouped_available(device))
    except Exception:
        return False


_GROUPED_MM_FALLBACK_LOGGED = set()


def _log_grouped_mm_fallback(reason, fallback):
    line = (
        f"Unsloth: torch._grouped_mm cannot run MoE training on this GPU ({reason}). Using {fallback} instead. "
        "Opt out: UNSLOTH_MOE_BACKEND=grouped_mm|unsloth_triton|native_torch picks the backend, "
        "UNSLOTH_MOE_GROUPED_TRITON=0 keeps Triton out of grouped_mm, UNSLOTH_MOE_GROUPED_MM_PROBE=0 skips this check."
    )
    # Shared with the compiled-cache copy of this module: one line per process.
    package = sys.modules.get("unsloth_zoo.temporary_patches.moe_utils")
    logged = getattr(package, "_GROUPED_MM_FALLBACK_LOGGED", _GROUPED_MM_FALLBACK_LOGGED)
    if line not in logged:
        logged.add(line)
        print(line)


def _use_grouped_mm_triton_standin(device, reason):
    global _GROUPED_MM_TRITON_STANDIN
    if device is None or not _grouped_mm_triton_standin_available(device):
        _log_grouped_mm_fallback(reason, "the per-expert loop for grouped_mm calls")
        return False
    _GROUPED_MM_TRITON_STANDIN = True
    _log_grouped_mm_fallback(reason, "MoE backend 'grouped_mm' on Unsloth's Triton grouped GEMM kernels")
    return True


def _select_grouped_mm_on_triton(explicit):
    """Auto selection takes the Triton stand-in only after a recorded training probe failure."""
    reason = _GROUPED_MM_TRAINING_PROBE_FAILURE
    if not explicit and reason is None:
        return False
    device = _grouped_mm_home() if _TORCH_GROUPED_MM_AVAILABLE else _grouped_mm_probe_device()
    if device is None or not _grouped_mm_triton_standin_available(device):
        return False
    if reason is None:
        reason = "the single-expert fp16 call failed" if _TORCH_GROUPED_MM_AVAILABLE else "this torch has no _grouped_mm"
    return _use_grouped_mm_triton_standin(device, reason)


def _select_moe_backend():
    requested = os.environ.get("UNSLOTH_MOE_BACKEND")
    if requested:
        if requested == "grouped_mm" and _check_torch_grouped_mm_supported():
            return "grouped_mm"
        if requested == "grouped_mm" and _select_grouped_mm_on_triton(explicit = True):
            return "grouped_mm"
        if requested == "unsloth_triton" and _check_grouped_gemm_available():
            return "unsloth_triton"
        if requested == "native_torch":
            return "native_torch"
        # Opt-in only; still needs torch._grouped_mm for LoRA GEMMs and fallbacks.
        if (
            requested == "sonic_moe"
            and _check_torch_grouped_mm_supported()
            and _check_sonic_moe_available()
        ):
            _log_info("Unsloth: Using MoE backend 'sonic_moe'")
            return "sonic_moe"
        _log_info(f"Unsloth: '{requested}' backend requested but is not available. Falling back to next available.")

    if _rocm_arch_prefers_unsloth_triton() and _check_grouped_gemm_available():
        _log_info("Unsloth: Using MoE backend 'unsloth_triton' (ROCm gfx1151: torch._grouped_mm is a synced per-expert loop)")
        return "unsloth_triton"
    if _check_torch_grouped_mm_supported():
        _log_info("Unsloth: Using MoE backend 'grouped_mm'")
        return "grouped_mm"
    if _select_grouped_mm_on_triton(explicit = False):
        return "grouped_mm"
    backend = "native_torch"
    if _check_grouped_gemm_available() and _unsloth_triton_beats_loop():
        _log_info("Unsloth: Using MoE backend 'unsloth_triton'")
        backend = "unsloth_triton"
    if _GROUPED_MM_TRAINING_PROBE_FAILURE is not None:
        _log_grouped_mm_fallback(_GROUPED_MM_TRAINING_PROBE_FAILURE, f"MoE backend '{backend}'")
    return backend


# On these ROCm archs torch._grouped_mm is a per-expert mm loop with a host sync per expert.
_ROCM_UNSLOTH_TRITON_ARCHS = ("gfx1151",)


def _moe_home_index():
    """CUDA index of the home card, which may differ from the current device; None without a CUDA home."""
    try:
        home = _grouped_mm_home()
    except Exception:
        home = None
    if home is not None and home.type == "cuda" and home.index is not None:
        return home.index
    return None


def _rocm_arch_prefers_unsloth_triton():
    if not is_rocm_torch(torch):
        return False
    try:
        if not torch.cuda.is_available():
            return False
        arch = str(getattr(torch.cuda.get_device_properties(_moe_home_index()), "gcnArchName", "") or "")
    except Exception:
        return False
    return arch.split(":", 1)[0] in _ROCM_UNSLOTH_TRITON_ARCHS


def _unsloth_triton_beats_loop():
    """Below sm80 (T4 / V100) the Triton grouped GEMM is slower than the per-expert loop."""
    if is_rocm_torch(torch):
        return True
    try:
        return torch.cuda.get_device_capability(_moe_home_index())[0] >= 8
    except Exception:
        return True


@torch.compiler.disable
def _read_cpu_bf16_native():
    # Importing unsloth_zoo.cpu here would pull in its loader, so unknown until the CPU route loads it.
    runtime = sys.modules.get("unsloth_zoo.cpu.runtime")
    if runtime is None:
        return None
    try:
        _CPU_BF16_NATIVE[0] = bool(runtime.cpu_bf16_supported())
    except Exception:
        _CPU_BF16_NATIVE[0] = False
    return _CPU_BF16_NATIVE[0]


def _cpu_float32_experts():
    """True on a CPU known to lack native bf16; unknown keeps 16-bit."""
    native = _CPU_BF16_NATIVE[0]
    if native is None and not torch.compiler.is_compiling():
        native = _read_cpu_bf16_native()
    return native is False


def moe_compute_dtype(hidden_states):
    """Never float32, except for a float32 activation on a CPU without native bf16 (emulated GEMMs)."""
    dtype = hidden_states.dtype
    if dtype in (torch.bfloat16, torch.float16):
        return dtype
    device_type = hidden_states.device.type
    try:
        # is_autocast_available is untraceable on torch <= 2.11 and would graph-break every MoE layer.
        if (
            device_type != "meta"
            and (torch.compiler.is_compiling() or torch.amp.is_autocast_available(device_type))
            and torch.is_autocast_enabled(device_type)
        ):
            autocast_dtype = torch.get_autocast_dtype(device_type)
            if autocast_dtype in (torch.bfloat16, torch.float16):
                return autocast_dtype
    except (AttributeError, RuntimeError, TypeError):
        pass
    if device_type == "cpu" and dtype == torch.float32 and _cpu_float32_experts():
        return torch.float32
    # Not is_bf16_supported(): it reads the current device, not the activation's, and counts sm < 80 emulation.
    if (
        device_type == "cuda"
        and not is_rocm_torch(torch)
        and torch.cuda.get_device_capability(hidden_states.device)[0] < 8
    ):
        return torch.float16
    return torch.bfloat16


_SWAP_VIA_INSTANCE_DICT = _torch_version_tuple() < (2, 5)


def swap_moe_weights_for_call(experts_module, gate_up_proj, down_proj, forward_fn, *args):
    # Swap _parameters entries: a __dict__ write shadows later FSDP2 swaps and leaves a freed buffer.
    names = ("gate_up_proj", "down_proj")
    params = experts_module._parameters
    instance_dict = experts_module.__dict__
    # torch < 2.5 Dynamo ignores the _parameters swap (wrong output, no grads), so shadow via __dict__.
    registered = {} if _SWAP_VIA_INSTANCE_DICT else {name: params[name] for name in names if name in params}
    saved = {name: instance_dict[name] for name in names if name not in registered and name in instance_dict}
    for name, tensor in zip(names, (gate_up_proj, down_proj)):
        if name in registered:
            params[name] = tensor
        else:
            object.__setattr__(experts_module, name, tensor)
    try:
        return forward_fn(experts_module, *args)
    finally:
        for name in names:
            if name in registered:
                params[name] = registered[name]
            elif name in saved:
                instance_dict[name] = saved[name]
            else:
                instance_dict.pop(name, None)


def is_ungated_experts(module) -> bool:
    params = module._parameters
    return "up_proj" in params and "down_proj" in params and "gate_proj" not in params


def _moe_uses_new_packed_expert_weights(module) -> bool:
    up = "up_proj" if "up_proj" in getattr(module, "_parameters", ()) else "gate_up_proj"
    for name in (up, "down_proj"):
        param = getattr(module, name, None)
        while param is not None and hasattr(param, "base_layer"):
            param = param.base_layer
        if is_new_packed_expert_param(param):
            return True
    return False


def forward_moe_backend_post_expert_norm(self, backend, hidden_states, top_k_index, top_k_weights):
    """The expert-output norm precedes the routing weights, so the backend runs with unit weights."""
    # This Unsloth Zoo code section is licensed under AGPL3
    num_tokens, top_k = top_k_index.shape
    rows = hidden_states.repeat_interleave(top_k, dim = 0) if top_k != 1 else hidden_states
    expert_ids = top_k_index.reshape(-1)
    unit_weights = torch.ones_like(top_k_weights).reshape(-1, 1)
    proj_out = backend(self, rows, expert_ids.unsqueeze(-1), unit_weights)
    # transformers 5.26+ has _apply_post_expert_norm; earlier releases use the post_expert_norm module.
    apply_norm = getattr(self, "_apply_post_expert_norm", None)
    proj_out = apply_norm(proj_out, expert_ids) if apply_norm is not None else self.post_expert_norm(proj_out)
    # fp32 routing weights promote the product, as in transformers' own weighted sum.
    weighted = proj_out.view(num_tokens, top_k, -1) * top_k_weights.unsqueeze(-1)
    return weighted.sum(dim = 1).to(hidden_states.dtype)


def forward_moe_backend(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    # This Unsloth Zoo code section is licensed under AGPL3

    # Keep the parameter count (patch_function checks it); checkpoint replay must reuse the first routing.
    moe_checkpoint_routing = None
    try:
        from unsloth_zoo.gradient_checkpointing import moe_checkpoint_routing
    except ImportError:
        pass
    if moe_checkpoint_routing is not None:
        top_k_index, top_k_weights = moe_checkpoint_routing(self, top_k_index, top_k_weights)
    if getattr(self, "has_post_expert_norm", False):
        from unsloth_zoo.temporary_patches.moe_utils import forward_moe_backend_post_expert_norm
        return forward_moe_backend_post_expert_norm(
            self, forward_moe_backend_rows, hidden_states, top_k_index, top_k_weights
        )
    return forward_moe_backend_rows(self, hidden_states, top_k_index, top_k_weights)


def forward_moe_backend_rows(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    # This Unsloth Zoo code section is licensed under AGPL3

    # Wrap only the import in try: a runtime error in the bnb4bit / fp8 path must propagate.

    # Absolute import: the copy in the compiled module has no module globals.
    from unsloth_zoo.temporary_patches.moe_utils import _moe_uses_new_packed_expert_weights

    if _moe_uses_new_packed_expert_weights(self):
        # NVFP4 / MXFP8 stacks dequantize in chunks in the grouped-GEMM forward; other backends index the weight.
        return forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)

    _moe_uses_bnb4bit_expert_weights = forward_moe_backend_bnb4bit = None
    try:
        from unsloth_zoo.temporary_patches.moe_utils_bnb4bit import (
            _moe_uses_bnb4bit_expert_weights,
            forward_moe_backend_bnb4bit,
        )
    except ImportError:
        pass
    if _moe_uses_bnb4bit_expert_weights is not None and _moe_uses_bnb4bit_expert_weights(self):
        result = forward_moe_backend_bnb4bit(self, hidden_states, top_k_index, top_k_weights)
        if result is not None:
            return result

    _moe_uses_fp8_expert_weights = forward_moe_backend_fp8 = None
    try:
        from unsloth_zoo.temporary_patches.moe_utils_fp8 import (
            _moe_uses_fp8_expert_weights,
            forward_moe_backend_fp8,
        )
    except ImportError:
        pass
    if _moe_uses_fp8_expert_weights is not None and _moe_uses_fp8_expert_weights(self):
        return forward_moe_backend_fp8(self, hidden_states, top_k_index, top_k_weights)

    # BF16 / FP16 decode-sized no-grad calls run only the routed experts.
    routed_moe_forward = None
    try:
        from unsloth_zoo.temporary_patches.moe_routed import routed_moe_forward
    except ImportError:
        pass
    if routed_moe_forward is not None:
        result = routed_moe_forward(self, hidden_states, top_k_index, top_k_weights)
        if result is not None:
            return result

    backend = select_moe_backend()
    if backend == "sonic_moe":
        # Absolute import: this function is copied into unsloth_compiled_cache.
        forward_sonic_moe = None
        try:
            from unsloth_zoo.temporary_patches.moe_utils_sonic import forward_sonic_moe
        except ImportError:
            pass
        if forward_sonic_moe is not None:
            return forward_sonic_moe(self, hidden_states, top_k_index, top_k_weights)
        backend = "grouped_mm"
    if backend == "grouped_mm":
        return forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)
    # Triton kernels assume split gate_up, SiLU, no bias: interleaved GPT-OSS gate_up takes the eager loop.
    if backend == "unsloth_triton" and not _gate_up_is_interleaved(self):
        return forward_triton_grouped_gemm(self, hidden_states, top_k_index, top_k_weights)
    return forward_native_moe_loop(self, hidden_states, top_k_index, top_k_weights)


# Off by default: incrementing a module global re-traces the compiled MoE block every step.
_EXPERT_COUNT_CALLS = [0]
_COUNT_DEBUG = os.environ.get("UNSLOTH_MOE_COUNT_DEBUG", "0") == "1"


def _count_tokens_per_expert(
    flat_experts: torch.Tensor,
    num_experts: int,
    dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """Per-expert token counts, WITHOUT synchronising the device.

    Drop-in replacement for ``torch.bincount(flat_experts, minlength=num_experts)``
    returning shape ``[num_experts]`` and the requested ``dtype``.

    Why not bincount: on CUDA the output size of ``bincount`` depends on the data
    (it must learn ``max(input)`` even when ``minlength`` is given), so the kernel
    D2H-copies and blocks the host. Measured on B200, E=256 / 16384 routed rows:
    2 sync warnings under ``torch.cuda.set_sync_debug_mode("warn")`` and ~58 us of
    host time per call, versus 0 warnings and ~19 us here. With one MoE layer per
    block that drain happens tens of times per step.

    ``scatter_add_`` accumulates with atomics, so the ORDER of accumulation is
    nondeterministic; integer addition is associative and commutative and every
    addend is exactly 1, so the SUM is bit-exact and run-to-run deterministic
    regardless of order. Verified bit-identical to ``bincount`` over random,
    skewed, empty and single-token routings, and it does not trip
    ``torch.use_deterministic_algorithms(True)``.

    Caveat, same precondition as the caller already relies on: ``flat_experts``
    must hold values in ``[0, num_experts)``. That holds for router ``topk``
    output by construction. Out-of-range values make ``bincount`` silently return
    a LONGER tensor (breaking the downstream ``offs=`` shape) whereas this writes
    out of bounds, so neither is safe; the difference is only in how it fails.
    """
    # This Unsloth Zoo code section is licensed under AGPL3
    if flat_experts.dim() != 1:
        flat_experts = flat_experts.reshape(-1)
    # scatter_add_ needs an int64 index.
    index = flat_experts if flat_experts.dtype == torch.int64 else flat_experts.long()
    counts = torch.zeros(num_experts, dtype=dtype, device=flat_experts.device)
    counts.scatter_add_(0, index, torch.ones_like(index, dtype=dtype))
    return counts


if _COUNT_DEBUG:
    def count_tokens_per_expert(flat_experts, num_experts, dtype=torch.int32):
        _EXPERT_COUNT_CALLS[0] += 1
        return _count_tokens_per_expert(flat_experts, num_experts, dtype)

    count_tokens_per_expert.__doc__ = _count_tokens_per_expert.__doc__
else:
    count_tokens_per_expert = _count_tokens_per_expert


def moe_routing_sort(top_k_index, num_experts):
    """(counts int32 [E], stable argsort int64 [N], cumsum(counts) int32 [E]), sync-free; Triton on CUDA."""
    # This Unsloth Zoo code section is licensed under AGPL3
    if _TRITON_ROUTING is not None:
        return _TRITON_ROUTING(top_k_index, num_experts)
    flat_experts = top_k_index.reshape(-1)
    counts = count_tokens_per_expert(flat_experts, num_experts, torch.int32)
    sorted_indices = flat_experts.argsort(stable=True)
    return counts, sorted_indices, torch.cumsum(counts, dim=0, dtype=torch.int32)


try:
    from unsloth_zoo.temporary_patches.moe_routing_triton import moe_routing_sort as _TRITON_ROUTING
except Exception:
    _TRITON_ROUTING = None


@torch.no_grad()
def _get_routing_indices(selected_experts, num_experts):
    # This Unsloth Zoo code section is licensed under AGPL3

    token_counts_by_expert, gather_indices, _ = moe_routing_sort(selected_experts, num_experts)
    return token_counts_by_expert, gather_indices


def combine_permuted_moe_outputs(
    permuted_output: torch.Tensor,
    sorted_indices: torch.Tensor,
    num_tokens: int,
    top_k: int,
    out_dtype = None,
) -> torch.Tensor:
    """Sums top_k outputs per token in a fixed order: index_add_ uses CUDA atomics, so results vary per run."""
    # This Unsloth Zoo code section is licensed under AGPL3

    # Raise, not assert: python -O strips asserts and a wrong reduction would be silent.
    if sorted_indices.numel() != permuted_output.shape[0]:
        raise ValueError(
            f"Unsloth: expected a full permutation of {permuted_output.shape[0]} routed slots, "
            f"got {sorted_indices.numel()} indices"
        )
    # inverse_indices[sorted_indices[i]] = i; cast to out_dtype after the sum so it rounds once.
    inverse_indices = torch.empty_like(sorted_indices)
    inverse_indices.scatter_(
        0,
        sorted_indices,
        torch.arange(
            sorted_indices.numel(),
            device = sorted_indices.device,
            dtype = sorted_indices.dtype,
        ),
    )
    combined = (
        permuted_output
        .index_select(0, inverse_indices)
        .view(num_tokens, top_k, permuted_output.shape[-1])
        .sum(dim = 1)
    )
    if out_dtype is not None:
        combined = combined.to(out_dtype)
    return combined


class _RoutedRowGather(torch.autograd.Function):
    """Fixed-order backward, no atomic adds; an unrolled top_k sum miscompiled on torch 2.13 with dynamic shapes."""
    # This Unsloth Zoo code section is licensed under AGPL3

    @staticmethod
    def forward(ctx, hidden_states, sorted_indices, top_k):
        ctx.save_for_backward(sorted_indices)
        ctx.num_tokens = hidden_states.shape[0]
        ctx.top_k = top_k
        return hidden_states.index_select(0, sorted_indices // top_k)

    @staticmethod
    def backward(ctx, grad_rows):
        (sorted_indices,) = ctx.saved_tensors
        grad = combine_permuted_moe_outputs(grad_rows, sorted_indices, ctx.num_tokens, ctx.top_k)
        return grad, None, None


# Default from top_k 8 (L4: -55% at k 8, +22% at k 4). Env =1: every top_k > 2, =0: never.
_DETERMINISTIC_GATHER = os.environ.get("UNSLOTH_MOE_DETERMINISTIC_GATHER", "")
_DETERMINISTIC_GATHER_MIN_TOP_K = {"1": 3, "0": 1 << 30}.get(_DETERMINISTIC_GATHER, 8)


def gather_routed_rows(hidden_states, sorted_indices, top_k):
    """sorted_indices must be the full argsort from moe_routing_sort; eager backward is already reproducible."""
    # This Unsloth Zoo code section is licensed under AGPL3
    if (
        top_k >= _DETERMINISTIC_GATHER_MIN_TOP_K
        and torch.compiler.is_compiling()
        and hidden_states.requires_grad
        and torch.is_grad_enabled()
        and sorted_indices.numel() == hidden_states.shape[0] * top_k
    ):
        return _RoutedRowGather.apply(hidden_states, sorted_indices, top_k)
    return hidden_states[sorted_indices // top_k]


def _silu_and_mul(x):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


try:
    from unsloth_zoo.temporary_patches import moe_fused_swiglu as _MOE_FUSED_SWIGLU
except Exception:
    _MOE_FUSED_SWIGLU = None


def _act_fn_is_silu(act_fn) -> bool:
    if act_fn is F.silu:
        return True
    # Exact types only: a subclass may override forward.
    return type(act_fn) is torch.nn.SiLU or type(act_fn).__name__ == "SiLUActivation"


def _fused_moe_activation(module, gate_up, interleaved, allow_gptoss = True):
    """None tells the caller to run its bit-identical eager path."""
    _sw = _MOE_FUSED_SWIGLU
    if _sw is None or not _sw.fused_swiglu_supported(gate_up):
        return None
    # Compiled frames round once, matching Inductor's fusion of the eager expression.
    eager_rounding = not torch.compiler.is_compiling()
    alpha, limit = 1.702, 7.0
    if "GptOssExperts" in module.__class__.__name__:
        if not allow_gptoss:
            return None
        act = _sw.ACT_GPTOSS
        alpha, limit = float(getattr(module, "alpha", 1.702)), float(getattr(module, "limit", 7.0))
    else:
        act_fn = getattr(module, "act_fn", None)
        if act_fn is not None and callable(act_fn) and not _act_fn_is_silu(act_fn):
            return None
        act = _sw.ACT_SILU
    if eager_rounding and not _sw.fused_swiglu_self_check(gate_up.device, gate_up.dtype, act, interleaved, alpha, limit):
        return None
    return _sw.moe_fused_swiglu(gate_up, act, interleaved, alpha, limit, eager_rounding)



def _active_lora_adapter_names(wrapper) -> Optional[list]:
    """In PEFT order; None if the wrapper does not track active adapters."""
    try:
        active = wrapper.active_adapters
    except Exception:
        return None
    if isinstance(active, str):
        active = [active]
    if not isinstance(active, (list, tuple)):
        return None
    lora_A = wrapper.lora_A
    return [name for name in active if name in lora_A]


def _has_lora_adapters(param) -> bool:
    if not hasattr(param, "lora_A") or not hasattr(param, "lora_B"):
        return False
    if hasattr(param, "disable_adapters") and param.disable_adapters:
        return False
    if hasattr(param, "merged") and param.merged:
        return False
    if len(param.lora_A) == 0:
        return False
    active = _active_lora_adapter_names(param)
    return active is None or len(active) > 0


# Fused lora_B is reshape(out, r, E), column j is expert j % E, as in PEFT; lora_A is reshape(E, r, in).
LORA_B_LAYOUT_RANK_MAJOR = "rank_major"

# Legacy expert-slowest lora_B with r columns per expert, kept to read adapters from older Unsloth.
LORA_B_LAYOUT_GROUPED_BY_EXPERT = "grouped_by_expert"

_LORA_B_LAYOUTS = (LORA_B_LAYOUT_RANK_MAJOR, LORA_B_LAYOUT_GROUPED_BY_EXPERT)


class MoELoRABLayoutError(ValueError):
    """Own type so _extract_lora_from_wrapper re-raises it and does not silently drop the adapter."""


def _read_moe_lora_b_layout_from_env() -> str:
    # This Unsloth Zoo code section is licensed under AGPL3

    layout = os.environ.get("UNSLOTH_MOE_LORA_B_LAYOUT", LORA_B_LAYOUT_RANK_MAJOR)
    if layout not in _LORA_B_LAYOUTS:
        raise MoELoRABLayoutError(
            f"Unsloth: UNSLOTH_MOE_LORA_B_LAYOUT must be one of {_LORA_B_LAYOUTS}, got "
            f"{layout!r}."
        )
    return layout


_MOE_LORA_B_LAYOUT = _read_moe_lora_b_layout_from_env()


def moe_lora_b_layout() -> str:
    """Process-wide mode, not stored on the adapter: set the env variable before any MoE work and leave it set."""
    global _MOE_LORA_B_LAYOUT
    # Refresh while tracing too: import unsloth runs before the application sets the variable.
    _MOE_LORA_B_LAYOUT = _read_moe_lora_b_layout_from_env()
    return _MOE_LORA_B_LAYOUT


def _resolve_moe_lora_b_layout(layout) -> str:
    """Validate a named layout too: a typo would silently permute a standard adapter's columns."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if layout is None:
        return moe_lora_b_layout()
    if layout not in _LORA_B_LAYOUTS:
        raise MoELoRABLayoutError(
            f"Unsloth: lora_B layout must be one of {_LORA_B_LAYOUTS}, got {layout!r}."
        )
    return layout


def _moe_lora_b_column_permutation(num_experts, rank_per_expert, device, invert = False):
    """Forward: out[:, k] = weight_B[:, perm[k]], from rank-major to expert-major; invert swaps the axes."""
    total = num_experts * rank_per_expert
    rows, columns = (num_experts, rank_per_expert) if invert else (rank_per_expert, num_experts)
    return torch.arange(total, device = device).view(rows, columns).t().reshape(-1)


class _ExpertMajorGroupedOperand(torch.autograd.Function):
    """A view lets Inductor elide the copy _grouped_mm needs; saves no tensors for non-reentrant checkpointing."""
    # This Unsloth Zoo code section is licensed under AGPL3

    @staticmethod
    def forward(ctx, weight_B, num_experts, rank_per_expert, layout):
        ctx.num_experts = num_experts
        ctx.rank_per_expert = rank_per_expert
        ctx.layout = layout
        ctx.dim_B = weight_B.shape[0]
        if layout == LORA_B_LAYOUT_RANK_MAJOR and not torch.compiler.is_compiling():
            from unsloth_zoo.temporary_patches.moe_weight_transpose import transpose_lora_b
            operand = transpose_lora_b(weight_B, ctx.dim_B, rank_per_expert, num_experts)
            if operand is not None:
                return operand
        rows = weight_B.t()
        if layout == LORA_B_LAYOUT_RANK_MAJOR:
            columns = _moe_lora_b_column_permutation(
                num_experts, rank_per_expert, weight_B.device,
            )
            rows = rows.index_select(0, columns)
        else:
            rows = rows.contiguous()
        return rows.reshape(num_experts, rank_per_expert, ctx.dim_B)

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.layout == LORA_B_LAYOUT_RANK_MAJOR and not torch.compiler.is_compiling() and not torch.is_grad_enabled():
            from unsloth_zoo.temporary_patches.moe_weight_transpose import transpose_lora_b
            grad = transpose_lora_b(grad_output, ctx.num_experts, ctx.rank_per_expert, ctx.dim_B)
            if grad is not None:
                return grad.view(ctx.dim_B, -1), None, None, None
        rows = grad_output.reshape(ctx.num_experts * ctx.rank_per_expert, ctx.dim_B)
        if ctx.layout == LORA_B_LAYOUT_RANK_MAJOR:
            columns = _moe_lora_b_column_permutation(
                ctx.num_experts, ctx.rank_per_expert, grad_output.device, invert = True,
            )
            rows = rows.index_select(0, columns)
        return rows.t(), None, None, None


class _ExpertMajorColumns(torch.autograd.Function):
    """Saves no tensors: index_select would save an index and fail non-reentrant checkpointing's count check."""
    # This Unsloth Zoo code section is licensed under AGPL3

    @staticmethod
    def forward(ctx, weight_B, num_experts, rank_per_expert):
        ctx.num_experts = num_experts
        ctx.rank_per_expert = rank_per_expert
        columns = _moe_lora_b_column_permutation(
            num_experts, rank_per_expert, weight_B.device,
        )
        return weight_B.index_select(1, columns)

    @staticmethod
    def backward(ctx, grad_output):
        columns = _moe_lora_b_column_permutation(
            ctx.num_experts, ctx.rank_per_expert, grad_output.device, invert = True,
        )
        return grad_output.index_select(1, columns), None, None


def _moe_lora_b_columns_expert_major(weight_B, num_experts, rank_per_expert, layout):
    """Shared with unflatten_moe_lora_b: non-reentrant checkpoint recompute must save the same tensors."""
    # This Unsloth Zoo code section is licensed under AGPL3

    layout = _resolve_moe_lora_b_layout(layout)
    if layout != LORA_B_LAYOUT_RANK_MAJOR:
        return weight_B
    # PEFT packs expert index fastest: column j holds expert j % num_experts.
    return _ExpertMajorColumns.apply(weight_B, num_experts, rank_per_expert)


def unflatten_moe_lora_b(
    weight_B: torch.Tensor,
    num_experts: int,
    rank_per_expert: int,
    dim_B: int,
    layout: str = None,
) -> torch.Tensor:
    """(out, E*R) to (E, out, R); a view chain would let Inductor elide the copy and break aten._grouped_mm."""
    weight_B = _moe_lora_b_columns_expert_major(
        weight_B, num_experts, rank_per_expert, layout,
    )
    return weight_B.reshape(dim_B, num_experts, rank_per_expert).permute(1, 0, 2).contiguous()


def moe_lora_b_expert_columns(
    expert_idx: int,
    num_experts: int,
    rank_per_expert: int,
    layout: str = None,
) -> slice:
    """Columns of one expert in a flat (out, E*R) lora_B; must agree with unflatten_moe_lora_b."""
    layout = _resolve_moe_lora_b_layout(layout)
    if layout == LORA_B_LAYOUT_RANK_MAJOR:
        return slice(expert_idx, num_experts * rank_per_expert, num_experts)
    return slice(expert_idx * rank_per_expert, (expert_idx + 1) * rank_per_expert)


# torch._grouped_mm wants a rank of whole 16 bytes, else the factor is padded, which copies it.
_LORA_A_VIEW_RANKS = range(8, 65, 8)


def _gguf_lora_a_view(wrapper, weight_A, rank):
    """Without checkpointing a copy of each LoRA A would stay until the backward pass: 40 MiB per layer of Qwen4 35B."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if (
        not torch.is_grad_enabled() or is_rocm_torch(torch)   # not timed on AMD cards
        or weight_A.dtype != torch.bfloat16 or rank not in _LORA_A_VIEW_RANKS
        or type(weight_A) not in _PLAIN_TENSOR_TYPES or not weight_A.is_contiguous()
        or not getattr(wrapper, "training", False) or not hasattr(wrapper, "get_base_layer")
    ):
        return False
    params = getattr(wrapper.get_base_layer(), "_parameters", {})
    param = params.get(getattr(wrapper, "parameter_name", None))
    return getattr(param, "packed_format", None) == "gguf" and not param.requires_grad


def _canonical_lora_weights_for_grouped_mm(
    weight_A: torch.Tensor,
    weight_B: torch.Tensor,
    num_experts: int,
    rank_per_expert: int,
    dim_A: int,
    dim_B: int,
    wrapper = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    first_weight = weight_A.view(num_experts, rank_per_expert, dim_A).permute(0, 2, 1)
    if not _gguf_lora_a_view(wrapper, weight_A, rank_per_expert):
        first_weight = first_weight.contiguous()
    # One copy only: an extra saved tensor breaks non-reentrant checkpointing, whose recompute must match.
    second_weight = _ExpertMajorGroupedOperand.apply(
        weight_B, num_experts, rank_per_expert, _resolve_moe_lora_b_layout(None),
    )
    return first_weight, second_weight


def _reversed_lora_weights_for_grouped_mm(
    weight_A: torch.Tensor,
    weight_B: torch.Tensor,
    num_experts: int,
    rank_per_expert: int,
    dim_A: int,
    dim_B: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    first_weight = unflatten_moe_lora_b(weight_B, num_experts, rank_per_expert, dim_B)
    second_weight = weight_A.view(num_experts, rank_per_expert, dim_A).contiguous()
    return first_weight, second_weight


def _get_param_shape_from_module(module, parameter_name):
    if module is None or parameter_name is None or not hasattr(module, parameter_name):
        return None
    param = getattr(module, parameter_name)
    if hasattr(param, "get_param"):
        param = param.get_param()
    elif hasattr(param, "weight"):
        param = param.weight
    if is_packed_expert_param(param):
        return tuple(param._original_shape)
    return tuple(param.shape)


def _get_moe_lora_io_dims(wrapper, experts_module=None):
    base = None
    if wrapper is not None and hasattr(wrapper, "get_base_layer"):
        base = wrapper.get_base_layer()
    if experts_module is None:
        experts_module = base
    if experts_module is None:
        experts_module = getattr(wrapper, "base_layer", None)

    parameter_name = getattr(wrapper, "parameter_name", None)
    source = experts_module if experts_module is not None else base
    if source is None:
        return None, None
    _set_gpt_oss_grouped_mm_format_on_experts(source)

    shape = _get_param_shape_from_module(source, parameter_name)
    if shape is not None and len(shape) >= 3:
        grouped_mm_format = bool(getattr(source, "_unsloth_grouped_mm_format", False))
        if grouped_mm_format:
            return shape[-2], shape[-1]
        return shape[-1], shape[-2]

    hidden_dim = getattr(source, "hidden_dim", None)
    intermediate_dim = getattr(source, "intermediate_dim", None)
    if hidden_dim is None or intermediate_dim is None:
        return None, None
    if parameter_name == "gate_up_proj":
        return hidden_dim, 2 * intermediate_dim
    if parameter_name == "down_proj":
        return intermediate_dim, hidden_dim
    return None, None


def _is_one_expert_stack(wrapper, num_experts) -> bool:
    """3-D stack holding one expert: PEFT's num_experts alone reads it as 2-D LoRA."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if num_experts != 1:
        return False
    get_param = getattr(wrapper, "get_param", None)
    if get_param is None:
        return False
    try:
        param = get_param()
        shape = getattr(param, "ds_shape", None) or param.shape
    except Exception:
        return False
    return len(shape) == 3


def _lora_a_takes_the_input(wrapper, dim_A, dim_B, input_dim, output_dim):
    """True when lora_A is applied first, False when lora_B is, None when the widths match neither."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if input_dim is None or output_dim is None:
        return None
    canonical_match = dim_A == input_dim and dim_B == output_dim
    reversed_match = dim_A == output_dim and dim_B == input_dim
    if canonical_match and reversed_match:
        # Square stacks match both readings, and PEFT 0.19.0 / 0.19.1 changed which layouts it swaps.
        swapped = bool(getattr(wrapper, "_did_swap_in_out_features", False))
        base = wrapper.get_base_layer() if hasattr(wrapper, "get_base_layer") else None
        stored_in_out = (
            getattr(base, "is_transposed", None) is True
            or bool(getattr(base, "_unsloth_grouped_mm_format", False))
        )
        return swapped != stored_in_out
    return True if canonical_match else False if reversed_match else None


def extract_moe_lora_weights_for_grouped_mm(
    wrapper,
    weight_A: torch.Tensor,
    weight_B: torch.Tensor,
    scaling,
    num_experts: int,
    *,
    experts_module=None,
    input_dim=None,
    output_dim=None,
    model_name: str = "MoE",
    enable_logging: bool = None,
    logger_obj=None,
) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
    total_rank = weight_A.shape[0]
    rank_per_expert = total_rank // num_experts
    dim_A = weight_A.shape[1]
    dim_B = weight_B.shape[0]

    if num_experts <= 1 and not _is_one_expert_stack(wrapper, num_experts):
        return weight_A.T, weight_B.T, scaling, num_experts

    if input_dim is None or output_dim is None:
        inferred_input_dim, inferred_output_dim = _get_moe_lora_io_dims(
            wrapper, experts_module=experts_module,
        )
        if input_dim is None:
            input_dim = inferred_input_dim
        if output_dim is None:
            output_dim = inferred_output_dim

    order = _lora_a_takes_the_input(wrapper, dim_A, dim_B, input_dim, output_dim)
    if order is not None:
        args = (weight_A, weight_B, num_experts, rank_per_expert, dim_A, dim_B)
        if order:
            first_weight, second_weight = _canonical_lora_weights_for_grouped_mm(*args, wrapper = wrapper)
        else:
            first_weight, second_weight = _reversed_lora_weights_for_grouped_mm(*args)
        return first_weight, second_weight, scaling, num_experts

    if logger_obj is not None:
        if enable_logging is None:
            enable_logging = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"
        if enable_logging and (input_dim is not None or output_dim is not None):
            logger_obj.warning(
                f"Unsloth: {model_name} LoRA extractor could not match either layout "
                f"(weight_A={tuple(weight_A.shape)}, weight_B={tuple(weight_B.shape)}, "
                f"expected input_dim={input_dim}, output_dim={output_dim}, "
                f"num_experts={num_experts}). Falling back to canonical layout. "
                "If this is a new PEFT version, the LoRA delta may be wrong."
        )

    first_weight, second_weight = _canonical_lora_weights_for_grouped_mm(
        weight_A, weight_B, num_experts, rank_per_expert, dim_A, dim_B,
    )
    return first_weight, second_weight, scaling, num_experts


def _routed_lora_factors(weight_A, weight_B, num_experts, experts):
    """Factors of the listed experts in PEFT's packing: a LoRA of len(experts) experts, one per routed row."""
    # This Unsloth Zoo code section is licensed under AGPL3

    rank, rows = weight_A.shape[0] // num_experts, experts.shape[0]
    weight_A = weight_A.view(num_experts, rank, -1).index_select(0, experts).reshape(rows * rank, -1)
    # Whole output rows are copied: index_select on the last dimension is much slower on a CPU.
    if _resolve_moe_lora_b_layout(None) == LORA_B_LAYOUT_RANK_MAJOR:
        weight_B = weight_B.view(-1, rank, num_experts).permute(1, 2, 0)[:, experts]
    else:
        weight_B = weight_B.view(-1, num_experts, rank).permute(1, 2, 0)[experts]
    return weight_A, weight_B.reshape(rows * rank, -1).t()


class _GenerationLora:
    """Stash while no gradient is recorded: reads as _extract_lora_from_wrapper's tuple, built on first read."""

    def __init__(self, wrapper, adapter_name):
        self.wrapper, self.adapter_name, self.whole = wrapper, adapter_name, None

    def __getitem__(self, item):
        if self.whole is None:
            self.whole = _extract_lora_from_wrapper(self.wrapper, self.adapter_name)
        return self.whole[item]

    def __len__(self):
        return 4

    def factors(self, experts):
        """(first [M, in, r], second [M, r, out], scaling) of the M listed experts."""
        return _extract_lora_from_wrapper(self.wrapper, self.adapter_name, experts = experts)[:3]

    def in_place(self, width_in, width_out):
        """Strided views (first [E, in, r], second [E, r, out], scaling, E), or None when the widths do not match."""
        name, E = self.adapter_name, self.wrapper.num_experts
        A, B = self.wrapper.lora_A[name].weight, self.wrapper.lora_B[name].weight
        order = _lora_a_takes_the_input(self.wrapper, A.shape[1], B.shape[0], width_in, width_out)
        if order is None:
            return None
        rows = A.view(E, -1, A.shape[1])                                        # [E, r, width]
        if _resolve_moe_lora_b_layout(None) == LORA_B_LAYOUT_RANK_MAJOR:
            columns = B.view(B.shape[0], -1, E).permute(2, 1, 0)
        else:
            columns = B.view(B.shape[0], E, -1).permute(1, 2, 0)
        first, second = (rows, columns) if order else (columns, rows)
        return first.transpose(1, 2), second, self.wrapper.scaling[name], E

    def add_rows(self, base, inputs, experts, width = None):
        """base [M, out] plus the LoRA output for inputs [M, in], row m on expert experts[m], in the inputs' dtype.
        base None: the LoRA output alone, of the width given."""
        name, wrapper = self.adapter_name, self.wrapper
        A, B = wrapper.lora_A[name].weight, wrapper.lora_B[name].weight
        order = _lora_a_takes_the_input(wrapper, A.shape[1], B.shape[0], inputs.shape[1], width or base.shape[1])
        if _ROUTED_LORA_ADD is not None and order is not None:
            out = _ROUTED_LORA_ADD(
                base, inputs, experts, A, B, wrapper.num_experts, wrapper.scaling[name],
                _resolve_moe_lora_b_layout(None) == LORA_B_LAYOUT_RANK_MAJOR, order,
            )
            if out is not None:
                return out
        first, second, scaling = self.factors(experts)
        inner = torch.bmm(inputs.unsqueeze(1), first.to(inputs.dtype))
        delta = torch.bmm(inner, second.to(inputs.dtype)).squeeze(1)
        if base is None:
            return delta * scaling
        return (base.to(torch.promote_types(base.dtype, delta.dtype)) + delta * scaling).to(inputs.dtype)


@_assume_constant_result
def _in_graph_decode_step():
    """A traced region keeps the answer of its trace."""
    try:
        from unsloth_zoo.decode_graph_state import in_graph_decode_step
    except ImportError:
        return False
    return in_graph_decode_step()


def _lora_by_routed_rows(lora, rows, experts_module, name, checkpoint_call = None):
    """Never in a checkpoint's first pass: its replay adds the stacks, and both have to round alike."""
    # hasattr, not the class: the compile cache's copy of this file has its own.
    num_experts = experts_module.num_experts
    if checkpoint_call is not None or not hasattr(lora, "add_rows") or not isinstance(rows, int) or not 1 < rows < num_experts:
        return False
    if _in_graph_decode_step():
        return True
    param = getattr(experts_module, name)
    while hasattr(param, "base_layer"):
        param = param.base_layer
    return 3 * rows <= num_experts and is_packed_expert_param(param)


def _extract_lora_from_wrapper(
    wrapper, adapter_name: Optional[str] = None, experts_module=None, experts=None
) -> Optional[Tuple[torch.Tensor, torch.Tensor, float, int]]:
    """Returns (first, second, scaling, num_experts) or None; adapter_name None means the active adapters."""
    # This Unsloth Zoo code section is licensed under AGPL3

    try:
        if not hasattr(wrapper, "lora_A") or not hasattr(wrapper, "lora_B"):
            return None

        if hasattr(wrapper, "disable_adapters") and wrapper.disable_adapters:
            return None
        if hasattr(wrapper, "merged") and wrapper.merged:
            return None

        if not wrapper.lora_A:
            return None

        if adapter_name is None:
            active = _active_lora_adapter_names(wrapper)
            if active is None:
                adapter_name = "default" if "default" in wrapper.lora_A else next(iter(wrapper.lora_A.keys()))
            elif len(active) == 0:
                # An adapter that does not target this parameter contributes nothing (as in PEFT).
                return None
            elif len(active) == 1:
                adapter_name = active[0]
            else:
                terms = []
                for name in active:
                    term = _extract_lora_from_wrapper(wrapper, name, experts_module=experts_module, experts=experts)
                    if term is None:
                        return None
                    terms.append(term)
                return _combine_moe_lora_terms(terms)

        if adapter_name not in wrapper.lora_A:
            return None

        lora_A_module = wrapper.lora_A[adapter_name]
        lora_B_module = wrapper.lora_B[adapter_name]

        weight_A = lora_A_module.weight  # (E*R, dim1)
        weight_B = lora_B_module.weight  # (dim2, E*R)
        scaling = wrapper.scaling[adapter_name]
        num_experts = getattr(wrapper, "num_experts", 1)
        if experts is not None:
            weight_A, weight_B = _routed_lora_factors(weight_A, weight_B, num_experts, experts)
            num_experts = experts.shape[0]

        if experts_module is None:
            experts_module = wrapper.get_base_layer() if hasattr(wrapper, "get_base_layer") else None

        extractor_fn = getattr(experts_module, "_unsloth_lora_extractor_fn", None)

        if extractor_fn is not None:
            return extractor_fn(wrapper, weight_A, weight_B, scaling, num_experts)

        return extract_moe_lora_weights_for_grouped_mm(
            wrapper,
            weight_A,
            weight_B,
            scaling,
            num_experts,
            experts_module=experts_module,
            model_name="MoE",
        )
    except (MoELoRABLayoutError, MoELoRAMultiAdapterError):
        # Must not read as "no adapter here".
        raise
    except Exception:
        return None


class MoELoRAMultiAdapterError(NotImplementedError):
    """Several active adapters on one expert parameter cannot be summed."""


def _combine_moe_lora_terms(terms):
    """Sum active adapters by concatenating ranks with scaling folded into B; raise rather than drop one."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if len(terms) == 1:
        return terms[0]
    firsts, seconds = [], []
    for term in terms:
        first, second, scaling = term[0], term[1], term[2]
        if (
            not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor)
            or first.dim() != 3 or second.dim() != 3 or first.shape[2] != second.shape[1]
            or first.shape[:2] != terms[0][0].shape[:2] or second.shape[0] != terms[0][1].shape[0]
            or second.shape[2] != terms[0][1].shape[2]
        ):
            raise MoELoRAMultiAdapterError(
                "Unsloth: several active adapters on one MoE expert parameter need per-expert LoRA factors of matching "
                "shapes; activate one adapter at a time, or set UNSLOTH_MOE_LORA_MERGED=1."
            )
        firsts.append(first)
        seconds.append(second * scaling)
    result = [torch.cat(firsts, dim = 2), torch.cat(seconds, dim = 1), 1.0]
    result.extend(terms[0][3:])
    return tuple(result)


def _extract_lora_weights(
    param, adapter_name: Optional[str] = None, num_experts: int = None, experts_module=None
) -> Optional[Tuple[torch.Tensor, torch.Tensor, float]]:
    # This Unsloth Zoo code section is licensed under AGPL3

    if num_experts is not None and not hasattr(param, "num_experts"):
        param.num_experts = num_experts

    result = _extract_lora_from_wrapper(param, adapter_name, experts_module=experts_module)
    if result is None:
        return None
    return result[0], result[1], result[2]


_DEQUANTIZE_4BIT_IN_SLICES = None
_DEQUANTIZE_4BIT_IN_SLICES_MISSING = False  # resolved, and there is none


def _get_dequantize_4bit_in_slices():
    """Absolute import: unsloth_compiled_cache holds a copy of this file, where a relative import would raise."""
    global _DEQUANTIZE_4BIT_IN_SLICES, _DEQUANTIZE_4BIT_IN_SLICES_MISSING
    if _DEQUANTIZE_4BIT_IN_SLICES is None and not _DEQUANTIZE_4BIT_IN_SLICES_MISSING:
        try:
            from unsloth_zoo.temporary_patches.moe_utils_bnb4bit import (
                _dequantize_4bit_in_slices,
            )
            _DEQUANTIZE_4BIT_IN_SLICES = _dequantize_4bit_in_slices
        except ImportError:
            _DEQUANTIZE_4BIT_IN_SLICES_MISSING = True
    return _DEQUANTIZE_4BIT_IN_SLICES


_EXPERT_CACHE_MOD = None
try:
    # Absolute: this file is also copied into unsloth_compiled_cache and imported top-level.
    from unsloth_zoo.temporary_patches.moe_expert_cache import parse_expert_cache_mode as _parse_expert_cache_mode
except ImportError:
    _parse_expert_cache_mode = None


def _expert_cache_module(param = None):
    """None while compiling: the expert cache is for eager callers."""
    global _EXPERT_CACHE_MOD
    if torch.compiler.is_compiling():
        return None
    if getattr(param, "_unsloth_routed_rows_only", False):
        return None   # offloaded_experts.py: only the routed experts of its stack are current
    if not _expert_cache_env_on() and not (param is not None and _expert_cache_default_on(param)):
        return None
    if _EXPERT_CACHE_MOD is None:
        try:
            from unsloth_zoo.temporary_patches import moe_expert_cache
            _EXPERT_CACHE_MOD = moe_expert_cache
        except ImportError:
            _EXPERT_CACHE_MOD = False
    return _EXPERT_CACHE_MOD or None


def _expert_cache_default_on(param):
    if os.environ.get("UNSLOTH_MOE_EXPERT_CACHE") is not None:
        return False
    while hasattr(param, "base_layer"):
        param = param.base_layer
    if not getattr(param, "_unsloth_expert_cache_default", False):
        return False
    try:
        from unsloth_zoo.temporary_patches.moe_expert_cache import default_allowed
    except ImportError:
        return False
    return default_allowed(param.device)


def _expert_cache_env_on():
    if _parse_expert_cache_mode is None:
        return False
    return _parse_expert_cache_mode(os.environ.get("UNSLOTH_MOE_EXPERT_CACHE", "0")) is not None


def _expert_cache_get(cache, param, target_dtype, count = True):
    """The cached stack only if it is in the dtype this caller ends with, else None."""
    if cache is None:
        return None
    weight = cache.expert_cache_lookup(param, count = count)
    want = target_dtype or getattr(getattr(param, "quant_state", None), "dtype", None)
    if weight is not None and weight.dtype != want:
        return None
    return weight


def _dequantize_bnb4bit_full(param):
    weight = None
    try:
        from unsloth_zoo.temporary_patches.moe_triton_kernels import nf4_dequant_triton
    except ImportError:
        nf4_dequant_triton = None
    if nf4_dequant_triton is not None:
        weight = nf4_dequant_triton(
            param.data, param.quant_state, getattr(param, "_original_shape", None),
        )
    if weight is None:
        # Stacks of >= 2**31 elements abort in bitsandbytes dequantize (csrc/ops.cu:93), so slice.
        slicer = _get_dequantize_4bit_in_slices()
        weight = slicer(param) if slicer is not None else None
    if weight is None:
        weight = bnb.functional.dequantize_4bit(param.data, param.quant_state)
    original_shape = getattr(param, "_original_shape", None)
    if original_shape is not None and weight.shape != original_shape:
        weight = weight.reshape(original_shape)
    return weight


def _get_bnb4bit_base_weight(param, target_dtype = None):
    if getattr(param, "quant_state", None) is None:
        raise RuntimeError(
            "unsloth: _get_base_weight saw a Params4bit with quant_state=None. "
            "This usually means the model was used in forward before loading "
            "completed quantization (meta placeholder still in place), or the "
            "MoE quantizer patch did not fire for this expert. "
            f"data.shape={tuple(param.data.shape)}, device={param.device}."
        )
    cache = _expert_cache_module(param)
    weight = _expert_cache_get(cache, param, target_dtype)
    if weight is None:
        if cache is None:
            weight = _dequantize_bnb4bit_full(param)
        else:
            def decode():
                w = _dequantize_bnb4bit_full(param)
                # Cached after the cast: fp16 compute over a bf16 state would otherwise cast on every read.
                if target_dtype is not None and w.dtype != target_dtype:
                    w = w.to(target_dtype)
                return w
            # A cached stack may hold the memory this decode or cast needs: drop the cache once and retry.
            weight = cache.with_expert_cache_oom_retry(decode)
            cache.expert_cache_offer(param, weight)
    if target_dtype is not None:
        weight = weight.to(target_dtype)
    return weight


# UNSLOTH_MOE_EXPERT_CACHE_TRACED=1 lets traced callers use the cache; off by default: graph breaks are slow.
_get_bnb4bit_base_weight_eager = torch.compiler.disable(_get_bnb4bit_base_weight)


def _get_base_weight(param, target_dtype=None, token_counts=None, experts=None):
    """experts (a _SelectiveDequantPlan chunk) returns only those experts of a packed 4-bit stack."""
    # This Unsloth Zoo code section is licensed under AGPL3

    while hasattr(param, "base_layer"):
        param = param.base_layer

    if experts is not None:
        return _dequantize_bnb4bit_experts(param, experts, target_dtype)

    if is_packed_expert_param(param):
        return param.dequantize(dtype = target_dtype, token_counts = token_counts)

    if HAS_BNB and isinstance(param, Params4bit):
        if (
            torch.compiler.is_compiling()
            and os.environ.get("UNSLOTH_MOE_EXPERT_CACHE_TRACED", "0") == "1"
            and _expert_cache_env_on()
        ):
            return _get_bnb4bit_base_weight_eager(param, target_dtype)
        return _get_bnb4bit_base_weight(param, target_dtype)

    if hasattr(param, "get_param"):
        return param.get_param()

    if hasattr(param, "weight"):
        return param.weight

    return param


def _get_lora_wrapper_for_param(experts_module, param_name):
    """Fetching the wrapper counts as a stash read, since the caller applies that LoRA itself."""
    # This Unsloth Zoo code section is licensed under AGPL3

    wrapper = None
    if hasattr(experts_module, f"{param_name}_lora_wrapper"):
        wrapper = getattr(experts_module, f"{param_name}_lora_wrapper")
    else:
        if isinstance(inspect.getattr_static(type(experts_module), param_name, None), property):
            # Don't evaluate a property (packed MXFP4 decodes on read); its setter stores the wrapper.
            attr = experts_module.__dict__.get("_" + param_name, None)
        else:
            attr = getattr(experts_module, param_name, None)
        if attr is not None and hasattr(attr, "lora_A"):
            wrapper = attr

    if wrapper is not None:
        mark_moe_lora_stash_read(experts_module, param_name)
    return wrapper


def native_moe_grouped_mm(
    inputs: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """Works around PyTorch's grouped_mm backward stride bug."""
    return _grouped_mm_with_backward_fix(inputs, weight, offsets)


def _lora_rank_pad_needed(inputs, first_weight, second_weight = None) -> bool:
    """False when both LoRA GEMMs take Triton, which masks any K or N and has no 16-byte stride rule."""
    if inputs is None or first_weight.shape[-1] > _triton_grouped_mm_lora_max_rank(inputs.device.index):
        return True
    if os.environ.get("UNSLOTH_MOE_LORA_PAD_ALWAYS", "0") == "1":
        return True
    if not _triton_grouped_mm_wanted(inputs, first_weight):
        return True
    if second_weight is not None and second_weight.dim() == 3:
        # The second GEMM can fall in another row budget: it must take Triton too.
        E, K, N = second_weight.shape
        if not _triton_grouped_mm_rows_ok(inputs.device, inputs.shape[0], E, K, N):
            return True
    # A failed self-check falls back to torch._grouped_mm, which needs the pad.
    if torch.compiler.is_compiling():
        index = inputs.device.index
        if _triton_grouped_mm_max_rows(index, _triton_grouped_mm_kind(*first_weight.shape[1:], first_weight.shape[0], index)) > 0:
            return True
        if second_weight is not None and second_weight.dim() == 3 and \
                _triton_grouped_mm_max_rows(index, _triton_grouped_mm_kind(*second_weight.shape[1:], second_weight.shape[0], index)) > 0:
            return True
        return not _triton_grouped_self_check_passed(inputs.device.type, index)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    return not mg.triton_grouped_available(inputs.device)


@_assume_constant_result
def _triton_grouped_self_check_passed(device_type, device_index):
    """Runs the self-check at trace time so the rank pad never depends on whether it already ran."""
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    device = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    try:
        from torch._subclasses.fake_tensor import unset_fake_temporarily
    except ImportError:
        return bool(mg.triton_grouped_available(device))
    with unset_fake_temporarily():
        return bool(mg.triton_grouped_available(device))


def _pad_lora_rank_for_grouped_mm(first_weight, second_weight, inputs = None):
    """Zero-pads LoRA rank to a 16-byte multiple for torch._grouped_mm; min 8 even in fp32: autocast uses bf16."""
    align = max(8, 16 // first_weight.element_size())
    rank = first_weight.shape[-1]
    pad = (-rank) % align
    if pad == 0 or not _lora_rank_pad_needed(inputs, first_weight, second_weight):
        return first_weight, second_weight
    first_weight = F.pad(first_weight, (0, pad))
    second_weight = F.pad(second_weight, (0, 0, 0, pad))
    return first_weight, second_weight


def _apply_lora_grouped_mm(
    inputs: torch.Tensor,
    lora_B: torch.Tensor,
    lora_A: torch.Tensor,
    offsets: torch.Tensor,
    scaling: float,
    grouped_mm_func=native_moe_grouped_mm,
) -> torch.Tensor:
    """((X @ B) @ A) * scaling; inputs (total_tokens, in_dim), lora_B (E, in_dim, R), lora_A (E, R, out_dim)."""
    # This Unsloth Zoo code section is licensed under AGPL3

    lora_B, lora_A = _pad_lora_rank_for_grouped_mm(lora_B, lora_A, inputs)
    lora_intermediate = grouped_mm_func(inputs, lora_B.contiguous(), offsets)
    lora_delta = grouped_mm_func(lora_intermediate, lora_A.contiguous(), offsets)

    return lora_delta * scaling


def _separated_lora_delta(inputs, lora, offsets):
    """((inputs @ first) @ second) * scaling for rows sorted by expert."""
    first_weight, second_weight, scaling = lora
    first_weight = first_weight.to(inputs.dtype)
    # _GroupedMMTriton already reads both strides and writes dW in the parameter's layout.
    if not first_weight.is_contiguous() and not (
        first_weight.dtype == torch.bfloat16 and first_weight.shape[-1] in _LORA_A_VIEW_RANKS
        and _is_transposed_stack(first_weight) and _triton_grouped_mm_wanted(inputs, first_weight)
    ):
        first_weight = first_weight.contiguous()
    second_weight = second_weight.to(inputs.dtype).contiguous()
    first_weight, second_weight = _pad_lora_rank_for_grouped_mm(first_weight, second_weight, inputs)
    lora_out = _grouped_mm_with_backward_fix(inputs, first_weight, offsets).contiguous()
    try:
        # Pad the output dim to a multiple of 8 for grouped_mm.
        pad = -second_weight.shape[-1] % 8
        if pad:
            delta = _grouped_mm_with_backward_fix(lora_out, F.pad(second_weight, (0, pad)).contiguous(), offsets)[:, :-pad]
        else:
            delta = _grouped_mm_with_backward_fix(lora_out, second_weight, offsets)
    except RuntimeError:
        # Per-expert loop when grouped_mm fails (e.g. stride alignment).
        delta = torch.empty((lora_out.shape[0], second_weight.shape[-1]), dtype=lora_out.dtype, device=lora_out.device)
        prev_offset = 0
        for i, end in enumerate(offsets.cpu().tolist()):
            if prev_offset < end:
                delta[prev_offset:end] = torch.matmul(lora_out[prev_offset:end], second_weight[i])
            prev_offset = end
    return delta * scaling


def _should_use_separated_lora() -> bool:
    return os.environ.get("UNSLOTH_MOE_LORA_MERGED", "0") != "1"


# unsloth_compiled_cache copies of this file have their own empty dict: resolve via the package (#849).

_WEIGHT_PREPROCESSORS = {}


def _weight_preprocessor_registry():
    """The registry shared by every loaded copy of this module."""
    package_module = sys.modules.get("unsloth_zoo.temporary_patches.moe_utils")
    if package_module is None:
        return _WEIGHT_PREPROCESSORS  # package copy not loaded, so nothing registered
    return getattr(package_module, "_WEIGHT_PREPROCESSORS", _WEIGHT_PREPROCESSORS)


def register_weight_preprocessor(model_type: str, preprocessor_fn):
    """Registers preprocessor_fn(weight, proj_type, hidden_dim) -> weight for a model type."""
    _weight_preprocessor_registry()[model_type] = preprocessor_fn


def get_weight_preprocessor(model_type: str):
    return _weight_preprocessor_registry().get(model_type)


_LOGICAL_SHAPE_MAX_DEPTH = 16  # PEFT / quant wrapper chains are a few levels deep


def _logical_expert_shape(param):
    """Logical expert shape without dequantizing."""
    # This Unsloth Zoo code section is licensed under AGPL3

    # No id() here: on a traced parameter it guards on identity and recompiles once per layer.
    for _ in range(_LOGICAL_SHAPE_MAX_DEPTH):
        if param is None:
            break

        # Recorded logical shape avoids materializing a get_param provider.
        recorded = getattr(param, "_original_shape", None)
        if recorded is None:
            recorded = getattr(param, "shape_3d", None)
        if recorded is not None:
            return tuple(int(x) for x in recorded)

        get_param = getattr(param, "get_param", None)
        if callable(get_param):
            try:
                inner = get_param()
            except Exception:
                inner = None
            if inner is not None and inner is not param:
                param = inner
                continue

        base_layer = getattr(param, "base_layer", None)
        if base_layer is not None and base_layer is not param:
            param = base_layer
            continue

        weight = getattr(param, "weight", None)
        if weight is not None and weight is not param:
            param = weight
            continue

        break

    shape = getattr(param, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(x) for x in shape)
    except TypeError:
        return None


def _orientation_needs_transpose(shape, proj_type, hidden_dim):
    """None when the layout is ambiguous."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if shape is None or len(shape) < 3:
        return None
    d1, d2 = int(shape[1]), int(shape[2])
    if d1 == d2:
        return None
    if proj_type == "gate_up":
        # grouped_mm uses (E, hidden, 2I).
        return d1 != hidden_dim
    # grouped_mm down uses (E, I, hidden).
    return d2 != hidden_dim


_WARNED_AMBIGUOUS_LAYOUTS = set()


def _warn_ambiguous_layout_once(proj_type, shape, hidden_dim):
    # This Unsloth Zoo code section is licensed under AGPL3

    key = (proj_type, tuple(shape), hidden_dim)
    if key in _WARNED_AMBIGUOUS_LAYOUTS:
        return
    _WARNED_AMBIGUOUS_LAYOUTS.add(key)
    # Always warn because a wrong guess corrupts training (#849).
    print(
        f"Unsloth: MoE '{proj_type}' expert weight of shape {tuple(shape)} has equal matmul "
        f"dims (hidden_dim={hidden_dim}), so its layout is ambiguous, and no unambiguous "
        f"sibling projection was reachable to disambiguate it. Assuming the transformers "
        f"F.linear layout and transposing to grouped_mm layout. If these experts were "
        f"already in grouped_mm layout this transpose is WRONG and trains on transposed "
        f"weights (see unslothai/unsloth-zoo#849). Register an explicit preprocessor via "
        f"register_weight_preprocessor('<model_type>', ...) to remove the guess.",
        file=sys.stderr,
    )


def preprocess_weight(
    weight: torch.Tensor, proj_type: str, hidden_dim: int, model_type=None,
    experts_module=None,
):
    """Converts an expert weight to grouped_mm layout; registered preprocessors take precedence."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if model_type:
        registry = _weight_preprocessor_registry()
        if model_type in registry:
            return registry[model_type](weight, proj_type, hidden_dim)

    needs_transpose = _orientation_needs_transpose(tuple(weight.shape), proj_type, hidden_dim)
    if needs_transpose is not None:
        return weight.transpose(-2, -1) if needs_transpose else weight

    if getattr(experts_module, "_unsloth_grouped_mm_format", False):
        return weight
    is_transposed = getattr(experts_module, "is_transposed", None)
    if isinstance(is_transposed, bool):
        return weight if is_transposed else weight.transpose(-2, -1)

    # One sibling is always non-square and reveals the shared layout.
    if experts_module is not None:
        sibling_name = "down_proj" if proj_type == "gate_up" else "gate_up_proj"
        sibling_type = "down" if proj_type == "gate_up" else "gate_up"
        sibling = getattr(experts_module, sibling_name, None)
        if sibling is not None:
            sibling_transpose = _orientation_needs_transpose(
                _logical_expert_shape(sibling), sibling_type, hidden_dim,
            )
            if sibling_transpose is not None:
                return weight.transpose(-2, -1) if sibling_transpose else weight

    # Default to F.linear when no sibling is readable.
    _warn_ambiguous_layout_once(proj_type, weight.shape, hidden_dim)
    return weight.transpose(-2, -1)



def _normalize_model_type(value) -> str:
    if value is None:
        return ""
    return str(value).lower().replace("-", "_")


def _iter_model_configs(model):
    seen = set()
    queue = [model]
    while queue and len(seen) < 8:
        current = queue.pop(0)
        if current is None:
            continue
        current_id = id(current)
        if current_id in seen:
            continue
        seen.add(current_id)

        config = getattr(current, "config", None)
        if config is not None:
            yield config

        for attr in ("base_model", "model"):
            nested = getattr(current, attr, None)
            if nested is not None and nested is not current:
                queue.append(nested)


def _is_gpt_oss_model(model) -> bool:
    for config in _iter_model_configs(model):
        model_type = _normalize_model_type(getattr(config, "model_type", None))
        if model_type == "gpt_oss":
            return True

        for attr in ("_name_or_path", "name_or_path"):
            name = getattr(config, attr, None)
            if name is None:
                continue
            # Match only the final path component: a parent directory may contain gpt-oss.
            base = str(name).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            if "gpt_oss" in _normalize_model_type(base):
                return True

    return False


def _set_gpt_oss_grouped_mm_format_on_experts(module) -> bool:
    if module is None:
        return False
    if bool(getattr(module, "_unsloth_grouped_mm_format", False)):
        return False
    if getattr(module, "is_transposed", None) is True:
        module._unsloth_grouped_mm_format = True
        return True
    if module.__class__.__name__ != "GptOssExperts":
        return False
    # gpt-oss is (E, in, out) with gate_up's out twice down's in; same-named classes may use other layouts.
    gate_shape = _get_param_shape_from_module(module, "gate_up_proj")
    down_shape = _get_param_shape_from_module(module, "down_proj")
    if gate_shape is None or down_shape is None:
        return False
    if len(gate_shape) < 3 or len(down_shape) < 3:
        return False
    if gate_shape[0] != down_shape[0]:
        return False
    if gate_shape[-2] != down_shape[-1] or gate_shape[-1] != 2 * down_shape[-2]:
        return False
    module._unsloth_grouped_mm_format = True
    return True


def patch_gpt_oss_grouped_mm_format(model) -> int:
    """Flags live GPT-OSS experts so the shared LoRA extractor uses GPT-OSS ordering, not the Qwen fallback."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if model is None or not _is_gpt_oss_model(model):
        return 0

    modules = getattr(model, "modules", None)
    if not callable(modules):
        return 0

    updated = 0
    for module in modules():
        if _set_gpt_oss_grouped_mm_format_on_experts(module):
            updated += 1
    return updated


def _patch_peft_get_peft_model_for_moe():
    # This Unsloth Zoo code section is licensed under AGPL3

    global _original_peft_get_peft_model
    if _original_peft_get_peft_model is not None:
        return

    try:
        import peft
    except Exception:
        return

    original_get_peft_model = getattr(peft, "get_peft_model", None)
    if original_get_peft_model is None:
        return
    if getattr(original_get_peft_model, "_unsloth_moe_patched", False):
        return

    _original_peft_get_peft_model = original_get_peft_model

    @wraps(original_get_peft_model)
    def patched_get_peft_model(model, *args, **kwargs):
        peft_model = original_get_peft_model(model, *args, **kwargs)
        try:
            patch_gpt_oss_grouped_mm_format(model)
            if peft_model is not model:
                patch_gpt_oss_grouped_mm_format(peft_model)
        except Exception:
            pass
        return peft_model

    patched_get_peft_model._unsloth_moe_patched = True
    peft.get_peft_model = patched_get_peft_model

    for module_name in ("peft.mapping_func", "peft.mapping"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if getattr(module, "get_peft_model", None) is original_get_peft_model:
            module.get_peft_model = patched_get_peft_model


def _is_moe_experts_module(module) -> bool:
    # This Unsloth Zoo code section is licensed under AGPL3

    import torch.nn as nn

    # After PEFT's parametrize wrapping, gate_up_proj is a Tensor, not a Parameter.
    if hasattr(module, "gate_up_proj"):
        param = module.gate_up_proj
        # 4-bit params are packed into 2D tensors.
        if HAS_BNB and isinstance(param, Params4bit) and param.ndim == 2:
            return True
        if is_packed_expert_param(param):
            return True
        if isinstance(param, (nn.Parameter, torch.Tensor)) and param.ndim in (2, 3):
            return True

    if is_ungated_experts(module):
        return _moe_uses_new_packed_expert_weights(module)

    if hasattr(module, "w1") and hasattr(module, "w2"):
        w1 = module.w1
        if isinstance(w1, (nn.Parameter, torch.Tensor)) and w1.ndim in (2, 3):
            return True

    return False


# Aliases for compatibility with gpt_oss.py
_get_moe_lora_weights = _extract_lora_from_wrapper


# PEFT reads lora_A as (E, R, in) but lora_B as (out, R, E); a wrong lora_B packing never raises.

LORA_B_LAYOUT_GROUPED_BY_EXPERT = "grouped_by_expert"
LORA_B_LAYOUT_RANK_MAJOR = "rank_major"


def _process_lora_b_layout() -> str:
    """Falls back to grouped_by_expert when this build has no moe_lora_b_layout()."""
    resolver = globals().get("moe_lora_b_layout")
    if callable(resolver):
        return resolver()
    return LORA_B_LAYOUT_GROUPED_BY_EXPERT


def _legacy_lora_b_layout_requested() -> bool:
    """Reads the raw env: only an explicit provenance claim may redirect PEFT's get_delta_weight."""
    return os.environ.get("UNSLOTH_MOE_LORA_B_LAYOUT") == LORA_B_LAYOUT_GROUPED_BY_EXPERT

# up_proj only for experts without a gate; other expert parameters stay on PEFT's forward and packing.
_SEPARATED_MOE_LORA_PARAMETER_NAMES = ("gate_up_proj", "down_proj", "up_proj")


def _wrapper_uses_separated_moe_lora(wrapper, experts_module = None) -> bool:
    """Kept in one place so forward, delta and layout marker agree."""
    if not _should_use_separated_lora():
        return False
    if getattr(wrapper, "parameter_name", None) not in _SEPARATED_MOE_LORA_PARAMETER_NAMES:
        return False
    if experts_module is None:
        get_base_layer = getattr(wrapper, "get_base_layer", None)
        if get_base_layer is None:
            return False
        try:
            experts_module = get_base_layer()
        except Exception:
            return False
    return _is_moe_experts_module(experts_module)


def _wrapper_forward_applies_stash(wrapper, store_attr = None):
    """Measured verdict on whether the experts forward read the stash; None if unmeasured."""
    # This Unsloth Zoo code section is licensed under AGPL3

    parameter_name = getattr(wrapper, "parameter_name", None)
    if parameter_name is None:
        return None
    get_base_layer = getattr(wrapper, "get_base_layer", None)
    if get_base_layer is None:
        return None
    try:
        experts_module = get_base_layer()
    except Exception:
        return None
    if experts_module is None:
        return None
    try:
        return moe_lora_forward_applies_stash(experts_module, parameter_name, store_attr)
    except Exception:
        return None


def _wrapper_has_adapter(wrapper, adapter_name) -> bool:
    """adapter_name None asks if any adapter is held: delete_adapter empties lora_A but keeps the wrapper."""
    lora_A = getattr(wrapper, "lora_A", None)
    if lora_A is None:
        return False
    try:
        if adapter_name is None:
            return len(lora_A) != 0
        return adapter_name in lora_A
    except Exception:
        return False


def moe_lora_b_layout_for_wrapper(wrapper, adapter_name = None) -> str:
    num_experts = int(getattr(wrapper, "num_experts", 1) or 1)
    if num_experts <= 1 and not _is_one_expert_stack(wrapper, num_experts):
        return LORA_B_LAYOUT_RANK_MAJOR
    if not _wrapper_has_adapter(wrapper, adapter_name):
        return LORA_B_LAYOUT_RANK_MAJOR
    if _wrapper_uses_separated_moe_lora(wrapper):
        verdict = _wrapper_forward_applies_stash(wrapper)
        if verdict is None:
            # A compiled-only run never reaches the eager probe.
            verdict = _wrapper_forward_applies_stash(wrapper, _MOE_LORA_COMPILED_VERDICT_ATTR)
        if verdict is False:
            # Only a measured False overrides the structural test: unpatched families such as Olmoe are rank-major.
            return LORA_B_LAYOUT_RANK_MAJOR
        return _process_lora_b_layout()
    return LORA_B_LAYOUT_RANK_MAJOR


# An unread stash silently drops the expert LoRA, so the call is then redone via PEFT.

_MOE_LORA_STASH_READ_ATTR = "_unsloth_moe_lora_stash_read"
_MOE_LORA_STASH_VERDICT_ATTR = "_unsloth_moe_lora_forward_applies"
_MOE_LORA_COMPILED_VERDICT_ATTR = "_unsloth_moe_lora_forward_applies_compiled"


def moe_lora_stash_name(parameter_name: str) -> str:
    # This Unsloth Zoo code section is licensed under AGPL3

    return f"_unsloth_lora_{parameter_name}"


def _moe_module_dict(module, attr):
    """Read through __dict__ to skip nn.Module.__getattr__."""
    # This Unsloth Zoo code section is licensed under AGPL3

    try:
        store = module.__dict__.get(attr)
    except AttributeError:
        return None
    if store is None:
        store = {}
        try:
            setattr(module, attr, store)
        except Exception:
            return None
    return store


def mark_moe_lora_stash_read(experts_module, parameter_name: str) -> None:
    """Records that this experts forward applies parameter_name's LoRA itself."""
    # This Unsloth Zoo code section is licensed under AGPL3

    store = _moe_module_dict(experts_module, _MOE_LORA_STASH_READ_ATTR)
    if store is not None:
        store[parameter_name] = True


def take_moe_lora_stash(experts_module, parameter_name: str):
    """Always records the read, even for None: the attempt proves the forward knows about the stash."""
    # This Unsloth Zoo code section is licensed under AGPL3

    mark_moe_lora_stash_read(experts_module, parameter_name)
    return getattr(experts_module, moe_lora_stash_name(parameter_name), None)


def _resolve_experts_forward(experts_module):
    # This Unsloth Zoo code section is licensed under AGPL3

    # Not getattr().__func__: Dynamo yields the bound method, so a traced verdict never matches.
    try:
        forward = experts_module.__dict__.get("forward")
    except AttributeError:
        forward = None
    if forward is None:
        forward = getattr(type(experts_module), "forward", None)
    return getattr(forward, "__func__", forward)


def moe_lora_forward_applies_stash(experts_module, parameter_name: str, store_attr = None):
    """None until measured for the installed forward; re-patching the forward invalidates the verdict."""
    # This Unsloth Zoo code section is licensed under AGPL3

    try:
        cache = experts_module.__dict__.get(store_attr or _MOE_LORA_STASH_VERDICT_ATTR)
    except AttributeError:
        return None
    if not cache:
        return None
    entry = cache.get(parameter_name)
    if entry is None:
        return None
    forward, verdict = entry
    if forward is not _resolve_experts_forward(experts_module):
        return None
    return verdict


def _record_moe_lora_forward_verdict(
    experts_module, parameter_name: str, verdict, store_attr = None,
) -> None:
    # This Unsloth Zoo code section is licensed under AGPL3

    store = _moe_module_dict(experts_module, store_attr or _MOE_LORA_STASH_VERDICT_ATTR)
    if store is not None:
        store[parameter_name] = (_resolve_experts_forward(experts_module), bool(verdict))


def prepare_moe_lora_records(model) -> int:
    """Call before compiling the layers: a record first created inside a traced call costs a second graph."""
    # This Unsloth Zoo code section is licensed under AGPL3

    prepared = 0
    for wrapper in model.modules():
        parameter_name = getattr(wrapper, "parameter_name", None)
        if not isinstance(parameter_name, str) or not _wrapper_uses_separated_moe_lora(wrapper):
            continue
        experts_module = wrapper.get_base_layer()
        read = _moe_module_dict(experts_module, _MOE_LORA_STASH_READ_ATTR)
        if read is None:
            continue
        read.setdefault(parameter_name, False)
        if moe_lora_forward_applies_stash(experts_module, parameter_name, _MOE_LORA_COMPILED_VERDICT_ATTR) is None:
            verdict = moe_lora_forward_applies_stash(experts_module, parameter_name)
            if verdict is None:
                verdict = _static_moe_lora_stash_verdict(experts_module)
            if verdict is not None:
                _record_moe_lora_forward_verdict(
                    experts_module, parameter_name, verdict, _MOE_LORA_COMPILED_VERDICT_ATTR,
                )
        prepared += 1
    return prepared


def _static_moe_lora_stash_verdict(experts_module):
    """Whether the experts forward can reach the stash, read from its code; None without a code object."""
    # This Unsloth Zoo code section is licensed under AGPL3

    verdict = _forward_statically_reads_stash(experts_module)
    if not verdict and _interface_route_reads_stash(experts_module):
        return True
    return verdict


def _reset_moe_lora_stash_read(experts_module, parameter_name: str) -> None:
    # This Unsloth Zoo code section is licensed under AGPL3

    store = _moe_module_dict(experts_module, _MOE_LORA_STASH_READ_ATTR)
    if store is not None:
        store[parameter_name] = False


def _moe_lora_stash_was_read(experts_module, parameter_name: str) -> bool:
    # This Unsloth Zoo code section is licensed under AGPL3

    try:
        store = experts_module.__dict__.get(_MOE_LORA_STASH_READ_ATTR)
    except AttributeError:
        return False
    return bool(store and store.get(parameter_name))


_MOE_LORA_STASH_UNREAD_LOGGED = set()


def _log_moe_lora_stash_unread_once(experts_module, parameter_name: str) -> None:
    # This Unsloth Zoo code section is licensed under AGPL3

    # Not while tracing: a guard on the set's contents recompiled the caller once it was logged.
    if torch.compiler.is_compiling():
        return
    key = (type(experts_module).__name__, parameter_name)
    if key in _MOE_LORA_STASH_UNREAD_LOGGED:
        return
    _MOE_LORA_STASH_UNREAD_LOGGED.add(key)
    _log_info(
        f"Unsloth: {key[0]}.forward does not apply Unsloth's separated expert LoRA for "
        f"{parameter_name}, so the {parameter_name} adapter is applied through PEFT's "
        "parameter path instead."
    )


_STASH_READ_MARKERS = frozenset(("take_moe_lora_stash", "moe_lora_stash_name"))

# Installed forwards delegate at most twice; the bound stops a walk of the whole module tree.
_STASH_SCAN_MAX_DEPTH = 4


# Resolved at import, absolute: the traced wrapper cannot import, and the compiled-cache copy has no package.
try:
    from unsloth_zoo.temporary_patches.moe_experts_interface import (
        interface_route_reads_stash as _interface_route_reads_stash_impl,
    )
except Exception:
    _interface_route_reads_stash_impl = None


def _interface_route_reads_stash(experts_module) -> bool:
    """transformers' experts dispatch hides Unsloth's forward from the bytecode scan; ask the interface."""
    if _interface_route_reads_stash_impl is None:
        return False
    try:
        return bool(_interface_route_reads_stash_impl(experts_module))
    except Exception:
        return False


def _forward_statically_reads_stash(experts_module):
    """True is certain; False means only that no route to the stash was found; None means no code object."""
    # This Unsloth Zoo code section is licensed under AGPL3

    # Not getattr(module, "forward").__func__: torch 2.14 Dynamo then raises AttributeError('__globals__').
    try:
        forward = experts_module.__dict__.get("forward")
    except AttributeError:
        forward = None
    if forward is None:
        forward = getattr(type(experts_module), "forward", None)
    forward = getattr(forward, "__func__", forward)
    if getattr(forward, "__code__", None) is None:
        return None
    return _code_reaches_stash(forward)


# Dynamo runs this eagerly and bakes in the bool: tracing graph-breaks on torch 2.11, may raise in fullgraph.
@_assume_constant_result
def _code_reaches_stash(forward):
    # This Unsloth Zoo code section is licensed under AGPL3
    code = forward.__code__
    # Match code by `is`: id() is untraceable on some torch versions, equality merges same-source functions.
    seen_code = []
    pending = [(code, getattr(forward, "__globals__", {}), 0)]

    def _visited_at_or_above(target, depth):
        for seen, seen_depth in seen_code:
            if seen is target:
                return seen_depth <= depth
        return False

    while pending:
        current, namespace, depth = pending.pop()
        if _visited_at_or_above(current, depth):
            continue
        seen_code.append((current, depth))
        names = set(getattr(current, "co_names", ()))
        if names & _STASH_READ_MARKERS:
            return True
        for constant in getattr(current, "co_consts", ()):
            if hasattr(constant, "co_names"):
                pending.append((constant, namespace, depth))
        if depth >= _STASH_SCAN_MAX_DEPTH:
            continue
        for name in names:
            called = namespace.get(name)
            called = getattr(called, "__func__", called)
            called_code = getattr(called, "__code__", None)
            if called_code is None:
                continue
            if _visited_at_or_above(called_code, depth + 1):
                continue
            pending.append((called_code, getattr(called, "__globals__", namespace), depth + 1))
    return False


@contextlib.contextmanager
def _preserved_rng_for_probe(x):
    """Probe draws must not advance the RNG: non-reentrant checkpointing would replay different dropout masks."""
    if torch.compiler.is_compiling():
        yield
        return
    device = x.device if isinstance(x, torch.Tensor) else None
    fork = None
    try:
        if device is None or device.type in ("cpu", "meta"):
            # The CPU generator is always forked; devices = None would initialise every visible accelerator.
            fork = torch.random.fork_rng(devices = [], device_type = "cpu")
        else:
            fork = torch.random.fork_rng(devices = [device], device_type = device.type)
        fork.__enter__()
    except Exception:
        fork = None
    try:
        yield
    finally:
        if fork is not None:
            try:
                fork.__exit__(None, None, None)
            except Exception:
                pass


@contextlib.contextmanager
def _parametrize_cache_untouched():
    """Drop weights the no_grad probe cached: reusing them gives the outer adapter None grads."""
    try:
        from torch.nn.utils import parametrize
        cache = parametrize._cache
        before = set(cache.keys())
    except Exception:
        yield
        return
    try:
        yield
    finally:
        for key in [key for key in cache.keys() if key not in before]:
            cache.pop(key, None)


def _mark_inner_expert_wrappers(wrapper):
    """Inner wrappers see only part of the adapter chain, so they must never take the routed gpt-oss decode path."""
    inner = getattr(wrapper, "base_layer", None)
    while inner is not None and hasattr(inner, "base_layer"):
        if not inner.__dict__.get("_unsloth_inner_expert_wrapper", False):
            inner._unsloth_inner_expert_wrapper = True
        inner = inner.base_layer


# Disabled, not just guarded: fullgraph=False compiles this frame alone, so no verdict was ever cached.
@torch.compiler.disable
def _measure_moe_lora_stash_read(wrapper, experts_module, parameter_name, x, args, kwargs) -> bool:
    """One throwaway no_grad forward, so the counted call matches its checkpoint replay; None if it raised."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if torch.compiler.is_compiling():
        # Never probe inside a captured graph: Dynamo would trace the throwaway forward too.
        return None
    lora_data = _extract_lora_from_wrapper(wrapper)
    lora_attr = moe_lora_stash_name(parameter_name)
    if lora_data is not None:
        setattr(experts_module, lora_attr, lora_data)
    _reset_moe_lora_stash_read(experts_module, parameter_name)
    # Under no_grad an unmarked inner wrapper may take the routed decode path and falsely read as stash unread.
    _mark_inner_expert_wrappers(wrapper)
    # A throwaway forward must not leave its routing for a gradient checkpoint replay.
    try:
        from unsloth_zoo.gradient_checkpointing import suspended_checkpoint_routing
    except ImportError:
        suspended_checkpoint_routing = contextlib.nullcontext
    try:
        with _preserved_rng_for_probe(x), _parametrize_cache_untouched(), suspended_checkpoint_routing():
            with torch.no_grad():
                wrapper.base_layer(x, *args, **kwargs)
    except Exception:
        # A failed probe is not evidence either way, so cache no verdict.
        return None
    finally:
        if hasattr(experts_module, lora_attr):
            delattr(experts_module, lora_attr)
    was_read = _moe_lora_stash_was_read(experts_module, parameter_name)
    _record_moe_lora_forward_verdict(experts_module, parameter_name, was_read)
    compiled = moe_lora_forward_applies_stash(experts_module, parameter_name, _MOE_LORA_COMPILED_VERDICT_ATTR)
    if compiled is not None and compiled != was_read:
        # Measured beats read from the code: the changed record makes the compiled layers trace again.
        _record_moe_lora_forward_verdict(
            experts_module, parameter_name, was_read, _MOE_LORA_COMPILED_VERDICT_ATTR,
        )
    return was_read


def _moe_lora_folded_weight(self, param, active):
    """W plus active deltas; one adapter uses factored baddbmm, no dense delta. Autocast is off to keep W's dtype."""
    # This Unsloth Zoo code section is licensed under AGPL3

    factors = getattr(self, "get_delta_factors", None)
    if factors is not None and len(active) == 1 and getattr(self, "num_experts", 1) > 1:
        try:
            lhs, rhs, scaling = factors(active[0])
            with torch.autocast(device_type = param.device.type, enabled = False):
                return torch.baddbmm(param, lhs, rhs, alpha = scaling)
        except Exception:
            pass
    delta = None
    try:
        for name in active:
            contribution = self.get_delta_weight(name)
            delta = contribution if delta is None else delta + contribution
    except Exception:
        return None
    return None if delta is None else param + delta


def _fold_moe_lora_without_parametrization(
    self, immediate_base_layer, experts_module, parameter_name, x, args, kwargs
):
    """Swaps W + delta into _parameters: Dynamo rejects PEFT's parametrization, and __dict__ fails on torch 2.10."""
    # This Unsloth Zoo code section is licensed under AGPL3

    try:
        active = [name for name in self.active_adapters if name in self.lora_A]
    except Exception:
        return None
    if not active:
        return None

    parameters = getattr(experts_module, "_parameters", None)
    if not isinstance(parameters, dict) or parameter_name not in parameters:
        return None
    if parameter_name in experts_module.__dict__:
        # A shadowed parameter hides the _parameters swap from the forward, so refuse.
        return None
    original = parameters[parameter_name]
    folded = _moe_lora_folded_weight(self, original, active)
    if folded is None:
        return None

    parameters[parameter_name] = folded
    try:
        return immediate_base_layer(x, *args, **kwargs)
    finally:
        parameters[parameter_name] = original


# Track PEFT's UPCAST_DTYPES so float8 dtypes it adds are covered; older PEFT falls back to these names.
def _resolve_float8_storage_dtypes():
    names = None
    try:
        from peft.utils import UPCAST_DTYPES as names
    except Exception:
        names = (
            "float8_e4m3fn", "float8_e4m3fnuz",
            "float8_e5m2",   "float8_e5m2fnuz",
            "float8_e8m0fnu",
        )
    resolved = []
    for name in names:
        dtype = getattr(torch, name, None)
        # Older torch does not define every float8 variant.
        if isinstance(dtype, torch.dtype):
            resolved.append(dtype)
    return tuple(resolved)


_FLOAT8_STORAGE_DTYPES = _resolve_float8_storage_dtypes()


def _can_fold_moe_lora_through_peft(experts_module, parameter_name: str) -> bool:
    """PEFT's param + delta is only defined for plain float tensors, so quantized or packed weights are refused."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if _original_param_wrapper_forward is None:
        return False
    param = getattr(experts_module, parameter_name, None)
    if not isinstance(param, torch.Tensor):
        return False
    if not param.dtype.is_floating_point:
        return False
    # `is_floating_point` is True for every float8 storage dtype, and PEFT's own
    # `get_delta_weight` special-cases them precisely because the add is not defined there:
    # `param + delta` raises "Promotion for Float8 Types is not supported" for all five, and
    # naming only the two CUDA ones let the fnuz pair that ROCm uses through.
    if param.dtype in _FLOAT8_STORAGE_DTYPES:
        return False
    # bitsandbytes 4-bit weights are marked by `quant_state`; dtype and shape do not reveal them.
    if getattr(param, "quant_state", None) is not None:
        return False
    if HAS_BNB and Params4bit is not None and isinstance(param, Params4bit):
        return False
    if is_packed_expert_param(param):
        return False
    return True


_original_param_wrapper_forward = None



def _gpt_oss_routed_wrapper_forward(wrapper, experts_module, x, args, kwargs):
    """gpt-oss eval decode computing only routed experts with every adapter applied; None if not eligible."""
    if torch.is_grad_enabled() or type(experts_module).__name__ != "GptOssExperts":
        return None
    if "adapter_names" in kwargs:  # mixed-adapter batch: PEFT's own forward handles or rejects it
        return None
    if getattr(wrapper, "_unsloth_inner_expert_wrapper", False):
        return None
    inner = wrapper.base_layer
    while hasattr(inner, "base_layer"):
        # An inner wrapper sees only part of the adapter chain, so it must never route.
        inner._unsloth_inner_expert_wrapper = True
        inner = inner.base_layer
    router_indices = kwargs.get("router_indices", args[0] if len(args) > 0 else None)
    routing_weights = kwargs.get("routing_weights", args[1] if len(args) > 1 else None)
    if router_indices is None or routing_weights is None:
        return None
    from unsloth_zoo.temporary_patches.gpt_oss_routed import ROUTED_MAX_SLOTS, routed_bf16_eligible, routed_bf16_forward
    if router_indices.numel() > ROUTED_MAX_SLOTS or not routed_bf16_eligible(wrapper, x):
        return None
    return routed_bf16_forward(wrapper, x, router_indices, routing_weights)

def _patched_param_wrapper_forward(
    self, x: torch.Tensor, *args, **kwargs
) -> torch.Tensor:
    """MoE experts bypass PEFT's _activate_lora and stash LoRA data by parameter_name for the experts forward."""
    # This Unsloth Zoo code section is licensed under AGPL3

    # Not get_base_layer(): it recurses to the deepest layer and would skip the inner wrappers in the chain.
    immediate_base_layer = self.base_layer

    experts_module = self.get_base_layer()

    param_name = getattr(self, "parameter_name", None)

    routed = _gpt_oss_routed_wrapper_forward(self, experts_module, x, args, kwargs)
    if routed is not None:
        return routed

    if _wrapper_uses_separated_moe_lora(self, experts_module):
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            return immediate_base_layer(x, *args, **kwargs)

        if self.merged:
            return immediate_base_layer(x, *args, **kwargs)

        active = _active_lora_adapter_names(self)
        if active is not None and len(active) == 0:
            return immediate_base_layer(x, *args, **kwargs)

        if not hasattr(self, "num_experts"):
            if hasattr(experts_module, "num_experts"):
                self.num_experts = experts_module.num_experts
            elif hasattr(experts_module, param_name):
                p = getattr(experts_module, param_name)
                if hasattr(p, "shape") and len(p.shape) >= 1:
                    self.num_experts = p.shape[0]

        # A forward that ignores the stash never sees this LoRA, so PEFT must fold it into the weight.
        compiling = torch.compiler.is_compiling()
        # The measured record first appears at an eager call: reading it here would trace every layer again.
        applies_stash = (
            moe_lora_forward_applies_stash(experts_module, param_name, _MOE_LORA_COMPILED_VERDICT_ATTR)
            if compiling else None
        )
        if applies_stash is None:
            applies_stash = moe_lora_forward_applies_stash(experts_module, param_name)
        if applies_stash is None and compiling:
            # The probe cannot run in a captured graph, so read the bytecode: a wrong guess drops the LoRA or fails to trace.
            applies_stash = _static_moe_lora_stash_verdict(experts_module)
            if applies_stash is not None:
                _record_moe_lora_forward_verdict(
                    experts_module, param_name, applies_stash, _MOE_LORA_COMPILED_VERDICT_ATTR,
                )
            if applies_stash is False:
                _log_moe_lora_stash_unread_once(experts_module, param_name)
        elif applies_stash is None:
            applies_stash = _measure_moe_lora_stash_read(
                self, experts_module, param_name, x, args, kwargs
            )
            if applies_stash is False:
                _log_moe_lora_stash_unread_once(experts_module, param_name)
        if applies_stash is False and _can_fold_moe_lora_through_peft(experts_module, param_name):
            if torch.compiler.is_compiling():
                # PEFT's parametrization `set_` mutates a graph input, which Dynamo refuses, so fold the delta ourselves.
                folded = _fold_moe_lora_without_parametrization(
                    self, immediate_base_layer, experts_module, param_name, x, args, kwargs
                )
                if folded is not None:
                    return folded
            else:
                return _original_param_wrapper_forward(self, x, *args, **kwargs)

        # Stash on the experts module, not on base_layer, which may be another wrapper.
        adapter_name = active[0] if active is not None and len(active) == 1 else None
        if torch.is_grad_enabled() or not _reads_generation_lora(self, adapter_name) \
                or not _generation_lora_pays(experts_module, param_name, x, args, kwargs):
            lora_data = _extract_lora_from_wrapper(self, adapter_name)
        else:
            lora_data = _GenerationLora(self, adapter_name)

        if lora_data is not None and param_name:
            lora_attr = moe_lora_stash_name(param_name)
            setattr(experts_module, lora_attr, lora_data)

        try:
            result = immediate_base_layer(x, *args, **kwargs)
        finally:
            if param_name:
                lora_attr = moe_lora_stash_name(param_name)
                if hasattr(experts_module, lora_attr):
                    delattr(experts_module, lora_attr)

        return result

    # Unclaimed stacks (NemotronH up_proj / down_proj): PEFT's parametrization graph-breaks under compile.
    if (
        torch.compiler.is_compiling()
        and param_name
        and not self.disable_adapters
        and not self.merged
        and getattr(getattr(experts_module, param_name, None), "ndim", 0) == 3
        and _can_fold_moe_lora_through_peft(experts_module, param_name)
    ):
        folded = _fold_moe_lora_without_parametrization(
            self, immediate_base_layer, experts_module, param_name, x, args, kwargs
        )
        if folded is not None:
            return folded

    return _original_param_wrapper_forward(self, x, *args, **kwargs)


def _reads_generation_lora(wrapper, adapter_name):
    """Whether this wrapper holds per-expert factors for the adapter, so extraction cannot come back empty."""
    # This Unsloth Zoo code section is licensed under AGPL3

    lora_A = getattr(wrapper, "lora_A", None)
    if adapter_name is None or lora_A is None or adapter_name not in lora_A:
        return False
    num_experts = getattr(wrapper, "num_experts", 1)
    A, B = lora_A[adapter_name].weight, wrapper.lora_B[adapter_name].weight
    return num_experts > 1 and A.dim() == B.dim() == 2 and A.shape[0] == B.shape[1] and A.shape[0] % num_experts == 0 \
        and A.shape[0] > 0


def _generation_lora_pays(experts_module, name, x, args, kwargs):
    """Whether a forward will read less than the whole stacks; if not, building them here lets compile fuse copies."""
    # This Unsloth Zoo code section is licensed under AGPL3
    if x.device.type == "cpu":
        return True
    index = args[0] if args else kwargs.get("top_k_index", None)
    param = getattr(experts_module, name, None)
    while hasattr(param, "base_layer"):
        param = param.base_layer
    if not isinstance(index, torch.Tensor) or not isinstance(param, torch.Tensor):
        return False
    rows, num_experts = index.numel(), getattr(experts_module, "num_experts", 0)
    if not isinstance(rows, int) or rows <= 1:
        return False
    if rows > num_experts:
        from unsloth_zoo.temporary_patches.moe_routed import _native_takes_more
        return getattr(param, "quant_state", None) is not None \
            and _native_takes_more(getattr(experts_module, "_unsloth_routed_moe", None), rows, x)
    if rows < num_experts and _in_graph_decode_step():
        return True
    if is_packed_expert_param(param):
        return 3 * rows <= num_experts
    from unsloth_zoo.temporary_patches.moe_routed import bf16_routes, nf4_routes
    if getattr(param, "quant_state", None) is not None:
        return nf4_routes(num_experts, rows)
    return bf16_routes(False, index.shape[0], rows)


_original_param_wrapper_get_delta_weight = None


def _grouped_by_expert_delta_weight(wrapper, adapter_name):
    """PEFT's get_delta_weight with lora_B read as (out, num_experts, rank), not PEFT's (out, rank, num_experts)."""
    weight_A = wrapper.lora_A[adapter_name].weight
    weight_B = wrapper.lora_B[adapter_name].weight
    num_experts = int(wrapper.num_experts)

    # experts x rank x in_features, as in PEFT
    weight_A = weight_A.reshape(num_experts, -1, weight_A.shape[-1])
    # out_features x experts x rank, which differs from PEFT
    weight_B = weight_B.reshape(weight_B.shape[0], num_experts, -1)

    scaling = wrapper.scaling[adapter_name]
    if not getattr(wrapper, "_did_swap_in_out_features", False):
        return torch.einsum("o e r, e r i -> e i o", weight_B, weight_A) * scaling
    # for some MoE layers, the order is (experts, out_features, in_features)
    return torch.einsum("o e r, e r i -> e o i", weight_B, weight_A) * scaling


def _cast_delta_weight_like_param(delta_weight, param):
    """Match the parameter's dtype unless it is a low-precision one PEFT deliberately computes higher (float8)."""
    try:
        from peft.tuners.lora.layer import ALLOWED_COMPUTE_DTYPES
        allowed = param.dtype in ALLOWED_COMPUTE_DTYPES
    except Exception:
        # PEFT 0.18 has no ALLOWED_COMPUTE_DTYPES and casts unconditionally.
        allowed = param.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    if allowed:
        return delta_weight.to(param.device, param.dtype)
    return delta_weight.to(param.device)


def _patched_param_wrapper_get_delta_weight(self, adapter_name, *args, **kwargs):
    """With UNSLOTH_MOE_LORA_B_LAYOUT=grouped_by_expert, merge lora_B as the forward reads it (unsloth#6930)."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if not _legacy_lora_b_layout_requested():
        return _original_param_wrapper_get_delta_weight(self, adapter_name, *args, **kwargs)
    if moe_lora_b_layout_for_wrapper(self, adapter_name) != LORA_B_LAYOUT_GROUPED_BY_EXPERT:
        return _original_param_wrapper_get_delta_weight(self, adapter_name, *args, **kwargs)

    delta_weight = _grouped_by_expert_delta_weight(self, adapter_name)
    return _cast_delta_weight_like_param(delta_weight, self.get_param())


def _moe_utils_logger():
    """Lazy absolute import: this file also runs as a top level module from unsloth_compiled_cache."""
    try:
        from unsloth_zoo.temporary_patches.common import logger
        return logger
    except Exception:
        return None


# Converters branch on the flat lora_B_layout key; the nested key holds the per-parameter detail.
FUSED_EXPERT_LORA_LAYOUT_KEY = "lora_B_layout"
FUSED_EXPERT_LORA_DETAIL_KEY = "unsloth_fused_expert_lora"


def _default_adapter_name(peft_model) -> str:
    """Active adapter, else PEFT's default; some PEFT versions raise on active_adapter(s) of a partly built model."""
    # delete_adapter leaves active_adapter a list, and active_adapters is always one.
    for attribute in ("active_adapter", "active_adapters"):
        try:
            active = getattr(peft_model, attribute, None)
        except Exception:
            continue
        if isinstance(active, str) and active:
            return active
        if isinstance(active, (list, tuple)) and len(active) != 0:
            if isinstance(active[0], str) and active[0]:
                return active[0]
    return "default"


def fused_expert_lora_layout(peft_model, adapter_name = None) -> Optional[dict]:
    """Packing of one adapter's fused expert LoRA keyed by PEFT parameter name, or None if it has none."""
    if adapter_name is None:
        adapter_name = _default_adapter_name(peft_model)

    parameters = {}
    try:
        modules = list(peft_model.modules())
    except Exception:
        return None

    for module in modules:
        parameter_name = getattr(module, "parameter_name", None)
        if not parameter_name or not hasattr(module, "lora_A"):
            continue
        if not _wrapper_has_adapter(module, adapter_name):
            continue
        num_experts = int(getattr(module, "num_experts", 1) or 1)
        if num_experts <= 1 and not _is_one_expert_stack(module, num_experts):
            continue
        layout = moe_lora_b_layout_for_wrapper(module, adapter_name)
        entry = parameters.get(parameter_name)
        if entry is None:
            parameters[parameter_name] = {
                "lora_B_layout": layout,
                "num_experts": num_experts,
            }
        elif entry["lora_B_layout"] != layout:
            entry["lora_B_layout"] = "mixed"

    if not parameters:
        return None

    detail = {
        "lora_A_layout": LORA_B_LAYOUT_GROUPED_BY_EXPERT,
        "parameters": parameters,
    }
    layouts = {entry["lora_B_layout"] for entry in parameters.values()}
    # A mixed layout stays nested: a converter testing for grouped_by_expert would read it as rank_major.
    if len(layouts) == 1:
        layout = layouts.pop()
        if layout in (LORA_B_LAYOUT_GROUPED_BY_EXPERT, LORA_B_LAYOUT_RANK_MAJOR):
            detail["lora_B_layout"] = layout
    return detail


def _fused_expert_lora_adapter_config_paths(peft_model, save_directory, selected_adapters):
    """PEFT saves the default adapter in the root and every other adapter in its own subdirectory."""
    if selected_adapters is None:
        try:
            selected_adapters = list(peft_model.peft_config.keys())
        except Exception:
            selected_adapters = ["default"]
    paths = []
    for adapter_name in selected_adapters:
        directory = save_directory
        if adapter_name != "default":
            directory = os.path.join(save_directory, adapter_name)
        path = os.path.join(directory, "adapter_config.json")
        if os.path.isfile(path):
            paths.append((adapter_name, path))
    return paths


def write_fused_expert_lora_layout(peft_model, save_directory, selected_adapters = None):
    """Records lora_B packing per adapter in PEFT's saved adapter_config.json; returns the files updated."""
    written = []
    for adapter_name, path in _fused_expert_lora_adapter_config_paths(
        peft_model, save_directory, selected_adapters,
    ):
        detail = fused_expert_lora_layout(peft_model, adapter_name)
        if detail is None:
            continue
        with open(path, "r", encoding = "utf-8") as f:
            config = json.load(f)
        if not isinstance(config, dict):
            continue
        config[FUSED_EXPERT_LORA_DETAIL_KEY] = detail
        if "lora_B_layout" in detail:
            config[FUSED_EXPERT_LORA_LAYOUT_KEY] = detail["lora_B_layout"]
        elif config.get(FUSED_EXPERT_LORA_LAYOUT_KEY) in (
            LORA_B_LAYOUT_GROUPED_BY_EXPERT, LORA_B_LAYOUT_RANK_MAJOR,
        ):
            # The parameters no longer agree on one layout, so a flat key from an earlier save is false.
            config.pop(FUSED_EXPERT_LORA_LAYOUT_KEY, None)
        # Matches the formatting of PeftConfigMixin.save_pretrained.
        _atomic_write_text(path, json.dumps(config, indent = 2, sort_keys = True))
        written.append(path)
    return written


_LORA_INTERNAL_NAMES = frozenset((
    "base_layer", "lora_A", "lora_B", "lora_dropout", "lora_embedding_A",
    "lora_embedding_B", "lora_magnitude_vector",
))


def _lora_wrapped_module_names(base_model, adapter_name):
    """(module names wrapped by `adapter_name`, whether it also has a fused expert parameter LoRA)."""
    wrapped, has_param_lora = [], False
    for name, module in base_model.named_modules():
        # nn.Embedding LoRA lives in lora_embedding_A, its lora_A stays empty.
        if not any(
            hasattr(d, "keys") and adapter_name in d
            for d in (getattr(module, "lora_A", None), getattr(module, "lora_embedding_A", None))
        ):
            continue
        if getattr(module, "parameter_name", None):
            has_param_lora = True
            continue
        if hasattr(module, "base_layer"):
            wrapped.append(name)
    return wrapped, has_param_lora


def _target_regex_for(names, all_names):
    """Fullmatch regex selecting exactly `names`; layer indices collapse to \\d+ only if that adds nothing."""
    import re
    wanted = set(names)
    collapsed = sorted({re.sub(r"\\\.\d+(?=\\\.|$)", r"\\.\\d+", re.escape(n)) for n in wanted})
    regex = "(?:" + "|".join(collapsed) + ")"
    if {n for n in all_names if re.fullmatch(regex, n)} == wanted:
        return regex
    return "(?:" + "|".join(re.escape(n) for n in sorted(wanted)) + ")"


# Pre-fusion expert names PEFT's v5 MoE conversion probes under a fused expert container.
_PRE_FUSION_EXPERT_NAMES = ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3")


def _all_target_names(base_model):
    return [
        n for n, _ in base_model.named_modules()
        if n and not (set(n.split(".")) & _LORA_INTERNAL_NAMES)
    ]


def _portable_regex_target_modules(base_model, adapter_name, regex):
    """PEFT v5 reads a regex matching experts.gate_proj as v4 and doubles gate_up_proj rank (unsloth#6930)."""
    import re
    wrapped, has_param_lora = _lora_wrapped_module_names(base_model, adapter_name)
    # Unsloth's regex names Gemma 4 E2B / E4B's wrappers, but the LoRA sits on their inner .linear.
    try:
        if any(re.fullmatch(regex, n[: -len(".linear")]) for n in wrapped if n.endswith(".linear")):
            return _target_regex_for(wrapped, _all_target_names(base_model))
    except re.error:
        return None
    if not has_param_lora:
        return None
    containers = set()
    for name, module in base_model.named_modules():
        if getattr(module, "parameter_name", None):
            while name.endswith(".base_layer"):
                name = name[: -len(".base_layer")]
            containers.add(name)
    try:
        if not any(
            re.fullmatch(regex, f"{container}.{leaf}")
            for container in containers for leaf in _PRE_FUSION_EXPERT_NAMES
        ):
            return None
    except re.error:
        return None
    if not wrapped:
        return []
    return _target_regex_for(wrapped, _all_target_names(base_model))


def portable_lora_target_modules(peft_model, adapter_name, target_modules):
    """Returns target_modules that plain PEFT loads as Unsloth trained, or None if no change is needed."""
    if not target_modules or not isinstance(target_modules, (str, list, tuple, set)):
        return None
    try:
        base_model = peft_model.get_base_model()
    except Exception:
        base_model = getattr(getattr(peft_model, "base_model", None), "model", None)
    if base_model is None:
        return None
    if isinstance(target_modules, str):
        return _portable_regex_target_modules(base_model, adapter_name, target_modules)
    wrapped, has_param_lora = _lora_wrapped_module_names(base_model, adapter_name)
    targets = [t for t in target_modules if isinstance(t, str)]
    if len(targets) != len(target_modules):
        return None

    def hit(key, target):
        return key == target or key.endswith("." + target)

    redirected = [
        n for n in wrapped
        if n.endswith(".linear") and any(hit(n[: -len(".linear")], t) for t in targets)
    ]
    if redirected:
        return _target_regex_for(wrapped, _all_target_names(base_model))
    if has_param_lora:
        kept = [t for t in targets if any(hit(n, t) for n in wrapped)]
        if len(kept) != len(targets):
            return sorted(kept)
    return None


def _redirected_patterns(peft_model, adapter_name, patterns):
    """PEFT fullmatches the inner .linear on reload, so matching rank/alpha keys get a .linear twin."""
    import re
    if not isinstance(patterns, dict) or not patterns:
        return patterns
    wrapped, _ = _lora_wrapped_module_names(peft_model.get_base_model(), adapter_name)
    inner = [n[: -len(".linear")] for n in wrapped if n.endswith(".linear")]
    out = dict(patterns)
    for key, value in patterns.items():
        twin = f"(?:{key})\\.linear"
        if twin not in out and any(re.match(rf"(.*\.)?({key})$", n) for n in inner):
            out[twin] = value
    return out


def write_portable_target_modules(peft_model, save_directory, selected_adapters = None):
    written = []
    for adapter_name, path in _fused_expert_lora_adapter_config_paths(
        peft_model, save_directory, selected_adapters,
    ):
        with open(path, "r", encoding = "utf-8") as f:
            config = json.load(f)
        if not isinstance(config, dict):
            continue
        replacement = portable_lora_target_modules(
            peft_model, adapter_name, config.get("target_modules"),
        )
        if replacement is None:
            continue
        config["target_modules"] = replacement
        if isinstance(replacement, str):
            for field in ("rank_pattern", "alpha_pattern"):
                config[field] = _redirected_patterns(peft_model, adapter_name, config.get(field))
            # PEFT rejects layer selectors beside a str target; the regex already names only those layers.
            config["layers_to_transform"] = None
            config["layers_pattern"] = None
        _atomic_write_text(path, json.dumps(config, indent = 2, sort_keys = True))
        written.append(path)
    return written


def _atomic_write_text(path, text):
    """The temp file is a sibling because os.replace fails across filesystems."""
    # This Unsloth Zoo code section is licensed under AGPL3

    directory = os.path.dirname(path) or "."
    handle, temporary = tempfile.mkstemp(
        dir = directory, prefix = os.path.basename(path) + ".", suffix = ".tmp",
    )
    try:
        # mkstemp creates the file as 0600, which would make a shared checkpoint unreadable.
        try:
            os.chmod(temporary, stat.S_IMODE(os.stat(path).st_mode))
        except OSError:
            pass
        with os.fdopen(handle, "w", encoding = "utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


_original_peft_model_save_pretrained = None


def _save_pretrained_argument(name, default, args, kwargs):
    """args excludes self and save_directory, hence the index offset of 2."""
    if name in kwargs:
        return kwargs[name]
    try:
        import inspect
        parameters = list(
            inspect.signature(_original_peft_model_save_pretrained).parameters
        )
        index = parameters.index(name) - 2
        if 0 <= index < len(args):
            return args[index]
    except Exception:
        pass
    return default


def _stamp_fused_expert_lora_layout(peft_model, selected_adapters):
    """Backup copy in auto_mapping: the post-save marker write can fail, and no marker reads as pre-2026.9.6."""
    try:
        names = selected_adapters or list(peft_model.peft_config.keys())
        for adapter_name in names:
            auto_mapping = getattr(peft_model.peft_config.get(adapter_name), "auto_mapping", None)
            if not isinstance(auto_mapping, dict):
                continue
            detail = fused_expert_lora_layout(peft_model, adapter_name)
            auto_mapping.pop(FUSED_EXPERT_LORA_LAYOUT_KEY, None)
            auto_mapping.pop(FUSED_EXPERT_LORA_DETAIL_KEY, None)
            if detail is not None:
                auto_mapping[FUSED_EXPERT_LORA_DETAIL_KEY] = detail
    except Exception:
        pass


def _patched_peft_model_save_pretrained(self, save_directory, *args, **kwargs):
    """Marker errors never fail the save, since the adapter is already on disk by then."""
    # This Unsloth Zoo code section is licensed under AGPL3

    _stamp_fused_expert_lora_layout(
        self, _save_pretrained_argument("selected_adapters", None, args, kwargs),
    )
    result = _original_peft_model_save_pretrained(self, save_directory, *args, **kwargs)
    if _save_pretrained_argument("is_main_process", True, args, kwargs):
        try:
            write_fused_expert_lora_layout(
                self, save_directory,
                selected_adapters = _save_pretrained_argument(
                    "selected_adapters", None, args, kwargs,
                ),
            )
        except Exception as exception:
            logger = _moe_utils_logger()
            if logger is not None:
                logger.warning(
                    f"Unsloth: could not record the fused MoE expert LoRA layout in "
                    f"adapter_config.json ({type(exception).__name__}: {exception}). The "
                    f"adapter itself saved correctly."
                )
        try:
            write_portable_target_modules(
                self, save_directory,
                selected_adapters = _save_pretrained_argument(
                    "selected_adapters", None, args, kwargs,
                ),
            )
        except Exception as exception:
            logger = _moe_utils_logger()
            if logger is not None:
                logger.warning(
                    f"Unsloth: could not rewrite target_modules for plain PEFT in "
                    f"adapter_config.json ({type(exception).__name__}: {exception}). The "
                    f"adapter itself saved correctly."
                )
        from unsloth_zoo.portable_expert_adapters import write_portable_expert_configs
        write_portable_expert_configs(
            self, save_directory, _save_pretrained_argument("selected_adapters", None, args, kwargs),
        )
    return result


def _patch_peft_save_pretrained_for_moe_layout():
    # This Unsloth Zoo code section is licensed under AGPL3

    global _original_peft_model_save_pretrained

    try:
        from peft import PeftModel
    except Exception:
        return False

    if getattr(PeftModel.save_pretrained, "_unsloth_moe_layout_patched", False):
        return True

    if _original_peft_model_save_pretrained is None:
        _original_peft_model_save_pretrained = PeftModel.save_pretrained

    patched = wraps(_original_peft_model_save_pretrained)(
        _patched_peft_model_save_pretrained,
    )
    patched._unsloth_moe_layout_patched = True
    PeftModel.save_pretrained = patched
    from unsloth_zoo.portable_expert_adapters import patch_portable_expert_adapters
    patch_portable_expert_adapters(save = False)  # saved by the step above
    return True


# Families whose experts forward read lora_B grouped by expert from #450 to #1269 (2026.9.6).
_LEGACY_GROUPED_LORA_B_FAMILIES = frozenset((
    "deepseek_v3", "ernie4_5_moe", "ernie4_5_vl_moe", "gemma4", "glm4_moe", "glm4_moe_lite",
    "gpt_oss", "lfm2_moe", "mixtral", "qwen3_5_moe", "qwen3_moe", "qwen3_next", "qwen3_vl_moe",
))
_legacy_lora_b_converted_logged = set()
_original_peft_model_load_adapter = None


def _experts_family(module):
    """Model family such as qwen3_moe, from the transformers module or Unsloth's compiled copy."""
    # fully_shard swaps the class for a generated FSDP<Name> subclass defined in torch, so walk the MRO.
    for cls in type(module).__mro__:
        if cls.__name__ == "Mxfp4GptOssExperts":
            return "gpt_oss"
        name = cls.__module__ or ""
        leaf = name.rsplit(".", 1)[-1]
        if leaf.startswith("unsloth_compiled_module_"):
            return leaf[len("unsloth_compiled_module_"):]
        parts = name.split(".")
        if len(parts) > 2 and parts[:2] == ["transformers", "models"]:
            return parts[2]
    return None


def _declared_lora_b_layouts(source) -> Optional[dict]:
    detail = source.get(FUSED_EXPERT_LORA_DETAIL_KEY)
    if isinstance(detail, dict) and isinstance(detail.get("parameters"), dict):
        return {
            name: entry.get("lora_B_layout")
            for name, entry in detail["parameters"].items()
            if isinstance(entry, dict) and entry.get("lora_B_layout") in _LORA_B_LAYOUTS
        }
    marker = source.get(FUSED_EXPERT_LORA_LAYOUT_KEY)
    if marker in _LORA_B_LAYOUTS:
        return {name: marker for name in _SEPARATED_MOE_LORA_PARAMETER_NAMES}
    return None


def saved_lora_b_layouts(config) -> dict:
    """{parameter_name: layout} from the marker; key None means a marker-less Unsloth save (2026.9.5 or older)."""
    if not isinstance(config, dict):
        return {}
    auto_mapping = config.get("auto_mapping")
    auto_mapping = auto_mapping if isinstance(auto_mapping, dict) else {}
    for source in (config, auto_mapping):
        declared = _declared_lora_b_layouts(source)
        if declared is not None:
            return declared
    # UNSLOTH_MOE_LORA_MERGED=1 trained on PEFT's own forward, which is rank_major.
    if config.get("target_parameters") and auto_mapping.get("unsloth_fixed") and _should_use_separated_lora():
        return {None: LORA_B_LAYOUT_GROUPED_BY_EXPERT}
    return {}


def convert_legacy_lora_b(peft_model, adapter_name, config) -> int:
    """Repacks grouped lora_B to rank_major in place: column e*r+j moves to j*num_experts+e."""
    # This Unsloth Zoo code section is licensed under AGPL3

    layouts = saved_lora_b_layouts(config)
    if not layouts:
        return 0
    targets = []
    for module in peft_model.modules():
        parameter_name = getattr(module, "parameter_name", None)
        if parameter_name not in _SEPARATED_MOE_LORA_PARAMETER_NAMES:
            continue
        num_experts = int(getattr(module, "num_experts", 1) or 1)
        if (num_experts <= 1 and not _is_one_expert_stack(module, num_experts)) or not _wrapper_has_adapter(
            module, adapter_name
        ):
            continue
        layout = layouts.get(parameter_name)
        if layout is None and None in layouts:
            experts = module.get_base_layer()
            while hasattr(experts, "base_layer"):
                experts = experts.base_layer
            if _experts_family(experts) in _LEGACY_GROUPED_LORA_B_FAMILIES:
                layout = layouts[None]
        if layout != LORA_B_LAYOUT_GROUPED_BY_EXPERT:
            continue
        weight = module.lora_B[adapter_name].weight
        rank = weight.shape[1] // num_experts
        if rank <= 1 or rank * num_experts != weight.shape[1]:
            continue
        targets.append((weight, num_experts, rank))
    if any(weight.device.type == "meta" for weight, _, _ in targets):
        # Accelerate holds disk-offloaded weights elsewhere; repacking only some would mix layouts.
        raise RuntimeError(
            "fused expert lora_B is offloaded, so it cannot be repacked in place; set "
            "UNSLOTH_MOE_LORA_B_LAYOUT=grouped_by_expert to load this pre-2026.9.6 adapter"
        )
    for weight, num_experts, rank in targets:
        permutation = _moe_lora_b_column_permutation(num_experts, rank, weight.device, invert = True)
        with torch.no_grad():
            weight.copy_(weight.index_select(1, permutation))
        # A resumed Trainer restores optimizer state in the old column order after this.
        weight._unsloth_lora_b_repacked = (num_experts, rank)
    return len(targets)


def _lora_b_state_shapes(param) -> set:
    """Local shard shapes count only for row-sharded DTensors, since the permutation is over columns."""
    shapes = {tuple(param.shape)}
    to_local = getattr(param, "to_local", None)
    placements = getattr(param, "placements", None)
    if callable(to_local) and placements is not None and not any(
        type(p).__name__ in ("Shard", "_StridedShard") and getattr(p, "dim", 0) != 0 for p in placements
    ):
        shapes.add(tuple(to_local().shape))
    return shapes


def repack_optimizer_state_for_legacy_lora_b(optimizer) -> Tuple[int, int]:
    """8-bit blockwise state cannot be permuted, so it is reset; returns (moved, reset)."""
    # This Unsloth Zoo code section is licensed under AGPL3

    moved = reset = 0
    for group in getattr(optimizer, "param_groups", ()):
        for param in group["params"]:
            repacked = getattr(param, "_unsloth_lora_b_repacked", None)
            if repacked is None:
                continue
            del param._unsloth_lora_b_repacked
            state = optimizer.state.get(param)
            if not state:
                continue
            permutation = _moe_lora_b_column_permutation(*repacked, param.device, invert = True)
            shapes = _lora_b_state_shapes(param)
            tensors = [v for v in state.values() if torch.is_tensor(v) and tuple(v.shape) in shapes]
            if tensors and all(v.is_floating_point() for v in tensors) and not any(
                torch.is_tensor(v) and v.dim() > 0 and tuple(v.shape) not in shapes for v in state.values()
            ):
                with torch.no_grad():
                    for value in tensors:
                        value.copy_(value.index_select(1, permutation.to(value.device)))
                moved += 1
            else:
                optimizer.state.pop(param, None)
                reset += 1
    return moved, reset


_original_trainer_load_optimizer_and_scheduler = None


def _patched_trainer_load_optimizer_and_scheduler(self, checkpoint, *args, **kwargs):
    result = _original_trainer_load_optimizer_and_scheduler(self, checkpoint, *args, **kwargs)
    try:
        moved, reset = repack_optimizer_state_for_legacy_lora_b(self.optimizer) if checkpoint else (0, 0)
    except Exception:
        moved = reset = 0
    if moved or reset:
        print(
            f"Unsloth: resumed optimizer state for repacked fused MoE expert lora_B: {moved} "
            f"tensors moved to the new column order, {reset} reset (8-bit state cannot be permuted)."
        )
    return result


def _patch_trainer_resume_for_legacy_lora_b():
    # This Unsloth Zoo code section is licensed under AGPL3

    global _original_trainer_load_optimizer_and_scheduler
    try:
        from transformers import Trainer
    except Exception:
        return False
    method = getattr(Trainer, "_load_optimizer_and_scheduler", None)
    if method is None or getattr(method, "_unsloth_moe_layout_patched", False):
        return method is not None
    if _original_trainer_load_optimizer_and_scheduler is None:
        _original_trainer_load_optimizer_and_scheduler = method
    patched = wraps(method)(_patched_trainer_load_optimizer_and_scheduler)
    patched._unsloth_moe_layout_patched = True
    Trainer._load_optimizer_and_scheduler = patched
    return True


def _has_fused_expert_lora(peft_model, adapter_name) -> bool:
    return any(
        getattr(module, "parameter_name", None) in _SEPARATED_MOE_LORA_PARAMETER_NAMES
        and int(getattr(module, "num_experts", 1) or 1) > 1
        and _wrapper_has_adapter(module, adapter_name)
        for module in peft_model.modules()
    )


def _read_adapter_config(model_id, kwargs):
    subfolder = kwargs.get("subfolder") or ""
    path = os.path.join(str(model_id), subfolder, "adapter_config.json")
    if not os.path.isfile(path):
        from huggingface_hub import hf_hub_download
        # Forward PEFT's Hub options so this resolves the same file PEFT just loaded.
        accepted = inspect.signature(hf_hub_download).parameters
        download = {k: v for k, v in kwargs.items() if k in accepted}
        if download.get("token") is None and kwargs.get("use_auth_token") is not None:
            download["token"] = kwargs["use_auth_token"]
        download.update(repo_id = str(model_id), filename = "adapter_config.json", subfolder = subfolder or None)
        try:
            path = hf_hub_download(**{**download, "local_files_only": True})
        except Exception:
            path = hf_hub_download(**download)
    with open(path, "r", encoding = "utf-8") as f:
        return json.load(f)


def repack_legacy_lora_b_after_load(model, model_id, adapter_name, hub_kwargs) -> int:
    """Every adapter load path must call this; an explicit UNSLOTH_MOE_LORA_B_LAYOUT skips it."""
    # This Unsloth Zoo code section is licensed under AGPL3

    if os.environ.get("UNSLOTH_MOE_LORA_B_LAYOUT") or model_id is None or not _has_fused_expert_lora(model, adapter_name):
        return 0
    try:
        converted = convert_legacy_lora_b(model, adapter_name, _read_adapter_config(model_id, hub_kwargs))
    except Exception as exception:
        converted = 0
        logger = _moe_utils_logger()
        if logger is not None:
            logger.warning(
                f"Unsloth: could not check {model_id}'s fused MoE expert LoRA layout "
                f"({type(exception).__name__}: {exception})."
            )
    if converted and (str(model_id), adapter_name) not in _legacy_lora_b_converted_logged:
        _legacy_lora_b_converted_logged.add((str(model_id), adapter_name))
        print(
            f"Unsloth: {model_id} was trained before unsloth_zoo 2026.9.6 with the old fused "
            f"MoE expert LoRA packing; repacked {converted} lora_B tensors to PEFT's layout. "
            f"Save it again to update the file (UNSLOTH_MOE_LORA_B_LAYOUT=rank_major loads "
            f"it unchanged)."
        )
    return converted


def _patched_peft_model_load_adapter(self, model_id, adapter_name, *args, **kwargs):
    # This Unsloth Zoo code section is licensed under AGPL3

    result = _original_peft_model_load_adapter(self, model_id, adapter_name, *args, **kwargs)
    repack_legacy_lora_b_after_load(self, model_id, adapter_name, kwargs)
    return result


def _patch_peft_load_adapter_for_moe_layout():
    # This Unsloth Zoo code section is licensed under AGPL3

    global _original_peft_model_load_adapter

    try:
        from peft import PeftModel
    except Exception:
        return False

    if getattr(PeftModel.load_adapter, "_unsloth_moe_layout_patched", False):
        return True

    if _original_peft_model_load_adapter is None:
        _original_peft_model_load_adapter = PeftModel.load_adapter

    patched = wraps(_original_peft_model_load_adapter)(_patched_peft_model_load_adapter)
    patched._unsloth_moe_layout_patched = True
    PeftModel.load_adapter = patched
    return True


def patch_param_wrapper_for_moe():
    """Call after PEFT import."""
    # This Unsloth Zoo code section is licensed under AGPL3

    global _original_param_wrapper_forward
    global _original_param_wrapper_get_delta_weight

    module = _load_cached_moe_utils_module()
    if module is not None and hasattr(module, "patch_param_wrapper_for_moe"):
        try:
            return module.patch_param_wrapper_for_moe()
        except Exception:
            pass

    try:
        from peft.tuners.lora.layer import ParamWrapper

        if _original_param_wrapper_forward is None:
            # Another moe_utils copy may have patched it: keep PEFT's own forward, or ours runs once per copy.
            current = ParamWrapper.forward
            _original_param_wrapper_forward = getattr(current, "_unsloth_moe_peft_forward", current)
        _patched_param_wrapper_forward._unsloth_moe_peft_forward = _original_param_wrapper_forward

        ParamWrapper.forward = _patched_param_wrapper_forward

        # The merge path reads lora_B through get_delta_weight, which packs it the other way.
        if not getattr(ParamWrapper.get_delta_weight, "_unsloth_moe_layout_patched", False):
            if _original_param_wrapper_get_delta_weight is None:
                _original_param_wrapper_get_delta_weight = ParamWrapper.get_delta_weight
            patched = wraps(_original_param_wrapper_get_delta_weight)(
                _patched_param_wrapper_get_delta_weight,
            )
            patched._unsloth_moe_layout_patched = True
            ParamWrapper.get_delta_weight = patched

        _patch_peft_save_pretrained_for_moe_layout()
        _patch_peft_load_adapter_for_moe_layout()
        _patch_trainer_resume_for_legacy_lora_b()
        _patch_peft_get_peft_model_for_moe()

        return True
    except ImportError:
        return False


# Gate grad uses <A, dA> / gate, not <dOut, Y>, to keep Y off the tape; UNSLOTH_MOE_GATEGRAD=0 reverts.


_WEIGHTED_UNPERMUTE = None


def _resolve_weighted_unpermute():
    global _WEIGHTED_UNPERMUTE
    if _WEIGHTED_UNPERMUTE is None:
        try:
            from unsloth_zoo.temporary_patches.moe_triton_kernels import weighted_unpermute as _wu
        except Exception:  # A broken triton must not fail importing zoo.
            _wu = False
        _WEIGHTED_UNPERMUTE = _wu
    return _WEIGHTED_UNPERMUTE


def weighted_unpermute(*args, **kwargs):
    """Fused Triton combine, or None so the caller falls back to the eager reduction."""
    if _resolve_weighted_unpermute() is False:
        return None
    return _WEIGHTED_UNPERMUTE(*args, **kwargs)


# Resolve at import: a first-call assignment in a compiled MoE block recompiles every decoder layer once.
_resolve_weighted_unpermute()


@lru_cache(maxsize=1)
def _moe_gategrad_enabled() -> bool:
    """Cached: code toggling UNSLOTH_MOE_GATEGRAD at runtime must call _moe_gategrad_enabled.cache_clear()."""
    return os.environ.get("UNSLOTH_MOE_GATEGRAD", "1") != "0"


class _MoEGateGradIdentity(torch.autograd.Function):
    """Identity; backward gives dGate = <inter, dA> / gate. Invalid with a post-matmul down bias."""

    @staticmethod
    def forward(ctx, inter, permuted_weights):
        ctx.save_for_backward(inter, permuted_weights)
        return inter

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_inter):
        # First-order exact only, so create_graph must raise; grad_inter is None if nothing downstream needs it.
        if grad_inter is None:
            return None, None
        inter, gate = ctx.saved_tensors
        grad_gate = None
        # A frozen router never consumes the gate gradient.
        if ctx.needs_input_grad[1]:
            dgate = (inter.to(torch.float32) * grad_inter.to(torch.float32)).sum(dim=-1)
            # The caller scales Y by this same sign-floored gate, so the floor cancels exactly, even for zero gates.
            gate_f = gate.to(torch.float32)
            safe_gate = torch.where(
                gate_f >= 0, gate_f.clamp_min(1e-12), gate_f.clamp_max(-1e-12)
            )
            grad_gate = (dgate / safe_gate).to(gate.dtype)
        return grad_inter, grad_gate


_FLAG_MISSING = object()


def _module_flag(module, name, default = None):
    value = module.__dict__.get(name, _FLAG_MISSING)
    if value is _FLAG_MISSING:
        value = getattr(type(module), name, default)
    return value


def _gate_up_is_interleaved(module) -> bool:
    if "GptOssExperts" in module.__class__.__name__:
        return True
    return _module_flag(module, "is_concatenated", True) is False


def _uses_own_apply_gate(module) -> bool:
    """Own-gate flag on the class or (FP8) instance; hot path, so no nn.Module.__getattr__."""
    return bool(
        module.__dict__.get("_unsloth_own_apply_gate", False)
        or getattr(type(module), "_unsloth_own_apply_gate", False)
    )


def _moe_fp32_reference(module) -> bool:
    """True if the experts' own forward computes the gate and accumulates routed outputs in fp32."""
    return bool(_module_flag(module, "_unsloth_moe_fp32_reference", False))


_INKLING2_SOFTCAP_EXPERTS = ("Inkling2Experts", "Inkling2LoopExperts")
_INKLING2_STOCK_SOURCE = {}
# transformers 5.28 builds the experts' activation from these shared classes.
_SHARED_SOFTCAP_ACTIVATIONS = ("SiTUActivation", "SoftcapActivation")


def _normalized_function_source(func):
    import inspect
    import re
    import textwrap

    for _ in range(10):
        inner = getattr(func, "_unsloth_undisabled", None) or getattr(func, "__wrapped__", None)
        if inner is None or inner is func:
            break
        func = inner
    try:
        lines = textwrap.dedent(inspect.getsource(func)).splitlines()
    except Exception:
        return None
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    if not lines:
        return None
    lines[0] = re.sub(r"^def\s+\w+\s*\(", "def f(", lines[0])
    return "\n".join(line.rstrip() for line in lines if line.strip())


def _transformers_inkling2_class(class_name):
    try:
        if class_name in _SHARED_SOFTCAP_ACTIVATIONS:
            from transformers import activations as module
        elif class_name.startswith("Inkling2Loop"):
            from transformers.models.inkling2_loop import modeling_inkling2_loop as module
        else:
            from transformers.models.inkling2 import modeling_inkling2 as module
    except Exception:
        return None
    return getattr(module, class_name, None)


def _defined_in_class_module(klass, func) -> bool:
    """Every wrapper layer of func must come from klass's own file, torch.compile or unsloth_zoo."""
    module_file = getattr(sys.modules.get(klass.__module__), "__file__", None)
    if not module_file:
        return False
    module_file = os.path.realpath(module_file)
    # A grad-mode decorator from elsewhere would change gradients.
    trusted = (
        os.path.join(os.path.dirname(os.path.realpath(torch.__file__)), "_dynamo") + os.sep,
        os.path.dirname(os.path.realpath(sys.modules["unsloth_zoo"].__file__)) + os.sep,
    )
    for _ in range(10):
        code = getattr(func, "__code__", None)
        if code is None:
            return False
        path = os.path.realpath(code.co_filename)
        if path == module_file:
            return True
        if not path.startswith(trusted):
            return False
        inner = getattr(func, "_unsloth_undisabled", None) or getattr(func, "__wrapped__", None)
        if inner is None or inner is func:
            return False
        func = inner
    return False


def _matches_transformers_inkling2(klass, attr) -> bool:
    """True for the stock class or a same-source copy, such as Unsloth's compiled module cache emits."""
    mine = getattr(klass, attr, None)
    delegate = _cache_delegate(klass) if attr == "forward" else None
    if not inspect.isfunction(mine) or not (delegate is None or inspect.isfunction(delegate)):
        return False  # also keeps unhashable callables out of the cache key
    key = (klass, attr, mine, delegate)  # live functions too: a patch after warmup re-checks
    hit = _INKLING2_STOCK_SOURCE.get(key)
    if hit is not None:
        return hit
    if torch.compiler.is_compiling():
        return False  # inspect / importlib are untraceable; the first eager call fills the cache
    ok = False
    try:
        stock_class = _transformers_inkling2_class(klass.__name__)
        stock = getattr(stock_class, attr, None) if stock_class is not None else None
        if stock is not None and mine is not None:
            ok = _defined_in_class_module(klass, mine) and (delegate is None or _defined_in_class_module(klass, delegate))
            if ok and mine is not stock:
                expected = _normalized_function_source(stock)
                got = _normalized_function_source(mine)
                if attr == "forward" and got is not None and f"{klass.__name__}_forward(" in got:
                    body = [line.strip() for line in got.splitlines()[1:]]
                    target = getattr(sys.modules.get(getattr(mine, "__module__", None)), f"{klass.__name__}_forward", None)
                    if len(body) == 1 and body[0].startswith("return ") and target is not None:
                        got = _normalized_function_source(target)
                ok = expected is not None and got == expected
    except Exception:
        ok = False
    _INKLING2_STOCK_SOURCE[key] = ok
    return ok


def _unhooked(module) -> bool:
    return (
        "forward" not in module.__dict__
        and getattr(module, "_compiled_call_impl", None) is None  # Module.compile()
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
    )


def _global_module_hooks() -> bool:
    m = torch.nn.modules.module
    return bool(
        m._global_forward_hooks or m._global_forward_pre_hooks or m._global_backward_hooks
        or m._global_backward_pre_hooks
    )


def _inkling2_gate_modules(module):
    """Returns (modules to check, gate cap module, up cap module, cap attribute), or None for unknown layouts."""
    modules = module._modules
    act_fn = modules.get("act_fn")
    if act_fn is None:
        return None
    if type(act_fn).__name__ == "SiTUActivation":
        up_cap = modules.get("up_softcap")
        if type(up_cap).__name__ != "SoftcapActivation":
            return None
        return (act_fn, up_cap), act_fn, up_cap, "beta"
    gate_cap, up_cap = act_fn._modules.get("gate_softcap"), act_fn._modules.get("up_softcap")
    if (
        not type(act_fn).__name__.endswith("SoftcappedSwiGLU")
        or not type(gate_cap).__name__.endswith("Softcap")
        or not type(up_cap).__name__.endswith("Softcap")
    ):
        return None
    return (act_fn, gate_cap, up_cap), gate_cap, up_cap, "softcap"


def _inkling2_softcap_caps(module):
    """(gate cap, up cap) if module._apply_gate is transformers' untouched Inkling 2 gate, else None."""
    klass = type(module)
    if klass.__name__ not in _INKLING2_SOFTCAP_EXPERTS or "_apply_gate" in module.__dict__:
        return None
    if not _matches_transformers_inkling2(klass, "_apply_gate"):
        return None
    gate = _inkling2_gate_modules(module)
    if gate is None:
        return None
    checked, gate_cap, up_cap, cap_attr = gate
    for part in checked:
        if not _unhooked(part) or not _matches_transformers_inkling2(type(part), "forward"):
            return None
    caps = []
    for cap in (gate_cap, up_cap):
        value = cap.__dict__.get(cap_attr)
        if type(value) not in (int, float) or not value or not math.isfinite(value):
            return None
        caps.append(float(value))
    if _global_module_hooks():
        return None
    return caps[0], caps[1]


_INKLING2_PROBE = {}


def _cache_delegate(cls):
    # Compiled-cache classes forward to a module level `<Class>_forward`; replacing it must re-probe.
    return getattr(sys.modules.get(cls.__module__), f"{cls.__name__}_forward", None)


def _autodiff_transform_active() -> bool:
    # The fused autograd Function has no setup_context / jvp: torch.func and forward-mode AD stay eager.
    active = getattr(torch._C, "_are_functorch_transforms_active", None)
    if active is not None and active():
        return True
    return getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0


def _inkling2_gate_probe(module, gate_up, caps) -> bool:
    """Bitwise check against the eager reference, so a patched or changed upstream formula stays eager."""
    classes = tuple([type(part) for part in _inkling2_gate_modules(module)[0]])
    key = (
        type(module), classes, caps, gate_up.dtype, str(gate_up.device), type(module)._apply_gate,
        tuple([cls.forward for cls in classes]), tuple([_cache_delegate(cls) for cls in classes]),
    )
    hit = _INKLING2_PROBE.get(key)
    if hit is not None:
        return hit
    if torch.compiler.is_compiling():
        return False
    device_ctx = torch.cuda.device(gate_up.device) if gate_up.is_cuda else contextlib.nullcontext()
    with device_ctx:
        if gate_up.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
    from unsloth_zoo.temporary_patches.utils import unsloth_eager_decode

    ok = False
    try:
        # Eager decode keeps Inductor's rounding in a compiled-cache act_fn from failing the probe.
        with torch.inference_mode(False), torch.no_grad(), device_ctx, unsloth_eager_decode():
            gen = torch.Generator(device = gate_up.device).manual_seed(1234)
            x = torch.randn(4, 64, device = gate_up.device, generator = gen, dtype = torch.float32) * 8
            special = torch.tensor([caps[0], -caps[0], caps[1], -caps[1], 0.0, -0.0, 60.0, -60.0], device = x.device)
            x[0, : special.numel()] = special
            x[1, -special.numel():] = special
            x = x.to(gate_up.dtype)
            got = module._apply_gate(x)
            want = _MOE_FUSED_SWIGLU.moe_swiglu_reference(x, _MOE_FUSED_SWIGLU.ACT_INKLING_SOFTCAP, False, *caps)
            ok = _MOE_FUSED_SWIGLU._bits_equal(got, want)
    except out_of_memory_errors():
        raise
    except Exception:
        ok = False
    _INKLING2_PROBE[key] = ok
    return ok


def _fused_inkling2_softcap_gate(module, gate_up):
    """Inkling 2's softcapped SwiGLU as one Triton kernel each way (bit-identical to fp32 eager), or None."""
    _sw = _MOE_FUSED_SWIGLU
    if type(module).__name__ not in _INKLING2_SOFTCAP_EXPERTS:
        return None
    if type(gate_up) is not torch.Tensor or _sw is None or not _sw.fused_swiglu_supported(gate_up):  # FX Proxy too
        return None
    if torch.compiler.is_compiling() or torch.jit.is_tracing() or _autodiff_transform_active() or _sw.torch_mode_active():
        return None
    from unsloth_zoo.temporary_patches.utils import _in_non_reentrant_checkpoint

    # A mode active only around backward would make the recompute eager, mismatching the fused saved tensors.
    if _in_non_reentrant_checkpoint() is True:
        return None
    caps = _inkling2_softcap_caps(module)
    if caps is None:
        return None
    if not _inkling2_gate_probe(module, gate_up, caps):
        return None
    act = _sw.ACT_INKLING_SOFTCAP
    if not _sw.fused_swiglu_self_check(gate_up.device, gate_up.dtype, act, False, caps[0], caps[1]):
        return None
    return _sw.moe_fused_swiglu(gate_up, act, False, caps[0], caps[1], True)


def _apply_own_gate(module, gate_up):
    # Inkling 2 already computes in fp32 and rounds once, so this also serves fp32-reference experts.
    fused = _fused_inkling2_softcap_gate(module, gate_up)
    if fused is not None:
        return fused
    if _moe_fp32_reference(module):
        return module._apply_gate(gate_up.float()).to(gate_up.dtype)
    return module._apply_gate(gate_up)


def _loop_expert_weight(param, expert_idx, dtype):
    # A 4-bit stack is one packed column: indexing by expert would select a single element.
    if HAS_BNB and isinstance(param, Params4bit) and getattr(param, "quant_state", None) is not None:
        if _bnb4bit_expert_split(param) is not None:
            return _dequantize_bnb4bit_experts(param, slice(expert_idx, expert_idx + 1), dtype)[0]
        return _get_bnb4bit_base_weight(param, dtype)[expert_idx]
    if is_mxfp4_expert_param(param):
        from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize

        return mxfp4_dequantize(
            param.data[expert_idx : expert_idx + 1],
            param.mxfp4_scales[expert_idx : expert_idx + 1].to(param.device),
            dtype = dtype,
            transpose = param.mxfp4_transposed,
        )[0]
    weight = param[expert_idx]
    # F.linear rejects mixed dtypes, so dense 16/32-bit stacks are cast; fp8/int stay.
    if weight.is_floating_point() and weight.element_size() > 1 and weight.dtype != dtype:
        weight = weight.to(dtype)
    return weight


def _frozen_experts(module, hidden_states, top_k_index, top_k_weights, model_type):
    if _FROZEN_EXPERTS is None or is_ungated_experts(module) or not _moe_uses_new_packed_expert_weights(module):
        return None
    return _FROZEN_EXPERTS(module, hidden_states, top_k_index, top_k_weights, model_type)


def forward_native_grouped_mm(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    # This Unsloth Zoo code section is licensed under AGPL3

    # Packed NVFP4 / MXFP8 stacks fall back to a per-group loop, so they do not raise here.
    if not _check_torch_grouped_mm_supported() and not _GROUPED_MM_TRITON_STANDIN \
            and not _GROUPED_MM_RUNTIME_LATCHED[0] and not _moe_uses_new_packed_expert_weights(self):
        # Compute Capability is CUDA-only; on XPU it would mask this message.
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
            where = f"this device (Compute Capability {major}.{minor})"
        else:
            where = "this device"
        raise RuntimeError(
            f"torch._grouped_mm is not supported on {where}. "
            f"Set UNSLOTH_MOE_BACKEND='unsloth_triton' or 'native_torch' to use a compatible backend."
        )

    ungated = is_ungated_experts(self)
    gate_up_name = "up_proj" if ungated else "gate_up_proj"

    is_2d_input = hidden_states.dim() == 2
    if is_2d_input:
        sequence_length, hidden_dim = hidden_states.shape
        batch_size = 1
    else:
        batch_size, sequence_length, hidden_dim = hidden_states.shape

    hidden_states = hidden_states.view(-1, hidden_dim)
    # torch._grouped_mm is not autocast-cast, and float32 operands hit its slow per-group fallback.
    if hidden_states.dtype == torch.float32:
        _stack = self._parameters.get(gate_up_name, self._parameters.get("gate_proj"))
        if _stack is not None and _stack.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(_stack.dtype)
        elif _stack is not None and _stack.dtype != torch.float32:
            hidden_states = hidden_states.to(moe_compute_dtype(hidden_states))

    _whole = _frozen_experts(self, hidden_states, top_k_index, top_k_weights, getattr(self, "_unsloth_model_type", None))
    if _whole is not None:
        return _whole if is_2d_input else _whole.view(batch_size, sequence_length, hidden_dim)

    flat_top_k = top_k_index.view(-1)
    num_tokens_per_expert, sorted_indices, offsets = moe_routing_sort(top_k_index, self.num_experts)
    permuted_input = gather_routed_rows(hidden_states, sorted_indices, top_k_index.shape[-1])

    # Inside an Unsloth checkpoint: keep (first pass) or reuse (replay) the frozen base outputs.
    checkpoint_call = _gc_moe_checkpoint_call()
    keep_slot = _gc_keep_base_slot(self, checkpoint_call)

    use_separated_lora = _should_use_separated_lora()
    gate_up_lora = None

    _stashed_gate_up_lora = take_moe_lora_stash(self, gate_up_name)
    routed_experts = None
    if _lora_by_routed_rows(_stashed_gate_up_lora, permuted_input.shape[0], self, gate_up_name, checkpoint_call):
        routed_experts = flat_top_k[sorted_indices]
    elif _stashed_gate_up_lora is not None:
        gate_up_lora = _stashed_gate_up_lora[:3]  # (first, second, scaling)
    elif (
        use_separated_lora
        and hasattr(self, gate_up_name)
        and _has_lora_adapters(getattr(self, gate_up_name))
    ):
        gate_up_lora = _extract_lora_weights(
            getattr(self, gate_up_name), num_experts=self.num_experts, experts_module=self
        )

    own_gate_up = None
    fused_inter = None
    selective_plan = None
    mm1_out_fused = False
    if hasattr(self, gate_up_name):
        model_type = getattr(self, "_unsloth_model_type", None)
        _gate_up_src = getattr(self, gate_up_name)

        # Re-derives the base weight on demand so backward can recompute it rather than pin it.
        def _gate_up_provider(experts=None, _src=_gate_up_src, _mt=model_type, _h=hidden_dim, _dt=hidden_states.dtype, _mod=self, _n=num_tokens_per_expert):
            return preprocess_weight(_get_base_weight(_src, _dt, _n, experts), "gate_up", _h, _mt, experts_module=_mod)
        _gate_up_layout = _mxfp4_expert_layout(_gate_up_src, "gate_up", hidden_dim, model_type, self)
        mm1_out = None
        if routed_experts is not None and _gate_up_layout is not None and _ROUTED_BASE is not None:
            mm1_out = _ROUTED_BASE(permuted_input, offsets, num_tokens_per_expert, _gate_up_layout)
        if mm1_out is not None:
            pass
        elif _is_fp8_block_layout(_gate_up_layout):
            mm1_out, gate_up_lora = _fp8_block_base_mm(
                permuted_input, offsets, num_tokens_per_expert, _gate_up_layout, gate_up_lora, keep_slot, "gate_up",
            )
        elif _gate_up_layout is not None:
            lora_delta = None
            width = _gguf_width(_gate_up_layout, permuted_input) if routed_experts is not None else None
            if width is not None:
                lora_delta = _stashed_gate_up_lora.add_rows(None, permuted_input, routed_experts, width)
                routed_experts = None
            elif gate_up_lora is not None and _lora_joins_packed_base(permuted_input, _gate_up_layout[0]):
                lora_delta = _separated_lora_delta(permuted_input, gate_up_lora, offsets)
                gate_up_lora = None
            mm1_out = _mxfp4_base_grouped_mm(
                permuted_input, offsets, num_tokens_per_expert, _gate_up_provider,
                _moe_recompute_enabled(_gate_up_src, dtype=hidden_states.dtype), _gate_up_layout, lora_delta,
            )
            del lora_delta
        else:
            joined = gate_up_lora if gate_up_lora is not None and _lora_joins_packed_base(permuted_input) else None
            mm1_out = _nf4_fused_base_mm(
                permuted_input, offsets, _gate_up_src, "gate_up", hidden_dim, model_type, self, joined, keep_slot,
            )
            mm1_out_fused = mm1_out is not None
            if mm1_out_fused and joined is not None:
                gate_up_lora = None
        if _gate_up_layout is None and mm1_out is None:
            _recompute = _moe_recompute_enabled(_gate_up_src, dtype=hidden_states.dtype)
            if _recompute:
                selective_plan = _selective_dequant_plan(
                    (_gate_up_src, getattr(self, "down_proj", None)), num_tokens_per_expert, permuted_input.shape[0],
                    experts_module = self, checkpoint_call = checkpoint_call,
                )
            # A LoRA not folded into the base GEMM is returned and added by the separated path below.
            if routed_experts is not None and _ROUTED_BASE is not None and selective_plan is None:
                mm1_out = _ROUTED_BASE(permuted_input, offsets, num_tokens_per_expert, source = _gate_up_src, weight_provider = _gate_up_provider)
            if mm1_out is None:
                mm1_out, gate_up_lora = _moe_base_and_lora(
                    permuted_input, offsets, _gate_up_provider, _recompute, selective_plan, gate_up_lora, _gate_up_src,
                    keep_slot, "gate_up",
                )

        # Separated LoRA: + ((X @ first) @ second) * scaling.
        if gate_up_lora is not None:
            mm1_out = mm1_out + _separated_lora_delta(permuted_input, gate_up_lora, offsets)

        if routed_experts is not None:
            mm1_out = _stashed_gate_up_lora.add_rows(mm1_out, permuted_input, routed_experts)

        if hasattr(self, "gate_up_proj_bias") and self.gate_up_proj_bias is not None:
            # repeat_interleave without output_size= forces a D2H sync; gathering expert ids does not.
            sorted_expert_ids = flat_top_k[sorted_indices]
            mm1_out = _add_expert_bias(mm1_out, self.gate_up_proj_bias, sorted_expert_ids)

        _interleaved = not ungated and _gate_up_is_interleaved(self)
        if ungated:
            fused_inter = self.act_fn(mm1_out)
        elif _interleaved:
            gate = mm1_out[..., ::2]
            up = mm1_out[..., 1::2]
        else:
            gate, up = mm1_out.chunk(2, dim=-1)
        own_gate_up = mm1_out if _uses_own_apply_gate(self) else None
        if own_gate_up is None and not ungated:
            fused_inter = _fused_moe_activation(self, mm1_out, _interleaved)

    elif hasattr(self, "w1") and hasattr(self, "w3"):
        w1_base = _get_base_weight(self.w1)
        w3_base = _get_base_weight(self.w3)

        w1 = w1_base.transpose(-2, -1)
        w3 = w3_base.transpose(-2, -1)

        gate = _grouped_mm_with_backward_fix(permuted_input, w1, offsets)
        up = _grouped_mm_with_backward_fix(permuted_input, w3, offsets)

        if use_separated_lora:
            if _has_lora_adapters(self.w1):
                w1_lora = _extract_lora_weights(self.w1, experts_module=self)
                if w1_lora is not None:
                    lora_A, lora_B, scaling = w1_lora
                    lora_A_t, lora_B_t = _pad_lora_rank_for_grouped_mm(
                        lora_A.transpose(-2, -1), lora_B.transpose(-2, -1), permuted_input
                    )
                    lora_A_out = _grouped_mm_with_backward_fix(
                        permuted_input, lora_A_t, offsets
                    )
                    lora_B_out = _grouped_mm_with_backward_fix(lora_A_out, lora_B_t, offsets)
                    gate = gate + lora_B_out * scaling

            if _has_lora_adapters(self.w3):
                w3_lora = _extract_lora_weights(self.w3, experts_module=self)
                if w3_lora is not None:
                    lora_A, lora_B, scaling = w3_lora
                    lora_A_t, lora_B_t = _pad_lora_rank_for_grouped_mm(
                        lora_A.transpose(-2, -1), lora_B.transpose(-2, -1), permuted_input
                    )
                    lora_A_out = _grouped_mm_with_backward_fix(
                        permuted_input, lora_A_t, offsets
                    )
                    lora_B_out = _grouped_mm_with_backward_fix(lora_A_out, lora_B_t, offsets)
                    up = up + lora_B_out * scaling
    else:
        raise AttributeError("MoE layer must have 'gate_up_proj' or 'w1'/'w3'.")

    if own_gate_up is not None:
        inter = _apply_own_gate(self, own_gate_up)
    elif fused_inter is not None:
        inter = fused_inter
    elif "GptOssExperts" in self.__class__.__name__:
        limit = getattr(self, "limit", 7.0)
        alpha = getattr(self, "alpha", 1.702)

        gate = gate.clamp(min=None, max=limit)
        up = up.clamp(min=-limit, max=limit)
        glu = gate * torch.sigmoid(gate * alpha)
        inter = (up + 1.0) * glu
    elif hasattr(self, 'act_fn') and callable(self.act_fn):
        inter = self.act_fn(gate) * up
    else:
        inter = F.silu(gate) * up

    # The identity assumes a linear down (no bias); in fp16 its grad underflows to 0 for near-zero gates.
    _gategrad = (
        _moe_gategrad_enabled()
        and getattr(self, "down_proj_bias", None) is None
        and top_k_weights.requires_grad
        and inter.dtype != torch.float16
    )
    permuted_weights = None
    if _gategrad:
        raw_weights = top_k_weights.reshape(-1)[sorted_indices]
        # Sign-floor the gate so the identity's divide survives zero weights; fp16 cannot represent eps=1e-12.
        if raw_weights.dtype == torch.float16:
            raw_weights = raw_weights.to(torch.float32)
        eps = 1e-12
        floored = torch.where(
            raw_weights >= 0,
            raw_weights.clamp(min=eps),
            raw_weights.clamp(max=-eps),
        )
        permuted_weights = raw_weights + (floored - raw_weights).detach()
        inter = _MoEGateGradIdentity.apply(inter, permuted_weights)

    down_lora = None

    _stashed_down_lora = take_moe_lora_stash(self, "down_proj")
    down_by_rows = _lora_by_routed_rows(_stashed_down_lora, inter.shape[0], self, "down_proj", checkpoint_call)
    if down_by_rows:
        pass
    elif _stashed_down_lora is not None:
        down_lora = _stashed_down_lora[:3]  # (first, second, scaling)
    elif (
        use_separated_lora
        and hasattr(self, "down_proj")
        and _has_lora_adapters(self.down_proj)
    ):
        down_lora = _extract_lora_weights(self.down_proj, num_experts=self.num_experts, experts_module=self)

    if hasattr(self, "down_proj"):
        model_type = getattr(self, "_unsloth_model_type", None)
        _down_src = self.down_proj
        def _down_provider(experts=None, _src=_down_src, _mt=model_type, _h=hidden_dim, _dt=hidden_states.dtype, _mod=self, _n=num_tokens_per_expert):
            return preprocess_weight(_get_base_weight(_src, _dt, _n, experts), "down", _h, _mt, experts_module=_mod)
        _down_layout = _mxfp4_expert_layout(_down_src, "down", hidden_dim, model_type, self)
        mm2_out = None
        if down_by_rows and _down_layout is not None and _ROUTED_BASE is not None:
            mm2_out = _ROUTED_BASE(inter, offsets, num_tokens_per_expert, _down_layout)
        if mm2_out is not None:
            pass
        elif _is_fp8_block_layout(_down_layout):
            mm2_out, down_lora = _fp8_block_base_mm(
                inter, offsets, num_tokens_per_expert, _down_layout, down_lora, keep_slot, "down",
            )
        elif _down_layout is not None:
            lora_delta = None
            width = _gguf_width(_down_layout, inter) if down_by_rows else None
            if width is not None:
                routed_experts = flat_top_k[sorted_indices] if routed_experts is None else routed_experts
                lora_delta = _stashed_down_lora.add_rows(None, inter, routed_experts, width)
                down_by_rows = False
            elif down_lora is not None and _lora_joins_packed_base(inter, _down_layout[0]):
                lora_delta = _separated_lora_delta(inter, down_lora, offsets)
                down_lora = None
            mm2_out = _mxfp4_base_grouped_mm(
                inter, offsets, num_tokens_per_expert, _down_provider,
                _moe_recompute_enabled(_down_src, dtype=hidden_states.dtype), _down_layout, lora_delta,
            )
            del lora_delta
        else:
            joined = down_lora if down_lora is not None and _lora_joins_packed_base(inter) else None
            mm2_out = _nf4_fused_base_mm(inter, offsets, _down_src, "down", hidden_dim, model_type, self, joined, keep_slot)
            if mm2_out is not None and joined is not None:
                down_lora = None
        if _down_layout is None and mm2_out is None:
            _recompute = _moe_recompute_enabled(_down_src, dtype=hidden_states.dtype)
            if _recompute and selective_plan is None and mm1_out_fused:
                # fused gate_up built no plan
                selective_plan = _selective_dequant_plan(
                    (_down_src,), num_tokens_per_expert, inter.shape[0], experts_module = self,
                    checkpoint_call = checkpoint_call,
                )
            if down_by_rows and _ROUTED_BASE is not None and (selective_plan if _recompute else None) is None:
                mm2_out = _ROUTED_BASE(inter, offsets, num_tokens_per_expert, source = _down_src, weight_provider = _down_provider)
            if mm2_out is None:
                mm2_out, down_lora = _moe_base_and_lora(
                    inter, offsets, _down_provider, _recompute, selective_plan if _recompute else None, down_lora,
                    _down_src, keep_slot, "down",
                )

        if down_lora is not None:
            mm2_out = mm2_out + _separated_lora_delta(inter, down_lora, offsets)

        if down_by_rows:
            routed_experts = flat_top_k[sorted_indices] if routed_experts is None else routed_experts
            mm2_out = _stashed_down_lora.add_rows(mm2_out, inter, routed_experts)

        if hasattr(self, "down_proj_bias") and self.down_proj_bias is not None:
            # Gathering by expert id avoids a D2H sync.
            sorted_expert_ids = flat_top_k[sorted_indices]
            mm2_out = _add_expert_bias(mm2_out, self.down_proj_bias, sorted_expert_ids)

    elif hasattr(self, "w2"):
        w2_base = _get_base_weight(self.w2)
        w2 = w2_base.transpose(-2, -1)
        mm2_out = _grouped_mm_with_backward_fix(inter, w2, offsets)

        if use_separated_lora and _has_lora_adapters(self.w2):
            w2_lora = _extract_lora_weights(self.w2, experts_module=self)
            if w2_lora is not None:
                lora_A, lora_B, scaling = w2_lora
                lora_A_t, lora_B_t = _pad_lora_rank_for_grouped_mm(
                    lora_A.transpose(-2, -1), lora_B.transpose(-2, -1), inter
                )
                lora_A_out = _grouped_mm_with_backward_fix(inter, lora_A_t.contiguous(), offsets)
                lora_B_t = lora_B_t.contiguous()
                lora_B_out = _grouped_mm_with_backward_fix(lora_A_out, lora_B_t, offsets)
                mm2_out = mm2_out + lora_B_out * scaling
    else:
        raise AttributeError("MoE layer must have 'down_proj' or 'w2'.")

    if _gategrad:
        # Gate grad comes from the identity; detach so the multiply does not pin Y.
        permuted_weights = permuted_weights.detach()
    else:
        flat_weights = top_k_weights.reshape(-1)
        permuted_weights = flat_weights[sorted_indices]
    if _moe_fp32_reference(self):
        permuted_weights = permuted_weights.float()

    final_hidden_states = weighted_unpermute(
        mm2_out,
        sorted_indices,
        permuted_weights,
        batch_size * sequence_length,
        top_k_index.shape[-1],
        out_dtype = hidden_states.dtype,
    )
    if final_hidden_states is None:
        mm2_out = mm2_out * permuted_weights.unsqueeze(-1)
        final_hidden_states = combine_permuted_moe_outputs(
            mm2_out,
            sorted_indices,
            batch_size * sequence_length,
            top_k_index.shape[-1],
            out_dtype = hidden_states.dtype,
        )

    if is_2d_input:
        return final_hidden_states

    return final_hidden_states.view(batch_size, sequence_length, hidden_dim)


def _experts_are_input_major(module, name, in_dim) -> bool:
    if bool(_module_flag(module, "_unsloth_grouped_mm_format", False)):
        return True
    declared = _module_flag(module, "is_transposed", None)
    if isinstance(declared, bool):
        return declared
    return getattr(module, name).shape[-1] != in_dim


TRITON_MOE_COMPUTE_DTYPE_STATS = {"cast": 0, "kept_fp32": 0}


def _triton_moe_compute_dtype(module, hidden_states):
    """bf16 for float32 activations into bf16 experts (matches autocast); float16 is left alone (overflow)."""
    if hidden_states.dtype != torch.float32:
        return hidden_states.dtype
    for name in ("gate_up_proj", "down_proj"):
        weight = getattr(module, name, None)
        if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
            return hidden_states.dtype
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1":
        return hidden_states.dtype
    keep = os.environ.get("UNSLOTH_MOE_TRITON_FP32", "0") == "1"
    # Eager only: Dynamo would recompile on every counter value.
    if not torch.compiler.is_compiling():
        TRITON_MOE_COMPUTE_DTYPE_STATS["kept_fp32" if keep else "cast"] += 1
    return hidden_states.dtype if keep else torch.bfloat16


@torch.compiler.disable
def _moe_weight_dtype_kwargs(tuner, module, name, dtype, device = None):
    """Mixed-GPU hosts need configs for the operands' CUDA device, not the current one."""
    try:
        parameters = inspect.signature(tuner).parameters
    except (TypeError, ValueError):
        return {}
    kwargs = {}
    weight = getattr(module, name, None)
    weight_dtype = getattr(weight, "dtype", None)
    if weight_dtype in (torch.float32, torch.bfloat16, torch.float16) and weight_dtype != dtype \
            and "weight_dtype" in parameters:
        kwargs["weight_dtype"] = weight_dtype
    # Older unsloth has no device argument and reads the current device.
    if device is not None and device.type == "cuda" and "device" in parameters:
        kwargs["device"] = device
    return kwargs


# tl.dot needs tile dims >= 16 and kernels assert K and N are multiples of the block size.
_TRITON_GROUPED_GEMM_DIM_MULTIPLE = 16


def _triton_grouped_gemm_dims_supported(module, hidden_dim) -> bool:
    try:
        gate_up = module.gate_up_proj
        if _experts_are_input_major(module, "gate_up_proj", hidden_dim):
            intermediate_dim = gate_up.shape[-1] // 2
        else:
            intermediate_dim = gate_up.shape[1] // 2
    except Exception:
        return True
    m = _TRITON_GROUPED_GEMM_DIM_MULTIPLE
    return hidden_dim % m == 0 and intermediate_dim % m == 0


@_assume_constant_result
def _traced_triton_moe_configs(num_experts, hidden_dim, intermediate_dim, top_k, dtype, gate_up_dtype, down_dtype, device):
    """What an eager forward_triton_grouped_gemm keeps in _unsloth_moe_configs; tuned while the first layer is traced."""
    from unsloth.kernels.moe.autotune_cache import get_or_autotune_moe_kernels

    weights = types.SimpleNamespace(
        gate_up_proj = types.SimpleNamespace(dtype = gate_up_dtype), down_proj = types.SimpleNamespace(dtype = down_dtype),
    )
    second_dim = hidden_dim // 2 if hidden_dim % 2 == 0 else hidden_dim
    configs = tuple(
        get_or_autotune_moe_kernels(
            num_experts = num_experts, hidden_dim = k, intermediate_dim = n, top_k = top_k, dtype = dtype,
            **_moe_weight_dtype_kwargs(get_or_autotune_moe_kernels, weights, name, dtype, device),
        )
        for name, k, n in (("gate_up_proj", hidden_dim, intermediate_dim), ("down_proj", intermediate_dim, second_dim))
    )
    return (intermediate_dim, *configs)


def _triton_moe_tensors_on_gpu(module, hidden_states) -> bool:
    """The backend is chosen once per process, but a call's tensors can still live off the GPU."""
    if hidden_states.device.type != "cuda":
        return False
    for name in ("gate_up_proj", "down_proj"):
        weight = getattr(module, name, None)
        if isinstance(weight, torch.Tensor) and weight.device.type != "cuda":
            return False
    return True


class _TritonGroupedGemmRecompute(torch.autograd.Function):
    """GroupedGemm for a frozen base: backward (dX only) calls weight_provider() instead of saving W."""

    @staticmethod
    def forward(ctx, X, W, weight_provider, m_sizes, gather_indices, topk, permute_x, permute_y,
                config_fwd, config_dX, is_first_gemm, addend = None):
        from unsloth.kernels.moe.grouped_gemm.interface import grouped_gemm
        ctx.weight_provider = weight_provider
        ctx.topk, ctx.permute_x, ctx.permute_y, ctx.config_dX = topk, permute_x, permute_y, config_dX
        ctx.rows = X.reshape(-1, X.shape[-1]).shape[0]
        ctx.save_for_backward(m_sizes, gather_indices)
        with torch.no_grad():
            return grouped_gemm(
                X=X, W=W, m_sizes=m_sizes, topk=topk, gather_indices=gather_indices, permute_x=permute_x,
                permute_y=permute_y, autotune=False, kernel_config_fwd=config_fwd, kernel_config_bwd_dX=config_dX,
                kernel_config_bwd_dW=None, is_first_gemm=is_first_gemm, dX_only=True,
                **({} if addend is None else {"addend": addend}),
            )

    @staticmethod
    def backward(ctx, dY):
        from unsloth.kernels.moe.grouped_gemm.interface import grouped_gemm_dX
        m_sizes, gather_indices = ctx.saved_tensors
        to_addend = None
        if len(ctx.needs_input_grad) > 11 and ctx.needs_input_grad[11]:
            to_addend = dY.index_select(0, gather_indices.view(-1)) if ctx.permute_y else dY
        if not ctx.needs_input_grad[0]:
            return (None,) * 11 + (to_addend,)
        config = {}
        c = ctx.config_dX
        if c is not None:
            config = dict(
                use_tma_load_dy=c.use_tma_load_dy, use_tma_load_w=c.use_tma_load_w, use_tma_store=c.use_tma_store,
                BLOCK_SIZE_M=c.BLOCK_SIZE_M, BLOCK_SIZE_N=c.BLOCK_SIZE_N, BLOCK_SIZE_K=c.BLOCK_SIZE_K,
                num_warps=c.num_warps, num_stages=c.num_stages,
            )
        with torch.no_grad():
            dX = grouped_gemm_dX(
                dY=dY.contiguous(), W=ctx.weight_provider(), m_sizes=m_sizes.view(-1),
                gather_indices=None if gather_indices is None else gather_indices.view(-1), topk=ctx.topk,
                permute_x=ctx.permute_x, permute_y=ctx.permute_y, autotune=False, **config,
            )
        if ctx.topk > 1 and ctx.permute_x:
            dX = dX.view(ctx.rows, ctx.topk, -1).sum(dim=1)
        return (dX,) + (None,) * 10 + (to_addend,)


def _triton_base_grouped_gemm(X, W, weight_provider, **kwargs):
    from unsloth.kernels.moe.grouped_gemm.interface import grouped_gemm
    if weight_provider is None or not torch.is_grad_enabled() or not X.requires_grad or W.requires_grad:
        return grouped_gemm(X=X, W=W, **kwargs)
    return _TritonGroupedGemmRecompute.apply(
        X, W, weight_provider, kwargs["m_sizes"], kwargs["gather_indices"], kwargs["topk"], kwargs["permute_x"],
        kwargs["permute_y"], kwargs["kernel_config_fwd"], kwargs["kernel_config_bwd_dX"], kwargs["is_first_gemm"],
        *((kwargs["addend"],) if "addend" in kwargs else ()),
    )


_GROUPED_GEMM_TAKES_ADDEND = {}


@_assume_constant_result
def _grouped_gemm_joins_lora():
    """The kernel adds the LoRA term before it rounds (newer unsloth). UNSLOTH_LORA_FIRST_PEFT=0 adds it afterwards."""
    if os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") == "0":
        return False
    from unsloth.kernels.moe.grouped_gemm.interface import grouped_gemm
    joins = _GROUPED_GEMM_TAKES_ADDEND.get(grouped_gemm)
    if joins is None:
        import inspect
        joins = _GROUPED_GEMM_TAKES_ADDEND[grouped_gemm] = "addend" in inspect.signature(grouped_gemm).parameters
    return joins


def forward_triton_grouped_gemm(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    base_providers=None,
) -> torch.Tensor:
    """Triton grouped-GEMM MoE forward; base_providers rebuild frozen stacks in backward."""
    # This Unsloth Zoo code section is licensed under AGPL3

    # moe_utils.py is copied whole into the compiled cache, so module helpers are available here.
    if not _triton_moe_tensors_on_gpu(self, hidden_states):
        return forward_native_moe_loop(self, hidden_states, top_k_index, top_k_weights)

    packed = any(is_mxfp4_expert_param(getattr(self, name, None)) for name in ("gate_up_proj", "down_proj"))
    if packed or not _triton_grouped_gemm_dims_supported(self, hidden_states.shape[-1]):
        # The raw Triton GEMM reads dense weights and has a tile limit; grouped_mm and the loop decode MXFP4.
        if _grouped_mm_supported_on(hidden_states.device):
            return forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)
        return forward_native_moe_loop(self, hidden_states, top_k_index, top_k_weights)

    from unsloth.kernels.moe.autotune_cache import get_or_autotune_moe_kernels
    from unsloth_zoo.temporary_patches.moe_weight_transpose import transpose_expert_bank

    traced = torch.compiler.is_compiling()
    if not traced and not hasattr(self, "_unsloth_moe_configs"):
        self._unsloth_moe_configs = None

    use_separated_lora = _should_use_separated_lora()

    gate_up_lora = None
    _stashed_gate_up_lora = take_moe_lora_stash(self, "gate_up_proj")
    if _stashed_gate_up_lora is not None:
        gate_up_lora = _stashed_gate_up_lora[:3]
    elif (
        use_separated_lora
        and hasattr(self, "gate_up_proj")
        and _has_lora_adapters(self.gate_up_proj)
    ):
        gate_up_lora = _extract_lora_weights(
            self.gate_up_proj, num_experts=self.num_experts
        )

    is_3d = hidden_states.dim() == 3
    if is_3d:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        num_tokens = batch_size * seq_len
        if top_k_index.dim() == 3:
            top_k_index = top_k_index.view(-1, top_k_index.shape[-1])
        if top_k_weights.dim() == 3:
            top_k_weights = top_k_weights.view(-1, top_k_weights.shape[-1])
    else:
        num_tokens, hidden_dim = hidden_states.shape

    top_k = top_k_index.shape[1]
    compute_dtype = _triton_moe_compute_dtype(self, hidden_states)
    # A float32 X would run the GEMM in float32, whose default tile does not fit L4 shared memory.
    gemm_hidden_states = hidden_states if hidden_states.dtype == compute_dtype else hidden_states.to(compute_dtype)

    # Re-select configs when dtypes or device change.
    configs_key = (
        compute_dtype,
        getattr(self.gate_up_proj, "dtype", None),
        getattr(self.down_proj, "dtype", None),
        hidden_states.device,
    )
    if not traced and getattr(self, "_unsloth_moe_configs_key", configs_key) != configs_key:
        self._unsloth_moe_configs = None

    if traced:
        # Reading or setting them on self would give a layer's first call another graph than its later ones,
        # and a checkpointed layer would then be recomputed with a graph that saves other tensors.
        input_major = _experts_are_input_major(self, "gate_up_proj", hidden_dim)
        moe_configs = _traced_triton_moe_configs(
            # index() settles a traced size: only plain numbers reach a function whose result is baked in.
            operator.index(self.num_experts), operator.index(hidden_dim),
            operator.index(self.gate_up_proj.shape[-1 if input_major else 1] // 2), operator.index(top_k), *configs_key,
        )
    elif self._unsloth_moe_configs is None:
        if _experts_are_input_major(self, "gate_up_proj", hidden_dim):
            intermediate_dim = self.gate_up_proj.shape[-1] // 2
        else:
            intermediate_dim = self.gate_up_proj.shape[1] // 2

        # The autotuner doubles intermediate_dim itself, so pass the undoubled size.
        gemm1_configs = get_or_autotune_moe_kernels(
            num_experts=self.num_experts,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            top_k=top_k,
            dtype=gemm_hidden_states.dtype,
            **_moe_weight_dtype_kwargs(
                get_or_autotune_moe_kernels, self, "gate_up_proj", gemm_hidden_states.dtype, gemm_hidden_states.device,
            ),
        )

        # Second GEMM: K = intermediate_dim, N = hidden_dim.
        gemm2_configs = get_or_autotune_moe_kernels(
            num_experts=self.num_experts,
            hidden_dim=intermediate_dim,
            intermediate_dim=hidden_dim // 2 if hidden_dim % 2 == 0 else hidden_dim,
            top_k=top_k,
            dtype=compute_dtype,
            **_moe_weight_dtype_kwargs(
                get_or_autotune_moe_kernels, self, "down_proj", compute_dtype, gemm_hidden_states.device,
            ),
        )

        self._unsloth_moe_configs = (intermediate_dim, gemm1_configs, gemm2_configs)
        self._unsloth_moe_configs_key = configs_key
        torch.cuda.empty_cache()

    intermediate_dim, gemm1_configs, gemm2_configs = moe_configs if traced else self._unsloth_moe_configs
    fwd_config_1, bwd_dX_config_1, bwd_dW_config_1 = gemm1_configs
    fwd_config_2, bwd_dX_config_2, bwd_dW_config_2 = gemm2_configs

    with torch.no_grad():
        token_counts_by_expert, gather_indices, offsets = moe_routing_sort(top_k_index, self.num_experts)

    base_providers = base_providers or {}
    w1_provider = base_providers.get("gate_up_proj")
    if _experts_are_input_major(self, "gate_up_proj", hidden_dim):
        w1 = transpose_expert_bank(self.gate_up_proj)
        if w1_provider is not None:
            w1_provider = lambda _p=w1_provider: transpose_expert_bank(_p())
    else:
        w1 = self.gate_up_proj

    # permute_x=True leaves first_gemm_output expert-sorted, so the LoRA input is gathered to match.
    addend, gate_up_lora_delta = {}, None
    if gate_up_lora is not None:
        first_weight, second_weight, scaling = gate_up_lora
        # float32 operands make torch._grouped_mm raise, which compiled code cannot fall back from.
        first_weight = first_weight.to(gemm_hidden_states.dtype)
        second_weight = second_weight.to(gemm_hidden_states.dtype)
        permuted_hidden = gather_routed_rows(gemm_hidden_states, gather_indices, top_k)
        gate_up_lora_delta = _apply_lora_grouped_mm(
            permuted_hidden,
            first_weight,
            second_weight,
            offsets,
            scaling,
            grouped_mm_func=native_moe_grouped_mm,
        )
        if gate_up_lora_delta.dtype == gemm_hidden_states.dtype and _grouped_gemm_joins_lora():
            addend["addend"] = gate_up_lora_delta
            gate_up_lora_delta = None

    first_gemm_output = _triton_base_grouped_gemm(
        X=gemm_hidden_states,
        W=w1,
        weight_provider=w1_provider,
        m_sizes=token_counts_by_expert,
        topk=top_k,
        gather_indices=gather_indices,
        permute_x=True,
        permute_y=False,
        autotune=False,
        kernel_config_fwd=fwd_config_1,
        kernel_config_bwd_dX=bwd_dX_config_1,
        kernel_config_bwd_dW=bwd_dW_config_1,
        is_first_gemm=True,
        **addend,
    )
    del addend
    if gate_up_lora_delta is not None:
        first_gemm_output = first_gemm_output + gate_up_lora_delta

    if first_gemm_output.dtype != compute_dtype:
        first_gemm_output = first_gemm_output.to(compute_dtype)

    fused_intermediate = None
    if not _uses_own_apply_gate(self):
        fused_intermediate = _fused_moe_activation(self, first_gemm_output, False, allow_gptoss = False)
    if _uses_own_apply_gate(self):
        intermediate = _apply_own_gate(self, first_gemm_output)
    elif fused_intermediate is not None:
        intermediate = fused_intermediate
    elif hasattr(self, 'act_fn') and callable(self.act_fn):
        gate, up = first_gemm_output.chunk(2, dim=-1)
        intermediate = self.act_fn(gate) * up
    else:
        intermediate = _silu_and_mul(first_gemm_output)

    down_lora = None
    _stashed_down_lora = take_moe_lora_stash(self, "down_proj")
    if _stashed_down_lora is not None:
        down_lora = _stashed_down_lora[:3]
    elif (
        use_separated_lora
        and hasattr(self, "down_proj")
        and _has_lora_adapters(self.down_proj)
    ):
        down_lora = _extract_lora_weights(self.down_proj, num_experts=self.num_experts)

    w2_provider = base_providers.get("down_proj")
    if _experts_are_input_major(self, "down_proj", intermediate.shape[-1]):
        w2 = transpose_expert_bank(self.down_proj)
        if w2_provider is not None:
            w2_provider = lambda _p=w2_provider: transpose_expert_bank(_p())
    else:
        w2 = self.down_proj

    # intermediate is already expert-sorted, so the down LoRA uses the same offsets.
    addend, lora_delta = {}, None
    if down_lora is not None:
        first_weight, second_weight, scaling = down_lora

        first_weight = first_weight.to(intermediate.dtype)
        second_weight = second_weight.to(intermediate.dtype)

        lora_delta = _apply_lora_grouped_mm(
            intermediate,
            first_weight,
            second_weight,
            offsets,
            scaling,
            grouped_mm_func=native_moe_grouped_mm
        )
        if lora_delta.dtype == intermediate.dtype and _grouped_gemm_joins_lora():
            addend["addend"] = lora_delta
            lora_delta = None

    second_gemm_output = _triton_base_grouped_gemm(
        X=intermediate,
        W=w2,
        weight_provider=w2_provider,
        m_sizes=token_counts_by_expert,
        topk=top_k,
        gather_indices=gather_indices,
        permute_x=False,
        permute_y=True,
        autotune=False,
        kernel_config_fwd=fwd_config_2,
        kernel_config_bwd_dX=bwd_dX_config_2,
        kernel_config_bwd_dW=bwd_dW_config_2,
        is_first_gemm=False,
        **addend,
    )
    del addend

    if lora_delta is not None:
        # second_gemm_output is in token order but lora_delta is expert-sorted, so scatter it with index_add_.
        if lora_delta.dtype == second_gemm_output.dtype:
            second_gemm_output.index_add_(0, gather_indices, lora_delta)
        else:
            # index_add_ requires matching dtypes.
            promoted = torch.promote_types(second_gemm_output.dtype, lora_delta.dtype)
            second_gemm_output = second_gemm_output.to(promoted).index_add(
                0, gather_indices, lora_delta.to(promoted)
            )

    # (num_tokens, top_k, hidden) -> (num_tokens, hidden)
    if _moe_fp32_reference(self):
        final_hidden_states = (
            second_gemm_output.view(num_tokens, top_k, hidden_dim).float()
            * top_k_weights.float()[..., None]
        ).sum(dim=1).to(hidden_states.dtype)
    else:
        top_k_weights_casted = top_k_weights.to(hidden_states.dtype)
        final_hidden_states = (
            second_gemm_output.view(num_tokens, top_k, hidden_dim)
            * top_k_weights_casted[..., None]
        )
        # CUDA autocast runs sum in float32; transformers' experts return the activation dtype.
        final_hidden_states = final_hidden_states.sum(dim=1).to(final_hidden_states.dtype)

    if is_3d:
        final_hidden_states = final_hidden_states.view(batch_size, seq_len, hidden_dim)

    return final_hidden_states


def _loop_linear(rows, weight, lora, place):
    """rows @ weight.T plus the expert's LoRA. The product starts from the LoRA term: added to the rounded product, a
    small LoRA is rounded away in bf16."""
    if lora is None:
        return F.linear(rows, weight)
    first, second, scaling = lora
    delta = ((rows @ first[place]) @ second[place]) * scaling
    if rows.dtype != torch.bfloat16 or delta.dtype != rows.dtype or os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") == "0":
        return F.linear(rows, weight) + delta
    return torch.addmm(delta, rows, weight.T)


def _loop_lora(lora, routed, every, device):
    # This Unsloth Zoo code section is licensed under AGPL3
    # One expert reads as a plain matrix; from about a third of the experts on, whole stacks are used.
    if hasattr(lora, "factors") and 1 < len(routed) <= len(every) // 3:
        return lora.factors(torch.tensor(routed, device = device)), {e: place for place, e in enumerate(routed)}
    return lora[:3], every


@torch.compiler.disable
def forward_native_moe_loop(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    # This Unsloth Zoo code section is licensed under AGPL3
    fp32_reference = _moe_fp32_reference(self)
    final_hidden_states = torch.zeros_like(
        hidden_states, dtype = torch.float32 if fp32_reference else hidden_states.dtype
    )
    # Stable sort keeps torch.where(one_hot)'s (slot, token) row order: bit-identical results.
    with torch.no_grad():
        n_tokens = top_k_index.shape[0]
        slot_major = top_k_index.t().reshape(-1)   # position = top_k_pos * n_tokens + token
        expert_counts, order, _ = moe_routing_sort(slot_major, self.num_experts)
        routed_token_idx = order % n_tokens
        routed_top_k_pos = order // n_tokens
        expert_counts = expert_counts.tolist()

    every = range(self.num_experts)
    routed = [e for e in every if expert_counts[e]]

    use_separated_lora = _should_use_separated_lora()

    gate_up_lora = take_moe_lora_stash(self, "gate_up_proj")
    gate_up_at = every
    if gate_up_lora is not None:
        gate_up_lora, gate_up_at = _loop_lora(gate_up_lora, routed, every, hidden_states.device)
    elif (
        use_separated_lora
        and hasattr(self, "gate_up_proj")
        and _has_lora_adapters(self.gate_up_proj)
    ):
        gate_up_lora = _extract_lora_weights(
            self.gate_up_proj, num_experts=self.num_experts, experts_module=self
        )
    if gate_up_lora is not None:
        _gate_up_first, _gate_up_second, _gate_up_scaling = gate_up_lora
        gate_up_lora = (
            _gate_up_first.to(hidden_states.dtype),
            _gate_up_second.to(hidden_states.dtype),
            _gate_up_scaling,
        )

    down_lora = take_moe_lora_stash(self, "down_proj")
    down_at = every
    if down_lora is not None:
        down_lora, down_at = _loop_lora(down_lora, routed, every, hidden_states.device)
    elif (
        use_separated_lora
        and hasattr(self, "down_proj")
        and _has_lora_adapters(self.down_proj)
    ):
        down_lora = _extract_lora_weights(
            self.down_proj, num_experts=self.num_experts, experts_module=self
        )
    if down_lora is not None:
        _down_first, _down_second, _down_scaling = down_lora
        down_lora = (
            _down_first.to(hidden_states.dtype),
            _down_second.to(hidden_states.dtype),
            _down_scaling,
        )

    # A declared (E, in, out) layout wins over the shape test, which a square stack defeats.
    grouped_mm_format = bool(_module_flag(self, "_unsloth_grouped_mm_format", False)) or (
        _module_flag(self, "is_transposed", None) is True
    )

    # Interleaved storage is a layout flag, separate from GPT-OSS's clamped swiglu activation.
    interleaved = _gate_up_is_interleaved(self)
    is_gpt_oss = "GptOssExperts" in self.__class__.__name__
    own_apply_gate = _uses_own_apply_gate(self)

    row_end = 0
    for expert_idx, count in enumerate(expert_counts):
        row_start, row_end = row_end, row_end + count
        if count == 0:
            continue
        token_idx = routed_token_idx[row_start:row_end]
        top_k_pos = routed_top_k_pos[row_start:row_end]
        current_state = hidden_states[token_idx]

        if hasattr(self, "gate_up_proj"):
            gate_up_weight = _loop_expert_weight(self.gate_up_proj, expert_idx, current_state.dtype)
            if grouped_mm_format or gate_up_weight.shape[-1] != current_state.shape[-1]:
                gate_up_weight = gate_up_weight.T
            gate_up = _loop_linear(
                current_state, gate_up_weight, gate_up_lora, None if gate_up_lora is None else gate_up_at[expert_idx],
            )
            gate_up_bias = getattr(self, "gate_up_proj_bias", None)
            if gate_up_bias is not None:
                gate_up = gate_up + gate_up_bias[expert_idx].to(gate_up.dtype)
            if interleaved:
                gate = gate_up[..., ::2]
                up = gate_up[..., 1::2]
            else:
                gate, up = gate_up.chunk(2, dim=-1)
        else:
            gate = F.linear(current_state, self.w1[expert_idx])
            up = F.linear(current_state, self.w3[expert_idx])
            gate_up = None

        if own_apply_gate:
            current_hidden_states = _apply_own_gate(
                self, gate_up if gate_up is not None else torch.cat((gate, up), dim=-1)
            )
        elif is_gpt_oss:
            limit = getattr(self, "limit", 7.0)
            alpha = getattr(self, "alpha", 1.702)
            gate = gate.clamp(min=None, max=limit)
            up = up.clamp(min=-limit, max=limit)
            current_hidden_states = (up + 1.0) * (gate * torch.sigmoid(gate * alpha))
        elif hasattr(self, "act_fn") and callable(self.act_fn):
            current_hidden_states = self.act_fn(gate) * up
        else:
            current_hidden_states = F.silu(gate) * up

        if hasattr(self, "down_proj"):
            down_weight = _loop_expert_weight(self.down_proj, expert_idx, current_hidden_states.dtype)
            if grouped_mm_format or down_weight.shape[-1] != current_hidden_states.shape[-1]:
                down_weight = down_weight.T
            down = _loop_linear(
                current_hidden_states, down_weight, down_lora, None if down_lora is None else down_at[expert_idx],
            )
            down_bias = getattr(self, "down_proj_bias", None)
            if down_bias is not None:
                down = down + down_bias[expert_idx].to(down.dtype)
            current_hidden_states = down
        else:
            current_hidden_states = F.linear(current_hidden_states, self.w2[expert_idx])

        routing_weights = top_k_weights[token_idx, top_k_pos, None]
        if fp32_reference:
            current_hidden_states = current_hidden_states.float()
            routing_weights = routing_weights.float()
        current_hidden_states = current_hidden_states * routing_weights

        final_hidden_states.index_add_(
            0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
        )

    return final_hidden_states.to(hidden_states.dtype) if fp32_reference else final_hidden_states


# Absolute imports: the copy of this file in the compile cache runs outside the package.
try:
    from unsloth_zoo.temporary_patches.moe_routed_lora import routed_base_fp32 as _ROUTED_BASE, routed_lora_add as _ROUTED_LORA_ADD
except Exception:
    _ROUTED_BASE = _ROUTED_LORA_ADD = None

try:
    from unsloth_zoo.temporary_patches.moe_frozen_experts import frozen_experts as _FROZEN_EXPERTS
except Exception:
    _FROZEN_EXPERTS = None
