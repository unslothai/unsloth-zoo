# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch
import os
import re
import ast
import copy
import functools
import importlib
import math

__all__ = [
    "patch_compiling_bitsandbytes",
    "patch_layernorm",
    "patch_torch_compile",
    "stop_compiling_weak_dictionary_writes",
    "patch_model_and_tokenizer",
    "patch_compiled_autograd",
]

from .compiler import UNSLOTH_COMPILE_LOCATION
from .device_type import DEVICE_TYPE
from ._gc_passes import collect_garbage
from .utils import _get_dtype, Version
from .hf_utils import dtype_from_config, set_dtype_in_config, HAS_TORCH_DTYPE

# Read by unsloth: True means fused 4-bit expert stacks (bare Params4bit) get the compute dtype.
BARE_PARAMS4BIT_COMPUTE_DTYPE = True

def patch_compiling_bitsandbytes():
    # All Unsloth Zoo code licensed under LGPLv3
    os.environ["UNSLOTH_PATCHED"] = "1"

    import bitsandbytes
    if Version(bitsandbytes.__version__) >= Version("0.46.0"):
        if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
            print("Unsloth: Bitsandbytes >= 0.46.0 supports torch.compile - enabling.")
    else:
        if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
            print("Unsloth: Bitsandbytes < 0.46.0 does not support torch.compile - disabling.")
        for x in ["bitsandbytes.nn.modules", "peft.tuners.lora.bnb",]:
            try:
                module = importlib.import_module(x)
            except ImportError as e:
                # Install hint only for absent packages; other ImportErrors re-raise as-is.
                missing = getattr(e, "name", "") or ""
                target_missing = isinstance(e, ModuleNotFoundError) and missing and (
                    x == missing or x.startswith(missing + ".")
                )
                if not target_missing:
                    raise
                if x.startswith("peft"):
                    raise ImportError(
                        "Unsloth: Please install peft via `pip install peft`"
                    ) from e
                if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
                    print(f"Unsloth: Skipping {x} - module not found: {e}")
                continue
            for fx in dir(module):
                try: layer = getattr(module, fx)
                except Exception: continue
                if not hasattr(layer, "forward"): continue
                if hasattr(layer.forward, "__wrapped__"): continue
                layer.forward = torch._disable_dynamo(layer.forward)
        pass
    pass

    return
pass


def patch_layernorm(fast_layernorm):
    # All Unsloth Zoo code licensed under LGPLv3
    import torch.nn
    if torch.nn.LayerNorm.__name__ != "Unsloth_LayerNorm":
        os.environ["UNSLOTH_PATCHED"] = "1"

        from torch.nn import LayerNorm
        class Unsloth_LayerNorm(LayerNorm):
            def forward(self, X):
                return fast_layernorm(self, X)
        pass

        torch.nn.LayerNorm = Unsloth_LayerNorm
    return
pass


_WEAK_DICTIONARY_WRITERS = (
    ("WeakKeyDictionary",   "__setitem__"),
    ("WeakKeyDictionary",   "__delitem__"),
    ("WeakValueDictionary", "__setitem__"),
    ("WeakValueDictionary", "__delitem__"),
)


def stop_compiling_weak_dictionary_writes():
    """Checkpointing's weak-dictionary writes can exhaust recompile_limit, and its recomputation then asserts."""
    try:
        import weakref
        from torch._dynamo.eval_frame import skip_code
    except Exception:
        return 0
    marked = 0
    for owner_name, method_name in _WEAK_DICTIONARY_WRITERS:
        owner = getattr(weakref, owner_name, None)
        method = getattr(owner, method_name, None)
        code = getattr(method, "__code__", None)
        if code is None:
            continue
        try:
            skip_code(code)
        except Exception:
            continue
        marked += 1
    return marked


def patch_dynamo_cleanup_hook_shutdown():
    # CleanupHook.__call__ can run at interpreter exit, after the global _cleanup_owners is None.
    try:
        import torch._dynamo.utils as dynamo_utils
    except Exception:
        return
    hook_class = getattr(dynamo_utils, "CleanupHook", None)
    if hook_class is None or not hasattr(dynamo_utils, "_cleanup_owners"):
        return
    original_call = hook_class.__call__
    if getattr(original_call, "_unsloth_shutdown_safe", False):
        return
    # Bind the module dict itself: it outlives the wipe of its values.
    dynamo_globals = dynamo_utils.__dict__

    def __call__(self, *args, _original_call = original_call, _globals = dynamo_globals):
        if _globals.get("_cleanup_owners") is None:
            return None
        return _original_call(self, *args)
    __call__._unsloth_shutdown_safe = True
    hook_class.__call__ = __call__
pass


def _drop_inductor_cache_dir_in_compile_location():
    """Unset TORCHINDUCTOR_CACHE_DIR only when empty or the compiled cache folder; keep user / Studio dirs."""
    value = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not value:
        # torch resolves "" to the CWD or fails os.makedirs("").
        os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        return
    candidates = (UNSLOTH_COMPILE_LOCATION, os.environ.get("UNSLOTH_COMPILE_LOCATION"))
    try:
        current = os.path.normcase(os.path.realpath(value))
        compile_folders = {os.path.normcase(os.path.realpath(x)) for x in candidates if x}
    except Exception:
        return
    if current in compile_folders:
        os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
pass


def use_one_triton_cache_dir():
    """Use Triton's own cache folder: torch would pick the temp folder, where kernels are lost on reboot."""
    if "TRITON_CACHE_DIR" in os.environ or os.environ.get("UNSLOTH_ONE_TRITON_CACHE", "1").strip() == "0":
        return False
    path = os.path.join(os.environ.get("TRITON_HOME") or os.path.expanduser("~"), ".triton", "cache")
    try:
        import tempfile

        os.makedirs(path, exist_ok = True)
        with tempfile.TemporaryFile(dir = path):
            pass
        # Triton loads the launchers it builds from here with dlopen.
        if hasattr(os, "ST_NOEXEC") and os.statvfs(path).f_flag & os.ST_NOEXEC:
            return False
    except OSError:
        return False
    os.environ["TRITON_CACHE_DIR"] = path
    return True
pass


_ALLOW_CUSTOM_AUTOGRAD_ENV = "TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD"


def allow_custom_autograd_functions_in_aot_cache():
    """Custom autograd.Functions bypass the AOTAutograd cache; safe to allow, as dynamo traces them into the key."""
    if _ALLOW_CUSTOM_AUTOGRAD_ENV in os.environ:
        return False
    try:
        import torch._functorch.config as functorch_config
    except Exception:
        return False
    name = "autograd_cache_allow_custom_autograd_functions"
    if not hasattr(functorch_config, name):
        return False
    try:
        # torch >= 2.12 keeps config per thread; checkpoint recomputes compile on autograd's thread.
        from unsloth_zoo.torch_config import set_torch_config
        set_torch_config(functorch_config, name, True)
    except Exception:
        try:
            setattr(functorch_config, name, True)
        except Exception:
            return False
    return getattr(functorch_config, name, False) is True
pass


_CACHEABLE_GRAPH_FUNCTIONS = ("unsloth.import_fixes._sdpa_math_only", "unsloth.import_fixes._sdpa_without_cudnn")


def allow_sdpa_guards_in_aot_cache():
    """Declare our SDPA guards cacheable; the value digests the guard file and SDPA switches, so edits miss."""
    if os.environ.get("UNSLOTH_CACHE_SDPA_GUARDS", "1").strip() == "0":
        return False
    import sys
    fixes = sys.modules.get("unsloth.import_fixes")
    if fixes is None:
        return False
    try:
        import hashlib

        import torch._inductor.config as inductor_config
        from unsloth_zoo.torch_config import set_torch_config

        marked = dict(inductor_config.unsafe_marked_cacheable_functions)
        with open(fixes.__file__, "rb") as file:
            digest = hashlib.sha256(file.read())
        switches = sorted((k, v) for k, v in os.environ.items() if k.startswith("UNSLOTH_") and "SDPA" in k)
        digest.update(repr((sys.platform, switches)).encode())
        for name in _CACHEABLE_GRAPH_FUNCTIONS:
            marked.setdefault(name, digest.hexdigest())
        set_torch_config(inductor_config, "unsafe_marked_cacheable_functions", marked)
    except Exception:
        return False
    return True
pass


_DEBUG_ENV_SAVED = {}


def _set_debug_env(name, value):
    import os
    if name not in _DEBUG_ENV_SAVED:
        _DEBUG_ENV_SAVED[name] = os.environ.get(name)
    os.environ[name] = value


def _restore_debug_env(name):
    import os
    if name not in _DEBUG_ENV_SAVED:
        return
    previous = _DEBUG_ENV_SAVED.pop(name)
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous


def patch_torch_compile(debug = False, O3 = False, ignore_errors = True):
    # All Unsloth Zoo code licensed under LGPLv3
    assert(type(debug) is bool)
    assert(type(O3)    is bool)
    import os, logging
    patch_dynamo_cleanup_hook_shutdown()
    # config.memory_planning = True below can fail on Inductor's own pool op without this.
    from unsloth_zoo.temporary_patches.common import allow_inductor_pool_aliasing
    allow_inductor_pool_aliasing()
    use_one_triton_cache_dir()
    from unsloth_zoo.faster_tracing import patch_faster_tracing
    patch_faster_tracing()
    from unsloth_zoo.fake_tensor_kinds import patch_fake_tensor_kinds
    patch_fake_tensor_kinds()

    if debug:
        DEBUGGING = " with debugging"
        _set_debug_env("TORCHDYNAMO_VERBOSE", "1")
        _set_debug_env("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        torch._logging.set_logs(
            dynamo = logging.WARN,
            inductor = logging.WARN,
            graph_breaks = True,
            recompiles = True,
            recompiles_verbose = True,
            compiled_autograd_verbose = False, # Produces too much code
            aot_joint_graph = False,
            aot_graphs = False,
            perf_hints = True,
        )
        torch._dynamo.config.verbose = True
    else:
        DEBUGGING = ""
        _restore_debug_env("TORCHDYNAMO_VERBOSE")
        # Keep _gpu_init's forcing: Inductor's compile workers cannot enumerate a cgroup pinned GPU.
        if os.environ.get("UNSLOTH_FORCE_SINGLE_COMPILE_WORKER", "0") != "1":
            import sys
            from unsloth_zoo.temporary_patches.common import requested_compile_threads
            requested = None if sys.platform == "win32" else requested_compile_threads()
            if requested is None:
                os.environ.pop("TORCHINDUCTOR_COMPILE_THREADS", None)
            else:
                os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(requested)
                import torch._inductor.config as inductor_config
                from unsloth_zoo.torch_config import set_torch_config
                set_torch_config(inductor_config, "compile_threads", requested)
        _restore_debug_env("TORCHINDUCTOR_FORCE_DISABLE_CACHES")
        if not os.environ.get("TORCH_LOGS", "").strip():
            torch._logging.set_logs(all = logging.CRITICAL)
        if os.environ.get("TORCHDYNAMO_VERBOSE", "0").strip().lower() in ("", "0", "false"):
            torch._dynamo.config.verbose = False
    pass
    try:
        print(f"🦥 Unsloth Zoo will now patch everything{DEBUGGING} to make training faster!")
    except:
        print(f"Unsloth Zoo will now patch everything{DEBUGGING} to make training faster!")
    pass

    os.environ["UNSLOTH_PATCHED"] = "1"
    # No TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE: it needs Redis.
    # https://pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html
    # https://dev-discuss.pytorch.org/t/impact-of-multithreading-and-local-caching-on-torch-compile/2498/3
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    # Duplicate functions break hashing if Inductor's cache shares the compiled cache folder.
    _drop_inductor_cache_dir_in_compile_location()

    # https://github.com/sayakpaul/diffusers-torchao?tab=readme-ov-file#things-to-keep-in-mind-when-benchmarking
    os.environ.setdefault("ENABLE_AOT_AUTOGRAD_CACHE", "1")
    # torch >= 2.12 reads this name, not ENABLE_AOT_AUTOGRAD_CACHE.
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    allow_sdpa_guards_in_aot_cache()
    allow_custom_autograd_functions_in_aot_cache()
    from unsloth_zoo.inductor_libdevice_order import patch_libdevice_before_lookup
    patch_libdevice_before_lookup()

    torch_compile_arguments = [
        f"config.debug = {debug}",
        "config.dce = True",
        "config.memory_planning = True",
        # A 'combined' memory pool causes recompiles for dynamic shapes.
        "config.memory_pool = 'none'",
        "config.efficient_conv_bn_eval_fx_passes = True", # Reduces stability a little bit
        "config.dynamic_scale_rblock = True",
        # No reorder_for_compute_comm_overlap: it errors on non multi GPU systems.
        f"config.max_autotune = {O3}",
        f"config.max_autotune_pointwise = {O3}",
        # Speeds up cold start; O3 max_autotune_pointwise still tunes.
        "config.triton.autotune_pointwise = False",
        f"config.max_autotune_gemm = False",
        "config.max_autotune_gemm_backends = 'ATEN,TRITON,CPP'",
        "config.autotune_fallback_to_aten = True",
        # No autotune_multi_device: it int()-parses CUDA_VISIBLE_DEVICES, so UUID / MIG masks raise.
        f"config.coordinate_descent_tuning = {O3}",
        f"config.aggressive_fusion = {O3}", # Changes results
        # No combo_kernels: it makes everything slower.
        "config.freezing = False", # Only useful for inference
        # No emulate_precision_casts: TypeError on torch 2.6.
        # torch.compile manual: https://docs.google.com/document/d/1y5CRfMLdwEoF1nTk9q8qEu1mgMUuUtvhklPKJ2emLU8
    ]
    torch_dynamo_arguments = [
        "config.accumulated_cache_size_limit = 1024",
        f"config.suppress_errors = {not debug and ignore_errors}",
        f"config.do_not_emit_runtime_asserts = {not debug}",
        "config.inline_inbuilt_nn_modules = True", # Torch 2.5 Regional recompilation
        "config.numpy_default_float = 'float32'",
        # Fails for Gemma: https://pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html
        "config.compiled_autograd = False",
        "config.recompile_limit = 1024", # Past this limit it runs eager
        "config.cache_size_limit = 1024",
        # fail_on_recompile_limit_hit cannot be used in tandem with suppress_errors.
        "config.allow_unspec_int_on_nn_module = True",
        f"config.optimize_ddp = {not debug}", # Can error out, so disabled in debug
        # Captures .item() and int(tensor)
        "config.capture_scalar_outputs = True",
        "config.capture_dynamic_output_shape_ops = True",
    ]
    if not debug and ignore_errors:
        # Have to explicitly set it!
        torch._dynamo.config.suppress_errors = True
    pass
    _log_skips = debug or os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"
    from unsloth_zoo.log import logger
    def _is_deprecated(config, argument):
        _key = argument.split("=", 1)[0].strip()[len("config."):]
        return getattr(getattr(config, "_config", {}).get(_key), "deprecated", False)
    import torch._inductor.config as config
    for _try_compile_argument in torch_compile_arguments:
        if _is_deprecated(config, _try_compile_argument): continue
        try:    exec(_try_compile_argument)
        except Exception as _error:
            if _log_skips: logger.warning(f"Unsloth: Skipped Inductor `{_try_compile_argument}` on torch {torch.__version__}: {_error!r}")
    pass
    import torch._dynamo.config as config
    for _try_dynamo_argument in torch_dynamo_arguments:
        # Torch 2.13 deprecates inline_inbuilt_nn_modules and warns on every write.
        if _is_deprecated(config, _try_dynamo_argument): continue
        try:    exec(_try_dynamo_argument)
        except Exception as _error:
            if _log_skips: logger.warning(f"Unsloth: Skipped Dynamo `{_try_dynamo_argument}` on torch {torch.__version__}: {_error!r}")
    pass
    # Must run after the writes above.
    from unsloth_zoo.temporary_patches.common import apply_inductor_correctness_workarounds
    apply_inductor_correctness_workarounds()
    from unsloth_zoo.inductor_partition_outputs import patch_inductor_partition_outputs
    patch_inductor_partition_outputs()  # memory_planning, turned on above, is wrong for graphs in pieces without it
    # Must happen before anything compiles.
    stop_compiling_weak_dictionary_writes()
pass

def get_model(model):
    found_layers = False
    x = model
    while True:
        if hasattr(x, "layers"):
            found_layers = True
            break
        elif hasattr(x, "model"):
            x = x.model
        elif hasattr(x, "base_model") and x.base_model !=x:
            # On some VLMs base_model is the model itself, which would loop forever.
            x = x.base_model
        elif hasattr(x, "language_model"):
            x = x.language_model
        else:
            break
    pass
    return x, found_layers
pass


def _execution_device_for_meta_layer(module):
    """The hook's execution_device can itself be meta mid-build, so only a real device is returned."""
    for hook in _iter_accelerate_hooks(getattr(module, "_hf_hook", None)):
        execution_device = getattr(hook, "execution_device", None)
        if execution_device is None:
            continue
        try:
            device = torch.device(execution_device)
        except (RuntimeError, TypeError, ValueError):
            continue
        if device.type != "meta":
            return device
    return None


def _iter_accelerate_hooks(hook, _depth = 0):
    """accelerate chains hooks, and its SequentialHook wrapper has no execution_device of its own."""
    if hook is None or _depth > 8:
        return
    yield hook
    for nested in getattr(hook, "hooks", ()) or ():
        yield from _iter_accelerate_hooks(nested, _depth + 1)


def verify_and_set_device(module,):
    """CPU has index None, so the device type is published; `or 0` would move activations to cuda:0."""
    set_of_devices = set(x.device for x in module.parameters())
    if len(set_of_devices) > 1:
        raise ValueError(f"Unsloth: All parameters of {module} should be on the same device")
    device = set_of_devices.pop()
    if device.type == "meta":
        device = _execution_device_for_meta_layer(module)
        if device is None:
            # Clear a stale pair: a layer moved back must not keep describing where it was.
            for name in ("_per_layer_device", "_per_layer_device_index"):
                module.__dict__.pop(name, None)
            return
    module._per_layer_device = device
    module._per_layer_device_index = (
        device.index if device.index is not None else device.type
    )
pass

def patch_to_dict():
    from functools import wraps
    try:
        from transformers.configuration_utils import PreTrainedConfig
        PretrainedConfig = PreTrainedConfig
    except:
        from transformers.configuration_utils import PretrainedConfig

    from .hf_utils import _normalize_dict_dtypes
    original_to_dict = PretrainedConfig.to_dict
    original_to_diff_dict = PretrainedConfig.to_diff_dict

    @wraps(original_to_dict)
    def wrapped_to_dict(self, *args, **kwargs):
        result = original_to_dict(self, *args, **kwargs)
        return _normalize_dict_dtypes(result)

    @wraps(original_to_diff_dict)
    def wrapped_to_diff_dict(self, *args, **kwargs):
        result = original_to_diff_dict(self, *args, **kwargs)
        return _normalize_dict_dtypes(result)

    wrapped_to_diff_dict._unsloth_patched = True
    if not getattr(original_to_diff_dict, "_unsloth_patched", False):
        setattr(PretrainedConfig, "to_diff_dict", wrapped_to_diff_dict)
    pass

    wrapped_to_dict._unsloth_patched = True
    if not getattr(original_to_dict, "_unsloth_patched", False):
        setattr(PretrainedConfig, "to_dict", wrapped_to_dict)
pass

# From this size, casts avoid `.to()` holding two copies on the device.
_FORCED_FLOAT32_STAGE_BYTES = 256 * 1024 ** 2
_FORCED_FLOAT32_CHUNK_BYTES = 64 * 1024 ** 2


def _storage_is_private(tensor):
    """True when no alias could read the rewritten bytes as the old dtype; False if unknown."""
    use_count = getattr(torch._C, "_storage_Use_Count", None)
    if use_count is None:
        return False
    try:
        probe = torch.nn.Parameter(torch.empty(1, dtype = tensor.dtype, device = tensor.device))
        baseline = use_count(probe.untyped_storage()._cdata)
        return use_count(tensor.untyped_storage()._cdata) <= baseline
    except Exception:
        return False


def _cast_in_place_same_size(param, dtype):
    """Each chunk is read before it is overwritten, so values equal `.to(dtype)`."""
    src = param.data.view(-1)
    dst = src.view(dtype)
    step = max(1, _FORCED_FLOAT32_CHUNK_BYTES // src.element_size())
    with torch.no_grad():
        for start in range(0, src.numel(), step):
            dst[start : start + step].copy_(src[start : start + step].to(dtype))
    param.data = param.data.view(dtype)


def _cast_via_host_chunked(param, dtype):
    """The host peak is the new tensor plus one chunk."""
    device = param.device
    src = param.data
    staged = torch.empty(src.shape, dtype = dtype, device = "cpu")
    flat_src, flat_dst = src.reshape(-1), staged.view(-1)
    step = max(1, _FORCED_FLOAT32_CHUNK_BYTES // max(src.element_size(), staged.element_size()))
    for start in range(0, flat_src.numel(), step):
        flat_dst[start : start + step].copy_(flat_src[start : start + step])
    del flat_src, src
    param.data = torch.empty(0, dtype = dtype, device = device)
    param.data = staged.to(device, non_blocking = False)
    del staged


def _cast_large_param(param, dtype):
    new_bytes = param.numel() * torch.empty(0, dtype = dtype).element_size()
    try:
        free, _ = torch.cuda.mem_get_info(param.device)
    except Exception:
        free = 0
    # The host path needs no device memory, so it is the fallback when not even a chunk fits.
    if (
        free >= _FORCED_FLOAT32_CHUNK_BYTES
        and param.element_size() == torch.empty(0, dtype = dtype).element_size()
        and param.data.is_contiguous()
        and _storage_is_private(param)
    ):
        return _cast_in_place_same_size(param, dtype)
    if free >= new_bytes + _FORCED_FLOAT32_CHUNK_BYTES:
        param.data = param.data.to(dtype)
        return
    return _cast_via_host_chunked(param, dtype)


def _storage_free(t):
    # pipeline_sharded_loading stand-in: one element expanded.
    return t.dim() > 0 and t.numel() > 1 and not any(t.stride())


def _cast_data(t, dtype):
    if t.dtype == dtype:
        return
    if _storage_free(t) and t.is_floating_point():
        scalar = t.data.as_strided((), (), t.data.storage_offset())
        t.data = scalar.to(dtype).expand(t.shape)
    else:
        t.data = t.data.to(dtype)


def _cast_storage_free(module, dtype):
    for t in list(module.parameters()) + list(module.buffers()):
        if _storage_free(t) and t.is_floating_point():
            _cast_data(t, dtype)


def _module_to(module, dtype):
    _cast_storage_free(module, dtype)
    module.to(dtype)


def _bounded_cast_module(module, dtype):
    """`.to("cpu", dtype=...)` would hold two full copies of a large parameter on the host."""
    _cast_storage_free(module, dtype)
    for param in module.parameters(recurse = False):
        if (
            param.dtype.is_floating_point
            and param.dtype != dtype
            and param.device.type == "cuda"
            and param.numel() * param.element_size() >= _FORCED_FLOAT32_STAGE_BYTES
        ):
            _cast_large_param(param, dtype)
    module.to(dtype)


# Kept for tests/test_forced_float32_cast_peak.py.
_stage_cast_for_test = _bounded_cast_module


def _attach_tower_input_hooks(model):
    try:
        from .device_map_planner import attach_tower_input_hooks
        attach_tower_input_hooks(model)
    except Exception:
        pass


def _swap_height_and_width(module, args, kwargs):
    # Not in-place: the tower reuses its grid after this.
    if len(args) > 1: return (args[0], args[1][:, [0, 2, 1]], *args[2:]), kwargs
    if kwargs.get("grid_thw") is not None: return args, {**kwargs, "grid_thw": kwargs["grid_thw"][:, [0, 2, 1]]}


def _use_muse_position_order(embedder, ij):
    """Muse Glimmer 1.0 looks up positions as (width, height), 1.5 as (height, width)."""
    if os.environ.get("UNSLOTH_MUSE_IJ_POSITIONS", "1") == "0": return
    if _swap_height_and_width in embedder._forward_pre_hooks.values(): return
    import inspect
    try: source = inspect.getsource(type(embedder).forward)
    except (OSError, TypeError): return
    # Neither text is in a version which reads the flag itself.
    wrong = "[:, [0, 2, 1]]," if ij else ","
    if re.search(r"_indices_and_weights\(\s*grid_thw" + re.escape(wrong), source):
        embedder.register_forward_pre_hook(_swap_height_and_width, with_kwargs = True)


def _protect_muse_glimmer_vision(model):
    if getattr(getattr(model, "config", None), "model_type", None) != "muse_glimmer":
        return
    tower = getattr(getattr(model, "model", model), "vision_tower", None)
    embedder = getattr(tower, "patch_embedder", None)
    has_ij = getattr(embedder, "use_ij_pos_encoding", None)
    if has_ij is None:
        has_ij = bool(getattr(getattr(embedder, "config", None), "use_ij_pos_encoding", False))
        if embedder is not None: _use_muse_position_order(embedder, has_ij)
    if not has_ij:
        return
    projection = tower.layers[-1].mlp.fc2
    if projection.weight.dtype != torch.float16:
        return

    # Muse 1.5 exceeds FP16 range before the last residual and post-norm.
    project = projection.float().forward

    def project_fp32(input):
        with torch.autocast(input.device.type, enabled = False):
            return project(input.float())

    projection.forward = project_fp32
    tower.ln_post.float().register_forward_hook(lambda module, args, output: output.half())


def _muse_video_pool(owner, config = None):
    """Muse Glimmer 1.5 averages 2 x 2 patches of each video frame: `video_compression_ratio` = 4."""
    if os.environ.get("UNSLOTH_MUSE_VIDEO_COMPRESSION", "1") == "0" or hasattr(owner, "_unsloth_whole_frames"): return 1
    return math.isqrt(getattr(owner if config is None else config, "video_compression_ratio", None) or 1)


def _restore_muse_video_processor(cls, state):
    # A data loader worker that starts as a new process has the unchanged classes.
    _patch_muse_video_processor()
    video = cls.__new__(cls)
    video.__dict__.update(state)
    return video


def _patch_muse_video_processor():
    from transformers.models.muse_glimmer.processing_muse_glimmer import MuseGlimmerProcessor as processor
    from transformers.models.muse_glimmer.video_processing_muse_glimmer import MuseGlimmerVideoProcessor as video
    resize, replace = video.resize, processor.replace_video_token
    if hasattr(video, "video_compression_ratio") or hasattr(resize, "__wrapped__"): return

    @functools.wraps(resize)
    def resize_video(self, videos, *args, **kwargs):
        kwargs["merge_size"] *= _muse_video_pool(self)
        return resize(self, videos, *args, **kwargs)

    @functools.wraps(replace)
    def replace_video_token(self, video_inputs, video_idx, **kwargs):
        pool = _muse_video_pool(self.video_processor)
        if pool > 1:
            grid = copy.deepcopy(video_inputs["video_grid_thw"])
            grid[:, 1:] //= pool
            video_inputs = {**video_inputs, "video_grid_thw": grid}
        return replace(self, video_inputs, video_idx, **kwargs)

    video.resize, processor.replace_video_token = resize_video, replace_video_token
    video.__reduce__ = lambda self: (_restore_muse_video_processor, (type(self), self.__dict__))


def _pool_muse_video(features, grid_thw, merge, pool):
    """The vision tower returns merge x merge patches per row: average pool x pool patches, then merge again."""
    dim, out = features.shape[-1] // merge**2, []
    sizes = [t * h * w // merge**2 for t, h, w in grid_thw.tolist()]
    for x, (t, h, w) in zip(features.split(sizes), grid_thw.tolist()):
        h, h_rest = divmod(h, merge * pool); w, w_rest = divmod(w, merge * pool)
        if h_rest or w_rest: raise ValueError(f"Unsloth: a video needs a multiple of {merge * pool} patches per side.")
        x = x.reshape(t, h * pool, w * pool, dim, merge, merge).permute(0, 1, 4, 2, 5, 3)
        x = x.reshape(t, h, merge, pool, w, merge, pool, dim).contiguous().float().mean((3, 6)).to(features.dtype)
        out.append(x.permute(0, 1, 3, 5, 2, 4).reshape(-1, features.shape[-1]))
    return out


def _use_muse_video_compression(model, processor):
    """A Transformers version that ignores `video_compression_ratio` gives the model 4 times its video tokens."""
    if getattr(getattr(model, "config", None), "model_type", None) != "muse_glimmer": return
    inner = getattr(model, "model", model)
    config = getattr(getattr(inner, "config", None), "vision_config", None)
    get_video_features = getattr(type(inner), "get_video_features", None)
    if get_video_features is None or _muse_video_pool(config) == 1: return
    if hasattr(type(inner.vision_tower), "_pool_video_features"): return
    video = getattr(processor, "video_processor", None)
    if getattr(model, "vllm_engine", None) is not None:
        from .vllm_utils import keep_muse_video_like_vllm
        if keep_muse_video_like_vllm(model.config):
            for owner in (inner, video):
                # None is not written to the processor's JSON file.
                if owner is not None: owner._unsloth_whole_frames = None
            return
    _patch_muse_video_processor()
    if video is not None and not hasattr(video, "video_compression_ratio"):
        video.video_compression_ratio = config.video_compression_ratio
    if hasattr(get_video_features, "_unsloth_muse_video"): return
    from transformers.utils import can_return_tuple

    @can_return_tuple
    @functools.wraps(get_video_features)
    def pooled_video_features(self, pixel_values_videos, video_grid_thw = None, **kwargs):
        config = self.config.vision_config
        pool = _muse_video_pool(self, config)
        if pool == 1: return get_video_features(self, pixel_values_videos, video_grid_thw, return_dict = True, **kwargs)
        output = self.vision_tower(pixel_values = pixel_values_videos, grid_thw = video_grid_thw, **kwargs)
        pooled = _pool_muse_video(output.last_hidden_state, video_grid_thw, config.merge_size, pool)
        output.last_hidden_state = torch.cat(pooled)
        features = self.perception_emb_norm(self.vision_projection(self.vision_adapter(output.last_hidden_state)))
        output.pooler_output = features.split([len(x) for x in pooled])
        return output

    pooled_video_features._unsloth_muse_video = True
    type(inner).get_video_features = pooled_video_features


def _grow_untied_embeddings(model, n_rows):
    """New rows get the mean of the old ones: transformers' mean_resizing samples, so loads would differ."""
    # All Unsloth Zoo code licensed under LGPLv3
    from .tokenizer_utils import _accepts_mean_resizing
    head = model.get_output_embeddings()
    if getattr(head, "_unsloth_packed_lm_head", False):
        head.unsloth_densify(reason = "the tokenizer has more tokens than the lm_head has rows")
    old = [(m.weight.shape[0], m.weight.mean(0, dtype = torch.float32)) for m in (model.get_input_embeddings(), head)]
    # Also updates model.vocab_size and the text config, which some models' losses reshape by.
    model.resize_token_embeddings(n_rows, **({"mean_resizing": False} if _accepts_mean_resizing(model) else {}))
    grown = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    with torch.no_grad():
        for weight, (rows, mean) in zip(grown, old): weight[rows:] = mean.to(weight.dtype)
    return grown
pass


def _grow_embedding_in_place(weight, n_rows):
    # All Unsloth Zoo code licensed under LGPLv3
    rows, plain = weight.shape[0], type(weight.data) is torch.Tensor
    mean = weight.detach().mean(0, dtype = torch.float32).to(weight.dtype) if plain and weight.is_floating_point() else 0
    # A view of the checkpoint file cannot grow, and other tensors may lie behind the table.
    if plain and not (weight.untyped_storage().resizable() and weight.is_contiguous()
                      and weight.untyped_storage().nbytes() == weight.numel() * weight.element_size()):
        weight.data = torch.cat((weight.data, weight.new_empty(n_rows - rows, weight.shape[1])))
    else:
        weight.resize_(n_rows, weight.shape[1])
    if plain: weight.data[rows:] = mean
pass


def _load_offloaded_module(module):
    """Returns the detached hook, ready to offload the next module's weights; None if nothing was offloaded."""
    if type(module) not in (torch.nn.Embedding, torch.nn.Linear) or module.weight.device.type != "meta": return None
    from accelerate.hooks import AlignDevicesHook, remove_hook_from_module
    from accelerate.utils import set_module_tensor_to_device
    hook = getattr(module, "_hf_hook", None)
    if not isinstance(hook, AlignDevicesHook) or not hook.offload: return None
    remove_hook_from_module(module)
    for name, param in list(module.named_parameters(recurse = False)):
        # A disk offload hands out a read-only view of the file.
        if param.device.type == "meta":
            set_module_tensor_to_device(module, name, "cpu", value = hook.weights_map[name].clone())
    hook.weights_map, hook.tied_params_map = None, None
    return hook


def _move_weight(module, device):
    weight = module.weight
    if weight.device != device:
        module.weight = torch.nn.Parameter(weight.to(device), requires_grad = weight.requires_grad)


def _head_of_language_model(self):
    return self.language_model.get_output_embeddings()


def _set_head_of_language_model(self, new_embeddings):
    self.language_model.set_output_embeddings(new_embeddings)


def _expose_nested_lm_head(model):
    """Nemotron 3 Omni has its head in self.language_model and says it has none, so GRPO, DPO and KTO stop."""
    from transformers import PreTrainedModel
    if not isinstance(model, PreTrainedModel) or type(model).get_output_embeddings is not PreTrainedModel.get_output_embeddings:
        return False
    inner = model._modules.get("language_model")
    if not isinstance(inner, PreTrainedModel) or inner.get_output_embeddings() is None or model.get_output_embeddings() is not None:
        return False
    try:
        table = model.get_input_embeddings()
    except (AttributeError, NotImplementedError):
        return False
    # Remote configs (Nemotron Nano VL) say tied by default: with a head, tie_weights would stop or tie an untied one.
    if table is not inner.get_input_embeddings() or (
        getattr(model.config, "tie_word_embeddings", False) and table.weight is not inner.get_output_embeddings().weight
    ):
        return False
    type(model).get_output_embeddings = _head_of_language_model
    type(model).set_output_embeddings = _set_head_of_language_model
    return True


def _untie_config_of_separate_head(model):
    """Mistral Small 3: transformers 5 reads "tied" on the outer config and "not tied" on the text config. The load keeps
    the checkpoint's own head, but every later tie_weights (resize_token_embeddings) would put the embeddings there."""
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None)
    if getattr(config, "tie_word_embeddings", None) is not True or getattr(text_config, "tie_word_embeddings", None) is not False:
        return False
    try:
        head, table = model.get_output_embeddings().weight, model.get_input_embeddings().weight
    except (AttributeError, NotImplementedError):
        return False
    if "meta" in (head.device.type, table.device.type):
        # Offloaded: transformers 5 drops the key of a head the checkpoint has of its own.
        tied_keys = getattr(model, "all_tied_weights_keys", None)
        if tied_keys is None or any(key.endswith("lm_head.weight") for key in tied_keys):
            return False
    elif head is table or head.data_ptr() == table.data_ptr():
        return False
    config.tie_word_embeddings = False
    return True


def patch_model_and_tokenizer(
    model,
    tokenizer,
    downcast_rope = True,
    fix_embeddings = True,
    do_forced_float32 = False,
    correct_dtype = None,
):
    # All Unsloth Zoo code licensed under LGPLv3
    assert(type(downcast_rope) is bool)
    import gc
    _attach_tower_input_hooks(model)
    _expose_nested_lm_head(model)
    _untie_config_of_separate_head(model)

    m = model
    while hasattr(m, "model"):
        if hasattr(m, "config"):
            config_dtype = dtype_from_config(m.config)
            if   config_dtype ==  "float32": set_dtype_in_config(m.config, torch.float32)
            elif config_dtype == "bfloat16": set_dtype_in_config(m.config, torch.bfloat16)
            elif config_dtype ==  "float16": set_dtype_in_config(m.config, torch.float16)
        pass
        m = m.model
    pass
    if hasattr(m, "config"):
        config_dtype = dtype_from_config(m.config)
        if   config_dtype ==  "float32": set_dtype_in_config(m.config, torch.float32)
        elif config_dtype == "bfloat16": set_dtype_in_config(m.config, torch.bfloat16)
        elif config_dtype ==  "float16": set_dtype_in_config(m.config, torch.float16)
    pass

    try:
        from bitsandbytes.nn  import Linear4bit as Bnb_Linear4bit
    except:
        raise ImportError("Unsloth: Please install bitsandbytes via `pip install bitsandbytes`")
    try:
        from peft.tuners.lora import Linear4bit as Peft_Linear4bit
    except:
        raise ImportError("Unsloth: Please install peft via `pip install peft`")
    pass

    # A vLLM-backed model shares vLLM's weights: their fp16 wins over bf16, and on XPU their bf16 over fp16.
    vllm_dtype = getattr(model, "_unsloth_vllm_dtype", None)
    if correct_dtype == torch.bfloat16 and vllm_dtype == torch.float16:
        correct_dtype = torch.float16
    elif DEVICE_TYPE == "xpu" and correct_dtype == torch.float16 and vllm_dtype == torch.bfloat16:
        correct_dtype = torch.bfloat16
    if correct_dtype is None:
        try:
            correct_dtype = _get_dtype(dtype_from_config(model.config))
        except:
            correct_dtype = model.get_input_embeddings().weight.dtype
    pass
    if do_forced_float32:
        correct_dtype = torch.float16

        _cast_module = _bounded_cast_module

        for name, module in model.named_modules():
            if hasattr(module, "_pre_set_compute_dtype"):
                setted_dtype = module._pre_set_compute_dtype
            else:
                setted_dtype = torch.float16
            if "down_proj" in name or "up_proj" in name or "gate_proj" in name or "fc1" in name or "fc2" in name:
                _cast_module(module, setted_dtype)
            if "q_proj" in name or "k_proj" in name or "v_proj" in name or "o_proj" in name or "out_proj" in name:
                _cast_module(module, setted_dtype)
            # `embed_tokens` also matches gemma-4's `embed_tokens_per_layer`, which is wanted.
            if "lm_head" in name or "embed_tokens" in name:
                _cast_module(module, setted_dtype)
            if "patch_embedding" in name:
                _cast_module(module, setted_dtype)
            if name.endswith("norm") and hasattr(module, "weight"):
                _cast_module(module, setted_dtype)
            if "bias" in name:
                _cast_module(module, setted_dtype)
        pass
        # Casts are async; empty_cache() frees blocks on every GPU but syncs only the current one.
        _model_devices  = {p.device for p in model.parameters() if p.device.type == "cuda"}
        _model_devices |= {b.device for b in model.buffers()    if b.device.type == "cuda"}
        for _device in _model_devices:
            torch.cuda.synchronize(_device)
        if _model_devices:
            torch.cuda.empty_cache()

        for name, param in model.named_parameters():
            if hasattr(param, "_pre_set_compute_dtype"):
                _cast_data(param, param._pre_set_compute_dtype)
            elif param.dtype == torch.bfloat16:
                _cast_data(param, torch.float16)

        for name, buffer in model.named_buffers():
            if hasattr(buffer, "_pre_set_compute_dtype"):
                _cast_data(buffer, buffer._pre_set_compute_dtype)
            elif buffer.dtype == torch.bfloat16:
                _cast_data(buffer, torch.float16)
    elif correct_dtype == torch.float16:
        # No GPU bfloat16: Inductor skips graphs reading bf16 params, breaking checkpoint recompute (unsloth#3459).
        _pinned = {
            id(p)
            for m in model.modules() if hasattr(m, "_pre_set_compute_dtype")
            for p in m.parameters()
        }
        _cast_devices = set()
        for param in model.parameters():
            if param.dtype != torch.bfloat16 or hasattr(param, "_pre_set_compute_dtype"):
                continue
            if id(param) in _pinned:
                continue
            # bfloat16 quant storage (FSDP-QLoRA) packs 4-bit weights into a bfloat16 tensor.
            if getattr(param, "quant_state", None) is not None:
                continue
            if _storage_free(param):
                _cast_data(param, torch.float16)
                continue
            if param.device.type == "cuda":
                _cast_devices.add(param.device)
                if param.numel() * param.element_size() >= _FORCED_FLOAT32_STAGE_BYTES:
                    _cast_large_param(param, torch.float16)
                    continue
            param.data = param.data.to(torch.float16)
        # The casts are async, and a later empty_cache() releases cached blocks on every device.
        for _device in _cast_devices:
            torch.cuda.synchronize(_device)
    pass

    for name, module in model.named_modules():
        if hasattr(module, "_pre_set_compute_dtype"):
            _module_to(module, module._pre_set_compute_dtype)
    pass

    def __fix_dtype(config):
        if not hasattr(config, "to_dict"): return
        dicts = config.to_dict()
        for key, value in dicts.items():
            if key == "torch_dtype" or key == "dtype":
                setattr(config, key, correct_dtype)
            else:
                # transformers >= 5.15 raises a non-AttributeError for config attributes that vary per layer.
                try:
                    child = getattr(config, key, None)
                except Exception:
                    continue
                __fix_dtype(child)
    m = model
    while hasattr(m, "model"):
        if hasattr(m, "dtype"):
            try: setattr(m, "dtype", correct_dtype)
            except: pass
        if hasattr(m, "config"): __fix_dtype(m.config)
        m = m.model
    pass
    if hasattr(m, "config"): __fix_dtype(m.config)
    if hasattr(m, "dtype"):
        try: setattr(m, "dtype", correct_dtype)
        except: pass
    pass

    # patch_to_dict() stringifies the torch.dtype values set above when the config is saved.
    patch_to_dict()

    for name, module in model.named_modules():
        if isinstance(module, (Bnb_Linear4bit, Peft_Linear4bit)):
            weight = module.weight
            # Some vision models lack quant_state.
            if not hasattr(weight, 'quant_state'):
                print(f"Skipping {name}: no quant_state found")
                continue

            quant_state = weight.quant_state

            if hasattr(module, "_pre_set_compute_dtype"):
                setted_dtype = module._pre_set_compute_dtype
            else:
                setted_dtype = correct_dtype

            if type(quant_state) is list:
                # Index 2 of a list quant_state is the dtype.
                module.weight.quant_state[2] = setted_dtype
            else:
                # https://github.com/TimDettmers/bitsandbytes/pull/763/files
                quant_state.dtype = setted_dtype
            pass

            if hasattr(module, "compute_dtype"):
                module.compute_dtype = setted_dtype
        elif not do_forced_float32:
            # A pre-quantized MoE expert stack stores its old dtype and would dequantize to it on a float16 GPU.
            setted_dtype = getattr(module, "_pre_set_compute_dtype", correct_dtype)
            for param in module.parameters(recurse = False):
                quant_state = getattr(param, "quant_state", None)
                if quant_state is None or type(quant_state) is list:
                    continue
                if getattr(quant_state, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) \
                    and setted_dtype in (torch.float16, torch.bfloat16, torch.float32):
                    quant_state.dtype = setted_dtype
        pass
        if downcast_rope and ((name.endswith("rotary_emb") or hasattr(module, "cos_cached"))):

            if hasattr(module, "cos_cached") and \
                (module.cos_cached.dtype != correct_dtype):

                module.cos_cached = module.cos_cached.to(correct_dtype)
                module.sin_cached = module.sin_cached.to(correct_dtype)

            elif hasattr(module, "short_cos_cached") and \
                (module.short_cos_cached.dtype != correct_dtype):

                module.short_cos_cached = module.short_cos_cached.to(correct_dtype)
                module.short_sin_cached = module.short_sin_cached.to(correct_dtype)
            pass
        pass
    pass

    _protect_muse_glimmer_vision(model)
    _use_muse_video_compression(model, tokenizer)
    if not fix_embeddings: return model, tokenizer

    is_torch_embedding = False
    try:
        old_input_embedding = model.get_input_embeddings()
        is_torch_embedding  = type(old_input_embedding) is torch.nn.Embedding
        old_input_embedding = old_input_embedding.weight
    except:
        return model, tokenizer

    # Packed heads get a zero-size placeholder: reading .weight would decode the whole head.
    try:
        from unsloth_zoo.fused_losses.packed_head import packed_lm_head
        packed_output = packed_lm_head(model.get_output_embeddings()) is not None
    except Exception:
        packed_output = False
    try: old_output_embedding = torch.zeros(0) if packed_output else model.get_output_embeddings().weight
    except: old_output_embedding = torch.zeros(0)

    # New rows need the real weights, so offloaded ones are loaded here and offloaded again at the end.
    offload_again, output_device = [], old_output_embedding.device
    if is_torch_embedding and (tokenizer is not None) and (len(tokenizer) > old_input_embedding.shape[0]):
        for get_module in (model.get_input_embeddings, model.get_output_embeddings):
            hook = _load_offloaded_module(get_module())
            if hook is not None: offload_again.append((get_module, hook))
        if offload_again:
            old_input_embedding = model.get_input_embeddings().weight
            if not packed_output and old_output_embedding.numel() != 0:
                old_output_embedding = model.get_output_embeddings().weight

    # ZeRO-3 leaves empty 1-D placeholders (real shape in ds_shape); resize_token_embeddings handles them.
    zero3_partitioned = hasattr(old_input_embedding, "ds_shape")
    if is_torch_embedding and zero3_partitioned and (tokenizer is not None) and \
        (len(tokenizer) > old_input_embedding.ds_shape[0]):
        model.resize_token_embeddings(len(tokenizer))

    # FSDP2 sharded loading leaves this rank only its rows: a short chunk is not a short table.
    chunk = getattr(old_input_embedding, "_unsloth_fsdp2_preload", None)
    partitioned = zero3_partitioned or (chunk is not None and chunk["world"] > 1)

    # torchao and meta tensors all report address 0, which does not mean a shared weight.
    is_tied = (old_input_embedding is old_output_embedding) \
        or (old_input_embedding.data_ptr() == old_output_embedding.data_ptr() != 0) \
        or getattr(model.config, "tie_word_embeddings", False)

    grown = is_torch_embedding and not partitioned and (tokenizer is not None) and (len(tokenizer) > old_input_embedding.shape[0])
    if grown:
        # Workaround randomnly fixes it for torch versions < 2.
        requires_grad = old_input_embedding.requires_grad
        old_input_embedding.requires_grad_(False)
        # Quantized heads, custom heads and heads with their own row count keep their rows.
        plain_output = old_output_embedding.numel() != 0 and old_output_embedding.is_floating_point() \
            and type(old_output_embedding.data) is torch.Tensor and isinstance(model.get_output_embeddings(), torch.nn.Linear)
        output_rows = model.get_output_embeddings().out_features if packed_output else old_output_embedding.shape[0]
        if not is_tied and (packed_output or plain_output) and output_rows == old_input_embedding.shape[0]:
            # config.vocab_size covers the untied lm_head too: left short, a full save cannot be reloaded.
            old_input_embedding, old_output_embedding = _grow_untied_embeddings(model, len(tokenizer))
        else:
            _grow_embedding_in_place(old_input_embedding, len(tokenizer))
            if is_tied:
                from .saving_utils import _text_configs
                for config in _text_configs(model.config):
                    if getattr(config, "vocab_size", None) is not None: config.vocab_size = len(tokenizer)
                if "vocab_size" in model.__dict__: model.vocab_size = len(tokenizer)
        old_input_embedding.requires_grad_(requires_grad)

        current_model = model
        while hasattr(current_model, "model") and hasattr(current_model, "config"):
            if hasattr(current_model.config, "vocab_size"):
                current_model.config.update({"vocab_size" : len(tokenizer)})
            current_model.config.update({"unsloth_optimized" : True})
            current_model = current_model.model
        if hasattr(current_model, "model") and hasattr(current_model, "config"):
            if hasattr(current_model.config, "vocab_size"):
                current_model.config.update({"vocab_size" : len(tokenizer)})
            current_model.config.update({"unsloth_optimized" : True})
        pass
    pass

    # Only the module's own hook can load offloaded (meta) weights, so such modules are not rebuilt or tied.
    input_offloaded  = old_input_embedding.device.type == "meta"
    output_offloaded = old_output_embedding.device.type == "meta"
    if is_torch_embedding and not partitioned and not input_offloaded:
        model.set_input_embeddings(
            torch.nn.Embedding.from_pretrained(
                old_input_embedding,
                padding_idx = getattr(model.config, "pad_token_id", None),
            )
        )
    pass

    if old_output_embedding.numel() != 0 and not partitioned and not output_offloaded:

        requires_grad = old_output_embedding.requires_grad
        lm_head = torch.nn.Linear(1, 1, bias = None)
        del lm_head.weight

        lm_head.weight = old_output_embedding if not is_tied or input_offloaded else old_input_embedding
        lm_head.in_features  = lm_head.weight.shape[1]
        lm_head.out_features = lm_head.weight.shape[0]

        lm_head.weight.requires_grad_(requires_grad)
        model.set_output_embeddings(lm_head)
        if hasattr(model, "lm_head"): model.lm_head = lm_head
    pass

    # Tied weights must be tied again here, or saving the model fails.
    if is_tied and not partitioned and not input_offloaded and not output_offloaded:
        model.tie_weights()
        table, head = model.get_input_embeddings().weight, model.get_output_embeddings()
        # The config may call a shared table untied: a second parameter over it would train it twice.
        if grown and old_output_embedding.numel() != 0 and head.weight is not table:
            head.weight = table.requires_grad_(head.weight.requires_grad)

    if offload_again:
        from accelerate.hooks import add_hook_to_module
        for get_module, hook in offload_again: add_hook_to_module(get_module(), hook)
        # A tied lm_head that was not offloaded took the table grown in RAM, so move it back to its device.
        if is_tied and old_output_embedding.numel() != 0 and output_device.type != "meta":
            _move_weight(model.get_output_embeddings(), output_device)

    x, found_layers = get_model(model)
    if found_layers:
        for layer in x.layers:
            verify_and_set_device(layer)
    pass

    collect_garbage(after = torch.xpu.empty_cache if DEVICE_TYPE == "xpu" else torch.cuda.empty_cache)
    return model, tokenizer
pass


def patch_compiled_autograd():
    # Fixes double compilation in gradient checkpointing: https://github.com/pytorch/pytorch/issues/135298
    # All Unsloth Zoo code licensed under LGPLv3
    import inspect, re

    # From https://github.com/pytorch/pytorch/pull/135795/files
    import torch._dynamo.compiled_autograd
    fx = torch._dynamo.compiled_autograd.AutogradCompilerInstance.end_capture
    if fx.__name__ == "unsloth_end_capture": return
    source = inspect.getsource(fx)
    # Either spelling (renamed in torch 2.7) means upstream already wraps compiled_fn.
    if "with disable()" in source or "with _disable()" in source: return
    spaces = source.find("def")
    source = source.split("\n")
    source = "\n".join(x[spaces:] for x in source)
    old = "return compiled_fn(inputs, sizes, scalars, hooks)"
    match = re.search(r"\n([ ]{1,})return compiled_fn", source)
    n = len(match.group(1)) if match else 0
    source = source.replace(old, f"with disable():\n{' '*(n + 4)}{old}")
    source = source.replace("def end_capture", "def unsloth_end_capture", 1)

    all_items = dir(torch._dynamo.compiled_autograd)
    good_items = [x for x in all_items if not x.startswith("__") and x in source]
    exec("from torch._dynamo.compiled_autograd import (" + ", ".join(x for x in good_items) + ")", globals())
    exec(source, globals())
    torch._dynamo.compiled_autograd.AutogradCompilerInstance.end_capture = unsloth_end_capture  # noqa: F821

    # From https://github.com/pytorch/pytorch/pull/135795/files
    try:
        import torch._dynamo.variables.misc
        engine_variable = torch._dynamo.variables.misc.AutogradEngineVariable
        fx = engine_variable.call_method
    except:
        return
    # torch 2.15 moved queue_callback into its own method and inherits call_method.
    if "call_method" not in vars(engine_variable): return
    if fx.__name__ == "unsloth_call_method": return
    source = inspect.getsource(fx)
    if "in_compiled_autograd_region" in source: return
    spaces = source.find("def")
    source = source.split("\n")
    source = "\n".join(x[spaces:] for x in source)
    source = source.replace(
        "torch._dynamo.compiled_autograd.compiled_autograd_enabled",
        "torch._dynamo.compiled_autograd.in_compiled_autograd_region",
        1,
    )
    source = source.replace("def call_method", "def unsloth_call_method", 1)

    all_items = dir(torch._dynamo.variables.misc)
    good_items = [x for x in all_items if not x.startswith("__") and x in source]
    exec("from torch._dynamo.variables.misc import (" + ", ".join(x for x in good_items) + ")", globals())
    exec(source, globals())
    torch._dynamo.variables.misc.AutogradEngineVariable.call_method = unsloth_call_method  # noqa: F821
    return
pass


# utility function to help BC with old module hierarchy for transformers >=4.52.0
def check_conversion_mappings(model, current_key_name_str, skip_modules):
    model_root_cls = getattr(model, "_root_cls", model if hasattr(model, "_checkpoint_conversion_mapping") else None)
    if model_root_cls is None:
        return False
    if hasattr(model_root_cls, "_checkpoint_conversion_mapping") and len(model_root_cls._checkpoint_conversion_mapping) > 0:
        # Skip names may use the old or new module hierarchy, so reverse-map the key and check again.
        reverse_conversion_mappings = {v: k for k, v in model_root_cls._checkpoint_conversion_mapping.items()}
        new_current_key_names_str = current_key_name_str
        for pattern, replacement in reverse_conversion_mappings.items():
            try:
                replacement = replacement.lstrip("^")
                # Innermost first: a non-greedy strip left `model)` from Qwen2-VL's nested lookahead.
                while (stripped := re.sub(r"\([^()]*\)", "", replacement)) != replacement:
                    replacement = stripped
                key, n_replace = re.subn(pattern, replacement, current_key_name_str)
                if n_replace > 0:
                    new_current_key_names_str = key
                    break
            except Exception as e:
                do_logging = os.environ.get('UNSLOTH_ENABLE_LOGGING', '0') == '1'
                if do_logging:
                    print(f"Unsloth: Replace bnb issue: {str(e)}")
                break
        return any([(skip_key + "." in new_current_key_names_str) or (skip_key == new_current_key_names_str) for skip_key in skip_modules])
    return False


def _mark_parent(child, parent_type):
    child._root_cls = parent_type


def _unmark_parent(child):
    if hasattr(child, "_root_cls"):
        delattr(child, "_root_cls")


def parsed_statement(code: str) -> ast.stmt:
    return ast.parse(code).body[0]


class WrapRecursiveCall(ast.NodeTransformer):
    function_name = "_replace_with_bnb_linear"
    mark_statement = parsed_statement(
        '_mark_parent(module, model._root_cls '
        'if hasattr(model, "_root_cls") else type(model))'
    )
    unmark_statement = parsed_statement('_unmark_parent(module)')

    def visit_Assign(self, node: ast.Assign):
        if (
            isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == self.function_name
        ):
            wrapped = ast.Try(
                body      =[self.mark_statement, node],
                handlers  =[],
                orelse    =[],
                finalbody =[self.unmark_statement],
            )
            return ast.copy_location(wrapped, node)
        return node


_BNB_SKIP_MATCH = '(key + "." in current_key_name_str) or (key == current_key_name_str)'
# New keys only: 4.x saved routers like `mlp.gate` packed, so suffix-matching them breaks reloads.
_BNB_SUFFIX_MATCH_KEYS = frozenset(("moe.gate",))


def _add_suffix_match_to_bnb_skip(source: str) -> str:
    return source.replace(
        _BNB_SKIP_MATCH,
        _BNB_SKIP_MATCH + ' or (key in _BNB_SUFFIX_MATCH_KEYS and current_key_name_str.endswith("." + key))',
        1,
    )


import inspect
try:
    import transformers.integrations.bitsandbytes as _transformers_bnb
except Exception:
    # Not just ImportError: a torch-mismatched bitsandbytes fails with AttributeError.
    _transformers_bnb = None
if _transformers_bnb is not None and \
    hasattr(_transformers_bnb, "_replace_with_bnb_linear") and \
    (_transformers_bnb._replace_with_bnb_linear.__name__ != "_unsloth_replace_with_bnb_linear"):

    # All Unsloth Zoo code licensed under LGPLv3
    source = inspect.getsource(_transformers_bnb._replace_with_bnb_linear)
    functions = dir(_transformers_bnb)
    functions = [x for x in functions if f" {x}" in source or f"{x}." in source or f"{x}(" in source]
    functions = [x for x in functions if x != "_replace_with_bnb_linear"]
    x = ", ".join(functions)
    exec(f"from transformers.integrations.bitsandbytes import ({x})", globals())
    if "current_key_name_str" not in source:
        raise RuntimeError("Unsloth: Patch for dynamic quantization failed since current_key_name_str does not exist.")
    source = _add_suffix_match_to_bnb_skip(source)

    # Recursive calls mark the parent class so check_conversion_mappings can reach its mapping.
    try:
        mark_parent_error = False
        new_source = source.replace(
            "name in quantization_config.llm_int8_skip_modules\n",
            "((name in quantization_config.llm_int8_skip_modules) or (current_key_name_str in quantization_config.llm_int8_skip_modules) or (check_conversion_mappings(model, current_key_name_str, quantization_config.llm_int8_skip_modules)))\n",
            1,
        )

        source_tree = ast.parse(new_source)
        source_tree = WrapRecursiveCall().visit(source_tree)
        ast.fix_missing_locations(source_tree)
        new_source = ast.unparse(source_tree)

        compile(new_source, '<temp_patched>', 'exec')
        if '_mark_parent' not in new_source and '_unmark_parent' not in new_source:
            do_logging = os.environ.get('UNSLOTH_ENABLE_LOGGING', '0') == '1'
            if do_logging:
                print(f"Unsloth: Could not wrap replace_with_bnb_linear but may not be an issue")
            mark_parent_error = True
        else:
            source = new_source

    except Exception as e:
        do_logging = os.environ.get('UNSLOTH_ENABLE_LOGGING', '0') == '1'
        if do_logging:
            print(f"Unsloth: Could not wrap replace_with_bnb_linear but may not be an issue. {str(e)}")
        mark_parent_error = True

    if mark_parent_error:
        source = source.replace(
            "name in quantization_config.llm_int8_skip_modules\n",
            "((name in quantization_config.llm_int8_skip_modules) or (current_key_name_str in quantization_config.llm_int8_skip_modules))\n",
            1,
        )

    source = source.replace(
        "_replace_with_bnb_linear",
        "_unsloth_replace_with_bnb_linear",
    )

    score_code = """if name == 'score':
    modules_to_not_convert.append("score")"""

    pattern = r"(^\s*)(current_key_name\.append\(name\))"

    def add_score_code(match):
        indentation = match.group(1)
        line_content = match.group(2)

        indented_breakpoint_code = "\n".join([f"{indentation}{line}" for line in score_code.splitlines()])

        return f"{indentation}{line_content}\n{indented_breakpoint_code}"

    source = re.sub(pattern, add_score_code, source, flags=re.MULTILINE)

    exec(source, globals())
    _transformers_bnb._replace_with_bnb_linear = _unsloth_replace_with_bnb_linear  # noqa: F821
pass

# transformers 5.x, or a bitsandbytes too broken to import (_transformers_bnb None).
if _transformers_bnb is None or not hasattr(_transformers_bnb, "_replace_with_bnb_linear"):
    from .quantization_skip_names import patch_should_convert_module
    patch_should_convert_module(_transformers_bnb)
pass
