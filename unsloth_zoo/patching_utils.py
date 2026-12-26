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

import torch
import os
import re
import ast
import importlib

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

# Feature flag read by unsloth: patch_model_and_tokenizer gives fused 4-bit expert stacks (bare Params4bit) the
# compute dtype. unsloth routes 4-bit loads to pre-quantized repos with such stacks only when this is True.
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
                # peft is required for LoRA training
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


# Dynamo inlines the stdlib, so checkpointing's bookkeeping gets these compiled.
_WEAK_DICTIONARY_WRITERS = (
    ("WeakKeyDictionary",   "__setitem__"),
    ("WeakKeyDictionary",   "__delitem__"),
    ("WeakValueDictionary", "__setitem__"),
    ("WeakValueDictionary", "__delitem__"),
)


def stop_compiling_weak_dictionary_writes():
    """Mark `weakref`'s dictionary writes never-compile. Returns how many.

    Fine-tuning gemma-4-E2B-it on a T4 dies in the second step with
    "AssertionError: Something went unexpectedly wrong in activation
    checkpoint". The exhausted recompile budget is `weakref.__setitem__`'s --
    1030 compiles against a `recompile_limit` of 1024 in that step -- NOT the
    gemma4 RMSNorm kernel the warning names, which compiles six times in the
    whole run and is only named because the failure surfaces inside whichever
    compiled kernel is on the stack.

    Non-reentrant checkpointing saves recomputed intermediates through weakly
    keyed bookkeeping, which runs on the autograd thread under a compiled
    region with a fresh key object per region: one unusable compilation each.
    The budget runs out after the kernel has packed its activations, so the
    eager retry packs them again and torch's recomputation hook asserts.

    Compiling a weak-dictionary insert buys nothing, so skipping these four
    code objects costs nothing and keeps the model compiled.
    """
    try:
        import weakref
        from torch._dynamo.eval_frame import skip_code
    except Exception:
        # Older torch, or no Dynamo: not worth failing an import over.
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
    # CleanupHook.__call__ reads global _cleanup_owners from a weakref callback that can run at exit after globals are None ('NoneType' ... 'pop').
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
    """Use Triton's own cache folder, not the temp folder torch would pick, since kernels there are lost on reboot."""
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
    """Custom autograd.Functions (fused LoRA) otherwise bypass the AOTAutograd cache. Safe: dynamo traces
    their forward and backward into the cache key, so an edit misses. A user's env setting wins."""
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
    """Declare our SDPA guards cacheable; the value digests the guard file and SDPA switches, so an edit to either misses."""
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
    # config.memory_planning = True below: keep CI runs from failing on Inductor's own pool op.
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
        # os.environ["TORCH_LOGS"] = "dynamo,graph_breaks,recompiles,graph_code,aot_joint_graph,aot_graphs,compiled_autograd_verbose"
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        torch._logging.set_logs(
            dynamo = logging.WARN,
            inductor = logging.WARN,
            graph_breaks = True,
            recompiles = True,
            recompiles_verbose = True,
            compiled_autograd_verbose = False, # Produces too much code
            aot_joint_graph = False, # Produces too much code
            aot_graphs = False, # Produces too much code
            perf_hints = True, # Performance improvement hints
        )
        torch._dynamo.config.verbose = True
    else:
        DEBUGGING = ""
        _restore_debug_env("TORCHDYNAMO_VERBOSE")
        # Keep _gpu_init's forcing: Inductor's compile workers cannot enumerate a cgroup
        # pinned GPU and raise "Could not find an active GPU backend". A count the user set is kept too,
        # except on Windows, which stays at one worker as determine_compile_threads does.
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
    # Cache kernel generations for faster restarts. See
    # https://pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html
    # https://dev-discuss.pytorch.org/t/impact-of-multithreading-and-local-caching-on-torch-compile/2498/3
    # setdefault: a user's "0" opts out. No TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE: it needs a Redis
    # server, and on OSS torch every autotune cache it forces on fails to connect and logs.
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    # Duplicate functions break hashing if Inductor's cache shares the compiled cache folder.
    _drop_inductor_cache_dir_in_compile_location()

    # https://github.com/sayakpaul/diffusers-torchao?tab=readme-ov-file#things-to-keep-in-mind-when-benchmarking
    os.environ.setdefault("ENABLE_AOT_AUTOGRAD_CACHE", "1")
    # ENABLE_AOT_AUTOGRAD_CACHE is no longer read by torch >= 2.12; the
    # AOTAutograd cache env override was renamed. Set the current name too so
    # backward graphs are also cached on disk across process restarts.
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    allow_sdpa_guards_in_aot_cache()
    allow_custom_autograd_functions_in_aot_cache()
    from unsloth_zoo.inductor_libdevice_order import patch_libdevice_before_lookup
    patch_libdevice_before_lookup()

    # Torch compile arguments
    torch_compile_arguments = [
        f"config.debug = {debug}",
        "config.dce = True",
        "config.memory_planning = True",
        # Using 'combined' memory pool will cause re-compiles for dynamic shapres. We just re-use already allocated memory pools
        "config.memory_pool = 'none'",
        "config.efficient_conv_bn_eval_fx_passes = True", # Reduces stability a little bit
        "config.dynamic_scale_rblock = True", # Scale down RBLOCK for better occupancy
        # Disable reorder_for_compute_comm_overlap since it errors for non multi GPU systems
        # "config.reorder_for_compute_comm_overlap = True", # # enable reordering pass for increasing overlap between compute and communication
        f"config.max_autotune = {O3}", # enable slow autotuning passes to select algorithms
        f"config.max_autotune_pointwise = {O3}", # enable slow autotuning passes to select pointwise/reductions algorithms
        # Cold start: 1 pointwise launch config instead of 2-6 timed ones; O3 max_autotune_pointwise still tunes.
        "config.triton.autotune_pointwise = False",
        f"config.max_autotune_gemm = False", # GEMM is unnecessary
        "config.max_autotune_gemm_backends = 'ATEN,TRITON,CPP'", # Not much faster
        "config.autotune_fallback_to_aten = True", # Fallback to ATEN backend
        # No autotune_multi_device: int()-parses CUDA_VISIBLE_DEVICES (UUID / MIG masks raise) and tunes on every visible card.
        f"config.coordinate_descent_tuning = {O3}",
        f"config.aggressive_fusion = {O3}", # Careful changes results!
        # [TODO] COMBO KERNELS makes everything slower!
        # "config.combo_kernels = True", # Experimental - enable the combo kernel that combines data-independent kernels
        # "config.combo_kernel_foreach_dynamic_shapes = True",
        "config.freezing = False", # Freezes weights --> ** only useful for inference **
        # f"config.triton.multi_kernel = {O3}", # use tuning to pick between different subkernels
        # No cuda.* knobs: CUTLASS only (left out above), and deprecated cutlass.* aliases that warn on 2.16.
        # See torch.compile, the missing manual
        # https://docs.google.com/document/d/1y5CRfMLdwEoF1nTk9q8qEu1mgMUuUtvhklPKJ2emLU8
        # f"config.emulate_precision_casts = {not debug}", # Force X.to(f32).to(f16) instead of X.to(f16)
        # when setting to not debug aka True, we get errors on torch2.6
        # TypeError: ValueRangeAnalysis.to_dtype() got an unexpected keyword argument 'use_compute_types'
        # this keyword exists in torch2.7.0 but not in torch2.6.0 so set to False until torch2.6.0 is deprecated.
    ]
    # Torch dynamo arguments
    torch_dynamo_arguments = [
        "config.accumulated_cache_size_limit = 1024", # Bump up a bit from 256
        f"config.suppress_errors = {not debug and ignore_errors}", # Supress errors for now
        f"config.do_not_emit_runtime_asserts = {not debug}",
        "config.inline_inbuilt_nn_modules = True", # Torch 2.5 Regional recompilation
        "config.numpy_default_float = 'float32'",
        # FAILS for Gemma!
        "config.compiled_autograd = False", # New Torch 2.4 feature which can compile backwards passes
        # https://pytorch.org/tutorials/intermediate/compiled_autograd_tutorial.html
        # [NOTE] recompile_limit and cache_size_limit are equivalent!
        "config.recompile_limit = 1024", # Increase recompile amounts to 1024 - then will do eager
        "config.cache_size_limit = 1024", # Flex Attention
        # f"config.fail_on_recompile_limit_hit = {not debug and ignore_errors}", # Ignore recompiles CANNOT be used in tandem with suppress_errors
        "config.allow_unspec_int_on_nn_module = True", # Integers in modules will auto wrap torch.tensor(self.vocab_size)
        f"config.optimize_ddp = {not debug}", # Optimizes DDP, but can error out so disable on debug
        # Captures .item() for eg
        # n_chunks = int(torch.ceil((torch.tensor(vocab_size) / 262144) * 8))
        "config.capture_scalar_outputs = True",
        # Capture torch.arange(...), torch.zeros(...)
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
        # Torch 2.13 deprecates inline_inbuilt_nn_modules (always True) and warns on every write.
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
            # x.base_model != x guards against VLMs where base_model is self (infinite loop)
            x = x.base_model
        elif hasattr(x, "language_model"):
            x = x.language_model
        else:
            break
    pass
    return x, found_layers
pass


def _execution_device_for_meta_layer(module):
    """Where accelerate will actually run a layer whose weights are still on meta.

    `execution_device` is typed `int | str | torch.device | None` and can itself be "meta"
    mid-build, so only a real device is returned.
    """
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
    """`hook` and every hook nested inside it, outermost first: accelerate chains rather
    than replaces, and the `SequentialHook` wrapper defines no `execution_device` of its
    own. Depth-limited, since the chain is another library's data."""
    if hook is None or _depth > 8:
        return
    yield hook
    for nested in getattr(hook, "hooks", ()) or ():
        yield from _iter_accelerate_hooks(nested, _depth + 1)


def verify_and_set_device(module,):
    """
    Verify that all parameters of a module are on the same device, and record that
    device on the module for the pipeline-parallel inference paths to read back.

    `_per_layer_device_index` stays an index because readers subscript per-device tuples
    with it. CPU and meta have index None, which `move_to_device` rejects (unsloth#3538),
    so the device TYPE is published instead; the obvious `or 0` would move activations to
    cuda:0. meta is never published at all: it passes every type check yet propagates
    through matmul rather than raising, so a decode runs and returns nothing. For a meta
    layer accelerate's execution device is published instead, or nothing if there is none.
    """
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
    if not getattr(PretrainedConfig, "_unsloth_patched", False):
        setattr(PretrainedConfig, "to_diff_dict", wrapped_to_diff_dict)
    pass

    wrapped_to_dict._unsloth_patched = True
    if not getattr(PretrainedConfig, "_unsloth_patched", False):
        setattr(PretrainedConfig, "to_dict", wrapped_to_dict)
pass

# From this size casts avoid `.to()` holding two copies: Qwen3.5 2B's 970 MiB embedding did not fit twice on a 6 GB card.
_FORCED_FLOAT32_STAGE_BYTES = 256 * 1024 ** 2
_FORCED_FLOAT32_CHUNK_BYTES = 64 * 1024 ** 2


def _storage_is_private(tensor):
    """No alias would read in-place rewritten bytes as the old dtype. False if unknown (torch without the API)."""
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
    """Same element size: convert inside the storage, one chunk at a time. Each chunk is read before
    it is overwritten, so values equal `.to(dtype)`."""
    src = param.data.view(-1)
    dst = src.view(dtype)
    step = max(1, _FORCED_FLOAT32_CHUNK_BYTES // src.element_size())
    with torch.no_grad():
        for start in range(0, src.numel(), step):
            dst[start : start + step].copy_(src[start : start + step].to(dtype))
    param.data = param.data.view(dtype)


def _cast_via_host_chunked(param, dtype):
    """Host buffer already in the target dtype: the host peak is the new tensor plus one chunk."""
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
    """`module.to(dtype)` without a full extra copy of any large parameter on the device or the host.
    `.to("cpu", dtype=...)` holds both copies on the host: 10.5 GiB for gemma-4 E4B, which OOM-kills a Colab T4 VM."""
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


def _protect_muse_glimmer_vision(model):
    if getattr(getattr(model, "config", None), "model_type", None) != "muse_glimmer":
        return
    tower = getattr(getattr(model, "model", None), "vision_tower", None)
    if not getattr(getattr(tower, "patch_embedder", None), "use_ij_pos_encoding", False):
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


def _grow_untied_embeddings(model, n_rows):
    """Grow the embedding and its untied lm_head to n_rows. New rows start at the mean of the old ones, as in
    add_new_tokens: transformers' mean_resizing samples them, so every load of the same base would differ."""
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


def _load_offloaded_module(module):
    """Give a plain Embedding / Linear that accelerate offloads its real weights, in RAM and without the hook.
    Returns the hook, ready to offload whatever weights its next module has; None if nothing was offloaded."""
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

    # Fix dtype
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

    # Patch all dtypes: BnB defaults to float16 and may not allocate correctly
    try:
        from bitsandbytes.nn  import Linear4bit as Bnb_Linear4bit
    except:
        raise ImportError("Unsloth: Please install bitsandbytes via `pip install bitsandbytes`")
    try:
        from peft.tuners.lora import Linear4bit as Peft_Linear4bit
    except:
        raise ImportError("Unsloth: Please install peft via `pip install peft`")
    pass

    # Determine the model's correct data type
    # A vLLM-backed model shares vLLM's weights: their fp16 wins over a bf16 the loader still asked for,
    # and on XPU their bf16 wins over an fp16 the loader picked off another device.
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
    # If we force float32, we first use bfloat16, then downcast to float16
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
            # `embed_tokens` is a substring test, so it also selects gemma-4's
            # `embed_tokens_per_layer`. That is wanted; it is also why the one
            # tensor here can be several GiB.
            if "lm_head" in name or "embed_tokens" in name:
                _cast_module(module, setted_dtype)
            if "patch_embedding" in name:
                _cast_module(module, setted_dtype)
            if name.endswith("norm") and hasattr(module, "weight"):
                _cast_module(module, setted_dtype)
            if "bias" in name:
                _cast_module(module, setted_dtype)
        pass
        # empty_cache() used to run here once per module, and that corrupted memory on a
        # model split across GPUs: the casts above are async, and empty_cache() cudaFrees
        # cached blocks on EVERY device with no device guard, while cudaFree only
        # synchronises the current one. Blocks on the other card went back to the driver
        # mid-write, surfacing as an illegal memory access at a later, unrelated sync.
        # Only FORCE_FLOAT32 architectures reach this pass, which is why llama never
        # showed it. Sync the devices this model occupies, then release once -- taking the
        # set from the model rather than device_count() keeps a DDP rank from creating a
        # CUDA context on a card it never uses.
        _model_devices  = {p.device for p in model.parameters() if p.device.type == "cuda"}
        _model_devices |= {b.device for b in model.buffers()    if b.device.type == "cuda"}
        for _device in _model_devices:
            torch.cuda.synchronize(_device)
        if _model_devices:
            torch.cuda.empty_cache()

        # Convert any remaining bfloat16 parameters
        for name, param in model.named_parameters():
            if hasattr(param, "_pre_set_compute_dtype"):
                _cast_data(param, param._pre_set_compute_dtype)
            elif param.dtype == torch.bfloat16:
                _cast_data(param, torch.float16)

        # Also convert buffers (like position embeddings)
        for name, buffer in model.named_buffers():
            if hasattr(buffer, "_pre_set_compute_dtype"):
                _cast_data(buffer, buffer._pre_set_compute_dtype)
            elif buffer.dtype == torch.bfloat16:
                _cast_data(buffer, torch.float16)
    elif correct_dtype == torch.float16:
        # A pre-quantized checkpoint keeps its skipped layers and biases in the bfloat16 it was saved in. On a GPU without bfloat16 (T4) Inductor skips every graph reading one, so a non-reentrant checkpoint recompute stops matching its forward (unsloth#3459).
        # A module pin covers its whole subtree: the pass below moves it with module.to().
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
        # The casts are async and a later empty_cache() releases cached blocks on every device, see above.
        for _device in _cast_devices:
            torch.cuda.synchronize(_device)
    pass

    # Upcast ot downcast if explicitly set
    for name, module in model.named_modules():
        if hasattr(module, "_pre_set_compute_dtype"):
            _module_to(module, module._pre_set_compute_dtype)
    pass

    # Correct dtype
    def __fix_dtype(config):
        if not hasattr(config, "to_dict"): return
        dicts = config.to_dict()
        for key, value in dicts.items():
            if key == "torch_dtype" or key == "dtype":
                setattr(config, key, correct_dtype)
            else:
                # getattr's default only covers AttributeError, and transformers
                # >= 5.15 raises AmbiguousGlobalPerLayerAttributeError straight
                # out of PretrainedConfig.__getattribute__ for any attribute
                # that varies per layer on a heterogeneous config. So reading a
                # key that to_dict() itself just listed can raise, and it kills
                # the whole load: unsloth/gemma-4-E2B-it on transformers 5.15.1
                # dies here on 'head_dim' before a single weight is touched.
                #
                # Not fatal, because of what this walk is FOR. It descends
                # looking for nested config objects that might carry a dtype
                # key; a per-layer scalar like head_dim is never one, so an
                # unreadable key has nothing to contribute either way.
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

    # We now set actual dtypes in config; the torch.dtype -> dtype transition's
    # auto conversion is unstable, so patch_to_dict() stringifies any torch.dtype
    # when saving / serializing the config.
    patch_to_dict()

    # Check all params and patch!
    for name, module in model.named_modules():
        if isinstance(module, (Bnb_Linear4bit, Peft_Linear4bit)):
            weight = module.weight
            # Some vision models (e.g. Llama-3.2-11B-Vision, granite-vision) lack quant_state
            if not hasattr(weight, 'quant_state'):
                print(f"Skipping {name}: no quant_state found")
                continue

            quant_state = weight.quant_state

            if hasattr(module, "_pre_set_compute_dtype"):
                setted_dtype = module._pre_set_compute_dtype
            else:
                setted_dtype = correct_dtype

            if type(quant_state) is list:
                # BnB defaults to float16; cast to correct dtype
                module.weight.quant_state[2] = setted_dtype
            else:
                # https://github.com/TimDettmers/bitsandbytes/pull/763/files
                quant_state.dtype = setted_dtype
            pass

            if hasattr(module, "compute_dtype"):
                module.compute_dtype = setted_dtype
        elif not do_forced_float32:
            # Fused MoE expert stacks quantized in place (bare Params4bit, moe_utils_bnb4bit) dequantize to
            # quant_state.dtype too. A pre-quantized checkpoint stores the dtype it was quantized in, so one
            # made in bfloat16 would dequantize its experts in bfloat16 on a float16 GPU (T4: slower, more
            # memory, and not the float16 weights a quantize-on-load gives). A quantize-on-load stack already
            # has the load dtype here; forced float32 keeps the stacks as loaded.
            setted_dtype = getattr(module, "_pre_set_compute_dtype", correct_dtype)
            for param in module.parameters(recurse = False):
                quant_state = getattr(param, "quant_state", None)
                if quant_state is None or type(quant_state) is list:
                    continue
                if getattr(quant_state, "dtype", None) in (torch.float16, torch.bfloat16, torch.float32) \
                    and setted_dtype in (torch.float16, torch.bfloat16, torch.float32):
                    quant_state.dtype = setted_dtype
        pass
        # Downcast RoPE embedding to correct data type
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
    if not fix_embeddings: return model, tokenizer

    # Check if torch.nn.Embedding seen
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

    # New rows need the real weights: load what accelerate offloads, and offload the grown modules again at the end.
    offload_again, output_device = [], old_output_embedding.device
    if is_torch_embedding and (tokenizer is not None) and (len(tokenizer) > old_input_embedding.shape[0]):
        for get_module in (model.get_input_embeddings, model.get_output_embeddings):
            hook = _load_offloaded_module(get_module())
            if hook is not None: offload_again.append((get_module, hook))
        if offload_again:
            old_input_embedding = model.get_input_embeddings().weight
            if not packed_output and old_output_embedding.numel() != 0:
                old_output_embedding = model.get_output_embeddings().weight

    # DeepSpeed ZeRO-3 partitioned the weights at load (1-D empty placeholders, real shape in ds_shape):
    # rebuilding the modules around them asserts 2-D (unsloth#225); resize_token_embeddings is ZeRO-3 aware.
    zero3_partitioned = hasattr(old_input_embedding, "ds_shape")
    if is_torch_embedding and zero3_partitioned and (tokenizer is not None) and \
        (len(tokenizer) > old_input_embedding.ds_shape[0]):
        model.resize_token_embeddings(len(tokenizer))

    # Native FSDP2 sharded loading leaves this rank only its rows of the table, tagged on the Parameter: a short chunk is
    # not a short table, and a rebuilt module would lose the tag.
    chunk = getattr(old_input_embedding, "_unsloth_fsdp2_preload", None)
    partitioned = zero3_partitioned or (chunk is not None and chunk["world"] > 1)

    # torchao and meta tensors all report address 0, which does not mean a shared weight.
    is_tied = (old_input_embedding is old_output_embedding) \
        or (old_input_embedding.data_ptr() == old_output_embedding.data_ptr() != 0) \
        or getattr(model.config, "tie_word_embeddings", False)

    # Check pad token's id -> we need to expand the embedding
    if is_torch_embedding and not partitioned and (tokenizer is not None) and (len(tokenizer) > old_input_embedding.shape[0]):
        # Workaround randomnly fixes it for torch versions < 2.
        requires_grad = old_input_embedding.requires_grad
        old_input_embedding.requires_grad_(False)
        # Quantized heads (bitsandbytes, torchao), custom head modules and heads with their own row count keep their rows:
        # they cannot be averaged or resized, or do not follow the embedding.
        plain_output = old_output_embedding.numel() != 0 and old_output_embedding.is_floating_point() \
            and type(old_output_embedding.data) is torch.Tensor and isinstance(model.get_output_embeddings(), torch.nn.Linear)
        output_rows = model.get_output_embeddings().out_features if packed_output else old_output_embedding.shape[0]
        if not is_tied and (packed_output or plain_output) and output_rows == old_input_embedding.shape[0]:
            # config.vocab_size covers the untied lm_head too: left short, a full save cannot be reloaded.
            old_input_embedding, old_output_embedding = _grow_untied_embeddings(model, len(tokenizer))
        else:
            old_input_embedding.resize_(len(tokenizer), old_input_embedding.shape[1])
        old_input_embedding.requires_grad_(requires_grad)

        # Fix up all vocab sizes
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

    # accelerate keeps weights that do not fit the card in RAM or on disk (meta here), and only the module's own hook
    # can load them: a module rebuilt around, or tied to, the empty weight could never run.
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

    # We also do this for the lm_head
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

    # Must tie lm_head and embed_tokens if they are tied!
    # Otherwise error will occur on saving models ie use save_model
    if is_tied and not partitioned and not input_offloaded and not output_offloaded: model.tie_weights()

    if offload_again:
        from accelerate.hooks import add_hook_to_module
        for get_module, hook in offload_again: add_hook_to_module(get_module(), hook)
        # A tied lm_head that was not offloaded took the table grown in RAM: it has no hook, so it needs its card back.
        if is_tied and old_output_embedding.numel() != 0 and output_device.type != "meta":
            _move_weight(model.get_output_embeddings(), output_device)

    # For pipeline parallel models, we need to set the device for each layer for easier access later
    x, found_layers = get_model(model)
    if found_layers:
        for layer in x.layers:
            verify_and_set_device(layer)
    pass

    # Clear deleted GPU items
    collect_garbage(after = torch.xpu.empty_cache if DEVICE_TYPE == "xpu" else torch.cuda.empty_cache)
    return model, tokenizer
pass


def patch_compiled_autograd():
    # Fixes double compilation of functions during gradient checkpointing
    # See https://github.com/pytorch/pytorch/issues/135298
    # All Unsloth Zoo code licensed under LGPLv3
    import inspect, re

    # From https://github.com/pytorch/pytorch/pull/135795/files
    import torch._dynamo.compiled_autograd
    fx = torch._dynamo.compiled_autograd.AutogradCompilerInstance.end_capture
    if fx.__name__ == "unsloth_end_capture": return
    source = inspect.getsource(fx)
    # torch >= 2.7 renamed `with disable()` to `with _disable()`. Either means upstream already wraps compiled_fn; no-op.
    if "with disable()" in source or "with _disable()" in source: return
    spaces = source.find("def")
    source = source.split("\n")
    source = "\n".join(x[spaces:] for x in source)
    old = "return compiled_fn(inputs, sizes, scalars, hooks)"
    match = re.search(r"\n([ ]{1,})return compiled_fn", source)
    n = len(match.group(1)) if match else 0
    source = source.replace(old, f"with disable():\n{' '*(n + 4)}{old}")
    source = source.replace("def end_capture", "def unsloth_end_capture", 1)

    # Import items to make the function executable
    all_items = dir(torch._dynamo.compiled_autograd)
    good_items = [x for x in all_items if not x.startswith("__") and x in source]
    exec("from torch._dynamo.compiled_autograd import (" + ", ".join(x for x in good_items) + ")", globals())
    exec(source, globals())
    # Defined by the exec(source, globals()) directly above.
    torch._dynamo.compiled_autograd.AutogradCompilerInstance.end_capture = unsloth_end_capture  # noqa: F821

    # From https://github.com/pytorch/pytorch/pull/135795/files
    try:
        import torch._dynamo.variables.misc
        engine_variable = torch._dynamo.variables.misc.AutogradEngineVariable
        fx = engine_variable.call_method
    except:
        return
    # torch 2.15 moved queue_callback into its own method (already on the new name) and inherits call_method.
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

    # Import items to make the function executable
    all_items = dir(torch._dynamo.variables.misc)
    good_items = [x for x in all_items if not x.startswith("__") and x in source]
    exec("from torch._dynamo.variables.misc import (" + ", ".join(x for x in good_items) + ")", globals())
    exec(source, globals())
    # Defined by the exec(source, globals()) directly above.
    torch._dynamo.variables.misc.AutogradEngineVariable.call_method = unsloth_call_method  # noqa: F821
    return
pass


# utility function to help BC with old module hierarchy for transformers >=4.52.0
def check_conversion_mappings(model, current_key_name_str, skip_modules):
    # model_root_cls is None if there are no conversion_mappings or no _root_cls
    model_root_cls = getattr(model, "_root_cls", model if hasattr(model, "_checkpoint_conversion_mapping") else None)
    if model_root_cls is None:
        return False
    if hasattr(model_root_cls, "_checkpoint_conversion_mapping") and len(model_root_cls._checkpoint_conversion_mapping) > 0:
        # Non-empty conversion_mappings => transformers >=4.52.0. We can't tell
        # if the skip-module naming is new or old, so reverse-map the key (per
        # save_pretrained in transformers.modeling_utils) and re-check, which
        # covers the old-module-hierarchy case that still needs the BC skip.
        reverse_conversion_mappings = {v: k for k, v in model_root_cls._checkpoint_conversion_mapping.items()}
        new_current_key_names_str = current_key_name_str
        for pattern, replacement in reverse_conversion_mappings.items():
            try:
                replacement = replacement.lstrip("^")  # strip unneeded chars/patterns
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
    """Attach the parent's class so the child can inspect it later."""
    child._root_cls = parent_type


def _unmark_parent(child):
    """Remove the temporary _root_cls attribute if present."""
    if hasattr(child, "_root_cls"):
        delattr(child, "_root_cls")


def parsed_statement(code: str) -> ast.stmt:
    """Parse a one-liner into a single statement node."""
    return ast.parse(code).body[0]


class WrapRecursiveCall(ast.NodeTransformer):
    function_name = "_replace_with_bnb_linear"
    mark_statement = parsed_statement(
        '_mark_parent(module, model._root_cls '
        'if hasattr(model, "_root_cls") else type(model))'
    )
    unmark_statement = parsed_statement('_unmark_parent(module)')

    def visit_Assign(self, node: ast.Assign):
        """Wrap each `_replace_with_bnb_linear(...)` call in try/finally that
        marks the parent class before the call and unmarks it after."""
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
# New keys only: 4.x saves packed the routers its matcher missed (`mlp.gate`), so suffix-matching those breaks reloads.
_BNB_SUFFIX_MATCH_KEYS = frozenset(("moe.gate",))


def _add_suffix_match_to_bnb_skip(source: str) -> str:
    return source.replace(
        _BNB_SKIP_MATCH,
        _BNB_SKIP_MATCH + ' or (key in _BNB_SUFFIX_MATCH_KEYS and current_key_name_str.endswith("." + key))',
        1,
    )


# Patch for dynamic 4bit quantization
import inspect
try:
    import transformers.integrations.bitsandbytes as _transformers_bnb
except Exception:
    # Catch Exception, not just ImportError: transformers imports bitsandbytes at module scope, and a torch-mismatched bitsandbytes fails with AttributeError.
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

    # Patch recursive calls to mark the parent class, so it can be reached when checking for conversion_mappings.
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

        # will raise error if patch fails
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
        # Fall back to original source without the mark/unmark patches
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
        indentation = match.group(1)  # Captured indentation
        line_content = match.group(2) # The line 'current_key_name.append(name)'

        indented_breakpoint_code = "\n".join([f"{indentation}{line}" for line in score_code.splitlines()])

        return f"{indentation}{line_content}\n{indented_breakpoint_code}"

    source = re.sub(pattern, add_score_code, source, flags=re.MULTILINE)

    exec(source, globals())
    # Defined by the exec(source, globals()) directly above.
    _transformers_bnb._replace_with_bnb_linear = _unsloth_replace_with_bnb_linear  # noqa: F821
pass

# transformers 5.x, or a bitsandbytes too broken to import (_transformers_bnb None).
if _transformers_bnb is None or not hasattr(_transformers_bnb, "_replace_with_bnb_linear"):
    from .quantization_skip_names import patch_should_convert_module
    patch_should_convert_module(_transformers_bnb)
pass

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
