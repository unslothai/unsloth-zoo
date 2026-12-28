# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "TEMPORARY_PATCHES", 
    "torch_compile_options",
    "UNSLOTH_ENABLE_LOGGING",
    "UNSLOTH_COMPILE_DISABLE",
    "UNSLOTH_COMPILE_DISABLE_PARTIAL",
    "get_torch_compile_options",
    "combo_kernels_supported",
    "is_transformers_v5_moe_quantization_available",
    "logger",
    "torch_compile",
    "_torch_compile",
    "compile_mask_builder",
    "_raw_torch_compile",
    "unwrap_already_compiled",
    "flatten_for_elementwise_norm",
    "unwrap_norm_weight",
    "CHUNK_ALIGN_ROWS",
    "chunk_row_bounds",
    "publish_to_modeling_module",
    "RESCOPE_PATCH_FLAG",
    "WRAPPER_INNER_ATTR",
]

import contextlib
import os
import sys
import logging
from unsloth_zoo.log import logger
from unsloth_zoo.torch_config import tag_inductor_cache
import functools
UNSLOTH_ENABLE_LOGGING  = os.environ.get("UNSLOTH_ENABLE_LOGGING",  "0") == "1"
UNSLOTH_COMPILE_DISABLE = os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial",)
UNSLOTH_COMPILE_DISABLE_PARTIAL = os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") == "partial"

RESCOPE_PATCH_FLAG = "_unsloth_zoo_patched_composite_prefix_renaming"

# Not __wrapped__: rescope unwraps it to find its target and would replace a surviving wrapper.
WRAPPER_INNER_ATTR = "_unsloth_wrapper_inner"

import inspect
import torch
# torch 2.4 does not load torch._inductor.config on `import torch`.
import torch._inductor.config
inductor_config_source = inspect.getsource(torch._inductor.config)


def _disable_torch_2_9_0_cpp_symbolic_shape_guards():
    # Only torch 2.9.0: these guards drop a duck-sizing equality, so Gemma3 generate() asserts in Inductor.
    if not torch.__version__.startswith("2.9.0"): return False
    try:
        import torch._dynamo.config as dynamo_config
        if not getattr(dynamo_config, "enable_cpp_symbolic_shape_guards", False): return False
        dynamo_config.enable_cpp_symbolic_shape_guards = False
        return True
    except Exception:
        return False
pass
_disable_torch_2_9_0_cpp_symbolic_shape_guards()


def _torch_major_minor():
    import re
    found = re.match(r"(\d+)\.(\d+)", torch.__version__)
    return (int(found.group(1)), int(found.group(2))) if found else (0, 0)
pass


def _mix_order_reduction_is_buggy():
    """Mix-order reduction writes wrong trainable-norm gradients in torch 2.10-2.14, fixed in 2.15."""
    if os.environ.get("UNSLOTH_MIX_ORDER_REDUCTION", "0") == "1": return False
    try:
        import torch._inductor.config as inductor_config
    except Exception:
        return False
    if not hasattr(getattr(inductor_config, "triton", None), "mix_order_reduction"): return False
    return (2, 10) <= _torch_major_minor() < (2, 15)
pass


def _rand4x_is_buggy():
    """2.13 / 2.14 tl.rand4x dropout gives a different mask under no_grad, so a reentrant checkpoint
    recompute mismatches its forward. 2.15 adds config.use_rand4x (off); TORCHINDUCTOR_USE_RAND4X=1 keeps it."""
    if os.environ.get("TORCHINDUCTOR_USE_RAND4X", "0") == "1": return False
    try:
        import torch._inductor.config as inductor_config
        from torch._inductor.codegen.triton import TritonOverrides
    except Exception:
        return False
    return hasattr(TritonOverrides, "_can_use_4x_random") and not hasattr(inductor_config, "use_rand4x")
pass


def _never_use_4x_random():
    return False
_never_use_4x_random._unsloth_rand4x_off = True


def combo_kernels_supported():
    """Off before torch 2.10: combo kernels give incompatible gradient sizes on 2.6."""
    forced = os.environ.get("UNSLOTH_COMBO_KERNELS", "")
    if forced in ("0", "1"): return forced == "1"
    return _torch_major_minor() >= (2, 10)
pass


_COMBO_DYNAMIC_REDUCTION = "Dynamic shape on reduction dimension is not supported"
def _has_dynamic_reduction(nodes):
    for node in nodes:
        try:
            if not node.is_reduction(): continue
            if getattr(node.group[1][-1], "free_symbols", None): return True
        except Exception:
            return True
    return False
pass


def _on_card_of(nodes):
    # The benchmark waits for the current card, then frees its buffers: on another card they were still in use.
    try:
        device = nodes[0].get_device()
        if device.type == "cuda" and device.index is not None: return torch.cuda.device(device)
    except Exception:
        pass
    return contextlib.nullcontext()
pass


def _wrap_speedup_by_combo_kernel(original):
    """Skip groups whose benchmark is banned (determinism) or whose dynamic reduction raises (torch 2.10-2.13)."""
    import torch._inductor.config as inductor_config
    from torch._inductor.virtualized import V
    dynamic_reduction_raises = (2, 10) <= _torch_major_minor() < (2, 14)

    @functools.wraps(original)
    def speedup_by_combo_kernel(self, *args, **kwargs):
        benchmark = getattr(inductor_config, "benchmark_combo_kernel", False)
        if getattr(inductor_config, "deterministic", False) and benchmark:
            return False
        if dynamic_reduction_raises and not benchmark:
            nodes = args[0] if args else kwargs.get("nodes", ())
            if _has_dynamic_reduction(nodes):
                return False
        try:
            graph = V.graph
            saved = (graph.removed_buffers, graph.inplaced_to_remove)
        except Exception:
            graph = None
        try:
            with _on_card_of(args[0] if args else kwargs.get("nodes")) if benchmark else contextlib.nullcontext():
                return original(self, *args, **kwargs)
        except RuntimeError as error:
            if _COMBO_DYNAMIC_REDUCTION not in str(error):
                raise
            # < 2.14 benchmark_combo_kernel swaps in copies of these and restores them only on success.
            if graph is not None:
                graph.removed_buffers, graph.inplaced_to_remove = saved
            if UNSLOTH_ENABLE_LOGGING:
                logger.info(f"Unsloth: Inductor combo kernel skipped (dynamic persistent reduction): {error}")
            return False
    speedup_by_combo_kernel._unsloth_deterministic_skip = True
    speedup_by_combo_kernel._unsloth_dynamic_reduction_skip = True
    return speedup_by_combo_kernel
pass


def patch_combo_kernel_benchmark_for_deterministic():
    """Checked per group: determinism is often enabled after import."""
    try:
        from torch._inductor.scheduler import Scheduler
    except Exception:
        return False
    original = getattr(Scheduler, "speedup_by_combo_kernel", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_dynamic_reduction_skip", False):
        return True
    Scheduler.speedup_by_combo_kernel = _wrap_speedup_by_combo_kernel(original)
    return True
pass


def patch_backward_strides_stay_symbolic():
    """torch < 2.15 writes the first batch's saved-tensor strides into a dynamic backward graph, so another length fails."""
    if os.environ.get("UNSLOTH_SYMBOLIC_BACKWARD_STRIDES", "1") == "0": return False
    import torch._inductor.output_code as output_code
    import torch._inductor.utils as inductor_utils
    from torch._guards import TracingContext
    original = inductor_utils.set_tracing_context_output_strides
    if getattr(original, "_unsloth_symbolic_strides", False): return True
    if "fakify_first_call" not in original.__code__.co_names: return False

    @functools.wraps(original)
    def set_tracing_context_output_strides(*args, **kwargs):
        context = TracingContext.try_get()
        if context is None: return original(*args, **kwargs)
        # The original keeps the symbols when this is set, as torch 2.15 always does.
        before, context.fakify_first_call = context.fakify_first_call, True
        try:
            return original(*args, **kwargs)
        finally:
            context.fakify_first_call = before
    set_tracing_context_output_strides._unsloth_symbolic_strides = True
    tag_inductor_cache(INDUCTOR_STRIDES_CACHE_TAG)
    inductor_utils.set_tracing_context_output_strides = set_tracing_context_output_strides
    output_code.set_tracing_context_output_strides = set_tracing_context_output_strides
    return True
pass


def _adds_onto_a_product(node):
    """The first argument is a matrix product of the output's shape and dtype, and not an operand as well."""
    import torch._inductor.config as inductor_config
    # Autotuning and native matmul have their own Triton kernels for addmm.
    if inductor_config.max_autotune or inductor_config.max_autotune_gemm or inductor_config.triton.native_matmul:
        return False
    aten, first = torch.ops.aten, node.args[0]
    if getattr(first, "target", None) not in (aten.addmm.default, aten.addmm_.default, aten.mm.default):
        return False
    from torch._inductor.fx_utils import get_node_storage
    storage = get_node_storage(first)
    # Inductor looks only for reads after this node, not in it.
    if storage is None or any(get_node_storage(operand) in (None, storage) for operand in node.args[1:3]):
        return False
    new, old = node.meta.get("val"), first.meta.get("val")
    if new is None or old is None or new.dtype != old.dtype or new.dim() != old.dim():
        return False
    from torch.fx.experimental.symbolic_shapes import statically_known_true
    return all(statically_known_true(a == b) for a, b in zip(new.shape, old.shape))


def _lower_addmm_in_place():
    from torch._inductor import ir, lowering
    from torch._inductor.kernel import mm  # noqa: F401 registers extern_kernels.addmm
    from torch._inductor.virtualized import V
    aten = torch.ops.aten

    class AddmmInPlace(ir.ExternKernelOut):
        """Inductor's own addmm(..., out = ) call with the first argument as `out`."""
        def should_allocate(self): return False
        def get_mutation_names(self): return [self.input_name(0)]
        def codegen_reference(self, writer = None): return self.inputs[0].codegen_reference(writer)

    @lowering.register_lowering(aten.addmm_.default, type_promotion_kind = None)
    def addmm_(out, mat1, mat2, *, beta = 1, alpha = 1):
        inputs = [ir.ExternKernel.realize_input(x) for x in (out, mat1, mat2)]
        V.graph.mark_buffer_mutated(inputs[0].get_name())
        AddmmInPlace(
            ir.NoneLayout(device = out.get_device()), inputs, kwargs = {"alpha": alpha, "beta": beta},
            python_kernel_name = "extern_kernels.addmm", cpp_kernel_name = "at::addmm_out",
            ordered_kwargs_for_cpp_kernel = ("beta", "alpha"), op_overload = aten.addmm.out,
        )
        # Not a new buffer: memory planning would reuse `out` while the result still lives in it (torch 2.10 - 2.13).
        return out
    lowering.add_needs_realized_inputs(aten.addmm_.default)
pass


def patch_addmm_in_place():
    """Compiled out + X @ W writes into `out` when nothing reads `out` later (Inductor checks that). With a second
    buffer cuBLAS copies first, and picks a slower kernel on some GPUs (RTX 30)."""
    if _torch_major_minor() < (2, 10): return False
    from torch._inductor import lowering
    from torch._inductor.fx_passes import reinplace
    aten, table = torch.ops.aten, reinplace.inplaceable_ops
    if aten.addmm.default in table: return True
    entry = reinplace.InplaceableOp(aten.addmm_.default, 0, _adds_onto_a_product)
    if aten.addmm_.default not in lowering.lowerings: _lower_addmm_in_place()
    tag_inductor_cache(ADDMM_IN_PLACE_CACHE_TAG)
    table[aten.addmm.default] = entry
    return True
pass


INDUCTOR_CORRECTNESS_CACHE_TAG = "unsloth/inductor-rand4x-off"
INDUCTOR_STRIDES_CACHE_TAG = "unsloth/inductor-symbolic-strides"
ADDMM_IN_PLACE_CACHE_TAG = "unsloth/addmm-out-is-self"
def apply_inductor_correctness_workarounds():
    active = []
    if _mix_order_reduction_is_buggy():
        try:
            import torch._inductor.config as inductor_config
            from unsloth_zoo.torch_config import set_torch_config
            # torch >= 2.12 config is per thread; checkpoint recompute compiles on autograd's thread.
            set_torch_config(inductor_config, "triton.mix_order_reduction", False)
            active.append("mix_order_reduction")
        except Exception as error:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not disable Inductor mix-order reduction: {error}")
    if _rand4x_is_buggy():
        try:
            from torch._inductor.codegen.triton import TritonOverrides
            if not getattr(TritonOverrides._can_use_4x_random, "_unsloth_rand4x_off", False):
                TritonOverrides._can_use_4x_random = staticmethod(_never_use_4x_random)
            tag_inductor_cache(INDUCTOR_CORRECTNESS_CACHE_TAG)
            active.append("rand4x")
        except Exception as error:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not disable Inductor rand4x dropout: {error}")
    try:
        if patch_backward_strides_stay_symbolic():
            active.append("symbolic_backward_strides")
    except Exception as error:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(f"Unsloth: Could not keep Inductor backward strides symbolic: {error}")
    if combo_kernels_supported():
        try:
            if patch_combo_kernel_benchmark_for_deterministic():
                active.append("deterministic_combo_kernels")
        except Exception as error:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not guard combo-kernel benchmarking under determinism: {error}")
    try:
        if patch_addmm_in_place():
            active.append("addmm_in_place")
    except Exception as error:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(f"Unsloth: Compiled addmm keeps a second buffer: {error}")
    if active and UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: torch {torch.__version__} Inductor correctness workarounds: {', '.join(active)}")
    return active
pass
apply_inductor_correctness_workarounds()

def _persistent_tma_matmul_ok():
    # torch 2.12+ TMA templates guard every GEMM size, so _scaled_mm recompiles (pytorch issue 172925).
    import re
    found = re.match(r"(\d+)\.(\d+)", torch.__version__)
    return found is not None and (int(found.group(1)), int(found.group(2))) < (2, 12)
pass

def _triton_block_ptr_ok():
    # Triton 3.9 (torch 2.15) dropped block pointers: Inductor then warns at codegen and ignores the flag.
    try:
        from torch.utils._triton import has_triton_block_ptr
        return bool(has_triton_block_ptr())
    except ImportError:
        pass
    try:
        import triton.language as tl
    except Exception:
        return False
    return hasattr(tl, "make_block_ptr") and hasattr(tl, "advance")
pass

# Skip TORCHINDUCTOR_COMPILE_THREADS once vLLM is imported: vllm/env_override.py always sets it to "1".
_USER_COMPILE_THREADS = (
    os.environ.get("UNSLOTH_COMPILE_THREADS"),
    None if "vllm" in sys.modules else os.environ.get("TORCHINDUCTOR_COMPILE_THREADS"),
)


def requested_compile_threads():
    for value in _USER_COMPILE_THREADS:
        try:
            if value is not None and int(value) >= 1:
                return int(value)
        except ValueError:
            pass
    return None
pass

@functools.lru_cache(1)
def determine_compile_threads():
    # https://github.com/pytorch/pytorch/blob/ab2294d8289a7757a2fc321cdefac88e2b378edf/torch/_inductor/config.py#L771
    # Windows must use 1 thread: https://github.com/unslothai/unsloth-zoo/pull/187
    if sys.platform == "win32": return 1
    if os.environ.get("UNSLOTH_FORCE_SINGLE_COMPILE_WORKER", "0") == "1": return 1
    requested = requested_compile_threads()
    if requested is not None: return requested
    try:    cpu_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError): cpu_count = os.cpu_count() or 1
    return min(32, max(4, cpu_count))
pass

@functools.lru_cache(1)
def is_transformers_v5_moe_quantization_available():
    try:
        from transformers.core_model_loading import WeightConverter
        from transformers.integrations import moe as transformers_moe
        from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
    except (ImportError, AttributeError):
        return False

    return (
        WeightConverter is not None
        and getattr(Bnb4BitHfQuantizer, "param_needs_quantization", None) is not None
        and getattr(transformers_moe, "ALL_EXPERTS_FUNCTIONS", None) is not None
        and (
            getattr(transformers_moe, "grouped_mm_experts_forward", None) is not None
            or getattr(transformers_moe, "batched_mm_experts_forward", None) is not None
        )
    )

def allow_inductor_pool_aliasing():
    """torch >= 2.11's alias check on Inductor's pool op raises under inference_mode when CI is set."""
    try:
        # Import torch._dynamo first; runtime_wrappers' circular import breaks torch.compile.
        import torch._dynamo
        import torch._functorch._aot_autograd.runtime_wrappers as runtime_wrappers
    except Exception:
        return
    check = getattr(runtime_wrappers, "_check_custom_op_aliasing", None)
    if check is None or getattr(check, "_unsloth_skips_alloc_from_pool", False):
        return

    def _check_custom_op_aliasing(name, *args, **kwargs):
        if name == "inductor::_alloc_from_pool":
            return None
        return check(name, *args, **kwargs)
    _check_custom_op_aliasing._unsloth_skips_alloc_from_pool = True
    runtime_wrappers._check_custom_op_aliasing = _check_custom_op_aliasing
pass

def get_torch_compile_options(
    epilogue_fusion = True,
    max_autotune = False,
    shape_padding = True,
    debug = False,
    cudagraphs = False,
    coordinate_descent_tuning = False,
    logging = False,
    combo_kernels = False,
    group_fusion = True,
    memory_planning = True,
    multi_kernel = False,
    use_block_ptr = False,
):
    UNSLOTH_COMPILE_DEBUG         = os.environ.get("UNSLOTH_COMPILE_DEBUG",         "0") == "1"
    UNSLOTH_COMPILE_MAXIMUM       = os.environ.get("UNSLOTH_COMPILE_MAXIMUM",       "0") == "1"
    UNSLOTH_COMPILE_IGNORE_ERRORS = os.environ.get("UNSLOTH_COMPILE_IGNORE_ERRORS", "0") == "1"
    if UNSLOTH_ENABLE_LOGGING: logging = True

    multi_kernel = 1 if multi_kernel else 0
    if memory_planning: allow_inductor_pool_aliasing()

    try:
        # `import torch._inductor` would make `torch` local, unset below if the import fails.
        from torch._inductor import async_compile
        from torch.hub import tqdm
        def replaced_tqdm(*args, **kwargs):
            kwargs["desc"] = "Unsloth: Compiling kernels"
            return tqdm(*args, **kwargs)
        async_compile.tqdm = replaced_tqdm
    except:
        print("Unsloth: Failed editing tqdm to replace Inductor Compilation:")
    pass

    torch_compile_options = {
        "epilogue_fusion"           : epilogue_fusion,
        "max_autotune"              : max_autotune,
        "shape_padding"             : shape_padding,
        "trace.enabled"             : UNSLOTH_COMPILE_DEBUG or debug,
        "triton.cudagraphs"         : cudagraphs,
        "debug"                     : UNSLOTH_COMPILE_DEBUG or debug,
        "dce"                       : True,
        "memory_planning"           : memory_planning,
        "coordinate_descent_tuning" : coordinate_descent_tuning or UNSLOTH_COMPILE_MAXIMUM,
        "trace.graph_diagram"       : UNSLOTH_COMPILE_DEBUG or debug,
        "compile_threads"           : determine_compile_threads(),
        "disable_progress"          : not logging,
        "verbose_progress"          : logging,

        "triton.multi_kernel"       : multi_kernel, # RuntimeError: name 'multi_kernel_0' is not defined
        "triton.use_block_ptr"      : bool(use_block_ptr) and _triton_block_ptr_ok(),
        "triton.enable_persistent_tma_matmul" : _persistent_tma_matmul_ok(),
        "triton.autotune_at_compile_time"     : False,
        "triton.cooperative_reductions"       : False,
        # cuda.use_fast_math is left out: it causes incompatible gradient sizes on torch 2.6.
        "combo_kernels"                       : combo_kernels,
        # ROCm: benchmarking combo groups slows the cold compile.
        "benchmark_combo_kernel"              : getattr(torch.version, "hip", None) is None,
        "combo_kernel_foreach_dynamic_shapes" : True,
    }
    # Options outrank the global config, so carry the 2.10-2.14 correctness workaround here too.
    if _mix_order_reduction_is_buggy():
        torch_compile_options["triton.mix_order_reduction"] = False
    final_torch_compile_options = {}
    dropped = []
    for key, value in torch_compile_options.items():
        splits = key.split(".")
        if all(k in inductor_config_source for k in splits):
            final_torch_compile_options[key] = value
        else:
            dropped.append(key)
    if dropped and UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: torch {torch.__version__} has no Inductor option(s) {dropped}; skipped.")
    return final_torch_compile_options
pass
torch_compile_options = get_torch_compile_options(
    epilogue_fusion = True,
    max_autotune = False,
    shape_padding = True,
    debug = False,
    cudagraphs = False,
    coordinate_descent_tuning = False,
    logging = UNSLOTH_ENABLE_LOGGING,
    combo_kernels = False,
    memory_planning = False,
    multi_kernel = False,
    use_block_ptr = False,
)

from typing import Any, Callable, TypeVar
F = TypeVar("F", bound=Callable[..., Any])
def noop(*args: Any, **kwargs: Any):
    if args and callable(args[0]):
        return torch.compiler.disable(args[0]) # type: ignore[return-value]

    def _decorator(func: F) -> F:
        return torch.compiler.disable(func)
    return _decorator
pass

def unwrap_already_compiled(function):
    """torch 2.11+ hits a bare assert when compiling a functools.wraps copy of a compiled function."""
    seen = set()
    while callable(function) and hasattr(function, "get_compiler_config"):
        # Stop at bound methods: __wrapped__ is unbound, so following it drops the receiver.
        if getattr(function, "__self__", None) is not None: break
        inner = getattr(function, "__wrapped__", None)
        if not callable(inner) or id(inner) in seen: break
        seen.add(id(function))
        function = inner
    return function
pass


_UNCOMPILED_CALL_SITES: set = set()


def _compile_or_fall_back(*args, **kwargs):
    """utils is imported lazily because it imports this module."""
    # Pop `model` even when it is None: left in kwargs it collides with the positional function.
    function = args[0] if args and callable(args[0]) else None
    if function is None and "model" in kwargs:
        model = kwargs.pop("model")
        if callable(model): function = model

    if kwargs.get("fullgraph"):
        from .utils import torch_compile_with_fallback
        _compile = torch_compile_with_fallback(**kwargs)
    else:
        def _compile(function):
            from .utils import eager_under_zero3
            return eager_under_zero3(function, torch.compile(function, **kwargs))

    def decorate(function):
        function = unwrap_already_compiled(function)
        try:
            return _compile(function)
        except Exception as exception:
            label = getattr(function, "__qualname__", None) or repr(function)
            if label not in _UNCOMPILED_CALL_SITES:
                _UNCOMPILED_CALL_SITES.add(label)
                logger.warning(
                    f"Unsloth: torch.compile refused to wrap {label}; running "
                    f"it eagerly. Training and inference are unaffected apart "
                    f"from speed. ({type(exception).__name__}: {exception})"
                )
            return function
    if function is not None:
        return decorate(function)
    return decorate


if UNSLOTH_COMPILE_DISABLE:
    torch_compile = noop
    _raw_torch_compile = noop
else:
    torch_compile = functools.partial(
        _compile_or_fall_back,
        options = torch_compile_options,
    )
    _raw_torch_compile = functools.partial(
        torch.compile,
        options = torch_compile_options,
    )

if UNSLOTH_COMPILE_DISABLE:
    _torch_compile = noop
else:
    _torch_compile = functools.partial(
        _compile_or_fall_back,
    )


def compile_mask_builder(function):
    """Falls back to eager on Inductor codegen failures (torch 2.10 CPU C++ builds)."""
    compiled = _torch_compile(function, fullgraph = False, dynamic = True)
    if compiled is function:
        return function
    from .utils import _backend_compile_errors, _is_inductor_codegen_failure, _wants_hard_backend_failure
    errors = _backend_compile_errors()
    if not errors:
        return compiled
    label = getattr(function, "__name__", None) or repr(function)
    # Local latch: another region's step-boundary eager switch must not affect mask builders.
    eager = []

    @functools.wraps(function)
    def mask_builder(*args, **kwargs):
        if eager:
            return function(*args, **kwargs)
        if torch.compiler.is_compiling():
            return compiled(*args, **kwargs)
        try:
            return compiled(*args, **kwargs)
        except errors as e:
            if _wants_hard_backend_failure() or not _is_inductor_codegen_failure(e):
                raise
        eager.append(True)
        logger.warning(
            f"Unsloth: torch.compile could not generate code for {label}; running it eagerly from here. "
            f"Only speed is affected."
        )
        return function(*args, **kwargs)

    mask_builder._unsloth_compiled_func = compiled
    return mask_builder


def flatten_for_elementwise_norm(hidden_states):
    """Rank 2 drops rank and leading-dim guards from Dynamo's cache."""
    shape = hidden_states.shape
    return hidden_states.reshape(-1, shape[-1]), shape
pass


# Opt-in: aligned boundaries reorder the float32 per-chunk sums.
CHUNK_ALIGN_ROWS = 128 if os.environ.get("UNSLOTH_CE_CHUNK_ALIGN", "0").strip() == "1" else 0

def chunk_row_bounds(n_rows, chunks, align = CHUNK_ALIGN_ROWS):
    """None means keep torch.chunk."""
    if align <= 1 or chunks <= 1:
        return None
    cap = -(-n_rows // chunks)
    size = (cap // align) * align
    # A 1-row tail hits the K=1 head-gradient matmul bug.
    if size == 0 or 4 * size < 3 * cap or n_rows % size == 1:
        return None
    return list(range(0, n_rows, size)) + [n_rows]
pass


def unwrap_norm_weight(weight):
    """Dynamo pins static shapes for nn.Parameter even under dynamic = True; a view avoids that."""
    if weight is None: return None
    return weight.reshape(-1)
pass

def gemma_rms_normalize(norm, x):
    """transformers 5.28 inlined `_norm` into forward."""
    if hasattr(norm, "_norm"): return norm._norm(x)
    return x * torch.pow(x.pow(2).mean(-1, keepdim = True) + norm.variance_epsilon, -0.5)
pass

def publish_to_modeling_module(modeling_module, **names):
    """Without this, a patched forward's helpers raise NameError in the generated module."""
    for name, value in names.items():
        try:
            setattr(modeling_module, name, value)
        except Exception as e:
            # Not `warning_once`: transformers adds it later, so it may not exist yet.
            logger.warning(
                f"Unsloth: could not publish `{name}` to "
                f"{getattr(modeling_module, '__name__', modeling_module)}: {e}"
            )
pass

global TEMPORARY_PATCHES
TEMPORARY_PATCHES = []


def _maybe_compile(**kwargs):
    """Generated trainer modules import it from here, so keep it in this file."""
    if UNSLOTH_COMPILE_DISABLE or UNSLOTH_COMPILE_DISABLE_PARTIAL:
        return lambda fn: fn
    if not kwargs.get("fullgraph"):
        def decorate(function):
            return torch.compile(unwrap_already_compiled(function), **kwargs)
        return decorate
    from .utils import torch_compile_with_fallback
    return torch_compile_with_fallback(**kwargs)
