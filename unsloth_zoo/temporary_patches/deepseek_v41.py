# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""DeepSeek-V4.1 training fixes; no-ops without transformers' or Unsloth's native deepseek_v41 module."""

import importlib.util
import logging
import os
from contextlib import nullcontext
from functools import partial

import torch

# Only TEMPORARY_PATCHES from .common: the CPU runtime loads this file on its own (cpu/runtime.py).
from .common import TEMPORARY_PATCHES

UNSLOTH_ENABLE_LOGGING = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"
logger = logging.getLogger(__name__)

__all__ = [
    "patch_deepseek_v41_gradient_checkpointing",
    "patch_deepseek_v41_fake_quant_ste",
    "patch_deepseek_v41_grouped_lora",
    "patch_deepseek_v41_config_aliases",
    "patch_deepseek_v41_engram_table",
    "patch_deepseek_v41_moe",
    "prepare_compiled_checkpoint",
    "make_deepseek_v41_engram_table",
]


def _modeling():
    """transformers' deepseek_v41 if present, else native module Unsloth loaded; never imports unsloth."""
    try:
        if importlib.util.find_spec("transformers.models.deepseek_v41") is not None:
            from transformers.models.deepseek_v41 import modeling_deepseek_v41
            return modeling_deepseek_v41
    except Exception:
        pass
    return _native_modeling()


def _native_modeling():
    import sys
    module = sys.modules.get("unsloth.models.deepseek_v41.modeling")
    if module is not None and getattr(module, "DeepseekV41DecoderLayer", None) is not None:
        return module
    for name, module in list(sys.modules.items()):
        if name.endswith("deepseek_v41.modeling") and getattr(module, "DeepseekV41DecoderLayer", None) is not None:
            return module
    return None


REPLAY_STATS = {"runs": 0, "compressor_lora": 0, "indexer": 0}


def prepare_compiled_checkpoint():
    """Set specialize_float at load, before compiling: unspecialized floats reorder LoRA saves."""
    dynamo_config = getattr(getattr(torch, "_dynamo", None), "config", None)
    if dynamo_config is None or not hasattr(dynamo_config, "specialize_float"):
        return False
    dynamo_config.specialize_float = True
    return True


class _ReplayShared(dict):

    __slots__ = ("_snapshot",)


def _warm_triton_moe_configs(layer, hidden_states):
    """Tune Triton MoE configs eagerly first, else checkpoint forward and recompute trace different graphs."""
    if torch.compiler.is_compiling() or not isinstance(hidden_states, torch.Tensor):
        return
    mlp = getattr(layer, "mlp", None)
    experts = getattr(mlp, "experts", None)
    while experts is not None and hasattr(experts, "base_layer"):
        experts = experts.base_layer
    if (
        experts is None
        or not getattr(type(experts), "_unsloth_already_patched", False)
        or getattr(experts, "_unsloth_moe_configs", None) is not None
        or getattr(experts, "_unsloth_moe_configs_warmed", False)
    ):
        return
    experts._unsloth_moe_configs_warmed = True
    try:
        from unsloth_zoo.temporary_patches.moe_utils import get_forward_moe_backend

        backend = get_forward_moe_backend().__globals__
        if backend["select_moe_backend"]() == "unsloth_triton":
            _set_triton_moe_configs(experts, backend, hidden_states, int(getattr(getattr(mlp, "gate", None), "top_k", 1)))
    except Exception as error:
        logger.warning_once(
            "Unsloth: the kernels of the DeepSeek-V4.1 experts could not be set up before compiling "
            f"({type(error).__name__}: {error}). If training stops with a CheckpointError, set UNSLOTH_COMPILE_DISABLE=1."
        )
pass


def _run_mxfp4_experts_once(experts, backend, hidden_states, top_k):
    """The first call checks the kernels and notes the layouts: while compiling, that splits the layer into more graphs."""
    device = experts.gate_up_proj.device
    x = torch.zeros(1, int(experts.hidden_dim), device = device, dtype = hidden_states.dtype)
    index = torch.zeros(1, top_k, device = device, dtype = torch.long)
    try:
        with torch.no_grad():
            backend["forward_triton_grouped_gemm"](experts, x, index, torch.zeros(1, top_k, device = device))
    except Exception:
        pass  # The first compiled call does it then.
pass


def _set_triton_moe_configs(experts, backend, hidden_states, top_k):
    """Must match what forward_triton_grouped_gemm sets in its first call."""
    from unsloth.kernels.moe.autotune_cache import get_or_autotune_moe_kernels
    from unsloth_zoo.temporary_patches.moe_utils_bnb4bit import _moe_uses_bnb4bit_expert_weights

    hidden_dim, intermediate_dim = int(experts.hidden_dim), int(experts.intermediate_dim)
    multiple = backend["_TRITON_GROUPED_GEMM_DIM_MULTIPLE"]
    # accelerate moves the input to the layer's card only after this runs.
    device = experts.gate_up_proj.device
    if device.type != "cuda":
        device = hidden_states.device
        if not backend["_triton_moe_tensors_on_gpu"](None, hidden_states):
            return
    if hidden_dim % multiple or intermediate_dim % multiple:
        return
    if _moe_uses_bnb4bit_expert_weights(experts):
        dtype = backend["moe_compute_dtype"](hidden_states)
        dtypes = (dtype, dtype)
        kwargs = [backend["_moe_weight_dtype_kwargs"](get_or_autotune_moe_kernels, None, "", dtype, device)] * 2
    else:
        weights = [getattr(experts, name) for name in ("gate_up_proj", "down_proj")]
        dtypes = tuple(weight.dtype for weight in weights)
        # Other packed stacks (FP8, MXFP4) never reach these kernels in a compiled call.
        if any(backend["is_mxfp4_expert_param"](weight) for weight in weights):
            _run_mxfp4_experts_once(experts, backend, hidden_states, top_k)
            return
        if not all(weight in (torch.bfloat16, torch.float16, torch.float32) for weight in dtypes):
            return
        dtype = backend["_triton_moe_compute_dtype"](experts, hidden_states)
        kwargs = [
            backend["_moe_weight_dtype_kwargs"](get_or_autotune_moe_kernels, experts, name, dtype, device)
            for name in ("gate_up_proj", "down_proj")
        ]
    configs = [
        get_or_autotune_moe_kernels(
            num_experts = experts.num_experts, hidden_dim = k, intermediate_dim = n, top_k = top_k, dtype = dtype, **kw,
        )
        for k, n, kw in ((hidden_dim, intermediate_dim, kwargs[0]), (intermediate_dim, hidden_dim // 2, kwargs[1]))
    ]
    experts._unsloth_moe_configs = (intermediate_dim, *configs)
    experts._unsloth_moe_configs_key = (dtype, *dtypes, device)
    torch.cuda.empty_cache()
pass


def patch_deepseek_v41_gradient_checkpointing():
    modeling = _modeling()
    if modeling is None:
        return
    layer_cls = getattr(modeling, "DeepseekV41DecoderLayer", None)
    pretrained_cls = getattr(modeling, "DeepseekV41PreTrainedModel", None)
    if layer_cls is None or pretrained_cls is None:
        return
    if getattr(layer_cls.__call__, "_unsloth_patched", False):
        # A compiled cache replaces the indexer class after the first run, so wrap the new one too.
        _replay_indexer_selection(getattr(modeling, "DeepseekV41Indexer", None))
        return
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return
    if not issubclass(layer_cls, GradientCheckpointingLayer):
        return
    import inspect

    if "shared" not in inspect.signature(layer_cls.forward).parameters:
        return
    base_call = GradientCheckpointingLayer.__call__

    def stateful_call(*args, **kwargs):
        shared = kwargs.get("shared")
        # The native DeepseekV41GroupState is deliberately not a dict (FSDP2 would rebuild one), so accept it too.
        return shared is not None and (isinstance(shared, dict) or all(
            callable(getattr(shared, name, None)) for name in ("copy", "clear", "update", "items")
        ))

    def __call__(self, *args, **kwargs):
        shared = kwargs.get("shared")
        if self.training:
            # Non-checkpointed layers too: their first-call graphs would serve the recomputations.
            _warm_triton_moe_configs(self, args[0] if args else kwargs.get("hidden_states"))
        if not (self.gradient_checkpointing and self.training) or not stateful_call(*args, **kwargs):
            with _compressor_lora(self):
                return base_call(self, *args, **kwargs)
        snapshot = dict(shared.items())
        if isinstance(shared, dict):
            replay = _ReplayShared(shared)
            replay._snapshot = snapshot
        else:
            replay = shared.copy()
        kwargs["shared"] = replay
        # Same cache handling as GradientCheckpointingLayer.__call__.
        if kwargs.get("use_cache"):
            kwargs["use_cache"] = False
        if not getattr(self, "_can_checkpoint_with_cache", False):
            for key in ("cache", "past_key_values", "layer_past"):
                if kwargs.get(key) is not None:
                    kwargs[key] = None

        # The first run is the forward, later ones the recompute: the indexer's top-k is replayed, not re-scored.
        frame, scope = _selection_frame()
        passes = [0]

        def run(*inner_args, **inner_kwargs):
            REPLAY_STATS["runs"] += 1
            replay.clear()
            replay.update(snapshot)
            # transformers 5.23+ checkpoints `forward` itself: leaving the flag on would double-checkpoint.
            previous = self.gradient_checkpointing
            self.gradient_checkpointing = False
            replaying = passes[0] > 0
            passes[0] += 1
            try:
                with _compressor_lora(self), scope(frame, replaying):
                    return torch.nn.Module.__call__(self, *inner_args, **inner_kwargs)
            finally:
                self.gradient_checkpointing = previous

        # Never reentrant: shared KV leaves through `replay` and would be made under no_grad, losing gradients.
        out = _non_reentrant_checkpoint(self)(partial(run, **kwargs), *args, use_reentrant = False)
        shared.clear()
        shared.update(replay)
        return out

    _replay_indexer_selection(getattr(modeling, "DeepseekV41Indexer", None))
    # The port's own compressor, before a compiled cache replaces the class in the modeling module.
    _pooled_reads_weight(getattr(modeling, "DeepseekV41Compressor", None))
    _ORIGINAL_COMPRESSOR.append(getattr(modeling, "DeepseekV41Compressor", None))
    __call__._unsloth_patched = True
    # Read by block_swap_layer_major: such calls always checkpoint non-reentrantly.
    __call__._unsloth_non_reentrant_call = lambda args, kwargs: stateful_call(*args, **kwargs)
    layer_cls.__call__ = __call__
    pretrained_cls.supports_gradient_checkpointing = True
    # transformers#49249 copied the old flag onto each subclass at creation; only the new name still inherits.
    pretrained_cls.supports_activation_checkpointing = True
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: DeepSeek-V4.1 gradient checkpointing replays each layer with its own CSA2 group state.")
pass

TEMPORARY_PATCHES.append(patch_deepseek_v41_gradient_checkpointing)


def _no_selection_scope(frame, replay):
    return nullcontext()


def _gc_module():
    if not _GC_MODULE:
        try:
            from unsloth_zoo import gradient_checkpointing as gc_module
            if not hasattr(gc_module, "checkpoint_replayed_selection"):
                gc_module = None
        except Exception:
            gc_module = None
        _GC_MODULE.append(gc_module)
    return _GC_MODULE[0]


_GC_MODULE = []


def _selection_frame():
    """Routing frame and scope that let a no-grad selection op run once and its recompute reuse the result."""
    if not torch.is_grad_enabled() or os.environ.get("UNSLOTH_GC_REPLAY_SELECTION", "1") == "0":
        return None, _no_selection_scope
    gc_module = _gc_module()
    if gc_module is None:
        return None, _no_selection_scope
    return gc_module.CheckpointRoutingFrame(), gc_module._checkpoint_routing_scope


def _replay_indexer_selection(indexer_cls):
    """Under a checkpoint the recompute reuses the first pass's top-k indices and replays its `shared` writes."""
    import inspect

    if indexer_cls is None or getattr(indexer_cls.forward, "_unsloth_selection_replay", False):
        return
    original = indexer_cls.forward
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        return
    if "shared" not in signature.parameters:
        return

    def forward(self, *args, **kwargs):
        gc_module = None if torch.compiler.is_compiling() else _gc_module()
        if gc_module is None or getattr(gc_module._GC_ROUTING_TLS, "frame", None) is None:
            return original(self, *args, **kwargs)
        try:
            shared = signature.bind(self, *args, **kwargs).arguments.get("shared")
        except TypeError:
            shared = None
        if not (callable(getattr(shared, "items", None)) and callable(getattr(shared, "update", None))):
            return original(self, *args, **kwargs)

        def select():
            before = dict(shared.items())
            out = original(self, *args, **kwargs)
            REPLAY_STATS["indexer"] += 1
            return out, {k: v for k, v in shared.items() if before.get(k, _MISSING) is not v}

        out, written = gc_module.checkpoint_replayed_selection(("deepseek_v41_indexer", id(self)), select)
        shared.update(written)
        return out

    forward._unsloth_selection_replay = True
    forward._unsloth_original = original
    forward.__doc__ = original.__doc__
    indexer_cls.forward = forward


_MISSING = object()


def _non_reentrant_checkpoint(layer = None):
    """Unsloth's layer wrapper if bound (forces use_reentrant=False), else torch's, even if patched."""
    import torch.utils.checkpoint as ckpt
    bound = getattr(layer, "_gradient_checkpointing_func", None) or ckpt.checkpoint
    bound = getattr(bound, "func", bound)  # functools.partial(checkpoint, **gradient_checkpointing_kwargs)
    if hasattr(bound, "_unsloth_offloads"):
        return bound
    return (getattr(ckpt, "_unsloth_pristine_checkpoint", None) or getattr(ckpt, "_old_checkpoint", None)
            or ckpt.checkpoint)


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fn):
        return fn(x)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _straight_through(fn):
    def wrapper(x, *args, **kwargs):
        if not (torch.is_grad_enabled() and isinstance(x, torch.Tensor) and x.requires_grad):
            return fn(x, *args, **kwargs)
        return _StraightThrough.apply(x, lambda t: fn(t, *args, **kwargs))

    wrapper._unsloth_patched = True
    wrapper._unsloth_original = fn
    wrapper.__name__ = getattr(fn, "__name__", "fake_quant")
    wrapper.__doc__ = getattr(fn, "__doc__", None)
    return wrapper


def patch_deepseek_v41_fake_quant_ste():
    modeling = _modeling()
    if modeling is None:
        return
    patched = []
    for name in ("_fake_quant_fp8_block", "_fake_quant_fp4_block"):
        fn = getattr(modeling, name, None)
        if fn is None or getattr(fn, "_unsloth_patched", False):
            continue
        setattr(modeling, name, _straight_through(fn))
        patched.append(name)
    if patched and UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: DeepSeek-V4.1 straight-through gradients for {patched}.")
pass

TEMPORARY_PATCHES.append(patch_deepseek_v41_fake_quant_ste)


def patch_deepseek_v41_grouped_lora():
    grouped_cls = getattr(_modeling(), "DeepseekV41GroupedLinear", None)
    if grouped_cls is None:
        return
    from unsloth_zoo.grouped_linear_lora import install_grouped_linear_lora
    install_grouped_linear_lora([grouped_cls])
pass

TEMPORARY_PATCHES.append(patch_deepseek_v41_grouped_lora)


# Native routed experts carry asymmetric SwiGLU clamps in `_apply_gate`, which the backend calls.
def patch_deepseek_v41_moe():
    modeling = _native_modeling()
    if modeling is None:
        return
    experts_cls = getattr(modeling, "DeepseekV41Experts", None)
    if experts_cls is None or getattr(experts_cls, "_unsloth_already_patched", False):
        return
    if os.environ.get("UNSLOTH_DSV41_MOE_BACKEND", "1") == "0":
        return
    if __package__ != "unsloth_zoo.temporary_patches":
        # The CPU runtime loads this file standalone, where `.moe_utils` is unresolvable: keep the native loop.
        return
    try:
        from unsloth_zoo.temporary_patches.moe_utils import (
            extract_moe_lora_weights_for_grouped_mm,
            get_forward_moe_backend,
            patch_param_wrapper_for_moe,
        )
        from unsloth_zoo.temporary_patches.utils import patch_function
    except Exception:
        return
    patch_param_wrapper_for_moe()

    def _dsv41_lora_extractor(wrapper, weight_A, weight_B, scaling, num_experts):
        base = wrapper.get_base_layer() if hasattr(wrapper, "get_base_layer") else None
        name = getattr(wrapper, "parameter_name", None)
        hidden, inter = getattr(base, "hidden_dim", None), getattr(base, "intermediate_dim", None)
        dims = {"gate_up_proj": (hidden, None if inter is None else 2 * inter), "down_proj": (inter, hidden)}
        input_dim, output_dim = dims.get(name, (None, None))
        return extract_moe_lora_weights_for_grouped_mm(
            wrapper, weight_A, weight_B, scaling, num_experts,
            input_dim = input_dim, output_dim = output_dim, model_name = "DeepSeek-V4.1 MoE",
            enable_logging = UNSLOTH_ENABLE_LOGGING, logger_obj = logger,
        )

    backend_forward = get_forward_moe_backend()

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if "gate_up_blocks" in self._parameters:
            self.finalize_packed()
        return backend_forward(self, hidden_states, top_k_index, top_k_weights)

    flags = ("_unsloth_lora_extractor_fn", "_unsloth_own_apply_gate", "_unsloth_moe_fp32_reference")
    experts_cls._unsloth_lora_extractor_fn = staticmethod(_dsv41_lora_extractor)
    experts_cls._unsloth_own_apply_gate = True
    experts_cls._unsloth_moe_fp32_reference = True
    if not patch_function(experts_cls, "forward", forward):
        for name in flags:
            if name in vars(experts_cls):
                delattr(experts_cls, name)
        return
    experts_cls._unsloth_already_patched = True
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: DeepSeek-V4.1 native experts on Unsloth's MoE backend.")
pass

TEMPORARY_PATCHES.append(patch_deepseek_v41_moe)


# TRL's MoE load-balancing path reads `num_experts`; the config names routed experts `n_routed_experts`.
def patch_deepseek_v41_config_aliases():
    modeling = _modeling()
    if modeling is None:
        return
    try:
        from transformers.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
    except Exception:
        DeepseekV41TextConfig = getattr(modeling, "DeepseekV41TextConfig", None)
        if DeepseekV41TextConfig is None:
            return
    attribute_map = dict(getattr(DeepseekV41TextConfig, "attribute_map", {}) or {})
    if "num_experts" in attribute_map or "num_experts" in getattr(DeepseekV41TextConfig, "__dataclass_fields__", {}):
        return
    attribute_map["num_experts"] = "n_routed_experts"
    DeepseekV41TextConfig.attribute_map = attribute_map
pass

TEMPORARY_PATCHES.append(patch_deepseek_v41_config_aliases)


# The pooled compressor reads `.weight`, skipping LoRA: give it W + scaling * B @ A, without LoRA dropout.
class _MergedLoraWeight:
    __slots__ = ("module",)

    def __init__(self, module):
        self.module = module

    def merged_weight(self):
        module = self.module
        weight = module.get_base_layer().weight.float()
        for name in _active_adapters(module):
            if name not in module.lora_A:
                continue
            lora_A, lora_B = module.lora_A[name].weight, module.lora_B[name].weight
            weight = weight + (lora_B.float() @ lora_A.float()) * module.scaling[name]
        REPLAY_STATS["compressor_lora"] += 1
        return weight

    def __call__(self, x):
        return torch.nn.functional.linear(x, self.merged_weight().to(x.dtype))

    def __getattr__(self, name):
        # Not a property: AttributeError falls to __getattr__, silently giving base weight.
        if name == "weight":
            return self.merged_weight()
        return getattr(self.module, name)


def _active_adapters(module):
    active = getattr(module, "active_adapters", None)
    if active is None:
        active = getattr(module, "active_adapter", ())
    return [active] if isinstance(active, str) else list(active or ())


def _lora_active(module):
    lora_A = getattr(module, "lora_A", None)
    return (
        lora_A is not None
        and len(lora_A) > 0
        and not getattr(module, "disable_adapters", False)
        and not getattr(module, "merged", False)
        and any(name in lora_A for name in _active_adapters(module))
    )


class _compressor_lora:
    """Merged LoRA weights for one layer call; set in the decoder layer's __call__, which the compiled cache keeps."""

    __slots__ = ("modules", "swapped")

    def __init__(self, layer):
        compressor = getattr(getattr(layer, "self_attn", None), "compressor", None)
        self.modules = getattr(compressor, "_modules", None)
        self.swapped = {}
        if not self.modules or getattr(compressor, "gate_proj", None) is None:
            return
        if not any(_pooled_reads_weight(cls) for cls in (type(compressor), *_ORIGINAL_COMPRESSOR)):
            return
        self.swapped = {
            name: self.modules[name]
            for name in ("kv_proj", "gate_proj")
            if self.modules.get(name) is not None and _lora_active(self.modules[name])
        }

    def __enter__(self):
        for name, module in self.swapped.items():
            self.modules[name] = _MergedLoraWeight(module)
        return self

    def __exit__(self, *exc):
        if self.swapped:
            self.modules.update(self.swapped)
        return False


_POOLED_READS_WEIGHT = {}
_ORIGINAL_COMPRESSOR = []


def _pooled_reads_weight(cls):
    """The compiled cache's copy forwards to a module-level function, so the port's own class is checked too."""
    if cls is None:
        return False
    if cls not in _POOLED_READS_WEIGHT:
        import inspect

        try:
            _POOLED_READS_WEIGHT[cls] = "self.kv_proj.weight" in inspect.getsource(cls.forward)
        except Exception:
            _POOLED_READS_WEIGHT[cls] = False
    return _POOLED_READS_WEIGHT[cls]


# Engram table keys: DeepSeek-native (released files) or the port's own names (a transformers save).
_ENGRAM_UNEXPECTED = (
    r"(^|\.)engram_tables\.\d+\.(weight|weight_scale_inv|scale)$",
    r"(^|\.)layers\.\d+\.engram\.embed\.(weight|scale)$",
)


def _engram_table_wanted(nbytes):
    from unsloth_zoo.frozen_table_store import resolve_frozen_table_mode
    mode = os.environ.get("UNSLOTH_FROZEN_TABLE", "auto").strip().lower()
    if os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1":
        if mode not in ("disk", "ram"):
            return False
        logger.warning(f"Unsloth: UNSLOTH_FROZEN_TABLE={mode} keeps the DeepSeek-V4.1 engram tables frozen during "
                       "full finetuning; set UNSLOTH_FROZEN_TABLE=gpu to train them.")
    return resolve_frozen_table_mode(nbytes) != "gpu"


def _fp8_weights_kept(model, quantizer=None):
    """`quantizer` is passed in because model.hf_quantizer is set after loading."""
    if quantizer is None:
        quantizer = getattr(model, "hf_quantizer", None)
    qc = getattr(quantizer, "quantization_config", None)
    if qc is None:
        return False
    method = getattr(qc, "quant_method", None)
    method = getattr(method, "value", method)
    return str(method) == "fp8" and not bool(getattr(qc, "dequantize", False))


def _frozen_engram(modeling, key, emb):
    """Rows are fp8 or MXFP4 with e8m0 scales, or bf16."""
    from unsloth_zoo.frozen_table_store import UnslothFrozenTableEmbedding, make_fp4_block_decode, make_fp8_block_decode
    block = int(getattr(emb, "block_size", 32))
    table = UnslothFrozenTableEmbedding(
        emb.num_embeddings, emb.embedding_dim, dtype=emb.weight.dtype,
        table_name=f"deepseek_v41 engram layer {key}", row_shape=(emb.embedding_dim,),
    )
    table.checkpoint_prefixes = (f"layers.{key}.engram.embed", f"model.layers.{key}.engram.embed",
                                 f"model.engram_tables.{key}", f"engram_tables.{key}")
    table.checkpoint_planes = {"weight": (r"weight",), "scale": (r"scale", r"weight_scale_inv")}
    table.optional_planes = ("scale",)
    table.export_suffixes = {"weight": "weight", "scale": "weight_scale_inv"}
    table.block_size = block
    # No scale for bf16 rows: that copy (a transformers save) carries an unused weight_scale_inv.
    stored = {}

    def select_planes(dtypes):
        stored["fp4"] = dtypes["weight"] == "U8"
        scaled = stored["fp4"] or dtypes["weight"].startswith("F8_")
        return ("weight", "scale") if "scale" in dtypes and scaled else ("weight",)

    def make_decode(planes):
        if "scale" not in planes:
            return None
        return (make_fp4_block_decode if stored.get("fp4") else make_fp8_block_decode)(block_size=block)

    table.select_planes, table.make_decode = select_planes, make_decode

    def after_bind(model, planes, quantizer=None, table=table):
        # float32 rows when the fp8 table is kept; a dequantized load returns rows in the model dtype.
        if "scale" not in planes:
            return
        if _fp8_weights_kept(model, quantizer):
            table.table_dtype = torch.float32
        else:
            # A save must write the dequantized rows: a reload would read fp8 rows + scales as plain rows.
            table.export_decoded = "weight"

    table.after_bind = after_bind
    return table


def make_deepseek_v41_engram_table(layer_key, num_embeddings, head_dim, block_size = 32, dtype = None):
    """Parameter-free, so sharding, meta init, optimizers and DCP never see it; bound at load."""
    import types
    from unsloth_zoo.frozen_table_store import install_frozen_table_load_hook
    if not install_frozen_table_load_hook():
        raise RuntimeError(
            "Unsloth: could not install the frozen table load hook, so the DeepSeek-V4.1 engram tables cannot be "
            "bound to the checkpoint. Set UNSLOTH_DSV41_FROZEN_ENGRAM=0 to load them as normal embeddings."
        )
    stand_in = types.SimpleNamespace(
        num_embeddings = int(num_embeddings), embedding_dim = int(head_dim), block_size = int(block_size),
        weight = types.SimpleNamespace(dtype = dtype if dtype is not None else torch.get_default_dtype()),
    )
    return _frozen_engram(None, str(layer_key), stand_in)


def patch_deepseek_v41_engram_table():
    """Stream engram tables by mmap, not host RAM; UNSLOTH_FROZEN_TABLE=gpu, or auto if small, keeps the port's."""
    modeling = _modeling()
    if modeling is None:
        return False
    mode = os.environ.get("UNSLOTH_FROZEN_TABLE", "auto").strip().lower()
    if mode == "gpu":
        return False
    text_cls = getattr(modeling, "DeepseekV41TextModel", None)
    emb_cls = getattr(modeling, "DeepseekV41EngramEmbedding", None)
    if text_cls is None or emb_cls is None:
        return False
    try:
        from unsloth_zoo.frozen_table_store import install_frozen_table_load_hook
        if not install_frozen_table_load_hook():
            raise RuntimeError("could not install the frozen table load hook")
    except Exception as e:
        if mode in ("disk", "ram"):
            raise RuntimeError(f"Unsloth: UNSLOTH_FROZEN_TABLE={mode} but the DeepSeek-V4.1 engram patch failed: {e}")
        logger.warning(f"Unsloth: DeepSeek-V4.1 engram table patch failed ({e}); the tables load into RAM.")
        return False
    if not getattr(text_cls.__init__, "_unsloth_frozen_engram", False):
        original_init = text_cls.__init__

        def __init__(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            tables = getattr(self, "engram_tables", None)
            if tables is None:
                return
            for key in list(tables.keys()):
                emb = tables[key]
                if type(emb) is not emb_cls or not emb.weight.is_meta:
                    continue   # from_config keeps a real table
                # The released rows are fp8 (one byte each) plus one e8m0 byte per 32 channels.
                nbytes = emb.num_embeddings * (emb.embedding_dim + emb.embedding_dim // max(1, int(getattr(emb, "block_size", 32))))
                if _engram_table_wanted(nbytes):
                    tables[key] = _frozen_engram(modeling, key, emb)

        __init__._unsloth_frozen_engram = True
        __init__.__wrapped__ = original_init
        text_cls.__init__ = __init__

    # The table keys now match no parameter: transformers files them as unexpected and never reads them.
    from transformers.modeling_utils import PreTrainedModel
    for obj in vars(modeling).values():
        if isinstance(obj, type) and issubclass(obj, PreTrainedModel) and (
            "_keys_to_ignore_on_load_unexpected" in obj.__dict__ or obj.__name__ == "DeepseekV41PreTrainedModel"
        ):
            current = list(obj.__dict__.get("_keys_to_ignore_on_load_unexpected") or [])
            obj._keys_to_ignore_on_load_unexpected = current + [p for p in _ENGRAM_UNEXPECTED if p not in current]
    return True


TEMPORARY_PATCHES.append(patch_deepseek_v41_engram_table)
