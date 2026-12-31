# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Routes transformers experts through Unsloth's MoE forward and tells the 4-bit quantizer what it may pack."""
import os
import re
import contextlib
import sys
import functools
import weakref

import torch
import torch.nn as nn

from unsloth_zoo.packed_experts import is_new_packed_expert_param, is_packed_expert_param

from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING
from .utils import patch_function, logger

UNSLOTH_EXPERTS_IMPLEMENTATION = "unsloth"

__all__ = [
    "UNSLOTH_EXPERTS_IMPLEMENTATION",
    "expert_forward_is_handled",
    "runs_packed_ungated_experts",
    "unsloth_experts_forward",
    "patch_experts_interface",
]


def _experts_interface():
    if "experts_interface" not in _LAZY:
        try:
            from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
        except Exception:
            ALL_EXPERTS_FUNCTIONS = None
        _LAZY["experts_interface"] = ALL_EXPERTS_FUNCTIONS
    return _LAZY["experts_interface"]


def _forward_is_unsloth(forward) -> bool:
    fn = getattr(forward, "__func__", forward)
    if getattr(fn, "_unsloth_moe_forward", False):
        return True
    module = getattr(fn, "__module__", "") or ""
    # Compiled cache copy loads as `unsloth_cached_moe_utils` or bare `moe_utils`; other names are user code.
    if module.startswith("unsloth_zoo.") or module in ("unsloth_cached_moe_utils", "moe_utils"):
        return True
    return getattr(fn, "__name__", "") == "forward_moe_backend"


def expert_forward_is_handled(module: nn.Module) -> bool:
    cls = type(module)
    forward = getattr(cls, "forward", None)
    if forward is None:
        return False
    if _forward_is_unsloth(forward):
        return True
    if not hasattr(forward, "__wrapped__"):
        return False
    if getattr(module, "has_gate", True) is False or (
        _has_custom_gate(module) and not _packed_with_custom_gate(module)
    ):
        return False
    config = getattr(module, "config", None)
    implementation = getattr(config, "_experts_implementation", None)
    return implementation == UNSLOTH_EXPERTS_IMPLEMENTATION


def runs_packed_ungated_experts(module) -> bool:
    """Ungated experts routed through unsloth's forward: their packed stacks (NVFP4 / FP8) may stay packed."""
    return (
        hasattr(getattr(type(module), "forward", None), "__wrapped__")
        and getattr(module, "has_gate", True) is False
        and not getattr(module, "has_bias", False)
        and not getattr(module, "has_post_expert_norm", False)
        and getattr(getattr(module, "config", None), "_experts_implementation", None) == UNSLOTH_EXPERTS_IMPLEMENTATION
        and _moe_utils_module().is_ungated_experts(module)
    )


def _own_forward_reads_packed(module) -> bool:
    """unsloth's own model classes (DeepSeek-V4.1) multiply packed stacks and add the expert LoRA themselves."""
    forward = getattr(getattr(type(module), "forward", None), "__wrapped__", None)
    return (getattr(forward, "__module__", None) or "").startswith("unsloth.models.")


def _packed_with_custom_gate(module) -> bool:
    """Our backends run the module's own _apply_gate, but no bias and no other layout."""
    layout_is_standard = _experts_layout_is_standard_or_none()
    return (
        _has_custom_gate(module)
        and not _own_forward_reads_packed(module)
        and any(is_packed_expert_param(module._parameters.get(name)) for name in ("gate_up_proj", "down_proj"))
        and layout_is_standard is not None and layout_is_standard(module)
    )


def _packed_ungated_experts(module) -> bool:
    # Merging a LoRA held by one stack only decodes that stack.
    params = module._parameters
    return "up_proj" in params and "gate_proj" not in params and any(
        is_new_packed_expert_param(params.get(name)) for name in ("up_proj", "down_proj")
    )


_LAZY = {}


def _default_apply_gate_or_none():
    if "default_apply_gate" not in _LAZY:
        try:
            from transformers.integrations.moe import _default_apply_gate
        except Exception:
            _default_apply_gate = None
        _LAZY["default_apply_gate"] = _default_apply_gate
    return _LAZY["default_apply_gate"]


def _moe_utils_module():
    module = _LAZY.get("moe_utils")
    if module is None:
        from . import moe_utils as module
        _LAZY["moe_utils"] = module
    return module


def _experts_layout_is_standard_or_none():
    if "layout_is_standard" not in _LAZY:
        try:
            from .moe_utils_bnb4bit import _experts_layout_is_standard
        except Exception:
            _experts_layout_is_standard = None
        _LAZY["layout_is_standard"] = _experts_layout_is_standard
    return _LAZY["layout_is_standard"]


def _has_custom_gate(module) -> bool:
    _default_apply_gate = _default_apply_gate_or_none()
    if _default_apply_gate is None:
        return False
    gate = getattr(type(module), "_apply_gate", None)
    if gate is None or gate is _default_apply_gate:
        return False
    if getattr(type(module), "_unsloth_own_apply_gate", False):
        return False
    return "GptOss" not in type(module).__name__


def _packs_fp4_experts(model) -> bool:
    config = getattr(model, "config", None)
    configs = [config]
    try:
        configs.append(config.get_text_config())
    except Exception:
        pass
    return any(getattr(c, "expert_dtype", None) == "fp4" for c in configs if c is not None)


_EXPERT_STACK_NAMES = ("gate_up_proj", "down_proj", "gate_proj", "up_proj")


def _holds_packed_4bit_experts(model) -> bool:
    try:
        for module in model.modules():
            for name in _EXPERT_STACK_NAMES:
                param = module._parameters.get(name) if hasattr(module, "_parameters") else None
                if param is not None and (type(param).__name__ == "Params4bit" or is_new_packed_expert_param(param)):
                    return True
    except Exception:
        return False
    return False


# Ids of sub-configs under expert parallelism, kept off the configs so they are never serialized.
_EXPERT_PARALLEL_SUBCONFIGS = set()


def _mark_subconfigs_expert_parallel(config) -> None:
    for key in getattr(config, "sub_configs", None) or {}:
        sub = getattr(config, key, None)
        if sub is None or id(sub) in _EXPERT_PARALLEL_SUBCONFIGS:
            continue
        try:
            weakref.finalize(sub, _EXPERT_PARALLEL_SUBCONFIGS.discard, id(sub))
        except TypeError:
            continue
        _EXPERT_PARALLEL_SUBCONFIGS.add(id(sub))
        _mark_subconfigs_expert_parallel(sub)


def _expert_parallel_requested(model) -> bool:
    config = getattr(model, "config", None)
    distributed = getattr(config, "distributed_config", None)
    if bool(getattr(distributed, "enable_expert_parallel", False)):
        _mark_subconfigs_expert_parallel(config)
        return True
    return config is not None and id(config) in _EXPERT_PARALLEL_SUBCONFIGS


_TRANSFORMERS_GROUPED_MM = None
# transformers 5.3+ run grouped_mm anywhere via their own fallback; 5.2 needs torch._grouped_mm itself.
_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK = False
_TRANSFORMERS_BATCHED_MM = None
_DECODING_DEPTH = 0
_TRANSFORMERS_CHOOSER = None
_TRANSFORMERS_CAN_USE_GROUPED_MM = None

_DENSE_STACK_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _dense_experts_without_expert_lora(module) -> bool:
    params = module._parameters
    state = module.__dict__
    found = False
    for name in _EXPERT_STACK_NAMES:
        param = params.get(name)
        if param is None:
            continue
        # A plain tensor is a stack folded as W + delta for this call (_fold_moe_lora_without_parametrization).
        if type(param) not in (nn.Parameter, torch.Tensor) or param.dtype not in _DENSE_STACK_DTYPES:
            return False
        if state.get("_unsloth_lora_" + name) is not None:
            return False
        found = True
    return found


def _dense_standard_experts(module) -> bool:
    if getattr(module, "has_gate", True) is False:
        return False
    params = module._parameters
    if any(
        params.get(name) is not None and params[name].dtype not in _DENSE_STACK_DTYPES
        for name in _EXPERT_STACK_NAMES
    ):
        return False
    layout_is_standard = _experts_layout_is_standard_or_none()
    try:
        return layout_is_standard is not None and bool(layout_is_standard(module))
    except Exception:
        return False


def _dense_standard_with_expert_lora(module) -> bool:
    state = module.__dict__
    if not any(state.get("_unsloth_lora_" + name) is not None for name in _EXPERT_STACK_NAMES):
        return False
    return _dense_standard_experts(module)


_FP8_STACK_NAMES = ("gate_up_proj", "down_proj")


def _holds_fp8_block_stacks(module) -> bool:
    params = module._parameters
    return all(
        type(params.get(name)).__name__ == "Fp8BlockExpertParam" and params[name].device.type == "cuda"
        for name in _FP8_STACK_NAMES
    )


def _fp8_experts_run_fused(module) -> bool:
    """Records whether block-FP8 experts run fused for the forward; call before the layer compiles, as it may probe the kernel."""
    ready = False
    if (
        os.environ.get("UNSLOTH_MOE_FP8_COMPILE", "1").strip().lower() not in ("0", "false", "off", "no")
        and getattr(module, "has_gate", True) is not False
        and not (_has_custom_gate(module) and _own_forward_reads_packed(module))
        and _holds_fp8_block_stacks(module)
    ):
        layout_is_standard = _experts_layout_is_standard_or_none()
        try:
            from .moe_fp8_grouped import fp8_fused_enabled, fp8_fold_traces
            ready = (
                layout_is_standard is not None and bool(layout_is_standard(module)) and fp8_fold_traces()
                and fp8_fused_enabled(module._parameters["gate_up_proj"].device)
            )
        except Exception:
            ready = False
    if module.__dict__.get("_unsloth_fp8_experts_fused", False) != ready:
        module.__dict__["_unsloth_fp8_experts_fused"] = ready
    if ready:
        # Only here: Qwen4's experts were compiled earlier with the LoRA beside the kernel and stay that way.
        for name in _FP8_STACK_NAMES:
            module._parameters[name]._unsloth_fold_in_trace = True
    return ready


def interface_route_reads_stash(module) -> bool:
    if not hasattr(getattr(type(module), "forward", None), "__wrapped__"):
        return False
    config = getattr(module, "config", None)
    if getattr(config, "_experts_implementation", None) != UNSLOTH_EXPERTS_IMPLEMENTATION:
        return False
    if _dense_standard_experts(module) or _packed_ungated_experts(module):
        return True
    if torch.compiler.is_compiling():
        return module.__dict__.get("_unsloth_fp8_experts_fused", False)
    return _fp8_experts_run_fused(module)


def _checkpoint_routing(module, top_k_index, top_k_weights):
    # Imported at call time, as forward_moe_backend does: the compiled cache copies these functions.
    try:
        from unsloth_zoo.gradient_checkpointing import moe_checkpoint_routing
    except ImportError:
        return top_k_index, top_k_weights
    return moe_checkpoint_routing(module, top_k_index, top_k_weights)


def _forward_dense_with_expert_lora(self, hidden_states, top_k_index, top_k_weights):
    # Traced, unlike _unsloth_experts_dispatch: dense stacks have nothing dequantized for AOT autograd to save.
    if not self.__dict__.get("_unsloth_own_apply_gate", False) and _has_custom_gate(self):
        self.__dict__["_unsloth_own_apply_gate"] = True
    moe_utils = _moe_utils_module()
    # The resolved backend, not get_forward_moe_backend(): its cache-file lookup (os.path) breaks the graph.
    backend = getattr(moe_utils, "_CACHED_FORWARD_MOE_BACKEND", None) or moe_utils.get_forward_moe_backend()
    stack = self._parameters.get("gate_up_proj")
    dtype = None if stack is None else stack.dtype if stack.is_floating_point() else torch.bfloat16
    device_type = hidden_states.device.type
    if (
        stack is not None and hidden_states.dtype != dtype
        and device_type != "meta" and torch.is_autocast_enabled(device_type)
    ):
        # torch._grouped_mm rejects float32 activations that eager experts accept under autocast.
        out = backend(self, hidden_states.to(dtype), top_k_index, top_k_weights)
        return out.to(hidden_states.dtype)
    return backend(self, hidden_states, top_k_index, top_k_weights)


def _grouped_mm_weight(module):
    weight = module._parameters.get("gate_up_proj")
    if weight is None:
        weight = module._parameters.get("up_proj")
    if weight is None or getattr(module, "is_transposed", False):
        return weight
    return weight.transpose(-2, -1)


def _triton_serves_grouped_mm(module, hidden_states, top_k_index) -> bool:
    moe_utils = _moe_utils_module()
    if getattr(moe_utils, "_GROUPED_MM_TRITON_OP", None) is None:
        return False
    weight = _grouped_mm_weight(module)
    if weight is None:
        return False
    rows = hidden_states[:1].expand(hidden_states.shape[0] * top_k_index.shape[-1], -1)
    return moe_utils._triton_grouped_mm_wanted(rows, weight)


_SLOW_GROUPED_MM_DTYPE = {}


@getattr(torch.compiler, "assume_constant_result", lambda fn: fn)
def _grouped_mm_measured_slow(index, dtype) -> bool:
    if index not in _SLOW_GROUPED_MM_DTYPE:
        slow = None
        try:
            if torch.version.cuda is not None:
                if re.search(r"\bT4G?\b", torch.cuda.get_device_name(index)):
                    slow = torch.float16
            elif str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", "")).split(":")[0] == "gfx1151":
                slow = torch.bfloat16
        except Exception:
            pass
        _SLOW_GROUPED_MM_DTYPE[index] = slow
    return _SLOW_GROUPED_MM_DTYPE[index] == dtype


def _on_a_card_with_slow_grouped_mm(module, backward = False) -> bool:
    weight = module._parameters.get("down_proj")
    if weight is None or weight.device.type != "cuda" or (backward and weight.dtype != torch.float16):
        return False   # training was only faster on the T4
    return _grouped_mm_measured_slow(weight.device.index, weight.dtype)


_MEMORY_BANDWIDTH = {}


def _memory_bandwidth(index) -> float:
    """Bytes per second from the memory clock and bus width, as transformers 5.27 reads them; 0 when torch hides them."""
    if index not in _MEMORY_BANDWIDTH:
        bandwidth = 0.0
        try:
            card = torch.cuda.get_device_properties(index)
            transfers = 2
            if torch.version.cuda is None:   # ROCm reports the clock of GDDR6 and HBM3 at a fraction of the data rate
                generation = (card.major, card.minor)
                if generation >= (10, 0) and not getattr(card, "is_integrated", False):
                    transfers = 16
                elif (9, 4) <= generation < (10, 0):
                    transfers = 4
            bandwidth = transfers * card.memory_clock_rate * 1e3 * card.memory_bus_width / 8
        except Exception:
            pass
        _MEMORY_BANDWIDTH[index] = bandwidth
    return _MEMORY_BANDWIDTH[index]


# Seconds for one kernel launch from Python (transformers 5.27) and for one expert of a grouped_mm loop, measured on the
# slow host of a T4: a faster host only switches later than it could.
_LAUNCH, _LOOP = 12e-6, 40e-6
_FEW_ANSWERS = 4


def _folds_lora_or_offloads(module) -> bool:
    """Both make the stacks anew for each call, which the estimate does not know."""
    if "parametrizations" in module.__dict__.get("_modules", ()) \
            or any(type(module._parameters.get(name)) is torch.Tensor for name in _EXPERT_STACK_NAMES):
        return True
    hook = module.__dict__.get("_hf_hook")
    return any(getattr(h, "offload", False) for h in getattr(hook, "hooks", (hook,)))


def _has_grouped_mm_kernel(weight) -> bool:
    return _moe_utils_module()._triton_grouped_mm_class_on(weight.device.index, *weight.shape[1:], weight.shape[0])


def _grouped_mm_writes_faster(module, hidden_states, top_k_index) -> bool:
    """transformers 5.0 to 5.26 write every token with batched_mm, which copies one expert per token and slot and reads
    it back. grouped_mm reads each expert once, but loops over them on the host. Same estimate as transformers 5.27."""
    if torch.compiler.is_compiling():
        return False
    # Of the NVIDIA cards only the T4 was timed.
    if torch.version.cuda is not None and (
        hidden_states.shape[0] <= _FEW_ANSWERS or not _on_a_card_with_slow_grouped_mm(module)
    ):
        return False
    weight = module._parameters.get("down_proj")
    if weight is None or weight.device.type != "cuda" or _folds_lora_or_offloads(module):
        return False
    bandwidth = _memory_bandwidth(weight.device.index)
    if not bandwidth:
        return False
    experts, rows = weight.shape[0], hidden_states.shape[0] * top_k_index.shape[-1]
    stacks = [module._parameters.get(name) for name in _EXPERT_STACK_NAMES]
    read_one = sum(p.numel() * p.dtype.itemsize for p in stacks if p is not None) / experts / bandwidth
    batched = 3 * rows * read_one
    grouped = experts * (1 - (1 - 1 / experts) ** rows) * read_one   # the experts hit by evenly routed tokens
    if batched <= max(84 * _LAUNCH, grouped):
        return False
    if 82 * _LAUNCH + experts * _LOOP + grouped < batched:
        return True
    # Asked last and only where it decides: about 40 us on the host of a T4.
    return _has_grouped_mm_kernel(weight) and _triton_serves_grouped_mm(module, hidden_states, top_k_index)


def _batched_mm_is_faster(module, hidden_states, top_k_index) -> bool:
    if _TRANSFORMERS_BATCHED_MM is None or torch.is_grad_enabled():
        return False
    if _DECODING_DEPTH:
        return not _grouped_mm_writes_faster(module, hidden_states, top_k_index)
    if _TRANSFORMERS_CHOOSER is None or not _on_a_card_with_slow_grouped_mm(module):
        return False
    if _TRANSFORMERS_CHOOSER(module, hidden_states, top_k_index) != "batched_mm":
        return False
    # The chooser charges grouped_mm a host sync per expert; our Triton kernel has none.
    return not _triton_serves_grouped_mm(module, hidden_states, top_k_index)


def _transformers_loop_wastes_backward(module, hidden_states, top_k_index) -> bool:
    if _TRANSFORMERS_CAN_USE_GROUPED_MM is None or not torch.is_grad_enabled() \
            or not _on_a_card_with_slow_grouped_mm(module, backward = True):
        return False
    params = module._parameters
    if any(params.get(name) is not None and params[name].requires_grad for name in _EXPERT_STACK_NAMES):
        return False
    if not _dense_standard_experts(module):
        return False
    return not _TRANSFORMERS_CAN_USE_GROUPED_MM(hidden_states, _grouped_mm_weight(module), None) \
        and not _triton_serves_grouped_mm(module, hidden_states, top_k_index)


def unsloth_experts_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    if (
        _TRANSFORMERS_GROUPED_MM is not None
        and _dense_experts_without_expert_lora(self)
        and (_TRANSFORMERS_GROUPED_MM_HAS_FALLBACK or _grouped_mm_supported())
    ):
        if _transformers_loop_wastes_backward(self, hidden_states, top_k_index):
            return _forward_dense_with_expert_lora(self, hidden_states, top_k_index, top_k_weights)
        # transformers' kernels route as given: the checkpoint replay must use the experts the forward picked.
        top_k_index, top_k_weights = _checkpoint_routing(self, top_k_index, top_k_weights)
        if _batched_mm_is_faster(self, hidden_states, top_k_index):
            return _TRANSFORMERS_BATCHED_MM(self, hidden_states, top_k_index, top_k_weights)
        return _TRANSFORMERS_GROUPED_MM(self, hidden_states, top_k_index, top_k_weights)
    if _packed_ungated_experts(self):
        moe_utils = _moe_utils_module()
        top_k_index, top_k_weights = _checkpoint_routing(self, top_k_index, top_k_weights)
        out = moe_utils.forward_native_grouped_mm(self, hidden_states, top_k_index, top_k_weights)
        return out.to(hidden_states.dtype)
    if _dense_standard_with_expert_lora(self):
        # transformers' grouped_mm ignores the expert LoRA stash; the moe_utils backends apply it.
        return _forward_dense_with_expert_lora(self, hidden_states, top_k_index, top_k_weights)
    if self.__dict__.get("_unsloth_fp8_experts_fused", False) and _holds_fp8_block_stacks(self):
        return _forward_dense_with_expert_lora(self, hidden_states, top_k_index, top_k_weights)
    return _unsloth_experts_dispatch(self, hidden_states, top_k_index, top_k_weights)


def _grouped_mm_supported() -> bool:
    moe_utils = _moe_utils_module()
    supported = moe_utils._TORCH_GROUPED_MM_SUPPORTED
    if supported is None:
        supported = moe_utils._check_torch_grouped_mm_supported()
    return bool(supported)


# Kept out of Dynamo: inlining it makes AOT autograd save every dequantized expert stack.
@torch.compiler.disable
def _unsloth_experts_dispatch(
    self: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    if _dense_standard_with_expert_lora(self):
        return _forward_dense_with_expert_lora(self, hidden_states, top_k_index, top_k_weights)
    if _packed_with_custom_gate(self):
        self.__dict__["_unsloth_own_apply_gate"] = True
    elif getattr(self, "has_gate", True) is False or _has_custom_gate(self):
        top_k_index, top_k_weights = _checkpoint_routing(self, top_k_index, top_k_weights)
        interface = _experts_interface()
        fallback = interface["grouped_mm"] if interface is not None and "grouped_mm" in interface else None
        if fallback is not None:
            # No torch._grouped_mm, or packed MXFP4 stacks: eager forward, which dequantizes.
            if not _moe_utils_module()._check_torch_grouped_mm_supported() or any(
                self._parameters.get(name) is not None
                and self._parameters[name].dtype not in _DENSE_STACK_DTYPES
                for name in _EXPERT_STACK_NAMES
            ):
                fallback = None
        if fallback is None:
            return type(self).forward.__wrapped__(self, hidden_states, top_k_index, top_k_weights)
        return fallback(self, hidden_states, top_k_index, top_k_weights)
    # get_forward_moe_backend() re-reads the cached moe_utils.py on every call.
    moe_utils = _moe_utils_module()
    backend = getattr(moe_utils, "_CACHED_FORWARD_MOE_BACKEND", None) or moe_utils.get_forward_moe_backend()
    return backend(self, hidden_states, top_k_index, top_k_weights)


def _implementation_values(model):
    getter = getattr(model, "get_experts_implementation", None)
    try:
        implementation = getter() if callable(getter) else getattr(model.config, "_experts_implementation", None)
    except Exception:
        implementation = getattr(getattr(model, "config", None), "_experts_implementation", None)
    return list(implementation.values()) if isinstance(implementation, dict) else [implementation]


def _warm_moe_backend(model) -> None:
    """Runs the grouped_mm probes eagerly: first reached inside a trace, they break the graph."""
    if torch.compiler.is_compiling():
        return
    can_set = getattr(type(model), "_can_set_experts_implementation", None)
    try:
        if can_set is None or not can_set():
            return
        moe_utils = _moe_utils_module()
        backend = moe_utils.get_forward_moe_backend()
        backend_module = sys.modules.get(getattr(backend, "__module__", None) or "", moe_utils)
    except Exception:
        return
    devices = _expert_devices(model)
    # The package module and the compiled-cache copy each cache their own probe results.
    for module in (moe_utils,) if backend_module is moe_utils else (moe_utils, backend_module):
        for probe in ("_check_torch_grouped_mm_supported", "_transposed_view_grouped_mm_is_safe", "select_moe_backend"):
            try:
                getattr(module, probe)()
            except Exception:
                pass
        # Mixed host: warm only the GPU models the experts sit on.
        warm = getattr(module, "_warm_grouped_mm_devices", None)
        if devices and callable(warm):
            try:
                warm(devices)
            except Exception:
                pass


_EXPERT_WEIGHT_NAMES = ("gate_up_proj", "down_proj", "w1", "w2", "w3")


def _expert_devices(model) -> list:
    """Only expert stacks: a wrapper exposing num_experts must not pull in cards of its embeddings or LM head."""
    is_experts = getattr(_moe_utils_module(), "_is_moe_experts_module", None)
    devices = set()
    try:
        modules = list(model.modules())
    except Exception:
        return []
    for module in modules:
        candidates = []
        params = getattr(module, "_parameters", None) or {}
        candidates += [params.get(name) for name in _EXPERT_STACK_NAMES]
        # PEFT parametrize leaves plain tensors; w1/w2/w3 are attributes.
        try:
            if is_experts is not None and is_experts(module):
                candidates += [getattr(module, name, None) for name in _EXPERT_WEIGHT_NAMES]
        except Exception:
            pass
        for weight in candidates:
            device = getattr(weight, "device", None)
            if isinstance(device, torch.device) and device.type in ("cuda", "xpu") and device.index is not None:
                devices.add(device)
    return sorted(devices, key = lambda d: (d.type, d.index))


def _accelerator_count() -> int:
    count = 0
    for name in ("cuda", "xpu"):
        backend = getattr(torch, name, None)
        try:
            if backend is not None and backend.is_available():
                count += backend.device_count()
        except Exception:
            pass
    return count


def warm_moe_probes_on_expert_devices(model) -> None:
    """On mixed GPU models, a first support query inside a compiled forward breaks the graph: probe eagerly."""
    if torch.compiler.is_compiling():
        return
    try:
        devices = _expert_devices(model)
        # Count every backend: CUDA and XPU each look single, yet XPU is foreign to CUDA home.
        if not devices or _accelerator_count() <= 1:
            return
        moe_utils = _moe_utils_module()
        backend = moe_utils.get_forward_moe_backend()
        backend_module = sys.modules.get(getattr(backend, "__module__", None) or "", moe_utils)
    except Exception:
        return
    # The package module and the compiled-cache copy each cache their own probe results.
    for module in (moe_utils,) if backend_module is moe_utils else (moe_utils, backend_module):
        foreign_kind = getattr(module, "_grouped_mm_foreign_kind", None)
        if foreign_kind is None:
            continue
        for device in devices:
            try:
                if foreign_kind(device) is None:
                    continue
                module._grouped_mm_supported_on(device)
                module._transposed_view_safe_on(device)
            except Exception:
                pass


def _patch_decode_switch():
    try:
        from transformers.generation.utils import GenerationMixin
    except Exception:
        return
    original = GenerationMixin.__dict__.get("_optimize_model_for_decode")
    if original is None or getattr(original, "_unsloth_patched", False):
        return

    @functools.wraps(original)
    @contextlib.contextmanager
    def _optimize_model_for_decode(self, *args, **kwargs):
        global _DECODING_DEPTH
        with original(self, *args, **kwargs):
            switch = self.device.type != "cpu" and UNSLOTH_EXPERTS_IMPLEMENTATION in _implementation_values(self)
            if switch:
                _DECODING_DEPTH += 1
            try:
                yield
            finally:
                if switch:
                    _DECODING_DEPTH -= 1

    _optimize_model_for_decode._unsloth_patched = True
    GenerationMixin._optimize_model_for_decode = _optimize_model_for_decode


def _patch_transformers_grouped_mm():
    try:
        import transformers.integrations.moe as transformers_moe
        moe_utils = _moe_utils_module()
    except Exception:
        return
    original = getattr(transformers_moe, "_grouped_mm", None)
    if original is None or getattr(original, "_unsloth_patched", False):
        return
    op = getattr(moe_utils, "_triton_grouped_mm", None)
    wanted = getattr(moe_utils, "_triton_grouped_mm_wanted", None)
    if op is None or wanted is None or getattr(moe_utils, "_GROUPED_MM_TRITON_OP", None) is None:
        return

    @functools.wraps(original)
    def _grouped_mm(input, weight, offs, *args, **kwargs):
        if not args and not kwargs and input.dtype == weight.dtype and wanted(input, weight):
            return op(input, weight, offs)
        count = getattr(moe_utils, "_count_grouped_mm_sync", None)
        if count is not None and weight.dim() == 3:
            can_use = getattr(transformers_moe, "_can_use_grouped_mm", None)
            if can_use is not None and not can_use(input, weight, offs):
                # transformers' own per-expert loop (offs.tolist()): always a sync.
                count("opaque_loop")
            else:
                # transformers casts the input to the weight dtype first, so classify the call at weight.dtype.
                count("torch_fallback", weight, weight, offs.shape[0])
        return original(input, weight, offs, *args, **kwargs)

    _grouped_mm._unsloth_patched = True
    _grouped_mm._unsloth_original = original
    transformers_moe._grouped_mm = _grouped_mm


def _warm_lazy_lookups():
    # Filled eagerly: a first fill inside a compiled MoE layer recompiles every compiled layer on the next call.
    _default_apply_gate_or_none()
    _experts_layout_is_standard_or_none()
    if "moe_utils" not in _LAZY and __name__.rsplit(".", 1)[0] + ".moe_utils" in sys.modules:
        _moe_utils_module()


def patch_experts_interface():
    interface = _experts_interface()
    if interface is None:
        return
    try:
        _warm_lazy_lookups()
    except Exception:
        pass
    _patch_transformers_grouped_mm()
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception as e:
        return logger.warning(f"Unsloth: could not patch the experts interface: {e}")

    global _TRANSFORMERS_GROUPED_MM, _TRANSFORMERS_BATCHED_MM, _TRANSFORMERS_GROUPED_MM_HAS_FALLBACK
    global _TRANSFORMERS_CHOOSER, _TRANSFORMERS_CAN_USE_GROUPED_MM
    if _TRANSFORMERS_GROUPED_MM is None:
        try:
            _TRANSFORMERS_GROUPED_MM = interface["grouped_mm"] if "grouped_mm" in interface else None
            _TRANSFORMERS_BATCHED_MM = interface["batched_mm"] if "batched_mm" in interface else None
        except Exception:
            _TRANSFORMERS_GROUPED_MM = _TRANSFORMERS_BATCHED_MM = None
        try:
            import transformers.integrations.moe as transformers_moe
            _TRANSFORMERS_CAN_USE_GROUPED_MM = getattr(transformers_moe, "_can_use_grouped_mm", None)
            _TRANSFORMERS_GROUPED_MM_HAS_FALLBACK = _TRANSFORMERS_CAN_USE_GROUPED_MM is not None
            _TRANSFORMERS_CHOOSER = getattr(transformers_moe, "get_best_experts_implementation", None)
        except Exception:
            _TRANSFORMERS_GROUPED_MM_HAS_FALLBACK = False
    _patch_decode_switch()
    if UNSLOTH_EXPERTS_IMPLEMENTATION not in interface:
        interface[UNSLOTH_EXPERTS_IMPLEMENTATION] = unsloth_experts_forward

    original = getattr(PreTrainedModel, "get_correct_experts_implementation", None)
    if original is None or getattr(original, "_unsloth_patched", False):
        return

    def get_correct_experts_implementation(self, requested_experts):
        # Only the default is ours: a user-chosen implementation is kept and its experts stay unpacked.
        if _expert_parallel_requested(self):
            if requested_experts == UNSLOTH_EXPERTS_IMPLEMENTATION:
                # Expert parallel routing emits `num_experts` sentinels that only transformers' implementations mask.
                logger.warning(
                    "Unsloth: the 'unsloth' experts implementation does not support expert "
                    "parallelism; using transformers' default instead."
                )
                requested_experts = None
            return original(self, requested_experts)
        if requested_experts is None and not _packs_fp4_experts(self):
            _warm_moe_backend(self)
            return UNSLOTH_EXPERTS_IMPLEMENTATION
        if requested_experts == UNSLOTH_EXPERTS_IMPLEMENTATION:
            # transformers 5.0 to 5.6 validate nested re-checks against a fixed name list, not the registry.
            _warm_moe_backend(self)
            return UNSLOTH_EXPERTS_IMPLEMENTATION
        if requested_experts not in (None, UNSLOTH_EXPERTS_IMPLEMENTATION) and _holds_packed_4bit_experts(self):
            # After a 4-bit load the experts are already packed; only a load-time choice leaves them unpacked.
            raise RuntimeError(
                f"Unsloth: cannot switch the experts implementation to {requested_experts!r} "
                "after the experts were loaded in 4-bit; only the 'unsloth' implementation "
                "reads packed experts. Reload with `experts_implementation=...` instead."
            )
        return original(self, requested_experts)

    get_correct_experts_implementation._unsloth_patched = True
    patch_function(PreTrainedModel, "get_correct_experts_implementation", get_correct_experts_implementation, force = True)
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: registered the 'unsloth' experts implementation as transformers' default")
pass

TEMPORARY_PATCHES.append(patch_experts_interface)
