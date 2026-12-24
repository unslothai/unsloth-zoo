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
"""bitsandbytes 4-bit support for transformers v5 MoE expert parameters.

transformers' bnb integration only quantizes nn.Linear. In v5 the MoE expert
weights are bare 3-D nn.Parameters (gate_up_proj / down_proj on the experts
module), so the integration skips them. These patches teach it to recognize
and quantize those parameters and route the experts forward through the
standard backend after on-the-fly dequantization.
"""

import functools
import os
import re
import types
from typing import Optional, List, Union

import sys
import torch
import torch.nn as nn

from .common import (
    TEMPORARY_PATCHES,
    UNSLOTH_ENABLE_LOGGING,
    WRAPPER_INNER_ATTR,
    is_transformers_v5_moe_quantization_available,
    logger,
)
from .utils import patch_function, raise_error


try:
    import bitsandbytes as bnb
    from bitsandbytes.nn import Params4bit
    # The zoo injects a permissive bitsandbytes stub wherever the real package is absent,
    # macOS arm64 among others, and every attribute of that stub is a placeholder object
    # rather than a class. `isinstance(x, Params4bit)` against one raises TypeError, so a
    # non-class Params4bit has to count as no bitsandbytes at all.
    HAS_BNB = isinstance(Params4bit, type)
    if not HAS_BNB:
        Params4bit = None
except Exception:
    # Not just ImportError: a bitsandbytes mismatched with torch fails its own import with AttributeError.
    HAS_BNB = False
    Params4bit = None


__all__ = [
    "patch_bnb4bit_quantize_convert",
    "patch_bnb4bit_quantizer_param_needs_quantization",
    "patch_bnb4bit_quantizer_process_model",
    "patch_bnb4bit_quantizer_weight_conversions",
    "patch_bnb4bit_model_conversion_mapping",
    "patch_bnb4bit_keep_fused_experts",
    "patch_bnb4bit_dequantize_plain_params",
    "patch_bnb4bit_prequantized_plain_weight_dtype",
    "patch_bnb8bit_prequantized_plain_weight_dtype",
    "patch_transformers_weight_converter_kwargs",
    "replace_expert_params_with_bnb_params",
    "forward_moe_backend_bnb4bit",
    "_moe_uses_bnb4bit_expert_weights",
]


# ============================================================================
# Detection
# ============================================================================

def _is_bnb4bit_param(param) -> bool:
    """True iff `param` is a Params4bit with a populated quant_state."""
    return (
        HAS_BNB
        and isinstance(param, Params4bit)
        and getattr(param, "quant_state", None) is not None
    )


def _moe_uses_bnb4bit_expert_weights(self) -> bool:
    """True iff this experts module's gate_up_proj / down_proj are bnb 4-bit."""
    if not HAS_BNB:
        return False
    return _is_bnb4bit_param(getattr(self, "gate_up_proj", None)) or _is_bnb4bit_param(
        getattr(self, "down_proj", None)
    )


def _is_expert_module(module: nn.Module) -> bool:
    """True iff gate_up_proj and down_proj are both nn.Parameter (v5 MoE experts)."""
    return (
        hasattr(module, "gate_up_proj")
        and hasattr(module, "down_proj")
        and isinstance(module.gate_up_proj, nn.Parameter)
        and isinstance(module.down_proj, nn.Parameter)
    )


def _expert_forward_is_handled(module: nn.Module) -> bool:
    try:
        from unsloth_zoo.temporary_patches.moe_experts_interface import expert_forward_is_handled
    except ImportError:
        return False
    if expert_forward_is_handled(module):
        return True
    route = globals().get("_route_generic_bnb4bit_experts_class")
    return route is not None and route(module) and expert_forward_is_handled(module)


_UNHANDLED_EXPERT_MODULES_LOGGED = set()


def _log_unhandled_expert_module_once(module_name: str, module: nn.Module):
    key = type(module).__name__
    if key in _UNHANDLED_EXPERT_MODULES_LOGGED:
        return
    _UNHANDLED_EXPERT_MODULES_LOGGED.add(key)
    logger.warning(
        f"Unsloth: {key} ({module_name}) keeps its expert weights in the checkpoint dtype: "
        "its forward is not one Unsloth patches, so 4-bit packing would break it. "
        "Training works; the experts of this architecture are not quantized."
    )


# ============================================================================
# Quantization of oversized expert stacks
# ============================================================================

# bitsandbytes counts elements with a signed 32-bit int inside the 4-bit
# quantize kernel, so handing it a tensor of 2**31 elements or more does not
# raise: csrc/ops.cu prints "Error invalid argument at line 74" and the process
# dies. One stacked MoE expert parameter crosses that line easily.
# thinkingmachines/Inkling-Small ships gate_up_proj as (256, 6144, 4096), about
# 6.4e9 elements, three times over. Quantize such a stack in expert-major
# slices and splice the results instead.
_BNB_MAX_QUANTIZE_NUMEL = 2 ** 31

# Module level so the read path below runs no import statement per call.
from math import prod as _prod


def _quantize_expert_stack_in_slices(value, blocksize, quant_type, quant_storage = torch.uint8, module = None):
    """Params4bit for a stack too large for one bitsandbytes quantize call.

    Each slice holds whole experts, and one expert is a whole number of blocks
    for every MoE shape shipped so far, so the packed bytes and the absmax
    blocks concatenate exactly and nothing is requantized. Returns None when
    that does not hold, leaving the caller on the unsliced path.

    `quant_storage` is honoured: FSDP needs a floating point parameter storage
    dtype, and silently handing it back uint8 breaks the wrap it asked for. A
    slice must still be a whole number of storage elements for the packed
    pieces to concatenate, which is why it is checked rather than assumed.
    """
    from bitsandbytes.functional import QuantState

    if value.ndim < 2:
        return None
    per_expert = value[0].numel()
    if per_expert == 0 or per_expert % blocksize != 0:
        return None
    # One packed element covers 2 weights per byte of its storage dtype.
    storage_itemsize = torch.empty(0, dtype = quant_storage).element_size()
    weights_per_storage_element = 2 * storage_itemsize
    if per_expert % weights_per_storage_element != 0:
        return None
    experts_per_slice = (_BNB_MAX_QUANTIZE_NUMEL - 1) // per_expert
    if experts_per_slice < 1:
        # A single expert already overflows, which slicing by expert cannot fix.
        return None

    packed, absmax, code, dtype = [], [], None, None
    for start in range(0, value.shape[0], experts_per_slice):
        data, qs = bnb.functional.quantize_4bit(
            value[start : start + experts_per_slice].contiguous(),
            blocksize = blocksize,
            quant_type = quant_type,
            quant_storage = quant_storage,
            # Double quantization nests absmax per call, and the nested states
            # of separate calls do not concatenate. Keep the slices flat; the
            # absmax of one expert stack is small next to its weights.
            compress_statistics = False,
        )
        packed.append(data.reshape(-1))
        absmax.append(_quantstate_absmax_fp32(qs))
        code, dtype = qs.code, qs.dtype

    quant_state = QuantState(
        absmax = torch.cat(absmax),
        shape = value.shape,
        code = code,
        blocksize = blocksize,
        quant_type = quant_type,
        dtype = dtype,
    )
    new_param = torch.Tensor._make_subclass(Params4bit, torch.cat(packed).unsqueeze(-1))
    new_param.requires_grad = False
    new_param.quant_state = quant_state
    new_param.blocksize = blocksize
    new_param.compress_statistics = False
    new_param.quant_type = quant_type
    new_param.quant_storage = quant_storage
    new_param.bnb_quantized = True
    # Params4bit.__torch_function__ reads .module on torch.chunk/torch.split, so
    # leaving it undefined makes a sliced stack raise AttributeError where an
    # unsliced one shards fine. The prequantized path below sets it for the same
    # reason; the constructor defaults it to None.
    new_param.module = module
    return new_param


def _make_expert_params4bit(value, **kwargs):
    """Params4bit on the value's own device, slicing the quantization when the
    stack is too large for bitsandbytes to count in 32 bits."""
    if value.numel() >= _BNB_MAX_QUANTIZE_NUMEL and value.is_cuda:
        sliced = _quantize_expert_stack_in_slices(
            value,
            blocksize = kwargs.get("blocksize") or 64,
            quant_type = kwargs.get("quant_type") or "nf4",
            quant_storage = kwargs.get("quant_storage") or torch.uint8,
            module = kwargs.get("module"),
        )
        if sliced is not None:
            return sliced
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(
                f"Unsloth: expert stack of {value.numel()} elements cannot be "
                "sliced for bitsandbytes; quantizing it in one call, which may "
                "abort inside bitsandbytes."
            )
    return Params4bit(value, **kwargs).to(value.device)


# ============================================================================
# Dequantization
# ============================================================================

def _dequantize_4bit_in_slices(weight):
    """Dequantize an expert stack whose element count overflows bitsandbytes'
    32-bit counter, in expert-major slices. Returns None when the stack is
    small enough for one call, or when it cannot be split on a block boundary,
    so the caller keeps the ordinary path.

    The quantize kernel is not the only one that counts in 32 bits: dequantize
    aborts the same way, at csrc/ops.cu line 93, and it runs on every forward
    rather than once at load.
    """
    # Nothing above the size check runs an import or touches the data: this
    # function is called on EVERY forward read of a 4-bit expert stack, and
    # almost every such stack is under the cap, so the declining path is the
    # hot one. torch.Size.numel() rather than math.prod over a tuple, and the
    # QuantState import deferred past the return, keep it to a few attribute
    # reads.
    quant_state = weight.quant_state
    shape = getattr(weight, "_original_shape", None) or quant_state.shape
    numel = shape.numel() if isinstance(shape, torch.Size) else _prod(shape)
    if numel < _BNB_MAX_QUANTIZE_NUMEL or len(shape) < 2:
        return None

    from bitsandbytes.functional import QuantState

    shape = tuple(shape)
    blocksize = quant_state.blocksize
    per_expert = _prod(shape[1:])
    if per_expert == 0 or per_expert % blocksize != 0:
        return None
    # The packed tensor is not necessarily uint8: bnb_4bit_quant_storage may be
    # float16/bfloat16/float32, and a prequantized checkpoint keeps whatever it
    # was saved with. Slice in ELEMENTS of that dtype, not in bytes, or every
    # slice after the first starts two or four times too far in and the read
    # runs off the end of the tensor.
    flat = weight.data.reshape(-1)
    weights_per_element = 2 * flat.element_size()
    if per_expert % weights_per_element != 0:
        return None
    experts_per_slice = (_BNB_MAX_QUANTIZE_NUMEL - 1) // per_expert
    if experts_per_slice < 1:
        return None

    absmax = _quantstate_absmax_fp32(quant_state)
    blocks_per_expert = per_expert // blocksize
    elements_per_expert = per_expert // weights_per_element

    # Written into a preallocated output rather than collected and concatenated:
    # keeping every slice alive and then calling torch.cat costs two full dense
    # stacks at once, about 24 GiB rather than 12 GiB for Inkling-Small's
    # (256, 6144, 4096) bfloat16 projection, and the recompute path pays that
    # peak on every forward and backward. Only one slice is extra now.
    out = torch.empty(shape, dtype = quant_state.dtype, device = weight.data.device)
    for start in range(0, shape[0], experts_per_slice):
        stop = min(start + experts_per_slice, shape[0])
        sub_state = QuantState(
            absmax = absmax[start * blocks_per_expert : stop * blocks_per_expert],
            shape = torch.Size((stop - start,) + shape[1:]),
            code = quant_state.code,
            blocksize = blocksize,
            quant_type = quant_state.quant_type,
            dtype = quant_state.dtype,
        )
        out[start : stop] = bnb.functional.dequantize_4bit(
            flat[start * elements_per_expert : stop * elements_per_expert].unsqueeze(-1),
            sub_state,
        ).reshape((stop - start,) + shape[1:])
    return out


def _dequantize_bnb4bit_expert_weights(weight, target_dtype: torch.dtype):
    """Dequantize a packed Params4bit MoE expert to its logical 3D shape at
    `target_dtype`. Returns None if `weight` isn't a quantized Params4bit.
    """
    if not _is_bnb4bit_param(weight):
        return None
    if not torch.compiler.is_compiling():
        # UNSLOTH_MOE_EXPERT_CACHE stacks may hold the memory this decode needs: drop them once and retry.
        cache = sys.modules.get("unsloth_zoo.temporary_patches.moe_expert_cache")
        if cache is not None and cache.EXPERT_CACHE_STATS.get("bytes"):
            return cache.with_expert_cache_oom_retry(
                lambda: _dequantize_bnb4bit_expert_weights_once(weight, target_dtype)
            )
    return _dequantize_bnb4bit_expert_weights_once(weight, target_dtype)


def _dequantize_bnb4bit_expert_weights_once(weight, target_dtype):
    dequant = None
    try:
        from unsloth_zoo.temporary_patches.moe_triton_kernels import nf4_dequant_triton
        dequant = nf4_dequant_triton(
            weight.data, weight.quant_state, getattr(weight, "_original_shape", None),
        )
    except ImportError:
        pass
    if dequant is None:
        dequant = _dequantize_4bit_in_slices(weight)
    if dequant is None:
        dequant = bnb.functional.dequantize_4bit(weight.data, weight.quant_state)
    original_shape = getattr(weight, "_original_shape", None)
    if original_shape is not None and tuple(dequant.shape) != tuple(original_shape):
        dequant = dequant.reshape(original_shape)
    return dequant.to(target_dtype)


# ============================================================================
# Forward dispatcher
# ============================================================================

_LOGGED_BACKENDS = set()


def _log_moe_bnb4bit_backend_once(experts_module, message: str):
    # Not while tracing: Dynamo guards the set, so the recompute differs (CheckpointError).
    if torch.compiler.is_compiling():
        return
    key = (id(type(experts_module)), message)
    if key in _LOGGED_BACKENDS:
        return
    _LOGGED_BACKENDS.add(key)
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(message)


def _in_caller_dtype(output, hidden_states):
    # As with the eager experts' index_add_ into zeros_like(hidden_states).
    if isinstance(output, torch.Tensor) and output.dtype != hidden_states.dtype and hidden_states.dtype.is_floating_point:
        return output.to(hidden_states.dtype)
    return output


def _tag_expert_cache_default(experts_module):
    """Mark the packed stacks of an experts class declaring `_unsloth_expert_cache_default` (once per module), so the
    expert cache can default on for them alone (moe_expert_cache.default_requested; env unset only)."""
    if not getattr(type(experts_module), "_unsloth_expert_cache_default", False):
        return
    if getattr(experts_module, "_unsloth_expert_cache_tagged", False):
        return
    for name in ("gate_up_proj", "down_proj"):
        param = getattr(experts_module, name, None)
        while hasattr(param, "base_layer"):
            param = param.base_layer
        if param is not None and _is_bnb4bit_param(param):
            try:
                param._unsloth_expert_cache_default = True
            except Exception:
                return
    try:
        experts_module._unsloth_expert_cache_tagged = True
    except Exception:
        pass


def forward_moe_backend_bnb4bit(self, hidden_states, top_k_index, top_k_weights):
    """bnb 4-bit MoE forward: dequantize experts to the half compute dtype (W4A16), then
    dispatch to the standard MoE backend (grouped_mm / triton / native).

    Mirrors `forward_moe_backend_fp8`. Base weights stay in 4-bit Params4bit
    storage; dequantized copies are temporary.
    """
    from .moe_utils import (
        select_moe_backend_without_sonic,
        forward_native_grouped_mm,
        forward_triton_grouped_gemm,
        forward_native_moe_loop,
        swap_moe_weights_for_call,
        _gate_up_is_interleaved,
        _moe_recompute_enabled,
        _replay_pin_default,
        moe_compute_dtype,
    )
    from .moe_routed import routed_moe_forward

    _tag_expert_cache_default(self)

    # Decode-sized no-grad calls: only the routed experts (moe_routed.py).
    routed = routed_moe_forward(self, hidden_states, top_k_index, top_k_weights)
    if routed is not None:
        return routed

    target_dtype = moe_compute_dtype(hidden_states)

    # Same recompute-vs-pin policy as forward_native_grouped_mm; recompute keeps the packed Params4bit.
    if (
        select_moe_backend_without_sonic(hidden_states.device) == "grouped_mm"
        and _is_bnb4bit_param(self.gate_up_proj)
        and _is_bnb4bit_param(self.down_proj)
        and _moe_recompute_enabled(
            self.gate_up_proj, dtype=target_dtype,
            replay_pin_default=_replay_pin_default(self, top_k_index, hidden_states.device),
        )
    ):
        _log_moe_bnb4bit_backend_once(self, "Unsloth: MoE bnb4bit grouped_mm with backward-recompute.")
        output = forward_native_grouped_mm(self, hidden_states.to(target_dtype), top_k_index, top_k_weights)
        return _in_caller_dtype(output, hidden_states)

    gate_up_weight = _dequantize_bnb4bit_expert_weights(self.gate_up_proj, target_dtype)
    down_weight = _dequantize_bnb4bit_expert_weights(self.down_proj, target_dtype)
    if gate_up_weight is None or down_weight is None:
        return None  # not bnb4bit (mixed state) — fall through to caller

    backend = select_moe_backend_without_sonic(hidden_states.device)
    if backend == "grouped_mm":
        _log_moe_bnb4bit_backend_once(self, "Unsloth: MoE bnb4bit using dequantize-plus-grouped_mm.")
        forward_fn = forward_native_grouped_mm
    elif backend == "unsloth_triton" and not _gate_up_is_interleaved(self):
        _log_moe_bnb4bit_backend_once(self, "Unsloth: MoE bnb4bit using dequantize-plus-Triton grouped GEMM.")
        forward_fn = forward_triton_grouped_gemm
        # Off by default: lowers peak memory but adds a dequant per projection in backward.
        if (
            torch.is_grad_enabled()
            and os.environ.get("UNSLOTH_MOE_RECOMPUTE") == "1"
            and _moe_recompute_enabled(self.gate_up_proj, dtype=target_dtype)
            and _moe_recompute_enabled(self.down_proj, dtype=target_dtype)
        ):
            gate_up_src, down_src = self.gate_up_proj, self.down_proj
            forward_fn = functools.partial(
                forward_triton_grouped_gemm,
                base_providers={
                    "gate_up_proj": lambda: _dequantize_bnb4bit_expert_weights(gate_up_src, target_dtype),
                    "down_proj": lambda: _dequantize_bnb4bit_expert_weights(down_src, target_dtype),
                },
            )
    else:
        _log_moe_bnb4bit_backend_once(self, "Unsloth: MoE bnb4bit using dequantize-plus-native_torch loop.")
        forward_fn = forward_native_moe_loop

    output = swap_moe_weights_for_call(
        self,
        gate_up_weight,
        down_weight,
        forward_fn,
        hidden_states.to(target_dtype),
        top_k_index,
        top_k_weights,
    )
    return _in_caller_dtype(output, hidden_states)


# ============================================================================
# transformers integration patches
# ============================================================================

# Unpatched families (tencent/Hy3) keep transformers' generic experts forward, which matmuls packed uint8.
_GENERIC_EXPERTS_FORWARD_FILE = ("transformers", "integrations", "moe.py")

# Module global, passed as an argument below: _forward_statically_reads_stash only follows global names the forward calls.
from . import moe_utils as _moe_utils
from .moe_utils import get_forward_moe_backend


def _is_generic_transformers_experts_forward(forward) -> bool:
    code = getattr(forward, "__code__", None)
    if code is None:
        return False
    parts = code.co_filename.replace("\\", "/").split("/")
    return tuple(parts[-3:]) == _GENERIC_EXPERTS_FORWARD_FILE


def _experts_have_own_apply_gate(module: nn.Module) -> bool:
    apply_gate = getattr(type(module), "_apply_gate", None)
    return apply_gate is not None and getattr(apply_gate, "__name__", "") != "_default_apply_gate"


def _experts_layout_is_standard(module: nn.Module) -> bool:
    """Concatenated [gate; up] gate_up_proj (E, 2*I, H), down_proj (E, H, I), no biases."""
    # Newer flags are absent on transformers 5.0, whose only layout was the standard one.
    if not getattr(module, "has_gate", True):
        return False
    if getattr(module, "has_bias", False) or getattr(module, "is_transposed", False):
        return False
    if not getattr(module, "is_concatenated", True):
        return False
    if not _experts_have_own_apply_gate(module) and not callable(getattr(module, "act_fn", None)):
        return False
    gate_up_shape = tuple(getattr(module.gate_up_proj, "_original_shape", None) or module.gate_up_proj.shape)
    down_shape = tuple(getattr(module.down_proj, "_original_shape", None) or module.down_proj.shape)
    if len(gate_up_shape) != 3 or len(down_shape) != 3:
        return False
    num_experts, two_intermediate, hidden = gate_up_shape
    return (
        down_shape == (num_experts, hidden, two_intermediate // 2)
        and two_intermediate % 2 == 0
    )


def _forward_generic_experts_eagerly(resolve_backend, self, hidden_states, top_k_index, top_k_weights):
    """Kept out of compiled regions: traced there, the backend recomputed a different graph under
    gradient checkpointing (CheckpointError). Unsloth's per-layer block compile keeps one graph per
    layer across the recompute, so inside it (UNSLOTH_DECODE_COMPILE set) the backend is traced,
    resolved ahead of time: the resolver's cache-file checks are not traceable. Eager calls reuse it
    too: the resolver re-reads moe_utils.py per call."""
    backend = _moe_utils._CACHED_FORWARD_MOE_BACKEND
    if backend is None:
        backend = resolve_backend()
    return backend(self, hidden_states, top_k_index, top_k_weights)


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    from .utils import torch_compiler_disable_unless_decode
    _forward_generic_experts_eagerly = torch_compiler_disable_unless_decode(
        _forward_generic_experts_eagerly, recursive = True
    )


def _drop_expert_parallel_sentinel(module, top_k_index, top_k_weights):
    """RouterParallel marks non-local routes with index num_experts; send them to expert 0 at zero weight."""
    num_experts = getattr(module, "num_experts", None)
    if num_experts is None:
        num_experts = module.gate_up_proj.shape[0]
    sentinel = top_k_index >= num_experts
    return top_k_index.masked_fill(sentinel, 0), top_k_weights.masked_fill(sentinel, 0)


def _route_generic_bnb4bit_experts_class(module: nn.Module) -> bool:
    """Route bnb 4-bit instances of a generic-forward experts class; 16-bit ones keep the original."""
    klass = type(module)
    if getattr(klass, "_unsloth_bnb4bit_routed", False):
        return True
    original_forward = klass.__dict__.get("forward", None)
    if not _is_generic_transformers_experts_forward(original_forward):
        return False
    if not _experts_layout_is_standard(module):
        return False

    def forward(self, hidden_states, top_k_index, top_k_weights, *args, **kwargs):
        if not args and not kwargs and _moe_uses_bnb4bit_expert_weights(self):
            top_k_index, top_k_weights = _drop_expert_parallel_sentinel(self, top_k_index, top_k_weights)
            return _forward_generic_experts_eagerly(
                get_forward_moe_backend, self, hidden_states, top_k_index, top_k_weights
            )
        return original_forward(self, hidden_states, top_k_index, top_k_weights, *args, **kwargs)

    forward.__wrapped__ = original_forward
    forward.__doc__ = original_forward.__doc__
    get_forward_moe_backend()  # resolve eagerly so a traced first call needs no file checks
    # Set only on classes routed here, so every patched family computes as before.
    klass._unsloth_own_apply_gate = _experts_have_own_apply_gate(module)
    klass.forward = forward
    klass._unsloth_bnb4bit_routed = True
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: routing bnb 4-bit {klass.__name__} through the Unsloth MoE backend.")
    return True


def replace_expert_params_with_bnb_params(
    model: nn.Module,
    modules_to_not_convert: Optional[List[str]] = None,
    quantization_config = None,
    pre_quantized: bool = False,
) -> nn.Module:
    """Replace MoE gate_up_proj / down_proj nn.Parameters with Params4bit."""

    try:
        from transformers.quantizers.quantizers_utils import should_convert_module
    except Exception as e:
        return raise_error("transformers.quantizers.quantizers_utils.should_convert_module", e)

    has_been_replaced = False

    for module_name, module in model.named_modules():
        if not should_convert_module(module_name, modules_to_not_convert):
            continue

        if not _is_expert_module(module):
            continue
        if not _expert_forward_is_handled(module):
            _log_unhandled_expert_module_once(module_name, module)
            continue

        gate_up_proj = module.gate_up_proj
        down_proj = module.down_proj

        if isinstance(gate_up_proj, Params4bit) or isinstance(down_proj, Params4bit):
            continue
        with torch.device("meta"):
            placeholder_gate_up = Params4bit(
                torch.zeros(gate_up_proj.shape),
                requires_grad=False,
                compress_statistics=quantization_config.bnb_4bit_use_double_quant,
                quant_type=quantization_config.bnb_4bit_quant_type,
                quant_storage=quantization_config.bnb_4bit_quant_storage,
            )

            placeholder_down = Params4bit(
                torch.zeros(down_proj.shape),
                requires_grad=False,
                compress_statistics=quantization_config.bnb_4bit_use_double_quant,
                quant_type=quantization_config.bnb_4bit_quant_type,
                quant_storage=quantization_config.bnb_4bit_quant_storage,
            )

        module.gate_up_proj = placeholder_gate_up
        module.down_proj = placeholder_down
        has_been_replaced = True
        _route_generic_bnb4bit_experts_class(module)

        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: Prepared {module_name}'s gate_up_proj & down_proj for BNB 4-bit quantization (shapes: {gate_up_proj.shape}, {down_proj.shape})")

    if not has_been_replaced and UNSLOTH_ENABLE_LOGGING:
        logger.info(
            f"Unsloth: No MoE expert parameters were found to be replaced for "
            f"{getattr(model, 'name_or_path', type(model).__name__)} (expected for non-MoE)"
        )

    return model


def patch_bnb4bit_quantize_convert():
    """Convert nn.Parameter experts to Params4bit during weight loading,
    preserving original shape for PEFT LoRA compatibility.
    """

    try:
        from transformers.integrations.bitsandbytes import Bnb4bitQuantize
    except Exception as e:
        return raise_error("transformers.integrations.bitsandbytes.Bnb4bitQuantize", e)

    if hasattr(Bnb4bitQuantize.convert, "_unsloth_moe_patched"):
        return

    original_convert = Bnb4bitQuantize.convert

    def patched_convert(
        self,
        input_dict: dict[str, Union[list[torch.Tensor], torch.Tensor]],
        # typing.Optional, not `str | None`: PEP 604 evaluates at def time and raises
        # on the 3.9 floor, and deferring it with `from __future__ import annotations`
        # would stringify every annotation in this module, which patch_function's
        # default strict signature match compares against the live upstream ones.
        full_layer_name: Optional[str] = None,
        model: Optional[torch.nn.Module] = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        value = list(input_dict.values())[0]
        if isinstance(value, (list, tuple)):
            value = value[0]

        try:
            from transformers.quantizers.quantizers_utils import get_module_from_name
            module, _ = get_module_from_name(model, full_layer_name)

            if _is_expert_module(module) and _expert_forward_is_handled(module):
                old_value = model.get_parameter_or_buffer(full_layer_name)
                old_dict = {k: v for k, v in old_value.__dict__.items()}
                new_value = _make_expert_params4bit(value, requires_grad=False, **old_dict)
                # _original_shape is needed by PEFT LoRA to recover the logical 3D shape.
                new_value._original_shape = value.shape
                module._is_hf_initialized = True
                return {full_layer_name: new_value}

        except (KeyError, AttributeError) as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.info(f"Unsloth: expert convert fall-through for {full_layer_name}: {e}")

        return original_convert(self, input_dict, full_layer_name=full_layer_name, model=model, **kwargs)

    patched_convert._unsloth_moe_patched = True
    patch_function(Bnb4bitQuantize, "convert", patched_convert, match_level = "relaxed")

    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: Patched Bnb4bitQuantize.convert for MoE expert parameter support")
pass


def patch_bnb4bit_quantizer_param_needs_quantization():
    """Recognize MoE expert modules of Params4bit type as needing quantization."""

    try:
        from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
        from transformers.quantizers.quantizers_utils import get_module_from_name
    except Exception as e:
        return raise_error("transformers.quantizers.quantizer_bnb_4bit.Bnb4BitHfQuantizer", e)

    original_param_needs_quantization = getattr(Bnb4BitHfQuantizer, "param_needs_quantization", None)
    if original_param_needs_quantization is None:
        return

    if getattr(original_param_needs_quantization, "_unsloth_moe_patched", False):
        return

    # PreTrainedModel is a string annotation, never imported or evaluated here.
    def patched_param_needs_quantization(self, model: "PreTrainedModel", param_name: str, **kwargs) -> bool:  # noqa: F821
        if original_param_needs_quantization(self, model, param_name, **kwargs):
            return True

        try:
            module, name = get_module_from_name(model, param_name)
            if name in ("gate_up_proj", "down_proj"):
                param = getattr(module, name, None)
                if isinstance(param, Params4bit) and not getattr(param, "bnb_quantized", False):
                    return True
        except (KeyError, AttributeError) as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.info(f"Unsloth: param_needs_quantization fall-through for {param_name}: {e}")

        return False

    patched_param_needs_quantization._unsloth_moe_patched = True
    patch_function(Bnb4BitHfQuantizer, "param_needs_quantization", patched_param_needs_quantization)

    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: Patched Bnb4BitHfQuantizer.param_needs_quantization for MoE expert parameters")
pass


def patch_bnb4bit_quantizer_process_model():
    try:
        from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
    except Exception as e:
        return raise_error("transformers.quantizers.quantizer_bnb_4bit.Bnb4BitHfQuantizer", e)

    if hasattr(Bnb4BitHfQuantizer._process_model_before_weight_loading, "_unsloth_moe_patched"):
        return

    original_process_model_before_weight_loading = Bnb4BitHfQuantizer._process_model_before_weight_loading

    def patched_process_model_before_weight_loading(self, model, device_map, **kwargs):
        original_process_model_before_weight_loading(self, model, device_map, **kwargs)

        model = replace_expert_params_with_bnb_params(
            model,
            modules_to_not_convert=self.modules_to_not_convert,
            quantization_config=self.quantization_config,
            pre_quantized=self.pre_quantized,
        )
        return model

    patched_process_model_before_weight_loading._unsloth_moe_patched = True
    patch_function(Bnb4BitHfQuantizer, "_process_model_before_weight_loading", patched_process_model_before_weight_loading, match_level = "relaxed")
pass


def patch_transformers_weight_converter_kwargs():
    """Drop kwargs PEFT 0.19 passes to WeightConverter (distributed_operation,
    quantization_operation, ...) that transformers 5.6.2's __init__ rejects,
    which otherwise raises TypeError in PeftModel.from_pretrained for MoE 4-bit.
    """
    try:
        from transformers.core_model_loading import WeightConverter
    except ImportError:
        return

    if getattr(WeightConverter.__init__, "_unsloth_kwargs_patched", False):
        return

    _original_init = WeightConverter.__init__

    import inspect
    try:
        original_params = set(inspect.signature(_original_init).parameters)
    except (TypeError, ValueError):
        original_params = {"self", "source_patterns", "target_patterns", "operations"}

    def _patched_init(self, *args, **kwargs):
        accepted = {k: v for k, v in kwargs.items() if k in original_params}
        return _original_init(self, *args, **accepted)

    _patched_init._unsloth_kwargs_patched = True
    WeightConverter.__init__ = _patched_init

    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: Patched transformers WeightConverter.__init__ to ignore unknown kwargs (peft 0.19 forward-compat)")
pass


# ============================================================================
# PEFT LoRA for stacked-MoE bnb 4-bit experts: logical 3-D shape; merge dequant-add-requant.
# ============================================================================

class _ParamShapeProxy:
    """Expose 4bit MoE param attributes correctly for PEFT LoRA; delegate the rest."""

    def __init__(self, param, shape):
        self._param = param
        self._shape = shape
        self._ndim = len(shape)

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self) -> int:
        return self._ndim

    @property
    def dtype(self):
        # param.dtype: pre-quant compute dtype, so PEFT casts never truncate bf16 LoRA deltas.
        quant_state = getattr(self._param, "quant_state", None)
        qs_dtype = getattr(quant_state, "dtype", None) if quant_state is not None else None
        if qs_dtype is not None and (qs_dtype.is_floating_point or qs_dtype.is_complex):
            return qs_dtype
        return self._param.dtype

    def __getattr__(self, name):
        return getattr(self._param, name)


def patch_peft_param_wrapper_4bit_expert_shape():
    """Patch ParamWrapper.get_param() to return a proxy exposing
    .shape = _original_shape for 4bit MoE params (param.shape is wrong for them).
    """
    try:
        from peft.tuners.lora.layer import ParamWrapper
        from peft.utils.integrations import get_bnb_param_type
    except (ImportError, AttributeError):
        return

    if getattr(ParamWrapper.get_param, "_unsloth_4bit_expert_patched", False):
        return

    _original_get_param = ParamWrapper.get_param

    def _patched_get_param(self):
        param = _original_get_param(self)
        if get_bnb_param_type(param) == "4bit":
            shape = getattr(param, "_original_shape", None)
            if shape is not None and len(shape) == 3:
                # Don't touch in_features/out_features: PEFT 0.19's update_layer
                # swaps them for 3D params and calls get_param() again afterwards.
                self.num_experts = shape[0]
                return _ParamShapeProxy(param, shape)
            raise ValueError(
                "unsloth: ParamWrapper.get_param() encountered a 4-bit Params4bit "
                f"without a 3D _original_shape attribute (param shape={tuple(param.shape)}). "
                "This usually means the MoE quantizer patch did not run during model load, "
                "or this parameter is not a stacked MoE expert and should not be in "
                "LoraConfig.target_parameters."
            )
        return param

    _patched_get_param._unsloth_4bit_expert_patched = True
    patch_function(ParamWrapper, "get_param", _patched_get_param)
pass


def patch_peft_param_wrapper_merge_4bit():
    """Override ParamWrapper.merge/unmerge with a dequantize -> add ->
    re-quantize cycle for Params4bit MoE experts with a 3D _original_shape.

    PEFT's in-place `param.data += delta_weight` fails here: `param.data` is
    packed (N_packed, 1) uint8 storage while `delta_weight` is the logical 3D.
    """
    try:
        from peft.tuners.lora.layer import ParamWrapper, check_adapters_to_merge
    except (ImportError, AttributeError):
        return
    try:
        import bitsandbytes as bnb
        from bitsandbytes.nn import Params4bit
    except ImportError:
        return

    if getattr(ParamWrapper.merge, "_unsloth_4bit_moe_patched", False):
        return

    _original_merge = ParamWrapper.merge
    _original_unmerge = ParamWrapper.unmerge

    def _is_4bit_moe_param(param):
        return isinstance(param, Params4bit) and getattr(param, "_original_shape", None) is not None

    def _dequant_param_for_merge(param, parameter_name):
        """Dequantize a Params4bit MoE expert to logical 3D at the compute
        dtype; raises if `quant_state` is unpopulated. Shared by merge/unmerge."""
        quant_state = getattr(param, "quant_state", None)
        if quant_state is None:
            raise RuntimeError(
                "unsloth: ParamWrapper saw a Params4bit MoE expert with "
                f"quant_state=None on {parameter_name}. The MoE quantizer "
                "patch likely did not finish before merge_and_unload()."
            )
        compute_dtype = getattr(quant_state, "dtype", None) or torch.bfloat16
        dequant = _dequantize_bnb4bit_expert_weights(param, compute_dtype)
        return dequant, compute_dtype

    def _requantize_like(reference, new_data, original_shape):
        kwargs = dict(
            requires_grad=False,
            blocksize=getattr(reference, "blocksize", 64),
            compress_statistics=getattr(reference, "compress_statistics", True),
            quant_type=getattr(reference, "quant_type", "nf4"),
            quant_storage=getattr(reference, "quant_storage", torch.uint8),
        )
        device = reference.device
        if device.type == "meta":
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda" and new_data.numel() >= _BNB_MAX_QUANTIZE_NUMEL:
            # merge_and_unload() re-quantizes the very stack that had to be
            # sliced to be quantized at all, so the same 32-bit element count
            # aborts here. Route it through the sliced path too; below the
            # threshold the original single call is unchanged.
            new_param = _make_expert_params4bit(
                new_data.detach().to(device).contiguous(),
                requires_grad = False,
                blocksize = kwargs["blocksize"],
                quant_type = kwargs["quant_type"],
                quant_storage = kwargs["quant_storage"],
            )
        else:
            new_param = Params4bit(new_data.detach().to("cpu").contiguous(), **kwargs).to(device)
        new_param._original_shape = torch.Size(original_shape)
        return new_param

    def _merge_on_own_grid(layer, param, shape, adapter):
        """merge_and_unload: write the LoRA into the 4-bit codes. Quantizing the sum again rounds an update below half a
        step away, as the stack already sits on the 4-bit grid."""
        try:
            from unsloth.models.lora_merge import merge_nf4_stack
        except ImportError:
            return False
        if getattr(param, "quant_state", None) is None:
            return False
        delta = layer.get_delta_weight(adapter)
        if tuple(delta.shape) != tuple(shape):
            return False
        merged = merge_nf4_stack(param, delta, layer)
        if merged is None:
            return False
        param.data = merged
        return True

    def _patched_merge(self, safe_merge=False, adapter_names=None):
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return

        base_layer = self.get_base_layer()
        param = getattr(base_layer, self.parameter_name)

        if not _is_4bit_moe_param(param):
            return _original_merge(self, safe_merge=safe_merge, adapter_names=adapter_names)

        for active_adapter in adapter_names:
            if active_adapter not in self.lora_A.keys():
                continue
            param = getattr(base_layer, self.parameter_name)
            original_shape = torch.Size(getattr(param, "_original_shape"))
            if len(adapter_names) == 1 and _merge_on_own_grid(self, param, original_shape, active_adapter):
                self.merged_adapters.append(active_adapter)
                continue
            dequant, compute_dtype = _dequant_param_for_merge(param, self.parameter_name)
            delta_weight = self.get_delta_weight(active_adapter).to(
                device=dequant.device, dtype=compute_dtype
            )
            if delta_weight.shape != dequant.shape:
                raise RuntimeError(
                    f"unsloth: delta_weight shape {tuple(delta_weight.shape)} does not "
                    f"match dequantized expert shape {tuple(dequant.shape)} for "
                    f"{self.parameter_name}/adapter={active_adapter}."
                )
            merged = dequant + delta_weight

            if safe_merge and not torch.isfinite(merged).all():
                raise ValueError(
                    f"NaNs detected in the merged weights. The adapter {active_adapter} seems to be broken"
                )

            new_param = _requantize_like(param, merged, original_shape)
            setattr(base_layer, self.parameter_name, new_param)
            self.merged_adapters.append(active_adapter)

    def _patched_unmerge(self):
        if not self.merged:
            import warnings
            warnings.warn("Already unmerged. Nothing to do.")
            return

        base_layer = self.get_base_layer()
        param = getattr(base_layer, self.parameter_name)
        if not _is_4bit_moe_param(param):
            return _original_unmerge(self)

        while len(self.merged_adapters) > 0:
            active_adapter = self.merged_adapters.pop()
            if active_adapter not in self.lora_A.keys():
                continue
            param = getattr(base_layer, self.parameter_name)
            original_shape = torch.Size(getattr(param, "_original_shape"))
            dequant, compute_dtype = _dequant_param_for_merge(param, self.parameter_name)
            delta_weight = self.get_delta_weight(active_adapter).to(
                device=dequant.device, dtype=compute_dtype
            )
            unmerged = dequant - delta_weight
            new_param = _requantize_like(param, unmerged, original_shape)
            setattr(base_layer, self.parameter_name, new_param)

    _patched_merge._unsloth_4bit_moe_patched = True
    _patched_unmerge._unsloth_4bit_moe_patched = True
    patch_function(ParamWrapper, "merge", _patched_merge, match_level="relaxed")
    patch_function(ParamWrapper, "unmerge", _patched_unmerge, match_level="relaxed")
pass


# ============================================================================
# Prequantized checkpoint loading (transformers v5)
# ============================================================================

def _bnb4bit_expert_weight_conversions(hf_quantizer):
    """WeightConverters for prequantized bnb 4-bit MoE expert params.

    The stock quantizer registers Bnb4bitDeserialize only for params named
    `weight`, so fused expert params (gate_up_proj/down_proj) load as raw
    packed uint8 and their aux keys are dropped. Register equivalents here.
    """
    from transformers.core_model_loading import WeightConverter
    from transformers.integrations.bitsandbytes import Bnb4bitDeserialize
    from transformers.quantizers.quantizers_utils import get_module_from_name

    class _ExpertDeserialize(Bnb4bitDeserialize):
        def __init__(self, hf_quantizer, param_name):
            super().__init__(hf_quantizer)
            self.param_name = param_name

        def convert(self, input_dict, model=None, full_layer_name=None, **kwargs):
            if len(input_dict) == 1:
                # no quant stats collected -> not prequantized
                return _cast_unquantized_passthrough(self, input_dict)
            input_dict = dict(input_dict)  # avoid mutating the caller's dict
            for key, value in list(input_dict.items()):
                if isinstance(value, list):
                    input_dict[key] = value[0]
            weight = input_dict.pop(self.param_name)
            # A floating-point expert in its logical 3-D shape is dense: stale stats
            # beside it would make from_prequantized read its bytes as packed nf4.
            # Packed payloads are flattened to [n, 1], also under a float quant_storage.
            if weight.is_floating_point() and weight.dim() == 3:
                if UNSLOTH_ENABLE_LOGGING:
                    logger.info(
                        f"Unsloth: {full_layer_name} is stored dense ({weight.dtype}); "
                        f"ignoring the quantization stats beside it: {sorted(input_dict)}"
                    )
                return _cast_unquantized_passthrough(self, {self.param_name: weight})
            module, _ = get_module_from_name(model, full_layer_name)
            new_value = Params4bit.from_prequantized(
                data=weight,
                quantized_stats=input_dict,
                requires_grad=False,
                device=weight.device,
                module=module,
            )
            # _original_shape is needed by PEFT LoRA to recover the logical 3D shape.
            if getattr(new_value, "quant_state", None) is not None:
                new_value._original_shape = new_value.quant_state.shape
            module._is_hf_initialized = True
            return {self.param_name: new_value}

    converters = []
    for pname in ("gate_up_proj", "down_proj"):
        converters.append(
            WeightConverter(
                source_patterns=[
                    f"{pname}.nested_absmax",
                    f"{pname}.nested_quant_map",
                    f"{pname}.quant_map",
                    f"{pname}.absmax",
                    f"{pname}.quant_state.bitsandbytes__nf4",
                    f"{pname}.quant_state.bitsandbytes__fp4",
                    pname,
                ],
                target_patterns=pname,
                operations=[_ExpertDeserialize(hf_quantizer, pname)],
            )
        )
    return converters


def patch_bnb4bit_quantizer_weight_conversions():
    """Extend get_weight_conversions so prequantized MoE expert params deserialize."""
    try:
        from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
    except Exception as e:
        return raise_error("transformers.quantizers.quantizer_bnb_4bit.Bnb4BitHfQuantizer", e)

    original_get_weight_conversions = getattr(Bnb4BitHfQuantizer, "get_weight_conversions", None)
    if original_get_weight_conversions is None:
        return
    if getattr(original_get_weight_conversions, "_unsloth_moe_patched", False):
        return

    def patched_get_weight_conversions(self):
        conversions = original_get_weight_conversions(self)
        if self.pre_quantized:
            try:
                conversions = list(conversions) + _bnb4bit_expert_weight_conversions(self)
            except Exception as e:
                if UNSLOTH_ENABLE_LOGGING:
                    logger.info(f"Unsloth: expert weight conversions unavailable: {e}")
        return conversions

    patched_get_weight_conversions._unsloth_moe_patched = True
    patch_function(Bnb4BitHfQuantizer, "get_weight_conversions", patched_get_weight_conversions)
pass


_AUX_SUFFIXES = (
    ".nested_absmax",
    ".nested_quant_map",
    ".quant_map",
    ".absmax",
    ".quant_state.bitsandbytes__nf4",
    ".quant_state.bitsandbytes__fp4",
)


def _quantstate_absmax_fp32(qs):
    """Materialize a QuantState's absmax as flat fp32 (denesting double-quant)."""
    if getattr(qs, "nested", False):
        absmax = bnb.functional.dequantize_blockwise(qs.absmax, qs.state2)
        absmax = absmax + qs.offset
        return absmax.float()
    return qs.absmax.float()


def _cast_dense_experts_to_param_dtype(out, model, full_layer_name):
    """Cast an unquantized expert fallback to the destination param dtype: `hf_quantizer` on the twins makes
    transformers skip the model-dtype cast (`get_new_dtype` returns None) and `set_param_for_module` never recasts."""
    if model is None or not full_layer_name:
        return out
    module_path, _, param_name = full_layer_name.rpartition(".")
    try:
        module = model.get_submodule(module_path) if module_path else model
    except AttributeError:
        return out
    slot = getattr(module, param_name, None)
    dtype = getattr(slot, "dtype", None)
    if not isinstance(slot, torch.Tensor) or not dtype.is_floating_point:
        return out
    return {
        key: value.to(dtype)
        if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != dtype
        else value
        for key, value in out.items()
    }


def _bnb4bit_per_expert_conversions(model_conversions, hf_quantizer):
    """Quantized twins of the model's per-expert MoE merge converters.

    Old checkpoints store one quantized tensor per expert per projection; the
    model's MergeModulelist converters byte-concat the packed uint8 as if bf16
    and drop the absmax/quant_map aux keys. Each twin also collects the aux
    keys and rebuilds one stacked Params4bit (byte concat is exact when each
    segment fills whole quant blocks; otherwise it repacks from dequantized
    values to keep block boundaries aligned). Twins must be PREPENDED to
    win the first-match scan; bare-weight patterns are `$`-anchored so they do
    not shadow the model converter in pattern_to_converter.
    """
    from transformers.core_model_loading import WeightConverter, ConversionOps
    from transformers.quantizers.quantizers_utils import get_module_from_name
    from bitsandbytes.functional import QuantState
    from copy import deepcopy

    class _PerExpertStackDeserialize(ConversionOps):
        def __init__(self, base_sources, anchored_sources, original_ops, hf_quantizer = None):
            # transformers >= 5.21 keeps checkpoint dtypes only for converters whose op has `hf_quantizer`.
            self.hf_quantizer = hf_quantizer
            self.base_sources = base_sources          # e.g. ["mlp.experts.*.gate_proj.weight", ...]
            self.anchored_sources = anchored_sources  # same, "$"-anchored (collection keys)
            self.original_ops = original_ops          # model's ops, for unquantized fallback

        def convert(self, input_dict, model=None, full_layer_name=None,
                    target_patterns=None, missing_keys=None, config=None, **kwargs):
            has_aux = any(
                (base + suf) in input_dict
                for base in self.base_sources
                for suf in _AUX_SUFFIXES
            )
            if not has_aux:
                # Unquantized experts in this layer (e.g. dynamic-quant skip layers):
                # replicate the model's own merge exactly.
                out = {
                    orig: input_dict[anch]
                    for orig, anch in zip(self.base_sources, self.anchored_sources)
                    if anch in input_dict
                }
                for op in self.original_ops:
                    out = op.convert(
                        out,
                        source_patterns=self.base_sources,
                        target_patterns=target_patterns,
                        full_layer_name=full_layer_name,
                        model=model,
                        config=config,
                        missing_keys=missing_keys,
                    )
                return _cast_dense_experts_to_param_dtype(out, model, full_layer_name)

            input_dict = dict(input_dict)  # avoid mutating the caller's dict
            for key, value in list(input_dict.items()):
                if not isinstance(value, list):
                    input_dict[key] = [value]

            # Only keep sources actually present; guard against missing/mismatched keys.
            present_sources = [
                (base, anch)
                for base, anch in zip(self.base_sources, self.anchored_sources)
                if anch in input_dict
            ]
            if not present_sources:
                raise ValueError(
                    f"Unsloth: no expert weights found in input_dict for {full_layer_name}"
                )

            counts = {len(input_dict[anch]) for _, anch in present_sources}
            if len(counts) != 1:
                raise ValueError(
                    f"Unsloth: inconsistent per-expert tensor counts {counts} for {full_layer_name}"
                )
            num_experts = counts.pop()

            device = input_dict[present_sources[0][1]][0].device
            first_qs = None
            src_shapes = []
            per_src_absmax = []  # [src][expert] fp32 absmax
            per_src_qs = []      # [src][expert] QuantState (for the misaligned fallback)
            for base, anch in present_sources:
                absmax_list, qs_list = [], []
                for e in range(num_experts):
                    qd = {}
                    for suf in _AUX_SUFFIXES:
                        vals = input_dict.get(base + suf)
                        if vals is not None and e < len(vals):
                            qd["weight" + suf] = vals[e]
                    qs = QuantState.from_dict(qs_dict=qd, device=device)
                    if first_qs is None:
                        first_qs = qs
                    if e == 0:
                        src_shapes.append(tuple(qs.shape))
                    absmax_list.append(_quantstate_absmax_fp32(qs))
                    qs_list.append(qs)
                per_src_absmax.append(absmax_list)
                per_src_qs.append(qs_list)

            out_dim = sum(s[0] for s in src_shapes)
            in_dim = src_shapes[0][1]
            if any(s[1] != in_dim for s in src_shapes):
                raise ValueError(f"Unsloth: mismatched expert in_dims {src_shapes} for {full_layer_name}")

            blocksize = first_qs.blocksize
            if any((s[0] * s[1]) % blocksize != 0 for s in src_shapes):
                # A segment ends mid-block, so raw byte/absmax concatenation would
                # scale everything after it with the wrong absmax. Repack from
                # dequantized values instead (exact block boundaries, tiny requant noise).
                full = torch.stack([
                    torch.cat([
                        bnb.functional.dequantize_4bit(
                            input_dict[anch][e].reshape(-1, 1), per_src_qs[i][e]
                        )
                        for i, (_, anch) in enumerate(present_sources)
                    ], dim=0)
                    for e in range(num_experts)
                ])
                full = full.to(device, first_qs.dtype).contiguous()
                # Repacking means one quantize call over the WHOLE stack, so this
                # branch reaches the same 32-bit element count that the load path
                # has to slice around. Reached by an old per-expert checkpoint
                # whose segments end mid-block; nothing else about it is
                # oversized-specific, so it would abort inside bitsandbytes on a
                # stack the ordinary path handles. Slice it the same way.
                sliced = None
                if full.numel() >= _BNB_MAX_QUANTIZE_NUMEL:
                    sliced = _quantize_expert_stack_in_slices(
                        full, blocksize=blocksize, quant_type=first_qs.quant_type,
                    )
                if sliced is not None:
                    data, quant_state = sliced.data, sliced.quant_state
                else:
                    data, quant_state = bnb.functional.quantize_4bit(
                        full,
                        blocksize=blocksize,
                        quant_type=first_qs.quant_type,
                        compress_statistics=False,
                    )
                quant_state.shape = torch.Size((num_experts, out_dim, in_dim))
            else:
                packed_rows, absmax_rows = [], []
                for e in range(num_experts):
                    packed_rows.append(torch.cat(
                        [input_dict[anch][e].reshape(-1) for _, anch in present_sources]
                    ))
                    absmax_rows.append(torch.cat([per_src_absmax[i][e] for i in range(len(present_sources))]))
                data = torch.stack(packed_rows).unsqueeze(-1)  # (E, bytes_per_expert, 1)
                absmax = torch.cat(absmax_rows)

                quant_state = QuantState(
                    absmax=absmax,
                    shape=torch.Size((num_experts, out_dim, in_dim)),
                    code=first_qs.code.to(device),
                    blocksize=blocksize,
                    quant_type=first_qs.quant_type,
                    dtype=first_qs.dtype,
                )
            new_param = torch.Tensor._make_subclass(Params4bit, data.to(device))
            new_param.requires_grad = False
            new_param.quant_state = quant_state
            new_param.blocksize = quant_state.blocksize
            new_param.compress_statistics = False
            new_param.quant_type = quant_state.quant_type
            new_param.quant_storage = data.dtype
            new_param.bnb_quantized = True
            # Logical 3D shape for PEFT LoRA's ParamWrapper.get_param (_original_shape).
            new_param._original_shape = torch.Size((num_experts, out_dim, in_dim))
            module, _ = get_module_from_name(model, full_layer_name)
            new_param.module = module
            module._is_hf_initialized = True
            return {target_patterns[0]: new_param}

    class _FusedExpertDeserialize(ConversionOps):
        """Quantized twin of a model's fused expert converter (e.g. a Transpose).

        A fused prequantized checkpoint stores packed uint8 + aux keys that the
        model's own converter would mangle (ops like Transpose cannot apply to
        packed data). With aux keys, rebuild the Params4bit directly; without
        them, replicate the model's ops so unquantized checkpoints are untouched.
        """

        def __init__(self, base_source, anchored_source, original_ops, hf_quantizer = None):
            self.hf_quantizer = hf_quantizer
            self.base_source = base_source
            self.anchored_source = anchored_source
            self.original_ops = original_ops

        def convert(self, input_dict, model=None, full_layer_name=None,
                    target_patterns=None, missing_keys=None, config=None, **kwargs):
            has_aux = any((self.base_source + suf) in input_dict for suf in _AUX_SUFFIXES)
            if not has_aux:
                out = {self.base_source: input_dict[self.anchored_source]}
                for op in self.original_ops:
                    out = op.convert(
                        out,
                        source_patterns=[self.base_source],
                        target_patterns=target_patterns,
                        full_layer_name=full_layer_name,
                        model=model,
                        config=config,
                        missing_keys=missing_keys,
                    )
                return _cast_dense_experts_to_param_dtype(out, model, full_layer_name)

            input_dict = dict(input_dict)  # avoid mutating the caller's dict
            for key, value in list(input_dict.items()):
                if isinstance(value, list):
                    input_dict[key] = value[0]
            weight = input_dict.pop(self.anchored_source)
            stats = {
                (self.base_source + suf): input_dict[self.base_source + suf]
                for suf in _AUX_SUFFIXES
                if (self.base_source + suf) in input_dict
            }
            module, _ = get_module_from_name(model, full_layer_name)
            new_value = Params4bit.from_prequantized(
                data=weight,
                quantized_stats=stats,
                requires_grad=False,
                device=weight.device,
                module=module,
            )
            # Logical 3D shape for PEFT LoRA's ParamWrapper.get_param.
            if getattr(new_value, "quant_state", None) is not None:
                new_value._original_shape = new_value.quant_state.shape
                # Orientation is baked in at quantize time (converters run before the quant op, so saves are model
                # layout); a same-rank mismatch is unsupported and cannot be transposed, so fail loudly.
                try:
                    expected = tuple(model.get_parameter(full_layer_name).shape)
                except Exception:
                    expected = None
                qshape = tuple(new_value.quant_state.shape)
                if (
                    expected is not None
                    and len(expected) == len(qshape)
                    and expected != qshape
                ):
                    raise ValueError(
                        f"Unsloth: prequantized expert `{full_layer_name}` was "
                        f"quantized with shape {qshape} but the model expects "
                        f"{expected}. Requantize the checkpoint from weights in "
                        f"the model layout."
                    )
            module._is_hf_initialized = True
            return {target_patterns[0]: new_value}

    twins = []
    for conv in model_conversions:
        if not isinstance(conv, WeightConverter):
            continue
        # Single-target only: a twin returns target_patterns[0] alone, so a many-to-many mapping would leave its remaining targets unloaded.
        if len(conv.target_patterns) != 1:
            continue
        target = conv.target_patterns[0]
        if not target.endswith(("gate_up_proj", "down_proj")):
            continue
        if all(s.endswith(".weight") for s in conv.source_patterns):
            base_sources = list(conv.source_patterns)
            anchored_sources = [s + "$" for s in base_sources]
            aux_sources = [b + suf for b in base_sources for suf in _AUX_SUFFIXES]
            twins.append(
                WeightConverter(
                    source_patterns=aux_sources + anchored_sources,
                    target_patterns=target,
                    operations=[
                        _PerExpertStackDeserialize(
                            base_sources, anchored_sources, deepcopy(conv.operations), hf_quantizer,
                        )
                    ],
                )
            )
        elif (
            len(conv.source_patterns) == 1
            and conv.source_patterns[0].endswith(("gate_up_proj", "down_proj"))
        ):
            # Fused passthrough converter (e.g. qwen3_vl_moe's Transpose): the model converter precedes appended
            # quantizer conversions and matching stops at the first hit, so without this twin packed uint8 reaches the
            # model's ops.
            base = conv.source_patterns[0]
            anchored = base + "$"
            aux_sources = [base + suf for suf in _AUX_SUFFIXES]
            twins.append(
                WeightConverter(
                    source_patterns=aux_sources + [anchored],
                    target_patterns=target,
                    operations=[
                        _FusedExpertDeserialize(base, anchored, deepcopy(conv.operations), hf_quantizer)
                    ],
                )
            )
    return twins


# Unsloth Llama-4 bnb-4bit uploads store fused experts as split gate/up/down; `(?:^|\.)` excludes `shared_experts.`.
_FUSED_EXPERT_KEY_RE = re.compile(r"(?:^|\.)experts\.(?:gate_up_proj|gate_proj|up_proj|down_proj)(?:\.|$)")
_PER_EXPERT_KEY_RE = re.compile(r"(?:^|\.)experts\.\d+\.")


def _checkpoint_expert_layout(checkpoint_files) -> Optional[str]:
    if not checkpoint_files:
        return None
    if isinstance(checkpoint_files, (str, os.PathLike)):
        checkpoint_files = [checkpoint_files]
    try:
        from safetensors import safe_open
    except Exception:
        return None
    for path in checkpoint_files:
        if not str(path).endswith(".safetensors"):
            continue
        try:
            with safe_open(str(path), framework = "pt") as f:
                keys = list(f.keys())
        except Exception:
            continue
        for key in keys:
            if _PER_EXPERT_KEY_RE.search(key):
                return "per_expert"
            if _FUSED_EXPERT_KEY_RE.search(key):
                return "fused"
    return None


# Keep a class fused only when a MoE forward that reads the fused stack ships here.
_FUSED_FORWARD_PATCHES = {"Llama4TextExperts": "unsloth_zoo.temporary_patches.llama4_moe"}


def _fused_forward_available(name) -> bool:
    module = _FUSED_FORWARD_PATCHES.get(name)
    if module is None:
        return True
    try:
        import importlib.util
        return importlib.util.find_spec(module) is not None
    except Exception:
        return False


def _swappable_fused_expert_classes(model, swap_table) -> set:
    names = set()
    for module in model.modules():
        name = type(module).__name__
        if name in swap_table and _is_expert_module(module) and _fused_forward_available(name):
            names.add(name)
    return names


def _model_keeps_swappable_fused_experts(model) -> bool:
    try:
        import transformers.quantizers.base as quantizers_base
    except Exception:
        return False
    swap_table = getattr(quantizers_base, "MODULES_TO_PATCH_FOR_QUANTIZATION", None)
    if not isinstance(swap_table, dict) or not swap_table:
        return False
    return bool(_swappable_fused_expert_classes(model, swap_table))


def _convert_without(quantizer_cls, quantizers_base, kept):
    """Stock `_convert_model_for_quantization` over a table copy minus `kept`, else None."""
    method = getattr(quantizer_cls, "_convert_model_for_quantization", None)
    fn = getattr(method, "__func__", method)
    table_name = "MODULES_TO_PATCH_FOR_QUANTIZATION"
    if (
        not isinstance(fn, types.FunctionType)
        or table_name not in fn.__code__.co_names
        or fn.__globals__.get(table_name) is not getattr(quantizers_base, table_name, None)
    ):
        return None
    table = {k: v for k, v in fn.__globals__[table_name].items() if k not in kept}
    rebuilt = types.FunctionType(
        fn.__code__, {**fn.__globals__, table_name: table},
        fn.__name__, fn.__defaults__, fn.__closure__,
    )
    rebuilt.__kwdefaults__ = fn.__kwdefaults__
    return rebuilt
pass


def patch_bnb4bit_keep_fused_experts():
    try:
        from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
        import transformers.quantizers.base as quantizers_base
    except Exception as e:
        return raise_error("transformers.quantizers.base.MODULES_TO_PATCH_FOR_QUANTIZATION", e)

    swap_table = getattr(quantizers_base, "MODULES_TO_PATCH_FOR_QUANTIZATION", None)
    if not isinstance(swap_table, dict):
        return
    original_preprocess_model = getattr(Bnb4BitHfQuantizer, "preprocess_model", None)
    if original_preprocess_model is None:
        return
    if getattr(original_preprocess_model, "_unsloth_keep_fused_patched", False):
        return

    def patched_preprocess_model(self, model, dtype = None, **kwargs):
        kept = ()
        if getattr(self, "pre_quantized", False):
            names = _swappable_fused_expert_classes(model, swap_table)
            if names and _checkpoint_expert_layout(kwargs.get("checkpoint_files")) == "fused":
                kept = tuple(sorted(name for name in names if name in swap_table))
        convert = _convert_without(type(self), quantizers_base, kept) if kept else None
        if convert is None:
            return original_preprocess_model(self, model, dtype, **kwargs)
        logger.info(
            f"Unsloth: the checkpoint stores {', '.join(kept)} experts fused; "
            "keeping the fused module instead of transformers' per-expert swap."
        )
        # Never mutate the global swap table: concurrent loads must keep transformers' swap.
        had_own = "_convert_model_for_quantization" in vars(self)
        previous = vars(self).get("_convert_model_for_quantization")
        self._convert_model_for_quantization = types.MethodType(convert, self)
        try:
            return original_preprocess_model(self, model, dtype, **kwargs)
        finally:
            if had_own:
                self._convert_model_for_quantization = previous
            else:
                del self._convert_model_for_quantization

    patched_preprocess_model._unsloth_keep_fused_patched = True
    patch_function(Bnb4BitHfQuantizer, "preprocess_model", patched_preprocess_model, match_level = "relaxed")
pass


def _bnb4bit_split_fused_expert_conversions(hf_quantizer = None):
    """Block-aligned `inter` splices packed bytes + absmax (bit-exact); else dequantize, concatenate, requantize."""
    from transformers.core_model_loading import WeightConverter, ConversionOps
    from transformers.quantizers.quantizers_utils import get_module_from_name
    from bitsandbytes.functional import QuantState

    def _quant_state(input_dict, base, device):
        qd = {
            "weight" + suf: input_dict[base + suf]
            for suf in _AUX_SUFFIXES
            if (base + suf) in input_dict
        }
        return QuantState.from_dict(qs_dict = qd, device = device)

    def _packed_param(data, quant_state, logical_shape, module, compress_statistics):
        new_param = torch.Tensor._make_subclass(Params4bit, data)
        new_param.requires_grad = False
        new_param.quant_state = quant_state
        new_param.blocksize = quant_state.blocksize
        new_param.compress_statistics = compress_statistics
        new_param.quant_type = quant_state.quant_type
        new_param.quant_storage = data.dtype
        new_param.bnb_quantized = True
        new_param._original_shape = torch.Size(logical_shape)
        new_param.module = module
        return new_param

    class _SplitFusedExpertDeserialize(ConversionOps):
        def __init__(self, bases, anchored, hf_quantizer = None):
            # Else transformers >= 5.21 (`HfQuantizer.get_new_dtype`) casts the fp32 quant_map / nested_absmax to the model dtype.
            self.hf_quantizer = hf_quantizer
            self.bases = bases
            self.anchored = anchored

        def convert(self, input_dict, model = None, full_layer_name = None,
                    target_patterns = None, **kwargs):
            input_dict = {
                k: (v[0] if isinstance(v, list) else v) for k, v in input_dict.items()
            }
            missing = [a for a in self.anchored if a not in input_dict]
            if missing:
                raise ValueError(f"Unsloth: {full_layer_name} is missing checkpoint tensors {missing}")
            module, pname = get_module_from_name(model, full_layer_name)
            slot = getattr(module, pname)
            expected = tuple(getattr(slot, "_original_shape", None) or slot.shape)
            if len(expected) != 3:
                raise ValueError(f"Unsloth: {full_layer_name} is {expected}, expected a 3-D expert stack")
            num_experts, rows_per_expert, width = expected
            part_width = width // len(self.bases)
            part_shape = (num_experts, rows_per_expert, part_width)
            quantized = any((self.bases[0] + suf) in input_dict for suf in _AUX_SUFFIXES)
            device = input_dict[self.anchored[0]].device
            module._is_hf_initialized = True

            if not quantized:
                parts = [input_dict[a] for a in self.anchored]
                if any(p.numel() != _prod(part_shape) for p in parts):
                    raise ValueError(
                        f"Unsloth: {full_layer_name} expects parts of {part_shape}, "
                        f"got {[tuple(p.shape) for p in parts]}"
                    )
                fused = torch.cat([p.reshape(part_shape) for p in parts], dim = -1)
                if slot.is_floating_point() and fused.is_floating_point():
                    fused = fused.to(slot.dtype)  # loader cast skipped, see _cast_dense_experts_to_param_dtype
                return {target_patterns[0]: fused}

            states = [_quant_state(input_dict, b, device) for b in self.bases]
            for base, qs in zip(self.bases, states):
                qshape = tuple(qs.shape)
                if _prod(qshape) != _prod(part_shape) or qshape[-1] != part_width:
                    raise ValueError(
                        f"Unsloth: `{base}` for {full_layer_name} was quantized as {qshape}; "
                        f"a fused stack of {expected} needs {len(self.bases)} part(s) of "
                        f"{part_shape} flattened to (-1, {part_width})."
                    )
            first = states[0]
            if any(
                qs.blocksize != first.blocksize or qs.quant_type != first.quant_type
                or qs.dtype != first.dtype or not torch.equal(qs.code, first.code)
                for qs in states[1:]
            ):
                raise ValueError(f"Unsloth: the parts of {full_layer_name} were quantized differently")
            datas = [input_dict[a] for a in self.anchored]

            # Float slot = non-Unsloth forward; packed bytes would break it.
            if not isinstance(slot, Params4bit):
                parts = [
                    bnb.functional.dequantize_4bit(d, qs).reshape(part_shape)
                    for d, qs in zip(datas, states)
                ]
                return {target_patterns[0]: torch.cat(parts, dim = -1).to(slot.dtype)}

            if len(self.bases) == 1:
                qs = states[0]
                qs.shape = torch.Size(expected)
                return {target_patterns[0]: _packed_param(
                    datas[0], qs, expected, module, getattr(qs, "nested", False),
                )}

            per_element = 2 * datas[0].element_size()
            rows = num_experts * rows_per_expert
            if part_width % first.blocksize == 0 and part_width % per_element == 0:
                data = torch.cat([d.reshape(rows, -1) for d in datas], dim = 1).reshape(-1, 1)
                absmax = torch.cat(
                    [_quantstate_absmax_fp32(qs).reshape(rows, -1) for qs in states], dim = 1,
                ).reshape(-1)
                quant_state = QuantState(
                    absmax = absmax,
                    shape = torch.Size(expected),
                    code = first.code,
                    blocksize = first.blocksize,
                    quant_type = first.quant_type,
                    dtype = first.dtype,
                )
                return {target_patterns[0]: _packed_param(data, quant_state, expected, module, False)}

            full = torch.cat([
                bnb.functional.dequantize_4bit(d, qs).reshape(part_shape)
                for d, qs in zip(datas, states)
            ], dim = -1).contiguous()
            packed = _make_expert_params4bit(
                full, requires_grad = False, blocksize = first.blocksize,
                quant_type = first.quant_type, quant_storage = datas[0].dtype,
                compress_statistics = False, module = module,
            )
            packed._original_shape = torch.Size(expected)
            return {target_patterns[0]: packed}

    converters = []
    for target, parts in (("gate_up_proj", ("gate_proj", "up_proj")), ("down_proj", ("down_proj",))):
        # `(?<![^.])` excludes `shared_experts.`; zero width keeps the dot on rename.
        bases = [f"(?<![^.])experts.{p}.weight" for p in parts]
        anchored = [b + "$" for b in bases]
        aux = [b + suf for b in bases for suf in _AUX_SUFFIXES]
        converters.append(WeightConverter(
            source_patterns = aux + anchored,
            target_patterns = f"experts.{target}",
            operations = [_SplitFusedExpertDeserialize(bases, anchored, hf_quantizer)],
        ))
    return converters


def patch_bnb4bit_model_conversion_mapping():
    """Prepend per-expert quantized-MoE converters to the model conversion mapping."""
    try:
        import transformers.conversion_mapping as conversion_mapping
        import transformers.modeling_utils as modeling_utils
        from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
    except Exception as e:
        return raise_error("transformers.conversion_mapping", e)

    original = conversion_mapping.get_model_conversion_mapping
    if getattr(original, "_unsloth_moe_patched", False):
        return

    def patched_get_model_conversion_mapping(model, key_mapping=None, hf_quantizer=None, add_legacy=True):
        conversions = original(model, key_mapping, hf_quantizer, add_legacy)
        if isinstance(hf_quantizer, Bnb4BitHfQuantizer) and hf_quantizer.pre_quantized:
            try:
                twins = _bnb4bit_per_expert_conversions(conversions, hf_quantizer)
                if twins:
                    conversions = twins + conversions
            except Exception as e:
                if UNSLOTH_ENABLE_LOGGING:
                    logger.info(f"Unsloth: per-expert bnb4bit converters unavailable: {e}")
            # Unguarded: a failure must surface, not fall back to initialising packed stacks.
            if _model_keeps_swappable_fused_experts(model):
                conversions = _bnb4bit_split_fused_expert_conversions(hf_quantizer) + conversions
        return conversions

    patched_get_model_conversion_mapping._unsloth_moe_patched = True
    # Publish the link to what we wrapped, so a later reader can walk past this wrapper. Without
    # it this closure is an opaque lid: `conversion_mapping_rescope.py` installs underneath us on
    # the same function, and its "am I already installed" probe and the one in `bitsandbytes.py`
    # both walk the chain, find no link here, and conclude the repair is absent. Measured on
    # transformers 5.5.4 before this line existed: pass 1 left the repair invisible, so the
    # Linear4bit error still blamed the transformers version for a load the repair had fixed,
    # and pass 2 stacked a second rescope wrapper on top.
    setattr(patched_get_model_conversion_mapping, WRAPPER_INNER_ATTR, original)
    conversion_mapping.get_model_conversion_mapping = patched_get_model_conversion_mapping
    if getattr(modeling_utils, "get_model_conversion_mapping", None) is original:
        modeling_utils.get_model_conversion_mapping = patched_get_model_conversion_mapping
pass


# Dtype the loader planned for the param, recorded by the patched `get_new_dtype` before it returns None.
_PLAIN_DTYPE_ATTR = "_unsloth_unquantized_dtype"


def _cast_unquantized_passthrough(op, input_dict):
    dtype = getattr(op, _PLAIN_DTYPE_ATTR, None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        return input_dict

    def cast(value):
        if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != dtype:
            return value.to(dtype)
        return value

    return {
        key: [cast(v) for v in value] if isinstance(value, list) else cast(value)
        for key, value in input_dict.items()
    }


def _patch_prequantized_plain_weight_dtype(quantizer_cls, deserialize_cls):
    original_get_new_dtype = getattr(quantizer_cls, "get_new_dtype", None)
    if original_get_new_dtype is None:
        return  # transformers < 5.21 casts plain weights itself
    if not getattr(original_get_new_dtype, "_unsloth_plain_dtype_patched", False):

        def patched_get_new_dtype(self, converter, param, dtype, *args, **kwargs):
            new_dtype = original_get_new_dtype(self, converter, param, dtype, *args, **kwargs)
            if new_dtype is None and isinstance(dtype, torch.dtype) and dtype.is_floating_point:
                for op in getattr(converter, "operations", None) or ():
                    if isinstance(op, deserialize_cls):
                        setattr(op, _PLAIN_DTYPE_ATTR, dtype)
            return new_dtype

        patched_get_new_dtype._unsloth_plain_dtype_patched = True
        patch_function(quantizer_cls, "get_new_dtype", patched_get_new_dtype, match_level = "relaxed")

    original_convert = deserialize_cls.convert
    if getattr(original_convert, "_unsloth_plain_dtype_patched", False):
        return

    def patched_convert(self, input_dict, model = None, full_layer_name = None, **kwargs):
        lone = len(input_dict) == 1
        out = original_convert(self, input_dict, model = model, full_layer_name = full_layer_name, **kwargs)
        return _cast_unquantized_passthrough(self, out) if lone else out

    patched_convert._unsloth_plain_dtype_patched = True
    patch_function(deserialize_cls, "convert", patched_convert, match_level = "relaxed")


def patch_bnb4bit_prequantized_plain_weight_dtype():
    """get_new_dtype cannot tell the plain weight from its quant stats, so its None is kept and the lone passthrough casts."""
    try:
        from transformers.integrations.bitsandbytes import Bnb4bitDeserialize
        from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
    except Exception as e:
        return raise_error("transformers.integrations.bitsandbytes.Bnb4bitDeserialize", e)
    _patch_prequantized_plain_weight_dtype(Bnb4BitHfQuantizer, Bnb4bitDeserialize)
pass


def patch_bnb8bit_prequantized_plain_weight_dtype():
    try:
        from transformers.integrations.bitsandbytes import Bnb8bitDeserialize
        from transformers.quantizers.quantizer_bnb_8bit import Bnb8BitHfQuantizer
    except Exception as e:
        return raise_error("transformers.integrations.bitsandbytes.Bnb8bitDeserialize", e)
    _patch_prequantized_plain_weight_dtype(Bnb8BitHfQuantizer, Bnb8bitDeserialize)
pass


def patch_bnb4bit_dequantize_plain_params():
    """Dequantize prequantized Params4bit left on plain nn.Parameter slots.

    Old checkpoints quantize small non-Linear weights too (e.g. the MoE
    router), which under v5 live on bare nn.Parameter slots, so a packed
    Params4bit lands where a float weight is expected. After loading,
    dequantize any such param on a non-Linear4bit, non-experts module.
    """
    try:
        from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer
    except Exception as e:
        return raise_error("transformers.quantizers.quantizer_bnb_4bit.Bnb4BitHfQuantizer", e)

    original_after_load = getattr(Bnb4BitHfQuantizer, "_process_model_after_weight_loading", None)
    if original_after_load is None:
        return
    if getattr(original_after_load, "_unsloth_plain_dequant_patched", False):
        return

    def patched_after_load(self, model, **kwargs):
        result = original_after_load(self, model, **kwargs)
        target = result if result is not None else model
        try:
            _dequantize_plain_param_slots(target)
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.info(f"Unsloth: plain-param dequantize pass failed: {e}")
        return result

    patched_after_load._unsloth_plain_dequant_patched = True
    patch_function(
        Bnb4BitHfQuantizer, "_process_model_after_weight_loading", patched_after_load,
        match_level="relaxed",
    )
pass


def _is_bnb_module(module: nn.Module) -> bool:
    """Any bitsandbytes module (Linear4bit, Embedding4bit, ...) or subclass:
    their forwards consume quant_state, so their weights must stay quantized."""
    return any(
        getattr(klass, "__module__", "").startswith("bitsandbytes")
        for klass in type(module).__mro__
    )


def _dequantize_plain_param_slots(model: nn.Module):
    if not HAS_BNB:
        return
    for module_name, module in model.named_modules():
        if _is_bnb_module(module) or _is_expert_module(module):
            continue
        for name, param in list(module.named_parameters(recurse=False)):
            if not isinstance(param, Params4bit):
                continue
            quant_state = getattr(param, "quant_state", None)
            if quant_state is None:
                continue
            dequant = bnb.functional.dequantize_4bit(param.data, quant_state)
            setattr(module, name, nn.Parameter(dequant, requires_grad=param.requires_grad))
            if UNSLOTH_ENABLE_LOGGING:
                logger.info(
                    f"Unsloth: dequantized non-Linear 4-bit param {module_name}.{name} "
                    f"to {tuple(dequant.shape)} {dequant.dtype}"
                )
pass


def _register_transformers_v5_moe_bnb4bit_patches():
    if not is_transformers_v5_moe_quantization_available():
        return
    TEMPORARY_PATCHES.append(patch_bnb4bit_quantize_convert)
    TEMPORARY_PATCHES.append(patch_bnb4bit_quantizer_param_needs_quantization)
    TEMPORARY_PATCHES.append(patch_bnb4bit_quantizer_process_model)
    TEMPORARY_PATCHES.append(patch_bnb4bit_quantizer_weight_conversions)
    TEMPORARY_PATCHES.append(patch_bnb4bit_model_conversion_mapping)
    TEMPORARY_PATCHES.append(patch_bnb4bit_keep_fused_experts)
    TEMPORARY_PATCHES.append(patch_bnb4bit_dequantize_plain_params)
    TEMPORARY_PATCHES.append(patch_bnb4bit_prequantized_plain_weight_dtype)
    TEMPORARY_PATCHES.append(patch_bnb8bit_prequantized_plain_weight_dtype)
    TEMPORARY_PATCHES.append(patch_transformers_weight_converter_kwargs)
    TEMPORARY_PATCHES.append(patch_peft_param_wrapper_4bit_expert_shape)
    TEMPORARY_PATCHES.append(patch_peft_param_wrapper_merge_4bit)
pass
_register_transformers_v5_moe_bnb4bit_patches()
