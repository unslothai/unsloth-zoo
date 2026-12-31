# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import re
from typing import Union, List, Optional, Tuple
import copy
import functools
import inspect
import torch
import torch.nn as nn
import os
import math
import threading
import weakref
from importlib.metadata import version as importlib_version
from unsloth_zoo.utils import Version, device_guard as _device_guard
from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING, logger
from .utils import patch_function, raise_error
from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam, is_mxfp4_expert_param, mxfp4_dequantize, mxfp4_kernel_available
from unsloth_zoo.packed_experts import is_packed_expert_param, packed_param_dtype
from unsloth_zoo import mxfp4_dequant as _mxfp4_dequant

transformers_version = Version(importlib_version("transformers"))

_LOAD_OFFLOADS = [False]


def _native_mxfp4_kernels_unsupported() -> bool:
    """True on NVIDIA GPUs below sm_80, where the hub matmul_ogs kernels fail to compile."""
    try:
        if torch.version.hip is not None or not torch.cuda.is_available():
            return False
        return tuple(torch.cuda.get_device_capability()) < (8, 0)
    except Exception:
        return False


def _native_mxfp4_experts_lack_backward() -> bool:
    """transformers' Mxfp4GptOssExperts has no backward; Unsloth's replacement (needs triton_kernels) has one."""
    try:
        import transformers.integrations.mxfp4 as mxfp4_integration
        experts = getattr(mxfp4_integration, "Mxfp4GptOssExperts", None)
    except Exception:
        return False
    return experts is not None and not str(getattr(experts, "__module__", "")).startswith("unsloth_zoo")


def _training_without_packed_experts() -> bool:
    # Packed LoRA already loads with dequantize = True; these flows would train through the native experts.
    return (
        os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1"
        or os.environ.get("UNSLOTH_MXFP4_KEEP_PACKED", "") == "0"
    )


def _dequantize_unusable_native_mxfp4(quantizer):
    # transformers' fallback misses native kernels on sm_75 to sm_79 and training without a backward.
    config = getattr(quantizer, "quantization_config", None)
    if config is None or getattr(config, "dequantize", True) or not getattr(quantizer, "pre_quantized", False):
        return
    try:
        if torch.version.hip is not None or not torch.cuda.is_available():
            return
    except Exception:
        return
    if _native_mxfp4_kernels_unsupported():
        reason = "native MXFP4 kernels need sm_80 or newer"
    elif _training_without_packed_experts() and _native_mxfp4_experts_lack_backward():
        reason = "native MXFP4 experts have no backward for training"
    else:
        return
    config.dequantize = True
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: {reason}, so MXFP4 weights will be dequantized.")


def patch_mxfp4_offload_guard():
    try:
        import transformers.modeling_utils as modeling_utils
    except Exception:
        return
    original = getattr(modeling_utils, "_get_device_map", None)
    if original is not None and not getattr(original, "_unsloth_mxfp4_patched", False):

        @functools.wraps(original)
        def _get_device_map(*args, **kwargs):
            device_map = original(*args, **kwargs)
            values = device_map.values() if isinstance(device_map, dict) else ()
            _LOAD_OFFLOADS[0] = any(str(value) in ("cpu", "disk") for value in values)
            return device_map

        _get_device_map._unsloth_mxfp4_patched = True
        modeling_utils._get_device_map = _get_device_map

    # _get_device_map only runs given a device map, so clear the flag where every MXFP4 load passes first.
    try:
        from transformers.quantizers.quantizer_mxfp4 import Mxfp4HfQuantizer
    except Exception:
        return
    validate = Mxfp4HfQuantizer.validate_environment
    if getattr(validate, "_unsloth_mxfp4_patched", False):
        return

    @functools.wraps(validate)
    def validate_environment(self, *args, **kwargs):
        _LOAD_OFFLOADS[0] = False
        _dequantize_unusable_native_mxfp4(self)
        return validate(self, *args, **kwargs)

    validate_environment._unsloth_mxfp4_patched = True
    Mxfp4HfQuantizer.validate_environment = validate_environment
pass
TEMPORARY_PATCHES.append(patch_mxfp4_offload_guard)


def keep_mxfp4_experts_packed() -> bool:
    """GPT-OSS experts stay MXFP4 (decoded per layer by grouped_mm); UNSLOTH_MXFP4_KEEP_PACKED=0 disables."""
    setting = os.environ.get("UNSLOTH_MXFP4_KEEP_PACKED", "")
    if setting == "0" or transformers_version < Version("5.0.0"):
        return False
    # Offload stores the uint8 blocks without their scales, so they could not be decoded again.
    if _LOAD_OFFLOADS[0]:
        return False
    name = os.environ.get("UNSLOTH_MODEL_NAME", "").lower().replace("-", "_")
    if "gpt_oss" not in name or "_load_in_4bit_" in name:
        return False
    if os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1":
        return False
    try:
        # Only grouped_mm reads experts through _get_base_weight; loop and Triton index the stack.
        from .moe_utils import select_moe_backend_for_interleaved_gate_up
        import transformers.models.gpt_oss.modeling_gpt_oss as modeling_gpt_oss
        if not getattr(modeling_gpt_oss.GptOssExperts, "_unsloth_lora_patched", False):
            return False
        if select_moe_backend_for_interleaved_gate_up() != "grouped_mm":
            return False
    except Exception:
        return False
    return True


def _dequantize_to_gpt_oss_layout(convert, blocks, scales):
    if blocks.is_cuda and blocks.dtype == torch.uint8 and blocks.dim() == 4:
        return mxfp4_dequantize(blocks, scales, transpose = True)
    return convert(blocks, scales).transpose(1, 2).contiguous()


class _Mxfp4ShapeProxy:
    def __init__(self, param):
        self._param = param
        self.shape = param._original_shape
        self.ndim = len(self.shape)

    @property
    def dtype(self):
        return packed_param_dtype(self._param)

    def __getattr__(self, name):
        return getattr(self._param, name)


def patch_peft_param_wrapper_mxfp4():
    """Merge installs a bf16 parameter (a merged weight is not MXFP4); unmerge restores the packed stack."""
    try:
        from peft.tuners.lora.layer import ParamWrapper, check_adapters_to_merge
    except Exception:
        return
    if getattr(ParamWrapper.get_param, "_unsloth_mxfp4_patched", False):
        return
    original_get_param = ParamWrapper.get_param
    original_merge = ParamWrapper.merge
    original_unmerge = ParamWrapper.unmerge

    # wraps(): the bnb 4-bit patches check the signature before layering on top.
    @functools.wraps(original_get_param)
    def get_param(self):
        param = original_get_param(self)
        if is_packed_expert_param(param):   # MXFP4, NVFP4, MXFP8 stacks expose their logical shape
            self.num_experts = param._original_shape[0]
            return _Mxfp4ShapeProxy(param)
        return param

    @functools.wraps(original_merge)
    def merge(self, safe_merge = False, adapter_names = None):
        base_layer = self.get_base_layer()
        param = getattr(base_layer, self.parameter_name, None)
        if not is_packed_expert_param(param):
            return original_merge(self, safe_merge = safe_merge, adapter_names = adapter_names)
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return
        merged = param.dequantize()
        applied = []
        for adapter in adapter_names:
            if adapter not in self.lora_A.keys():
                continue
            merged = merged + self.get_delta_weight(adapter).to(device = merged.device, dtype = merged.dtype)
            applied.append(adapter)
        if not applied:
            return
        if safe_merge and not torch.isfinite(merged).all():
            raise ValueError(f"NaNs detected in the merged weights. The adapters {applied} seem to be broken")
        self.__dict__.setdefault("_unsloth_mxfp4_packed", {})[self.parameter_name] = param
        setattr(base_layer, self.parameter_name, nn.Parameter(merged, requires_grad = False))
        self.merged_adapters.extend(applied)

    @functools.wraps(original_unmerge)
    def unmerge(self):
        packed = self.__dict__.get("_unsloth_mxfp4_packed", {}).pop(self.parameter_name, None)
        if packed is None:
            return original_unmerge(self)
        base_layer = self.get_base_layer()
        current = getattr(base_layer, self.parameter_name, None)
        if current is not None and current.device != packed.device:
            # The saved stack sits outside the module, so a model move since merge() left it behind.
            holder = nn.Module()
            holder.param = packed
            packed = holder.to(current.device).param
        setattr(base_layer, self.parameter_name, packed)
        self.merged_adapters.clear()

    get_param._unsloth_mxfp4_patched = True
    merge._unsloth_mxfp4_patched = True
    unmerge._unsloth_mxfp4_patched = True
    ParamWrapper.get_param = get_param
    ParamWrapper.merge = merge
    ParamWrapper.unmerge = unmerge
pass
TEMPORARY_PATCHES.append(patch_peft_param_wrapper_mxfp4)


def patch_mxfp4_quantizer_element_size():
    """caching_allocator_warmup counts experts as bf16; packed ones take 17 / 32 bytes per value."""
    try:
        from transformers.quantizers.quantizer_mxfp4 import Mxfp4HfQuantizer
    except Exception:
        return
    original = getattr(Mxfp4HfQuantizer, "param_element_size", None)
    if original is None or getattr(original, "_unsloth_mxfp4_patched", False):
        return

    @functools.wraps(original)
    def param_element_size(self, model, param_name, param):
        if (
            param_name.endswith((".gate_up_proj", ".down_proj"))
            and getattr(self, "pre_quantized", False)
            and getattr(getattr(self, "quantization_config", None), "dequantize", False)
            and keep_mxfp4_experts_packed()
        ):
            return 17 / 32
        return original(self, model, param_name, param)

    param_element_size._unsloth_mxfp4_patched = True
    Mxfp4HfQuantizer.param_element_size = param_element_size
pass
TEMPORARY_PATCHES.append(patch_mxfp4_quantizer_element_size)


class _PackedExpertQuantizer:
    def __init__(self, quantizer):
        self._quantizer = quantizer

    def param_needs_quantization(self, *args, **kwargs):
        return True

    def __getattr__(self, name):
        return getattr(self._quantizer, name)


def patch_mxfp4_packed_expert_shape_check():
    """transformers 5.23 shape-checks packed experts under dequantize=True; let matching logical shapes through."""
    try:
        import transformers.core_model_loading as core
    except Exception:
        return
    original = getattr(core, "set_param_for_module", None)
    if original is None or getattr(original, "_unsloth_mxfp4_patched", False):
        return

    @functools.wraps(original)
    def set_param_for_module(model, target_name, param_value, loading_info, hf_quantizer, *args, **kwargs):
        if hf_quantizer is not None and is_mxfp4_expert_param(param_value):
            module_path, _, param_name = target_name.rpartition(".")
            try:
                ref = getattr(model.get_submodule(module_path) if module_path else model, param_name, None)
            except AttributeError:
                ref = None
            if ref is not None and tuple(ref.shape) == tuple(param_value._original_shape):
                hf_quantizer = _PackedExpertQuantizer(hf_quantizer)
        return original(model, target_name, param_value, loading_info, hf_quantizer, *args, **kwargs)

    set_param_for_module._unsloth_mxfp4_patched = True
    core.set_param_for_module = set_param_for_module
pass
TEMPORARY_PATCHES.append(patch_mxfp4_packed_expert_shape_check)


def _dense_packed_linear(module):
    dense = nn.Linear(module.in_features, module.out_features, bias = False, device = "meta")
    dense.weight = nn.Parameter(module.dequantize_weight().cpu(), requires_grad = False)
    if module.bias is not None:
        dense.bias = module.bias
    return dense


def _dense_packed_module(module):
    from unsloth_zoo.mxfp4_stacked_experts import dense_expert_modules

    stacked = getattr(type(module), "_unsloth_mxfp4_stacked_experts", False)
    return dense_expert_modules(module) if stacked else _dense_packed_linear(module)


def _restore_modules(swaps):
    for parent, child, module, _ in reversed(swaps):
        setattr(parent, child, module)


def _swap_out_packed_modules(model):
    """Swap packed modules for the dense ones the checkpoint names, so the model's own code reloads the save."""
    found = []
    for name, module in list(model.named_modules()):
        stacked = getattr(type(module), "_unsloth_mxfp4_stacked_experts", False)
        if not stacked and not getattr(type(module), "_unsloth_mxfp4_packed_linear", False):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if stacked and hasattr(parent, "base_layer"):
            raise RuntimeError(
                "Unsloth: this model's MXFP4 experts still carry LoRA adapters. Call "
                "`merge_and_unload()` before a full `save_pretrained`, or save the adapter alone."
            )
        found.append((parent, child, module, name))
    swaps = []
    try:
        for parent, child, module, name in found:
            dense = _dense_packed_module(module)
            setattr(parent, child, dense)
            swaps.append((parent, child, module, name))
    except BaseException:
        _restore_modules(swaps)
        raise
    return swaps


# Set on a per-Linear packed module a PEFT merge made dense; the full save must describe it as dense.
_DENSIFIED_STATE = "_unsloth_mxfp4_packed_state"


def _densified_module_names(model):
    return [name for name, module in model.named_modules() if _DENSIFIED_STATE in module.__dict__]


def _same_tensor(a, b):
    if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
        return False
    return (a.device, a.data_ptr()) == (b.device, b.data_ptr()) or torch.equal(a, b.to(a.device))


def _dense_state_dict(state_dict, swaps):
    """`state_dict` with the 16-bit weights of its packed modules: its own, also when the model has others by now."""
    swapped = {name: (parent, child, module) for parent, child, module, name in swaps}
    given, out = {}, {}
    for key, value in state_dict.items():
        name, _, leaf = key.rpartition(".")
        if name in swapped:
            given.setdefault(name, {})[leaf] = value
        else:
            out[key] = value
    if not given:
        return state_dict
    for name, values in given.items():
        parent, child, module = swapped[name]
        dense, live = getattr(parent, child), module.state_dict()
        if not all(_same_tensor(value, live[leaf]) for leaf, value in values.items() if leaf in live):
            module = copy.deepcopy(module)
            module.load_state_dict(values, strict = False)
            dense = _dense_packed_module(module)
        out.update(dense.state_dict(prefix = name + "."))
    return out


def _quant_dict(quant):
    if isinstance(quant, dict):
        return quant
    try:
        return quant.to_dict()
    except Exception:
        return {}


def _is_mxfp4_compressed_config(quant) -> bool:
    quant = _quant_dict(quant)
    inner = quant.get("quantization_config")
    if isinstance(inner, dict) and "config_groups" in inner:
        quant = dict(inner, quant_method = quant.get("quant_method"))
    method = str(quant.get("quant_method", "")).lower().replace("_", "-")
    groups = [g for g in (quant.get("config_groups") or {}).values() if isinstance(g, dict)]
    top = quant.get("format")
    return method in ("compressed-tensors", "sparseml") and bool(groups) and all(
        (g.get("format") or top) == "mxfp4-pack-quantized" for g in groups
    )


def _config_for_dense_save(config, names):
    """Drop MXFP4 compressed-tensors configs, make bnb skip the dense modules; returns an undo."""
    restores = []
    seen, stack = set(), [config]
    while stack:
        cfg = stack.pop()
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        stack.extend(
            v for k, v in vars(cfg).items()
            if not k.startswith("_") and hasattr(v, "to_dict") and hasattr(v, "__dict__")
        )
        quant = cfg.__dict__.get("quantization_config", None)
        if quant is None:
            continue
        if _is_mxfp4_compressed_config(quant):
            del cfg.quantization_config
            restores.append(lambda cfg = cfg, quant = quant: setattr(cfg, "quantization_config", quant))
            continue
        method = str(getattr(_quant_dict(quant).get("quant_method", ""), "value", _quant_dict(quant).get("quant_method", "")))
        if "bitsandbytes" not in method.lower():
            continue
        get = quant.get if isinstance(quant, dict) else (lambda k, d = None: getattr(quant, k, d))
        skip = get("llm_int8_skip_modules", None)
        widened = list(skip or []) + [n for n in names if n not in (skip or [])]

        def assign(value, quant = quant):
            if isinstance(quant, dict):
                quant["llm_int8_skip_modules"] = value
            else:
                quant.llm_int8_skip_modules = value

        assign(widened)
        restores.append(lambda assign = assign, skip = skip: assign(skip))

    def restore():
        for undo in reversed(restores):
            undo()
    return restore


def _given_expert_weights(name, given, live, dense):
    """The 16-bit weights of `given`, the entry of a state dict handed to a save, for the packed stack `live`."""
    if is_packed_expert_param(given):
        same = (given.device, given.shape, given.data_ptr()) == (live.device, live.shape, live.data_ptr())
        return dense if same or given.dim() < 3 else given.dequantize().cpu()
    if given.is_floating_point():
        return given
    if given.shape == live.shape and torch.equal(given, live.data.to(given.device)):
        return dense
    raise ValueError(
        f"Unsloth: `{name}` in the given state dict holds packed values without what is needed to read them, and they "
        "are not those of the model, so they cannot be saved. Copy a state dict with "
        "`copy.deepcopy(model.state_dict())`."
    )


_SAVE_LOCKS, _SAVE_LOCKS_GUARD = weakref.WeakKeyDictionary(), threading.Lock()


def _one_save_of(model):
    """A save swaps the packed experts of its model for 16-bit ones until it ends, which a second one must not see."""
    with _SAVE_LOCKS_GUARD:
        return _SAVE_LOCKS.setdefault(model, threading.RLock())


def patch_save_pretrained_mxfp4():
    """Full saves write packed experts dequantized, then restore them; adapter-only saves never reach this."""
    try:
        from transformers import PreTrainedModel
    except Exception:
        return
    original = PreTrainedModel.save_pretrained
    if getattr(original, "_unsloth_mxfp4_patched", False):
        return

    @functools.wraps(original)
    def save_pretrained(self, *args, **kwargs):
        with _one_save_of(self):
            return _save_pretrained_alone(self, *args, **kwargs)

    def _save_pretrained_alone(self, *args, **kwargs):
        swaps = _swap_out_packed_modules(self)
        dense_names = [name for *_, name in swaps] + _densified_module_names(self)
        if not dense_names:
            return _save_pretrained_expert_params(self, *args, **kwargs)
        try:
            restore_config = _config_for_dense_save(self.config, dense_names)
            try:
                try:
                    bound = inspect.signature(original).bind(self, *args, **kwargs)
                except TypeError:
                    bound = None
                if bound is not None and bound.arguments.get("state_dict", None) is not None:
                    bound.arguments["state_dict"] = _dense_state_dict(bound.arguments["state_dict"], swaps)
                    args, kwargs = bound.args[1:], bound.kwargs
                return _save_pretrained_expert_params(self, *args, **kwargs)
            finally:
                restore_config()
        finally:
            _restore_modules(swaps)

    def _save_pretrained_expert_params(self, *args, **kwargs):
        packed = [
            (module, name, param)
            for module in self.modules()
            for name, param in list(module._parameters.items())
            if is_packed_expert_param(param)
        ]
        # Strip Mxfp4Dequantize even with nothing packed: reversing it raises, drops layers or renames experts.
        conversions = self.__dict__.get("_weight_conversions", None)
        if isinstance(conversions, (list, tuple)):
            self._weight_conversions = [
                conversion for conversion in conversions
                if not any(type(op).__name__ == "Mxfp4Dequantize" for op in getattr(conversion, "operations", ()) or ())
            ]
        if not packed:
            try:
                return original(self, *args, **kwargs)
            finally:
                if isinstance(conversions, (list, tuple)):
                    self._weight_conversions = conversions
        names = {id(param): name for name, param in self.named_parameters(remove_duplicate = False)
                 if is_packed_expert_param(param)}
        dense = {}
        try:
            for module, name, param in packed:
                weight = param.dequantize().cpu()
                dense[names.get(id(param))] = param, weight
                module._parameters[name] = nn.Parameter(weight, requires_grad = False)
            try:
                bound = inspect.signature(original).bind(self, *args, **kwargs)
            except TypeError:
                return original(self, *args, **kwargs)
            state_dict = bound.arguments.get("state_dict", None)
            if state_dict is not None:
                bound.arguments["state_dict"] = {
                    key: _given_expert_weights(key, value, *dense[key]) if key in dense else value
                    for key, value in state_dict.items()
                }
            return original(*bound.args, **bound.kwargs)
        finally:
            for module, name, param in packed:
                module._parameters[name] = param
            if isinstance(conversions, (list, tuple)):
                self._weight_conversions = conversions

    save_pretrained._unsloth_mxfp4_patched = True
    PreTrainedModel.save_pretrained = save_pretrained
pass
TEMPORARY_PATCHES.append(patch_save_pretrained_mxfp4)


def patch_convert_moe_packed_tensors():
    try:
        import transformers.integrations.mxfp4
        from transformers.integrations.mxfp4 import FP4_VALUES
    except Exception as e:
        return raise_error("transformers.integrations.mxfp4", e)

    def convert_moe_packed_tensors(
        blocks,
        scales,
        *,
        dtype: torch.dtype = torch.bfloat16,
        rows_per_chunk: int = 32768 * 1024,
    ) -> torch.Tensor:
        if not blocks.is_cuda and torch.cuda.is_available():
            blocks = blocks.cuda()
            scales = scales.cuda()
        # mxfp4_dequantize needs 16-byte (32-value) blocks; any other block size takes the loop below.
        if blocks.is_cuda and blocks.dtype == torch.uint8 and blocks.shape[-1] == 16 and dtype in (torch.bfloat16, torch.float16):
            return mxfp4_dequantize(blocks, scales, dtype = dtype)
        assert blocks.shape[:-1] == scales.shape, f"{blocks.shape=} does not match {scales.shape=}"
        if not _mxfp4_dequant._LDEXP_EXACT and blocks.dtype == torch.uint8:
            # torch < 2.12 ldexp forms 2^e in the output dtype (fp16 inf, 0 * inf = NaN); decode via fp32.
            with _device_guard(blocks):
                return _mxfp4_dequant.mxfp4_dequantize_torch(
                    blocks, scales, dtype = dtype, max_rows = max(1, rows_per_chunk // blocks.shape[-2]),
                )

        scales = scales.to(torch.int32) - 127

        lut = torch.tensor(FP4_VALUES, dtype=dtype, device=blocks.device)

        *prefix_shape, G, B = blocks.shape
        rows_total = math.prod(prefix_shape) * G

        blocks = blocks.reshape(rows_total, B)
        scales = scales.reshape(rows_total, 1)

        out = torch.empty(rows_total, B * 2, dtype=dtype, device=blocks.device)

        with _device_guard(blocks):
            for r0 in range(0, rows_total, rows_per_chunk):
                r1 = min(r0 + rows_per_chunk, rows_total)

                blk = blocks[r0:r1]
                exp = scales[r0:r1]

                idx_lo = (blk & 0x0F).to(torch.long)
                idx_hi = (blk >> 4).to(torch.long)

                sub = out[r0:r1]
                sub[:, 0::2] = lut[idx_lo]
                sub[:, 1::2] = lut[idx_hi]

                torch.ldexp(sub, exp, out=sub)
                del idx_lo, idx_hi, blk, exp, sub

        out = out.reshape(*prefix_shape, G, B * 2).view(*prefix_shape, G * B * 2)
        del blocks, scales, lut
        return out
    patch_function(transformers.integrations.mxfp4, "convert_moe_packed_tensors", convert_moe_packed_tensors)

    """
    Transformers 4.55.4 did dequantized.transpose(1, 2).contiguous().to(target_device)
    but new versions > 4.56.0 removed the transpose(1, 2) and moved it into patch_convert_moe_packed_tensors
    """
    # convert_moe_packed_tensors returns un-transposed [E, D, G*B*2]; the load hook must restore [E, G*B*2, D].
    _convertops = getattr(transformers.integrations.mxfp4, "dequantize_convertops", None)
    if _convertops is not None:
        # All arms call the local un-transposed converter, so layout is right even if patch_function was refused.
        try:
            _convertops_params = tuple(inspect.signature(_convertops).parameters)
        except (TypeError, ValueError):
            _convertops_params = ()

        if _convertops_params == ("blocks", "scales", "target_device"):
            # transformers 5.0.0 signature; can_safely_patch refuses a different parameter count.
            def dequantize_convertops(blocks, scales, target_device):
                if blocks.dtype == torch.uint8 and blocks.dim() == 4 and keep_mxfp4_experts_packed():
                    return Mxfp4ExpertParam(blocks.to(target_device), mxfp4_scales = scales.to(target_device))
                dequantized = _dequantize_to_gpt_oss_layout(convert_moe_packed_tensors, blocks, scales)
                if target_device == "cpu" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return torch.nn.Parameter(dequantized.to(target_device))
        elif _convertops_params == ("blocks", "scales", "dtype"):
            # 5.23.0 and newer pass the dtype of the parameter the experts load into.
            def dequantize_convertops(blocks, scales, dtype):
                if blocks.dtype == torch.uint8 and blocks.dim() == 4 and keep_mxfp4_experts_packed():
                    return Mxfp4ExpertParam(blocks, mxfp4_scales = scales)
                convert = functools.partial(convert_moe_packed_tensors, dtype = dtype)
                dequantized = _dequantize_to_gpt_oss_layout(convert, blocks, scales)
                return torch.nn.Parameter(dequantized if dtype is None else dequantized.to(dtype))
        else:
            # 5.1.0 to 5.22: upstream leaves placement to its caller.
            def dequantize_convertops(blocks, scales):
                if blocks.dtype == torch.uint8 and blocks.dim() == 4 and keep_mxfp4_experts_packed():
                    return Mxfp4ExpertParam(blocks, mxfp4_scales = scales)
                return torch.nn.Parameter(_dequantize_to_gpt_oss_layout(convert_moe_packed_tensors, blocks, scales))
        patch_function(transformers.integrations.mxfp4, "dequantize_convertops", dequantize_convertops)

    if transformers_version < Version("5.0.0"):
        # On 5.16.0+ shard_and_distribute_module imports fine but raises when called, so import it only on 4.x.
        try:
            import transformers.integrations.mxfp4
            from transformers.integrations.tensor_parallel import shard_and_distribute_module
        except Exception as e:
            return raise_error("transformers.integrations.mxfp4.dequantize", e)

        def dequantize(module, param_name, param_value, target_device, dq_param_name, **kwargs):
            model = kwargs.get("model", None)
            empty_param = kwargs.get("empty_param", None)
            casting_dtype = kwargs.get("casting_dtype", None)
            to_contiguous = kwargs.get("to_contiguous", None)
            rank = kwargs.get("rank", None)
            device_mesh = kwargs.get("device_mesh", None)

            for proj in ["gate_up_proj", "down_proj"]:
                if proj in param_name:
                    if device_mesh is not None:
                        # No set_param: that kwarg was removed in 4.57.0, so passing it raises a TypeError.
                        param_value = shard_and_distribute_module(
                            model,
                            param_value,
                            empty_param,
                            dq_param_name,
                            casting_dtype,
                            to_contiguous,
                            rank,
                            device_mesh,
                        )
                    blocks_attr = f"{proj}_blocks"
                    scales_attr = f"{proj}_scales"
                    setattr(module, param_name.rsplit(".", 1)[1], param_value)
                    if hasattr(module, blocks_attr) and hasattr(module, scales_attr):
                        dequantized = convert_moe_packed_tensors(getattr(module, blocks_attr), getattr(module, scales_attr))
                        # [HERE] we must do transpose(1, 2)
                        dequantized = dequantized.transpose(1, 2).contiguous().to(target_device)
                        if target_device == "cpu" and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        setattr(module, proj, torch.nn.Parameter(dequantized))
                        delattr(module, blocks_attr)
                        delattr(module, scales_attr)
        patch_function(transformers.integrations.mxfp4, "dequantize", dequantize)

    """
    Add a new CPU-optimized version of convert_moe_packed_tensors with smaller default chunk size.
    """
    try:
        import transformers.integrations.mxfp4
        from transformers.integrations.mxfp4 import FP4_VALUES
    except Exception as e:
        return raise_error("transformers.integrations.mxfp4_CPU", e)

    def convert_moe_packed_tensors_cpu(
        blocks,
        scales,
        *,
        dtype: torch.dtype = torch.bfloat16,
        rows_per_chunk: int = 1024 * 1024,  # CPU-optimized default (~2.6GB temp memory)
    ) -> torch.Tensor:
        if blocks.is_cuda:
            blocks = blocks.cpu()
        if scales.is_cuda:
            scales = scales.cpu()

        scales = scales.to(torch.int32) - 127

        assert blocks.shape[:-1] == scales.shape, f"{blocks.shape[:-1]=} does not match {scales.shape=}"

        lut = torch.tensor(FP4_VALUES, dtype=dtype, device='cpu')

        *prefix_shape, G, B = blocks.shape
        rows_total = math.prod(prefix_shape) * G

        blocks = blocks.reshape(rows_total, B)
        scales = scales.reshape(rows_total, 1)

        out = torch.empty(rows_total, B * 2, dtype=dtype, device='cpu')

        for r0 in range(0, rows_total, rows_per_chunk):
            r1 = min(r0 + rows_per_chunk, rows_total)

            blk = blocks[r0:r1]
            exp = scales[r0:r1]

            idx_lo = (blk & 0x0F).to(torch.long)
            idx_hi = (blk >> 4).to(torch.long)

            sub = out[r0:r1]
            sub[:, 0::2] = lut[idx_lo]
            sub[:, 1::2] = lut[idx_hi]

            torch.ldexp(sub, exp, out=sub)
            del idx_lo, idx_hi, blk, exp, sub

        out = out.reshape(*prefix_shape, G, B * 2).view(*prefix_shape, G * B * 2)
        del blocks, scales, lut
        return out

    if hasattr(transformers.integrations.mxfp4, 'convert_moe_packed_tensors'):
        transformers.integrations.mxfp4.convert_moe_packed_tensors_cpu = convert_moe_packed_tensors_cpu
        if UNSLOTH_ENABLE_LOGGING:
            logger.info("Unsloth: Successfully added convert_moe_packed_tensors_cpu function.")
    else:
        if UNSLOTH_ENABLE_LOGGING:
            logger.info("Unsloth: Failed to add convert_moe_packed_tensors_cpu - original function not found.")
pass
TEMPORARY_PATCHES.append(patch_convert_moe_packed_tensors)
