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
    "create_empty_model",
    "set_additional_modules",
    "finalize_huggingface_model",
    "patch_gemma4_vllm_lora_support",
    "patch_gemma4_vllm_k_eq_v_support",
    "extract_gdn_layers",
    "extract_nemotron_h_mixer",
    "extract_moe_layers",
    "vllm_moe_expert_weights",
    "vllm_moe_expert_descriptor",
    "fp8_moe_checkpoint_scheme",
    "verify_vllm_moe_experts_match_checkpoint",
    "extract_vision_layers",
    "align_vision_tower_names",
    "vision_tower_census",
    "vllm_vision_name_to_hf",
    "get_model_layer_config",
    "compare_attributes",
    "copy_attributes",
]

import torch
import re
import os
import functools
import itertools
import inspect
from copy import deepcopy
from .utils import get_quant_type
from .log import logger
from .hf_utils import HAS_TORCH_DTYPE, dtype_from_config, set_dtype_in_config
from .vllm_qwen4_exp import is_qwen4_exp_config, qwen4_exp_empty_config_attrs

# get_model_type returns the vision name, which transformers 5 renamed to qwen3_vl_vision.
_CLAMP_BOUND_SUFFIXES = (".input_min", ".input_max", ".output_min", ".output_max")
QWEN_VL_MERGED_QKV_TYPES = (
    "qwen2_5_vl", "qwen3_vl", "qwen3_vl_vision",
    "qwen3_5", "qwen3_5_vision", "qwen3_5_moe", "qwen3_5_moe_vision",
    # Qwen3.8-Flash-Next: the checkpoint's vision_config says qwen4_exp, transformers' default qwen4_exp_vision
    "qwen4_exp", "qwen4_exp_vision",
    "qwen4_moe", "qwen4_moe_vision",
)


def _is_gemma4_config(config):
    if config is None:
        return False
    model_type = getattr(config, "model_type", None)
    text_config = getattr(config, "text_config", config)
    text_model_type = getattr(text_config, "model_type", None)
    # gemma4_unified (encoder-free vision) shares Gemma-4's text stack and vLLM language model.
    return model_type in ("gemma4", "gemma4_unified") or \
        text_model_type in ("gemma4", "gemma4_text", "gemma4_unified_text")
pass

def is_comparable(val):
    from enum import Enum
    return isinstance(val, (int, float, bool, str, list, tuple, type(None), torch.dtype, Enum))

def compare_dicts(orig_dict, new_dict, prefix=""):
    all_keys = set(orig_dict.keys()) | set(new_dict.keys())
    for key in sorted(all_keys):
        orig_val = orig_dict.get(key, None)
        new_val = new_dict.get(key, None)
        key_path = f"{prefix}.{key}" if prefix else key
        if isinstance(orig_val, dict) and isinstance(new_val, dict):
            compare_dicts(orig_val, new_val, prefix=key_path)
        elif is_comparable(orig_val) and is_comparable(new_val):
            if orig_val != new_val:
                print(f"Dict key {key_path} mismatch: original {orig_val} != new model {new_val}")
        elif type(orig_val) != type(new_val):
            print(f"Dict key {key_path} type mismatch: original {type(orig_val)} != new model {type(new_val)}")

def compare_attributes(original_model, new_model):
    try:
        from transformers.configuration_utils import PreTrainedConfig
        PretrainedConfig = PreTrainedConfig
    except:
        from transformers.configuration_utils import PretrainedConfig

    print("=== ATTRIBUTE COMPARISON REPORT ===")
    missing_attrs = []
    type_mismatches = []
    value_mismatches = []

    config_keys = _extract_all_config_keys(original_model.config) if hasattr(original_model, 'config') else set()
    config_keys = config_keys | {'config'}

    for (name, module), (orig_name, original_module) in zip(
        new_model.named_modules() if new_model is not None else [],
        original_model.named_modules() if original_model is not None else []
    ):
        orig_attrs = {attr for attr in dir(original_module) if not attr.startswith('_')}
        new_attrs = {attr for attr in dir(module) if not attr.startswith('_')}
        buffer_names = {name for name,_ in original_module.named_buffers(recurse=False)}


        missing_in_new = orig_attrs - new_attrs
        missing_in_new = missing_in_new - {'hf_device_map', 'source_cls'}
        if missing_in_new:
            for attr in sorted(missing_in_new):
                missing_attrs.append(f"{name}.{attr}")

        extra_in_new = new_attrs - orig_attrs
        if extra_in_new:
            print(f'Found some extra attributes like: {list(extra_in_new)[:5]}...')

        common_attrs = orig_attrs & new_attrs
        common_buffers = orig_attrs | buffer_names
        for attr in sorted(common_attrs):
            if attr.startswith('.'):
                continue
            try:
                original_val = getattr(original_module, attr)
                new_val = getattr(module, attr)
            except Exception:
                continue

            original_comparable = is_comparable(original_val)
            new_comparable = is_comparable(new_val)

            if type(original_val) != type(new_val):
                if original_comparable or new_comparable:
                    type_mismatches.append(f"{name}.{attr}: original {type(original_val).__name__} != new {type(new_val).__name__}")
                continue

            try:
                if isinstance(original_val, dict) and isinstance(new_val, dict):
                    if attr in config_keys:
                        compare_dicts(original_val, new_val, prefix=f"{name}.{attr}")
                elif original_comparable and new_comparable:
                    if original_val != new_val:
                        value_mismatches.append(f"{name}.{attr}: original {original_val} != new {new_val}")
            except Exception as e:
                type_mismatches.append(f"{name}.{attr}: comparison failed - {str(e)}")

            try:
                if isinstance(original_val, PretrainedConfig) and isinstance(new_val, PretrainedConfig):
                    compare_dicts(original_val.to_dict(), new_val.to_dict(), prefix=f"{name}.{attr}")
            except Exception as e:
                type_mismatches.append(f"{name}.{attr}: comparison failed - {str(e)}")

    if missing_attrs:
        print(f"\n🚨 MISSING ATTRIBUTES ({len(missing_attrs)}):")
        for attr in missing_attrs:
            print(f"  - {attr}")

    if type_mismatches:
        print(f"\n⚠️  TYPE MISMATCHES ({len(type_mismatches)}):")
        for mismatch in type_mismatches:
            print(f"  - {mismatch}")

    if value_mismatches:
        print(f"\n📝 VALUE MISMATCHES ({len(value_mismatches)}):")
        for mismatch in value_mismatches:
            print(f"  - {mismatch}")

    if not missing_attrs and not type_mismatches and not value_mismatches:
        print("\n✅ No missing attributes or type mismatches found!")

def _extract_all_config_keys(config):
    """Extract config keys at any nesting level."""
    keys = set()

    def _extract_keys(obj, prefix=""):
        if hasattr(obj, 'to_dict'):
            obj = obj.to_dict()

        if isinstance(obj, dict):
            for key, value in obj.items():
                keys.add(key)
                if isinstance(value, dict):
                    _extract_keys(value, f"{prefix}.{key}" if prefix else key)
                elif hasattr(value, 'to_dict'):
                    _extract_keys(value, f"{prefix}.{key}" if prefix else key)

    _extract_keys(config)
    return keys

def copy_attributes(original_model, new_model):
    from transformers.configuration_utils import PretrainedConfig
    if original_model is None or new_model is None:
        print("Cannot copy attributes: one of the models is None")
        return

    config_keys = _extract_all_config_keys(original_model.config) if hasattr(original_model, 'config') else set()
    config_keys = config_keys | {'config'}
    extra_attrs = {'hf_quantizer', }

    copied_count = 0
    skipped_count = 0
    skipped_attrs = []
    dict_copied_count = 0
    dict_skipped_count = 0

    for (name, module), (_, original_module) in zip(new_model.named_modules(), original_model.named_modules()):
        buffer_names = [name for name,_ in original_module.named_buffers(recurse=False)]
        for attr in dir(original_module):
            if attr.startswith('_'):
                continue

            try:
                original_val = getattr(original_module, attr)

                if attr in buffer_names and attr != "layer_scalar":
                    # gemma3 buffers (embed_scale, position_ids) are copied to the new device.
                    setattr(module, attr, original_val.to(new_model.device))
                elif is_comparable(original_val):
                    setattr(module, attr, original_val)
                    copied_count += 1
                elif isinstance(original_val, dict):
                    if attr in config_keys:
                        setattr(module, attr, deepcopy(original_val))
                        copied_count += 1
                        dict_copied_count += 1
                    else:
                        skipped_count += 1
                        skipped_attrs.append(f"{attr} (dict not in config)")
                        dict_skipped_count += 1
                elif isinstance(original_val, PretrainedConfig):
                    # Sometimes .config is a config class, not a dict; copy as is.
                    setattr(module, attr, deepcopy(original_val))
                    copied_count += 1
                elif attr in extra_attrs:
                    setattr(module, attr, getattr(original_module, attr))
            except:
                skipped_count += 1
                skipped_attrs.append(attr)

    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        print(f"✅ Copied {copied_count} attributes (including {dict_copied_count} config-related dicts)")
        if dict_skipped_count > 0:
            print(f"📋 Skipped {dict_skipped_count} non-config dictionaries")
        if skipped_count > 0:
            print(f"⏭️ Skipped {skipped_count} total attributes (tensors, modules, non-config dicts, etc.)")
            if skipped_count <= 10:
                print(f"    Skipped: {skipped_attrs}")
            else:
                print(f"    Sample: {skipped_attrs[:5]}... and {skipped_count-5} more")
pass


@torch.inference_mode
def create_empty_causal_lm(config, dtype = torch.float16):
    # All Unsloth Zoo code licensed under LGPLv3
    from transformers import AutoModelForCausalLM
    from .meta_init import init_empty_weights_no_alloc
    def _set_runtime_dtype(config_obj):
        for dtype_attr in ("dtype", "torch_dtype"):
            if hasattr(config_obj, dtype_attr):
                setattr(config_obj, dtype_attr, dtype)

    causal_config = config
    using_text_subconfig = getattr(causal_config, "model_type", "").endswith("_text")
    if (
        not hasattr(causal_config, "vocab_size")
        and hasattr(causal_config, "text_config")
    ):
        causal_config = deepcopy(causal_config.text_config)
        using_text_subconfig = True
        if hasattr(config, "model_name"):
            causal_config.model_name = config.model_name
    _set_runtime_dtype(causal_config)
    # Suppress warning on uninited weights
    old_warn = os.environ.get("UNSLOTH_WARN_UNINITIALIZED", "1")
    os.environ["UNSLOTH_WARN_UNINITIALIZED"] = "0"
    model_name = getattr(causal_config, 'model_name', getattr(config, 'model_name', None))
    kwargs = {"torch_dtype" if HAS_TORCH_DTYPE else "dtype" : dtype}
    original_meta_model = None
    error = None
    # include_buffers=False is required: buffers (e.g. Gemma 3's embed_scale, position_ids) need
    # real values, not empty meta tensors, or attribute access fails during inference.
    with init_empty_weights_no_alloc():
        if model_name is not None and not using_text_subconfig:
            try:
                # Persists quantization information for FP8 weights
                original_meta_model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
            except Exception as e:
                error = str(e)
                original_meta_model = None
        if original_meta_model is None:
            try:
                # Required for transformers 4.57.0 and above
                original_meta_model = AutoModelForCausalLM.from_config(causal_config)
            except Exception as e:
                error = str(e)
                original_meta_model = None
    pass
    os.environ["UNSLOTH_WARN_UNINITIALIZED"] = old_warn
    if error is not None and original_meta_model is None:
        print(f"Failed to create original_meta_model for AutoModelForCausalLM. Error {error}")
        original_meta_model = None

    new_config = deepcopy(causal_config)
    _set_runtime_dtype(new_config)
    new_config.intermediate_size = 1
    new_config.hidden_size = 1
    new_config.num_attention_heads = 1
    new_config.num_key_value_heads = 1
    new_config.head_dim = 1
    new_config.vocab_size = 1
    new_config.pad_token_id = 0

    _set_config_attrs(new_config, {
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "linear_key_head_dim": 1,
        "linear_value_head_dim": 1,
        "linear_conv_kernel_dim": 1,
    })
    if is_qwen4_exp_config(causal_config):
        _set_config_attrs(new_config, qwen4_exp_empty_config_attrs(new_config))

    head_dim = _global_config_value(
        causal_config, "head_dim", causal_config.hidden_size // causal_config.num_attention_heads,
    )
    new_config.update({"head_dim" : head_dim})

    # eager, not sdpa: from_config raises ValueError for 43+ archs with _supports_sdpa False.
    new_model = AutoModelForCausalLM.from_config(
        new_config,
        attn_implementation = "eager",
    )

    return new_model, original_meta_model, causal_config.num_hidden_layers

def _global_config_value(config_obj, attr, default):
    """getattr reading the global value when a per-layer (Gemma-4) attribute raises AmbiguousGlobalPerLayerAttributeError."""
    try:
        return getattr(config_obj, attr, default)
    except Exception:
        unvalidated = getattr(config_obj, "_getattr_without_heterogeneous_validation", None)
        if unvalidated is None: raise
        value = unvalidated(attr)
        return default if value is None else value
pass

def _set_config_attrs(config_obj, attrs_to_set):
    """Set attributes that exist; per-layer (Gemma-4) attributes are set on each layer config too."""
    def _per_layer_configs():
        # No truthiness test: __len__ needs num_hidden_layers, absent on Qwen3.5 vision config.
        try:
            per_layer = getattr(config_obj, "per_layer_config", None)
            return list(per_layer) if per_layer is not None else []
        except Exception:
            return []

    for attr, value in attrs_to_set.items():
        try:
            present = hasattr(config_obj, attr)
        except Exception:
            # Per-layer attribute: shrink per-layer copies too or the placeholder stays full size.
            present = True
            for layer_config in _per_layer_configs():
                try:
                    if hasattr(layer_config, attr): setattr(layer_config, attr, value)
                except Exception:
                    pass
        if present:
            try:
                setattr(config_obj, attr, value)
            except Exception:
                pass
pass

def _get_model_device(model):
    for tensor in model.parameters():
        return tensor.device
    for tensor in model.buffers():
        return tensor.device
    return torch.device("cpu")
pass

def patch_gemma4_vllm_lora_support():
    from functools import wraps
    from vllm.model_executor.models import interfaces as vllm_model_interfaces
    from vllm.lora import model_manager as vllm_lora_model_manager
    try:
        from vllm.v1.worker import lora_model_runner_mixin
    except ImportError:
        lora_model_runner_mixin = None

    gemma4_lora_classes = []
    classes_to_patch = []
    try:
        from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
        classes_to_patch.append(Gemma4ForConditionalGeneration)
        gemma4_lora_classes.append("Gemma4ForConditionalGeneration")
    except Exception:
        pass
    try:
        from vllm.model_executor.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration
        classes_to_patch.append(Gemma4UnifiedForConditionalGeneration)
        gemma4_lora_classes.append("Gemma4UnifiedForConditionalGeneration")
    except Exception:
        pass
    try:
        from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
        classes_to_patch.append(Gemma4ForCausalLM)
        gemma4_lora_classes.append("Gemma4ForCausalLM")
    except Exception:
        pass
    if not classes_to_patch:
        return
    # Deferred: this module imports vllm.config and friends, which only
    # resolve on a real vllm install. Import once gemma4 classes exist.
    from unsloth_zoo import vllm_lora_worker_manager

    gemma4_lora_classes = set(gemma4_lora_classes)

    # Without is_3d_moe_weight vLLM serves Gemma 4's stacked experts without the adapter.
    try:
        from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA  # noqa: F401
        has_3d_moe_lora = True
    except Exception:
        has_3d_moe_lora = False

    for cls in classes_to_patch:
        if not getattr(cls, "_unsloth_gemma4_class_patched", False):
            cls.supports_lora = True
            if not hasattr(cls, "embedding_modules"):
                cls.embedding_modules = {}
            if has_3d_moe_lora and not getattr(cls, "is_3d_moe_weight", False):
                cls.is_3d_moe_weight = True
            cls._unsloth_gemma4_class_patched = True

    _patch_gemma4_vllm_expert_mapping()

    original_supports_lora = getattr(
        lora_model_runner_mixin, "supports_lora", vllm_model_interfaces.supports_lora
    )
    if not hasattr(original_supports_lora, "_unsloth_gemma4_patch"):
        def patched_supports_lora(model):
            if model.__class__.__name__ in gemma4_lora_classes:
                return True
            return original_supports_lora(model)

        patched_supports_lora._unsloth_gemma4_patch = True
        if lora_model_runner_mixin is not None:
            lora_model_runner_mixin.supports_lora = patched_supports_lora
        vllm_model_interfaces.supports_lora = patched_supports_lora

    if not hasattr(vllm_lora_model_manager.create_lora_manager, "_unsloth_gemma4_patch"):
        original_create_lora_manager = vllm_lora_model_manager.create_lora_manager

        @wraps(original_create_lora_manager)
        def patched_create_lora_manager(model, *args, **kwargs):
            if model.__class__.__name__ in gemma4_lora_classes:
                kwargs.setdefault("lora_manager_cls", vllm_lora_model_manager.LoRAModelManager)
            return original_create_lora_manager(model, *args, **kwargs)

        patched_create_lora_manager._unsloth_gemma4_patch = True
        vllm_lora_model_manager.create_lora_manager = patched_create_lora_manager
        vllm_lora_worker_manager.create_lora_manager = patched_create_lora_manager
pass

def _patch_gemma4_vllm_expert_mapping():
    # Only vLLM 0.19-0.24 lacks it; on 0.25+ a top-level shim would shadow RoutedExperts.get_expert_mapping.
    try:
        from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
    except Exception:
        return
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts as experts_cls
    except Exception:
        try:
            from vllm.model_executor.layers.fused_moe.layer import FusedMoE as experts_cls
        except Exception:
            return
    if hasattr(experts_cls, "get_expert_mapping") or hasattr(Gemma4ForCausalLM, "get_expert_mapping"):
        return
    make_expert_params_mapping = getattr(experts_cls, "make_expert_params_mapping", None)
    if make_expert_params_mapping is None:
        return

    def get_expert_mapping(self):
        num_experts = getattr(self.config, "num_experts", None) or 0
        if num_experts == 0:
            return []
        return make_expert_params_mapping(
            self,
            ckpt_gate_proj_name = "gate_proj",
            ckpt_down_proj_name = "down_proj",
            ckpt_up_proj_name = "up_proj",
            num_experts = num_experts,
            num_redundant_experts = getattr(self, "num_redundant_experts", 0),
        )
    Gemma4ForCausalLM.get_expert_mapping = get_expert_mapping
pass


# Prequantized BnB Gemma4 k_eq_v layers lack a synthetic v quant-state shard;
# we duplicate K -> V at loader-side quant-state stacking time.
# vLLM 0.28 (PR #43529) moved the BnB loader into vllm-bnb-plugin, same class names.
_VLLM_BNB_LOADER_PATHS = (
    "vllm.model_executor.model_loader.bitsandbytes_loader",  # vLLM <= 0.27.1
    "vllm_bnb_plugin.bitsandbytes_loader",                   # vLLM >= 0.28
)


def _import_vllm_bnb_loader_module():
    import importlib
    for path in _VLLM_BNB_LOADER_PATHS:
        try:
            return importlib.import_module(path)
        except ImportError:
            continue
    return None
pass


def patch_gemma4_vllm_k_eq_v_support():
    bnb_loader = _import_vllm_bnb_loader_module()
    if bnb_loader is None:
        # Otherwise vLLM only says "Unknown quantization method: bitsandbytes".
        raise RuntimeError(
            "Unsloth: vLLM >= 0.28 moved bitsandbytes out of tree. "
            "Install it with `pip install vllm-bnb-plugin` to load bitsandbytes "
            "Gemma 4 models with fast_inference."
        )
    BitsAndBytesModelLoader = getattr(bnb_loader, "BitsAndBytesModelLoader", None)
    if BitsAndBytesModelLoader is None:
        return

    stack_quantization_states = getattr(
        BitsAndBytesModelLoader, "_stack_quantization_states", None,
    )
    if stack_quantization_states is None:
        return
    if hasattr(stack_quantization_states, "_unsloth_gemma4_k_eq_v_patch"):
        return

    original_stack_quantization_states = stack_quantization_states

    def _get_gemma4_text_config(model):
        config = getattr(model, "config", None)
        if not _is_gemma4_config(config):
            return None
        return getattr(config, "text_config", config)

    def _get_gemma4_k_eq_v_pairs(model):
        text_config = _get_gemma4_text_config(model)
        if text_config is None or not getattr(text_config, "attention_k_eq_v", False):
            return ()

        param_names = set(name for name, _ in model.named_parameters())
        pairs = []
        for layer_idx, layer_type in enumerate(getattr(text_config, "layer_types", None) or ()):
            if layer_type != "full_attention":
                continue

            for prefix in ("model.language_model", "language_model.model", "model"):
                k_name = f"{prefix}.layers.{layer_idx}.self_attn.k_proj.weight"
                v_name = f"{prefix}.layers.{layer_idx}.self_attn.v_proj.weight"
                qkv_name = f"{prefix}.layers.{layer_idx}.self_attn.qkv_proj.weight"
                if k_name in param_names:
                    pairs.append(("split", k_name, v_name))
                    break
                if qkv_name in param_names:
                    pairs.append(("packed", qkv_name, None))
                    break
        return tuple(pairs)

    def patched_stack_quantization_states(self, model, quant_state_dict):
        stacked_quant_state_dict = original_stack_quantization_states(
            self, model, quant_state_dict
        )

        for kind, source, target in _get_gemma4_k_eq_v_pairs(model):
            quant_states = stacked_quant_state_dict.get(source)
            if quant_states is None:
                continue

            # k_eq_v reuses K as V; the raw-weight loader already duplicates
            # k_proj -> v_proj, so prequant BnB needs the matching QuantState.
            if kind == "packed":
                if isinstance(quant_states, dict) and 2 not in quant_states and 1 in quant_states:
                    quant_states[2] = deepcopy(quant_states[1])
            elif kind == "split":
                if target not in stacked_quant_state_dict:
                    stacked_quant_state_dict[target] = deepcopy(quant_states)

        return stacked_quant_state_dict

    patched_stack_quantization_states._unsloth_gemma4_k_eq_v_patch = True
    BitsAndBytesModelLoader._stack_quantization_states = (
        patched_stack_quantization_states
    )
pass


@torch.inference_mode
def create_empty_vision_model(config, dtype = torch.float16):
    # All Unsloth Zoo code licensed under LGPLv3
    model_type = get_model_type(config)

    import transformers
    # `architectures[0]` is a raw string off the downloaded config.json, and `getattr`
    # on the transformers namespace followed by a call is an unbounded gadget: nothing
    # here requires it to name a model class. Restrict it to the architectures the auto
    # mappings actually register.
    #
    # Checked BEFORE the SiglipVisionModel patch below, not after. That patch replaces
    # `_init_weights` on a class shared by the whole process and undoes it at the end of
    # this function, so raising in between would leave every later SigLIP model skipping
    # weight init. Validate first, then touch global state.
    architecture = config.architectures[0]
    if not _is_known_architecture(architecture):
        raise ValueError(
            f"Unsloth: config.json declares architecture `{architecture}`, which is not "
            f"a model architecture transformers registers."
        )
    model_cls = getattr(transformers, architecture)

    from transformers.models.siglip.modeling_siglip import SiglipVisionModel

    # Patch SiglipVisionModel to skip weight init on meta device.
    #
    # `_init_weights` lives on a class shared by the whole process, so the restore has to
    # be in a `finally`. `except Exception` does not cover KeyboardInterrupt, and
    # cancelling a cell mid-load is an ordinary thing to do in a notebook: without this,
    # one cancel leaves weight init disabled for every SigLIP model built afterwards,
    # silently and far from the cause.
    #
    # `patched_here` rather than the sentinel alone, so a nested or re-entrant call that
    # found the patch already installed does not restore it out from under the outer call
    # that owns it.
    patched_here = not hasattr(SiglipVisionModel, "_original_initialize_weights")
    if patched_here:
        SiglipVisionModel._original_initialize_weights = SiglipVisionModel._init_weights
        def _init_weights(self, module):
            return
        SiglipVisionModel._init_weights = _init_weights

    try:
        try:
            # accelerate's init_empty_weights, not transformers.modeling_utils.
            # Default include_buffers=False keeps buffers (e.g. Gemma 3's embed_scale)
            # as real tensors so inference-time attribute access works.
            from .meta_init import init_empty_weights_no_alloc
            with init_empty_weights_no_alloc():
                original_meta_model = model_cls(config)
        except Exception as e:
            print(f"Failed to create original_meta_model for {model_cls.__name__}. Error {e}")
            import traceback
            traceback.print_exc()
            original_meta_model = None
    finally:
        # Restore original SiglipVisionModel weight init
        if patched_here and hasattr(SiglipVisionModel, "_original_initialize_weights"):
            SiglipVisionModel._init_weights = SiglipVisionModel._original_initialize_weights
            del SiglipVisionModel._original_initialize_weights


    new_config = deepcopy(config)

    # Common text attributes
    _set_config_attrs(new_config.text_config, {
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "hidden_size": 1,
        "vocab_size": 8,
        "intermediate_size": 1,
        "head_dim": 1,
        "pad_token_id": 1,
    })
    # Qwen 3.5 or GDN related attrs
    _set_config_attrs(new_config.text_config, {
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "linear_key_head_dim": 1,
        "linear_value_head_dim": 1,
        "linear_conv_kernel_dim": 1,
    })

    # Common vision attributes
    _set_config_attrs(new_config.vision_config, {
        "hidden_size": 1,
        "intermediate_size": 1,
        "patch_size": 1,
        "image_size": 1,
        "vision_output_dim": 1,
        # Different names for the same concept
        "num_heads": 1,
        "attention_heads": 1,
        "num_attention_heads": 1,
    })

    if is_qwen4_exp_config(config):
        _set_config_attrs(new_config.text_config, qwen4_exp_empty_config_attrs(new_config.text_config))

    text_layers = config.text_config.num_hidden_layers
    vision_layers = getattr(config.vision_config, "num_hidden_layers", None) or getattr(config.vision_config, "depth", 0)

    if model_type in QWEN_VL_MERGED_QKV_TYPES:
        new_config.vision_config.out_hidden_size = 1

    num_layers = max(text_layers, vision_layers)
    new_model = model_cls(new_config)

    return new_model, original_meta_model, num_layers


@torch.inference_mode
def create_empty_model(config, dtype = torch.float16, is_vision_model = False):
    # All Unsloth Zoo code licensed under LGPLv3

    if is_vision_model:
        new_model, original_meta_model, num_layers = create_empty_vision_model(config, dtype)
    else:
        new_model, original_meta_model, num_layers = create_empty_causal_lm(config, dtype)

    layer_templates = get_model_layer_config(return_non_layered=False)
    layer_names = sum(layer_templates.values(), [])

    return new_model, original_meta_model, num_layers, layer_names


@functools.lru_cache(maxsize = 1)
def _registered_architectures():
    """Every model class name the transformers auto mappings register.

    `MODEL_*_MAPPING_NAMES` maps a model_type to a *model* class name, which is what
    `config.architectures` holds. `CONFIG_MAPPING_NAMES` lives in the same module and
    maps to config classes, so it is excluded by the `MODEL_` prefix.
    """
    from transformers.models.auto import modeling_auto

    names = set()
    for attribute in dir(modeling_auto):
        if not (attribute.startswith("MODEL_") and attribute.endswith("_MAPPING_NAMES")):
            continue
        mapping = getattr(modeling_auto, attribute, None)
        if not isinstance(mapping, dict): continue
        for value in mapping.values():
            if isinstance(value, str): names.add(value)
            elif isinstance(value, (list, tuple)):
                names.update(v for v in value if isinstance(v, str))
    return frozenset(names)
pass


def _is_known_architecture(architecture):
    """Is `architecture` a name we are willing to resolve on the transformers namespace?

    `config.architectures[0]` is a raw string off a downloaded config.json, and
    `getattr(transformers, name)` followed by a call is an unbounded gadget - nothing
    otherwise requires it to name a model. Two ways to qualify:

      - the auto mappings register it. This is the primary check and it deliberately
        admits the lazy `Placeholder` transformers substitutes when a model's optional
        dependency is missing, so transformers' own "install X" error still surfaces
        instead of being masked by ours.
      - it is a PreTrainedModel subclass. Covers a class that exists but is not in the
        mappings on this version.
    """
    import transformers

    if not isinstance(architecture, str) or not architecture.isidentifier():
        return False
    if architecture in _registered_architectures():
        return True
    candidate = getattr(transformers, architecture, None)
    return isinstance(candidate, type) and issubclass(candidate, transformers.PreTrainedModel)
pass


# Matches blocks[0] or blocks[0][1]: a bracket-free name (any Unicode) plus digit subscripts.
_INDEXED_COMPONENT = re.compile(r"([^\[\]]+)((?:\[\d+\])+)")
_INDEX = re.compile(r"\[(\d+)\]")


def _get_module_attribute(root, path):
    """ Reads a dotted module path, e.g. `visual.blocks.0.norm.weight`

    The read counterpart of `_set_module_attribute`. Replaces `eval(f"model.{path}")`:
    same result for every path an attribute expression could express, plus numeric
    segments, and no way for a path component to be Python rather than a name.
    An empty `path` returns `root`, matching what `eval("model")` used to give.

    Bracket components (`blocks[0]`) are resolved as well. `peft_utils` rewrites
    `.0.` to `[0].` before splitting, and one of its two call sites can hand back a
    path whose last component still carries the brackets, which `eval` indexed happily
    and a bare `getattr` cannot. Indices are digits only, so this stays a name-and-index
    walk rather than an expression.
    """
    if path == "": return root
    obj = root
    for part in path.split("."):
        if part.isdigit():
            obj = obj[int(part)]
            continue
        match = _INDEXED_COMPONENT.fullmatch(part)
        if match is None:
            obj = getattr(obj, part)
            continue
        obj = getattr(obj, match.group(1))
        for index in _INDEX.findall(match.group(2)):
            obj = obj[int(index)]
    return obj
pass


def _set_module_attribute(root, path, value):
    """ Assigns `value` at a dotted module path, e.g. `visual.blocks.0.norm.weight` """
    parts = path.split(".")
    obj = root
    for part in parts[:-1]:
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    last = parts[-1]
    if last.isdigit():
        obj[int(last)] = value
    elif isinstance(obj, torch.nn.Module) and last in obj._buffers and isinstance(value, torch.Tensor):
        # A buffer (e.g. Gemma-4 vision std_bias / std_scale) stays a buffer, not a Parameter.
        obj._buffers[last] = value.data if isinstance(value, torch.nn.Parameter) else value
    else:
        setattr(obj, last, value)
pass


@torch.inference_mode
def set_additional_modules(new_model, quant_state_dict, config):
    def _unwrap_tensor(val):
        return getattr(val, "data", val)

    if hasattr(new_model, "language_model"):
        language_model = new_model.language_model
        language_model_prefix = "model.language_model"
    elif hasattr(new_model, "model") and hasattr(new_model.model, "language_model"):
        language_model = new_model.model.language_model
        language_model_prefix = "model.language_model"
    elif hasattr(new_model, "model") and hasattr(new_model.model, "text_model"):
        # Idefics3 nests the text model at model.text_model
        language_model = new_model.model.text_model
        language_model_prefix = "model.text_model"
    else:
        language_model_prefix = "model"
        language_model = new_model.model

    embed_name = "embed_tokens" if hasattr(language_model, "embed_tokens") else "embeddings"
    embed_tokens_key = f"{language_model_prefix}.{embed_name}.weight"
    # Explicit None check: pad_token_id=0 is valid.
    pad_token_id = getattr(config, "pad_token_id", None)
    if pad_token_id is None:
        text_config = getattr(config, "text_config", None)
        if text_config is not None:
            pad_token_id = getattr(text_config, "pad_token_id", None)
    if pad_token_id is not None: assert pad_token_id < quant_state_dict[embed_tokens_key].shape[0], f"Pad token id {pad_token_id} out of bounds for vocab size {quant_state_dict[embed_tokens_key].shape[0]}"

    # gemma3 uses Gemma3TextScaledWordEmbedding (nn.Embedding subclass with
    # an embed_scale); in-place weight assignment preserves its forward.
    def set_embedding(module, embed_tokens_key, pad_token_id, requires_grad=False):
        num_embeddings, embedding_dim = quant_state_dict[embed_tokens_key].shape
        embeddings = _unwrap_tensor(quant_state_dict[embed_tokens_key])
        if isinstance(embeddings, torch.Tensor):
            # Newer vLLM returns a plain tensor; wrap it so it can be assigned.
            embeddings = torch.nn.Parameter(embeddings, requires_grad = requires_grad)
        module.weight = embeddings
        module.padding_idx = pad_token_id
        module.num_embeddings = num_embeddings
        module.embedding_dim = embedding_dim

    set_embedding(getattr(language_model, embed_name), embed_tokens_key, pad_token_id)

    if 'model.visual.pos_embed.weight' in quant_state_dict:
        # Qwen 3 VL visual embeddings
        set_embedding(new_model.model.visual.pos_embed, 'model.visual.pos_embed.weight', None, requires_grad=False)

    # LFM2 calls its final norm embedding_norm, Nemotron-H norm_f
    # Qwen4Exp has no final norm (its hyper_connection_mixer is set below with the other non-layered keys)
    norm_name = next((x for x in ("norm", "embedding_norm", "norm_f") if hasattr(language_model, x)), None)
    norm_key = f"{language_model_prefix}.{norm_name}.weight"
    if norm_name is not None or not is_qwen4_exp_config(config):
        norm = quant_state_dict[norm_key]
        norm = _unwrap_tensor(norm)
        norm = torch.nn.Parameter(norm, requires_grad = False)
        getattr(language_model, norm_name).weight = norm

    # LM Head. For some models (e.g. Mistral3ForConditionalGeneration)
    # tie_word_embeddings can differ between config and text_config; prefer
    # text_config.
    text_config = getattr(config, "text_config", config)
    if getattr(text_config, "tie_word_embeddings", False):
        lmhead_key = embed_tokens_key
    else:
        lmhead_key = "lm_head.weight"

    if lmhead_key in quant_state_dict:
        tagged = quant_state_dict[lmhead_key]
        weight = _unwrap_tensor(tagged)
        from torch.nn import Linear

        tp_layout = getattr(tagged, "_unsloth_vllm_tp", None) or getattr(weight, "_unsloth_vllm_tp", None)
        full_shape = tp_layout[1] if tp_layout is not None else weight.shape
        # Zero-dim Linear skips default weight allocation before we assign the real one.
        layer = Linear(0, 0, device=weight.device, bias=False)
        layer.in_features = full_shape[1]
        layer.out_features = full_shape[0]
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
        if tp_layout is not None: layer.weight._unsloth_vllm_tp = tp_layout

        if hasattr(new_model, "lm_head"):
            new_model.lm_head = layer
        elif hasattr(language_model, "lm_head"):
            language_model.lm_head = layer
        else:
            new_model.lm_head = layer

        if getattr(config, "tie_word_embeddings", False):
            if hasattr(new_model, "tie_weights"):
                new_model.tie_weights()
            elif hasattr(language_model, "tie_weights"):
                language_model.tie_weights()

    # Non-layered components (norms, embeddings, conv-style layers).
    non_layered_components = get_model_layer_config()["non_layered_components"]
    exact_non_layered = {n for n in non_layered_components if "{kk}" not in n}
    additional_keys = set(
        x for x in quant_state_dict.keys()
        if (
            any(x == n or x.startswith(n + ".") for n in exact_non_layered)
            or not any(substr in x for substr in ("layers", "blocks", embed_tokens_key, norm_key, "lm_head", "mlp", "linear", "list", "connector"))
        )
    )
    print(f'Performing substitution for {additional_keys=}')

    for key in additional_keys:
        val = quant_state_dict[key]
        val = _unwrap_tensor(val)
        if isinstance(val, torch.Tensor):
            val = torch.nn.Parameter(val, requires_grad = False)
        # May live under new_model.model. instead of new_model. Walking the dotted
        # path beats exec: exec cannot express blocks.0.weight, and a failure here
        # is reported instead of swallowed.
        candidates = []
        if key.startswith("model."):
            candidates.append(key[len("model."):])
        candidates.append(key)
        errors = []
        for path in candidates:
            try:
                _set_module_attribute(new_model, path, val)
                break
            except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exception:
                errors.append(f"{path}: {exception}")
        else:
            logger.warning(
                f"Unsloth: could not set `{key}` on the model - tried {', '.join(errors)}"
            )

pass

_FLOAT8_DTYPES = tuple(
    getattr(torch, name)
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu")
    if hasattr(torch, name)
)


def _is_quantized_tensor(tensor):
    """float8 storage, or a tensor subclass (torchao Float8Tensor) whose dtype reports the 16-bit compute dtype."""
    if tensor.dtype in _FLOAT8_DTYPES:
        return True
    data = tensor.data if isinstance(tensor, torch.nn.Parameter) else tensor
    return type(data) not in (torch.Tensor, torch.nn.Parameter)


def _has_quantized_tensors(model):
    return any(
        _is_quantized_tensor(t)
        for t in itertools.chain(model.parameters(), model.buffers())
    )


def _cast_unquantized_(model, device, dtype):
    """In-place model.to(device, dtype) that leaves quantized modules untouched: their float8 /
    tensor-subclass weights and fp32 scales are the vLLM-shared tensors."""
    for module in model.modules():
        own = itertools.chain(module._parameters.values(), module._buffers.values())
        if any(t is not None and _is_quantized_tensor(t) for t in own):
            continue
        for name, param in list(module._parameters.items()):
            if param is None or _is_quantized_tensor(param):
                continue
            if param.is_floating_point() or param.is_complex():
                new = param.data.to(device = device, dtype = dtype)
            else:
                new = param.data.to(device)
            if new is not param.data:
                param.data = new  # in place, like Module.to: keeps tied weights tied
        for name, buffer in list(module._buffers.items()):
            if buffer is None or _is_quantized_tensor(buffer):
                continue
            if buffer.is_floating_point() or buffer.is_complex():
                module._buffers[name] = buffer.to(device = device, dtype = dtype)
            else:
                module._buffers[name] = buffer.to(device)
    return model


@torch.inference_mode
def finalize_huggingface_model(
    new_model,
    original_meta_model,
    config,
    dtype,
    quantization_config = None,
    bnb_config = None,
):
    def _copy_rotary_buffers(source_model, target_model):
        if source_model is None:
            return
        source_modules = dict(source_model.named_modules())
        for module_name, target_module in target_model.named_modules():
            source_module = source_modules.get(module_name, None)
            if source_module is None:
                continue
            for attr_name in ("rotary_emb", "rotary_emb_local", "rotary_pos_emb"):
                source_rotary = getattr(source_module, attr_name, None)
                target_rotary = getattr(target_module, attr_name, None)
                if (
                    source_rotary is None
                    or target_rotary is None
                    or not hasattr(source_rotary, "_buffers")
                    or not hasattr(target_rotary, "_buffers")
                ):
                    continue
                for buffer_name, source_buffer in source_rotary._buffers.items():
                    if (
                        not torch.is_tensor(source_buffer)
                        or source_buffer.device.type == "meta"
                        or buffer_name not in target_rotary._buffers
                    ):
                        continue
                    target_buffer = target_rotary._buffers[buffer_name]
                    if (
                        torch.is_tensor(target_buffer)
                        and target_buffer.shape == source_buffer.shape
                    ):
                        target_rotary._buffers[buffer_name] = source_buffer.to(
                            device = target_buffer.device,
                            dtype = target_buffer.dtype,
                        )

    def _build_rotary(rotary_class, rotary_config):
        # transformers 5.20 dropped device=; passing it raised, skipped the reinit and left
        # inv_freq in the 16-bit dtype. config stays a keyword: Unsloth's rotary takes dim first.
        try:
            parameters = inspect.signature(rotary_class.__init__).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "device" in parameters:
            return rotary_class(config = rotary_config, device = target_device)
        return rotary_class(config = rotary_config).to(target_device)

    def _is_vision_rotary(module_name, rotary):
        if vision_config is None:
            return False
        # transformers 5.26 renamed the vision rotary_pos_emb to rotary_emb.
        if any(key in module_name for key in ("visual", "vision_tower", "vision_model")):
            return True
        # Not bare "Vision": Granite4VisionTextRotaryEmbedding is the text rotary.
        if "VisionRotary" in rotary.__class__.__name__:
            return True
        current_rotary_config = getattr(rotary, "config", None)
        return current_rotary_config is not None and id(current_rotary_config) in vision_config_ids

    def _reinit_rotary_embeddings(target_model):
        local_rope_config = None
        for module_name, module in target_model.named_modules():
            if hasattr(module, "rotary_emb"):
                is_vision_rotary = _is_vision_rotary(module_name, module.rotary_emb)
                rotary_config = vision_config if is_vision_rotary else text_config
                try:
                    module.rotary_emb = _build_rotary(module.rotary_emb.__class__, rotary_config)
                except Exception as rotary_reinit_error:
                    logger.warning(
                        f"Unsloth: skipped rotary_emb reinit for {module_name}: {rotary_reinit_error}"
                    )
            if hasattr(module, "rotary_pos_emb") and vision_config is not None:
                # transformers 4 takes a positional dim, transformers 5 takes the vision
                # config. Dispatch on the signature rather than guessing, since an int
                # is silently accepted as a config. device= is deprecated in 5.18, so
                # construct then move, and warn rather than abort on a signature we do
                # not know.
                rotary_class = module.rotary_pos_emb.__class__
                try:
                    if "config" in inspect.signature(rotary_class.__init__).parameters:
                        new_rotary = rotary_class(vision_config)
                    else:
                        head_dim = vision_config.hidden_size // vision_config.num_heads
                        new_rotary = rotary_class(head_dim//2)
                    module.rotary_pos_emb = new_rotary.to(target_device)
                except Exception as rotary_reinit_error:
                    logger.warning(
                        f"Unsloth: skipped rotary_pos_emb reinit for {module_name}: {rotary_reinit_error}"
                    )
            if hasattr(module, "rotary_emb_local"):
                try:
                    if local_rope_config is None:
                        local_rope_config = deepcopy(text_config)
                        local_rope_config.rope_theta = text_config.rope_local_base_freq
                        local_rope_config.rope_scaling = {"rope_type": "default"}
                    module.rotary_emb_local = _build_rotary(
                        module.rotary_emb_local.__class__, local_rope_config,
                    )
                except Exception as rotary_reinit_error:
                    logger.warning(
                        f"Unsloth: skipped rotary_emb_local reinit for {module_name}: {rotary_reinit_error}"
                    )

    if original_meta_model is not None:
        copy_attributes(original_meta_model, new_model)

    if hasattr(new_model, "language_model"):
        lm_root = new_model.language_model
    elif hasattr(new_model, "model") and hasattr(new_model.model, "language_model"):
        lm_root = new_model.model.language_model
    else:
        lm_root = getattr(new_model, "model", None)

    if lm_root is not None and hasattr(lm_root, "layers"):
        for layer_idx, layer in enumerate(lm_root.layers):
            if hasattr(layer, "layer_idx"):
                layer.layer_idx = layer_idx
            for attr_name in ("self_attn", "cross_attn", "mlp", "linear_attn"):
                submodule = getattr(layer, attr_name, None)
                if submodule is not None and hasattr(submodule, "layer_idx"):
                    submodule.layer_idx = layer_idx

    known_configs = {id(config)}
    for sub_name in ("text_config", "vision_config", "audio_config"):
        sub_cfg = getattr(config, sub_name, None)
        if sub_cfg is not None:
            known_configs.add(id(sub_cfg))

    live_root = getattr(new_model, "config", None)
    if live_root is not None and id(live_root) not in known_configs:
        set_dtype_in_config(live_root, dtype)
        known_configs.add(id(live_root))
        for sub_name in ("text_config", "vision_config", "audio_config"):
            sub_cfg = getattr(live_root, sub_name, None)
            if sub_cfg is not None and id(sub_cfg) not in known_configs:
                set_dtype_in_config(sub_cfg, dtype)
                known_configs.add(id(sub_cfg))

    for module in new_model.modules():
        module_config = getattr(module, "config", None)
        if module_config is not None and id(module_config) in known_configs:
            set_dtype_in_config(module_config, dtype)

    target_device = _get_model_device(new_model)
    text_config = getattr(config, "text_config", config)
    vision_config = getattr(config, "vision_config", None)

    vision_config_ids = set()
    if vision_config is not None:
        vision_config_ids.add(id(vision_config))
    live_vision_config = getattr(live_root, "vision_config", None) if live_root is not None else None
    if live_vision_config is not None:
        vision_config_ids.add(id(live_vision_config))

    _reinit_rotary_embeddings(new_model)
    _copy_rotary_buffers(original_meta_model, new_model)

    if (quantization_config or {}) == {} and bnb_config is None:
        # Online FP8 leaves no quantization_config but float8 / torchao weights: cast only plain tensors.
        if _has_quantized_tensors(new_model):
            _cast_unquantized_(new_model, target_device, dtype)
        else:
            new_model = new_model.to(device = target_device, dtype = dtype)
        _reinit_rotary_embeddings(new_model)
        _copy_rotary_buffers(original_meta_model, new_model)
        for module in new_model.modules():
            for attr_name in ("rotary_emb", "rotary_emb_local", "rotary_pos_emb"):
                rotary = getattr(module, attr_name, None)
                if rotary is None or not hasattr(rotary, "_buffers"):
                    continue
                for buffer_name, buffer in list(rotary._buffers.items()):
                    if torch.is_tensor(buffer) and buffer.is_floating_point():
                        rotary._buffers[buffer_name] = buffer.to(
                            device = target_device,
                            dtype = torch.float32,
                        )
    return new_model
pass

def get_model_layer_config(return_non_layered=True):
    """Unified layer-name templates (union over supported vision models)."""
    layer_templates = {
        'standard_layers': {
            "model.language_model.layers.{kk}.layer_scalar",
            "model.language_model.layers.{kk}.self_attn.q_proj",
            "model.language_model.layers.{kk}.self_attn.k_proj",
            "model.language_model.layers.{kk}.self_attn.v_proj",
            "model.language_model.layers.{kk}.self_attn.qkv_proj", # for extracting from vLLM (phi3 architecture)
            "model.language_model.layers.{kk}.self_attn.o_proj",
            "model.language_model.layers.{kk}.mlp.gate_proj",
            "model.language_model.layers.{kk}.mlp.up_proj",
            "model.language_model.layers.{kk}.mlp.gate_up_proj", # for extracting from vLLM (phi3 architecture)
            "model.language_model.layers.{kk}.mlp.down_proj",

            "model.layers.{kk}.layer_scalar",
            "model.layers.{kk}.self_attn.q_proj",
            "model.layers.{kk}.self_attn.k_proj",
            "model.layers.{kk}.self_attn.v_proj",
            "model.layers.{kk}.self_attn.qkv_proj", # for extracting from vLLM (phi3 architecture)
            "model.layers.{kk}.self_attn.o_proj",
            "model.layers.{kk}.mlp.gate_proj",
            "model.layers.{kk}.mlp.up_proj",
            "model.layers.{kk}.mlp.gate_up_proj", # for extracting from vLLM (phi3 architecture)
            "model.layers.{kk}.mlp.down_proj",
            "model.language_model.layers.{kk}.linear_attn.in_proj_qkv",
            "model.language_model.layers.{kk}.linear_attn.in_proj_z",
            "model.language_model.layers.{kk}.linear_attn.in_proj_b",
            "model.language_model.layers.{kk}.linear_attn.in_proj_a",
            "model.language_model.layers.{kk}.linear_attn.in_proj_qkvz", # Qwen3-Next keeps these fused
            "model.language_model.layers.{kk}.linear_attn.in_proj_ba",
            "model.language_model.layers.{kk}.linear_attn.conv1d",
            "model.language_model.layers.{kk}.linear_attn.out_proj",
            "model.language_model.layers.{kk}.linear_attn.dt_bias",
            "model.language_model.layers.{kk}.linear_attn.A_log",

            "model.layers.{kk}.linear_attn.in_proj_qkv",
            "model.layers.{kk}.linear_attn.in_proj_z",
            "model.layers.{kk}.linear_attn.in_proj_b",
            "model.layers.{kk}.linear_attn.in_proj_a",
            "model.layers.{kk}.linear_attn.in_proj_qkvz", # Qwen3-Next keeps these fused
            "model.layers.{kk}.linear_attn.in_proj_ba",
            "model.layers.{kk}.linear_attn.conv1d",
            "model.layers.{kk}.linear_attn.out_proj",
            "model.layers.{kk}.linear_attn.dt_bias",
            "model.layers.{kk}.linear_attn.A_log",

            # LFM2
            "model.layers.{kk}.self_attn.out_proj",
            "model.layers.{kk}.conv.in_proj",
            "model.layers.{kk}.conv.out_proj",
            "model.layers.{kk}.conv.conv",
            "model.layers.{kk}.feed_forward.w1",
            "model.layers.{kk}.feed_forward.w2",
            "model.layers.{kk}.feed_forward.w3",
            "model.layers.{kk}.feed_forward.experts.gate_up_proj",
            "model.layers.{kk}.feed_forward.experts.down_proj",
            "model.layers.{kk}.feed_forward.experts.gate_up_proj_scale_inv", # FP8 experts (block dequant multipliers)
            "model.layers.{kk}.feed_forward.experts.down_proj_scale_inv",
            "model.layers.{kk}.feed_forward.gate.weight",
            "model.layers.{kk}.feed_forward.expert_bias",

            # Nemotron-H: every block is a mixer; A_log / D / dt_bias / experts are bare Parameters
            "model.layers.{kk}.mixer.in_proj",
            "model.layers.{kk}.mixer.conv1d",
            "model.layers.{kk}.mixer.out_proj",
            "model.layers.{kk}.mixer.A_log",
            "model.layers.{kk}.mixer.D",
            "model.layers.{kk}.mixer.dt_bias",
            "model.layers.{kk}.mixer.q_proj",
            "model.layers.{kk}.mixer.k_proj",
            "model.layers.{kk}.mixer.v_proj",
            "model.layers.{kk}.mixer.o_proj",
            "model.layers.{kk}.mixer.up_proj",
            "model.layers.{kk}.mixer.down_proj",
            "model.layers.{kk}.mixer.gate.weight",
            "model.layers.{kk}.mixer.gate.e_score_correction_bias",
            "model.layers.{kk}.mixer.shared_experts.up_proj",
            "model.layers.{kk}.mixer.shared_experts.down_proj",
            "model.layers.{kk}.mixer.fc1_latent_proj",
            "model.layers.{kk}.mixer.fc2_latent_proj",
            "model.layers.{kk}.mixer.experts.up_proj",
            "model.layers.{kk}.mixer.experts.down_proj",

            # Sparse MoE: experts.{gate_up,down}_proj are bare Parameters (no ".weight").
            "model.language_model.layers.{kk}.mlp.gate.weight",
            "model.language_model.layers.{kk}.mlp.shared_expert_gate",
            "model.language_model.layers.{kk}.mlp.shared_expert.gate_proj",
            "model.language_model.layers.{kk}.mlp.shared_expert.up_proj",
            "model.language_model.layers.{kk}.mlp.shared_expert.down_proj",
            "model.language_model.layers.{kk}.mlp.experts.gate_up_proj",
            "model.language_model.layers.{kk}.mlp.experts.down_proj",
            "model.language_model.layers.{kk}.mlp.experts.gate_up_proj_scale_inv", # FP8 experts (block dequant multipliers)
            "model.language_model.layers.{kk}.mlp.experts.down_proj_scale_inv",

            "model.layers.{kk}.mlp.gate.weight",
            "model.layers.{kk}.mlp.shared_expert_gate",
            "model.layers.{kk}.mlp.shared_expert.gate_proj",
            "model.layers.{kk}.mlp.shared_expert.up_proj",
            "model.layers.{kk}.mlp.shared_expert.down_proj",
            "model.layers.{kk}.mlp.experts.gate_up_proj",
            "model.layers.{kk}.mlp.experts.down_proj",
            "model.layers.{kk}.mlp.experts.gate_up_proj_scale_inv", # FP8 experts (block dequant multipliers)
            "model.layers.{kk}.mlp.experts.down_proj_scale_inv",

            # Mixtral, transformers < 5 only (mlp in 5.x)
            "model.layers.{kk}.block_sparse_moe.gate.weight",
            "model.layers.{kk}.block_sparse_moe.experts.gate_up_proj",
            "model.layers.{kk}.block_sparse_moe.experts.down_proj",

            # Gemma-4: experts and router are siblings of mlp, else left as 1-wide placeholders.
            "model.language_model.layers.{kk}.experts.gate_up_proj",
            "model.language_model.layers.{kk}.experts.down_proj",
            "model.language_model.layers.{kk}.experts.gate_up_proj_scale_inv", # FP8 experts (block dequant multipliers)
            "model.language_model.layers.{kk}.experts.down_proj_scale_inv",
            "model.language_model.layers.{kk}.router.proj",
            "model.language_model.layers.{kk}.router.scale",
            "model.language_model.layers.{kk}.router.per_expert_scale",

            "model.layers.{kk}.experts.gate_up_proj",
            "model.layers.{kk}.experts.down_proj",
            "model.layers.{kk}.experts.gate_up_proj_scale_inv", # FP8 experts (block dequant multipliers)
            "model.layers.{kk}.experts.down_proj_scale_inv",
            "model.layers.{kk}.router.proj",
            "model.layers.{kk}.router.scale",
            "model.layers.{kk}.router.per_expert_scale",

            # DeepSeek-V2 / V3 multi-head latent attention and MoE (vLLM fused_qkv_a_proj / gate_up_proj split back)
            "model.layers.{kk}.self_attn.q_a_proj",
            "model.layers.{kk}.self_attn.q_b_proj",
            "model.layers.{kk}.self_attn.kv_a_proj_with_mqa",
            "model.layers.{kk}.self_attn.kv_b_proj",
            "model.layers.{kk}.mlp.gate.e_score_correction_bias",
            "model.layers.{kk}.mlp.shared_experts.gate_proj",
            "model.layers.{kk}.mlp.shared_experts.up_proj",
            "model.layers.{kk}.mlp.shared_experts.down_proj",
            "model.language_model.layers.{kk}.self_attn.q_a_proj",
            "model.language_model.layers.{kk}.self_attn.q_b_proj",
            "model.language_model.layers.{kk}.self_attn.kv_a_proj_with_mqa",
            "model.language_model.layers.{kk}.self_attn.kv_b_proj",
            "model.language_model.layers.{kk}.mlp.gate.e_score_correction_bias",
            "model.language_model.layers.{kk}.mlp.shared_experts.gate_proj",
            "model.language_model.layers.{kk}.mlp.shared_experts.up_proj",
            "model.language_model.layers.{kk}.mlp.shared_experts.down_proj",

            # MuseGlimmer attention output gate (vLLM self_attn.output_gate_proj)
            "model.language_model.layers.{kk}.self_attn.gate_proj",

            # Gemma4 per-layer input modules
            "model.language_model.layers.{kk}.per_layer_input_gate",
            "model.language_model.layers.{kk}.per_layer_projection",
            "model.layers.{kk}.per_layer_input_gate",
            "model.layers.{kk}.per_layer_projection",

            # Idefics3 text model
            "model.text_model.layers.{kk}.self_attn.q_proj",
            "model.text_model.layers.{kk}.self_attn.k_proj",
            "model.text_model.layers.{kk}.self_attn.v_proj",
            "model.text_model.layers.{kk}.self_attn.qkv_proj",
            "model.text_model.layers.{kk}.self_attn.o_proj",
            "model.text_model.layers.{kk}.mlp.gate_proj",
            "model.text_model.layers.{kk}.mlp.up_proj",
            "model.text_model.layers.{kk}.mlp.gate_up_proj",
            "model.text_model.layers.{kk}.mlp.down_proj",
        },
        'layernorms': {
            "model.language_model.layers.{kk}.input_layernorm",
            "model.language_model.layers.{kk}.post_attention_layernorm",
            "model.language_model.layers.{kk}.pre_feedforward_layernorm",
            "model.language_model.layers.{kk}.post_feedforward_layernorm",
            "model.language_model.layers.{kk}.pre_feedforward_layernorm_2",
            "model.language_model.layers.{kk}.post_feedforward_layernorm_1",
            "model.language_model.layers.{kk}.post_feedforward_layernorm_2",
            "model.language_model.layers.{kk}.self_attn.q_norm",
            "model.language_model.layers.{kk}.self_attn.k_norm",
            "model.language_model.layers.{kk}.cross_attn.q_norm",
            "model.language_model.layers.{kk}.cross_attn.k_norm",
            "model.layers.{kk}.input_layernorm",
            "model.layers.{kk}.post_attention_layernorm",
            "model.layers.{kk}.pre_feedforward_layernorm",
            "model.layers.{kk}.post_feedforward_layernorm",
            "model.layers.{kk}.pre_feedforward_layernorm_2",
            "model.layers.{kk}.post_feedforward_layernorm_1",
            "model.layers.{kk}.post_feedforward_layernorm_2",
            "model.layers.{kk}.self_attn.q_norm",
            "model.layers.{kk}.self_attn.k_norm",
            "model.visual.blocks.{kk}.norm1",
            "model.visual.blocks.{kk}.norm2",
            "model.vision_tower.vision_model.encoder.layers.{kk}.post_layernorm",
            "model.vision_tower.vision_model.encoder.layers.{kk}.layer_norm1",
            "model.vision_tower.vision_model.encoder.layers.{kk}.layer_norm2",
            "model.vision_tower.encoder.layers.{kk}.input_layernorm",
            "model.vision_tower.encoder.layers.{kk}.post_attention_layernorm",
            "model.vision_tower.encoder.layers.{kk}.pre_feedforward_layernorm",
            "model.vision_tower.encoder.layers.{kk}.post_feedforward_layernorm",
            "model.vision_tower.encoder.layers.{kk}.self_attn.q_norm",
            "model.vision_tower.encoder.layers.{kk}.self_attn.k_norm",

            # Mistral3 vision norms
            "model.vision_tower.transformer.layers.{kk}.attention_norm",
            "model.vision_tower.transformer.layers.{kk}.ffn_norm",

            # qwen3 vl
            "model.visual.deepstack_merger_list.{kk}.norm",
            "model.language_model.layers.{kk}.linear_attn.norm",
            "model.layers.{kk}.linear_attn.norm",

            # Nemotron-H
            "model.layers.{kk}.norm",
            "model.layers.{kk}.mixer.norm",

            # LFM2
            "model.layers.{kk}.operator_norm",
            "model.layers.{kk}.ffn_norm",
            "model.layers.{kk}.self_attn.q_layernorm",
            "model.layers.{kk}.self_attn.k_layernorm",

            # DeepSeek-V2 / V3 MLA
            "model.layers.{kk}.self_attn.q_a_layernorm",
            "model.layers.{kk}.self_attn.kv_a_layernorm",
            "model.language_model.layers.{kk}.self_attn.q_a_layernorm",
            "model.language_model.layers.{kk}.self_attn.kv_a_layernorm",

            # Gemma4 per-layer input norm
            "model.language_model.layers.{kk}.post_per_layer_input_norm",
            "model.layers.{kk}.post_per_layer_input_norm",

            # MuseGlimmer vision
            "model.vision_tower.layers.{kk}.norm1",
            "model.vision_tower.layers.{kk}.norm2",

            # Idefics3
            "model.text_model.layers.{kk}.input_layernorm",
            "model.text_model.layers.{kk}.post_attention_layernorm",
            "model.vision_model.encoder.layers.{kk}.layer_norm1",
            "model.vision_model.encoder.layers.{kk}.layer_norm2",
        },
        'vision_layers': {

            # These will be used while converting from vLLM to HF
            "model.vision_model.transformer.layers.{kk}.self_attn.q_proj",
            "model.vision_model.transformer.layers.{kk}.self_attn.k_proj",
            "model.vision_model.transformer.layers.{kk}.self_attn.v_proj",
            "model.vision_model.transformer.layers.{kk}.self_attn.qkv_proj", # for extracting from vLLM
            "model.vision_model.transformer.layers.{kk}.self_attn.o_proj",
            'model.vision_model.global_transformer.layers.{kk}.gate_attn',
            "model.vision_model.transformer.layers.{kk}.input_layernorm",
            "model.vision_model.transformer.layers.{kk}.post_attention_layernorm",
            "model.vision_model.global_transformer.layers.{kk}.input_layernorm",
            "model.vision_model.global_transformer.layers.{kk}.post_attention_layernorm",

            "model.vision_model.transformer.layers.{kk}.mlp.fc1",
            "model.vision_model.transformer.layers.{kk}.mlp.fc2",

            "model.language_model.layers.{kk}.cross_attn.q_proj",
            "model.language_model.layers.{kk}.cross_attn.k_proj",
            "model.language_model.layers.{kk}.cross_attn.v_proj",
            "model.language_model.layers.{kk}.cross_attn.qkv_proj",
            "model.language_model.layers.{kk}.cross_attn.o_proj",
            "model.language_model.layers.{kk}.cross_attn_input_layernorm",
            "model.language_model.layers.{kk}.cross_attn_post_attention_layernorm",

            "model.vision_model.global_transformer.layers.{kk}.self_attn.q_proj",
            "model.vision_model.global_transformer.layers.{kk}.self_attn.k_proj",
            "model.vision_model.global_transformer.layers.{kk}.self_attn.v_proj",
            "model.vision_model.global_transformer.layers.{kk}.self_attn.qkv_proj",
            "model.vision_model.global_transformer.layers.{kk}.self_attn.o_proj",

            "model.vision_model.global_transformer.layers.{kk}.mlp.fc1",
            "model.vision_model.global_transformer.layers.{kk}.mlp.fc2",

            "model.vision_tower.vision_model.encoder.layers.{kk}.self_attn.q_proj",
            "model.vision_tower.vision_model.encoder.layers.{kk}.self_attn.k_proj",
            "model.vision_tower.vision_model.encoder.layers.{kk}.self_attn.v_proj",
            "model.vision_tower.vision_model.encoder.layers.{kk}.self_attn.qkv_proj",
            "model.vision_tower.vision_model.encoder.layers.{kk}.self_attn.out_proj",

            "model.vision_tower.vision_model.encoder.layers.{kk}.mlp.fc1",
            "model.vision_tower.vision_model.encoder.layers.{kk}.mlp.fc2",
            "model.vision_tower.encoder.layers.{kk}.self_attn.q_proj.linear",
            "model.vision_tower.encoder.layers.{kk}.self_attn.k_proj.linear",
            "model.vision_tower.encoder.layers.{kk}.self_attn.v_proj.linear",
            "model.vision_tower.encoder.layers.{kk}.self_attn.o_proj.linear",
            "model.vision_tower.encoder.layers.{kk}.mlp.gate_proj.linear",
            "model.vision_tower.encoder.layers.{kk}.mlp.up_proj.linear",
            "model.vision_tower.encoder.layers.{kk}.mlp.down_proj.linear",

            # qwen2.5_vl style
            "model.visual.blocks.{kk}.attn.qkv",
            "model.visual.blocks.{kk}.attn.proj",

            "model.visual.blocks.{kk}.mlp.gate_up_proj",
            "model.visual.blocks.{kk}.mlp.gate_proj",
            "model.visual.blocks.{kk}.mlp.up_proj",
            "model.visual.blocks.{kk}.mlp.down_proj",

            # Mistral 3
            "model.vision_tower.transformer.layers.{kk}.attention.q_proj",
            "model.vision_tower.transformer.layers.{kk}.attention.k_proj",
            "model.vision_tower.transformer.layers.{kk}.attention.v_proj",
            "model.vision_tower.transformer.layers.{kk}.attention.qkv_proj",
            "model.vision_tower.transformer.layers.{kk}.attention.o_proj",
            "model.vision_tower.transformer.layers.{kk}.feed_forward.gate_up_proj",
            "model.vision_tower.transformer.layers.{kk}.feed_forward.gate_proj",
            "model.vision_tower.transformer.layers.{kk}.feed_forward.up_proj",
            "model.vision_tower.transformer.layers.{kk}.feed_forward.down_proj",

            # qwen 3 vl
            "model.visual.blocks.{kk}.mlp.linear_fc1",
            "model.visual.blocks.{kk}.mlp.linear_fc2",

            # Idefics3
            "model.vision_model.encoder.layers.{kk}.self_attn.q_proj",
            "model.vision_model.encoder.layers.{kk}.self_attn.k_proj",
            "model.vision_model.encoder.layers.{kk}.self_attn.v_proj",
            "model.vision_model.encoder.layers.{kk}.self_attn.qkv_proj",
            "model.vision_model.encoder.layers.{kk}.self_attn.out_proj",
            "model.vision_model.encoder.layers.{kk}.mlp.fc1",
            "model.vision_model.encoder.layers.{kk}.mlp.fc2",

            # MuseGlimmer (filled by _extract_muse_glimmer_vision, not resolved on vLLM)
            "model.vision_tower.layers.{kk}.attn.q_proj",
            "model.vision_tower.layers.{kk}.attn.k_proj",
            "model.vision_tower.layers.{kk}.attn.v_proj",
            "model.vision_tower.layers.{kk}.attn.proj",
            "model.vision_tower.layers.{kk}.mlp.fc1",
            "model.vision_tower.layers.{kk}.mlp.fc2",

        } | {
            # Gemma4 use_clipped_linears (dense E2B / E4B): clamp bounds are checkpoint buffers.
            f"model.vision_tower.encoder.layers.{{kk}}.{proj}.{bound}"
            for proj in (
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            )
            for bound in ("input_min", "input_max", "output_min", "output_max")
        },
        'additional_layers': {
            # Layers that are neither language decoder nor vision transformer layers/blocks: mergers, convertors or
            # bridges in between; preferably iterable layers.

            "model.visual.merger.mlp.{kk}",
            "model.visual.merger.mlp.{kk}",
            'model.language_model.model.layers.{kk}.cross_attn_mlp_gate',
            'model.language_model.model.layers.{kk}.cross_attn_attn_gate',
            'model.vision_model.global_transformer.layers.{kk}.gate_ffn',

            # Mistral3
            "model.multi_modal_projector.patch_merger.merging_layer",
            "model.multi_modal_projector.linear_{kk}",

            # qwen 3 vl
            "model.visual.deepstack_merger_list.{kk}.linear_fc1",
            "model.visual.deepstack_merger_list.{kk}.linear_fc2",

            # Idefics3
            "model.connector.modality_projection.proj",

        },
        "non_layered_components":{
            # Quantization is not handled for these layers yet, but set_additional_modules would process these layers.
            "model.visual.merger.linear_fc1",
            "model.visual.merger.linear_fc2",
            "model.multi_modal_projector",
            "model.language_model.norm",
            'model.vision_model.layernorm_pre',
            'model.vision_model.layernorm_post',
            'model.vision_model.class_embedding',
            "model.visual.norm",
            "model.visual.merger.ln_q",
            "model.visual.patch_embed.proj",
            "model.multi_modal_projector.mm_soft_emb_norm",
            "model.multi_modal_projector.mm_input_projection_weight",
            "model.vision_tower.vision_model.embeddings.patch_embedding",
            "model.vision_tower.vision_model.embeddings.position_embedding",
            "model.vision_tower.vision_model.post_layernorm",
            "model.multi_modal_projector.mm_input_projection_weight",
            "model.vision_model.post_tile_positional_embedding.gate",
            "model.vision_model.gated_positional_embedding.tile_embedding",
            "model.vision_model.pre_tile_positional_embedding.embedding",
            "model.vision_model.gated_positional_embedding",
            "model.vision_model.post_tile_positional_embedding.embedding",
            "model.vision_model.pre_tile_positional_embedding.gate",

            # Mistral3
            "model.vision_tower.patch_positional_embedding",
            "model.vision_tower.patch_conv",
            "model.vision_tower.ln_pre",
            "model.vision_tower.std_bias",
            "model.vision_tower.std_scale",
            "model.vision_tower.patch_embedder.position_embedding_table",
            "model.vision_tower.patch_embedder.input_proj",
            "model.embed_vision.embedding_projection",

            # qwen 3 vl
            "model.visual.pos_embed",
            "model.visual.merger.norm",

            # Gemma4 top-level per-layer-input modules
            "model.language_model.embed_tokens_per_layer",
            "model.language_model.per_layer_model_projection",
            "model.language_model.per_layer_projection_norm",

            # Idefics3
            "model.vision_model.embeddings.patch_embedding",
            "model.vision_model.embeddings.position_embedding",
            "model.vision_model.post_layernorm",
        }
    }

    # Qwen3.8-Flash-Next (qwen4_exp): hyper-connections, PLE, QSA indexer
    from .vllm_qwen4_exp import qwen4_exp_layer_templates
    for key, value in qwen4_exp_layer_templates().items():
        layer_templates[key] |= value

    # Convert sets to sorted lists for deterministic order
    return {key: sorted(list(value)) for key, value in layer_templates.items() if key!='non_layered_components' or return_non_layered}

def get_model_type(config):
    model_type = getattr(config, "model_type", "causal_lm")
    if hasattr(config, "vision_config"):
        # vLLM reports qwen2_5_vl as qwen2_5_vl_text, but vision_config.model_type keeps the real qwen2_5_vl, so prefer the vision_config value.
        model_type = getattr(config.vision_config, "model_type", model_type)
    return model_type

def get_model_layer_counts(config):
    """Layer counts per model type (int for causal_lm, dict for VL models)."""
    model_type = get_model_type(config)
    # get_model_type returns the vision name, so each branch matches both spellings.
    text_config = getattr(config, "text_config", config)
    vision_config = getattr(config, "vision_config", config)

    if model_type in ("mllama", "mllama_vision_model"):
        return {
            "text_layers": getattr(text_config, "num_hidden_layers", 32),
            "vision_layers": getattr(vision_config, "num_hidden_layers", 32),
            "global_layers": getattr(vision_config, "num_global_layers", 8),
        }
    elif model_type == "qwen2_5_vl":
        return {
            "text_layers": getattr(config, "num_hidden_layers", 32),
            "vision_layers": getattr(vision_config, "depth", 32),
        }
    elif model_type in ("qwen3_vl", "qwen3_vl_vision"):
        return {
            "text_layers": getattr(config, "num_hidden_layers", 36),
            "vision_layers": getattr(vision_config, "depth", 27),
            "deepstack_layers": getattr(vision_config, "deepstack_depth", 3),
        }
    elif model_type in ("qwen3_5", "qwen3_5_vision", "qwen3_5_moe", "qwen3_5_moe_vision"):
        return {
            "text_layers": getattr(text_config, "num_hidden_layers", 32),
            "vision_layers": getattr(vision_config, "depth", 27),
        }
    elif model_type in ("gemma4", "gemma4_vision", "gemma4_unified", "gemma4_unified_vision"):
        return {
            "text_layers": getattr(text_config, "num_hidden_layers", 32),
            "vision_layers": getattr(vision_config, "num_hidden_layers", 32),
        }
    elif model_type in ("gemma3", "siglip_vision_model"):
        return {
            "text_layers": getattr(text_config, "num_hidden_layers", 32),
            "vision_layers": getattr(vision_config, "num_hidden_layers", 32),
        }
    elif model_type in ("muse_glimmer", "muse_glimmer_vision"):
        return {
            "text_layers": getattr(text_config, "num_hidden_layers", 52),
            "vision_layers": getattr(vision_config, "num_hidden_layers", 50),
        }
    elif model_type in ("idefics3", "idefics3_vision"):
        return {
            "text_layers": getattr(text_config, "num_hidden_layers", 30),
            "vision_layers": getattr(vision_config, "num_hidden_layers", 12),
        }
    else:
        return getattr(config, "num_hidden_layers", 32)


def _get_nested_attr(obj, attr_path: str):
    parts = attr_path.split(".")
    if parts[0] == "model" and not hasattr(obj, "model"):
        parts = parts[1:]
    cur = obj
    try:
        for part in parts:
            if part.isdigit():
                cur = cur[int(part)]
            else:
                cur = getattr(cur, part)
        return cur
    except (AttributeError, IndexError):
        return None
    return None


_VISION_MODEL_SEGMENT = ".vision_model."


def _vision_tower_is_flat(new_model, parent_path, child, cache):
    """True if the built HF tower owns `child` directly (transformers 5 flat SigLIP), checked on the module, not the version."""
    key = (parent_path, child)
    if key not in cache:
        module = _get_nested_attr(new_model, parent_path)
        cache[key] = (
            isinstance(module, torch.nn.Module)
            and not isinstance(getattr(module, "vision_model", None), torch.nn.Module)
            and hasattr(module, child)
        )
    return cache[key]


def vllm_vision_name_to_hf(name, new_model, cache = None):
    """Map a vLLM vision weight name onto the HF model's layout (drops `.vision_model.` if flat)."""
    if cache is None: cache = {}
    index = name.find(_VISION_MODEL_SEGMENT)
    if index <= 0:
        return name
    parent_path = name[:index]
    rest = name[index + len(_VISION_MODEL_SEGMENT):]
    if _vision_tower_is_flat(new_model, parent_path, rest.split(".", 1)[0], cache):
        return f"{parent_path}.{rest}"
    return name


def align_vision_tower_names(new_model, quant_state_dict, layer_names):
    """Rename vLLM vision keys / layer names to the HF tower layout; returns (state_dict, layer_names, flattened_paths)."""
    from collections import OrderedDict
    cache = {}
    renamed = OrderedDict()
    for key, value in quant_state_dict.items():
        new_key = vllm_vision_name_to_hf(key, new_model, cache)
        if new_key != key and new_key in quant_state_dict:
            raise RuntimeError(
                f"Unsloth: vLLM state dict has both `{key}` and `{new_key}`; cannot map the vision tower."
            )
        renamed[new_key] = value
    layer_names = list(dict.fromkeys(vllm_vision_name_to_hf(name, new_model, cache) for name in layer_names))
    flattened = sorted({parent_path for (parent_path, _), flat in cache.items() if flat})
    return renamed, layer_names, flattened


def vision_tower_census(new_model, reference_model, tower_paths):
    """[(name, problem)] for missing / misshaped / meta params and buffers or self-aliasing modules in the rebuilt towers."""
    problems = []
    for tower_path in tower_paths:
        tower = _get_nested_attr(new_model, tower_path)
        reference = _get_nested_attr(reference_model, tower_path)
        if not isinstance(tower, torch.nn.Module) or not isinstance(reference, torch.nn.Module):
            problems.append((tower_path, "tower module not found"))
            continue
        for module_name, module in tower.named_modules():
            for child_name, child in module._modules.items():
                if child is module:
                    problems.append((f"{tower_path}.{module_name}.{child_name}".replace("..", "."), "module aliases itself"))
        for kind, rebuilt, expected in (
            ("parameter", dict(tower.named_parameters()), dict(reference.named_parameters())),
            ("buffer", dict(tower.named_buffers()), dict(reference.named_buffers())),
        ):
            for name, ref in expected.items():
                full = f"{tower_path}.{name}"
                got = rebuilt.get(name)
                if got is None:
                    problems.append((full, f"{kind} missing"))
                    continue
                # bitsandbytes packs 4-bit weights; the logical shape lives on quant_state
                quant_state = getattr(got, "quant_state", None)
                shape = tuple(getattr(quant_state, "shape", None) or got.shape)
                if shape != tuple(ref.shape):
                    problems.append((full, f"{kind} shape {shape} != {tuple(ref.shape)}"))
                elif got.device.type == "meta":
                    problems.append((full, f"{kind} still on meta"))
            for name in rebuilt.keys() - expected.keys():
                if "scale" in name.rsplit(".", 1)[-1]:
                    continue  # quantized layers add weight_scale / weight_scale_inv
                problems.append((f"{tower_path}.{name}", f"unexpected {kind}"))
    return problems


def vllm_moe_expert_weights(experts, where, config = None, gated = True):
    """A vLLM FusedMoE's (w13, w2) when exactly HF's stacked 16/32-bit expert tensors, else refuse.

    gated = False: non-gated experts (Nemotron-H relu2), where w13 holds only up_proj.
    """
    found = _vllm_moe_routed_weights(experts, where, config, gated)
    w13, w2 = found["w13"], found["w2"]
    for name, value in (("w13", w13), ("w2", w2)):
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise NotImplementedError(
                f"Unsloth: fast_inference cannot rebuild quantized MoE weights ({where} {name} is "
                f"{value.dtype}); load_in_4bit = False does not change a checkpoint's own quantization. "
                "Load the 16-bit (BF16) checkpoint, or set fast_inference = False."
            )
    return w13, w2
pass


# The one FP8 MoE runtime format training can alias: vLLM's Triton experts over canonical [E, 2I, H] / [E, H, I]
# float8_e4m3fn weights with fp32 128x128 block dequant multipliers.
FP8_MOE_SHARED_BLOCK = (128, 128)


def vllm_moe_expert_descriptor(experts, where, config = None):
    """vLLM's finalized routed-expert tensors as a dict HF can alias without copying.

    {"scheme": "16bit" | "fp8_block", "w13", "w2", "w13_scale_inv", "w2_scale_inv", "block_size"}.
    16-bit experts pass the same checks as `vllm_moe_expert_weights`. float8 experts are accepted only for
    vLLM's Triton FP8 MoE kernel with 128x128 fp32 block scales and dynamic activations at TP=1 without EP;
    every other FP8 runtime (per-tensor, static activations, E8M0, FlashInfer / CUTLASS / DeepGEMM / Marlin /
    TRT-LLM repacks, refined or TP-sharded blocks) is refused.
    """
    found = _vllm_moe_routed_weights(experts, where, config)
    w13, w2, routed = found["w13"], found["w2"], found["routed"]
    if w13.dtype in (torch.float16, torch.bfloat16, torch.float32) and w2.dtype == w13.dtype:
        return dict(scheme = "16bit", w13 = w13, w2 = w2, w13_scale_inv = None, w2_scale_inv = None, block_size = None)
    if w13.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            f"Unsloth: fast_inference cannot rebuild quantized MoE weights ({where} w13 is {w13.dtype}, "
            f"w2 is {w2.dtype}); only 16-bit and block FP8 (float8_e4m3fn) experts can be shared. "
            "Load the 16-bit checkpoint or set fast_inference = False."
        )
    w13_scale, w2_scale = _vllm_fp8_moe_contract(routed, w13, w2, where)
    return dict(
        scheme = "fp8_block", w13 = w13, w2 = w2, w13_scale_inv = w13_scale, w2_scale_inv = w2_scale,
        block_size = list(FP8_MOE_SHARED_BLOCK),
    )
pass


def fp8_moe_checkpoint_scheme(config):
    """For a sparse MoE checkpoint quantized to FP8: (shareable, reason). None for any other checkpoint.

    Read from config only, so callers can refuse before vLLM allocates anything; the runtime tensors are
    checked again by `vllm_moe_expert_descriptor` after vLLM processed the weights.
    """
    text_config = getattr(config, "text_config", None) or config
    n_experts = None
    for key in ("num_experts", "num_local_experts", "n_routed_experts"):
        value = getattr(text_config, key, None)
        if isinstance(value, int) and value > 1:
            n_experts = value
            break
    if n_experts is None: return None
    quant = getattr(config, "quantization_config", None) or getattr(text_config, "quantization_config", None)
    if not quant: return None
    if not isinstance(quant, dict):
        quant = quant.to_dict() if hasattr(quant, "to_dict") else dict(vars(quant))
    method = str(quant.get("quant_method", "")).lower()
    is_fp8 = "fp8" in method
    if method == "compressed-tensors":
        is_fp8 = '"num_bits": 8' in str(quant).replace("'", '"') and '"type": "float"' in str(quant).replace("'", '"')
    if method == "modelopt":
        is_fp8 = "FP8" in str(quant.get("quant_algo", "")).upper()
    if not is_fp8: return None
    verdict = _fp8_moe_block_verdict(method, quant, text_config)
    if not verdict[0] and _quant_config_skips_experts(quant):
        # Unquantized experts stay 16-bit in vLLM and are shared like BF16.
        return None
    return verdict
pass


def _quant_config_skips_experts(quant):
    """Whether an FP8 quantization_config leaves routed experts unquantized (skip / ignore lists)."""
    for key in ("modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"):
        for entry in quant.get(key, None) or ():
            if isinstance(entry, str) and re.search(r"(^|[.:*])experts($|[.$*])", entry):
                return True
    return False
pass


def _fp8_moe_block_verdict(method, quant, text_config):
    if method != "fp8":
        return False, f"its {method} FP8 format is not vLLM's block FP8 (quant_method = 'fp8')"
    block = quant.get("weight_block_size", None)
    if block is None or tuple(block) != FP8_MOE_SHARED_BLOCK:
        return False, f"weight_block_size is {block}, not {list(FP8_MOE_SHARED_BLOCK)} (per-tensor FP8 is requantized by vLLM)"
    if quant.get("activation_scheme", "dynamic") != "dynamic":
        return False, f"activation_scheme is {quant.get('activation_scheme')!r}, not 'dynamic'"
    scale_fmt = quant.get("scale_fmt", None)
    if scale_fmt not in (None, "float"):
        return False, f"scale_fmt is {scale_fmt!r} (E8M0 / packed scales), not float32"
    inter = getattr(text_config, "moe_intermediate_size", None) or getattr(text_config, "expert_intermediate_size", None)
    if isinstance(inter, int) and inter % FP8_MOE_SHARED_BLOCK[0] != 0:
        return False, f"moe_intermediate_size {inter} is not a multiple of {FP8_MOE_SHARED_BLOCK[0]}"
    return True, None
pass


def _vllm_fp8_moe_contract(routed, w13, w2, where):
    """(w13_scale_inv, w2_scale_inv) when vLLM's FP8 experts are in the one shareable format, else refuse."""
    def refuse(reason):
        raise NotImplementedError(
            f"Unsloth: fast_inference cannot share vLLM's FP8 MoE experts for {where}: {reason}. "
            "Only block FP8 checkpoints (128x128 fp32 scales, dynamic activations) on vLLM's Triton "
            "FP8 MoE kernel at tensor_parallel_size = 1 can be shared; load the 16-bit (BF16) checkpoint "
            "or set fast_inference = False."
        )
    quant_method = getattr(routed, "quant_method", None)
    quant_method = getattr(quant_method, "old_quant_method", quant_method)  # FusedMoEModularMethod
    if quant_method is None or "Fp8MoEMethod" not in [c.__name__ for c in type(quant_method).__mro__]:
        refuse(f"its quantization method is {type(quant_method).__name__}, not vLLM's Fp8MoEMethod")
    if not getattr(quant_method, "block_quant", False):
        refuse("the checkpoint is per-tensor / per-channel FP8, not block FP8")
    block = getattr(quant_method, "weight_block_size", None)
    if block is None or tuple(block) != FP8_MOE_SHARED_BLOCK:
        refuse(f"weight_block_size is {block}, not {list(FP8_MOE_SHARED_BLOCK)}")
    moe_block = getattr(quant_method, "moe_block_shape", block)
    if moe_block is None or tuple(moe_block) != FP8_MOE_SHARED_BLOCK \
        or getattr(quant_method, "weight_scale_refine", None) is not None:
        refuse(f"vLLM refined the block scales to {moe_block}")
    quant_config = getattr(quant_method, "quant_config", None)
    activation_scheme = getattr(quant_config, "activation_scheme", None)
    if activation_scheme != "dynamic":
        refuse(f"activation_scheme is {activation_scheme!r}, not 'dynamic'")
    backend = getattr(quant_method, "fp8_backend", None)
    backend = getattr(backend, "name", backend)
    experts_cls = getattr(quant_method, "experts_cls", None)
    experts_cls = getattr(experts_cls, "__name__", type(experts_cls).__name__)
    if backend != "TRITON" or experts_cls != "TritonExperts":
        refuse(
            f"vLLM selected the {backend} FP8 MoE backend ({experts_cls}), whose weight layout is not "
            "the checkpoint's; Unsloth asks vLLM for moe_backend = 'triton'"
        )
    moe = getattr(quant_method, "moe", None) or getattr(routed, "moe_config", None)
    parallel = getattr(moe, "moe_parallel_config", None)
    if parallel is None:
        refuse("vLLM's MoE parallel config is unavailable")
    tp, ep = getattr(parallel, "tp_size", 1), getattr(parallel, "ep_size", 1)
    if tp != 1 or ep != 1 or getattr(parallel, "use_ep", False):
        refuse(f"vLLM shards the experts (tp_size = {tp}, ep_size = {ep})")
    if getattr(routed, "w13_bias", None) is not None or getattr(routed, "w2_bias", None) is not None:
        refuse("its experts carry biases, which the FP8Experts training copy cannot hold")
    w13_scale = getattr(routed, "w13_weight_scale_inv", None)
    w2_scale = getattr(routed, "w2_weight_scale_inv", None)
    if w13_scale is None or w2_scale is None:
        refuse("vLLM holds no w13_weight_scale_inv / w2_weight_scale_inv")
    E, two_i, H = w13.shape
    inter = two_i // 2
    bn, bk = FP8_MOE_SHARED_BLOCK
    if inter % bn != 0:
        refuse(f"moe_intermediate_size {inter} is not a multiple of {bn}, so gate and up share scale blocks")
    cdiv = lambda a, b: (a + b - 1) // b
    for name, weight, scale in (("w13", w13, w13_scale), ("w2", w2, w2_scale)):
        expected = (weight.shape[0], cdiv(weight.shape[1], bn), cdiv(weight.shape[2], bk))
        if scale.dtype != torch.float32:
            refuse(f"{name} scales are {scale.dtype}, not float32 (E8M0 / packed scales are not shareable)")
        if tuple(scale.shape) != expected:
            refuse(f"{name} scale grid is {tuple(scale.shape)}, expected {expected}")
        if not weight.is_contiguous() or not scale.is_contiguous():
            refuse(f"{name} is not stored contiguously")
    return w13_scale, w2_scale
pass


def _vllm_moe_local_expert_count(routed, n_experts, where):
    """Experts this engine holds: all, or under expert parallel this rank's contiguous block (the split Unsloth shares)."""
    manager = getattr(routed, "expert_map_manager", None)
    use_ep = bool(getattr(manager, "use_ep", False)) or bool(getattr(routed, "use_ep", False))
    if not use_ep:
        return n_experts
    ep_size, ep_rank = getattr(manager, "ep_size", None), getattr(manager, "ep_rank", None)
    local = getattr(routed, "local_num_experts", None)
    expert_map = getattr(routed, "_expert_map", None)
    ok = (
        isinstance(ep_size, int) and isinstance(ep_rank, int) and isinstance(local, int)
        and ep_size > 1 and n_experts % ep_size == 0 and local == n_experts // ep_size
        and getattr(routed, "global_num_experts", n_experts) == n_experts
        and str(getattr(routed, "expert_placement_strategy", "linear")) == "linear"
        and isinstance(expert_map, torch.Tensor) and expert_map.numel() == n_experts
    )
    if ok:
        want = torch.full((n_experts,), -1, dtype = torch.int64)
        want[ep_rank * local : (ep_rank + 1) * local] = torch.arange(local)
        ok = torch.equal(expert_map.detach().to("cpu", torch.int64), want)
    if not ok:
        raise NotImplementedError(
            f"Unsloth: vLLM's expert parallel layout of {where} (ep size {ep_size}, rank {ep_rank}, {local} of "
            f"{n_experts} experts, placement {getattr(routed, 'expert_placement_strategy', None)}) is not the "
            "contiguous split Unsloth's expert parallel uses; set fast_inference = False."
        )
    return local
pass


def _vllm_moe_routed_weights(experts, where, config = None, gated = True):
    """Shape / backend checks shared by every scheme. Only TRITON / BATCHED_TRITON keep HF's layout for
    16-bit experts; some rewrites keep the shape (TRT-LLM padding, AITER)."""
    experts = getattr(experts, "base_layer", experts)  # FusedMoEWithLoRA under enable_lora
    routed = getattr(experts, "routed_experts", experts)  # vLLM >= 0.24: MoERunner.routed_experts
    trtllm = _find_trtllm_moe_kernel(experts, routed)
    if trtllm is not None:
        raise NotImplementedError(
            f"Unsloth: vLLM runs {where}'s experts with {trtllm}, whose tiled TRT-LLM layout cannot be "
            "shared with training. Upgrade unsloth_zoo (pip install --upgrade unsloth_zoo) or set "
            "fast_inference = False."
        )
    w13 = getattr(routed, "w13_weight", None)
    w2  = getattr(routed, "w2_weight",  None)
    if w13 is None or w2 is None:
        raise NotImplementedError(
            f"Unsloth: fast_inference cannot find stacked MoE expert weights (w13_weight / w2_weight) "
            f"for {where}; set fast_inference = False."
        )
    quant_method = getattr(routed, "quant_method", None)
    quant_method = getattr(quant_method, "old_quant_method", quant_method)  # FusedMoEModularMethod
    backend = getattr(quant_method, "unquantized_backend", None)
    backend = getattr(backend, "name", backend)
    if backend is None:
        # vLLM < 0.15 has no backend field; these flags are what rewrote the experts there.
        if getattr(quant_method, "rocm_aiter_moe_enabled", False): backend = "AITER"
        elif getattr(quant_method, "flashinfer_cutlass_moe_enabled", False): backend = "FLASHINFER_CUTLASS"
    expected = None
    if config is not None:
        n_experts = getattr(config, "num_experts", None) or getattr(config, "num_local_experts", None)
        inter = getattr(config, "moe_intermediate_size", None) or getattr(config, "expert_intermediate_size", None)
        # Latent MoE (Nemotron-3 Super / Ultra) runs the experts at moe_latent_size
        hidden = getattr(config, "moe_latent_size", None) or getattr(config, "hidden_size", None)
        if isinstance(n_experts, int) and isinstance(inter, int) and isinstance(hidden, int):
            n_experts = _vllm_moe_local_expert_count(routed, n_experts, where)
            expected = (n_experts, (2 if gated else 1) * inter, hidden)
    if backend not in (None, "TRITON", "BATCHED_TRITON") or w13.dim() != 3 or w2.dim() != 3 \
        or w13.shape[0] != w2.shape[0] \
        or w13.shape[1] != (2 if gated else 1) * w2.shape[2] or w13.shape[2] != w2.shape[1] \
        or (expected is not None and tuple(w13.shape) != expected):
        raise NotImplementedError(
            f"Unsloth: fast_inference cannot rebuild MoE experts from vLLM's {backend} layout "
            f"(w13 {tuple(w13.shape)}, w2 {tuple(w2.shape)}); set fast_inference = False."
        )
    return dict(w13 = w13, w2 = w2, routed = routed)
pass


def _is_trtllm_moe_name(name):
    name = name.lower().replace("_", "")
    return "trtllm" in name and ("expert" in name or "moe" in name)
pass


def _find_trtllm_moe_kernel(*roots, max_depth = 4, max_visits = 512):
    """Name of a TRT-LLM experts class reachable by attribute walk (holders move across vLLM versions), else None."""
    seen, frontier = set(), [(r, 0) for r in roots if r is not None]
    while frontier and len(seen) < max_visits:
        obj, depth = frontier.pop(0)
        if id(obj) in seen: continue
        seen.add(id(obj))
        cls = obj if isinstance(obj, type) else type(obj)
        if _is_trtllm_moe_name(cls.__name__):
            return cls.__name__
        if isinstance(obj, type) or depth >= max_depth: continue
        try: children = list(vars(obj).values())
        except TypeError: continue
        if isinstance(obj, torch.nn.Module):
            children += list(obj._modules.values())
        for child in children:
            if child is None or isinstance(child, (torch.Tensor, str, bytes, int, float, bool, dict, list, tuple, set)):
                continue
            if isinstance(child, type) or hasattr(child, "__dict__"):
                frontier.append((child, depth + 1))
    return None
pass


def _resolve_safetensors_index(model_path, revision = None, cache_dir = None):
    """{tensor name: local file} for a local dir or an already downloaded Hub repo, else None."""
    import json
    def read(get):
        index = get("model.safetensors.index.json")
        if index is not None:
            with open(index) as f: weight_map = json.load(f)["weight_map"]
            files = {name: get(name) for name in set(weight_map.values())}
            if any(v is None for v in files.values()): return None
            return {k: files[v] for k, v in weight_map.items()}
        single = get("model.safetensors")
        if single is None: return None
        from safetensors import safe_open
        with safe_open(single, framework = "pt") as f:
            return {k: single for k in f.keys()}
    if model_path is None: return None
    model_path = str(model_path)
    if os.path.isdir(model_path):
        def get(name):
            path = os.path.join(model_path, name)
            return path if os.path.isfile(path) else None
        return read(get)
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return None
    def get(name):
        try:
            return hf_hub_download(model_path, name, revision = revision, cache_dir = cache_dir, local_files_only = True)
        except Exception:
            return None
    return read(get)
pass


def _checkpoint_key(weight_map, key):
    if key in weight_map: return key
    tail = key[key.find("layers."):] if "layers." in key else key
    matches = [k for k in weight_map if k.endswith("." + tail) and not k.startswith("mtp.")]
    return matches[0] if len(matches) == 1 else None
pass


def verify_vllm_moe_experts_match_checkpoint(state_dict, model_path, revision = None, cache_dir = None):
    """Few expert rows vs the checkpoint (vLLM >= 0.31 tiles in place); True = verified, None = nothing comparable."""
    w13_key = next((k for k in state_dict if k.endswith(".experts.gate_up_proj")), None)
    if w13_key is None: return None
    w2_key = w13_key[: -len("gate_up_proj")] + "down_proj"
    w13, w2 = state_dict[w13_key], state_dict.get(w2_key)
    if w2 is None or w13.dim() != 3 or w2.dim() != 3: return None
    try:
        weight_map = _resolve_safetensors_index(model_path, revision, cache_dir)
    except Exception as e:
        logger.info(f"Unsloth: cannot read the checkpoint to verify MoE experts: {e}")
        return None
    if weight_map is None: return None
    E, M, H = w13.shape
    I = M // 2
    e = E - 1
    from safetensors import safe_open
    def rows(key, value, idx):
        ckpt_key = _checkpoint_key(weight_map, key)
        if ckpt_key is None: return "skip"
        with safe_open(weight_map[ckpt_key], framework = "pt") as f:
            sl = f.get_slice(ckpt_key)
            shape = tuple(sl.get_shape())
            if shape == tuple(value.shape):
                ref = torch.stack([sl[e, r:r + 1, :][0] for r in idx])
            elif shape == (value.shape[0], value.shape[2], value.shape[1]):
                ref = torch.stack([sl[e, :, r:r + 1][:, 0] for r in idx])
            else:
                return "skip"
        if not ref.is_floating_point(): return "skip"
        got = value[e, list(idx), :].float().cpu()
        return torch.equal(got, ref.to(value.dtype).float())
    results = (
        rows(w13_key, w13, (0, 1, I - 1, I, M - 1)),
        rows(w2_key,  w2,  (0, 1, w2.shape[1] // 2, w2.shape[1] - 1)),
    )
    if any(r is False for r in results):
        raise RuntimeError(
            f"Unsloth: vLLM's MoE expert weights for {w13_key} do not match the checkpoint, so vLLM "
            "stored them in a kernel-specific (e.g. TRT-LLM tiled) layout that training cannot share. "
            "Upgrade unsloth_zoo (pip install --upgrade unsloth_zoo) or set fast_inference = False."
        )
    return True if all(r is True for r in results) else None
pass


def extract_moe_layers(
    moe_block, prefix, state_dict, quant_state_dict, get_state_dict, router = None, config = None,
):
    """Alias a vLLM sparse MoE block's weights onto HF names. Gemma-4 passes its router (MoE beside the MLP)."""
    def store(name, value):
        state_dict[name] = value
        quant_state_dict[name] = value

    # Store the router WEIGHT: a bare "...mlp.gate" rebuilds HF's TopKRouter as a Linear.
    gate = getattr(moe_block, "gate", None)
    if gate is not None:
        gate_weight = getattr(getattr(gate, "base_layer", gate), "weight", None)
        if gate_weight is not None:
            store(f"{prefix}.gate.weight", gate_weight.data)
        # DeepSeek-V3 noaux_tc router bias (an HF buffer, a float32 vLLM parameter)
        bias = getattr(gate, "e_score_correction_bias", None)
        if bias is not None:
            store(f"{prefix}.gate.e_score_correction_bias", bias.data)

    shared_expert_gate = getattr(moe_block, "shared_expert_gate", None)
    if shared_expert_gate is not None:
        get_state_dict(f"{prefix}.shared_expert_gate", 0, state_dict, shared_expert_gate, slice_weights = False)

    # vLLM moves Gemma-4's per_expert_scale onto the MoE block; HF keeps it under router.
    if router is not None:
        if hasattr(router, "proj"):
            get_state_dict(f"{prefix}.router.proj", 0, state_dict, router.proj, slice_weights = False)
        router_scale = getattr(router, "scale", None)
        if router_scale is not None:
            store(f"{prefix}.router.scale", router_scale.data)
        per_expert_scale = getattr(moe_block, "per_expert_scale", None)
        if per_expert_scale is None:
            per_expert_scale = getattr(router, "per_expert_scale", None)
        if per_expert_scale is not None:
            store(f"{prefix}.router.per_expert_scale", per_expert_scale.data)

    shared_expert = getattr(moe_block, "shared_expert", None)
    if shared_expert is not None and hasattr(shared_expert, "gate_up_proj"):
        get_state_dict(f"{prefix}.shared_expert.gate_proj", 0, state_dict, shared_expert.gate_up_proj)
        get_state_dict(f"{prefix}.shared_expert.up_proj",   1, state_dict, shared_expert.gate_up_proj)
        get_state_dict(f"{prefix}.shared_expert.down_proj", 0, state_dict, shared_expert.down_proj, slice_weights = False)

    # DeepSeek-V2 / V3: shared_experts (plural) is a gated MLP with a fused gate_up_proj
    shared_experts = getattr(moe_block, "shared_experts", None)
    if shared_experts is not None and hasattr(shared_experts, "gate_up_proj"):
        get_state_dict(f"{prefix}.shared_experts.gate_proj", 0, state_dict, shared_experts.gate_up_proj)
        get_state_dict(f"{prefix}.shared_experts.up_proj",   1, state_dict, shared_experts.gate_up_proj)
        get_state_dict(f"{prefix}.shared_experts.down_proj", 0, state_dict, shared_experts.down_proj, slice_weights = False)
    elif getattr(moe_block, "is_fused_shared_expert_enabled", False):
        raise NotImplementedError(
            f"Unsloth: vLLM fused {prefix}'s shared experts into the routed experts (ROCm AITER), so "
            "fast_inference cannot share them with training; "
            "set fast_inference = False."
        )

    experts = getattr(moe_block, "experts", None)
    if experts is None: return
    found = vllm_moe_expert_descriptor(experts, prefix, config)
    for key, name in (("w13", "gate_up_proj"), ("w2", "down_proj")):
        found[key].requires_grad_(False)
        store(f"{prefix}.experts.{name}", found[key].data)
        scale = found[f"{key}_scale_inv"]
        if scale is not None:
            scale.requires_grad_(False)
            store(f"{prefix}.experts.{name}_scale_inv", scale.data)
pass


def extract_nemotron_h_mixer(mixer, prefix, state_dict, quant_state_dict, get_state_dict, config = None):
    """Alias one vLLM Nemotron-H mixer (Mamba-2, attention, MLP or MoE) onto HF names; layouts match HF at TP = 1."""
    def store(name, value):
        state_dict[name] = value
        quant_state_dict[name] = value

    if hasattr(mixer, "A"):
        # in_proj / conv1d stay fused as in HF (conv1d already [C, 1, K]); mixer.norm comes via layernorms
        for name in ("in_proj", "conv1d", "out_proj"):
            get_state_dict(f"{prefix}.{name}", 0, state_dict, getattr(mixer, name), slice_weights = False)
        # vLLM loads A = -exp(A_log) in float32, so A_log is a (num_heads,) copy
        store(f"{prefix}.A_log", torch.log(-mixer.A.data.float()))
        store(f"{prefix}.D", mixer.D.data)
        store(f"{prefix}.dt_bias", mixer.dt_bias.data)
    elif hasattr(mixer, "qkv_proj"):
        get_state_dict(f"{prefix}.q_proj", 0, state_dict, mixer.qkv_proj)
        get_state_dict(f"{prefix}.k_proj", 1, state_dict, mixer.qkv_proj)
        get_state_dict(f"{prefix}.v_proj", 2, state_dict, mixer.qkv_proj)
        get_state_dict(f"{prefix}.o_proj", 0, state_dict, mixer.o_proj)
    elif hasattr(mixer, "experts"):
        gate = getattr(mixer.gate, "base_layer", mixer.gate)
        store(f"{prefix}.gate.weight", gate.weight.data)
        store(f"{prefix}.gate.e_score_correction_bias", mixer.gate.e_score_correction_bias.data)
        if mixer.shared_experts is not None:
            for name in ("up_proj", "down_proj"):
                get_state_dict(f"{prefix}.shared_experts.{name}", 0, state_dict, getattr(mixer.shared_experts, name), slice_weights = False)
        for name in ("fc1_latent_proj", "fc2_latent_proj"):
            if getattr(mixer, name, None) is not None:
                get_state_dict(f"{prefix}.{name}", 0, state_dict, getattr(mixer, name), slice_weights = False)
        w13, w2 = vllm_moe_expert_weights(mixer.experts, prefix, config, gated = False)
        w13.requires_grad_(False)
        w2 .requires_grad_(False)
        store(f"{prefix}.experts.up_proj",   w13.data)
        store(f"{prefix}.experts.down_proj", w2 .data)
    else:
        for name in ("up_proj", "down_proj"):
            get_state_dict(f"{prefix}.{name}", 0, state_dict, getattr(mixer, name), slice_weights = False)
pass


def _dequantize_bnb_shards(raw_weight, weight, quant_states, total_rows):
    """Dense rows of a vLLM in-flight BnB weight: each loaded shard is packed at
    `bnb_shard_offsets` with its own quant state, and the shards need not match the
    module's output_sizes (vLLM loads HF in_proj_qkv as one shard). None if not that layout."""
    offsets = getattr(raw_weight, "bnb_shard_offsets", getattr(weight, "bnb_shard_offsets", None))
    if not isinstance(quant_states, dict) or offsets is None or len(quant_states) == 0:
        return None
    if len(offsets) != len(quant_states) + 1:
        return None
    from bitsandbytes.functional import dequantize_4bit
    # Extraction runs under vLLM's inference_mode; the dense copy is a training weight.
    with torch.inference_mode(False), torch.no_grad():
        parts = [
            dequantize_4bit(weight[offsets[i]:offsets[i + 1]], quant_state = quant_states[i])
            for i in range(len(quant_states))
        ]
        full = torch.cat(parts, dim = 0)
    if total_rows is not None and full.shape[0] != total_rows:
        return None
    return full


def _gdn_is_qwen3_next_layout(gdn):
    """Qwen3-Next keeps in_proj_qkvz / in_proj_ba fused and interleaved per key head group, as HF does."""
    interleaved = getattr(gdn, "gqa_interleaved_layout", None)  # vLLM >= 0.19
    if interleaved is not None:
        return bool(interleaved)
    return type(gdn).__name__ == "Qwen3NextGatedDeltaNet"  # older vLLM: Qwen3.5 subclasses it under its own name
pass


def extract_gdn_layers(gdn_module, prefix, state_dict, quant_state_dict, get_state_dict):
    gdn = gdn_module

    def _unwrap(v):
        return getattr(v, "data", v)

    def store(name, value):
        state_dict[name] = value
        quant_state_dict[name] = value

    def _store_quant_state(name, quant_state):
        if quant_state is None:
            return
        quant_state_dict[f"{name}.weight.quant_state"] = quant_state
        try:
            for k, v in quant_state.as_dict(packed=True).items():
                state_dict[f"{name}.weight.{k}"] = v
        except Exception as e:
            logger.warning(f"Unsloth: could not expand quant_state for {name}: {e}")

    if hasattr(gdn, "in_proj_qkvz") and _gdn_is_qwen3_next_layout(gdn):
        # Alias whole: splitting breaks the per group interleave.
        for name in ("in_proj_qkvz", "in_proj_ba"):
            layer = getattr(gdn, name)
            layer = getattr(layer, "base_layer", layer)
            raw_weight = layer.weight
            weight = _unwrap(raw_weight)
            scale = getattr(layer, "weight_scale", None)
            if (
                weight.dtype == torch.float8_e4m3fn and scale is not None and scale.ndim == 2 and scale.shape[1] == 1
                and not isinstance(getattr(layer, "weight_block_size", None), (list, tuple))
            ):
                # Row FP8: vLLM keeps the weight as (in, out); HF wants (out, in), as get_state_dict hands it over.
                weight = weight.T
            store(f"{prefix}.{name}.weight", weight)
            qs = getattr(raw_weight, "bnb_quant_state", None)
            if isinstance(qs, dict):
                if len(qs) != 1:
                    raise NotImplementedError(
                        f"Unsloth: fast_inference cannot rebuild {prefix}.{name} from {len(qs)} BnB shards; "
                        "set fast_inference = False."
                    )
                _store_quant_state(f"{prefix}.{name}", next(iter(qs.values())))
            for scale_attr in ("weight_scale", "weight_scale_inv"):
                if _unwrap(raw_weight).dtype == torch.float8_e4m3fn and hasattr(layer, scale_attr):
                    store(f"{prefix}.{name}.{scale_attr}", _unwrap(getattr(layer, scale_attr)))
                    break
        store(f"{prefix}.conv1d.weight", gdn.conv1d.weight.data)
        store(f"{prefix}.dt_bias", gdn.dt_bias.data)
        store(f"{prefix}.A_log", gdn.A_log.data)
        if hasattr(gdn, "norm") and hasattr(gdn.norm, "weight"):
            store(f"{prefix}.norm.weight", gdn.norm.weight.data)
        get_state_dict(f"{prefix}.out_proj", 0, state_dict, gdn.out_proj)
        return

    if hasattr(gdn, "in_proj_qkvz"):
        proj = getattr(gdn.in_proj_qkvz, "base_layer", gdn.in_proj_qkvz)
        raw_weight = proj.weight
        weight = _unwrap(raw_weight)

        output_sizes = getattr(proj, "output_sizes", None)
        if output_sizes is None:
            key_dim = getattr(gdn, "key_dim", None)
            value_dim = getattr(gdn, "value_dim", None)
            if key_dim is None or value_dim is None:
                raise RuntimeError(
                    "Unsloth: cannot infer GDN in_proj_qkvz shards without "
                    "proj.output_sizes or gdn.key_dim / gdn.value_dim"
                )
            output_sizes = [key_dim, key_dim, value_dim, value_dim]
        output_sizes = list(output_sizes)
        offsets = [0]
        for s in output_sizes:
            offsets.append(offsets[-1] + s)
        if len(offsets) < 5:
            raise RuntimeError(
                f"Unsloth: GDN in_proj_qkvz expected 4 shards (q,k,v,z); got sizes={output_sizes}"
            )

        qkv_weight = weight[offsets[0]:offsets[3]]
        z_weight = weight[offsets[3]:offsets[4]]

        qs_attr = getattr(raw_weight, "bnb_quant_state", getattr(weight, "bnb_quant_state", None))
        qkv_states = [qs_attr.get(i) for i in (0, 1, 2)] if isinstance(qs_attr, dict) else [None, None, None]

        fused_full_qs = None
        if isinstance(qs_attr, dict) and sum(qs is not None for qs in qkv_states) == 1:
            for qs in qkv_states:
                if qs is None:
                    continue
                qs_shape = getattr(qs, "shape", None)
                if qs_shape is not None and qs_shape[0] == offsets[4]:
                    fused_full_qs = qs
                break

        full = _dequantize_bnb_shards(raw_weight, weight, qs_attr, offsets[4])
        if full is not None:
            store(f"{prefix}.in_proj_qkv.weight", full[offsets[0]:offsets[3]])
            store(f"{prefix}.in_proj_z.weight", full[offsets[3]:offsets[4]])
        elif fused_full_qs is not None:
            try:
                from bitsandbytes.functional import dequantize_4bit
            except Exception:
                raise RuntimeError(
                    "Unsloth: prequantized BnB Qwen3.5 GDN requires bitsandbytes for fused in_proj_qkvz reconstruction."
                )
            full = dequantize_4bit(weight, quant_state=fused_full_qs)
            store(f"{prefix}.in_proj_qkv.weight", full[offsets[0]:offsets[3]])
            store(f"{prefix}.in_proj_z.weight", full[offsets[3]:offsets[4]])
        elif sum(qs is not None for qs in qkv_states) > 1:
            try:
                from bitsandbytes.functional import dequantize_4bit
            except Exception:
                raise RuntimeError(
                    "Unsloth: prequantized BnB Qwen3.5 GDN requires bitsandbytes for fused in_proj_qkv reconstruction."
                )
            parts = []
            for i, qs in enumerate(qkv_states):
                shard = weight[offsets[i]:offsets[i + 1]]
                parts.append(dequantize_4bit(shard, quant_state=qs) if qs is not None else shard)
            store(f"{prefix}.in_proj_qkv.weight", torch.cat(parts, dim=0))
            z_qs = qs_attr.get(3) if isinstance(qs_attr, dict) else None
            if z_qs is not None:
                store(f"{prefix}.in_proj_z.weight", dequantize_4bit(z_weight, quant_state=z_qs))
            else:
                store(f"{prefix}.in_proj_z.weight", z_weight)
        else:
            store(f"{prefix}.in_proj_qkv.weight", qkv_weight)
            store(f"{prefix}.in_proj_z.weight", z_weight)
            if isinstance(qs_attr, dict):
                _store_quant_state(f"{prefix}.in_proj_qkv", qkv_states[0])
                _store_quant_state(f"{prefix}.in_proj_z", qs_attr.get(3))

        if weight.dtype == torch.float8_e4m3fn:
            scale_attr = None
            if hasattr(proj, "weight_scale"):
                scale_attr = "weight_scale"
            elif hasattr(proj, "weight_scale_inv"):
                scale_attr = "weight_scale_inv"
            ws = _unwrap(getattr(proj, scale_attr)) if scale_attr is not None else None
            if ws is not None:
                if ws.ndim == 2 and ws.shape[1] > 1:
                    block_size = proj.weight_block_size[0]
                    scale_offsets = [x // block_size for x in offsets]
                    qkv_scale = ws[scale_offsets[0]:scale_offsets[3]]
                    z_scale = ws[scale_offsets[3]:scale_offsets[4]]
                else:
                    qkv_scale = ws[offsets[0]:offsets[3]]
                    z_scale = ws[offsets[3]:offsets[4]]
                store(f"{prefix}.in_proj_qkv.{scale_attr}", qkv_scale)
                store(f"{prefix}.in_proj_z.{scale_attr}", z_scale)
    else:
        get_state_dict(f"{prefix}.in_proj_qkv", 0, state_dict, gdn.in_proj_qkv, slice_weights=False)
        get_state_dict(f"{prefix}.in_proj_z", 0, state_dict, gdn.in_proj_z, slice_weights=False)

    ba_layer = getattr(gdn.in_proj_ba, "base_layer", gdn.in_proj_ba)
    raw_ba_weight = ba_layer.weight
    ba_weight = _unwrap(raw_ba_weight)
    mid = ba_weight.shape[0] // 2

    ba_qs = getattr(raw_ba_weight, "bnb_quant_state", getattr(ba_weight, "bnb_quant_state", None))
    ba_states = [ba_qs.get(i) for i in (0, 1)] if isinstance(ba_qs, dict) else [None, None]
    full_ba = _dequantize_bnb_shards(raw_ba_weight, ba_weight, ba_qs, None)
    if full_ba is not None:
        full_mid = full_ba.shape[0] // 2
        store(f"{prefix}.in_proj_b.weight", full_ba[:full_mid])
        store(f"{prefix}.in_proj_a.weight", full_ba[full_mid:])
    elif isinstance(ba_qs, dict) and ba_states[0] is not None and ba_states[1] is None:
        try:
            from bitsandbytes.functional import dequantize_4bit
        except Exception:
            raise RuntimeError(
                "Unsloth: prequantized BnB Qwen3.5 GDN requires bitsandbytes for in_proj_ba split."
            )
        full = dequantize_4bit(ba_weight, quant_state=ba_states[0])
        full_mid = full.shape[0] // 2
        store(f"{prefix}.in_proj_b.weight", full[:full_mid])
        store(f"{prefix}.in_proj_a.weight", full[full_mid:])
    else:
        store(f"{prefix}.in_proj_b.weight", ba_weight[:mid])
        store(f"{prefix}.in_proj_a.weight", ba_weight[mid:])
        if isinstance(ba_qs, dict):
            _store_quant_state(f"{prefix}.in_proj_b", ba_states[0])
            _store_quant_state(f"{prefix}.in_proj_a", ba_states[1])

    if ba_weight.dtype == torch.float8_e4m3fn:
        scale_attr = None
        if hasattr(ba_layer, "weight_scale"):
            scale_attr = "weight_scale"
        elif hasattr(ba_layer, "weight_scale_inv"):
            scale_attr = "weight_scale_inv"
        ws = _unwrap(getattr(ba_layer, scale_attr)) if scale_attr is not None else None
        if ws is not None:
            if ws.ndim == 2 and ws.shape[1] > 1:
                block_size = ba_layer.weight_block_size[0]
                scale_mid = mid // block_size
                b_scale = ws[:scale_mid]
                a_scale = ws[scale_mid:]
            else:
                b_scale = ws[:mid]
                a_scale = ws[mid:]
            store(f"{prefix}.in_proj_b.{scale_attr}", b_scale)
            store(f"{prefix}.in_proj_a.{scale_attr}", a_scale)

    store(f"{prefix}.conv1d.weight", gdn.conv1d.weight.data)
    store(f"{prefix}.dt_bias", gdn.dt_bias.data)
    store(f"{prefix}.A_log", gdn.A_log.data)

    if hasattr(gdn, "norm") and hasattr(gdn.norm, "weight"):
        store(f"{prefix}.norm.weight", gdn.norm.weight.data)

    get_state_dict(f"{prefix}.out_proj", 0, state_dict, gdn.out_proj)
pass


def extract_vision_layers(vllm_internals, state_dict, quant_state_dict, get_state_dict):
    """Extract vision layers via the model-specific layer config."""
    model_type = get_model_type(vllm_internals.config)
    if model_type in ("muse_glimmer", "muse_glimmer_vision"):
        # vLLM's root keeps the text model at .model, so the generic "model.layers.*" templates
        # would match text norms under the wrong prefix; every vision name differs anyway.
        return _extract_muse_glimmer_vision(vllm_internals, state_dict, quant_state_dict, get_state_dict)
    layer_config = get_model_layer_config()

    all_layered_templates = (
        layer_config.get('vision_layers', []) +
        layer_config.get('layernorms', []) +
        layer_config.get('additional_layers', [])
    )

    layer_counts = get_model_layer_counts(vllm_internals.config)
    num_layers_to_iterate = max(layer_counts.values()) if isinstance(layer_counts, dict) else layer_counts

    # Process layered components
    for kk in range(num_layers_to_iterate):
        for layer_template in all_layered_templates:
            layer_path = layer_template.format(kk=kk)
            layer_module = _get_nested_attr(vllm_internals, layer_path)

            if 'language_model.model' in layer_path:
                # vLLM uses language_model.model.layers; HF uses language_model.layers
                layer_path = layer_path.replace('language_model.model', 'language_model')


            if isinstance(layer_module, torch.Tensor) and layer_path.endswith(_CLAMP_BOUND_SUFFIXES):
                # Gemma4 clipped-linear bounds (*_proj.input_min ...); other tensors keep the old path.
                state_dict[f"{layer_path}"] = layer_module.data
                quant_state_dict[f"{layer_path}"] = state_dict[f"{layer_path}"]
            elif layer_module is not None:
                if "qkv" in layer_path:
                    if model_type in QWEN_VL_MERGED_QKV_TYPES:
                        # HF keeps merged qkv for these (qwen-2.5-vl, qwen-3-vl)
                        get_state_dict(layer_path, 0, state_dict, layer_module, slice_weights=False)
                    else:
                         get_state_dict(f"{layer_path.replace('qkv_proj', 'q_proj')}", 0, state_dict, layer_module)
                         get_state_dict(f"{layer_path.replace('qkv_proj', 'k_proj')}", 1, state_dict, layer_module)
                         get_state_dict(f"{layer_path.replace('qkv_proj', 'v_proj')}", 2, state_dict, layer_module)
                elif "gate_up_proj" in layer_path:
                    # vLLM merged gate and up proj for qwen vl; split them back.
                    # https://github.com/jeejeelee/vllm/commit/a71e4765cc0c1534f2a8891aaf628e1751f6df07
                    get_state_dict(f"{layer_path.replace('gate_up_proj','gate_proj')}", 0, state_dict, layer_module)
                    get_state_dict(f"{layer_path.replace('gate_up_proj','up_proj')}", 1, state_dict, layer_module)
                elif "fc" in layer_path or "proj" in layer_path:
                    get_state_dict(layer_path, 0, state_dict, layer_module)
                else: # Handle other layers, especially layernorms
                    if isinstance(layer_module, torch.nn.Module):
                        if hasattr(layer_module, 'weight'):
                            get_state_dict(layer_path, 0, state_dict, layer_module)
                    elif isinstance(layer_module, torch.Tensor):
                        state_dict[f"{layer_path}"] = layer_module.data
                        quant_state_dict[f"{layer_path}"] = state_dict[f"{layer_path}"]
                    else:
                        print(f"Unsloth: Skipping layer '{layer_path}' of unexpected type: {type(layer_module)}")

    # Extract non-layered vision components
    non_layered_components = layer_config.get('non_layered_components', [])
    for component_path in non_layered_components:
        component = _get_nested_attr(vllm_internals, component_path)

        if component is not None:
            if hasattr(component, 'weight'):
                get_state_dict(component_path, 0, state_dict, component)
            elif isinstance(component, torch.Tensor):
                state_dict[component_path] = component.data
                quant_state_dict[component_path] = component.data
            elif isinstance(component, torch.nn.Module):
                for param_name, param in component.named_parameters():
                    # Skip params extracted separately
                    if param_name.replace('.weight', '') in non_layered_components: continue
                    full_param_path = f"{component_path}.{param_name}"
                    if hasattr(param, 'weight'):
                        get_state_dict(full_param_path, 0, state_dict, param)
                    elif hasattr(param, 'data'):
                        state_dict[full_param_path] = param.data
                        quant_state_dict[full_param_path] = param.data
            else:
                print(f"Unsloth: Skipping non-layered component '{component_path}' of unexpected type: {type(component)}")

    # for mllama. vLLM uses ColumnParallelConv2dPatch which has _linear.weight of shape torch.Size([1280, 588])
    # hf expects patch_embedding.weight of shape torch.Size([1280, 3, 14, 14])
    path = "model.vision_model.patch_embedding"
    component = _get_nested_attr(vllm_internals, path)
    if component is not None:
        weight = component._linear.weight
        state_dict[f'{path}.weight'] = weight.reshape(weight.shape[0], 3, 14, 14)
        quant_state_dict[f'{path}.weight'] = state_dict[f'{path}.weight']

    # for qwen3 vl, only needed in specific vllm which had this PR which uses Linear instead of Conv3d
    # https://github.com/vllm-project/vllm/pull/27418
    path = "model.visual.patch_embed.proj"
    vision_config = vllm_internals.config.vision_config
    component = _get_nested_attr(vllm_internals, path)
    if component is not None:
        weight = component.weight
        state_dict[f'{path}.weight'] = weight.reshape(vision_config.hidden_size, vision_config.in_channels, vision_config.temporal_patch_size, vision_config.patch_size, vision_config.patch_size)
        quant_state_dict[f'{path}.weight'] = state_dict[f'{path}.weight']

    if model_type in ("gemma4_unified", "gemma4_unified_vision"):
        _extract_gemma4_unified_vision(vllm_internals, state_dict, quant_state_dict, get_state_dict)
pass


def _store_vision_module(vllm_module, hf_name, state_dict, quant_state_dict, get_state_dict, kk = 0):
    if vllm_module is None:
        return
    if isinstance(vllm_module, torch.Tensor):
        state_dict[hf_name] = vllm_module.data
        quant_state_dict[hf_name] = vllm_module.data
        return
    vllm_module = getattr(vllm_module, "base_layer", vllm_module)
    quant_states = getattr(getattr(vllm_module, "weight", None), "bnb_quant_state", None)
    if quant_states is not None and ".layers." not in hf_name:
        # Non-layered keys are installed as plain tensors (set_additional_modules), so a
        # bitsandbytes-packed weight is dequantized (a small projection, e.g. Gemma-4 unified patch_dense).
        import bitsandbytes.functional as bnb_functional
        # Extraction runs under vLLM's inference_mode; the dense copy is a training weight.
        with torch.inference_mode(False), torch.no_grad():
            weight = bnb_functional.dequantize_4bit(vllm_module.weight.data, quant_states[0])
        state_dict[f"{hf_name}.weight"] = weight
        quant_state_dict[f"{hf_name}.weight"] = weight
        bias = getattr(vllm_module, "bias", None)
        if bias is not None:
            state_dict[f"{hf_name}.bias"] = bias.data
            quant_state_dict[f"{hf_name}.bias"] = bias.data
        return
    get_state_dict(hf_name, kk, state_dict, vllm_module)
pass


def _extract_gemma4_unified_vision(vllm_internals, state_dict, quant_state_dict, get_state_dict):
    """Encoder-free Gemma-4: vLLM vision_embedder.* / embed_vision.embedding_projection are HF
    model.embed_vision.* / model.embed_vision.multimodal_embedder.embedding_projection
    (transformers conversion_mapping["gemma4_unified"])."""
    stale = "model.embed_vision.embedding_projection."
    for d in (state_dict, quant_state_dict):
        for key in [k for k in d if k.startswith(stale)]:
            del d[key]
    embed_vision = getattr(vllm_internals, "embed_vision", None)
    _store_vision_module(
        getattr(embed_vision, "embedding_projection", None),
        "model.embed_vision.multimodal_embedder.embedding_projection",
        state_dict, quant_state_dict, get_state_dict,
    )
    embedder = getattr(vllm_internals, "vision_embedder", None)
    if embedder is None:
        return
    for name in ("patch_ln1", "patch_dense", "patch_ln2", "pos_norm", "pos_embedding"):
        _store_vision_module(
            getattr(embedder, name, None), f"model.embed_vision.{name}",
            state_dict, quant_state_dict, get_state_dict,
        )
pass


def _extract_muse_glimmer_vision(vllm_internals, state_dict, quant_state_dict, get_state_dict):
    """MuseGlimmer: inverse of vLLM's hf_to_vllm_mapper (vllm/model_executor/models/muse_glimmer.py)."""
    def store(module, name, kk = 0):
        _store_vision_module(module, name, state_dict, quant_state_dict, get_state_dict, kk)
    encoder = getattr(vllm_internals, "vision_encoder", None)
    if encoder is not None:
        tower = "model.vision_tower"
        store(encoder.conv1_linear, f"{tower}.patch_embedder.patch_embedding")
        store(encoder.positional_embedding_vlm, f"{tower}.patch_embedder.position_embedding_table.weight")
        store(encoder.ln_pre, f"{tower}.ln_pre")
        store(encoder.ln_post, f"{tower}.ln_post")
        for kk, block in enumerate(encoder.transformer):
            prefix = f"{tower}.layers.{kk}"
            store(block.ln_1, f"{prefix}.norm1")
            store(block.ln_2, f"{prefix}.norm2")
            for index, name in enumerate(("q_proj", "k_proj", "v_proj")):
                store(block.attn.qkv_proj, f"{prefix}.attn.{name}", index)
            store(block.attn.o_proj, f"{prefix}.attn.proj")
            store(block.mlp.c_fc, f"{prefix}.mlp.fc1")
            store(block.mlp.c_proj, f"{prefix}.mlp.fc2")
    adapter = getattr(vllm_internals, "vision_adapter", None)
    if adapter is not None:
        store(adapter.c_fc, "model.vision_adapter.fc1")
        store(adapter.c_proj, "model.vision_adapter.fc2")
    store(getattr(vllm_internals, "vision_projection", None), "model.vision_projection")
