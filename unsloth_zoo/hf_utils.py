# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import functools
import os
import tempfile
import shutil
import json
import re
import types
from .log import logger
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch": raise
    torch = None  # Apple Silicon installs have none.
_torch_dtype = getattr(torch, "dtype", ())
try:
    from transformers import PreTrainedConfig
    PretrainedConfig = PreTrainedConfig
except:
    from transformers import PretrainedConfig

HAS_TORCH_DTYPE = "torch_dtype" in PretrainedConfig.__doc__

__all__ = [
    "HAS_TORCH_DTYPE",
    "dtype_from_config",
    "add_dtype_kwargs",
    "set_dtype_in_config",
    "get_transformers_model_type",
    "fix_lora_auto_mapping",
    "get_auto_processor",
]

def dtype_from_config(config):
    check_order = ['dtype', 'torch_dtype']
    if HAS_TORCH_DTYPE:
        check_order = ['torch_dtype', 'dtype']
    dtype = None
    for dtype_name in check_order:
        if dtype is None:
            dtype = getattr(config, dtype_name, None)
    return dtype

def _as_torch_dtype(dtype):
    # 5.x only converts a string dtype in __init__; later strings reach torch ops (#1556)
    return getattr(torch, dtype, dtype) if isinstance(dtype, str) else dtype

def set_dtype_in_config(config, dtype):
    try:
        string_dtype = str(dtype).split(".")[-1] if isinstance(dtype, _torch_dtype) else dtype
        if HAS_TORCH_DTYPE:
            setattr(config, "torch_dtype", string_dtype)
        else:
            setattr(config, "dtype", _as_torch_dtype(dtype))
    except:
        set_dtype_in_config_fallback(config, string_dtype)

def set_dtype_in_config_fallback(config, dtype):
    try:
        string_dtype = str(dtype).split(".")[-1] if isinstance(dtype, _torch_dtype) else dtype
        if HAS_TORCH_DTYPE:
            config.__dict__["torch_dtype"] = string_dtype
        else:
            config.__dict__["dtype"] = _as_torch_dtype(dtype)
    except:
        if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
            print("Unsloth: Failed to set dtype in config, fallback failed too")

def add_dtype_kwargs(dtype, kwargs_dict=None):
    if kwargs_dict is None:
        kwargs_dict = {}
    if HAS_TORCH_DTYPE:
        kwargs_dict["torch_dtype"] = dtype
    else:
        kwargs_dict["dtype"] = dtype
    return kwargs_dict

def _dtype_stringify(x):
    try:
        if isinstance(x, _torch_dtype):
            return str(x).split(".", 1)[-1]
        if isinstance(x, str) and x.startswith("torch."):
            tail = x.split(".", 1)[-1]
            if hasattr(torch, tail) and isinstance(getattr(torch, tail), _torch_dtype):
                return tail
    except Exception:
        pass

    return x

def _normalize_dict_dtypes(obj):
    if isinstance(obj, dict):
        return {k: _normalize_dict_dtypes(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_dict_dtypes(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_normalize_dict_dtypes(v) for v in obj)
    return _dtype_stringify(obj)



@functools.lru_cache(maxsize = 1)
def _transformers_model_module_names() -> tuple:
    """Order matters: the caller takes the first name whose normalized form matches."""
    import transformers.models as models
    names = getattr(models, "__all__", None) if type(models).__name__ == "_LazyModule" else None
    if names is None:
        return tuple(dir(models))
    return tuple(sorted({*types.ModuleType.__dir__(models), *names}))


@functools.lru_cache(maxsize = 1)
def _transformers_model_module_name_set() -> frozenset:
    return frozenset(_transformers_model_module_names())


def _standardize_model_types(model_types) -> list:
    # Drops "" (sub-config default); the rest go into an import path, so plain names only
    final_model_types = []
    for model_type in (model_types or []):
        model_type = model_type.lower()
        model_type = model_type.replace("-", "_")
        model_type = model_type.replace("/", "_")
        model_type = model_type.replace(".", "_")
        if not model_type.strip():
            continue
        if not re.fullmatch(r"[a-z0-9_]+", model_type):
            raise ValueError(f"Unsloth: Invalid model_type {model_type!r} in config.")
        final_model_types.append(model_type)
    return final_model_types
pass


_MAX_INSTANCE_CONFIG_NODES = 1024


def _instance_attribute_model_types(config) -> list:
    # to_dict() writes class model_type; instance-only ones (Ling-2.6-flash) come out empty.
    found, seen, stack = [], set(), [config]
    while stack and len(seen) < _MAX_INSTANCE_CONFIG_NODES:
        obj = stack.pop(0)
        if obj is None or id(obj) in seen: continue
        seen.add(id(obj))
        model_type = getattr(obj, "model_type", None)
        if isinstance(model_type, str) and model_type.strip():
            found.append(model_type)
        attributes = getattr(obj, "__dict__", None)
        if not isinstance(attributes, dict): continue
        for value in attributes.values():
            if isinstance(value, (list, tuple)):
                candidates = value
            elif isinstance(value, dict):
                candidates = value.values()
            else:
                candidates = (value,)
            for candidate in candidates:
                # Not duck typed: Mock objects would mint children forever
                if isinstance(candidate, PretrainedConfig): stack.append(candidate)
        pass
    pass
    return found
pass


NATIVE_MODEL_TYPES = set()


def is_native_model_type(model_type):
    """Reads sys.modules only; never imports unsloth."""
    import sys
    model_type = str(model_type)
    return model_type in NATIVE_MODEL_TYPES or f"unsloth.models.{model_type}.modeling" in sys.modules


def get_transformers_model_type(config, trust_remote_code=False):
    if config is None:
        raise RuntimeError(
            f"Unsloth: No config file found - are you sure the `model_name` is correct?\n"\
            f"If you're using a model on your local device, confirm if the folder location exists.\n"\
            f"If you're using a HuggingFace online model, check if it exists."
        )
    model_types = None

    from peft import PeftConfig
    # A multi-adapter dict without "default" is ambiguous, so the guard below raises.
    if type(config) is dict:
        if "default" in config:
            config = config["default"]
        elif len(config) == 1:
            config = next(iter(config.values()))
    
    retry_config = False
    if issubclass(type(config), PeftConfig):
        model_type_list = re.finditer(r"transformers\.models\.([^\.]{2,})\.modeling_\1", str(config))
        model_type_list = list(model_type_list)
        if len(model_type_list) == 0:
            logger.info("*** `model_type_list` in `get_transformers_model_type` is None!")
        if len(model_type_list) != 0:
            model_type = model_type_list[0].group(1)
            model_types = [model_type]
        elif getattr(config, "auto_mapping", None) is not None:
            parent = str(config.auto_mapping.get("parent_library", "") or "")
            native = re.fullmatch(r"unsloth\.models\.([^.]+)\.modeling", parent)
            if native is not None and is_native_model_type(native.group(1)):
                model_types = [native.group(1)]
            else:
                try:
                    from .compiler import NATIVE_MODELING_MODULES
                except Exception:
                    NATIVE_MODELING_MODULES = {}
                registered = [t for t, location in NATIVE_MODELING_MODULES.items() if location == parent]
                if registered:
                    model_types = registered[:1]
            model_type = config.auto_mapping.get("base_model_class", None)
            if model_types is None and model_type is not None:
                model_type = str(model_type)
                model_type = model_type.rsplit("For", 1)[0].lower()
                supported_model_types = _transformers_model_module_names()
                for modeling_file in supported_model_types:
                    if model_type == modeling_file.lower().replace("_", "").replace(".", "_").replace("-", "_"):
                        model_types = [modeling_file]
                        break
            pass
        pass

        base_model_name_or_path = getattr(config, "base_model_name_or_path", None)
        if base_model_name_or_path is None:
            raise TypeError("Unsloth: adapter_config.json's `base_model_name_or_path` is None?")
        base_model_name_or_path = str(base_model_name_or_path)
        os.environ["UNSLOTH_MODEL_NAME"] = base_model_name_or_path.lower()

        if model_types is None:
            from transformers import AutoConfig
            try:
                config = AutoConfig.from_pretrained(
                    base_model_name_or_path,
                    trust_remote_code=trust_remote_code,
                )
                retry_config = True
            except ImportError as error:
                config = None
                raise error
            except Exception as error:
                from transformers import __version__ as transformers_version
                autoconfig_error = str(error)
                if "architecture" in autoconfig_error:
                    raise ValueError(
                        f"`{base_model_name_or_path}` is not supported yet in `transformers=={transformers_version}`.\n"
                        f"Please update transformers via `pip install --upgrade transformers` and try again."
                    )
                config = None
        pass
    else:
        retry_config = True
    pass

    if retry_config:
        from collections.abc import Mapping, Sequence
        def find(data, target_key):
            stack = [data]
            while stack:
                obj = stack.pop()
                if isinstance(obj, Mapping):
                    if target_key in obj:
                        yield obj[target_key]
                    stack.extend(obj.values())
                elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
                    stack.extend(obj)
        model_types = list(find(getattr(config, "to_dict", lambda *args, **kwargs: {})(), "model_type"))
    pass
    from_instance_attribute = False
    final_model_types = _standardize_model_types(model_types)
    if not final_model_types:
        final_model_types = _standardize_model_types(
            _instance_attribute_model_types(config)
        )
        from_instance_attribute = bool(final_model_types)
    if not final_model_types:
        raise TypeError(f"Unsloth: Cannot determine model type for config file: {str(config)}")
    final_model_types = sorted(final_model_types)

    # Gemma-3 270M has the wrong model_type `gemma3_text`.
    all_model_types = _transformers_model_module_name_set()
    # trust_remote_code models not in transformers.models, kept untruncated.
    _REMOTE_CODE_MODEL_TYPES = {"nemotron_h", "nemotronh_nano_vl_v2",}
    found_type = False
    for j, model_type in enumerate(final_model_types):
        if is_native_model_type(model_type):
            # Unsloth's own implementation: never trim to a transformers prefix (deepseek_v41 -> deepseek_v4).
            found_type = True
        elif from_instance_attribute:
            # Remote code; trimming would rewrite eg llama_foo to the wrong llama path
            found_type = True
        elif model_type in _REMOTE_CODE_MODEL_TYPES:
            found_type = True
        elif model_type not in all_model_types:
            # Try trimming, e.g. gemma3_text -> gemma3
            model_types = list(model_type)
            model_types = ["".join(model_types[:i]) for i in range(len(model_types), 0, -1)]
            for current_model_type in model_types:
                if current_model_type in all_model_types or is_native_model_type(current_model_type):
                    final_model_types[j] = current_model_type
                    found_type = True
                    break
        else:
            found_type = True
    pass
    if not found_type:
        logger.info(f"*** Could not find model_type for config = {str(config)} ***")
    final_model_types = sorted(final_model_types)
    return final_model_types
pass


def fix_lora_auto_mapping(model):
    if getattr(model, "peft_config", None) is None: return

    peft_config = model.peft_config
    values = peft_config.values() if type(peft_config) is dict else [peft_config]
    for config in values:
        # https://github.com/huggingface/peft/blob/20a9829f76419149f5e447b856bc0abe865c28a7/src/peft/peft_model.py#L347
        if getattr(model, "_get_base_model_class", None) is not None:
            base_model_class = model._get_base_model_class(
                is_prompt_tuning = getattr(config, "is_prompt_learning", False),
            )
        elif getattr(model, "base_model", None) is not None:
            base_model_class = model.base_model.__class__
        else:
            base_model_class = model.__class__
        pass
        parent_library = base_model_class.__module__
        auto_mapping_dict = {
            "base_model_class": base_model_class.__name__,
            "parent_library": parent_library,
            "unsloth_fixed" : True,
        }
        if getattr(config, "auto_mapping", None) is None:
            config.auto_mapping = auto_mapping_dict
pass


def get_auto_processor(name, **kwargs):
    # Allow AutoProcessor to work when config.json does not exist
    if not os.path.exists(name):
        return None
    try:
        from transformers.models.auto.processing_auto import PROCESSOR_MAPPING_NAMES
    except:
        return None

    reversal_map = { v : k for k, v in PROCESSOR_MAPPING_NAMES.items() }
    processor_class = None
    model_type = None

    for filename in [
        "processor_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
    ]:
        processor_config = os.path.join(name, filename)
        if os.path.exists(processor_config):
            try:
                with open(processor_config, "r", encoding="utf-8") as f:
                    config = json.load(f)
                processor_class = config["processor_class"]
                # Old saves have a _Unsloth_Patched_ prefix (unsloth issue 4085).
                if processor_class.startswith("_Unsloth_Patched_"):
                    processor_class = processor_class[len("_Unsloth_Patched_"):]
                model_type = reversal_map[processor_class]
                break
            except:
                pass
    pass

    if model_type is None:
        adapter_config = os.path.join(name, "adapter_config.json")
        if os.path.exists(adapter_config):
            try:
                from peft import PeftConfig
                peft_config = PeftConfig.from_pretrained(name)
                model_type = get_transformers_model_type(peft_config)[0]
            except:
                pass
    pass
    if model_type is None:
        from transformers import AutoTokenizer
        try:
            return AutoTokenizer.from_pretrained(name, **kwargs)
        except:
            raise TypeError(f"Unsloth: Failed loading a AutoProcessor from `{name}`")
    pass

    temp_directory = tempfile.TemporaryDirectory()
    temp_name = temp_directory.name

    config_file = {"model_type" : model_type}
    with open(os.path.join(temp_name, "config.json"), "w") as f:
        f.write(json.dumps(config_file))

    filenames = os.listdir(name)
    for filename in filenames:
        if "model" not in filename and "safetensors" not in filename and "bin" not in filename:
            try:
                shutil.copy(os.path.join(name, filename), os.path.join(temp_name, filename))
            except:
                pass
    pass

    for cfg_name in ["processor_config.json", "preprocessor_config.json", "tokenizer_config.json"]:
        cfg_path = os.path.join(temp_name, cfg_name)
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                if cfg.get("processor_class", "").startswith("_Unsloth_Patched_"):
                    cfg["processor_class"] = cfg["processor_class"][len("_Unsloth_Patched_"):]
                    with open(cfg_path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f, indent=2, ensure_ascii=False)
            except:
                pass

    from transformers import AutoProcessor
    try:
        processor = AutoProcessor.from_pretrained(temp_name, **kwargs)
    except:
        processor = None
    temp_directory.cleanup()

    if processor is None:
        from transformers import AutoTokenizer
        try:
            return AutoTokenizer.from_pretrained(name, **kwargs)
        except:
            raise TypeError(f"Unsloth: Failed loading a AutoProcessor from `{name}`")
    return processor
