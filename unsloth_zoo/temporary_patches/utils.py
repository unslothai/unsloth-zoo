# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "patch_function",
    "checkpointed_forward_body",
    "keep_layer_checkpointing",
    "UNSLOTH_DECODE_COMPILE",
    "unsloth_decode_compile",
    "eager_decode_active",
    "unsloth_eager_decode",
    "uncompiled_in_this_thread",
    "torch_compiler_disable_unless_decode",
    "compile_with_eager_fallback",
    "patch_function_past_key_values",
    "cache_kwarg_name",
    "adapt_cache_kwarg",
    "ensure_cache_kwarg",
    "output_cache",
    "process_return",
    "process_output_options",
    "KWARGS_TYPE",
    "raise_error",
    "Unpack",
    "Cache",
    "DynamicCache",
    "HybridCache",
    "HAS_HYBRID_CACHE",
    "StaticCache",
    "TextInput",
    "PreTokenizedInput",
    "ImageInput",
    "ImagesKwargs",
    "MultiModalData",
    "ProcessingKwargs",
    "ProcessorMixin",
    "_get_unique_storage_name",
    "dedent",
    "eager_fallback_state",
    "force_eager_fallback",
    "apply_pending_eager_fallbacks",
    "torch_compile_with_fallback",
]
import contextlib
import functools
import inspect
import os
import threading
import weakref
import sys
import weakref
import typing as t
import torch
from textwrap import dedent
from typing import Any, Callable, Dict, List, Tuple, Union
try:
    t_TypedDictMeta = t._TypedDictMeta
except:
    from typing_extensions import _TypedDictMeta as t_TypedDictMeta

from unsloth_zoo.utils import Version
from .common import UNSLOTH_ENABLE_LOGGING, UNSLOTH_COMPILE_DISABLE, torch_compile_options, logger, unwrap_already_compiled

EMPTY = inspect._empty

def raise_error(f: str, exception: Any = None):
    if UNSLOTH_ENABLE_LOGGING:
        logger.error(
            f"==================\n"\
            f"Failed to patch {f}. Error\n"\
            f"{str(exception) if exception is not None else ''}\n"\
            f"==================\n"
        )
    return
pass

global PROCESS_RETURN_ALLOWED_TYPES
PROCESS_RETURN_ALLOWED_TYPES = {}
# transformers 5.24 renamed these to `cache`; the old names are aliases until 5.40.
_OLD_CACHE_NAMES = ("past_key_values", "cache_params")
_OUTPUT_CACHE_FIELD = {}


def _output_cache_renames(output_class):
    """{old key: field} for cache fields transformers 5.24 renamed on this output class; empty before 5.24."""
    renames = _OUTPUT_CACHE_FIELD.get(output_class)
    if renames is None:
        names = set(getattr(output_class, "__dataclass_fields__", None) or ())
        renames = {}
        if "cache" in names:
            renames.update({old: "cache" for old in _OLD_CACHE_NAMES if old not in names})
        for name in names:
            if name.endswith("_cache") and name != "cache":
                old = name[: -len("cache")] + "past_key_values"
                if old not in names:
                    renames[old] = name
        _OUTPUT_CACHE_FIELD[output_class] = renames
    return renames


def _rename_cache_key_for_output(output_class, return_dict):
    """A renamed field without an alias (CsmOutputWithPast.depth_decoder_cache) would otherwise be dropped."""
    renames = _output_cache_renames(output_class)
    if not renames or not any(old in return_dict for old in renames):
        return return_dict
    return_dict = dict(return_dict)
    for old, field in renames.items():
        if old in return_dict:
            value = return_dict.pop(old)
            if return_dict.get(field) is None:
                return_dict[field] = value
    return return_dict


def cache_kwarg_name(func, default = "past_key_values"):
    """KV cache keyword of `func`: `cache` from transformers 5.24, else the older name it declares."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return default
    for name in ("cache", "past_key_values", "past_key_value", "cache_params"):
        if name in params:
            return name
    return default


def output_cache(outputs):
    if outputs is None:
        return None
    getter = getattr(outputs, "get", None)
    if getter is None:
        return getattr(outputs, "past_key_values", None)
    cache = getter("cache", None)
    return getter("past_key_values", None) if cache is None else cache


def _renamed_cache_param(original_func, new_func):
    try:
        old = inspect.signature(original_func).parameters
        new = inspect.signature(new_func).parameters
    except (TypeError, ValueError):
        return None
    if "cache" not in old or "cache" in new:
        return None
    for name in _OLD_CACHE_NAMES:
        if name in new and name not in old:
            return name
    return None


def adapt_cache_kwarg(new_func, old_name, new_name = "cache"):
    """transformers 5.24 passes `cache=`, which would land in **kwargs of old patches and run with no cache."""
    signature = inspect.signature(new_func)
    parameters = [
        p.replace(name = new_name) if p.name == old_name else p
        for p in signature.parameters.values()
    ]

    @functools.wraps(new_func)
    def forward(*args, **kwargs):
        if new_name in kwargs:
            value = kwargs.pop(new_name)
            if value is not None or kwargs.get(old_name) is None:
                kwargs[old_name] = value
        return new_func(*args, **kwargs)

    forward.__signature__ = signature.replace(parameters = parameters)
    forward._unsloth_cache_kwarg_adapter = (old_name, new_name)
    return forward


def ensure_cache_kwarg(func, old_name, new_name = "cache"):
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func
    if old_name in params and new_name not in params:
        return adapt_cache_kwarg(func, old_name, new_name)
    return func


def process_return(
    output_class : type,
    return_dict : Dict,
) -> Any:
    return_dict = _rename_cache_key_for_output(output_class, return_dict)
    try:
        if output_class in PROCESS_RETURN_ALLOWED_TYPES:
            allowed_keys = PROCESS_RETURN_ALLOWED_TYPES[output_class]
            chosen_keys = allowed_keys & return_dict.keys()
            return_dict = {key : return_dict[key] for key in chosen_keys}
        return output_class(**return_dict)
    except:
        return_dict_keys = return_dict.keys()
        allowed_keys = set(inspect.signature(output_class).parameters.keys())
        chosen_keys  = allowed_keys & return_dict_keys
        return_dict  = {key : return_dict[key] for key in chosen_keys}
        logger.warning_once(
            f"Unsloth: Returning {output_class.__name__} changed return args.\n"\
            f"Previously we wanted {return_dict_keys}\n"\
            f"Now we can only use  {allowed_keys}\n"\
            f"These keys are gone: {return_dict_keys - allowed_keys}"
        )
        try:
            PROCESS_RETURN_ALLOWED_TYPES[output_class] = allowed_keys
            return output_class(**return_dict)
        except Exception as e:
            raise RuntimeError(str(e))
pass

# Python 3.10 lacks t.Unpack.
try:
    t_Unpack = t.Unpack
except:
    from typing_extensions import Unpack as t_Unpack
import sys as _sys
from importlib.metadata import version as _get_pkg_version
try:
    from packaging.version import parse as parse_version
except Exception:
    parse_version = None

_np_mod = _sys.modules.get("numpy")
if _np_mod is not None and hasattr(_np_mod, "__version__"):
    try:
        _installed_numpy = _get_pkg_version("numpy")
        # Compare public versions so local labels (e.g. +computecanada) don't false-trigger.
        _public = (lambda v: parse_version(v).public) if parse_version is not None else (lambda v: v)
        if _public(_np_mod.__version__) != _public(_installed_numpy):
            raise RuntimeError(
                f"***** numpy was upgraded mid-session (loaded: {_np_mod.__version__}, "
                f"installed: {_installed_numpy}) but the kernel still has the old version "
                f"in memory. numpy uses C extensions that cannot be reloaded without "
                f"restarting. Please restart your runtime/kernel after installing packages. *****"
            )
    except RuntimeError:
        raise
    except Exception:
        pass # Not critical if importlib.metadata is unavailable.

_pil_mod = _sys.modules.get("PIL")
if _pil_mod is not None and hasattr(_pil_mod, "__version__"):
    try:
        _installed_pillow = _get_pkg_version("Pillow")
        if _pil_mod.__version__ != _installed_pillow:
            for _k in [k for k in list(_sys.modules.keys()) if k == "PIL" or k.startswith("PIL.")]:
                del _sys.modules[_k]
    except Exception:
        pass
del _sys, _pil_mod

# If torchao fails to import (Windows ROCm torch lacks C-extensions), stub it; ROCm/TheRock issue 3284.
import sys as _sys_rocm_stub, types as _types_rocm_stub
from importlib.abc import MetaPathFinder as _MetaPathFinder, Loader as _Loader
from importlib.machinery import ModuleSpec as _ModuleSpec


class _ROCmSentinelMeta(type):
    def __getattr__(cls, name):
        # Dunders must miss: a sentinel __wrapped__ sends inspect.unwrap down an endless chain.
        if name.startswith("__"):
            raise AttributeError(name)
        child = _ROCmSentinelMeta(name, (), {"__module__": cls.__module__})
        setattr(cls, name, child)
        return child


def _rocm_make_sentinel(attr, parent_name):
    return _ROCmSentinelMeta(attr, (), {"__module__": parent_name})


def _rocm_make_torchao_stub(name):
    import sys as _s, types as _t
    from importlib.machinery import ModuleSpec as _MS

    mod = _t.ModuleType(name)
    mod.__path__    = []
    mod.__package__ = name
    mod.__spec__    = _MS(name, loader=None)
    # Below every minimum: without torchao dist-info, transformers 5 parses this.
    mod.__version__ = "0.0.0"

    def _getattr(attr):
        # Dunders must miss: inspect calls __file__.endswith() on every module in sys.modules.
        if attr.startswith("__"):
            raise AttributeError(attr)
        full = f"{name}.{attr}"
        if full in _s.modules:
            obj = _s.modules[full]
        else:
            obj = _rocm_make_sentinel(attr, name)
        setattr(mod, attr, obj)
        return obj

    mod.__getattr__ = _getattr
    return mod


class _ROCmTorchaoLoader(_Loader):

    def create_module(self, spec):
        return _rocm_make_torchao_stub(spec.name)

    def exec_module(self, module):
        pass


class _ROCmTorchaoFinder(_MetaPathFinder):
    _loader = _ROCmTorchaoLoader()

    def find_spec(self, fullname, path, target=None):
        if fullname == "torchao" or fullname.startswith("torchao."):
            from importlib.machinery import ModuleSpec as _MS
            return _MS(fullname, self._loader, is_package=True)
        return None

    def find_module(self, fullname, path=None):
        return None


_is_windows_rocm = False
if _sys_rocm_stub.platform == "win32":
    try:
        import torch as _torch_rocm_probe
        _is_windows_rocm = bool(
            getattr(getattr(_torch_rocm_probe, "version", None), "hip", None)
            or "rocm" in getattr(_torch_rocm_probe, "__version__", "").lower()
        )
        del _torch_rocm_probe
    except Exception:
        _is_windows_rocm = False

if _is_windows_rocm and "torchao" not in _sys_rocm_stub.modules:
    try:
        import torchao  # noqa: F401
    except Exception:
        _sys_rocm_stub.meta_path.insert(0, _ROCmTorchaoFinder())

# The _rocm_make_* helpers and _ROCmSentinelMeta must stay: the stubs call them at runtime.
del _ROCmTorchaoLoader, _ROCmTorchaoFinder
del _MetaPathFinder, _Loader, _ModuleSpec, _sys_rocm_stub, _types_rocm_stub
del _is_windows_rocm

_TORCHVISION_BROKE = (
    "***** Please update and reinstall torchvision - it broke! "
    "`pip install --upgrade --force-reinstall --no-cache-dir torchvision` *****"
)

# A torchao built for newer torch imports these from torch.nn.functional and fails on an older torch.
_TORCHAO_TORCH_SYMBOLS = ("ScalingType", "ScalingGranularity", "Float8Tensor")


def _torchao_is_newer_than_torch(message):
    """Narrow on purpose, so unrelated import errors keep their own text."""
    try:
        message = str(message)
    except Exception:                                    # noqa: BLE001
        return False
    if "cannot import name" not in message:
        return False
    if "torch" not in message:
        return False
    return any(sym in message for sym in _TORCHAO_TORCH_SYMBOLS)


def _torchao_torch_mismatch_message(message):
    def _ver(mod):
        try:
            import importlib.metadata as _md
            return _md.version(mod)
        except Exception:                                # noqa: BLE001
            return "unknown"
    torch_v, ao_v = _ver("torch"), _ver("torchao")
    return (
        f"***** Unsloth: torchao {ao_v} was built for a newer torch than the "
        f"torch {torch_v} you have installed, so importing it fails with:\n"
        f"    {message}\n"
        f"Install a torchao that matches your torch, e.g.\n"
        f"    pip install --upgrade --force-reinstall --no-cache-dir "
        f"\"torchao<0.18\"\n"
        f"or upgrade torch instead. Then restart your runtime/kernel. *****"
    )


try:
    from transformers.processing_utils import Unpack
    assert \
        type(Unpack) is type(t_Unpack), \
        "Unsloth: Unpack type changed! Please file a bug report asap!"
except ImportError as e:
    e = str(e)
    if "cannot import name '_center' from 'numpy._core.umath'" in e:
        raise RuntimeError(
            f"***** You might have used uv to install packages, and they broke numpy. Try restarting your runtime. *****"
        )
    elif "torchvision::nms does not exist" in e:
        raise RuntimeError(_TORCHVISION_BROKE)
    elif "No module named 'torchvision.io.video'" in e or \
         "No module named 'torchvision.io._video'" in e:
        # Match only the missing-module form: a cannot-import-name error shares the substring.
        raise RuntimeError(
            f"***** Your torchvision install is incomplete: `torchvision.io` "
            f"imports a `video` module that is not there. Please run "
            f"`pip install --upgrade --force-reinstall --no-cache-dir torchvision` "
            f"then restart your runtime/kernel. Original error = {e} *****"
        )
    elif "PIL" in e or "_Ink" in e or "Pillow" in e:
        raise RuntimeError(
            f"***** Your Pillow (PIL) version is incompatible with torchvision. "
            f"Please run `pip install --upgrade --force-reinstall Pillow` then restart your runtime/kernel. *****"
        )
    elif _torchao_is_newer_than_torch(e):
        raise RuntimeError(_torchao_torch_mismatch_message(e)) from None
    elif "Unpack" not in e:
        raise Exception(e)
    raise RuntimeError(
        f"Unsloth: Unpack has been moved! Other error = {str(e)}.\n"\
        "Please file a bug report asap!"
    )
except Exception as e:
    e_str = str(e)
    # A torchvision/torch ops mismatch raises RuntimeError, not ImportError.
    if "torchvision::nms does not exist" in e_str:
        raise RuntimeError(_TORCHVISION_BROKE)
    if "numpy" in e_str and ("_blas" in e_str or "_multiarray" in e_str):
        raise RuntimeError(
            f"***** numpy was likely upgraded mid-session without restarting the kernel. "
            f"numpy C extensions cannot be reloaded in-place. "
            f"Please restart your runtime/kernel after installing packages. "
            f"Original error: {e_str} *****"
        )
    raise
pass
KWARGS_TYPE = t_Unpack[t_TypedDictMeta]


def process_output_options(
    self : Any,
    locals_items : Dict,
    kwargs : Dict,
) -> Dict:
    # transformers 4.54.0 removed output_attentions/output_hidden_states.
    output_attentions    = locals_items.get("output_attentions",    False)
    output_hidden_states = locals_items.get("output_hidden_states", False)

    output_attentions = output_attentions if output_attentions is not None else getattr(self.config, "output_attentions", False)
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else getattr(self.config, "output_hidden_states", False)
    )
    kwargs["output_attentions"]    = output_attentions
    kwargs["output_hidden_states"] = output_hidden_states
    return kwargs
pass


TransformersKwargs = t_TypedDictMeta
try:
    from transformers.utils import TransformersKwargs
    assert \
        type(TransformersKwargs) is t_TypedDictMeta, \
        "Unsloth: TransformersKwargs type changed! Please file a bug report asap!"
except ImportError as e:
    from transformers import __version__ as transformers_version
    if Version(transformers_version) >= Version("4.54.0.dev0"):
        raise RuntimeError(
            f"Unsloth: TransformersKwargs has been moved! Other error = {str(e)}.\n"\
            "Please file a bug report asap!"
        )
    else:
        pass
except Exception as e:
    raise Exception(e)
pass

FlashAttentionKwargs = t_TypedDictMeta
try:
    from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
    assert \
        type(FlashAttentionKwargs) is t_TypedDictMeta, \
        "Unsloth: FlashAttentionKwargs type changed! Please file a bug report asap!"
except:
    pass
pass

LossKwargs = t_TypedDictMeta
KwargsForCausalLM = t_TypedDictMeta
try:
    from transformers.utils import LossKwargs
    assert \
        type(LossKwargs) is t_TypedDictMeta, \
        "Unsloth: LossKwargs type changed! Please file a bug report asap!"
    if FlashAttentionKwargs != t_TypedDictMeta:
        class KwargsForCausalLM(FlashAttentionKwargs, LossKwargs): ...
except:
    KwargsForCausalLM = TransformersKwargs
    if KwargsForCausalLM == t_TypedDictMeta:
        logger.error(
            "Unsloth: KwargsForCausalLM cannot be inherited from "\
            f"TransformersKwargs since it's of type = {type(TransformersKwargs)}"
        )
pass

Cache = t.Any
try: from transformers.cache_utils import Cache
except: pass
DynamicCache = t.Any
try: from transformers.cache_utils import DynamicCache
except: pass
HybridCache = t.Any
HAS_HYBRID_CACHE = False
try:
    from transformers.cache_utils import HybridCache
    HAS_HYBRID_CACHE = True
except Exception:
    pass
StaticCache = t.Any
try: from transformers.cache_utils import StaticCache
except: pass

TextInput = str
try: from transformers.tokenization_utils_base import TextInput
except: pass
PreTokenizedInput = List[str]
try: from transformers.tokenization_utils_base import PreTokenizedInput
except: pass
ImageInput = t.Any
try: from transformers.image_utils import ImageInput
except: pass
ImagesKwargs = t.Any
try: from transformers.processing_utils import ImagesKwargs
except: pass
MultiModalData = t.Any
try: from transformers.processing_utils import MultiModalData
except: pass
ProcessingKwargs = t.Any
try: from transformers.processing_utils import ProcessingKwargs
except: pass
ProcessorMixin = t.Any
try: from transformers.processing_utils import ProcessorMixin
except: pass

VAR_KEYWORD_ID    = inspect.Parameter.VAR_KEYWORD.value
VAR_POSITIONAL_ID = inspect.Parameter.VAR_POSITIONAL.value
TYPE_MAPPINGS = {
    torch.Tensor         : torch.Tensor,
    torch.IntTensor      : torch.Tensor,
    torch.FloatTensor    : torch.Tensor,
    list                 : t.List,
    dict                 : t.Dict,
    set                  : t.Set,
    tuple                : t.Tuple,
    frozenset            : t.FrozenSet,
    Unpack               : t_Unpack,
    KWARGS_TYPE          : t_Unpack[t_TypedDictMeta],
    Cache                : t.Any,
    DynamicCache         : t.Any,
    HybridCache          : t.Any,
    StaticCache          : t.Any,
    ImageInput           : t.Any,
    ImagesKwargs         : t.Any,
    MultiModalData       : t.Any,
    ProcessingKwargs     : t.Any,
    ProcessorMixin       : t.Any,
}
if TextInput         != str:       TYPE_MAPPINGS[TextInput]         = t.Any
if PreTokenizedInput != List[str]: TYPE_MAPPINGS[PreTokenizedInput] = t.Any

if TransformersKwargs   != t_TypedDictMeta: TYPE_MAPPINGS[TransformersKwargs]   = t_TypedDictMeta
if FlashAttentionKwargs != t_TypedDictMeta: TYPE_MAPPINGS[FlashAttentionKwargs] = t_TypedDictMeta
if LossKwargs           != t_TypedDictMeta: TYPE_MAPPINGS[LossKwargs]           = t_TypedDictMeta

try:
    import types
    TYPE_MAPPINGS[types.UnionType] = t.Union
except:
    pass

def _canonicalize_annotation(annotation: Any) -> Any:
    if annotation is EMPTY:
        return EMPTY

    if hasattr(t, "get_origin"):
        origin = t.get_origin(annotation)
        if origin is not None:
            args = t.get_args(annotation)
            args = tuple(canonicalize_annotation(arg) for arg in args)
            origin = TYPE_MAPPINGS.get(origin, origin)
            return (origin, args)
    return TYPE_MAPPINGS.get(annotation, annotation)
pass
def canonicalize_annotation(annotation: Any) -> Any:
    annotation = _canonicalize_annotation(annotation)
    if type(annotation) is tuple and len(annotation) == 2:
        if annotation[0] == t.Union:
            args = list(set(annotation[1]))
            args.sort(key = lambda x: str(x))
            args = tuple(args)
            annotation = (annotation[0], args,)
        elif annotation[0] == t_Unpack and \
            type(annotation[1]) is tuple and \
            len(annotation[1]) == 1 and \
            "Kwargs" in str(annotation[1][0]):
            annotation = (t_Unpack, (t_TypedDictMeta,),)

        elif annotation[0] == t_Unpack and \
            type(annotation[1]) is type and \
            "Kwargs" in str(annotation[1]):
            annotation = (t_Unpack, (t_TypedDictMeta,),)

    return annotation
pass


def get_function_fingerprint(func: Callable) -> List[Dict[str, Any]]:
    try:
        signature = inspect.signature(func)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Unsloth: Cannot inspect function signature: {e}")
    fingerprint = []
    signature_parameters = signature.parameters.values()
    
    for kk, param in enumerate(signature_parameters):
        param_name = str(param.name)
        param_kind = param.kind.value
        annotation = param.annotation

        if "kwargs" in param_name.lower():
            param_name = "kwargs"
            if \
                (param_kind == VAR_KEYWORD_ID) and \
                (annotation == EMPTY) and \
                (len(signature_parameters)-1 == kk):
                annotation = (t_Unpack, (t_TypedDictMeta,),)
        pass
        if \
            (param_name == "x") and \
            (len(signature_parameters) == 2) and \
            (func.__name__ == "forward") and \
            (annotation == EMPTY):
            annotation = torch.Tensor
        pass
        fingerprint.append({
            'name': param_name,
            'kind': param_kind,
            'is_required': param.default is EMPTY,
            'annotation' : canonicalize_annotation(annotation),
        })
    return fingerprint
pass


def removed_flags(
    old_fp : List[Dict],
    new_fp : List[Dict],
) -> List[str]:
    old_params = set(x["name"] for x in old_fp)
    new_params = set(x["name"] for x in new_fp)
    removed_params = list(old_params ^ new_params)
    removed_params.sort()
    return tuple(removed_params)
pass


def can_safely_patch(
    original_func: Callable,
    new_func: Callable, 
    match_level: str = "strict",
) -> Tuple[bool, str]:
    if match_level not in ("strict", "relaxed"):
        return False, f"Invalid match_level: {match_level}. Use 'strict' or 'relaxed'"

    try:
        old_fp = get_function_fingerprint(original_func)
        new_fp = get_function_fingerprint(new_func)
    except ValueError as e:
        return False, f"Signature inspection failed: {e}"

    def check_args_kwargs(old_fp, new_fp, removed_flags_list):
        if (len(new_fp) >= 2) and (
            new_fp[-1]["kind"] == VAR_KEYWORD_ID and new_fp[-1]["name"] == "kwargs"
        ) and (
            new_fp[-2]["kind"] == VAR_POSITIONAL_ID and new_fp[-2]["name"] == "args"
        ):
            removed_flags_list = set(removed_flags_list)
            removed_flags_list -= set({"args", "kwargs"})
            i = 0
            fail = False
            while i < len(old_fp):
                old_arg = old_fp[i]
                if old_arg["name"] in removed_flags_list:
                    i += 1
                    while i < len(old_fp):
                        old_arg = old_fp[i]
                        if old_arg["name"] not in removed_flags_list:
                            if (old_arg["name"] in ("args", "kwargs",)) and \
                                (old_arg["kind"] in (VAR_KEYWORD_ID, VAR_POSITIONAL_ID,)):
                                pass
                            else:
                                fail = True
                                break
                        i += 1
                i += 1
            if not fail:
                return True, f"Replacing with *args, **kwargs"
        return False, ""
    pass


    if len(old_fp) != len(new_fp):
        removed_flags_list = removed_flags(old_fp, new_fp)
        if removed_flags_list == ("output_attentions", "output_hidden_states",):
            return False, f"New function removed output_attentions and output_hidden_states"
        result, error = check_args_kwargs(old_fp, new_fp, removed_flags_list)
        if result == True:
            return True, error
        return False, f"Parameter count mismatch: {len(old_fp)} vs {len(new_fp)}"
    pass

    for old_param, new_param in zip(old_fp, new_fp):
        if (old_param['name'], old_param['kind']) != (new_param['name'], new_param['kind']):
            if match_level == "relaxed":
                removed_flags_list = removed_flags(old_fp, new_fp)
                result, error = check_args_kwargs(old_fp, new_fp, removed_flags_list)
                if result == True:
                    return True, error
            return False, f"Parameter '{old_param['name']}' signature changed"

        if new_param['is_required'] and not old_param['is_required']:
            return False, f"Parameter '{new_param['name']}' changed from optional to required"

        if match_level == "strict" and old_param['annotation'] != new_param['annotation']:
            return False, \
            f"Parameter '{old_param['name']}' type annotation changed from:\n"\
            f"{old_param['annotation']} to\n"\
            f"{new_param['annotation']}"

    return True, ""
pass


def _get_unique_storage_name(
    target_obj: Any,
    attr_name: str,
) -> str:
    if hasattr(target_obj, '__name__'):
        obj_name = target_obj.__name__
    elif hasattr(target_obj, '__class__'):
        obj_name = target_obj.__class__.__name__
    else:
        obj_name = str(type(target_obj).__name__)

    if hasattr(target_obj, '__module__'):
        module_name = target_obj.__module__.split('.')[-1]
        return f"_original_{module_name}_{obj_name}_{attr_name}"
    else:
        return f"_original_{obj_name}_{attr_name}"
pass


def _recompile_limit_errors():
    """Looked up by name: torch 2.6 to 2.11 do not agree on which of these exist."""
    try:
        import torch._dynamo.exc as _exc
    except Exception:
        return ()
    found = []
    for _n in ("FailOnRecompileLimitHit", "RecompileLimitExceeded",
               "CacheLimitExceeded"):
        _e = getattr(_exc, _n, None)
        if isinstance(_e, type) and issubclass(_e, BaseException):
            found.append(_e)
    return tuple(found)


_UNKNOWN = object()


def _saved_tensor_hook_accessor():
    """torch 2.4 to 2.7 cannot read the hook stack; a separate function lets tests stand in for older torch."""
    return getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
# Frames of CheckpointFunction: reentrant recompute re-differentiates, so a mode flip cannot strand it.
_REENTRANT_FRAMES = ("forward", "backward")

# checkpoint_sequential runs its last segment outside every checkpoint, so the catch-all must skip it.
_SEQUENTIAL_FRAME = "checkpoint_sequential"

# torch 2.15 moved `checkpoint`'s body into `_checkpoint_impl`, also entered via `__call__`.
_ENTRY_FRAMES = ("checkpoint", "_checkpoint_impl")
_PASS_THROUGH_FRAMES = (_SEQUENTIAL_FRAME, "__call__")


def _frame_local(frame, name):
    try:
        return frame.f_locals.get(name, _UNKNOWN)
    except Exception:
        return _UNKNOWN


def _walk_for_checkpoint_frame():
    """Never depth-capped: checkpoint() can sit 60+ frames up."""
    try:
        import sys                              # module-level `_sys` is deleted above
        import torch.utils.checkpoint as _checkpoint
        origin = _checkpoint.__file__
    except Exception:
        return None
    if not origin: return None
    frame, reentrant = sys._getframe(1), 0
    while frame is not None:
        if frame.f_code.co_filename == origin:
            name = frame.f_code.co_name
            if name in _PASS_THROUGH_FRAMES:
                pass
            elif name in _REENTRANT_FRAMES:
                # checkpoint_sequential's closure is also named forward; only autograd Function frames have a ctx local.
                if _frame_local(frame, "ctx") is not _UNKNOWN:
                    reentrant += 1
            elif name in _ENTRY_FRAMES:
                use_reentrant = _frame_local(frame, "use_reentrant")
                if use_reentrant is False: return True
                if reentrant: reentrant -= 1
                elif use_reentrant is _UNKNOWN: return True
            else:
                return True                     # a pack or recompute frame
        frame = frame.f_back
    return False


def _checkpoint_early_stop_errors():
    """Private and version-dependent, so resolved by name; an empty tuple in `except` never matches."""
    try:
        import torch.utils.checkpoint as _checkpoint
    except Exception:
        return ()
    found = tuple(
        cls for cls in (getattr(_checkpoint, "_StopRecomputationError", None),)
        if isinstance(cls, type) and issubclass(cls, BaseException)
    )
    return found


def _is_checkpoint_pack_hook(pack):
    return (getattr(pack, "__module__", "") == "torch.utils.checkpoint" and
            getattr(pack, "__qualname__", "").startswith(
                ("_checkpoint_hook", "_recomputation_hook")))


def _in_non_reentrant_checkpoint():
    """None when torch cannot say; an unrecognised top hook may hide checkpoint's own, so ask the frames."""
    top = _saved_tensor_hook_accessor()
    if top is not None:
        try:
            hooks = top(True)                   # ignore_is_tracing
        except Exception:
            hooks = _UNKNOWN
        if hooks is not _UNKNOWN:
            if not hooks: return False
            if _is_checkpoint_pack_hook(hooks[0]): return True
    return _walk_for_checkpoint_frame()


# Kept for the step: the in-region check is false once forward returns, yet the backward is still owed.
_PACKED_COMPILED_IN_CHECKPOINT = False


def _dynamo_is_tracing():
    for mod, name in ((getattr(torch, "compiler", None), "is_compiling"),
                      (getattr(torch, "_dynamo", None), "is_compiling")):
        fn = getattr(mod, name, None)
        if fn is None:
            continue
        try:
            return bool(fn())
        except Exception:
            continue
    return False


# Caps fruitless stack walks per step; without a hook accessor the walk is the only signal.
_CHECKPOINT_PROBE_MISSES = 0
_CHECKPOINT_PROBE_MISS_BUDGET = 64


def _probe_walk():
    global _CHECKPOINT_PROBE_MISSES
    if _CHECKPOINT_PROBE_MISSES >= _CHECKPOINT_PROBE_MISS_BUDGET: return False
    if _walk_for_checkpoint_frame():
        _CHECKPOINT_PROBE_MISSES = 0
        return True
    _CHECKPOINT_PROBE_MISSES += 1
    return False


def _note_packed_under_checkpoint():
    """Skipped while Dynamo traces: it refuses the accessor builtin, which is fatal under fullgraph=True."""
    global _PACKED_COMPILED_IN_CHECKPOINT
    if _PACKED_COMPILED_IN_CHECKPOINT or _dynamo_is_tracing():
        return
    # Not is_grad_enabled(): autograd.Function.forward, so Unsloth's checkpointing, runs with grad off.
    if torch.is_inference_mode_enabled():
        return
    top = _saved_tensor_hook_accessor()
    if top is None:
        # torch < 2.8 has no accessor, so ask the frames; latching regardless would mark calls outside any
        # region. Self-limiting: the flag latches on the first hit.
        if _probe_walk(): _PACKED_COMPILED_IN_CHECKPOINT = True
        return
    try:
        hooks = top(True)                       # ignore_is_tracing
    except Exception:
        _PACKED_COMPILED_IN_CHECKPOINT = True
        return
    if not hooks:
        return
    if _is_checkpoint_pack_hook(hooks[0]):
        _PACKED_COMPILED_IN_CHECKPOINT = True
        return
    # Only the top hook is reported; a user's hook may sit above checkpoint's, so ask the frames.
    if _probe_walk(): _PACKED_COMPILED_IN_CHECKPOINT = True


def _wants_hard_recompile_failure():
    """torch raises the same class for this flag and fullgraph=True, so read the flag; 2.7 renamed it."""
    try:
        import torch._dynamo.config as _config
    except Exception:
        return False
    return bool(getattr(_config, "fail_on_recompile_limit_hit", False) or
                getattr(_config, "fail_on_cache_limit_hit", False))


def _disabled_hook_graph_break_error():
    try:
        import torch._dynamo.exc as _exc
    except Exception:
        return ()
    _e = getattr(_exc, "Unsupported", None)
    if isinstance(_e, type) and issubclass(_e, BaseException):
        return (_e,)
    return ()


def _wants_hard_backend_failure():
    """Read live, so setting the env variable after import still works."""
    import os
    return os.environ.get("UNSLOTH_HARD_BACKEND_FAILURE", "0") == "1"


def _is_inductor_codegen_failure(e):
    """BackendCompilerFailed wraps any backend; a custom backend's error must not become silent eager."""
    try:
        from torch._inductor.exc import InductorError as _inductor_error
    except Exception:
        _inductor_error = None
    if _inductor_error is not None and isinstance(e, _inductor_error):
        return True
    for attribute in ("inner_exception", "__cause__", "__context__"):
        inner = getattr(e, attribute, None)
        if inner is None: continue
        if _inductor_error is not None and isinstance(inner, _inductor_error):
            return True
        module = type(inner).__module__ or ""
        if module.startswith("torch._inductor"):
            return True
    backend = getattr(e, "backend_name", None)
    if backend is None: backend = getattr(e, "backend", None)
    name = getattr(backend, "__name__", None) or (backend if isinstance(backend, str) else "")
    return name == "inductor"


def _backend_compile_errors():
    """Codegen refusals cost only speed when run eagerly; InductorError is absent on torch 2.6."""
    found = []
    try:
        from torch._inductor.exc import InductorError as _inductor_error
    except Exception:
        pass
    else:
        if isinstance(_inductor_error, type) and issubclass(_inductor_error, BaseException):
            found.append(_inductor_error)
    try:
        import torch._dynamo.exc as _exc
    except Exception:
        pass
    else:
        _e = getattr(_exc, "BackendCompilerFailed", None)
        if isinstance(_e, type) and issubclass(_e, BaseException):
            found.append(_e)
    return tuple(found)


def _is_recompile_limit_unsupported(exc):
    """torch 2.4 has no class for cache exhaustion, so match the message; 2.7 renamed the limits."""
    try:
        text = str(exc)
    except Exception:
        return False
    return ("cache_size_limit reached" in text
            or "recompile_limit reached" in text)


# torch >= 2.14 raises this when every frame of a fullgraph region was skipped.
_NO_COMPILED_FRAMES_SIGNATURE = ("fullgraph=True", "found no compiled frames")


def _is_no_compiled_frames_error(exc):
    if not isinstance(exc, RuntimeError):
        return False
    try:
        text = str(exc)
    except Exception:
        return False
    return all(part in text for part in _NO_COMPILED_FRAMES_SIGNATURE)


_SKIP_HOOKS = None


def _resolve_skip_hooks():
    global _SKIP_HOOKS
    try:
        from torch._dynamo import eval_frame as eval_frame_py
        hooks = (
            getattr(getattr(getattr(torch._C, "_dynamo", None), "eval_frame", None),
                    "set_fullgraph_compiled_frame_count", None),
            getattr(eval_frame_py, "get_skip_reasons", None),
            getattr(eval_frame_py, "reset_skip_reasons", None),
        )
    except Exception:
        hooks = (None,)
    _SKIP_HOOKS = hooks if all(h is not None for h in hooks) else False
    return _SKIP_HOOKS


def _call_noting_skipped_frames(fn, args, kwargs):
    # torch >= 2.14 checks the frame count after the body ran, only if unset on entry; preset it to avoid a rerun.
    hooks = _SKIP_HOOKS or _resolve_skip_hooks()
    if hooks is False:
        return fn(*args, **kwargs), False
    set_count, get_reasons, reset_reasons = hooks
    previous = set_count(0)
    if previous >= 0:
        set_count(previous)
        return fn(*args, **kwargs), False
    reset_reasons()
    try:
        result = fn(*args, **kwargs)
    finally:
        compiled = set_count(previous)
    # A skipped outer frame can have compiled children; only a zero count means fully eager.
    return result, compiled == 0 and bool(get_reasons())


# Refusal wordings: torch 2.7+ first, then before 2.7.
_DISABLED_HOOK_SIGNATURES = (
    ("Skip calling", "torch.compiler.disable"),
    ("torch._dynamo.disable() wrapped function",),
)


_DYNAMO_CONFIG = None


def dynamo_tracing_disabled():
    """TORCH_COMPILE_DISABLE=1 sets this flag; TORCHDYNAMO_DISABLE=1 does not, torch handles that itself."""
    global _DYNAMO_CONFIG
    config = _DYNAMO_CONFIG
    if config is None:
        try:
            import torch._dynamo
            config = _DYNAMO_CONFIG = torch._dynamo.config
        except Exception:
            return False
    # Cache the module, not the flag; an import statement on every call is too costly.
    return bool(config.disable)


def _is_our_own_disabled_hook(exc):
    """Matched narrowly: any other graph break under fullgraph must still raise."""
    try:
        text = str(exc)
    except Exception:
        return False
    return any(
        all(part in text for part in signature)
        for signature in _DISABLED_HOOK_SIGNATURES
    )


# torch 2.7 renamed the budgets; the old names are aliases.
_RECOMPILE_LIMIT_NAMES = (
    ("recompile_limit", "cache_size_limit"),
    ("accumulated_recompile_limit", "accumulated_cache_size_limit"),
)

# Headroom per bump, and max bumps per wrapper before eager.
_RECOMPILE_LIMIT_BUMP = 16
_MAX_RECOMPILE_LIMIT_BUMPS = 4

# Budgets are process-global, so a per-wrapper cap alone bounds nothing.
_MAX_TOTAL_RECOMPILE_LIMIT_BUMPS = 8
_GLOBAL_BUMPS = 0
_ORIGINAL_RECOMPILE_LIMITS = {}
# name -> bumped value -> stack of baselines, since bumps nest.
_BUMPED_RECOMPILE_LIMITS = {}


def _bump_recompile_limits(extra = _RECOMPILE_LIMIT_BUMP):
    global _GLOBAL_BUMPS
    try:
        import torch._dynamo.config as _config
    except Exception:
        return False
    # Recompute the depth: a config.patch during the last restore may have hidden our value.
    _GLOBAL_BUMPS = max((_live_bump_depth(_config, n)
                         for n in _BUMPED_RECOMPILE_LIMITS), default = 0)
    if _GLOBAL_BUMPS >= _MAX_TOTAL_RECOMPILE_LIMIT_BUMPS:
        return False
    bumped = False
    for names in _RECOMPILE_LIMIT_NAMES:
        for name in names:
            current = getattr(_config, name, None)
            if isinstance(current, int) and not isinstance(current, bool):
                try:
                    setattr(_config, name, current + extra)
                except Exception as error:
                    if UNSLOTH_ENABLE_LOGGING:
                        logger.warning(f"Unsloth: Could not raise torch._dynamo.config.{name}: {error!r}")
                    continue
                # Stack per written value: a scoped patch can repeat a baseline, and one entry merged two debts.
                _BUMPED_RECOMPILE_LIMITS.setdefault(name, {}).setdefault(
                    current + extra, []).append(current)
                _ORIGINAL_RECOMPILE_LIMITS.setdefault(name, current)
                bumped = True
                # Only the name this torch really reads; the alias follows.
                break
    if bumped:
        _GLOBAL_BUMPS += 1
    return bumped


def _restore_recompile_limits_if_idle():
    """A wrapper that borrowed budget and is not eager still compiles against the raised limit."""
    for ref in _EAGER_FALLBACK_WRAPPERS:
        w = ref()
        if w is None:
            continue
        st = w._unsloth_fallback_state
        if st.get("bumps") and not st.get("eager"):
            return 0
    return _restore_recompile_limits()


def _restore_recompile_limits():
    global _GLOBAL_BUMPS, _PACKED_COMPILED_IN_CHECKPOINT, _CHECKPOINT_PROBE_MISSES
    _PACKED_COMPILED_IN_CHECKPOINT = False
    _CHECKPOINT_PROBE_MISSES = 0
    # _COMPILED_OK_LABELS is kept: clearing it mid-step would erase another wrapper's packed record.
    if not _ORIGINAL_RECOMPILE_LIMITS:
        return 0
    try:
        import torch._dynamo.config as _config
    except Exception:
        return 0
    restored = 0
    for name in list(_ORIGINAL_RECOMPILE_LIMITS):
        try:
            live = getattr(_config, name, None)
            baselines = _BUMPED_RECOMPILE_LIMITS.get(name, {})
            if live not in baselines:
                # Not ours, keep the claim: dropping it loses the original when a hiding config.patch exits.
                continue
            # Follow the chain to the starting value (one hop gives the previous bump); chain stops cycles.
            original, chain = baselines[live][-1], [live]
            while original in baselines and original not in chain:
                chain.append(original)
                original = baselines[original][-1]
            setattr(_config, name, original)
            restored += 1
        except Exception as error:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not restore torch._dynamo.config.{name}: {error!r}")
            continue
        # Pop only the branch just unwound; clearing the map would erase branches a live config.patch hides.
        for value in chain:
            stack = baselines.get(value)
            if stack: stack.pop()
            if not stack: baselines.pop(value, None)
        if not baselines:
            _ORIGINAL_RECOMPILE_LIMITS.pop(name, None)
            _BUMPED_RECOMPILE_LIMITS.pop(name, None)
    # Repay only settled debts; zeroing under a scoped patch re-grants the allowance past the total cap.
    _GLOBAL_BUMPS = max((_live_bump_depth(_config, n)
                         for n in _BUMPED_RECOMPILE_LIMITS), default = 0)
    return restored


def _live_bump_depth(_config, name):
    """Counts bumps in effect only; ones rolled back or hidden by a config.patch do not use the allowance."""
    live = getattr(_config, name, None)
    baselines = _BUMPED_RECOMPILE_LIMITS.get(name, {})
    depth, seen = 0, set()
    while live in baselines and live not in seen:
        seen.add(live)
        depth += 1
        live = baselines[live][-1]
    return depth


def compile_with_eager_fallback(func, label, fullgraph = True, dynamic = True):
    # Raw compile: torch_compile adds the fallback itself, and the inner wrapper would swallow exhaustion.
    from .common import _raw_torch_compile, unwrap_already_compiled
    # torch 2.11 asserts when given an already compiled callable.
    func = unwrap_already_compiled(func)
    compiled = _raw_torch_compile(fullgraph = fullgraph, dynamic = dynamic)(func)
    # Without fullgraph Dynamo already falls back by itself.
    if not fullgraph:
        return eager_under_zero3(func, compiled)
    return eager_under_zero3(func, _fall_back_to_eager_on_recompile_limit(compiled, func, label))


# Call sites that gave up, by label; outlives the wrappers, which the registry holds only weakly.
_LATCHED_EAGER_LABELS: set = set()

# Labels deferred to the next step boundary; wrappers built in a forward are unreachable before it.
_PENDING_EAGER_LABELS: set = set()

# Latches since last settle; the permanent _LATCHED_EAGER_LABELS would answer for other models.
_RECENT_EAGER_LABELS: set = set()

# Labels whose compiled call returned in a checkpoint since the last settle.
_COMPILED_OK_LABELS: set = set()


class _EagerFallbackTaken:
    """Boxes an eager result so it is not recorded as a compiled pack; None is a valid return value."""
    __slots__ = ("value",)
    def __init__(self, value): self.value = value


def _fall_back_to_eager_on_recompile_limit(compiled_func, eager_func, label):
    """The fallback latches: per-call retry would mix compiled packs with eager checkpoint recomputes."""
    errors = _recompile_limit_errors()
    graph_break_errors = _disabled_hook_graph_break_error()
    backend_errors = _backend_compile_errors()
    if not errors and not graph_break_errors and not backend_errors:
        return compiled_func

    state = {"warned": False, "eager": label in _LATCHED_EAGER_LABELS,
             "pending_eager": label in _PENDING_EAGER_LABELS, "bumps": 0,
             "compiler_off": None}

    def _warn(message):
        if not state["warned"]:
            state["warned"] = True
            logger.warning(message)

    _NO_RESULT = object()

    def _latch_all_to_eager():
        """Also latches every wrapper that borrowed budget: one checkpointed region can span several."""
        state["eager"] = True
        state["pending_eager"] = False
        _LATCHED_EAGER_LABELS.add(label)
        _RECENT_EAGER_LABELS.add(label)
        for ref in _EAGER_FALLBACK_WRAPPERS:
            w = ref()
            if w is None:
                continue
            st = w._unsloth_fallback_state
            if not st.get("bumps"):
                continue
            st["eager"] = True
            st["pending_eager"] = False
            _wl = getattr(w, "_unsloth_fallback_label", None)
            if _wl is not None:
                _LATCHED_EAGER_LABELS.add(_wl)
                _RECENT_EAGER_LABELS.add(_wl)
        _restore_recompile_limits_if_idle()

    def _release_borrowed_budget():
        """Undo an unused bump, or the wrapper looks like a borrower forever and the raised limit is never restored."""
        if state["bumps"] > 0:
            state["bumps"] -= 1
        _restore_recompile_limits_if_idle()

    def _retry_with_more_budget(args, kwargs, marker_before = None):
        """Stay compiled until the step ends: an eager recompute of a compiled pack aborts the backward."""
        if state["bumps"] >= _MAX_RECOMPILE_LIMIT_BUMPS:
            return _NO_RESULT
        if not _bump_recompile_limits():
            return _NO_RESULT
        state["bumps"] += 1
        try:
            result, skipped = _call_noting_skipped_frames(compiled_func, args, kwargs)
            if skipped:
                return _EagerFallbackTaken(_keep_skipped_result(result, marker_before))
        except errors:
            # Keep the bump: the caller latches all borrowers to eager, which restores the budgets.
            return _NO_RESULT
        except graph_break_errors as e:
            if _is_recompile_limit_unsupported(e) or _is_our_own_disabled_hook(e):
                return _NO_RESULT
            _release_borrowed_budget()
            raise
        except _checkpoint_early_stop_errors() as e:
            # Checkpoint's early stop is not a failure: the retry finished, so keep the bump and propagate.
            state["pending_eager"] = True
            _PENDING_EAGER_LABELS.add(label)
            _warn(
                f"Unsloth: torch.compile ran out of recompilation cache for "
                f"{label} during checkpoint recomputation; switching to eager "
                f"at the next step. Training is unaffected apart from speed."
            )
            raise
        except BaseException:
            # A model failure, not a compiler one: release the budget and do not rerun eagerly.
            _release_borrowed_budget()
            raise
        state["pending_eager"] = True
        _PENDING_EAGER_LABELS.add(label)
        # Defer only in a checkpoint; elsewhere settle now on a definite False, since no boundary comes.
        if _in_non_reentrant_checkpoint() is False and \
            not _PACKED_COMPILED_IN_CHECKPOINT:
            # Latch this wrapper only; latching every borrower would switch other kernels to eager mid-step.
            state["eager"] = True
            state["pending_eager"] = False
            _PENDING_EAGER_LABELS.discard(label)
            _LATCHED_EAGER_LABELS.add(label)
            _RECENT_EAGER_LABELS.add(label)
            while state["bumps"] > 0:
                _release_borrowed_budget()
            _warn(
                f"Unsloth: torch.compile ran out of recompilation cache for "
                f"{label}; running it eagerly from here. Speed is the only "
                f"thing affected."
            )
            return result
        _warn(
            f"Unsloth: torch.compile ran out of recompilation cache for "
            f"{label}; finishing this step compiled and switching to eager at "
            f"the next step. Training is unaffected apart from speed."
        )
        return result

    def _give_up(e, args, kwargs):
        """Raises if this step packed anything compiled: an eager recompute aborts or gives wrong gradients."""
        # Read the packed flag before latching, which can clear it; not just whether a
        # region is open now, because anything packed compiled this step owes a backward.
        packed = _in_non_reentrant_checkpoint() or _PACKED_COMPILED_IN_CHECKPOINT
        _latch_all_to_eager()
        _warn(
            f"Unsloth: torch.compile ran out of recompilation cache for "
            f"{label}; running it eagerly from here. Training is "
            f"unaffected apart from speed. ({type(e).__name__})"
        )
        if packed:
            global _RAISED_INSIDE_CHECKPOINT, _CHECKPOINT_SETTLE_ATTEMPTS
            _RAISED_INSIDE_CHECKPOINT = True
            _CHECKPOINT_SETTLE_ATTEMPTS = 0
            try:
                raise e
            finally:
                # e's traceback holds this frame: keeping e here is a cycle that pins the failed call's tensors.
                del e
        return eager_func(*args, **kwargs)

    def _give_up_at_compile_time(e, args, kwargs, marker_before, warning):
        """Latches only this label; raises only if it already packed compiled in this step's checkpoint."""
        global _PACKED_COMPILED_IN_CHECKPOINT
        packed = (
            (_in_non_reentrant_checkpoint() or _PACKED_COMPILED_IN_CHECKPOINT)
            and label in _COMPILED_OK_LABELS
        )
        # A refusal packs nothing: restore the marker, or an unrelated _give_up ends the step.
        _PACKED_COMPILED_IN_CHECKPOINT = marker_before
        state["eager"] = True
        _LATCHED_EAGER_LABELS.add(label)
        _RECENT_EAGER_LABELS.add(label)
        _warn(warning)
        if packed:
            global _RAISED_INSIDE_CHECKPOINT, _CHECKPOINT_SETTLE_ATTEMPTS
            _RAISED_INSIDE_CHECKPOINT = True
            _CHECKPOINT_SETTLE_ATTEMPTS = 0
            try:
                raise e
            finally:
                # e's traceback holds this frame: keeping e here is a cycle that pins the failed call's tensors.
                del e
        return eager_func(*args, **kwargs)

    def _give_up_on_backend(e, args, kwargs, marker_before):
        try:
            return _give_up_at_compile_time(
                e, args, kwargs, marker_before,
                f"Unsloth: torch.compile could not generate code for {label}; "
                f"running it eagerly from here. Training is unaffected apart from "
                f"speed. ({type(e).__name__})",
            )
        finally:
            del e  # same cycle as in _give_up_at_compile_time

    def _give_up_on_disabled_hook(e, args, kwargs, marker_before):
        try:
            return _give_up_at_compile_time(
                e, args, kwargs, marker_before,
                f"Unsloth: torch.compile hit one of Unsloth's own "
                f"`torch.compiler.disable`d gradient-checkpointing hooks inside "
                f"{label}; running it eagerly from here. Training is unaffected "
                f"apart from speed.",
            )
        finally:
            del e  # same cycle as in _give_up_at_compile_time

    def _keep_skipped_result(result, marker_before):
        # A region that packed compiled this step must end it: its pack would be recomputed eagerly.
        global _PACKED_COMPILED_IN_CHECKPOINT, _RAISED_INSIDE_CHECKPOINT, _CHECKPOINT_SETTLE_ATTEMPTS
        packed = (
            (_in_non_reentrant_checkpoint() or _PACKED_COMPILED_IN_CHECKPOINT)
            and label in _COMPILED_OK_LABELS
        )
        _PACKED_COMPILED_IN_CHECKPOINT = marker_before if marker_before is not None else _PACKED_COMPILED_IN_CHECKPOINT
        state["eager"] = True
        _LATCHED_EAGER_LABELS.add(label)
        _RECENT_EAGER_LABELS.add(label)
        _warn(
            f"Unsloth: torch.compile skipped every frame of {label}; "
            f"running it eagerly from here. Training is unaffected apart "
            f"from speed."
        )
        if packed:
            _RAISED_INSIDE_CHECKPOINT = True
            _CHECKPOINT_SETTLE_ATTEMPTS = 0
            raise RuntimeError(
                f"Unsloth: torch.compile skipped every frame of {label} after it ran compiled in this checkpointed "
                f"step; ending the step so it reruns eagerly."
            )
        return result

    def _give_up_on_skipped_frames(e, args, kwargs, marker_before):
        # torch already ran the body once; inside a checkpoint a rerun would pack a second set.
        global _PACKED_COMPILED_IN_CHECKPOINT, _RAISED_INSIDE_CHECKPOINT, _CHECKPOINT_SETTLE_ATTEMPTS
        warning = (
            f"Unsloth: torch.compile skipped every frame of {label}; "
            f"running it eagerly from here. Training is unaffected apart "
            f"from speed."
        )
        try:
            if not _in_non_reentrant_checkpoint():
                return _give_up_at_compile_time(e, args, kwargs, marker_before, warning)
            _PACKED_COMPILED_IN_CHECKPOINT = marker_before
            state["eager"] = True
            _LATCHED_EAGER_LABELS.add(label)
            _RECENT_EAGER_LABELS.add(label)
            _warn(warning)
            _RAISED_INSIDE_CHECKPOINT = True
            _CHECKPOINT_SETTLE_ATTEMPTS = 0
            raise e
        finally:
            del e  # same cycle as in _give_up_at_compile_time

    def _is_backend_refusal_we_handle(e):
        if _wants_hard_backend_failure():
            return False
        return _is_inductor_codegen_failure(e)

    def _retry_catching_backend_refusal(args, kwargs, marker_before):
        """The retry runs inside an `except` block, and Python does not route its exception to a sibling `except`."""
        try:
            return _retry_with_more_budget(args, kwargs, marker_before)
        except backend_errors as e:
            if not _is_backend_refusal_we_handle(e):
                raise
            return _EagerFallbackTaken(
                _give_up_on_backend(e, args, kwargs, marker_before))
        except RuntimeError as e:
            if not _is_no_compiled_frames_error(e):
                raise
            return _EagerFallbackTaken(
                _give_up_on_skipped_frames(e, args, kwargs, marker_before))

    def _note_compiled_ok():
        """An unknown answer (None) counts as packed: under-recording would give wrong gradients."""
        global _PACKED_COMPILED_IN_CHECKPOINT
        # Check the marker first: the probe below can cost a frame walk per compiled call for the rest of the run.
        if _PACKED_COMPILED_IN_CHECKPOINT:
            _COMPILED_OK_LABELS.add(label)
            return
        if _dynamo_is_tracing():
            # Dynamo refuses the probe's accessor builtin.
            return
        if torch.is_inference_mode_enabled():
            # Nothing is saved for backward here; not is_grad_enabled(), which is off in autograd.Function.forward.
            return
        if label in _COMPILED_OK_LABELS:
            return
        answer = _in_non_reentrant_checkpoint()
        if answer is False:
            return
        if answer:
            # Latch the process-wide marker too: leaving it False lets a later refusal by this wrapper outside the
            # region read `packed` as false, latch eager, and leave the compiled
            # pack to an eager recompute, which gives wrong gradients.
            _PACKED_COMPILED_IN_CHECKPOINT = True
        # None means torch could not say: count it as packed, but do not latch the marker on a guess.
        _COMPILED_OK_LABELS.add(label)

    @functools.wraps(eager_func)
    def wrapper(*args, **kwargs):
        if state["eager"]:
            return eager_func(*args, **kwargs)
        if torch.compiler.is_compiling():
            # Inlined by an enclosing compile: skip this, or the graph guards on compiler_off and recompiles.
            return compiled_func(*args, **kwargs)
        if state["compiler_off"] is None:
            state["compiler_off"] = dynamo_tracing_disabled()
        if state["compiler_off"]:
            # Checked before the call: torch raises after the body runs, so an eager retry would run it twice.
            return eager_func(*args, **kwargs)
        marker_before = _PACKED_COMPILED_IN_CHECKPOINT
        try:
            _note_packed_under_checkpoint()
            result, skipped = _call_noting_skipped_frames(compiled_func, args, kwargs)
        except backend_errors as e:
            if not _is_backend_refusal_we_handle(e):
                # Only Inductor's simplifier gaps run eagerly; other backend errors must stay visible.
                raise
            return _give_up_on_backend(e, args, kwargs, marker_before)
        except errors as e:
            if _wants_hard_recompile_failure():
                raise
            result = _retry_catching_backend_refusal(args, kwargs, marker_before)
            if type(result) is _EagerFallbackTaken:
                return result.value
            if result is not _NO_RESULT:
                # Without this, a same-step backend refusal could run eager on a compiled pack.
                _note_compiled_ok()
                return result
            return _give_up(e, args, kwargs)
        except graph_break_errors as e:
            # On torch 2.4 cache exhaustion arrives as our torch.compiler.disable hook; other breaks still raise.
            if _is_recompile_limit_unsupported(e):
                # A refusal raised by the retry must reach the backend fallback.
                result = _retry_catching_backend_refusal(
                    args, kwargs, marker_before)
                if type(result) is _EagerFallbackTaken:
                    return result.value
                if result is not _NO_RESULT:
                    _note_compiled_ok()
                    return result
                return _give_up(e, args, kwargs)
            if not _is_our_own_disabled_hook(e):
                raise
            return _give_up_on_disabled_hook(e, args, kwargs, marker_before)
        except RuntimeError as e:
            # Must stay last: Dynamo's typed errors subclass RuntimeError.
            if not _is_no_compiled_frames_error(e):
                raise
            return _give_up_on_skipped_frames(e, args, kwargs, marker_before)
        else:
            if skipped:
                return _keep_skipped_result(result, marker_before)
            _note_compiled_ok()
            return result

    wrapper._unsloth_compiled_func = compiled_func
    _orig = getattr(compiled_func, "_torchdynamo_orig_callable", None)
    if _orig is not None:
        wrapper._torchdynamo_orig_callable = _orig
    _gcc = getattr(compiled_func, "get_compiler_config", None)
    if _gcc is not None:
        wrapper.get_compiler_config = _gcc

    wrapper._unsloth_fallback_state = state
    wrapper._unsloth_fallback_label = label
    _EAGER_FALLBACK_WRAPPERS.append(weakref.ref(wrapper))
    global _EAGER_FALLBACK_PRUNE_AT
    if len(_EAGER_FALLBACK_WRAPPERS) >= _EAGER_FALLBACK_PRUNE_AT:
        _EAGER_FALLBACK_WRAPPERS[:] = [
            r for r in _EAGER_FALLBACK_WRAPPERS if r() is not None]
        _EAGER_FALLBACK_PRUNE_AT = max(64, 2 * len(_EAGER_FALLBACK_WRAPPERS))
    return wrapper


_EAGER_FALLBACK_WRAPPERS: list = []
_EAGER_FALLBACK_PRUNE_AT: int = 64


def eager_fallback_state() -> dict[str, bool]:
    out = {}
    for ref in _EAGER_FALLBACK_WRAPPERS:
        w = ref()
        if w is not None:
            label = w._unsloth_fallback_label
            out[label] = out.get(label, False) or bool(w._unsloth_fallback_state["eager"])
    return out


_RAISED_INSIDE_CHECKPOINT = False
# Bounded: torch < 2.8 cannot see stale hooks, and a gc pass per step is expensive.
_MAX_CHECKPOINT_SETTLE_ATTEMPTS = 8
_CHECKPOINT_SETTLE_ATTEMPTS = 0


def _checkpoint_hooks_left_installed():
    top = _saved_tensor_hook_accessor()
    if top is None: return _UNKNOWN
    try:
        hooks = top(True)
    except Exception:
        return _UNKNOWN
    return bool(hooks) and _is_checkpoint_pack_hook(hooks[0])


def _settle_abandoned_checkpoint_generator():
    """Collect the checkpoint generator our raise abandoned; its saved-tensor hooks stay installed until then."""
    global _RAISED_INSIDE_CHECKPOINT, _CHECKPOINT_SETTLE_ATTEMPTS
    if not _RAISED_INSIDE_CHECKPOINT: return False
    import gc
    gc.collect()
    _CHECKPOINT_SETTLE_ATTEMPTS += 1
    # A retry inside `except` roots the traceback, so the generator survives gc.
    _left = _checkpoint_hooks_left_installed()
    if (_left is _UNKNOWN or _left) and \
        _CHECKPOINT_SETTLE_ATTEMPTS < _MAX_CHECKPOINT_SETTLE_ATTEMPTS:
        return False
    _RAISED_INSIDE_CHECKPOINT = False
    _CHECKPOINT_SETTLE_ATTEMPTS = 0
    return True


# True only during generate()'s compiled decode of an opted-in model; a list makes Dynamo retrace.
UNSLOTH_DECODE_COMPILE = [False]
# [weakref to an eager stance Unsloth installed (True if torch has none), stance it replaced]
UNSLOTH_EAGER_STANCE_OWNED = []
# Reset per generate() or decode step 1 skips compile.
UNSLOTH_INFERENCE_RUNS = [0]


def unsloth_reset_inference_runs():
    UNSLOTH_INFERENCE_RUNS[0] = 0
    # Older-zoo modules kept by UNSLOTH_COMPILE_OVERWRITE=0 keep their own INFERENCE_RUNS.
    for name, module in list(sys.modules.items()):
        if name.startswith("unsloth_compiled_module_") and type(getattr(module, "INFERENCE_RUNS", None)) is int:
            module.INFERENCE_RUNS = 0


def _owned_stance(entry):
    return True if entry[0] is True else entry[0]()


def _drop_dead_stance(ref):
    owned = UNSLOTH_EAGER_STANCE_OWNED
    # At interpreter shutdown module globals are cleared (None) before this weakref callback runs.
    if owned is None:
        return
    owned[:] = [e for e in owned if e[0] is not ref]


def unsloth_claim_eager_stance(stance, previous = None):
    try:
        ref = True if stance is True else weakref.ref(stance, _drop_dead_stance)
    except TypeError:
        ref = True
    UNSLOTH_EAGER_STANCE_OWNED.append([ref, previous])


def _owned_entry(current):
    for entry in UNSLOTH_EAGER_STANCE_OWNED:
        if entry[0] is True or _owned_stance(entry) is current:
            return entry
    return None


def unsloth_owns_stance(current):
    return _owned_entry(current) is not None


def unsloth_release_stance(current):
    entry = _owned_entry(current)
    UNSLOTH_EAGER_STANCE_OWNED[:] = [e for e in UNSLOTH_EAGER_STANCE_OWNED if e is not entry]
    return None if entry is None else entry[1]


def unsloth_training_stance():
    """Call before training or must-compile forwards: drops the stance Unsloth claimed, not a user's."""
    if torch.compiler.is_compiling():
        return
    UNSLOTH_INFERENCE_RUNS[0] = 0
    if len(UNSLOTH_EAGER_STANCE_OWNED) == 0:
        return
    try:
        import torch._dynamo.eval_frame as eval_frame
    except Exception:
        return
    current = getattr(eval_frame, "_stance", None)
    # An outer stance scope may restore another of ours, so drop ownership only for this object.
    if getattr(current, "stance", None) != "eager_on_recompile" or not unsloth_owns_stance(current):
        return
    previous = unsloth_release_stance(current)
    if previous is not None and hasattr(eval_frame, "_set_stance"):
        eval_frame._set_stance(previous)
    else:
        torch.compiler.set_stance(stance = "default", skip_guard_eval_unsafe = False)


_DECODE_COMPILE_LOCK = threading.Lock()
_DECODE_COMPILE_STATE = {"depth": 0, "stance": None}


@contextlib.contextmanager
def unsloth_decode_compile():
    """Ref-counted for overlapping calls; uses the default stance: eager_on_recompile never compiles new frames."""
    set_stance = getattr(torch.compiler, "set_stance", None)
    with _DECODE_COMPILE_LOCK:
        _DECODE_COMPILE_STATE["depth"] += 1
        if _DECODE_COMPILE_STATE["depth"] == 1:
            UNSLOTH_DECODE_COMPILE[0] = True
            stance = _current_stance()
            _DECODE_COMPILE_STATE["stance"] = stance
            _DECODE_COMPILE_STATE["owned"] = _stance_is_owned()
            if set_stance is not None and stance is not None and stance[0] != "default":
                set_stance("default")
    try:
        yield
    finally:
        with _DECODE_COMPILE_LOCK:
            _DECODE_COMPILE_STATE["depth"] -= 1
            if _DECODE_COMPILE_STATE["depth"] == 0:
                UNSLOTH_DECODE_COMPILE[0] = False
                stance = _DECODE_COMPILE_STATE["stance"]
                _DECODE_COMPILE_STATE["stance"] = None
                if set_stance is not None and stance is not None and stance[0] != "default":
                    set_stance(stance[0], skip_guard_eval_unsafe = stance[1])
                    owned = _DECODE_COMPILE_STATE.pop("owned", None)
                    if owned is not None:
                        _claim_current_stance(owned[1])


_EAGER_DECODE_STATE = threading.local()


def eager_decode_active():
    return getattr(_EAGER_DECODE_STATE, "active", False)


@contextlib.contextmanager
def unsloth_eager_decode():
    previous = eager_decode_active()
    _EAGER_DECODE_STATE.active = not torch.is_grad_enabled() and not torch.compiler.is_compiling()
    try:
        yield
    finally:
        _EAGER_DECODE_STATE.active = previous


@contextlib.contextmanager
def uncompiled_in_this_thread():
    """For background threads: since torch 2.13 is_compiling() is True in every thread while one compiles."""
    previous = eager_decode_active()
    _EAGER_DECODE_STATE.active = True
    try:
        yield
    finally:
        _EAGER_DECODE_STATE.active = previous


_SYS_MODULES = __import__("sys").modules


def zero3_partitioned_training():
    """Under ZeRO-3, compiled code reads partitioned weights as empty placeholders (unsloth#225)."""
    module = _SYS_MODULES.get("transformers.integrations.deepspeed")
    ref = getattr(module, "_hf_deepspeed_config_weak_ref", None)
    config = ref() if ref is not None else None
    return config is not None and config.is_zero3()


def eager_under_zero3(func, compiled):
    """Runs `func` under ZeRO-3, else `compiled`; fixed for a run, so a checkpointed pack and its recompute match."""
    @functools.wraps(compiled)
    def zero3_dispatch(*args, **kwargs):
        if zero3_partitioned_training():
            return func(*args, **kwargs)
        return compiled(*args, **kwargs)
    zero3_dispatch.__wrapped__ = func
    zero3_dispatch._unsloth_compiled_func = compiled
    return zero3_dispatch


def _evaluation_shape_limit():
    """Graph builds allowed per function in evaluation; 0 = no limit."""
    try:
        return max(0, int(os.environ.get("UNSLOTH_EVAL_SHAPE_LIMIT", "16")))
    except ValueError:
        return 16


def _in_evaluation(args):
    # training = False too: a checkpointed training step's no-grad first pass must run like its recompute.
    return not torch.is_grad_enabled() and bool(args) and getattr(args[0], "training", True) is False


def _graphs_built():
    from torch._dynamo.utils import counters
    return counters["stats"].get("unique_graphs", 0)


# One or many rows, times one or many tokens.
_GRAPHS_PER_PARAM_LORA_LAYER = 4


def _is_layer_own_graph(layer, state):
    """PEFT gives each layer with bare-parameter LoRA its own class, so each builds its own graphs."""
    peft_layer = _SYS_MODULES.get("peft.tuners.lora.layer")
    wrapper = getattr(peft_layer, "ParamWrapper", None)
    if wrapper is None or not isinstance(layer, torch.nn.Module):
        return False
    built = state["layers"].get(layer, 0)
    if built >= _GRAPHS_PER_PARAM_LORA_LAYER or not any(isinstance(m, wrapper) for m in layer.modules()):
        return False
    state["layers"][layer] = built + 1
    return True


def _evaluate_with_shape_limit(func, compiled, state, args, kwargs):
    if state["eager"]:
        return func(*args, **kwargs)
    before = _graphs_built()
    out = compiled(*args, **kwargs)
    # Count builds, not input shapes: the tokens per expert change inside the function.
    if _graphs_built() > before and not _is_layer_own_graph(args[0], state):
        state["count"] += 1
        if state["count"] > state["limit"]:
            state["eager"] = True
            logger.warning(
                f"Unsloth: {getattr(func, '__qualname__', func)} was compiled for {state['count']} new shapes in "
                "evaluation. Evaluation runs it without torch.compile from here on; training is unchanged. "
                "UNSLOTH_EVAL_SHAPE_LIMIT sets the limit (0 = none)."
            )
    return out


# Set by Unsloth: (args, kwargs) of a compiled forward outside tracing -> True where its eager original is faster.
EAGER_FORWARD_HOOK = [None]


def _hook_wants_eager(args, kwargs):
    hook = EAGER_FORWARD_HOOK[0]
    return hook is not None and hook(args, kwargs)


def _eager_during_decode(func, compiled):
    """Enclosing compiles trace `func`: nested fullgraph makes accelerate >= 1.13's disabled hooks fatal."""
    limit = _evaluation_shape_limit()
    state = {"count": 0, "eager": False, "limit": limit, "layers": weakref.WeakKeyDictionary()}

    @functools.wraps(compiled)
    def dispatch(*args, **kwargs):
        if (torch.compiler.is_compiling() or eager_decode_active() or zero3_partitioned_training()
                or _hook_wants_eager(args, kwargs)):
            return func(*args, **kwargs)
        if limit and _in_evaluation(args):
            return _evaluate_with_shape_limit(func, compiled, state, args, kwargs)
        return compiled(*args, **kwargs)
    dispatch.__wrapped__ = func
    dispatch._unsloth_compiled_func = compiled
    return dispatch


def _stance_is_owned():
    try:
        import torch._dynamo.eval_frame as eval_frame
        current = eval_frame._stance
    except Exception:
        current = None
    return _owned_entry(current)


def _claim_current_stance(previous = None):
    try:
        import torch._dynamo.eval_frame as eval_frame
        unsloth_claim_eager_stance(eval_frame._stance, previous)
    except Exception:
        unsloth_claim_eager_stance(True, previous)


def _current_stance():
    try:
        import torch._dynamo.eval_frame as eval_frame
        return (eval_frame._stance.stance, eval_frame._stance.skip_guard_eval_unsafe)
    except Exception:
        return None


_VLLM_ATTN_IMPLEMENTATIONS = ("vllm", "vllm_mla")


def _runs_inside_vllm(args):
    """vLLM traces with fullgraph, which refuses a torch.compiler.disable'd frame."""
    config = getattr(args[0], "config", None) if args else None
    return getattr(config, "_attn_implementation", None) in _VLLM_ATTN_IMPLEMENTATIONS


def torch_compiler_disable_unless_decode(func = None, *, recursive = False):
    """Not disabled while Dynamo traces a compiled decode step, which would graph-break at every layer."""
    if func is None:
        return functools.partial(torch_compiler_disable_unless_decode, recursive = recursive)
    func = getattr(func, "_unsloth_undisabled", func)
    disabled = torch.compiler.disable(func, recursive = recursive)

    @functools.wraps(func)
    def forward(*args, **kwargs):
        if torch.compiler.is_compiling():
            if UNSLOTH_DECODE_COMPILE[0] or _runs_inside_vllm(args):
                return func(*args, **kwargs)
        elif eager_decode_active():
            return func(*args, **kwargs)
        return disabled(*args, **kwargs)
    forward._unsloth_undisabled = func
    return forward


_NO_NATIVE_BF16 = None


def _devices_without_native_bf16():
    global _NO_NATIVE_BF16
    if _NO_NATIVE_BF16 is None:
        found = set()
        try:
            if torch.cuda.is_available() and torch.version.hip is None:
                found = {("cuda", i) for i in range(torch.cuda.device_count())
                         if torch.cuda.get_device_capability(i) < (8, 0)}
        except Exception:
            pass
        _NO_NATIVE_BF16 = frozenset(found)
    return _NO_NATIVE_BF16


def _bf16_on(devices, args, kwargs):
    for value in (*args, *kwargs.values()):
        if (isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16
                and (value.device.type, value.device.index) in devices):
            return True
    return False


def _eager_for_bf16_without_native_support(func, compiled):
    """Inductor skips bf16 on sm < 80, and from torch 2.13 a skipped fullgraph call raises."""
    @functools.wraps(compiled)
    def wrapper(*args, **kwargs):
        if not torch.compiler.is_compiling():
            devices = _NO_NATIVE_BF16 if _NO_NATIVE_BF16 is not None else _devices_without_native_bf16()
            if devices and _bf16_on(devices, args, kwargs):
                return func(*args, **kwargs)
        return compiled(*args, **kwargs)
    wrapper.__wrapped__ = func
    wrapper._unsloth_compiled_func = getattr(compiled, "_unsloth_compiled_func", compiled)
    return wrapper


_ONE_LAYER_CACHE_METHODS = ("get_compression_tail", "update_compressed_states")


class _OneLayerCache:
    """The cache as one layer sees it: `cache.layers[layer_idx]` in a compiled forward builds a graph per layer."""

    def __init__(self, cache, layer):
        self.cache = cache
        self.layer = layer

    def get_compression_tail(self, layer_idx, name = "indexer"):
        return self.layer.compression_tails.get(name)

    def update_compressed_states(self, states, layer_idx, *args, **kwargs):
        return self.layer.update_compressed_states(states, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.__dict__["cache"], name)


def _with_one_layer_cache(func, compiled):
    # All Unsloth Zoo code licensed under LGPLv3
    """Hands indexers and compressors their own layer's cache, so all layers share one set of graphs."""
    code = getattr(inspect.unwrap(func), "__code__", None)
    if code is None or not set(_ONE_LAYER_CACHE_METHODS) & set(code.co_names):
        return compiled
    from transformers.cache_utils import Cache

    def view(value, layer_idx):
        if not isinstance(value, Cache) or any(
            getattr(type(value), name, None) is not getattr(Cache, name, None) for name in _ONE_LAYER_CACHE_METHODS
        ):
            return value
        layers = getattr(value, "layers", ())
        layer = layers[layer_idx] if layer_idx < len(layers) else None
        return _OneLayerCache(value, layer) if hasattr(layer, "compression_tails") else value

    @functools.wraps(compiled)
    def run(*args, **kwargs):
        layer_idx = getattr(args[0], "layer_idx", None) if args else None
        if layer_idx is not None:
            args = tuple(view(value, layer_idx) for value in args)
            kwargs = {name: view(value, layer_idx) for name, value in kwargs.items()}
        return compiled(*args, **kwargs)
    return run


def torch_compile_with_fallback(fullgraph = False, **compile_kwargs):
    """Applied directly by generated modules, so it must unwrap already-compiled functions itself."""
    def _decorate(func):
        func = unwrap_already_compiled(func)
        if UNSLOTH_COMPILE_DISABLE:
            return func
        compiled = _with_one_layer_cache(func, torch.compile(func, fullgraph = fullgraph, **compile_kwargs))
        if fullgraph:
            compiled = _fall_back_to_eager_on_recompile_limit(
                compiled, func, getattr(func, "__qualname__", None) or repr(func),
            )
            return _eager_for_bf16_without_native_support(func, _eager_during_decode(func, compiled))
        return _eager_during_decode(func, compiled)
    return _decorate


def apply_pending_eager_fallbacks() -> int:
    """Call at a step boundary: a wrapper out of budget mid-step stays compiled for the rest of that step."""
    # Must precede every early return.
    global _PACKED_COMPILED_IN_CHECKPOINT, _CHECKPOINT_PROBE_MISSES
    _PACKED_COMPILED_IN_CHECKPOINT = False
    _CHECKPOINT_PROBE_MISSES = 0
    _COMPILED_OK_LABELS.clear()
    _settled = _settle_abandoned_checkpoint_generator()
    if _RAISED_INSIDE_CHECKPOINT and not _settled:
        logger.warning_once(
            "Unsloth: a checkpoint region left by the compile-mode fallback has "
            "not been finalised yet, so its saved-tensor hooks are still "
            "installed. Retry the step outside the `except` block (or clear the "
            "exception first) so the region can close."
        )
    live = [w for w in (ref() for ref in _EAGER_FALLBACK_WRAPPERS)
            if w is not None]
    # Also match by label: a wrapper built inside a forward is collected before the boundary arrives.
    if not _PENDING_EAGER_LABELS and \
        not any(w._unsloth_fallback_state.get("pending_eager") for w in live):
        # A give-up outside a checkpoint never gets a pending entry to expire.
        _RECENT_EAGER_LABELS.clear()
        # Nothing to flip, but a collected borrower would leave limits raised; restore only if idle.
        _restore_recompile_limits_if_idle()
        return 0
    flipped = 0
    for w in live:
        if not w._unsloth_fallback_state["eager"]:
            flipped += 1
        w._unsloth_fallback_state["eager"] = True
        w._unsloth_fallback_state["pending_eager"] = False
    _LATCHED_EAGER_LABELS.update(_PENDING_EAGER_LABELS)
    _PENDING_EAGER_LABELS.clear()
    _RECENT_EAGER_LABELS.clear()
    _COMPILED_OK_LABELS.clear()
    _restore_recompile_limits()
    return flipped


def force_eager_fallback(only_if_already_triggered: bool = True) -> int:
    """Returns how many call sites are eager; on 0 the caller should re-raise rather than retry."""
    live = [w for w in (ref() for ref in _EAGER_FALLBACK_WRAPPERS)
            if w is not None]
    # Label sets count too: a wrapper collected before backward keeps its failure record only there.
    if only_if_already_triggered and not (
            _RECENT_EAGER_LABELS or _PENDING_EAGER_LABELS or any(
            w._unsloth_fallback_state["eager"]
            or w._unsloth_fallback_state.get("pending_eager")
            for w in live)):
        return 0
    for w in live:
        w._unsloth_fallback_state["eager"] = True
        w._unsloth_fallback_state["pending_eager"] = False
        _label = getattr(w, "_unsloth_fallback_label", None)
        if _label is not None: _LATCHED_EAGER_LABELS.add(_label)
    # Settle deferrals too, or a rebuilt per-call wrapper reads the still-pending label and compiles.
    _LATCHED_EAGER_LABELS.update(_PENDING_EAGER_LABELS)
    _PENDING_EAGER_LABELS.clear()
    _RECENT_EAGER_LABELS.clear()
    _restore_recompile_limits()
    # Count latched labels, not live objects: a call site with no live wrapper is still eager.
    return max(len(live), len(_LATCHED_EAGER_LABELS))


def _is_checkpoint_wrapper(func):
    return getattr(getattr(func, "__code__", None), "co_name", "") == "forward_with_checkpointing" \
        and callable(getattr(func, "__wrapped__", None))


def checkpointed_forward_body(forward):
    return forward.__wrapped__ if _is_checkpoint_wrapper(forward) else forward


def keep_layer_checkpointing(cls, attr_name, replaced):
    """transformers >= 5.23's wrapper stops checkpointing once replaced, so re-wrap the class."""
    if attr_name != "forward" or not isinstance(cls, type) or not _is_checkpoint_wrapper(replaced):
        return
    if _is_checkpoint_wrapper(cls.__dict__.get("forward")):
        return
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return
    if issubclass(cls, GradientCheckpointingLayer) and "__init_subclass__" in GradientCheckpointingLayer.__dict__:
        GradientCheckpointingLayer.__init_subclass__.__func__(cls)
pass


def without_unset_kernel_funcs(forward):
    """transformers >= 5.26 reads `_kernel_funcs`, which classes copied by Unsloth's compiler lack."""
    inner = getattr(forward, "__wrapped__", None)
    code = getattr(forward, "__code__", None)
    filename = str(getattr(code, "co_filename", "")).replace("\\", "/")
    if inner is None or "/kernels/" not in filename or "_kernel_funcs" not in getattr(code, "co_names", ()):
        return forward

    @functools.wraps(forward)
    def reference(self, *args, **kwargs):
        if "_kernel_funcs" in self.__dict__:
            return forward(self, *args, **kwargs)
        return inner(self, *args, **kwargs)

    return reference


_REPLACED_FUNCTIONS = {}


def _library_function(target_obj, attr_name, current):
    """The function that stood at target_obj.attr_name before any patch_function call. Every load patches
    again, by then over our own replacement, or over a class the compiler wrote from its source."""
    name, module = (getattr(target_obj, key, None) for key in ("__name__", "__module__"))
    if str(module).startswith("unsloth_compiled_module_"):
        return without_unset_kernel_funcs(_REPLACED_FUNCTIONS.get((name, attr_name), current))
    if getattr(current, "_unsloth_replacement", False):
        return _REPLACED_FUNCTIONS.get((module, name, attr_name), current)
    return current
pass


def _remember_replaced(target_obj, attr_name, library_func, new_func):
    name, module = (getattr(target_obj, key, None) for key in ("__name__", "__module__"))
    _REPLACED_FUNCTIONS[(name, attr_name)] = _REPLACED_FUNCTIONS[(module, name, attr_name)] = library_func
    try:
        new_func._unsloth_replacement = True
    except AttributeError:
        pass
pass


def patch_function(
    target_obj: Any,
    attr_name: str,
    new_func: Callable, 
    force: bool = False,
    store_original: bool = True, 
    match_level: str = "strict",
    fullgraph = None,
    dynamic = True,
) -> bool:
    if not hasattr(target_obj, attr_name):
        if UNSLOTH_ENABLE_LOGGING:
            logger.error(f"Unsloth: Attribute '{attr_name}' not found on {target_obj.__name__}")
        return False

    original_func = getattr(target_obj, attr_name)
    library_func = _library_function(target_obj, attr_name, original_func)

    if fullgraph is not None and type(fullgraph) is bool and not UNSLOTH_COMPILE_DISABLE:
        # A bare `.__wrapped__` drops a bound method's receiver and fails on an OptimizedModule.
        new_func = unwrap_already_compiled(new_func)
        original_func = unwrap_already_compiled(original_func)
        library_func = unwrap_already_compiled(library_func)
        _eager_func = new_func
        # torch 2.11+ refuses to re-compile a compiled bound method; eager is still correct.
        try:
            new_func = torch.compile(
                new_func,
                fullgraph = fullgraph,
                dynamic = dynamic,
                options = torch_compile_options,
            )
        except Exception as exception:
            _label = f"{getattr(target_obj, '__name__', target_obj)}.{attr_name}"
            logger.warning(
                f"Unsloth: torch.compile refused to wrap {_label}; running it "
                f"eagerly. ({type(exception).__name__}: {exception})"
            )
            new_func = _eager_func
        else:
            if fullgraph:
                new_func = _fall_back_to_eager_on_recompile_limit(
                    new_func, _eager_func,
                    f"{getattr(target_obj, '__name__', target_obj)}.{attr_name}",
                )
            new_func = _eager_during_decode(_eager_func, new_func)
    pass

    _old_cache_name = _renamed_cache_param(original_func, new_func)
    if _old_cache_name is not None:
        new_func = adapt_cache_kwarg(new_func, _old_cache_name)
    pass

    if store_original:
        unique_name = _get_unique_storage_name(target_obj, attr_name)
        setattr(target_obj, unique_name, library_func)
    pass

    if not force:
        is_safe, reason = can_safely_patch(original_func, new_func, match_level)
        if not is_safe:
            if UNSLOTH_ENABLE_LOGGING:
                logger.error(f"Unsloth: Skipped {target_obj.__name__}.{attr_name}\nReason: {reason}")
            return False
    pass
    try:
        setattr(target_obj, attr_name, new_func)
        _remember_replaced(target_obj, attr_name, library_func, new_func)
        keep_layer_checkpointing(target_obj, attr_name, original_func)
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: Patched {target_obj.__name__}.{attr_name}.")
        return True
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.error(f"Unsloth: Failed to patch {target_obj.__name__}.{attr_name}: {e}")
        return False
pass


def patch_function_past_key_values(
    target_obj: Any,
    attr_name: str,
    new_functions: Union[Callable, List[Callable]], 
    force: bool = False,
    store_original: bool = True, 
    match_level: str = "strict",
    fullgraph = None,
    dynamic = True,
) -> bool:
    if not hasattr(target_obj, attr_name):
        if UNSLOTH_ENABLE_LOGGING:
            logger.error(f"Unsloth: Attribute '{attr_name}' not found on {target_obj.__name__}")
        return False

    original_func = getattr(target_obj, attr_name)
    try:
        old_keys = inspect.signature(original_func).parameters.keys()
    except:
        logger.error(f"Unsloth: Cannot inspect {target_obj.__name__}")
        return False
    success = False
    error = ""
    for func in new_functions:
        try:
            new_keys = inspect.signature(func).parameters.keys()
        except Exception as e:
            error = str(e)
            continue
        for key in ("past_key_value", "past_key_values",):
            if key in new_keys and (key in old_keys or (
                key == "past_key_values" and "cache" in old_keys and "cache" not in new_keys
            )):
                try:
                    success = patch_function(
                        target_obj = target_obj,
                        attr_name = attr_name,
                        new_func = func, 
                        force = force,
                        store_original = store_original,
                        match_level = match_level,
                        fullgraph = fullgraph,
                        dynamic = dynamic,
                    )
                    if success: break
                except Exception as e:
                    error = str(e)
                    continue
    if not success and UNSLOTH_ENABLE_LOGGING:
        logger.error(f"Unsloth: Failed to patch {target_obj.__name__}.{attr_name}: {error}")
    return success
pass


def restore_original(
    target_obj: Any,
    attr_name: str,
) -> bool:
    unique_name = _get_unique_storage_name(target_obj, attr_name)

    if not hasattr(target_obj, unique_name):
        if UNSLOTH_ENABLE_LOGGING:
            logger.error(f"Unsloth: No stored original found for {attr_name} (looked for {unique_name})")
        return False

    try:
        original_func = getattr(target_obj, unique_name)
        setattr(target_obj, attr_name, original_func)
        delattr(target_obj, unique_name)
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: Restored original {attr_name}")
        return True
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.error(f"Unsloth: Failed to restore {attr_name}: {e}")
        return False


# Stash the original once: patch_function would re-stash our forward.
def patch_forced_float32(target_obj, attr_name, new_func, **kwargs):
    stashed = _get_unique_storage_name(target_obj, attr_name) in vars(target_obj)
    return patch_function(target_obj, attr_name, new_func, store_original = not stashed, **kwargs)


def undo_forced_float32(target_obj, attr_name):
    if target_obj is not None and _get_unique_storage_name(target_obj, attr_name) in vars(target_obj):
        restore_original(target_obj, attr_name)


def other_family_load(family_pattern):
    """Another family's load must not repatch or undo this family's classes under a live model."""
    import os, re
    name = os.environ.get("UNSLOTH_MODEL_NAME", "").lower().replace("-", "_")
    return bool(name) and re.search(family_pattern, name) is None


