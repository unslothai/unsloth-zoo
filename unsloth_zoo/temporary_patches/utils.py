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

# Fastpath: output classes sometimes drop args.
global PROCESS_RETURN_ALLOWED_TYPES
PROCESS_RETURN_ALLOWED_TYPES = {}
# transformers 5.24 renamed past_key_values / cache_params to `cache`; old names are aliases until 5.40.
_OLD_CACHE_NAMES = ("past_key_values", "cache_params")
_OUTPUT_CACHE_FIELD = {}


def _output_cache_renames(output_class):
    """{old key: field} for the cache fields 5.24 renamed on this output class, e.g. past_key_values -> cache,
    depth_decoder_past_key_values -> depth_decoder_cache (CSM); empty before 5.24."""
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
    """Hand an output class its own cache field names, so 5.24's deprecated-alias path (and its warning) is skipped
    and a renamed field without an alias (CsmOutputWithPast.depth_decoder_cache) is not dropped."""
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
    """Keyword `func` takes the KV cache under: `cache` from transformers 5.24, else the older name it declares.

    Use it when calling a stock forward / mask factory so 5.24 gets `cache` (no deprecation warning) and older
    releases keep `past_key_values` / `past_key_value` / `cache_params`.
    """
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return default
    for name in ("cache", "past_key_values", "past_key_value", "cache_params"):
        if name in params:
            return name
    return default


def output_cache(outputs):
    """The cache a model output carries: field `cache` from transformers 5.24, `past_key_values` before."""
    if outputs is None:
        return None
    getter = getattr(outputs, "get", None)
    if getter is None:
        return getattr(outputs, "past_key_values", None)
    cache = getter("cache", None)
    return getter("past_key_values", None) if cache is None else cache


def _renamed_cache_param(original_func, new_func):
    """Old cache name new_func declares where the stock function now takes `cache`, else None."""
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
    """new_func declaring `old_name`, exposed as declaring `new_name` in the same position.

    transformers 5.24 callers pass `cache=`; a replacement written against `past_key_values` would see it
    land in **kwargs and run with no cache (decode attends to the new token only), and the signature
    check refuses the patch outright. The wrapper renames the keyword back, positional calls are unchanged.
    """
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
    """adapt_cache_kwarg(func, old_name) when func still declares old_name and not new_name, else func."""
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
    """ CausalLMOutputWithPast(...) might change arguments! """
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

# Get Unpack (Python 3.10 lacks t.Unpack).
try:
    t_Unpack = t.Unpack
except:
    from typing_extensions import Unpack as t_Unpack
# Mid-session upgrades: clear sys.modules for PIL; numpy/scipy C extensions need a restart.
import sys as _sys
from importlib.metadata import version as _get_pkg_version
try:
    from packaging.version import parse as parse_version
except Exception:
    parse_version = None # Fall back to raw string compare below.

# numpy: C extensions cannot be reloaded, so must restart.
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
        pass # Best-effort; non-critical if importlib.metadata is unavailable.

# PIL: fixable by clearing sys.modules.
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

# Windows ROCm torch lacks the torch.distributed C-extensions torchao imports; only if the torchao import fails does a
# sys.meta_path hook stub torchao, so transformers can still define TorchAoHfQuantizer; ROCm/TheRock issue 3284.
import sys as _sys_rocm_stub, types as _types_rocm_stub
from importlib.abc import MetaPathFinder as _MetaPathFinder, Loader as _Loader
from importlib.machinery import ModuleSpec as _ModuleSpec


# Chains sentinel attributes via metaclass; peft isinstance needs real AffineQuantizedTensor.
class _ROCmSentinelMeta(type):
    def __getattr__(cls, name):
        # Dunders must miss: a sentinel __wrapped__ sends inspect.unwrap down an endless chain.
        if name.startswith("__"):
            raise AttributeError(name)
        child = _ROCmSentinelMeta(name, (), {"__module__": cls.__module__})
        setattr(cls, name, child)
        return child


def _rocm_make_sentinel(attr, parent_name):
    """Return a sentinel class that is a proper type (works in isinstance())."""
    return _ROCmSentinelMeta(attr, (), {"__module__": parent_name})


def _rocm_make_torchao_stub(name):
    """Create a stub module for a torchao path.

    Sub-module imports get module stubs via the meta_path finder; direct
    attribute access returns a sentinel CLASS so isinstance() works (always
    False, since no real weight is an instance of the sentinel).
    """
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
    """Loader that creates a recursive stub module for any torchao path."""

    def create_module(self, spec):
        return _rocm_make_torchao_stub(spec.name)

    def exec_module(self, module):
        pass  # _rocm_make_torchao_stub already configured it


class _ROCmTorchaoFinder(_MetaPathFinder):
    """Intercepts torchao.* imports on Windows ROCm where torch.distributed is incomplete."""
    _loader = _ROCmTorchaoLoader()

    def find_spec(self, fullname, path, target=None):
        if fullname == "torchao" or fullname.startswith("torchao."):
            from importlib.machinery import ModuleSpec as _MS
            return _MS(fullname, self._loader, is_package=True)
        return None

    def find_module(self, fullname, path=None):   # Python < 3.12 shim
        return None


# Windows+ROCm only: torchao crashes without torch.distributed; else the stub fakes torchao.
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
        # On Windows ROCm, a failed torchao import installs the sys.meta_path hook so later `import torchao.*` gets a harmless stub.
        _sys_rocm_stub.meta_path.insert(0, _ROCmTorchaoFinder())

# Keep _rocm_make_torchao_stub, _rocm_make_sentinel and _ROCmSentinelMeta alive: the loader and sentinel classes call them at runtime.
del _ROCmTorchaoLoader, _ROCmTorchaoFinder
del _MetaPathFinder, _Loader, _ModuleSpec, _sys_rocm_stub, _types_rocm_stub
del _is_windows_rocm

_TORCHVISION_BROKE = (
    "***** Please update and reinstall torchvision - it broke! "
    "`pip install --upgrade --force-reinstall --no-cache-dir torchvision` *****"
)

# A torchao built for newer torch imports symbols such as ScalingType from torch.nn.functional; on an older pinned torch that ImportError names neither package.
_TORCHAO_TORCH_SYMBOLS = ("ScalingType", "ScalingGranularity", "Float8Tensor")


def _torchao_is_newer_than_torch(message):
    """Is this ImportError torchao reaching into a torch that lacks the symbol?

    Narrow on purpose: both the symbol and the failing module must be torch's,
    so unrelated errors keep their own text.
    """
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
    """Name both versions, because the raw error names neither."""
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
        # No release raises this alone (0.25 ships io/video.py, 0.26 dropped it), so only a half-installed torchvision
        # reaches it; match only the MISSING-MODULE form, since a cannot-import-name error shares the substring.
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
    # Torchvision ops mismatched with torch fail as RuntimeError in _meta_registrations at register_fake of torchvision::nms, not as ImportError.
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
    """ Latest transformers also deletes output_attentions and output_hidden_states """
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


# Latest transformers 4.54.0 changed to TransformersKwargs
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
    # No more FlashAttentionKwargs can ignore!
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
    # New transformers changed KwargsForCausalLM to TransformersKwargs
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
    """Canonicalize annotations so List[int]/typing.List[int]/list[int] match."""
    if annotation is EMPTY:
        return EMPTY

    if hasattr(t, "get_origin"):
        origin = t.get_origin(annotation)
        if origin is not None:
            args = t.get_args(annotation)
            args = tuple(canonicalize_annotation(arg) for arg in args)
            # Canonicalize origin (types.UnionType -> typing.Union) so `int | str` and `Union[int, str]` match.
            origin = TYPE_MAPPINGS.get(origin, origin)
            return (origin, args)
    return TYPE_MAPPINGS.get(annotation, annotation)
pass
def canonicalize_annotation(annotation: Any) -> Any:
    annotation = _canonicalize_annotation(annotation)
    if type(annotation) is tuple and len(annotation) == 2:
        # Dedupe and sort Union args, e.g. Union[str, List[str], list[str]] -> Union[str, list[str]]; sort key str(x) since sets are unordered.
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
    """Fingerprint for comparing function signatures.

    Returns: [{'name': str, 'kind': int, 'is_required': bool, 'annotation': Any}]
    """
    try:
        signature = inspect.signature(func)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Unsloth: Cannot inspect function signature: {e}")
    fingerprint = []
    signature_parameters = signature.parameters.values()
    
    for kk, param in enumerate(signature_parameters):
        param_name = str(param.name)
        param_kind = param.kind.value # 4 is type VAR_KEYWORD **kwargs
        annotation = param.annotation

        if "kwargs" in param_name.lower():
            param_name = "kwargs"
            if \
                (param_kind == VAR_KEYWORD_ID) and \
                (annotation == EMPTY) and \
                (len(signature_parameters)-1 == kk):
                annotation = (t_Unpack, (t_TypedDictMeta,),)
        pass
        # forward(self, x) with untyped x -> torch.Tensor.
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
            'is_required': param.default is EMPTY, # True = required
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
    """
    Check if it's safe to patch original_func with new_func.
    """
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
            # Check removed flags must not have any gaps!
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
                            # Hole seen but ignore args, kwargs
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
        # transformers 4.54.0 dropped output_attentions and output_hidden_states; tolerate exactly that removal and nothing else.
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
                # Last chance: *args, **kwargs replacement.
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
    """Unique attribute name for stashing the original function."""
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
    """Dynamo's cache-exhaustion exceptions on whichever torch is installed.

    Looked up by name: torch 2.6 to 2.11 do not agree on which exist, and a
    missing one must not stop the tuple from being built.
    """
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
    """torch 2.8 added this; 2.4 to 2.7 cannot read the hook stack. Its own
    function so a test can stand in for an older torch without writing to the
    read-only `torch._C._autograd`."""
    return getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
# CheckpointFunction.forward and .backward are the reentrant path's own frames (both take a ctx); reentrant recompute
# re-differentiates, so a mode flip cannot strand it.
_REENTRANT_FRAMES = ("forward", "backward")

# checkpoint_sequential opens no region of its own and runs its LAST segment outside every checkpoint, so the catch-all below must skip it.
_SEQUENTIAL_FRAME = "checkpoint_sequential"

# torch 2.15 moved `checkpoint`'s body into `_checkpoint_impl`, also entered via `_CheckpointedFunction.__call__`.
_ENTRY_FRAMES = ("checkpoint", "_checkpoint_impl")
_PASS_THROUGH_FRAMES = (_SEQUENTIAL_FRAME, "__call__")


def _frame_local(frame, name):
    """One local off a live frame, `_UNKNOWN` when it is not there."""
    try:
        return frame.f_locals.get(name, _UNKNOWN)
    except Exception:
        return _UNKNOWN


def _walk_for_checkpoint_frame():
    """The pre-2.8 answer: is any `torch.utils.checkpoint` frame on the stack?

    Never depth-capped: `checkpoint()` sits well over 60 frames above the
    compiled call under nested module dispatch, so stopping early answered "no
    region" and switched to eager inside one. The decision paths (give-up,
    `_in_non_reentrant_checkpoint`) are bounded instead by the bump caps, to a
    handful of calls per process.

    The one hot-path caller is the per-call probe on a torch with no hook
    accessor: 11.2us at depth 60, 33.2us at depth 200, versus 0.13us for the
    call itself. It pays instead with a per-step budget of 64 misses in
    `_probe_walk`, reset each step by `apply_pending_eager_fallbacks`; going
    over answers False, costing only an optimistic latch, and the give-up path
    re-derives the answer unbudgeted before anything acts on it.

    Frames rather than the accessor because 2.4 to 2.7 expose none, and None
    there would quietly restore the old behaviour on releases pyproject still
    supports. The module file is stable across every supported version.

    A reentrant region does not end the walk: it nests inside non-reentrant
    checkpointing, whose outer region a mode flip strands just the same, so skip
    its own `checkpoint` frame (the next one outward) and keep scanning.
    """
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
                pass                            # keep scanning outward
            elif name in _REENTRANT_FRAMES:
                # checkpoint_sequential's per-segment closure is also named forward here, so only the ctx local tells it from the autograd Function frames.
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
    """Checkpoint's "recomputation finished" signal, as an except-able tuple.

    Private and version-dependent, so resolve by name and fall back to an empty
    tuple, which `except` accepts and never matches."""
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
    """Is this `torch.utils.checkpoint`'s own pack hook?"""
    return (getattr(pack, "__module__", "") == "torch.utils.checkpoint" and
            getattr(pack, "__qualname__", "").startswith(
                ("_checkpoint_hook", "_recomputation_hook")))


def _in_non_reentrant_checkpoint():
    """Are we inside a `use_reentrant = False` region? None when torch cannot say.

    The only saved-tensor hooks `torch.utils.checkpoint` installs are the
    non-reentrant path's two, whose qualnames (unchanged from 2.6 to current
    main) separate the forward pack from the backward recompute. The accessor
    arrived in 2.8, so 2.6 and 2.7 answer None and keep the old behaviour.
    Reentrant checkpointing installs no hooks and answers False, rightly: it
    re-differentiates what it recomputes, so a mode flip cannot strand it.

    Only the TOP of the hook stack is reported, and a user's own
    `saved_tensors_hooks`/`save_on_cpu` entered inside the region sits above
    ours, so an unrecognised hook is "cannot tell from here", not "no region":
    ask the frames instead.

    The walk is deliberately NOT put on `_probe_walk`'s miss budget, even though
    `_note_compiled_ok` calls this on every successful compiled call. Budgeting
    it means a spent budget has to answer something, and both answers are wrong
    somewhere: False loses a compiled pack that really was under a checkpoint,
    and None gets recorded as a possible pack, which on a generation-heavy GRPO
    step marks uncheckpointed inference calls as packed and re-raises on the
    first codegen refusal -- the exact failure this module exists to prevent.
    A definite answer per call is worth the walk; the cost is instead removed by
    not asking, see `_note_compiled_ok`.
    """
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


# Set when compiled code ran under a non-reentrant checkpoint pack hook; the in-region check is
# false once forward returns, so latching mid-step forces eager recompute (abort or wrong grads).
_PACKED_COMPILED_IN_CHECKPOINT = False


def _dynamo_is_tracing():
    """True while Dynamo is compiling the caller, across the supported torches."""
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


# Caps fruitless stack walks per step (_CHECKPOINT_PROBE_MISS_BUDGET; the walk is the only signal
# without a hook accessor), reset each step and on latch; non-reentrant usually latches early.
_CHECKPOINT_PROBE_MISSES = 0
_CHECKPOINT_PROBE_MISS_BUDGET = 64


def _probe_walk():
    """The walk, on this step's remaining budget. False once it is spent."""
    global _CHECKPOINT_PROBE_MISSES
    if _CHECKPOINT_PROBE_MISSES >= _CHECKPOINT_PROBE_MISS_BUDGET: return False
    if _walk_for_checkpoint_frame():
        _CHECKPOINT_PROBE_MISSES = 0
        return True
    _CHECKPOINT_PROBE_MISSES += 1
    return False


def _note_packed_under_checkpoint():
    """Cheap probe, run per compiled call: the hook accessor only, no frame walk.

    Skipped while Dynamo is tracing: this sits in the wrapper body, so a nested
    compiled region traces it, and the accessor is a pybind builtin Dynamo
    refuses to enter ("Attempted to call function marked as skipped
    torch._C._autograd...._top_saved_tensors_default_hooks"), which under
    `fullgraph = True` is fatal rather than a graph break -- it killed
    Gemma4_(E2B)-Vision at cell 15. Nothing is lost: the answer is meaningless
    mid-trace, and the same wrapper is entered from eager on the call that packs.
    """
    global _PACKED_COMPILED_IN_CHECKPOINT
    if _PACKED_COMPILED_IN_CHECKPOINT or _dynamo_is_tracing():
        return
    # Inference mode, NOT `is_grad_enabled()`. Grad-off looks like the exact
    # test -- nothing packed, no backward owed -- but `autograd.Function.forward`
    # runs with grad DISABLED and Unsloth's gradient checkpointing IS a custom
    # Function, so every patched kernel inside a checkpointed forward sees grad
    # off; gating on it skipped the probe in the one place it must fire and sent
    # Gemma4_(E2B)-Vision back to aborting on the checkpoint assert. An autograd
    # Function does not enter inference mode, and generation runs under it, so
    # this keeps the win without the hole.
    if torch.is_inference_mode_enabled():
        return
    top = _saved_tensor_hook_accessor()
    if top is None:
        # torch < 2.8 has no accessor, so ask the frames. Latching regardless
        # marked EVERY call on 2.4-2.7 as packed, making `_give_up` rethrow -- the
        # one path this wrapper exists to avoid. Dropping the observation was
        # wrong the other way: the give-up walk only sees a region open around
        # the FAILING call, so a layer that packed compiled and returned got
        # latched eager by a later wrapper exhausting the budget outside any
        # region. Self-limiting: the flag latches on the first hit.
        if _probe_walk(): _PACKED_COMPILED_IN_CHECKPOINT = True
        return
    try:
        hooks = top(True)                       # ignore_is_tracing
    except Exception:
        _PACKED_COMPILED_IN_CHECKPOINT = True
        return
    if not hooks:
        return                                  # no region open, definitively
    if _is_checkpoint_pack_hook(hooks[0]):
        _PACKED_COMPILED_IN_CHECKPOINT = True
        return
    # Only the TOP of the stack is reported, and a user's own
    # `saved_tensors_hooks` / `save_on_cpu` entered inside the region sits above
    # ours, so an unrecognised hook is "cannot tell from here", not "no region":
    # ask the frames, as `_in_non_reentrant_checkpoint` does. Cheap enough here,
    # reached only under a foreign hook and latching on the first hit.
    if _probe_walk(): _PACKED_COMPILED_IN_CHECKPOINT = True


def _wants_hard_recompile_failure():
    """Did the user ask Dynamo to make cache exhaustion fatal?

    torch raises FailOnRecompileLimitHit from two branches with the same class
    -- this flag, and fullgraph=True -- so the exception cannot tell them
    apart. Falling back to eager is right for the second and wrong for the
    first, whose whole purpose is to stop the run. Read the flag instead.
    Renamed in 2.7 (fail_on_cache_limit_hit -> fail_on_recompile_limit_hit)
    with the old name kept as an alias, so check both to cover 2.6.
    """
    try:
        import torch._dynamo.config as _config
    except Exception:
        return False
    return bool(getattr(_config, "fail_on_recompile_limit_hit", False) or
                getattr(_config, "fail_on_cache_limit_hit", False))


def _disabled_hook_graph_break_error():
    """Dynamo's graph-break exception, if this torch has one."""
    try:
        import torch._dynamo.exc as _exc
    except Exception:
        return ()
    _e = getattr(_exc, "Unsupported", None)
    if isinstance(_e, type) and issubclass(_e, BaseException):
        return (_e,)
    return ()


def _wants_hard_backend_failure():
    """Did the caller ask for a backend codegen failure to be fatal?

    Its own switch rather than a reuse of `_wants_hard_recompile_failure`:
    that one reads a Dynamo config flag about the recompile budget, which says
    nothing about codegen. Off by default, so the shipped behaviour is the
    fallback; on, so this repo's tests can assert the exception still escapes
    and a user chasing a backend bug can see it.

    `os` is imported inside the function: this module has no module-level
    `import os`, and the read has to be live anyway, since a test that sets the
    variable after import must still be seen.
    """
    import os
    return os.environ.get("UNSLOTH_HARD_BACKEND_FAILURE", "0") == "1"


def _is_inductor_codegen_failure(e):
    """True only when Inductor itself refused to generate code.

    `_backend_compile_errors` has to include `BackendCompilerFailed` to catch
    the refusal on torch versions that wrap it, but that class wraps ANY
    backend. `torch_compile_with_fallback(..., backend = custom)` is supported,
    and swallowing a custom backend's exception would turn a configuration or
    programming error into a silent permanent switch to eager -- the user would
    lose both the speed and the diagnosis.

    So a wrapper is only accepted when what it wraps is an Inductor error.
    `InductorError` raised directly is accepted as itself.
    """
    try:
        from torch._inductor.exc import InductorError as _inductor_error
    except Exception:
        _inductor_error = None
    if _inductor_error is not None and isinstance(e, _inductor_error):
        return True
    # `BackendCompilerFailed` keeps the original under one of these, depending on
    # the version; `__cause__` is the one that survives `raise ... from`.
    for attribute in ("inner_exception", "__cause__", "__context__"):
        inner = getattr(e, attribute, None)
        if inner is None: continue
        if _inductor_error is not None and isinstance(inner, _inductor_error):
            return True
        # 2.6-era builds raise a bare RuntimeError out of the scheduler rather
        # than an `InductorError`, so fall back to where it was raised from.
        module = type(inner).__module__ or ""
        if module.startswith("torch._inductor"):
            return True
    # Last resort, the backend name the wrapper records. `backend_name`, not
    # `backend`: `BackendCompilerFailed.__init__` has stored
    # `getattr(backend_fn, "__name__", "?")` under `backend_name` on every
    # supported version (checked in torch 2.4.0, 2.6.0, 2.9.1 and main), and
    # `InductorError` carries `backend_name = "inductor"` as a class attribute.
    # No torch has ever set `backend`, so reading it answered "" for every
    # exception and this branch could never fire -- which is exactly the branch
    # the 2.6-era bare `RuntimeError` above depends on, since its module is
    # `builtins` and the module test cannot see Inductor in it. Verified by
    # making `compile_fx` raise a bare `RuntimeError` under
    # `torch.compile(backend = "inductor")` on 2.9.1: torch raises
    # `BackendCompilerFailed` with `backend_name == "inductor"`, no `backend`
    # attribute, and `inner_exception` a plain `builtins.RuntimeError`.
    backend = getattr(e, "backend_name", None)
    if backend is None: backend = getattr(e, "backend", None)
    name = getattr(backend, "__name__", None) or (backend if isinstance(backend, str) else "")
    return name == "inductor"


def _backend_compile_errors():
    """Inductor's own codegen failures, if this torch exposes them.

    Categorically different from a graph break. The frame traced fine and the
    backend then refused to generate code for the graph it was handed, so the
    eager result is the same result and only speed is lost. A graph break means
    Dynamo could not represent the code at all, which is a bug worth raising.

    The live example is torch 2.12 refusing the ragged tail of
    `torch.chunk(x, chunks = N)` under dynamic shapes:

        InductorError: CantSplit: 202048*s47*s87 - 3434816*(((s47*s87 + 17)//18))
        not divisible by s47*s87 - 17*(((s47*s87 + 17)//18))

    which is arithmetic that is true by inspection: `202048*tail` over `tail`
    is `202048`. A backend that cannot see that should cost speed, not end the
    run.

    Deliberately NOT claiming which torch versions answer the underlying
    divisibility question correctly. A standalone `statically_known_multiple_of`
    probe does not reproduce the refusal: driving it with an unbacked symint
    answers False on 2.6 through 2.10 and on 2.12, and True only on 2.11, which
    tracks neither the versions nor the hardware where the compile actually
    fails. What IS measured: the same expression compiles cleanly under torch
    2.12.1 on CPU Inductor and on an sm_100 B200, and refuses on an sm_75 T4,
    where the reduction has to be split in the first place. So the trigger is a
    tiling decision, not a version constant, and this net is written to catch
    the refusal wherever it appears rather than to encode a version range.

    Looked up by name, like the recompile-limit and graph-break tuples above.
    Measured across CPU builds 2.6.0, 2.7.1, 2.8.0, 2.10.0, 2.11.0, 2.12.1 and
    2.9.1+cu128: `InductorError` is absent on 2.6 and present from 2.7, while
    `BackendCompilerFailed` is present on all of them, so the tuple is non-empty
    everywhere in the supported range and the import must not be able to stop it
    from being built.
    """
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
        # Dynamo wraps backend failures in BackendCompilerFailed when the Inductor class is not
        # surfaced; on some versions only one of the two reaches the caller, so both are needed.
        _e = getattr(_exc, "BackendCompilerFailed", None)
        if isinstance(_e, type) and issubclass(_e, BaseException):
            found.append(_e)
    return tuple(found)


def _is_recompile_limit_unsupported(exc):
    """Cache exhaustion reported as a plain graph break.

    torch 2.4 has no exception class for it: `convert_frame` ends the
    cache-limit branch in `unimplemented(f"{limit_type} reached")`, which
    raises `Unsupported`, so `_recompile_limit_errors()` is empty there and
    the message is all that is left to match on. 2.5 added `CacheLimitExceeded`
    and 2.6 `RecompileLimitExceeded`, but both still fall through to the same
    `unimplemented` when `skip_code_recursive_on_cache_limit_hit` is off.

    `limit_type` is `cache_size_limit` or `accumulated_cache_size_limit`,
    renamed to `recompile_limit` / `accumulated_recompile_limit` in torch 2.7.
    """
    try:
        text = str(exc)
    except Exception:
        return False
    return ("cache_size_limit reached" in text
            or "recompile_limit reached" in text)


# torch >= 2.14 raises this when every frame of a fullgraph region was skipped; the skip sticks to the code object.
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
    # torch >= 2.14 checks the frame count only when unset on entry and raises after the body ran; presetting it
    # keeps the body's single run (stateful forwards, checkpoint packs must not run twice).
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
    # A skipped outer frame can still have compiled children: only a zero count means the body ran fully eager.
    return result, compiled == 0 and bool(get_reasons())


# Complete refusals of _torchdynamo_disable: torch 2.4-2.6 and 2.7+ wordings (torch>=2.4).
_DISABLED_HOOK_SIGNATURES = (
    ("Skip calling", "torch.compiler.disable"),
    ("torch._dynamo.disable() wrapped function",),
)


_DYNAMO_CONFIG = None


def dynamo_tracing_disabled():
    """Has the user switched Dynamo off process-wide?

    `TORCH_COMPILE_DISABLE=1` is the switch torch reads into `config.disable`
    at import; `torch._dynamo.config.disable = True` is the same thing set by
    hand. Reads the live value, so a caller that wants a snapshot takes one:
    `_fall_back_to_eager_on_recompile_limit` asks once, at its first call.

    `TORCHDYNAMO_DISABLE=1` is NOT this flag. `torch._dynamo.optimize` checks
    that env var itself and hands back the undecorated function, so it never
    reaches a compiled callable and needs nothing from us.
    """
    global _DYNAMO_CONFIG
    config = _DYNAMO_CONFIG
    if config is None:
        try:
            import torch._dynamo
            config = _DYNAMO_CONFIG = torch._dynamo.config
        except Exception:
            return False
    # The module is cached but the flag is read each time: this runs on every call into a compiled region, where an import statement is too costly.
    return bool(config.disable)


def _is_our_own_disabled_hook(exc):
    """Did we break our own graph with our own `torch.compiler.disable`?

    Our `torch.compiler.disable`d requires_grad hooks can be invoked from
    inside a `fullgraph = True` region, and Dynamo refuses with

        Unsupported: Skip calling `torch.compiler.disable()`d function

    or, before torch 2.7 renamed it,

        Unsupported: call torch._dynamo.disable() wrapped function <...>

    Matched narrowly on those signatures: any other graph break under fullgraph
    must still raise, since those point at real problems.
    """
    try:
        text = str(exc)
    except Exception:
        return False
    return any(
        all(part in text for part in signature)
        for signature in _DISABLED_HOOK_SIGNATURES
    )


# torch 2.7 renamed budgets (old names alias); bump the name the installed torch reads.
_RECOMPILE_LIMIT_NAMES = (
    ("recompile_limit", "cache_size_limit"),
    ("accumulated_recompile_limit", "accumulated_cache_size_limit"),
)

# Recompile-limit headroom per bump, and max bumps per wrapper before eager; bounded to cap compiles.
_RECOMPILE_LIMIT_BUMP = 16
_MAX_RECOMPILE_LIMIT_BUMPS = 4

# Budgets are process-global (torch._dynamo.config), so a per-wrapper cap bounds nothing: N wrappers
# each spend 4 bumps and leave the limit raised; cap the total and restore once settled.
_MAX_TOTAL_RECOMPILE_LIMIT_BUMPS = 8
_GLOBAL_BUMPS = 0
_ORIGINAL_RECOMPILE_LIMITS = {}
# Baselines keyed by bumped value; restore names still holding our value, since bumps nest.
_BUMPED_RECOMPILE_LIMITS = {}


def _bump_recompile_limits(extra = _RECOMPILE_LIMIT_BUMP):
    """Raise both recompile budgets. False if this torch exposes neither, or if
    the process-wide bump budget is spent."""
    global _GLOBAL_BUMPS
    try:
        import torch._dynamo.config as _config
    except Exception:
        return False
    # Measure the depth now, not from the last restore: a config.patch there hides our value and reads 0.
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
    """Restore only when no live wrapper still relies on the extra headroom.

    A wrapper that borrowed budget and has not gone eager is still compiling
    against the raised limit; taking it away mid-flight would push it into the
    fallback we just paid to avoid."""
    for ref in _EAGER_FALLBACK_WRAPPERS:
        w = ref()
        if w is None:
            continue
        st = w._unsloth_fallback_state
        if st.get("bumps") and not st.get("eager"):
            return 0
    return _restore_recompile_limits()


def _restore_recompile_limits():
    """Put the budgets back. Returns how many names were restored.

    Called once every borrower has gone eager, so the process stops carrying a
    raised limit around."""
    global _GLOBAL_BUMPS, _PACKED_COMPILED_IN_CHECKPOINT, _CHECKPOINT_PROBE_MISSES
    # A new step packs its own activations; last step's are long since freed.
    _PACKED_COMPILED_IN_CHECKPOINT = False
    _CHECKPOINT_PROBE_MISSES = 0
    # _COMPILED_OK_LABELS kept on mid-step budget release: clearing erases another wrapper's packed
    # record, so that pack is recomputed eagerly; apply_pending_eager_fallbacks clears it.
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
    """How many of our bumps are IN EFFECT on this name right now.

    Counting every recorded branch was wrong both ways. A branch a completed
    `config.patch` rolled back is gone from the limit, yet kept consuming the
    process-wide allowance forever, so repeated scoped patches starved every
    wrapper of budget nobody was using. A branch hidden by a LIVE patch is
    equally not in effect: the limit is the patched value, borrowing is bounded
    by it, and the debt is counted again when the patch exits and hands it back.

    Walking back from the live value answers both, along the same chain the
    restore follows, so the two cannot disagree."""
    live = getattr(_config, name, None)
    baselines = _BUMPED_RECOMPILE_LIMITS.get(name, {})
    depth, seen = 0, set()
    while live in baselines and live not in seen:
        seen.add(live)
        depth += 1
        live = baselines[live][-1]
    return depth


def compile_with_eager_fallback(func, label, fullgraph = True, dynamic = True):
    """`torch_compile` a standalone kernel, keeping `patch_function`'s eager fallback.

    A bare `@torch_compile(fullgraph = True)` skips
    `_fall_back_to_eager_on_recompile_limit` (only `patch_function` applies it), so
    cache exhaustion aborts training instead of latching to eager.
    """
    # The RAW compile: `torch_compile` now routes fullgraph regions through the
    # fallback itself, so wrapping its result again would leave the inner
    # wrapper swallowing the exhaustion under a label nobody looks up, and the
    # outer one returned here never latching.
    from .common import _raw_torch_compile, unwrap_already_compiled
    # No-op for the plain module-level functions every caller passes today, and
    # the thing that keeps torch 2.11's bare
    # `assert not hasattr(compile_wrapper, "get_compiler_config")` out of reach
    # if one ever passes a callable that has already been through here.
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

# Labels whose compiled call returned in a checkpoint since last settle; read by _give_up_on_backend.
_COMPILED_OK_LABELS: set = set()


class _EagerFallbackTaken:
    """Carries the eager result back out of the budget retry.

    The retry has three outcomes, not two: it compiled and returned, it ran out
    of road (`_NO_RESULT`), or the compiler REFUSED and the backend fallback
    already ran the call eagerly. The third has to be distinguishable from the
    first, because a value that came back eager must not be recorded as a
    compiled pack, and `None` is a valid return value so no sentinel VALUE
    works. A one-field box does."""
    __slots__ = ("value",)
    def __init__(self, value): self.value = value


def _fall_back_to_eager_on_recompile_limit(compiled_func, eager_func, label):
    """Run eager instead of dying when the recompile cache is exhausted.

    `fullgraph = True` makes Dynamo raise on cache exhaustion rather than fall
    back, turning a performance problem into a hard training failure:

        FailOnRecompileLimitHit: recompile_limit reached with fullgraph=True

    Only cache exhaustion, our own disabled-hook graph break, Inductor codegen
    refusals and torch >= 2.14's "found no compiled frames" are caught, so any
    other graph break under fullgraph still raises exactly as before.

    The fallback LATCHES. Do not make it retry per call. Non-reentrant
    activation checkpointing recomputes each packed forward during backward and
    compares the saved intermediates, and a compiled pack recomputed eagerly
    aborts the backward with "Something went unexpectedly wrong in activation
    checkpoint". Per-call retry does not fix that: the pack and the recompute
    run under different guards (grad mode differs, and the recompute is inside
    backward), so the compiler can succeed for one and raise for the other in
    either direction. Latching makes every call after the first failure eager,
    so every later pack and recompute agree.

    That leaves one mixed step, the one during which the latch flips. See
    `force_eager_fallback` below, which unsloth uses to close it.

    The same reasoning decides the disabled-compiler branch, which asks
    `dynamo_tracing_disabled()` once, on the first call, and keeps the answer.
    `TORCH_COMPILE_DISABLE=1` is a process-level switch, and per-call reads of
    it collide with checkpointing in every direction: a wrapper's pack and its
    recompute must agree, and by the time a recompute runs, the forward that
    packed it is long gone -- so the flag cannot be honoured mid-flight without
    tracking a mode per outstanding pack, which torch exposes no handle for.
    Deciding once removes the question. A flip made after the first call is
    ignored, exactly as it is on a plain `torch.compile` region whose code is
    already cached, and `apply_pending_eager_fallbacks` remains the supported
    way to move a live wrapper to eager at a step boundary.
    """
    errors = _recompile_limit_errors()
    graph_break_errors = _disabled_hook_graph_break_error()
    backend_errors = _backend_compile_errors()
    if not errors and not graph_break_errors and not backend_errors:
        return compiled_func

    # Keyed by label as wrappers die with forward; returned flag is in _COMPILED_OK_LABELS.
    state = {"warned": False, "eager": label in _LATCHED_EAGER_LABELS,
             "pending_eager": label in _PENDING_EAGER_LABELS, "bumps": 0,
             # Whether the compiler was off at the wrapper's first call; None until then, then decided once.
             "compiler_off": None}

    def _warn(message):
        if not state["warned"]:
            state["warned"] = True
            logger.warning(message)

    # Nothing is a valid return value, so the retry needs its own sentinel.
    _NO_RESULT = object()

    def _latch_all_to_eager():
        """Give up on the budget, taking the other wrappers in the same crisis.

        Switching only this one leaves the step with some regions compiled and
        some eager -- the mismatch this path exists to avoid, since one
        checkpointed region routinely spans several patched functions.

        Only borrowers come along: a wrapper that never bumped was never in
        trouble and never changed mode, so knocking it eager would cost
        compilation for nothing and break the per-wrapper latch.

        Anything already packed compiled earlier in this step is still at risk.
        Buying budget first is what makes that rare; this is the last resort."""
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
        """Hand back the bump a retry took out but never got to use.

        The call died of the model's own trouble, not the compiler's, so the
        wrapper is not compiling against that headroom. Leaving the bump counted
        keeps it looking like a live borrower forever -- neither eager nor
        pending, so no boundary settles it, `_restore_recompile_limits_if_idle`
        keeps declining, and the raised process-global limit and the spent
        shared allowance outlive the run."""
        if state["bumps"] > 0:
            state["bumps"] -= 1
        # Declines while any other wrapper still relies on the headroom.
        _restore_recompile_limits_if_idle()

    def _retry_with_more_budget(args, kwargs, marker_before = None):
        """Finish THIS call the way it started, if we can.

        Switching to eager here is what breaks non-reentrant activation
        checkpointing: the pack and the recompute of one region then run in
        different compile modes, and torch aborts the backward with "Something
        went unexpectedly wrong in activation checkpoint" or the neighbouring
        "A different number of tensors was saved" / "different metadata".
        Buying a little more budget keeps the call compiled and defers the
        switch to the next step boundary, where nothing is half-packed.
        Bounded, so a model that recompiles forever still ends up eager."""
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
            # Keep the bump: the caller latches all borrowers to eager, and that hand-back restores the budgets.
            return _NO_RESULT
        except graph_break_errors as e:
            if _is_recompile_limit_unsupported(e) or _is_our_own_disabled_hook(e):
                return _NO_RESULT
            _release_borrowed_budget()
            raise
        except _checkpoint_early_stop_errors() as e:
            # Early-stop signal is not a failure: the retry finished, so keep the bump or the caps get walked past, and still let the signal propagate.
            state["pending_eager"] = True
            _PENDING_EAGER_LABELS.add(label)
            _warn(
                f"Unsloth: torch.compile ran out of recompilation cache for "
                f"{label} during checkpoint recomputation; switching to eager "
                f"at the next step. Training is unaffected apart from speed."
            )
            raise
        except BaseException:
            # A real model failure, not a compiler one: eager fallback would rerun the call; release the budget.
            _release_borrowed_budget()
            raise
        state["pending_eager"] = True
        _PENDING_EAGER_LABELS.add(label)
        # Defer only in a checkpoint; elsewhere settle now on a definite False, since no boundary comes.
        if _in_non_reentrant_checkpoint() is False and \
            not _PACKED_COMPILED_IN_CHECKPOINT:
            # Latch this wrapper only; latching every borrower would knock all patched kernels eager mid-step.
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
        """No budget left. Latch, then decide whether eager is even survivable.

        Inside a non-reentrant checkpoint region it is not: whatever this step
        packed compiled gets recomputed eagerly, and the backward either aborts
        or, when the shapes line up, hands back wrong gradients (torch compares
        only shape/dtype/device). Nothing is left to keep this call compiled
        with, so end the step instead. Every borrower is eager by now, so the
        caller's retry is consistent -- the contract `force_eager_fallback`
        offers reactively."""
        # Read the packed flag before latching, since latching hands the budget back and clears it; not just whether a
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
        """The compiler refused this region while TRACING it. Run eager, and stay.

        Shared by the two refusals decided before any compiled code runs:
        Inductor declining codegen, and Dynamo declining to inline one of
        Unsloth's own `torch.compiler.disable`d hooks under `fullgraph = True`.
        Neither gets a budget retry: the same graph regenerates the same refusal.

        Only THIS label latches, unlike `_give_up`. Exhaustion is process-wide
        and takes the other borrowers with it; a compile-time refusal belongs to
        one region, so latching others would cost their compilation for nothing.

        The checkpoint rule from `_give_up` applies, but only when THIS wrapper
        has actually run compiled at some point in this step. That extra
        condition is the difference between recovering and not.

        `_give_up` has to assume the worst because it latches every borrower,
        including regions that did pack activations compiled. This path latches
        one label, so the only pack/recompute pair that can desynchronise is
        this function's own. Both refuse at compile time, so a first-call
        refusal means this region packed nothing compiled: eager pack and eager
        recompute agree.

        The raise is needed on a LATER compile -- new shape, new branch -- after
        an earlier one already compiled and packed: a compiled pack against an
        eager recompute aborts or corrupts gradients, so end the step instead.

        That later compile can be the RECOMPUTE ITSELF: Dynamo only discovers a
        disabled hook while tracing, and a `dynamic = True` region can first
        trace a recompute-only path after the forward packed compiled. RMSNorm
        packs 3 tensors compiled and 6 eager, but `early_stop` truncates to the
        forward's count, so torch reports differing metadata, not a count.
        """
        global _PACKED_COMPILED_IN_CHECKPOINT
        packed = (
            (_in_non_reentrant_checkpoint() or _PACKED_COMPILED_IN_CHECKPOINT)
            and label in _COMPILED_OK_LABELS
        )
        # A refusal packs nothing: restore the marker, or an unrelated _give_up ends the step.
        _PACKED_COMPILED_IN_CHECKPOINT = marker_before
        state["eager"] = True
        _LATCHED_EAGER_LABELS.add(label)
        # Current-step evidence, since a permanent latch from an earlier model would answer for this one.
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
        """Inductor refused to generate code for this region."""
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
        """Dynamo refused to inline one of our own `torch.compiler.disable`d hooks.

        Was a bare eager flip: no checkpoint question, no deferral, no record.
        """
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
        # A region that packed compiled in this checkpointed step must end it: its pack would be recomputed eagerly.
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
        # torch already ran the body once; inside a checkpoint a rerun would pack a second set, so end the step.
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
        """The gate the wrapper's own backend arm applies, in one place."""
        if _wants_hard_backend_failure():
            return False
        return _is_inductor_codegen_failure(e)

    def _retry_catching_backend_refusal(args, kwargs, marker_before):
        """`_retry_with_more_budget`, with a codegen refusal FROM THE RETRY caught.

        The wrapper's `except backend_errors` arm only ever sees the first
        `compiled_func` call. `_retry_with_more_budget` calls `compiled_func`
        again inside its own `try`, and Python does not route an exception
        raised inside one `except` block to a sibling `except` on the same
        `try` -- so a refusal there escaped the wrapper entirely and ended the
        run, which is the one outcome this whole function exists to prevent.
        Reachable whenever a dynamic graph exhausts the recompile cache first
        and only then exposes the refusal, once the bumped budget lets the
        compile get as far as codegen.

        The retry's own `except BaseException` has already handed the borrowed
        bump back by the time this sees the exception, so there is nothing to
        release here.
        """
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
        """Record that this label packed something COMPILED in this step.

        Only calls made under a non-reentrant checkpoint count. The question
        `_give_up_on_backend` asks of this set is whether going eager now could
        leave a compiled pack to be RECOMPUTED eagerly, and a compiled call
        outside a checkpoint region packs nothing that is ever recomputed --
        generation, inference, or an uncheckpointed stretch of the step. GRPO
        is exactly that shape: it generates with the same patched kernels it
        then trains with, so recording the generation pass made the first
        refusal of the training pass end the step for no reason.

        `None` means torch could not say -- no hook accessor before 2.8, or a
        user's own `saved_tensors_hooks` sitting above ours -- and that has to
        count as yes. The asymmetry is the whole point: over-recording ends a
        step that `force_eager_fallback` retries, while under-recording
        recomputes a compiled pack eagerly and returns wrong gradients. Same
        conservative test `_retry_with_more_budget` uses to decide whether
        anything is half-packed, and for the same reason.
        """
        global _PACKED_COMPILED_IN_CHECKPOINT
        # The marker FIRST, because it is a plain global read and everything
        # below it can cost a full stack walk. Written as one `and` it read
        # `_in_non_reentrant_checkpoint() is False and not marker`, and Python
        # evaluates the left operand first, so the probe was paid on every
        # successful compiled call even once the marker had latched and the
        # answer was a foregone conclusion -- on 2.4-2.7, where there is no hook
        # accessor, that is an uncapped ~15us frame walk per compiled kernel
        # invocation for the rest of the run.
        if _PACKED_COMPILED_IN_CHECKPOINT:
            _COMPILED_OK_LABELS.add(label)
            return
        if _dynamo_is_tracing():
            # The accessor the probe reaches for is a pybind builtin Dynamo
            # refuses to enter, and under `fullgraph = True` that is fatal
            # rather than a graph break -- the failure
            # `_note_packed_under_checkpoint` documents, which killed
            # Gemma4_(E2B)-Vision at cell 15. This runs in the wrapper body, so
            # a nested compiled region traces it. Nothing is lost: the answer is
            # meaningless mid-trace, and the same wrapper is entered from eager
            # on the call that actually packs. The marker was the only thing
            # worth reading here and it is already known False above.
            return
        if torch.is_inference_mode_enabled():
            # Inference mode saves nothing for backward, so this call cannot
            # have packed anything that is ever recomputed and the answer is
            # known without asking. Inference mode, NOT `is_grad_enabled()`:
            # `autograd.Function.forward` runs with grad off and Unsloth's
            # gradient checkpointing IS one, so grad-off is true in the exact
            # place the record has to be made -- the same trap
            # `_note_packed_under_checkpoint` documents.
            return
        if label in _COMPILED_OK_LABELS:
            # Already recorded this step, so the probe cannot change anything.
            # Together with the marker branch above this is what bounds the
            # cost: a label is probed until its answer is known, not forever.
            return
        answer = _in_non_reentrant_checkpoint()
        if answer is False:
            return
        if answer:
            # Latch the process-wide marker too, not just this label. The
            # pre-call probe can miss a region the post-call one then finds --
            # on 2.4-2.7 its budget may already be spent -- and leaving the
            # marker False lets a later refusal by this same wrapper OUTSIDE the
            # region read `packed` as false, latch eager, and leave the compiled
            # activations this call just packed to be recomputed eagerly, which
            # aborts the backward or returns wrong gradients.
            #
            # It also makes this probe self-limiting, which is the other half of
            # the cost fix above: once the marker is set the branch at the top
            # short-circuits and no further call walks anything.
            _PACKED_COMPILED_IN_CHECKPOINT = True
        # `answer is None` falls through to here deliberately: torch could not
        # say, and an unknown has to count as packed (see the docstring), but it
        # must NOT latch the process-wide marker on a guess.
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
            # Ordered before the recompile-limit clause: the classes are disjoint, but a backend refusal is never a budget problem and must not consume budget.
            if not _is_backend_refusal_we_handle(e):
                # Only Inductor's simplifier gaps run eagerly; other backend errors are re-raised so
                # a caller's hard-failure request and custom backend diagnoses stay visible.
                raise
            return _give_up_on_backend(e, args, kwargs, marker_before)
        except errors as e:
            if _wants_hard_recompile_failure():
                raise
            result = _retry_catching_backend_refusal(args, kwargs, marker_before)
            if type(result) is _EagerFallbackTaken:
                # Return the eager retry's value as is; marking it compiled would recompute a pack in the wrong mode.
                return result.value
            if result is not _NO_RESULT:
                # The retry compiled, so this region may hold compiled packs; skipping
                # _note_compiled_ok() lets a same-step backend refusal run eager on a compiled pack.
                _note_compiled_ok()
                return result
            return _give_up(e, args, kwargs)
        except graph_break_errors as e:
            # On torch 2.4 cache exhaustion arrives as our torch.compiler.disable hook; other breaks still raise.
            if _is_recompile_limit_unsupported(e):
                # The torch 2.4 route needs the typed arm's two steps: a retry refusal must reach
                # the backend fallback, and a compiled retry must be recorded as packed; without
                # both, a codegen refusal after cache exhaustion decides opposite to 2.7+.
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
            # A returned compiled call marks its checkpoint packs compiled; _give_up_on_backend reads this.
            _note_compiled_ok()
            return result

    # Keep get_compiler_config so unwrap checks still see a compiled function and reach __wrapped__.
    wrapper._unsloth_compiled_func = compiled_func
    # Forward the compiled-check attributes to the wrapper, so the fallback does not look un-compiled.
    _orig = getattr(compiled_func, "_torchdynamo_orig_callable", None)
    if _orig is not None:
        wrapper._torchdynamo_orig_callable = _orig
    _gcc = getattr(compiled_func, "get_compiler_config", None)
    if _gcc is not None:
        wrapper.get_compiler_config = _gcc

    wrapper._unsloth_fallback_state = state
    wrapper._unsloth_fallback_label = label
    _EAGER_FALLBACK_WRAPPERS.append(weakref.ref(wrapper))
    # GRPO re-wraps accumulate_chunk every backward, so compact the registry once it doubles.
    global _EAGER_FALLBACK_PRUNE_AT
    if len(_EAGER_FALLBACK_WRAPPERS) >= _EAGER_FALLBACK_PRUNE_AT:
        _EAGER_FALLBACK_WRAPPERS[:] = [
            r for r in _EAGER_FALLBACK_WRAPPERS if r() is not None]
        _EAGER_FALLBACK_PRUNE_AT = max(64, 2 * len(_EAGER_FALLBACK_WRAPPERS))
    return wrapper


# Every wrapper is held weakly so discarded models stay collectable; dead ones are not reported.
_EAGER_FALLBACK_WRAPPERS: list = []
_EAGER_FALLBACK_PRUNE_AT: int = 64


def eager_fallback_state() -> dict[str, bool]:
    """{label: already fell back} for every live wrapper. For tests and logs."""
    out = {}
    for ref in _EAGER_FALLBACK_WRAPPERS:
        w = ref()
        if w is not None:
            label = w._unsloth_fallback_label
            # Use OR, not assignment: labels can collide, and a later False would hide an earlier True.
            out[label] = out.get(label, False) or bool(w._unsloth_fallback_state["eager"])
    return out


_RAISED_INSIDE_CHECKPOINT = False
# Retries are bounded: a gc pass per step costs more than stale hooks; torch < 2.8 cannot see them.
_MAX_CHECKPOINT_SETTLE_ATTEMPTS = 8
_CHECKPOINT_SETTLE_ATTEMPTS = 0


def _checkpoint_hooks_left_installed():
    """Are checkpoint's hooks still on top? `_UNKNOWN` when torch cannot say.

    Before 2.8 there is no accessor, and answering False there let settlement
    give up after one failed collection -- exactly the case needing the retry,
    since a traceback held by `except ... as exc` roots the generator until the
    caller drops it."""
    top = _saved_tensor_hook_accessor()
    if top is None: return _UNKNOWN
    try:
        hooks = top(True)
    except Exception:
        return _UNKNOWN
    return bool(hooks) and _is_checkpoint_pack_hook(hooks[0])


def _settle_abandoned_checkpoint_generator():
    """Finalise the checkpoint generator our give-up raise left mid-flight.

    `_checkpoint_without_reentrant_generator` holds `with _checkpoint_hook(...)`
    open across its yield, so an exception escaping the region abandons the
    generator with its saved-tensor hooks installed and every later region sees
    them. Refcounting usually finalises it at once; raising through the compiled
    frames leaves a cycle, so it waits for a collection. One collect here makes
    the promised retry deterministic. Only after a give-up raise, which the bump
    caps bound to a handful per process."""
    global _RAISED_INSIDE_CHECKPOINT, _CHECKPOINT_SETTLE_ATTEMPTS
    if not _RAISED_INSIDE_CHECKPOINT: return False
    import gc
    gc.collect()
    _CHECKPOINT_SETTLE_ATTEMPTS += 1
    # Retry inside except roots the traceback, so the generator survives gc; _UNKNOWN counts as pending.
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
# Shared by all generated modules; reset per generate() or decode step 1 skips compile.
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
    """Before training or must-compile forwards: drop the eager_on_recompile stance Unsloth claimed; user set_stance stays."""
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
    # Ownership is dropped only for the object reset: an outer stance scope may restore another of ours.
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
    """Scope one generate() whose decode step compiles. Reference counted, so overlapping
    calls keep the flag set until the last one exits. Dynamo runs under the default stance
    meanwhile: eager_on_recompile, left by earlier eager inference, never compiles a new frame."""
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
                    # Restoring installs a new stance object: keep Unsloth's claim on it.
                    owned = _DECODE_COMPILE_STATE.pop("owned", None)
                    if owned is not None:
                        _claim_current_stance(owned[1])


# Set only in eager no-grad decode; read outside tracing so training keeps its compiled path.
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
    """Unsloth's compiled functions run their original in this thread. For background threads: since torch 2.13
    torch.compiler.is_compiling() is True in every thread while one compiles, so a training forward would leave its
    compiled functions meanwhile and its checkpoint recompute would not (CheckpointError)."""
    previous = eager_decode_active()
    _EAGER_DECODE_STATE.active = True
    try:
        yield
    finally:
        _EAGER_DECODE_STATE.active = previous


_SYS_MODULES = __import__("sys").modules


def zero3_partitioned_training():
    """True while a DeepSpeed ZeRO-3 config is live. ZeRO-3 gathers a partitioned weight when eager
    code reads it, but inside torch.compile the parameter getter hands back the empty placeholder
    (deepspeed/runtime/zero/parameter_offload.py), so a compiled region reading a child module's
    weight (the compiled LoRA forward reads lora_A.weight) sees shape (0,) (unsloth#225)."""
    module = _SYS_MODULES.get("transformers.integrations.deepspeed")
    ref = getattr(module, "_hf_deepspeed_config_weak_ref", None)
    config = ref() if ref is not None else None
    return config is not None and config.is_zero3()


def eager_under_zero3(func, compiled):
    """`compiled`, except under DeepSpeed ZeRO-3 where `func` runs. For the compile paths that
    do not go through `_eager_during_decode`; carries the same markers. The answer is fixed for a
    whole run, so a checkpointed pack and its recompute always take the same side."""
    @functools.wraps(compiled)
    def zero3_dispatch(*args, **kwargs):
        if zero3_partitioned_training():
            return func(*args, **kwargs)
        return compiled(*args, **kwargs)
    zero3_dispatch.__wrapped__ = func
    zero3_dispatch._unsloth_compiled_func = compiled
    return zero3_dispatch


def _evaluation_shape_limit():
    """Calls of one compiled function that may build graphs in evaluation before it runs there without torch.compile
    (UNSLOTH_EVAL_SHAPE_LIMIT, 0 = no limit). recompile_limit is 1024 for training, too many builds to wait for here."""
    try:
        return max(0, int(os.environ.get("UNSLOTH_EVAL_SHAPE_LIMIT", "16")))
    except ValueError:
        return 16


def _in_evaluation(args):
    # training = False too: the no-grad first pass of a checkpointed training step must run like its recompute.
    return not torch.is_grad_enabled() and bool(args) and getattr(args[0], "training", True) is False


def _graphs_built():
    from torch._dynamo.utils import counters
    return counters["stats"].get("unique_graphs", 0)


# One or many rows, times one or many tokens.
_GRAPHS_PER_PARAM_LORA_LAYER = 4


def _is_layer_own_graph(layer, state):
    """PEFT gives every layer with LoRA on a bare parameter (the experts of an MoE) its own class, so each such layer
    builds its own few graphs however regular the shapes are."""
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


# Set by Unsloth: (args, kwargs) of a compiled forward outside tracing -> True where its eager original is faster,
# because the layers it holds have a kernel only eager code can call (4-bit layers, one token per row).
EAGER_FORWARD_HOOK = [None]


def _hook_wants_eager(args, kwargs):
    hook = EAGER_FORWARD_HOOK[0]
    return hook is not None and hook(args, kwargs)


def _eager_during_decode(func, compiled):
    """`compiled`, except inside `unsloth_eager_decode()` or where EAGER_FORWARD_HOOK says so: there `func` runs. Carries
    the compiled markers so "is this compiled?" checks and `unwrap_already_compiled` behave
    exactly as they did on `compiled`. An enclosing compile traces `func`, so its graph-break
    policy governs: a nested fullgraph region made accelerate >= 1.13's disabled hooks fatal."""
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
    """vLLM traces the modules it serves with fullgraph, which refuses a torch.compiler.disable'd frame."""
    config = getattr(args[0], "config", None) if args else None
    return getattr(config, "_attn_implementation", None) in _VLLM_ATTN_IMPLEMENTATIONS


def torch_compiler_disable_unless_decode(func = None, *, recursive = False):
    """`torch.compiler.disable(recursive = recursive)`, except while Dynamo traces a compiled
    decode step (`UNSLOTH_DECODE_COMPILE[0]`), which would otherwise graph-break at every layer."""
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
            return func(*args, **kwargs)  # nothing is tracing: skip the disable wrapper
        return disabled(*args, **kwargs)
    forward._unsloth_undisabled = func
    return forward


# (device type, index) pairs Inductor cannot compile bf16 for; None until the first fullgraph call.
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
    """Run bf16 calls eagerly on sm < 80. Inductor skips bf16 there, and from torch 2.13 a skipped fullgraph call
    raises "found no compiled frames" instead of running eagerly (GPT OSS MXFP4 on T4: matmul_ogs returns bf16)."""
    @functools.wraps(compiled)  # keeps the compiled markers, as _eager_during_decode does
    def wrapper(*args, **kwargs):
        if not torch.compiler.is_compiling():
            devices = _NO_NATIVE_BF16 if _NO_NATIVE_BF16 is not None else _devices_without_native_bf16()
            if devices and _bf16_on(devices, args, kwargs):
                return func(*args, **kwargs)
        return compiled(*args, **kwargs)
    wrapper.__wrapped__ = func
    wrapper._unsloth_compiled_func = getattr(compiled, "_unsloth_compiled_func", compiled)
    return wrapper


def torch_compile_with_fallback(fullgraph = False, **compile_kwargs):
    """`torch.compile` that survives cache exhaustion under `fullgraph = True`.

    `patch_function` already routes its own `fullgraph = True` compiles through
    `_fall_back_to_eager_on_recompile_limit`, but the generated modules in
    `unsloth_compiled_cache` decorate directly and never reach it, so those
    regions kept the hard failure the wrapper exists to remove. Gemma4 has ten,
    and the vision tower drives `Gemma4RMSNorm_forward` far past the budget:

        FailOnRecompileLimitHit: Hard failure due to fullgraph=True

    out of `unsloth_compiled_module_gemma4.py`, ending training at step 0.
    Reproducible on any GPU by lowering `recompile_limit`; a T4 gets there
    on its own.

    `fullgraph = False` skips the fallback: Dynamo already falls back by itself
    there. Both kinds go through `_eager_during_decode`.

    This is a BARE decorator: `compiler.py` writes it into every generated
    `unsloth_compiled_cache` module and `rl_replacements.py` applies it directly,
    so it reaches `torch.compile` without passing through `_compile_or_fall_back`
    and needs its own `unwrap_already_compiled`. What it returns is a
    `functools.wraps` copy of a compiled function, which is precisely the shape
    torch 2.11+ refuses to compile again.
    """
    def _decorate(func):
        func = unwrap_already_compiled(func)
        if UNSLOTH_COMPILE_DISABLE:
            return func
        compiled = torch.compile(func, fullgraph = fullgraph, **compile_kwargs)
        if fullgraph:
            compiled = _fall_back_to_eager_on_recompile_limit(
                compiled, func, getattr(func, "__qualname__", None) or repr(func),
            )
            return _eager_for_bf16_without_native_support(func, _eager_during_decode(func, compiled))
        return _eager_during_decode(func, compiled)
    return _decorate


def apply_pending_eager_fallbacks() -> int:
    """Latch every wrapper that deferred its switch. Returns how many flipped.

    Call this at a training-step boundary, where no activation-checkpoint region
    is half-packed. A wrapper out of recompile budget mid-step stayed compiled
    for the rest of that step (see `_fall_back_to_eager_on_recompile_limit`) so
    the pack and the recompute of every checkpointed region agree; this settles
    that debt.

    Flipping one wrapper flips all of them, for the same reason
    `force_eager_fallback` does: one checkpointed region usually spans several
    patched functions, and leaving the rest compiled just moves the mismatch.

    Safe to call on every step. Nothing pending means nothing happens.
    """
    # Clear the packed marker first, before any early return; only the restore path cleared it before.
    global _PACKED_COMPILED_IN_CHECKPOINT, _CHECKPOINT_PROBE_MISSES
    _PACKED_COMPILED_IN_CHECKPOINT = False
    _CHECKPOINT_PROBE_MISSES = 0             # a new step, a new probe budget
    _COMPILED_OK_LABELS.clear()              # and a new compiled-pack history
    _settled = _settle_abandoned_checkpoint_generator()
    if _RAISED_INSIDE_CHECKPOINT and not _settled:
        # Still-rooted generator keeps its saved-tensor hooks installed, so the next region packs under them.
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
        # Clear recent labels here too: a give-up outside a checkpoint never gets a pending entry to expire.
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
    # Once settled, those call sites stay eager however often their wrappers are rebuilt.
    _LATCHED_EAGER_LABELS.update(_PENDING_EAGER_LABELS)
    _PENDING_EAGER_LABELS.clear()
    _RECENT_EAGER_LABELS.clear()
    # Clear compiled-pack history only on real settlement; _restore_recompile_limits runs mid-step too.
    _COMPILED_OK_LABELS.clear()
    # Everything that borrowed is eager now, so hand the budget back rather than leave limits raised.
    _restore_recompile_limits()
    return flipped


def force_eager_fallback(only_if_already_triggered: bool = True) -> int:
    """Latch every wrapper to eager. Returns how many are eager afterwards.

    For unsloth to call when a backward dies inside activation checkpointing,
    so the retry of that step is consistent. The limit is hit per function, so
    one fallback can strand a checkpointed region spanning several; switching
    them together removes the whole class of mismatch.

    Returns a count of call sites that are eager, not of changes: the wrapper
    that caused the trouble has already latched itself, so "how many changed"
    would be 0 in exactly the case that matters.

    `only_if_already_triggered` refuses to switch off compilation for a model
    that never fell back. A caller that gets 0 has learned the checkpoint
    assertion was not a compile-mode flip, and should re-raise rather than
    retry.
    """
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
    """The forward that transformers >= 5.23's per-class checkpoint wrapper calls, else `forward` itself."""
    return forward.__wrapped__ if _is_checkpoint_wrapper(forward) else forward


def keep_layer_checkpointing(cls, attr_name, replaced):
    """transformers >= 5.23's checkpoint wrapper only checkpoints while it is `type(self).forward`: after replacing
    it, re-wrap the class or the layer silently stops checkpointing."""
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
    """Patch a function/method on an object."""
    if not hasattr(target_obj, attr_name):
        if UNSLOTH_ENABLE_LOGGING:
            logger.error(f"Unsloth: Attribute '{attr_name}' not found on {target_obj.__name__}")
        return False

    original_func = getattr(target_obj, attr_name)

    # torch.compile if requested.
    if fullgraph is not None and type(fullgraph) is bool and not UNSLOTH_COMPILE_DISABLE:
        # Unwrap already-compiled functions. The shared helper rather than a
        # bare `.__wrapped__`: a carrier without one (an `OptimizedModule`, say)
        # raised `AttributeError` here, a bound method's `__wrapped__` is the
        # UNBOUND original and silently dropped the receiver, and one hop is not
        # always enough to reach the eager function.
        new_func = unwrap_already_compiled(new_func)
        original_func = unwrap_already_compiled(original_func)
        _eager_func = new_func
        # The compile is guarded the way `_compile_or_fall_back` guards its own,
        # and for the same reason: a patch that cannot be compiled is a
        # performance problem, and the eager function is still correct, so it
        # must not end the model load. Reachable on torch 2.11+ for whatever
        # `unwrap_already_compiled` deliberately leaves alone -- a compiled BOUND
        # method keeps its receiver, and torch refuses to compile it again.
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
                # Only fullgraph turns cache exhaustion into a raise; without it
                # Dynamo already falls back on its own.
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

    # Stash original under a unique name for later restoration.
    if store_original:
        unique_name = _get_unique_storage_name(target_obj, attr_name)
        setattr(target_obj, unique_name, original_func)
        # if UNSLOTH_ENABLE_LOGGING:
        #     logger.info(f"Unsloth: Stored original as {unique_name}")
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
    """ Patch either past_key_value or past_key_values """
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
    """Restore the original function if it was stored."""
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


# Forced float32 patches follow UNSLOTH_FORCE_FLOAT32 on classes shared by live models; stash the
# original once, since patch_function re-stashes our forward; a later flag-0 load can undo them.
def patch_forced_float32(target_obj, attr_name, new_func, **kwargs):
    stashed = _get_unique_storage_name(target_obj, attr_name) in vars(target_obj)
    return patch_function(target_obj, attr_name, new_func, store_original = not stashed, **kwargs)


def undo_forced_float32(target_obj, attr_name):
    if target_obj is not None and _get_unique_storage_name(target_obj, attr_name) in vars(target_obj):
        restore_original(target_obj, attr_name)


def other_family_load(family_pattern):
    """A load whose model types (UNSLOTH_MODEL_NAME) are all another family's must not repatch or undo
    this family's classes under a live model of it."""
    import os, re
    name = os.environ.get("UNSLOTH_MODEL_NAME", "").lower().replace("-", "_")
    return bool(name) and re.search(family_pattern, name) is None


