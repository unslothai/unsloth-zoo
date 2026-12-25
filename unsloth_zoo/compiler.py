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
    "UNSLOTH_COMPILE_LOCATION",
    "get_transformers_model_type",
    "unsloth_compile_transformers",
    "create_new_function",
    "FORCE_FLOAT32",
]

from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
import ast
import contextlib
import contextvars
import hashlib
import io
import inspect
import re
import importlib
import importlib.machinery
import importlib.util
import numpy as np
import os
import stat
import torch
import subprocess
import gc
import types
import time
import logging
import tempfile
import sys
import textwrap
import threading
import tokenize
from .utils import (
    Version,
    _get_dtype,
    is_main_process,
    current_rank,
    torch_distributed_is_initialized,
    distributed_function,
    distributed_any,
    get_lock,
)
from .log import logger
try:
    import triton
except ImportError:  # AMD Windows / CPU wheels ship no Triton
    triton = None
import regex
from .peft_utils import get_lora_layer_modules
from .vision_lengths import read_vision_lengths_once
from unsloth_zoo.temporary_patches.mhc_sinkhorn import (
    MHC_SINKHORN_SOURCE,
    MHC_SINKHORN_REPLACEMENT,
    MHC_PROJECTION_REWRITES,
    MHC_NATIVE_SINKHORN_SOURCE,
    MHC_NATIVE_SINKHORN_REPLACEMENT,
    MHC_NATIVE_PROJECTION_SOURCE,
    MHC_NATIVE_PROJECTION_REPLACEMENT,
    mhc_fast_mode,
)
from importlib.metadata import version as importlib_version
import functools
from .compiler_replacements import compiler_replacements
from . import DEVICE_TYPE
from unsloth_zoo.temporary_patches.common import get_torch_compile_options, combo_kernels_supported
from .hf_utils import get_transformers_model_type

from .utils import _class_source

def _def_prefix_checker(full_source):
    # f(name) == bool(re.search(r"\bdef[\s]{1,}" + re.escape(name), full_source)), reading def names once.
    names = None

    def defined(function):
        nonlocal names
        if re.fullmatch(r"\w+", function):
            if names is None:
                names = re.findall(r"(?=\bdef\s+(\w+))", full_source)
            return any(name.startswith(function) for name in names)
        return (
            re.search(r"\bdef[\s]{1,}" + re.escape(function), full_source, flags=re.DOTALL)
            is not None
        )

    return defined


try:
    ScriptFunction = torch.jit.torch.jit.ScriptFunction
except:
    ScriptFunction = None

global COMBINED_UNSLOTH_NAME
COMBINED_UNSLOTH_NAME = "unsloth_compiled_module"

global UNSLOTH_COMPILE_LOCATION
if "UNSLOTH_COMPILE_LOCATION" not in globals():
    _loc = os.getenv("UNSLOTH_COMPILE_LOCATION", None)
    if _loc:
        UNSLOTH_COMPILE_LOCATION = _loc
    else:
        UNSLOTH_COMPILE_LOCATION = "unsloth_compiled_cache"

global UNSLOTH_COMPILE_USE_TEMP
UNSLOTH_COMPILE_USE_TEMP = False

OLD_TORCH_VERSION = Version(torch.__version__) < Version("2.5.0")

# device capability
major = None
minor = None
# Bound before the branches: on DEVICE_TYPE cpu none of them run, and fuse_lm_head then read this global and raised NameError.
OLD_CUDA_ARCH_VERSION = False
# Visible pre-Turing or unreadable card indices; the rewrite is installed before placement, so a head a device_map puts
# on one skips Inductor and CCE per forward (lm_head_on_old_cuda_arch).
OLD_CUDA_ARCH_INDICES = frozenset()
if DEVICE_TYPE == "cuda":
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        # Current device only, as torch decides: an idle older card must not disable the fusion.
        OLD_CUDA_ARCH_VERSION = (major <= 7) and (minor < 5)
        _old_indices = set()
        try:
            for _index in range(torch.cuda.device_count()):
                try:
                    _major, _minor = torch.cuda.get_device_capability(_index)
                except Exception:
                    _old_indices.add(_index)
                    continue
                if (_major <= 7) and (_minor < 5):
                    _old_indices.add(_index)
        except Exception:
            pass
        OLD_CUDA_ARCH_INDICES = frozenset(_old_indices)
    else:
        # UNSLOTH_ALLOW_CPU=1 keeps DEVICE_TYPE cuda on driverless hosts, so check device presence before capability;
        # old-arch workarounds need a real GPU, so False changes nothing.
        OLD_CUDA_ARCH_VERSION = False
elif DEVICE_TYPE == "hip":
    OLD_CUDA_ARCH_VERSION = False
elif DEVICE_TYPE == "xpu":
    OLD_CUDA_ARCH_VERSION = False
pass


def lm_head_on_old_cuda_arch(weight):
    """True when the LM head weight sits on a visible pre-Turing card. A frozenset read, so the
    generated forward stays traceable."""
    if not OLD_CUDA_ARCH_INDICES:
        return False
    device = getattr(weight, "device", None)
    return device is not None and device.type == "cuda" and device.index in OLD_CUDA_ARCH_INDICES
pass

# AST-rewritten forwards and the import hook use the shared adapter; fused_losses never imports this module.
from unsloth_zoo.fused_losses import forward_adapter as _forward_adapter
_forward_adapter.lm_head_on_old_cuda_arch = lm_head_on_old_cuda_arch
del _forward_adapter
from unsloth_zoo.fused_losses.forward_adapter import lm_head_input  # the generated logits lines call it

OLD_TRITON_VERSION = triton is None or Version(triton.__version__) < Version("3.0.0")

import importlib.util

if importlib.util.find_spec("unsloth_studio") is None:
    UNSLOTH_STUDIO_ENABLED = False
else:
    UNSLOTH_STUDIO_ENABLED = os.environ.get("UNSLOTH_STUDIO_DISABLED", "0") == "0"
pass


class HideLoggingMessage(logging.Filter):
    def __init__(self, text):
        self.text = text

    def filter(self, x):
        return not (self.text in x.getMessage())


pass

DISABLED_KEYWORDS = [
    "select_best_resolution",  # Llava NeXT errors out
    "original_aspect_ratio > current_aspect_ratio",  # Llava NeXT errors out
    "causal_mask[start:end, start:end] = 0",  # Pixtral Dynamic slicing on data-dependent value is not supported
    "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING",  # Gemma3 create_masks_for_generate
    # No `create_causal_mask(**mask_kwargs)` literal here: transformers added a kwarg
    # inside those parens and Gemma3 silently started compiling. Use
    # `calls_mask_creation_function`, which matches the call at any arity.
    "create_causal_mask_mapping",        # Gemma3 5.x (raises ValueError, can't be compiled)
    "return inner_mask",  # Gemma3 token_type_ids_mask_function returns closure, can't trace generator
    "compute_mup_vector",  # used in falcon h1 init and not needed to compile + inductor complains
    "segment_sum",  # falcon h1
    "apply_mask_to_padding_states",  # falcon h1
    "reshape_into_chunks",  # falcon h1
    "pad_tensor_by_size",  # falcon h1
    # MLA __init__ calls these float helpers under meta init; compiled, they fail on .item()
    "def yarn_get_mscale(",
    "def yarn_apply_mscale(",
]

DISABLE_COMPILE_FUNCTIONS = [
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    # The decode-kernel name fla_vendor.py aliases onto fla. Modeling sources reach
    # it through the kernel-hub decorator rather than spelling it, so this matches
    # nothing today; it is here so one that goes back to importing it by name, the
    # way transformers 5.2 does for chunk_gated_delta_rule, stays uncompiled.
    "recurrent_gated_delta_rule",
    # KDA chunk fallback (glm5_next, kimi_linear) stays uncompiled: Inductor unrolls its per-chunk loop into a very long
    # AOT compile; recurrent_kimi_delta_attention stays compiled (decode only, seq_len 1), faster than eager.
    "chunk_kimi_delta_attention",

    # transformers 5.9+ VL files import these; `grid_thw.tolist()` builds shapes from
    # unbacked SymInts, so fullgraph = True is a hard error on the first vision forward.
    # Deliberately NOT gated on torch version: pytorch#162354 does make four of them
    # traceable, but on torch 2.9.1 / 2.10.0 / 2.11.0 window_index still dies on
    # GuardOnDataDependentSymNode and bilinear_indices on its deprecation warning, and a
    # `torch < 2.10` gate would put the crash back for qwen2_5_vl and qwen2_5_omni on the
    # default install. Listing the traceable ones anyway costs one demoted caller across
    # 10 VL model types, since every VL vision forward is already off fullgraph through an
    # earlier tier. bilinear_indices, deprecated at 5.16 and imported by no modeling file
    # today, is listed so a model going back to it stays uncompiled.
    "get_vision_position_ids",
    "get_vision_cu_seqlens",
    "get_vision_attention_seqlens",
    "get_vision_window_index",
    "get_vision_interpolation_indices_and_weights",
    "get_vision_bilinear_indices_and_weights",

    # Local grid helpers get own compile decorators unless listed (listing allows caller graph
    # breaks); keep temporal_merge_index listed: fails on torch 2.9.1, traces on 2.10.0/2.13.0.
    "get_vision_pixel_shuffle_index",   # muse_glimmer
    "get_vision_frame_index",           # kimi_k25
    "get_vision_temporal_merge_index",  # kimi_k25
    "get_vision_frame_lengths",         # llava_onevision1_5
]


# Per model_type DISABLE_COMPILE_FUNCTIONS: deepseek_v4 rope with dynamic=True, Inductor's backward of the trailing
# x[..., -rope_dim:] slice reads out of bounds (wrong or NaN grads; pytorch#198553).
DISABLE_COMPILE_MODEL_FUNCTIONS = {
    "deepseek_v4": ["apply_rotary_pos_emb"],
    # Community port: V4 rope slice plus host-side helpers (dynamo cannot trace tokenizers `NFKC.__new__`).
    "deepseek_v41": [
        "apply_rotary_pos_emb",
        "build_compressed_token_map",
        "compute_hash_multipliers",
        "_is_prime",
        "_find_next_prime",
        "_mesh_process_group",
        "_tp_grad_group",
        "_validate_attention_tp_divisibility",
        # QAT STE autograd.Function: Dynamo raises InternalTorchDynamoError the fallback does not catch.
        "_quantize_qat",
        # Later port heads: block fake-quant (float8 casts, int32 bit tricks), straight-through in training.
        "_fake_quant_fp8_block",
        "_fake_quant_fp4_block",
        "engram_layout",
        "make_engram_table",
        "is_parameter_free_table",
        "_checkpoint_key_names",
        "has_core_model_loading",
        "_is_fp8_quant_config",
        "_released_layout",
        "_engram_cut_safe",
        "pipeline_safe_cut_points",
        "_resolve_sparse_attn",
        "ensure_sparse_attn",
        "_drop_engram_tables_outside_full_save",
    ],
}

# Matched rewrites leave DISABLE_COMPILE_MODEL_FUNCTIONS; deepseek_v4 `split` avoids the slice pytorch#198553 miscompiles.
MODEL_FUNCTION_SOURCE_REWRITES = {
    "deepseek_v4": {
        "apply_rotary_pos_emb": (
            "nope, rope = x[..., :-rope_dim], x[..., -rope_dim:]",
            "nope, rope = x.split([x.shape[-1] - rope_dim, rope_dim], dim = -1)",
        ),
    },
    "deepseek_v41": {
        "apply_rotary_pos_emb": (
            "nope, rope = x[..., :-rope_dim], x[..., -rope_dim:]",
            "nope, rope = x.split([x.shape[-1] - rope_dim, rope_dim], dim = -1)",
        ),
    },
}


# {model_type: {function: source}}: upstream already ships the safe form (5.27 deepseek_v4); compiles unchanged.
MODEL_FUNCTION_SAFE_SOURCES = {
    "deepseek_v4": {
        "apply_rotary_pos_emb": "x_pass, x_rot = x.split([x.shape[-1] - rotary_dim, rotary_dim], dim=-1)",
    },
}


# {model_type: {class: (old, new, mode)}}: a class whose forward has old exactly once leaves DISABLE_COMPILE_MODULES;
# mode() None keeps it listed, stock compiles as-is, else old -> new.
MODULE_FORWARD_SOURCE_REWRITES = {
    "deepseek_v4": {
        "DeepseekV4HyperConnection": (MHC_SINKHORN_SOURCE, MHC_SINKHORN_REPLACEMENT, mhc_fast_mode),
    },
    "deepseek_v41": {
        "DeepseekV41HyperConnection": [
            (MHC_SINKHORN_SOURCE, MHC_SINKHORN_REPLACEMENT, mhc_fast_mode),
            (MHC_NATIVE_SINKHORN_SOURCE, MHC_NATIVE_SINKHORN_REPLACEMENT, mhc_fast_mode),
        ],
    },
    # GLM-5.3-Flash carries the V4 Sinkhorn chain verbatim (transformers 5.17 - 5.20).
    "glm5_next": {
        "Glm5NextTextHyperConnection": (MHC_SINKHORN_SOURCE, MHC_SINKHORN_REPLACEMENT, mhc_fast_mode),
    },
}


# Rewrites hit uncompiled classes too; eager mixers save FP32 upcast for backward (compiled blocks
# don't); helper keeps stock math under torch.compile; first occurring exactly once applies.
MODULE_FORWARD_EAGER_REWRITES = {
    "deepseek_v4": {"DeepseekV4HyperConnection": MHC_PROJECTION_REWRITES},
    "deepseek_v41": {
        "DeepseekV41HyperConnection": MHC_PROJECTION_REWRITES
        + ((MHC_NATIVE_PROJECTION_SOURCE, MHC_NATIVE_PROJECTION_REPLACEMENT),),
    },
    "glm5_next": {"Glm5NextTextHyperConnection": MHC_PROJECTION_REWRITES},
}


# Modules for types missing from transformers; default unsloth/models/<model_type>/modeling.py.
NATIVE_MODELING_MODULES = {}


_MHC_INJECTED_HELPERS = ("unsloth_sinkhorn_knopp", "unsloth_mhc_projection", "unsloth_mhc_projection_rsqrt")


def register_native_modeling(model_type, module_name):
    """Compile `module_name` (already imported) for `model_type` when transformers has no such model."""
    NATIVE_MODELING_MODULES[str(model_type)] = str(module_name)
    from .hf_utils import NATIVE_MODEL_TYPES

    NATIVE_MODEL_TYPES.add(str(model_type))


def resolve_modeling_module(model_type):
    """(dotted location, module) of the modeling code for `model_type`: transformers' own file, else a native module
    that is ALREADY imported (registered, or at unsloth.models.<model_type>.modeling). Never imports unsloth. The
    compiler evals `f"{location}.{name}"`, so the location's root package is bound in this module's globals."""
    if not re.fullmatch(r"[a-z0-9_]+", str(model_type)):
        return None, None
    location = f"transformers.models.{model_type}.modeling_{model_type}"
    try:
        return location, importlib.import_module(location)
    except ImportError:
        # Not shipped or unimportable here: an already-imported native module can still serve.
        pass
    for name in (NATIVE_MODELING_MODULES.get(model_type), f"unsloth.models.{model_type}.modeling"):
        module = sys.modules.get(name) if name else None
        root = sys.modules.get(name.split(".")[0]) if module is not None else None
        if module is None or root is None:
            continue
        try:
            resolved = functools.reduce(getattr, name.split(".")[1:], root)
        except Exception:
            continue
        if resolved is module:
            globals()[name.split(".")[0]] = root
            return name, module
    return None, None


def module_forward_eager_rewrites(modeling_file, model_type):
    """{class: rewritten forward source} for MODULE_FORWARD_EAGER_REWRITES that match exactly once."""
    applicable = {}
    for name, alternatives in MODULE_FORWARD_EAGER_REWRITES.get(model_type, {}).items():
        try:
            cls = getattr(modeling_file, name)
            source = inspect.getsource(_unwrap_undecorated_method(cls.forward, cls.__qualname__))
        except Exception:
            continue
        old, new = next(((o, n) for o, n in alternatives if source.count(o) == 1), (None, None))
        if old is not None:
            applicable[name] = source.replace(old, new)
            if "unsloth_mhc_projection" in new:
                # Same reason as unsloth_sinkhorn_knopp below: block compile rebinds the forward
                # to the modeling module's globals.
                from unsloth_zoo.temporary_patches.mhc_sinkhorn import (
                    unsloth_mhc_projection,
                    unsloth_mhc_projection_rsqrt,
                )

                modeling_file.unsloth_mhc_projection = unsloth_mhc_projection
                modeling_file.unsloth_mhc_projection_rsqrt = unsloth_mhc_projection_rsqrt
    return applicable


def module_forward_source_rewrites(modeling_file, model_type):
    applicable = {}
    eager_rewrites = module_forward_eager_rewrites(modeling_file, model_type)
    for name, entry in MODULE_FORWARD_SOURCE_REWRITES.get(model_type, {}).items():
        # One (old, new, mode) triple, or a list of them for several layouts: the first old found once applies.
        alternatives = entry if isinstance(entry, list) else [entry]
        try:
            cls = getattr(modeling_file, name)
            source = inspect.getsource(_unwrap_undecorated_method(cls.forward, cls.__qualname__))
        except Exception:
            continue
        source = eager_rewrites.get(name, source)
        old, new, mode = next((alt for alt in alternatives if source.count(alt[0]) == 1), alternatives[0])
        try:
            mode = mode()
        except Exception:
            continue
        if not mode:
            continue
        if source.count(old) == 1:
            applicable[name] = source if mode == "stock" else source.replace(old, new)
            if mode != "stock" and "unsloth_sinkhorn_knopp" in new:
                # Rebound block forwards need their helpers in the modeling module's globals.
                from unsloth_zoo.temporary_patches.mhc_sinkhorn import unsloth_sinkhorn_knopp

                modeling_file.unsloth_sinkhorn_knopp = unsloth_sinkhorn_knopp
    return applicable


def model_function_source_rewrites(modeling_file, model_type):
    applicable = {}
    for name, (old, new) in MODEL_FUNCTION_SOURCE_REWRITES.get(model_type, {}).items():
        try:
            source = inspect.getsource(getattr(modeling_file, name))
        except Exception:
            continue
        if source.count(old) == 1:
            applicable[name] = (old, new)
    for name, safe in MODEL_FUNCTION_SAFE_SOURCES.get(model_type, {}).items():
        if name in applicable:
            continue
        try:
            source = inspect.getsource(getattr(modeling_file, name))
        except Exception:
            continue
        if source.count(safe) == 1:
            applicable[name] = (safe, safe)
    return applicable


def calls_disable_compile_function(source, disable_compile_functions):
    """Names from `DISABLE_COMPILE_FUNCTIONS` that `source` CALLS: a superset of the
    `called_functions` test above, which also wants `def <name>` locally and so misses
    imported-only helpers. `[^\\w.]` excludes attribute calls: qwen3_vl, glm4v and
    qwen2_5_vl define a method of the same name."""
    return sorted(
        name
        for name in disable_compile_functions
        if re.search(r"[^\w.]" + re.escape(name) + r"[\s]{0,}\(", source)
    )


def modules_wrapping_disabled_attention(inits, disabled_attention_modules):
    """Modules whose `__init__` builds a compile-disabled attention module, directly or through
    another such module. Compiled, each graph-breaks at every call (GraniteSpeechConformerBlock,
    Gemma3nAudioConformerAttention, Blip2QFormerAttention), so they stay eager like layers that
    call `self.self_attn`; their own compiled children still compile."""
    found = set()
    targets = set(disabled_attention_modules)
    while targets:
        new = {
            module
            for module, init in inits.items()
            if module not in found
            and module not in disabled_attention_modules
            and any(re.search(rf"\b{re.escape(x)}\(", init) for x in targets)
        }
        found |= new
        targets = new
    return found


def function_defined_elsewhere(modeling_file, name):
    """True if `modeling_file.<name>` is imported from another file (a same-named method can match `def <name>`)."""
    try:
        function = inspect.unwrap(getattr(modeling_file, name))
        # `import copy` beside a method `def copy(self)`: the name matches a def, but its source is the stdlib file.
        if inspect.ismodule(function):
            return True
        if not inspect.isfunction(function):
            return False
        function_file = inspect.getsourcefile(function)
        modeling_source_file = inspect.getsourcefile(modeling_file)
    except Exception:
        return False
    if function_file is None or modeling_source_file is None:
        return False
    return os.path.realpath(function_file) != os.path.realpath(modeling_source_file)


def signature_with_string_annotations(signature):
    """Quote annotations: module-path names the generated file never imports raise NameError."""
    empty = inspect.Parameter.empty
    def stringify(annotation):
        if annotation is empty or isinstance(annotation, str):
            return annotation
        return inspect.formatannotation(annotation)
    try:
        return signature.replace(
            parameters = [
                parameter.replace(annotation = stringify(parameter.annotation))
                for parameter in signature.parameters.values()
            ],
            return_annotation = stringify(signature.return_annotation),
        )
    except Exception:
        return signature


def function_has_tensor_inputs(source: str) -> bool:
    """False when every parameter has a non-tensor annotation: nothing for Dynamo to trace."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except Exception:
        return True
    function = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if function is None:
        return True
    args = function.args
    if args.vararg is not None or args.kwarg is not None:
        return True
    positional = list(args.posonlyargs) + list(args.args)
    parameters = positional + list(args.kwonlyargs)
    if len(parameters) == 0:
        return True
    if parameters[0].arg in ("self", "cls"):
        return True
    # A literal default types an unannotated parameter; anything else may be a tensor.
    defaults = {}
    for parameter, default in zip(positional[len(positional) - len(args.defaults):], args.defaults):
        defaults[parameter.arg] = default
    for parameter, default in zip(args.kwonlyargs, args.kw_defaults):
        if default is not None:
            defaults[parameter.arg] = default
    scalar_names = {"int", "float", "bool", "str", "bytes", "None", "list", "tuple", "dict", "set", "Sequence", "Iterable", "Mapping", "device", "dtype"}
    for parameter in parameters:
        if parameter.annotation is None:
            default = defaults.get(parameter.arg)
            if isinstance(default, ast.Constant) and not isinstance(default.value, type(Ellipsis)):
                continue
            return True
        annotation = ast.unparse(parameter.annotation)
        names = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", annotation))
        if "Tensor" in annotation or "tensor" in annotation:
            return True
        if not names <= scalar_names | {"Optional", "Union", "List", "Tuple", "Dict", "Set", "torch", "typing"}:
            return True
    return False
pass


_INIT_ONLY_CALLERS = frozenset(("__init__", "__post_init__", "_init_weights", "post_init"))


def function_only_called_at_init(module_source: str, name: str) -> bool:
    """True if ``name`` is only reached from ``__init__``-time methods (directly or via such
    helpers): these build buffers on meta, so compiling them fails at load. False if unparseable."""
    return _only_called_at_init(_init_only_callers_of(module_source), name)
pass


def _init_only_callers_of(module_source):
    """Called name -> set of owners, built once per source; None if unparseable."""
    try:
        tree = ast.parse(textwrap.dedent(module_source))
    except Exception:
        return None
    callers_of = {}
    # owner = (name, is_method); nested defs keep their enclosing owner.
    def visit(node, owner):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if isinstance(node, ast.ClassDef):
                    visit(child, (child.name, True))
                else:
                    visit(child, (child.name, False) if owner is None else owner)
                continue
            if isinstance(child, ast.Call):
                func = child.func
                called = func.id if isinstance(func, ast.Name) else None
                if called is not None:
                    callers_of.setdefault(called, set()).add(owner)
            visit(child, owner)
    visit(tree, None)
    return callers_of
pass


def _only_called_at_init(callers_of, name):
    if callers_of is None:
        return False
    seen = set()  # fresh per query: transitive and cyclic answers depend on it
    def init_only(fn):
        if fn in seen:
            return True
        seen.add(fn)
        owners = callers_of.get(fn)
        if not owners:
            return False
        for owner in owners:
            if owner is None:
                return False  # called at module import time or from a class body
            owner_name, is_method = owner
            if is_method:
                # self.<name>() calls are untracked (MPT forward: self.build_mpt_alibi_tensor).
                if owner_name in _INIT_ONLY_CALLERS:
                    continue
                return False
            if not init_only(owner_name):
                return False
        return True
    return init_only(name)
pass


def calls_mask_creation_function(source):
    """`transformers.masking_utils` `create*` factories that `source` CALLS.

    Mask builders branch on tensor VALUES (`flex_attention_mask` does `if not
    fast_all(attention_mask)`), so fullgraph = True cannot capture a caller; they
    are emitted uncompiled. Matched by call rather than by source substring: the
    literal this replaced stopped matching the moment transformers added a kwarg.
    Names come from the installed transformers, so no version gate is needed."""
    return calls_disable_compile_function(source, get_mask_functions())


def has_data_dependent_call(source):
    """`.nonzero()` / `.tolist()` / `.item()`: unguardable under fullgraph = True."""
    return (
        ".nonzero()" in source
        or ".tolist()" in source
        or ".item()" in source
    )


def splits_tokens_by_expert(cls):
    """Reads the whole class: JetMoeMoA routes in helper methods."""
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):
        return False
    return "self.router(" in source and "expert_size" in source


def loops_over_checkpointed_layers(modeling_file, init, forward):
    """A forward looping over `GradientCheckpointingLayer`s (Wav2Vec2FeatureEncoder's conv
    layers) graph breaks once per layer under gradient checkpointing: Dynamo skips the
    checkpoint function `GradientCheckpointingLayer.__call__` hands each layer to."""
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        return False
    if not re.search(r"^\s*for\s[^\n]+?\sin\s[^\n]*\bself\.\w+", forward, flags = re.MULTILINE):
        return False
    for name in set(re.findall(r"\b([A-Za-z_]\w*)\(", init)):
        cls = getattr(modeling_file, name, None)
        if isinstance(cls, type) and issubclass(cls, GradientCheckpointingLayer):
            return True
    return False


def data_dependent_helpers(modeling_file, called_functions):
    """Helpers the module forward screen misses (e.g. Qwen3-Omni chunk_and_pad_features)."""
    found = []
    for name in called_functions:
        function = getattr(modeling_file, name, None)
        if function is None or inspect.isclass(function):
            continue
        try:
            source = inspect.getsource(function)
        except Exception:
            continue
        if has_data_dependent_call(source):
            found.append(name)
    return found


# Re-exported from .model_lists so callers can keep using
# `from unsloth_zoo.compiler import FORCE_FLOAT32`.
from .model_lists import FORCE_FLOAT32  # noqa: E402,F401


_full_license_header = """
# Unsloth auto generated code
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

"""

_license_header = (
    _full_license_header
    + """
import os
import sys
import torch
import importlib.util
import math
if importlib.util.find_spec("unsloth_studio") is None:
    UNSLOTH_STUDIO_ENABLED = False
else:
    UNSLOTH_STUDIO_ENABLED = os.environ.get("UNSLOTH_STUDIO_DISABLED", "0") == "0"
pass
from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable
import math

UNSLOTH_ENABLE_LOGGING = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"
UNSLOTH_ENABLE_CCE = os.environ.get("UNSLOTH_ENABLE_CCE", "1") == "1"
UNSLOTH_COMPILE_DISABLE = os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial",)
UNSLOTH_COMPILE_LOCATION = os.environ.get("UNSLOTH_COMPILE_LOCATION", "unsloth_compiled_cache")
if UNSLOTH_COMPILE_LOCATION not in sys.path:
    sys.path.insert(0, UNSLOTH_COMPILE_LOCATION)

import logging
logger_compiler = logging.getLogger(__name__)
if UNSLOTH_ENABLE_LOGGING:
    logger_compiler.setLevel(logging.DEBUG)

# Kept for code that reads it; the count itself is UNSLOTH_INFERENCE_RUNS, shared by every generated module.
global INFERENCE_RUNS
INFERENCE_RUNS = 0

try:
    import torch._dynamo.eval_frame as torch_dynamo_eval_frame
    torch_dynamo_eval_frame._stance.stance
    torch_compiler_set_stance = torch.compiler.set_stance
except:
    torch_dynamo_eval_frame = None
    torch_compiler_set_stance = None
pass

# The stance is process wide, so whether Unsloth owns it lives in unsloth_zoo, shared by
# every generated module: inference in one model's module, training in another's.
from unsloth_zoo.temporary_patches.utils import UNSLOTH_EAGER_STANCE_OWNED, unsloth_claim_eager_stance, unsloth_owns_stance, unsloth_release_stance
from unsloth_zoo.temporary_patches.utils import UNSLOTH_INFERENCE_RUNS, unsloth_reset_inference_runs
# Training forwards restore the default stance unless the user chose eager_on_recompile themselves.
from unsloth_zoo.temporary_patches.utils import unsloth_training_stance

from unsloth_zoo import DEVICE_TYPE_TORCH, DEVICE_COUNT
from unsloth_zoo.temporary_patches.utils import UNSLOTH_DECODE_COMPILE
"""
)

# HAS_CUT_CROSS_ENTROPY travels with fused_linear_cross_entropy because the generated
# causal-LM branch consults it. UNSLOTH_ENABLE_CCE defaults on and knows nothing about
# whether `linear_cross_entropy` imported, so wherever that import is refused the flag
# alone routed into fused_linear_cross_entropy and raised NameError. The elif below it
# computes the standard loss, the documented fallback.
_disabled_sdpa_code = f"""{_license_header}

from unsloth_zoo.loss_utils import (
    HAS_CUT_CROSS_ENTROPY,
    fused_linear_cross_entropy,
    unsloth_fused_ce_loss,
)
from unsloth_zoo.fused_losses.forward_adapter import lm_head_fake_quantize, lm_head_input, lm_head_needs_module_forward, lm_head_weight_meta, unsloth_fused_lm_head_loss
from unsloth_zoo.fused_losses.forward_install import _can_fuse_loss, _fuses_model
from unsloth_zoo.compiler import lm_head_on_old_cuda_arch
from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_count_aware_cross_entropy, unsloth_loss_count_kwargs, unsloth_fsdp_unshard
from unsloth_zoo.fused_losses.aux_loss import unsloth_ga_scale_aux_loss

scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention
@torch.compiler.disable(recursive = False)
def disable_compile_scaled_dot_product_attention(*args, **kwargs):
    return scaled_dot_product_attention(*args, **kwargs)
pass


from transformers.modeling_flash_attention_utils import is_flash_attn_available

if is_flash_attn_available():
    try:
        from transformers.modeling_flash_attention_utils import flash_attn_supports_top_left_mask
    except:
        flash_attn_supports_top_left_mask = None
    try:
        from transformers.modeling_flash_attention_utils import _flash_attention_forward
    except:
        _flash_attention_forward = None
    try:
        from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
    except:
        FlashAttentionKwargs = None
    try:
        from transformers.modeling_flash_attention_utils import flash_attn_varlen_func
    except:
        flash_attn_varlen_func = None
else:
    flash_attn_supports_top_left_mask = None
    _flash_attention_forward = None
    FlashAttentionKwargs = None
    flash_attn_varlen_func = None
pass

"""

_patch_functions = [
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "ConvTranspose3d",
    "BatchNorm1d",
    "BatchNorm2d",
    "BatchNorm3d",
    "GroupNorm",
    "RMSNorm",
    "LayerNorm",
    # "CrossEntropyLoss",
]


def no_update_causal_mask(*args, **kwargs):
    return None


# SDPA (is_causal) and flash attention stay causal without a mask; eager / flex would see future tokens.
_MASK_FREE_ATTENTION = ("sdpa", "flash_attention_2", "flash_attention_3")


def make_no_update_causal_mask(original):
    if getattr(original, "_unsloth_no_causal_mask", False):
        return original

    @functools.wraps(original)
    def _update_causal_mask(self, *args, **kwargs):
        if getattr(getattr(self, "config", None), "_attn_implementation", None) in _MASK_FREE_ATTENTION:
            return None
        return original(self, *args, **kwargs)

    _update_causal_mask._unsloth_no_causal_mask = True
    return _update_causal_mask


_SYMBOOL_IS_CAUSAL = re.compile(
    r"^(?P<pad>[ \t]*)is_causal = (?P<b>bool\()?(?P<mask>[A-Za-z_][A-Za-z0-9_]*) is None and "
    r"(?P<len>[A-Za-z_][A-Za-z0-9_]*) > 1(?(b)\))[ \t]*$",
    flags = re.MULTILINE,
)


def sdpa_is_causal_as_bool(source):
    """`is_causal = mask is None and q_len > 1` (transformers 4.x OLMoE / Nemotron / DBRX / PhiMoE ...) and its
    `bool(...)` form (StableLM) are a SymBool once the sequence dim is dynamic (Unsloth's block compile marks it;
    Dynamo keeps bool() of a SymBool symbolic), and SDPA takes only a bool: Dynamo broke the graph at every
    attention call. The conditional form, as Llama uses, guards on the length instead."""
    return _SYMBOOL_IS_CAUSAL.sub(
        lambda m: f"{m['pad']}is_causal = True if {m['mask']} is None and {m['len']} > 1 else False", source
    )


def replace_with_grouped_query_attention(module, source):
    # All Unsloth Zoo code licensed under LGPLv3
    if "enable_gqa" not in torch.nn.functional.scaled_dot_product_attention.__doc__:
        return source

    grouped_query_attention_finder = (
        r"(key_states \= repeat_kv[^\n]{1,}\n[\s]{1,}"
        r"value_states \= repeat_kv[^\n]{1,}\n[\s]{1,}"
        r"(.+?)"
        r"query_states \= query_states\.contiguous\(\)\n[\s]{1,}"
        r"key_states \= key_states\.contiguous\(\)\n[\s]{1,}"
        r"value_states \= value_states\.contiguous\(\))"
    )

    found = re.findall(
        grouped_query_attention_finder,
        source,
        flags=re.DOTALL | re.MULTILINE,
    )
    if len(found) == 1:
        found = found[0]
        # Should be == 2, but Llama has key_states = self.k_norm(key_states)
        if (
            found[0].count("key_states = ") >= 2
            and found[0].count("value_states = ") >= 2
        ):
            print(f"Unsloth: Transforming {module}.")
            all_source = source
            source = re.sub(
                grouped_query_attention_finder,
                r"\2pass\n",
                source,
                flags=re.DOTALL | re.MULTILINE,
            )
            source = source.replace(
                "dropout_p=self.dropout if self.training else 0.0,",
                "dropout_p=self.dropout if self.training else 0.0, "
                "enable_gqa=self.num_key_value_groups != 1,",
            ).replace(
                "dropout_p=self.attention_dropout if self.training else 0.0,",
                "dropout_p=self.attention_dropout if self.training else 0.0, "
                "enable_gqa=self.num_key_value_groups != 1,",
            )
        pass
    pass

    # `output_attentions` super().forward chain rewriter.
    #
    # Old shape (transformers <= 4.49 on Llama / Mistral / Qwen2):
    #
    #     if output_attentions:
    #         logger.warning_once(...)
    #         return super().forward(
    #             hidden_states=hidden_states,
    #             ...
    #         )
    #
    # We rewrite the whole `if output_attentions: ... return super().forward(...)`
    # block to a hard `raise RuntimeError(...)` so the rest of zoo's
    # compile pipeline can assume `output_attentions=False`.
    #
    # New shape on transformers 4.50+: the entire eager-attention chain
    # was removed. Forward methods now take a `**kwargs` catch-all and
    # `output_attentions` is silently ignored / never branches into a
    # super().forward() return. The bug zoo was working around (eager
    # attention silently re-entering and breaking the compile graph) is
    # gone upstream.
    #
    # The regex below silently no-ops on 4.50+ because the pattern
    # simply isn't there. That is the CORRECT behaviour: there's nothing
    # to rewrite. We keep the rewrite for older transformers and add a
    # secondary fallback so a partial-shape match (e.g. an upstream that
    # kept the `if output_attentions:` guard but dropped the super()
    # return) still hardens to the same RuntimeError.
    rewritten, n_old = re.subn(
        r"if output_attentions\:.+?return super\(\)\.forward.+?\)",
        "if output_attentions: raise RuntimeError('Unsloth: Not supported')",
        source,
        flags=re.DOTALL | re.MULTILINE,
    )
    if n_old:
        return rewritten
    # Fallback: cover the bare `if output_attentions:` guard followed by
    # a `return super().forward(...)` separated by an arbitrary body
    # (logger warning, raise, etc.). Matches the legacy shape with a
    # looser anchor; still no-ops on 4.50+ where the guard is gone.
    # `[ \t][^\n]+`, not `[ \t]+[^\n]+`: that split backtracks exponentially (DeepseekOcr2).
    rewritten, n_loose = re.subn(
        r"if[ \t]+output_attentions[ \t]*:[^\n]*\n(?:[ \t][^\n]+\n)*?[ \t]+return[ \t]+super\(\)\.forward\([^)]*\)",
        "if output_attentions: raise RuntimeError('Unsloth: Not supported')",
        source,
        flags=re.MULTILINE,
    )
    # If neither shape matched we silently return the source unchanged.
    # On transformers 4.50+ that's the intended outcome: upstream removed
    # the chain this rewriter was patching, so there's nothing to fix.
    return rewritten if n_loose else source


pass




_AITER_SDPA_NAMES = frozenset((
    "scaled_dot_product_attention",
    "F.scaled_dot_product_attention",
    "nn.functional.scaled_dot_product_attention",
    "torch.nn.functional.scaled_dot_product_attention",
))


def _dotted_name(node):
    """Render an ast expression as a dotted name, or None if it is not one."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _is_plain_causal_sdpa(node):
    """Match exactly `out = <prefix.>scaled_dot_product_attention(q, k, v, is_causal=True)`.

    Rejects attn_mask/dropout_p/scale/enable_gqa, positional extras,
    is_causal=False or a variable, non-Name q/k/v, and attribute/tuple targets.
    """
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return None
    target = node.targets[0]
    if not isinstance(target, ast.Name):
        return None
    call = node.value
    if not isinstance(call, ast.Call):
        return None
    if _dotted_name(call.func) not in _AITER_SDPA_NAMES:
        return None
    if len(call.args) != 3 or not all(isinstance(a, ast.Name) for a in call.args):
        return None
    if len(call.keywords) != 1:
        return None
    keyword = call.keywords[0]
    if keyword.arg != "is_causal":
        return None
    if not (isinstance(keyword.value, ast.Constant) and keyword.value.value is True):
        return None
    return target.id, [a.id for a in call.args]


def _owns_its_lines(node, lines):
    """True when the statement is alone on its line(s).

    Rejects `a = 1; out = sdpa(...)` and `if c: out = sdpa(...)`, where replacing
    the line range would delete the neighbour or the `if` header.
    """
    if lines[node.lineno - 1][:node.col_offset].strip():
        return False
    after = lines[node.end_lineno - 1][node.end_col_offset:].strip()
    return not after or after.startswith("#")


# Marker makes a second pass a no-op; without it, SDPA fallbacks match and triple the block.
_AITER_MARKER = "# AMD aiter Flash Attention"


def _unique_suffix(source):
    """Pick a name suffix that collides with nothing already in the source."""
    suffix, counter = "", 0
    while any(f"{n}{suffix}" in source for n in (
        "_aiter_fn", "_aiter_ok", "_aiter_q", "_aiter_k", "_aiter_v",
        "_aiter_out", "_call_aiter_safe", "_aiter_device_type",
    )):
        counter += 1
        suffix = f"_{counter}"
    return suffix


def replace_sdpa_with_amd_aiter(source):
    """
    For AMD ROCm with amd-aiter installed: replace scaled_dot_product_attention
    calls with amd-aiter Flash Attention in the compiled source.

    Activation requires ALL of:
      1. get_amd_attention_implementation() == "amd_aiter" (ROCm >= 7.0, aiter
         installed, gfx942 or gfx950)
      2. the statement is exactly
         `<name> = <prefix.>scaled_dot_product_attention(q, k, v, is_causal=True)`
         with q/k/v plain names, matched on the parsed AST rather than on text
      3. the statement occupies its own line(s)
      4. at runtime: q/k seq lengths equal (SDPA aligns causal masks top-left,
         aiter bottom-right), fp16/bf16, and no input requires grad (aiter
         asserts return_lse for backward, which we omit, so this is inference
         only)
      5. failures return None from a helper and fall back to SDPA

    Selecting on the AST means comments and string literals can never be
    rewritten, and unparseable source is returned untouched. Idempotent: already
    rewritten source carries a marker and is returned unchanged.

    Known limitation: Unsloth's own compiled SDPA paths emit attn_mask= or
    is_causal=<variable>, which guard 2 correctly rejects, so this only matches
    user-code calls. Wiring it to Unsloth's shim is a separate follow-up.

    No-op on NVIDIA, and on ROCm without amd-aiter, ROCm < 7.0 or another arch.
    """
    from unsloth_zoo.device_type import get_amd_attention_implementation
    if get_amd_attention_implementation() != "amd_aiter":
        return source

    # Already rewritten, so leave it alone. Compiled sources can be handed back
    # here (cached modules, repeated compile passes) and this must be a fixed
    # point, not a second wrap.
    if _AITER_MARKER in source:
        return source

    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Rewriting source we cannot parse would turn a parse error into
        # corrupted code.
        return source

    lines = source.splitlines(keepends = True)
    matches = [
        (node, parsed[0], tuple(parsed[1]))
        for node in ast.walk(tree)
        for parsed in [_is_plain_causal_sdpa(node)]
        if parsed is not None and _owns_its_lines(node, lines)
    ]
    if not matches:
        return source

    suffix = _unique_suffix(source)
    fn_var  = f"_aiter_fn{suffix}"
    ok_var  = f"_aiter_ok{suffix}"
    out_tmp = f"_aiter_out{suffix}"
    safe_fn = f"_call_aiter_safe{suffix}"
    dt_mod  = f"_aiter_device_type{suffix}"
    qt, kt, vt = f"_aiter_q{suffix}", f"_aiter_k{suffix}", f"_aiter_v{suffix}"

    # Bottom up so earlier line numbers stay valid.
    for node, out_var, (q_var, k_var, v_var) in sorted(
        matches, key = lambda item: item[0].lineno, reverse = True,
    ):
        indent = " " * node.col_offset

        def sdpa_fallback(pad):
            return [
                f"{pad}{out_var} = torch.nn.functional.scaled_dot_product_attention(",
                f"{pad}    {q_var}, {k_var}, {v_var}, is_causal=True)",
            ]

        block = [
            f"{indent}{_AITER_MARKER}, requires: pip install amd-aiter (ROCm >= 7.0)",
            f"{indent}import unsloth_zoo.device_type as {dt_mod}",
            f"{indent}{fn_var} = (",
            f"{indent}    {dt_mod}.get_amd_flash_attn_func({q_var}.device)",
            f"{indent}    if {dt_mod}.AMD_PER_DEVICE_CACHES else {dt_mod}.get_amd_flash_attn_func()",
            f"{indent})",
            f"{indent}{ok_var} = (",
            f"{indent}    {fn_var} is not None",
            # SDPA aligns causal masks top-left, aiter bottom-right; they agree
            # only at equal q/k lengths.
            f"{indent}    and {q_var}.shape[-2] == {k_var}.shape[-2]",
            f"{indent}    and {q_var}.dtype in (torch.float16, torch.bfloat16)",
            # aiter asserts return_lse when any input requires grad
            # (aiter/ops/mha.py) and we omit it, so this is inference only.
            f"{indent}    and not ({q_var}.requires_grad or {k_var}.requires_grad or {v_var}.requires_grad)",
            f"{indent})",
            f"{indent}if {ok_var}:",
            f"{indent}    {qt} = {q_var}.transpose(1, 2)",
            f"{indent}    {kt} = {k_var}.transpose(1, 2)",
            f"{indent}    {vt} = {v_var}.transpose(1, 2)",
            # A helper returning None keeps try/except out of the compiled
            # region, which torch.compile(fullgraph=True) would reject.
            f"{indent}    def {safe_fn}(_fn, _q, _k, _v):",
            f"{indent}        try: return _fn(_q, _k, _v, causal=True)",
            f"{indent}        except Exception: return None",
            f"{indent}    {out_tmp} = {safe_fn}({fn_var}, {qt}, {kt}, {vt})",
            f"{indent}    if {out_tmp} is not None:",
            f"{indent}        {out_var} = {out_tmp}.transpose(1, 2)",
            f"{indent}    else:",
        ] + sdpa_fallback(indent + " " * 8) + [
            f"{indent}else:",
        ] + sdpa_fallback(indent + " " * 4)
        lines[node.lineno - 1 : node.end_lineno] = [("\n".join(block)) + "\n"]

    return "".join(lines)


def _temp_compile_folder_is_ours(location):
    """A real directory (not a link) owned by this user that no group member or other user can write.
    A group-writable one (an older 0775 umask-002 folder) falls back to the 0700 `_<uid>` folder."""
    try:
        st = os.lstat(location)
    except OSError:
        return False
    return (
        stat.S_ISDIR(st.st_mode)
        and st.st_uid == os.geteuid()
        and not (st.st_mode & 0o022)
    )


def _private_temp_compile_folder(base, leaf):
    """The temp fallback cache, never one another user created.

    The system temp dir is shared on POSIX, so `<tmp>/<leaf>` can be pre-created
    (or linked) by another account, and whatever it holds is then imported. Use it
    only if it is ours; else use `<tmp>/<leaf>_<uid>`, created 0700. Deterministic,
    so every rank on a node and every later run agrees on the same folder."""
    location = os.path.join(base, leaf)
    os.makedirs(location, mode=0o700, exist_ok=True)
    if os.name != "posix" or _temp_compile_folder_is_ours(location):
        return location
    private = os.path.join(base, f"{leaf}_{os.geteuid()}")
    try:
        os.mkdir(private, 0o700)
    except FileExistsError:
        pass
    if _temp_compile_folder_is_ours(private):
        return private
    raise RuntimeError(
        f"Unsloth: Refusing the temp compile folders `{location}` and `{private}`: "
        f"they are not directories owned by this user that others cannot write. "
        f"Set UNSLOTH_COMPILE_LOCATION to a writable directory you own."
    )


def _get_compile_folder(use_tempfile=False):
    global UNSLOTH_COMPILE_LOCATION
    global UNSLOTH_COMPILE_USE_TEMP
    if UNSLOTH_COMPILE_USE_TEMP or use_tempfile:
        UNSLOTH_COMPILE_USE_TEMP = True
        leaf = os.path.basename(UNSLOTH_COMPILE_LOCATION)
        location = _private_temp_compile_folder(tempfile.gettempdir(), leaf)
        logger.info(
            f"Unsloth: We'll be using `{location}` for temporary Unsloth patches."
        )
    else:
        location = UNSLOTH_COMPILE_LOCATION
        try:
            os.makedirs(location, exist_ok=True)
            return location, UNSLOTH_COMPILE_USE_TEMP
        except Exception as e:
            logger.error(
                f"Unsloth: Failed to create directory `{UNSLOTH_COMPILE_LOCATION}` because {str(e)}"
            )
            # Each rank resolves its own temp directory; creating rank 0's temp path here could raise before the broadcast completes.
            UNSLOTH_COMPILE_USE_TEMP = True
            return None, True
    return location, UNSLOTH_COMPILE_USE_TEMP


pass


def get_compile_folder(use_tempfile=False):
    # tempfile.gettempdir() can differ by node. Never broadcast rank 0's temp
    # path: every rank has to resolve and create its own node-local directory.
    use_temp = UNSLOTH_COMPILE_USE_TEMP or use_tempfile
    if torch_distributed_is_initialized():
        # A rank can fall back before the process group exists. Once collectives
        # are available, converge that rank-local state before anyone returns.
        use_temp = distributed_any(use_temp)
    if use_temp:
        location = None
        local_error = None
        try:
            location, _ = _get_compile_folder(use_tempfile=True)
        except Exception as error:
            local_error = error
        agreed_error = _agreed_error(
            local_error, "Node-local temp compile folder creation",
        )
        if agreed_error is not None:
            raise agreed_error
        return location, True

    location, use_temp = distributed_function(
        2, _get_compile_folder, False
    )
    # Rank 0 can fall back while creating the persistent cache. The broadcast
    # tells every rank to switch modes, but its temp path is not portable.
    if use_temp:
        return get_compile_folder(use_tempfile=True)
    return location, False


pass


@functools.lru_cache(1)
def get_mask_functions():
    try:
        import transformers.masking_utils

        masking_utils = dir(transformers.masking_utils)
        return [x for x in masking_utils if x.startswith("create")]
    except:
        return []


pass


def _dispatches_attention_at_runtime(forward_source):
    """True when attention goes only through ``ALL_ATTENTION_FUNCTIONS``, with no direct SDPA call."""
    return (
        "ALL_ATTENTION_FUNCTIONS" in forward_source
        and "scaled_dot_product_attention" not in forward_source
    )


def _all_attention_functions_has_sdpa():
    """Return True if ``transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS``
    (or its post-4.50 attention-interface equivalent) registers an "sdpa"
    entry.

    transformers 4.50+ moved per-attention-mechanism dispatch into a
    registry-backed `ALL_ATTENTION_FUNCTIONS` mapping. Some models still
    declare the legacy `_supports_sdpa` class attribute, but most modern
    ones (Llama, Mistral, Qwen3, ...) rely entirely on the registry.
    When zoo's source-string marker probe at compiler.py:3390-3392
    misses, falling back to this check lets us still detect SDPA support
    on those modern models.

    Forwards-compat: probes a handful of plausible attribute names on
    `transformers.modeling_utils` and `transformers.integrations.sdpa_attention`.
    Returns False on any failure -- the caller treats False as "no
    evidence of SDPA support" and leaves SDPA off, which is the safe
    behaviour.
    """
    try:
        import transformers.modeling_utils as _mu  # noqa: WPS433
    except Exception:
        return False
    # The canonical post-4.50 name. We also probe a few historical /
    # candidate names so the helper survives further upstream renames.
    for attr in (
        "ALL_ATTENTION_FUNCTIONS",
        "ATTENTION_INTERFACES",
        "AttentionInterface",
        "_ALL_ATTENTION_FUNCTIONS",
    ):
        reg = getattr(_mu, attr, None)
        if reg is None:
            continue
        try:
            # Most candidates are mapping-like ({"sdpa": ..., "flash_attention_2": ...}).
            if "sdpa" in reg:
                return True
        except Exception:
            pass
        # AttentionInterface in some 5.x previews is a class with a class-level
        # registry. Probe the obvious attribute names.
        for sub in ("_registry", "_global_mapping", "_mapping", "registry"):
            inner = getattr(reg, sub, None)
            if inner is None:
                continue
            try:
                if "sdpa" in inner:
                    return True
            except Exception:
                continue
    return False


pass


def _is_single_operand(expression):
    # `.to(<expression>.dtype)` only reads right for one operand: `a + b` becomes `a + (b.dtype)`.
    try:
        node = ast.parse(expression.strip(), mode = "eval").body
    except SyntaxError:
        return False
    return isinstance(node, (ast.Name, ast.Attribute, ast.Call, ast.Subscript))
pass


# Convert F.softmax(x, ...) to F.softmax(x, ..., dtype = torch.float32).to(x.dtype)
def higher_precision_softmax(source):
    """
    Converts all softmax to float32 (a softmax already given dtype=torch.float32 is left alone) for eg:
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    probs = F.softmax(combined_logits, dim=-1, dtype=combined_logits.dtype)
    routing_weights = torch.nn.functional.softmax(concatenated_gate_logits, dim=-1)
    """
    softmax_objects = re.finditer(
        r"(nn\.functional\.softmax|F\.softmax)"
        r"\("
        r"([^,]{1,}), "
        r"(dim[ ]?\=[ ]?[\-0-9]{1,2})"
        r"(\,[ ]?dtype[^\)]{1,})?"
        r"\)"
        # Idempotency: skip the rewrite when the softmax(...) is already
        # followed by `.to(<variable>.dtype)`. Without this lookahead,
        # re-running higher_precision_softmax on already-rewritten source
        # appends another `.to(<variable>.dtype)` per pass (the existing
        # cast is outside the matched span and `source.replace(...)`
        # leaves it in place, producing `softmax(...).to(x.dtype).to(x.dtype)`).
        r"(?!\s*\.to\(\s*\2\s*\.dtype\s*\))",
        source,
    )
    for item in softmax_objects:
        full_match, matches = item.group(0), item.groups()
        softmax, variable, dim, dtype = matches
        if not _is_single_operand(variable):
            continue
        # Already float32: the source keeps the probabilities in float32 on purpose (MoE routers such as
        # Gemma-4's take top-k, renormalise and scale them in float32). Casting back to a 16-bit input dtype
        # rounds them before top-k, which can flip near-tied expert choices.
        if dtype is not None and re.fullmatch(r",\s*dtype\s*=\s*torch\.float(32)?\s*", dtype):
            continue
        new = (
            f"{softmax}({variable}, {dim}, dtype = torch.float32).to({variable}.dtype)"
        )
        source = source.replace(full_match, new)
    return source


pass


# Convert  torch.mean(X ** 2, dim=-1, keepdim=True) ** 0.5
# to      (torch.mean(X.to(torch.float32) ** 2, dim=-1, keepdim=True) ** 0.5).to(X.dtype)
def higher_precision_sqrt_mean(source):
    """
    Converts all sqrt(mean(X**2)) to float32
    torch.mean(hidden_states[0] ** 2, dim=-1, keepdim=True) ** 0.5
    target_magnitude = torch.mean(hidden_states_0**2, dim=-1, keepdim=True) ** 0.5
    """
    sqrt_mean_objects = re.finditer(
        r"(torch\.mean|torch\.sum)"
        r"\("
        r"([a-zA-Z0-9\_\[\]]{1,})[ ]{0,}"
        r"(\*\*)[ ]{0,}"
        r"([\d]{1,})"
        r"([^\)]{0,})"
        r"\)"
        r"[ ]{0,}"
        r"(\*\*)[ ]{0,}"
        r"([\d\.]{1,})",
        source,
    )
    for item in sqrt_mean_objects:
        full_match, matches = item.group(0), item.groups()
        mean, variable, _, power, rest, _, divisor = matches
        new = f"({mean}((({variable}).to(torch.float32)**{(power)}){rest})**({divisor})).to(({variable}).dtype)"
        source = source.replace(full_match, new)
    pass

    """
    Converts all sqrt(mean(X**2)) on 2 lines to float32
    new_magnitude = torch.mean(current_hidden_state**2, dim=-1, keepdim=True)
    new_magnitude = torch.sqrt(torch.maximum(new_magnitude, epsilon_tensor.to(target_magnitude.device)))
    """
    sqrt_mean_objects = re.finditer(
        r"([a-zA-Z0-9\_]{1,})[ ]{0,}\=[ ]{0,}"
        r"(torch\.mean|torch\.sum)"
        r"\("
        r"([a-zA-Z0-9\_\[\]]{1,})[ ]{0,}"
        r"(\*\*)[ ]{0,}"
        r"([\d]{1,})"
        r"([^\)]{0,})"
        r"\)"
        r"([\n ]{1,})"
        r"\1[ ]{0,}\=[ ]{0,}"
        r"(torch.sqrt)"
        r"\("
        r"(.*?)\1"
        r"(.*?)\)\n"
        r"(?:([ ]{1,})\3[ ]{0,}\=[ ]{0,}\3[ ]{0,}\*[ ]{0,}([a-zA-Z0-9\_]{1,})[ ]{0,}/[ ]{0,}\1\n)?",
        source,
    )
    for item in sqrt_mean_objects:
        full_match, matches = item.group(0), item.groups()
        (new_variable, mean, variable, _, power, rest, spaces, sqrt, inner, ending,
         indent, target) = matches
        if "\n" in ending:
            continue
        new = (
            f"{new_variable} = {mean}(({variable}).to(torch.float32)**{power}{rest})"
            f"{spaces}"
            f"{new_variable} = {sqrt}({inner}({new_variable}).to(torch.float32){ending})"
        )
        # Gemma3n altup renorm: X * target overflows float16 before the divide, so rescale in float32 and cast once.
        if target is not None:
            new += (
                f"\n{indent}{variable} = (({variable}).to(torch.float32) * {target} / {new_variable})"
                f".to(({variable}).dtype)\n"
            )
        else:
            new += f".to(({variable}).dtype)\n"
        source = source.replace(full_match, new)
    return source


pass


def fix_rotary_embedding_dtype(source):
    # Rotary Embeddings might be left in float32 since we upcast it
    # We downcast it to float16 if we see float32 for X's dtype
    if "cos.to" in source or "sin.to" in source:
        if os.environ.get("UNSLOTH_FORCE_CUSTOM_DTYPE", "") != "":
            custom_datatype = os.environ["UNSLOTH_FORCE_CUSTOM_DTYPE"]
            assert custom_datatype.count(";") >= 4
            checker, _dtype, _bnb_compute_dtype, _custom_datatype, execute_code = (
                custom_datatype.split(";", 4)
            )
            # Allow custom dtypes on all runs
            allow_all_runs = checker == "all"
            # Allow only on float16 datatypes
            allow_float16_runs = (
                checker == "float16" or checker == "torch.float16"
            ) and (os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1")
            if allow_all_runs or allow_float16_runs:
                # A lookup, not eval: the field names a dtype (`torch.float16`,
                # `None`, ...), it is not an expression to evaluate. `_get_dtype`
                # returns None for anything it does not recognise, which is the same
                # "no override" branch the `None` field already takes.
                dtype = _get_dtype(_dtype.strip().removeprefix("torch."))
                if dtype is not None:
                    if dtype == torch.float32:
                        source = source.replace(
                            "cos.to(dtype=x.dtype)",
                            "cos.to(dtype=torch.float16 if x.dtype == torch.float32 else x.dtype)",
                        )
                        source = source.replace(
                            "sin.to(dtype=x.dtype)",
                            "sin.to(dtype=torch.float16 if x.dtype == torch.float32 else x.dtype)",
                        )
                        return source
    return source


pass


def fix_attention_dtype_consistency(source):
    """
    Fix Q/K vs V dtype mismatch in attention. apply_rotary_pos_emb may promote
    Q/K (e.g. to float32 in 4-bit BNB when RoPE cos/sin are float32) while V stays
    float16/bfloat16; insert a cast aligning V's dtype with Q's.
    """
    pattern = re.compile(
        r"([ \t]*)(query_states\s*,\s*key_states\s*=\s*apply_rotary_pos_emb\([^\)]+\))"
    )
    matches = list(pattern.finditer(source))
    if not matches:
        return source

    for match in reversed(matches):
        indent = match.group(1)
        end_pos = match.end()
        next_chunk = source[end_pos:end_pos + 200]
        if "value_states = value_states.to(query_states.dtype)" in next_chunk:
            continue
        insert_code = (
            f"\n{indent}# Unsloth: align V dtype with Q after RoPE (fixes 4-bit dtype mismatch)\n"
            f"{indent}if value_states.dtype != query_states.dtype:\n"
            f"{indent}    value_states = value_states.to(query_states.dtype)"
        )
        source = source[:end_pos] + insert_code + source[end_pos:]

    return source


pass


# `self.norm(hidden_states.to(dtype = self.norm.weight.dtype))`, not followed by a cast back.
_ACTIVATION_FOLLOWS_NORM_DTYPE = re.compile(
    r"self\.(\w*norm\w*)\(\s*\w+\.to\(\s*(?:dtype\s*=\s*)?self\.\1\.weight\.dtype\s*\)\s*\)(?!\s*\.to\()"
)


# Use float32 for layernorms if we find evidence for it
def higher_precision_layernorms(modeling_file):
    norm_modules = list(
        re.finditer(
            r"\nclass[^\(\n]{1,}Norm\(nn\.Module\)"
            r".+?def __init__"
            r".+?self.weight"
            r".+?\nclass[^\(\n]{1,}",
            modeling_file,
            flags=re.DOTALL | re.MULTILINE,
        )
    )
    if len(norm_modules) == 0:
        return modeling_file
    norm_module = norm_modules[0]
    start, end = norm_module.span(0)
    # Search from start + 1: match runs into the next class; regex guarantees a later class.
    end = modeling_file.find("\nclass", start + 1)
    if end == -1: end = len(modeling_file)
    norm_module = modeling_file[start:end]
    dtype = torch.float16
    if "self.weight.to(torch.float32)" in norm_module:
        dtype = torch.float32
    elif "(self.weight * hidden_states).to(" in norm_module:
        dtype = torch.float32
    elif "self.weight * hidden_states.to(" in norm_module:
        dtype = torch.float16
    elif "self.weight.float()" in norm_module:
        dtype = torch.float32
    elif "return output * self.weight" in norm_module:
        dtype = torch.float16
    else:
        dtype = torch.float16

    # A block that feeds its norm `x.to(dtype = self.norm.weight.dtype)` and does not cast the result back
    # (Nemotron-H on transformers >= 5.18, whose RMSNorm became `self.weight.to(torch.float32) * x`) takes
    # the norm weight's dtype as its activation dtype: a float32 weight would turn the residual stream and
    # every mixer input into float32 and the next 16-bit Linear raises a dtype mismatch. That norm already
    # multiplies in float32, so the stored 16-bit weight loses nothing.
    if dtype == torch.float32 and _ACTIVATION_FOLLOWS_NORM_DTYPE.search(modeling_file):
        dtype = torch.float16

    higher_precision = os.environ.get("UNSLOTH_HIGH_PRECISION_LAYERNORM", "0") == "1"
    if dtype == torch.float32:
        higher_precision = True
    if higher_precision:
        print("Unsloth: Upcasting layernorm weights to float32")
    os.environ["UNSLOTH_HIGH_PRECISION_LAYERNORM"] = "1" if higher_precision else "0"


pass


disble_use_cache_logging = """
if hasattr(logger, "addFilter"):
    import logging
    class HideLoggingMessage(logging.Filter):
        def __init__(self, text): self.text = text
        def filter(self, x): return not (self.text in x.getMessage())
    pass
    logger.addFilter(HideLoggingMessage("`use_cache=True`"))
"""

_SKIP_TOKENS = {
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.COMMENT,
}

def _chunk_param_name(chunk):
    filtered = [(idx, tok) for idx, tok in chunk if tok.type not in _SKIP_TOKENS]
    if not filtered:
        return None, None, None
    first_idx, first = filtered[0]
    if first.string == "*":
        if len(filtered) == 1:
            return None, "kwonly_sep", None
        second_idx, second = filtered[1]
        if second.type == tokenize.NAME:
            return second.string, "vararg", second_idx
        return None, None, None
    if first.string == "**":
        if len(filtered) > 1 and filtered[1][1].type == tokenize.NAME:
            return filtered[1][1].string, "kwarg", filtered[1][0]
        return None, None, None
    if first.type == tokenize.NAME:
        return first.string, "arg", first_idx
    return None, None, None

def _process_param_tokens(param_tokens):
    chunks = []
    current = []
    depth_paren = depth_brack = depth_brace = 0
    lambda_params = 0
    for idx, tok in enumerate(param_tokens):
        if tok.string == "(":
            depth_paren += 1
        elif tok.string == ")":
            depth_paren -= 1
        elif tok.string == "[":
            depth_brack += 1
        elif tok.string == "]":
            depth_brack -= 1
        elif tok.string == "{":
            depth_brace += 1
        elif tok.string == "}":
            depth_brace -= 1
        if (
            tok.type == tokenize.NAME
            and tok.string == "lambda"
            and depth_paren == depth_brack == depth_brace == 0
        ):
            lambda_params += 1
        elif (
            tok.string == ":"
            and lambda_params > 0
            and depth_paren == depth_brack == depth_brace == 0
        ):
            lambda_params = max(lambda_params - 1, 0)
        if (
            tok.string == ","
            and depth_paren == depth_brack == depth_brace == 0
            and lambda_params == 0
        ):
            chunks.append(current)
            current = []
            continue
        current.append((idx, tok))
    chunks.append(current)

    param_info = []
    param_names = set()
    for chunk in chunks:
        name, kind, name_idx = _chunk_param_name(chunk)
        if name is not None:
            param_names.add(name)
        param_info.append((chunk, name, kind, name_idx))

    has_kwargs_kwarg = any(kind == "kwarg" and name == "kwargs" for _, name, kind, _ in param_info)
    has_other_kwargs = any(kind != "kwarg" and name == "kwargs" for _, name, kind, _ in param_info)
    if not (has_kwargs_kwarg and has_other_kwargs):
        return param_tokens, None

    replacement = "kwargs_"
    while replacement in param_names:
        replacement += "_"

    new_tokens = list(param_tokens)
    for _, name, kind, name_idx in param_info:
        if name == "kwargs" and kind != "kwarg" and name_idx is not None:
            new_tokens[name_idx] = new_tokens[name_idx]._replace(string=replacement)

    return new_tokens, replacement

def _rewrite_kwargs_param(source: str, func_name: str):
    # Superset of the `def <name>` token pair below: a miss (TRL trainer class names) skips tokenize.
    if re.search(r"def(?:\s|\\|#[^\n]*\n)*" + re.escape(func_name), source) is None:
        return source, None
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except Exception:
        return source, None

    out_tokens = []
    i = 0
    renamed_to = None
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == tokenize.NAME and tok.string == "def":
            j = i + 1
            while j < len(tokens) and tokens[j].type in _SKIP_TOKENS:
                j += 1
            if j < len(tokens) and tokens[j].type == tokenize.NAME and tokens[j].string == func_name:
                out_tokens.extend(tokens[i : j + 1])
                i = j + 1
                while i < len(tokens) and tokens[i].type in _SKIP_TOKENS:
                    out_tokens.append(tokens[i])
                    i += 1
                if i >= len(tokens) or tokens[i].string != "(":
                    if i < len(tokens):
                        out_tokens.append(tokens[i])
                        i += 1
                    continue
                out_tokens.append(tokens[i])
                i += 1

                param_tokens = []
                paren_depth = 1
                while i < len(tokens):
                    t = tokens[i]
                    if t.string == "(":
                        paren_depth += 1
                    elif t.string == ")":
                        paren_depth -= 1
                        if paren_depth == 0:
                            break
                    param_tokens.append(t)
                    i += 1

                new_param_tokens, replacement = _process_param_tokens(param_tokens)
                if replacement is not None:
                    renamed_to = replacement
                out_tokens.extend(new_param_tokens)
                if i < len(tokens):
                    out_tokens.append(tokens[i])
                    i += 1
                continue
        out_tokens.append(tok)
        i += 1

    # untokenize is lossy on some Pythons (whitespace, f-string braces before 3.12.10 / 3.13.2)
    if renamed_to is None:
        return source, None
    try:
        new_source = tokenize.untokenize(out_tokens)
    except Exception:
        return source, None
    return new_source, renamed_to

def _insert_kwargs_alias(source: str, func_name: str, replacement: str):
    alias_line = f"kwargs = {replacement}"
    lines = source.splitlines(True)
    if any(line.strip() == alias_line for line in lines):
        return source

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    target = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            target = node
            break
    if target is None or not target.body:
        return source

    first_stmt = target.body[0]
    if first_stmt.lineno == target.lineno:
        return source
    if (
        isinstance(first_stmt, ast.Expr)
        and isinstance(getattr(first_stmt, "value", None), ast.Constant)
        and isinstance(first_stmt.value.value, str)
    ):
        insert_at = getattr(first_stmt, "end_lineno", first_stmt.lineno)
    else:
        insert_at = max(first_stmt.lineno - 1, 0)

    line_index = max(first_stmt.lineno - 1, 0)
    indent_line = lines[line_index] if line_index < len(lines) else "    "
    indent = indent_line[:len(indent_line) - len(indent_line.lstrip())]
    alias_text = indent + alias_line + "\n"
    insert_at = min(max(insert_at, 0), len(lines))
    lines.insert(insert_at, alias_text)
    return "".join(lines)

# Grace period for a network filesystem to publish rank 0's cache file.
_COMPILED_CACHE_VISIBILITY_TIMEOUT = 5.0

def _generated_cache_source(write_new_source):
    """Rank 0's generated source and its digest for node-local cache writes."""
    return (
        write_new_source,
        hashlib.sha256(write_new_source.encode("utf-8")).hexdigest(),
    )
pass

def _retained_cache_source(function_location):
    """Rank 0's retained on-disk source, digest, and a non-raising error."""
    try:
        with open(function_location, "rb") as file:
            contents = file.read()
        return (
            contents.decode("utf-8"),
            hashlib.sha256(contents).hexdigest(),
            "",
        )
    except Exception as error:
        return None, None, f"{type(error).__name__}: {error}"
pass

def _bytecode_would_be_used(function_location, bytecode_location):
    """Whether CPython would accept this pyc for this source (PEP 552).

    Header is magic, flags, then either (mtime, size) or a 64-bit source hash.
    Flags bit 0 selects hash-based, bit 1 is check_source, and an unchecked
    hash pyc loads without ever consulting the source.
    """
    try:
        with open(bytecode_location, "rb") as file:
            header = file.read(16)
    except OSError:
        return False
    if len(header) < 16:
        return False
    flags = int.from_bytes(header[4:8], "little")
    if flags & 0b1:
        return not (flags & 0b10)
    try:
        source = os.stat(function_location)
    except OSError:
        return False
    mtime = int.from_bytes(header[8:12], "little")
    size = int.from_bytes(header[12:16], "little")
    return mtime == int(source.st_mtime) & 0xFFFFFFFF and size == source.st_size & 0xFFFFFFFF
pass

def _moe_utils_copy_is_importable(folder):
    """Whether it is safe to expose `folder` to a generated module's import.

    Imported lazily: moe_utils pulls in torch. Unimportable means untrusted.
    """
    if not folder:
        return False
    # Import resolves by name, so a planted moe_utils/ package or .so in the folder wins.
    try:
        _reject_shadowing_import_candidates(folder, "moe_utils")
    except Exception:
        return False
    try:
        # Absolute import: transformers joins the raw dotted capture onto the directory, breaking
        # custom_object_save on remote-code saves (tests/test_relative_imports_resolve.py).
        from unsloth_zoo.temporary_patches.moe_utils import cached_copy_is_importable
    except Exception:
        return False
    try:
        return bool(cached_copy_is_importable(folder))
    except Exception:
        return False


def _drop_untrusted_cache_from_sys_path(folders):
    """Remove every sys.path entry that resolves to one of `folders`.

    By entry, not by string. The cwd is never dropped however it is spelled,
    since UNSLOTH_COMPILE_LOCATION="." would delete the user's own import path;
    the caller's name block, not this filter, is what stops a planted helper.
    """
    targets = set()
    for folder in folders:
        try:
            targets.add(os.path.realpath(folder))
        except Exception:
            continue
    try:
        targets.discard(os.path.realpath(os.getcwd()))
    except Exception:
        pass
    if not targets:
        return
    kept = []
    for entry in sys.path:
        try:
            resolved = os.path.realpath(entry) if isinstance(entry, str) else None
        except Exception:
            resolved = None
        if resolved is None or resolved not in targets:
            kept.append(entry)
    sys.path[:] = kept


_MOE_UTILS_BLOCK_LOCK = threading.Lock()
_MOE_UTILS_BLOCK = {"depth": 0, "previous": None, "was_present": False}

# Sentinel distinct from None, which is itself a meaningful binding: None in sys.modules is what blocks the name.
_NO_MOE_UTILS_BINDING = object()


def _installed_moe_utils():
    """This package's own moe_utils module object, or None if it will not import."""
    try:
        from unsloth_zoo.temporary_patches import moe_utils
    except Exception:
        return None
    return moe_utils


def _verified_moe_utils_binding(folders):
    """What `moe_utils` should resolve to while a generated module executes.

    Checking the copy and then resolving the NAME off disk is a check-then-use a
    shared-cache writer wins. A copy that passes is byte-identical to ours, so
    binding the imported module gives the same definitions with no file opened.
    _NO_MOE_UTILS_BINDING means no copy at all: left alone, since binding would
    hand the generated module names it does not get today.
    """
    for folder in folders:
        if not folder:
            continue
        try:
            if not os.path.isfile(os.path.join(folder, "moe_utils.py")):
                continue
        except Exception:
            continue
        # Bind ours if it imports, else block the name: the file must not be resolved again.
        return _installed_moe_utils()
    return _NO_MOE_UTILS_BINDING


@contextlib.contextmanager
def _untrusted_cache_kept_out_of_imports(*folders):
    """Decide what `moe_utils` resolves to while a generated module executes.

    Untrusted: block the name with None. Trusted: bind the verified module.
    sys.path alone is not enough, because every generated module's prologue
    re-inserts UNSLOTH_COMPILE_LOCATION above its own `from moe_utils import
    ...`; blocking the NAME closes that window. Both folders are passed because
    a recovery makes them differ while the prologue names the persistent one.
    """
    untrusted = [
        folder for folder in dict.fromkeys(folders)
        if folder and not _moe_utils_copy_is_importable(folder)
    ]
    if untrusted:
        binding = None
        _drop_untrusted_cache_from_sys_path(untrusted)
    else:
        binding = _verified_moe_utils_binding(folders)
        if binding is _NO_MOE_UTILS_BINDING:
            yield
            return
    # Only the outermost guard touches sys.modules (inner ones would save outer entry); mutations
    # sit in the try, depth bumped before the name so an interrupt restores what was recorded.
    entered = False
    try:
        with _MOE_UTILS_BLOCK_LOCK:
            if _MOE_UTILS_BLOCK["depth"] == 0:
                _MOE_UTILS_BLOCK["was_present"] = "moe_utils" in sys.modules
                _MOE_UTILS_BLOCK["previous"] = sys.modules.get("moe_utils")
            _MOE_UTILS_BLOCK["depth"] += 1
            entered = True
            if _MOE_UTILS_BLOCK["depth"] == 1:
                sys.modules["moe_utils"] = binding
        yield
    finally:
        if entered:
            with _MOE_UTILS_BLOCK_LOCK:
                _MOE_UTILS_BLOCK["depth"] -= 1
                if _MOE_UTILS_BLOCK["depth"] == 0:
                    if _MOE_UTILS_BLOCK["was_present"]:
                        sys.modules["moe_utils"] = _MOE_UTILS_BLOCK["previous"]
                    else:
                        sys.modules.pop("moe_utils", None)
                    _MOE_UTILS_BLOCK["previous"] = None
                    _MOE_UTILS_BLOCK["was_present"] = False
        _drop_untrusted_cache_from_sys_path(untrusted)


def _reject_shadowing_import_candidates(compile_folder, name):
    """Refuse a cache entry that would win the import over the verified file.

    The digest covers `<name>.py`, but the import resolves by NAME, and a package
    directory, an extension module and a legacy sourceless `<name>.pyc` all beat
    it -- the last only when no source is there, which is the case this used to
    call nothing to reject. Suffix lists come from importlib.machinery.
    """
    # Reject a cache path that exists but is not a directory: zipimport claims any ZIP on sys.path, so a zip named
    # unsloth_compiled_cache would still serve moe_utils; see cached_copy_is_importable.
    if os.path.exists(compile_folder) and not os.path.isdir(compile_folder):
        raise RuntimeError(
            f"Unsloth: Refusing to import {name} because {compile_folder} exists "
            f"and is not a directory, so what the import system resolves there is "
            f"not what was verified here."
        )
    candidate = os.path.join(compile_folder, name)
    if os.path.isdir(candidate):
        raise RuntimeError(
            f"Unsloth: Refusing to import {name} because {candidate} would be "
            f"imported instead of the verified source beside it."
        )
    shadowing = [
        (suffix, "an extension module")
        for suffix in importlib.machinery.EXTENSION_SUFFIXES
    ] + [
        (suffix, "sourceless bytecode")
        for suffix in importlib.machinery.BYTECODE_SUFFIXES
    ] + [
        # Every source suffix except .py, which the digest covers; Windows registers .pyw, which loses to <name>.py but
        # decides the import when that is absent, a case cached_copy_is_importable() does not reject; read from the
        # interpreter, so empty on POSIX.
        (suffix, "a source module")
        for suffix in importlib.machinery.SOURCE_SUFFIXES if suffix != ".py"
    ]
    for suffix, kind in shadowing:
        shadow = os.path.join(compile_folder, name + suffix)
        if os.path.isfile(shadow):
            raise RuntimeError(
                f"Unsloth: Refusing to import {name} because {shadow} is "
                f"{kind} and would be loaded instead of the verified "
                f"source beside it."
            )


def _remove_compiled_cache_bytecode(function_location):
    """Remove this rank's pyc before importing verified source.

    Before EVERY import, not only after a rewrite: the digest covers the .py and
    CPython runs an unchecked-hash pyc without consulting it. A surviving pyc is
    fatal whatever its mode claims, since whoever writes it writes its header.
    """
    try:
        bytecode_location = importlib.util.cache_from_source(function_location)
    except NotImplementedError:
        return
    if _bytecode_directory_is_redirected(bytecode_location):
        raise RuntimeError(
            f"Unsloth: Refusing to remove bytecode for {function_location}: "
            f"{os.path.dirname(bytecode_location)} is a symlink, so the unlink "
            f"would land outside the compiled cache."
        )
    try:
        os.remove(bytecode_location)
    except FileNotFoundError:
        pass
    except OSError as error:
        if os.path.isfile(bytecode_location):
            raise RuntimeError(
                f"Unsloth: Cannot remove bytecode for {function_location}: "
                f"{error}. Refusing to import the source while bytecode we did "
                f"not write survives beside it."
            ) from error
pass

def _bytecode_directory_is_redirected(bytecode_location):
    """Whether unlinking this pyc would delete something outside the cache.

    This removal is the one step that DESTROYS rather than refuses, and
    `__pycache__` can be a symlink. sys.pycache_prefix is exempt: that
    redirection is the user's own, and refusing means permanent recovery.
    """
    if getattr(sys, "pycache_prefix", None):
        return False
    try:
        return os.path.islink(os.path.dirname(bytecode_location))
    except OSError:
        return True
pass

def _replace_compiled_cache_file(function_location, new_write_bytes):
    """Land the generated bytes by replacing the path, not by writing into it.

    os.replace needs the directory, not the file, so it lands over a read-only
    cache file, atomically. Windows is weaker: MoveFileEx honours the ACL, the
    read-only attribute and open handles, so it can fail and the caller recovers
    into temp. 0644 not 0600, since owner-only locks a group-shared cache out.
    """
    directory = os.path.dirname(function_location) or "."
    descriptor, temporary_location = tempfile.mkstemp(
        prefix = f".{os.path.basename(function_location)}.", suffix = ".tmp",
        dir = directory,
    )
    try:
        # Write via the mkstemp descriptor; reopening could misplace the write and mode.
        with os.fdopen(descriptor, "wb") as file:
            descriptor = None
            file.write(new_write_bytes)
            file.flush()
            os.fsync(file.fileno())
            _set_mode_by_descriptor(file.fileno(), temporary_location, 0o644)
        os.replace(temporary_location, function_location)
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        try:
            os.remove(temporary_location)
        except OSError:
            pass
        raise
pass

def _set_mode_by_descriptor(descriptor, location, mode):
    """fchmod when there is one, else chmod by name (Windows has no os.fchmod)."""
    if hasattr(os, "fchmod"):
        os.fchmod(descriptor, mode)
    else:
        os.chmod(location, mode)
pass

def _write_bytes_durably(location, new_write_bytes):
    """Write and fsync, refusing to follow a link out of the compiled cache.

    The cache path and the generated module names are both predictable, so a
    co-located user can plant a symlink at one. O_NOFOLLOW turns that into an
    OSError, which sends the caller to _replace_compiled_cache_file, and that lands
    on the name rather than through it; the in-place path is given up only when it is
    unsafe. The fstat is needed too, since O_NOFOLLOW says nothing about a FIFO or a
    device node. Where the constant does not exist (Windows) there is no atomic
    no-follow open and an lstat first is only a time of check, so the in-place path
    is not attempted at all.
    """
    no_follow = getattr(os, "O_NOFOLLOW", 0)
    if not no_follow:
        raise OSError(f"Unsloth: no O_NOFOLLOW on this platform: replacing `{location}` instead of writing in place.")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    flags |= no_follow
    flags |= getattr(os, "O_BINARY", 0)
    # A FIFO planted here would otherwise block forever waiting for a reader.
    flags |= getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(location, flags, 0o644)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(f"Unsloth: refusing to write `{location}`: not a regular file.")
        with os.fdopen(descriptor, "wb") as file:
            descriptor = None
            file.write(new_write_bytes)
            file.flush()
            os.fsync(file.fileno())
    finally:
        if descriptor is not None:
            os.close(descriptor)
pass

def _write_compiled_cache_file(function_location, new_write_bytes):
    """Write the generated bytes, in place when the file allows it."""
    try:
        _write_bytes_durably(function_location, new_write_bytes)
    except OSError:
        _replace_compiled_cache_file(function_location, new_write_bytes)
pass

def _compiled_cache_file_is_foreign(function_location, new_write_bytes):
    """Whether the cache file holds bytes other than the ones we just generated.

    Not a claim about who wrote them; our own older output is equally unsafe to
    keep. Absent is not foreign, unreadable is.
    """
    try:
        with open(function_location, "rb") as file:
            return file.read() != new_write_bytes
    except FileNotFoundError:
        return False
    except OSError:
        return True
pass

def _verified_cache_source(function_location, expected_digest):
    """The bytes that passed the digest, read once, for the caller to EXECUTE.

    Returning them is the point: verifying one open and letting the import
    machinery reopen the path leaves a window the cooperative lock does not bind.
    """
    with open(function_location, "rb") as file:
        source = file.read()
    if expected_digest is None:
        return source
    actual_digest = hashlib.sha256(source).hexdigest()
    if actual_digest != expected_digest:
        raise RuntimeError(
            f"Unsloth: Compiled cache file {function_location} changed after "
            f"verification ({expected_digest[:12]} -> {actual_digest[:12]})."
        )
    return source


_GENERATED_MODULE_COPIES = {}


def _exec_verified_source(source, file_location, module_name):
    """Build and run a module from `source`, never reopening `file_location`.

    The path still reaches compile() and the spec, so tracebacks and
    inspect.getsource read normally. Absolute, since co_filename resolves against
    the cwd at READ time and a relative one breaks once the process chdirs.
    """
    try:
        file_location = os.path.abspath(file_location)
    except Exception:
        pass
    spec = importlib.util.spec_from_file_location(module_name, file_location)
    new_module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = new_module
    try:
        exec(compile(source, file_location, "exec"), new_module.__dict__)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    # Dynamo keeps the first module seen per __name__, so rebuilt copies get unique names; __module__ stays plain for pickling.
    copies = _GENERATED_MODULE_COPIES.setdefault(module_name, [])
    copies.append(new_module)
    if len(copies) > 1:
        for number, copy in enumerate(copies, 1):
            copy.__name__ = f"{module_name}__r{number}"
            sys.modules[copy.__name__] = copy
    return new_module
pass

def _compiled_cache_decision(function_location, write_new_source, overwrite, keep_retained = True):
    """Rank 0's write decision, plus a digest of the bytes it will import.

    Not only cross-rank agreement: a single process re-reads the cache against
    this digest under the import lock too. keep_retained=False (no
    UNSLOTH_COMPILE_OVERWRITE=0) approves only our own bytes: a file swapped in
    after the caller's equality check is rewritten, never digested and run.
    """
    should_write = overwrite or not os.path.isfile(function_location)
    generated_digest = hashlib.sha256(write_new_source.encode("utf-8")).hexdigest()
    if should_write:
        return True, generated_digest
    # Digest the file on disk, not write_new_source: UNSLOTH_COMPILE_OVERWRITE=0 keeps an older cache file on purpose.
    try:
        with open(function_location, "rb") as f:
            retained_digest = hashlib.sha256(f.read()).hexdigest()
        if not keep_retained and retained_digest != generated_digest:
            return True, generated_digest
        return False, retained_digest
    except Exception:
        # Unknown retained bytes cannot establish cross-rank agreement.
        return True, hashlib.sha256(write_new_source.encode("utf-8")).hexdigest()
pass

def _verify_compiled_cache_file(
    function_location, expected_digest, visibility_timeout=None,
):
    """Fail loudly if this rank would import different bytes than rank 0.

    Retries first, since a network filesystem can publish the file just after
    the barrier.
    """
    rank = current_rank()
    if visibility_timeout is None:
        visibility_timeout = _COMPILED_CACHE_VISIBILITY_TIMEOUT
    deadline = time.monotonic() + visibility_timeout
    delay = 0.05
    local_digest = None
    while True:
        try:
            with open(function_location, "rb") as f:
                contents = f.read()
            if expected_digest is None:
                # Rank 0 could not digest its own copy, so existence is all we can check.
                return
            local_digest = hashlib.sha256(contents).hexdigest()
            if local_digest == expected_digest:
                return
        except OSError:
            local_digest = None
        if time.monotonic() >= deadline:
            break
        time.sleep(delay)
        delay = min(delay * 2, 0.5)

    if local_digest is None:
        raise FileNotFoundError(
            f"Unsloth: Compiled cache file {function_location} exists on rank 0 "
            f"but is not readable on rank {rank} after "
            f"{visibility_timeout:.0f}s. Ensure the compiled cache "
            "is on a shared filesystem with consistent metadata."
        )
    raise RuntimeError(
        f"Unsloth: Compiled cache file {function_location} differs between rank 0 "
        f"({expected_digest[:12]}) and rank {rank} ({local_digest[:12]}), so the "
        "ranks would import different implementations. Ensure the compiled cache "
        "is on a shared filesystem, or delete it so it is regenerated."
    )
pass

def _agreed_error(local_error, operation):
    """The error every rank must act on, or None when no rank failed.

    Returned rather than raised so a caller can still take a collective fallback
    with the whole group in step.
    """
    if not distributed_any(local_error is not None):
        return None
    return local_error or RuntimeError(f"Unsloth: {operation} failed on another rank.")
pass

def _cache_verification_error(
    function_location, expected_digest, visibility_timeout=None,
):
    """The agreed verification error for this cache file, or None."""
    if not torch_distributed_is_initialized():
        return None
    local_error = None
    try:
        _verify_compiled_cache_file(
            function_location, expected_digest, visibility_timeout,
        )
    except Exception as error:
        local_error = error
    return _agreed_error(local_error, "Compiled cache verification")
pass

def _verify_compiled_cache_file_collectively(
    function_location, expected_digest, visibility_timeout=None,
):
    """Verify on every rank, and fail on every rank if any rank disagrees."""
    error = _cache_verification_error(
        function_location, expected_digest, visibility_timeout,
    )
    if error is not None:
        raise error
pass

_HUB_KERNEL_WRAPPER_RE = re.compile(r"^[ \t]*@use_kernel_func_from_hub_with_fallback\b", flags = re.MULTILINE)


def is_hub_kernel_wrapper(source):
    # Emit bare: on torch 2.11 is_exporting() is True inside a compile trace, so the wrapper runs its torch reference (a None stub for Nemotron-H mamba2).
    return bool(_HUB_KERNEL_WRAPPER_RE.search(source or ""))
pass


_RELATIVE_IMPORT = re.compile(r"^(\s*)from (\.+)([A-Za-z_][\w.]*)? import ", flags = re.MULTILINE)
_TOP_LEVEL_DEF = re.compile(r"^def (\w+)\(", flags = re.MULTILINE)


def _items_to_import(functions, new_source, name):
    """Names in `functions` used by `new_source`, minus `name` and its own top level defs."""
    defined = None
    items = []
    for x in functions:
        if x not in new_source or x == name:
            continue
        # Only ASCII identifiers are exactly what `\w+` captures.
        if x.isascii() and x.isidentifier():
            if defined is None:
                defined = set(_TOP_LEVEL_DEF.findall(new_source))
            if x in defined:
                continue
        elif re.search(r"^def " + re.escape(x) + r"\(", new_source, flags = re.MULTILINE):
            continue
        items.append(x)
    return items


def _absolute_relative_imports(source, model_location):
    """The generated module lives outside the transformers package, so a function-local
    `from ..auto.modeling_auto import AutoModel` (MusicgenForConditionalGeneration.__init__)
    must name its package: "attempted relative import with no known parent package" otherwise."""
    if not isinstance(model_location, str) or "." not in model_location or "from ." not in source:
        return source
    package = model_location.rsplit(".", 1)[0]

    def absolute(match):
        try:
            name = importlib.util.resolve_name(match.group(2) + (match.group(3) or ""), package)
        except (ImportError, ValueError):
            return match.group(0)
        return f"{match.group(1)}from {name} import "
    return _RELATIVE_IMPORT.sub(absolute, source)
pass


_COMPILE_VERSIONS_SCOPE = contextvars.ContextVar(
    "_unsloth_compile_versions_scope", default=None
)


def _resolve_compile_versions():
    versions = []
    for package in ("unsloth_zoo", "unsloth", "transformers", "trl"):
        try:
            versions.append(importlib_version(package))
        except:
            versions.append("0")
    return tuple(versions)


def _get_compile_versions():
    versions = _COMPILE_VERSIONS_SCOPE.get()
    if versions is None:
        versions = _resolve_compile_versions()
    return versions


def _compile_versions_scope(function):
    # Per call, not per process: a package upgraded between two compile calls must reach the header.
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if _COMPILE_VERSIONS_SCOPE.get() is not None:
            return function(*args, **kwargs)
        token = _COMPILE_VERSIONS_SCOPE.set(_resolve_compile_versions())
        try:
            return function(*args, **kwargs)
        finally:
            _COMPILE_VERSIONS_SCOPE.reset(token)

    return wrapper


def create_new_function(
    name,
    new_source,
    model_location,
    functions,
    prepend="",
    append="",
    overwrite=True,
    add_torch_compile=False,
):
    # All Unsloth Zoo code licensed under LGPLv3
    # `name` becomes both a module name and, via os.path.join(compile_folder, ...), a
    # file path. Callers build it from `model_type` and from class names scraped out of
    # the modeling file, so pin it to a Python identifier here: a separator or `..`
    # would write outside the compiled cache.
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(name)):
        raise ValueError(f"Unsloth: Invalid generated module name {name!r}.")

    old_new_source = new_source
    do_logging = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"

    # Fix all softmax low precisions to float32
    new_source = higher_precision_softmax(new_source)

    # Skip dedent on empty source to avoid IndexError.
    if new_source and new_source[0] == " ":
        spaces = new_source.find("def")
        new_source = new_source.split("\n")
        new_source = "\n".join(x[spaces:] for x in new_source)
    pass

    if add_torch_compile:
        new_source = (
            "@torch_compile_with_fallback(fullgraph = True, dynamic = True, options = torch_compile_options)\n"
            f"{new_source}"
        )
    pass

    # Fix invalid signatures like: def fn(..., kwargs, **kwargs): -> rename param + alias
    if "**kwargs" in new_source:
        new_source, kwargs_alias = _rewrite_kwargs_param(new_source, name)
        if kwargs_alias is not None:
            new_source = _insert_kwargs_alias(new_source, name, kwargs_alias)
    pass

    # Import items to make the function executable; a same-named method is not a local def
    items = _items_to_import(functions, new_source, name)
    # Patch for SiglipEncoder and others
    if "SiglipEncoder" in new_source:
        items += ["SiglipEncoder"]
    # Pull back base classes referenced in the emitted source whose
    # name was filtered out of `items`. Without this the cache imports
    # a class whose base is undefined.
    try:
        _modeling_file = eval(model_location)
        _modeling_dir = set(dir(_modeling_file))
    except Exception:
        _modeling_dir = set()
    if _modeling_dir:
        for base in re.findall(r"^class\s+\w+\(([^)]*)\)\s*:", new_source, flags=re.MULTILINE):
            for b in base.split(","):
                b = b.strip().split(".")[0]
                if (
                    b
                    and b in _modeling_dir
                    and b not in items
                    and b != name
                    and f"class {b}(" not in new_source
                    and f"class {b}:" not in new_source
                    and f"def {b}(" not in new_source
                ):
                    items.append(b)
    # Pull in any create_*_mask functions referenced in the source
    mask_functions = get_mask_functions()
    for mask_function in mask_functions:
        if mask_function in new_source:
            items += [mask_function]
    pass
    imports = "from torch import Tensor\n"
    imports += "import torch\n"
    imports += "import torch.nn as nn\n"
    imports += "from torch.nn import functional as F\n"
    if "torch_compile_with_fallback" in new_source:
        # Emitted in place of a bare `torch.compile(fullgraph = True)`, so the
        # name must resolve in the generated module.
        imports += "from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback\n"
    if "torch_compiler_disable_unless_decode" in new_source:
        imports += "from unsloth_zoo.temporary_patches.utils import torch_compiler_disable_unless_decode\n"
    if "inkling2_residual_eager_unless_decode" in new_source:
        imports += "from unsloth_zoo.temporary_patches.inkling2 import inkling2_residual_eager_unless_decode\n"
    # mHC helpers come from the zoo: they are set on the modeling module only at runtime.
    for helper in _MHC_INJECTED_HELPERS:
        if re.search(rf"\b{helper}\b", new_source):
            imports += f"from unsloth_zoo.temporary_patches.mhc_sinkhorn import {helper}\n"
    items = [item for item in items if item not in _MHC_INJECTED_HELPERS]
    if "torch_compile" in new_source:
        imports += "from unsloth_zoo.temporary_patches.common import torch_compile\n"
    if "_maybe_compile" in new_source:
        # Decorators travel with the copied source, so the name must resolve here.
        imports += "from unsloth_zoo.temporary_patches.common import _maybe_compile\n"
    if "KWARGS_TYPE" in new_source:
        imports += "from unsloth_zoo.temporary_patches.utils import KWARGS_TYPE\n"
    if "functools." in new_source:
        # patch_gradient_checkpointing() emits `functools.partial(layer.__call__,
        # ...)` for keywords the layer only accepts through **kwargs, and copied
        # upstream source can reference functools too. Neither the license header
        # nor the model module's own imports are guaranteed to provide it.
        imports += "import functools\n"
    if "transformers." in new_source:
        # The signature fix-up spells annotations fully qualified (`transformers.cache_utils.Cache`).
        imports += "import transformers\n"
    if (
        "forward_moe_backend" in new_source
        or "select_moe_backend" in new_source
        or "forward_native_grouped_mm" in new_source
        or "forward_triton_grouped_gemm" in new_source
        or "forward_native_moe_loop" in new_source
    ):
        imports += (
            "try:\n"
            "    from moe_utils import (\n"
            "        forward_moe_backend,\n"
            "        forward_moe_backend_rows,\n"
            "        select_moe_backend,\n"
            "        forward_native_grouped_mm,\n"
            "        forward_triton_grouped_gemm,\n"
            "        forward_native_moe_loop,\n"
            "        _gate_up_is_interleaved,\n"
            "    )\n"
            "except Exception:\n"
            "    pass\n"
        )
    if "forward_sonic_moe" in new_source:
        # The patched Qwen3-VL-MoE expert forward on the sonic_moe backend.
        imports += (
            "try:\n"
            "    from unsloth_zoo.temporary_patches.moe_utils_sonic import forward_sonic_moe\n"
            "except Exception:\n"
            "    pass\n"
        )
    if "_bnb4bit_experts_forward_or_none" in new_source:
        # The patched Qwen3-VL-MoE expert forwards call it first, before any weight check.
        imports += "from unsloth_zoo.temporary_patches.qwen3_vl_moe import _bnb4bit_experts_forward_or_none\n"
    if "_fused_route_or_none" in new_source:
        # The zoo gpt-oss / Qwen3-MoE / Qwen3-VL-MoE / grouped ModuleList routers call it on
        # every forward (it returns None unless UNSLOTH_MOE_FUSED_ROUTER=1), and their source
        # is copied here without the patch module's globals. Same fallback as those modules.
        imports += (
            "try:\n"
            "    from unsloth_zoo.temporary_patches.moe_router_triton import fused_route_or_none as _fused_route_or_none\n"
            "except Exception:\n"
            "    def _fused_route_or_none(*args, **kwargs):\n"
            "        return None\n"
        )
    imports += (
        "from typing import Any, List, Optional, Tuple, Union, Dict, Set, Callable\n"
    )
    if len(items) != 0:
        # Validate items are actually importable to handle TRL internal API removals
        _valid_items = []
        try:
            _mod = __import__(model_location, fromlist=items)
            for _item in items:
                if hasattr(_mod, _item):
                    _valid_items.append(_item)
        except Exception:
            _valid_items = items  # Fall back to all items if module load fails
        if _valid_items:
            imports += f"from {model_location} import (" + ", ".join(_valid_items) + ")"
    new_source = imports + "\n\n" + _absolute_relative_imports(new_source, model_location)
    # Check logger and remove use_cache
    if "logger" in items:
        new_source = new_source + "\n" + disble_use_cache_logging + "\n"
    new_source = prepend + new_source + append

    # Check versioning
    (
        unsloth_zoo_version,
        unsloth_version,
        transformers_version,
        trl_version,
    ) = _get_compile_versions()

    versioning = (
        '"""\n' + f"{unsloth_zoo_version}\n"
        f"{unsloth_version}\n"
        f"{transformers_version}\n"
        f"{trl_version}\n__UNSLOTH_VERSIONING__\n" + '"""\n'
    )

    if _full_license_header not in new_source:
        write_new_source = versioning + _full_license_header + new_source
    else:
        write_new_source = versioning + new_source

    # Write function
    global UNSLOTH_COMPILE_USE_TEMP
    file_source = None
    cache_read_failed = False
    compile_folder, UNSLOTH_COMPILE_USE_TEMP = get_compile_folder(use_tempfile=False)
    function_location = os.path.join(compile_folder, f"{name}.py")

    # Check if file was already created!
    if not overwrite and os.path.isfile(function_location):
        # Check if exactly equivalent
        try:
            with open(function_location, "r", encoding="utf-8") as f:
                file_source = f.read()
        except (OSError, UnicodeError):
            # Do not let a rank-local cache read fail before peers reach the
            # first collective. Rank 0's broadcast decision remains authoritative.
            file_source = None
            cache_read_failed = True
            overwrite = True

        if file_source is not None and file_source != write_new_source:
            overwrite = True
        elif file_source is not None and not overwrite:
            if "__UNSLOTH_VERSIONING__" not in file_source:
                overwrite = True
            else:
                versions = file_source[: file_source.find("__UNSLOTH_VERSIONING__")]
                if versioning[: versioning.find("__UNSLOTH_VERSIONING__")] != versions:
                    overwrite = True
    pass
    if os.environ.get("UNSLOTH_COMPILE_OVERWRITE", "1") == "0":
        # Even with OVERWRITE disabled, force recompile on a library version
        # mismatch. TRL counts as much as transformers here: the generated RL
        # trainers mirror the installed TRL config signature and import symbols
        # straight out of trl.trainer.<x>_trainer, so a cache built against a
        # different TRL either fails to import (and Unsloth silently falls back
        # to TRL's own untouched trainer) or forwards arguments that TRL has
        # since retired. Checking transformers alone let a TRL 0.25 cache be
        # reused on TRL 1.9 and reinstated the very TypeError it was fixed for.
        if (
            not cache_read_failed
            and file_source is None
            and os.path.isfile(function_location)
        ):
            # Callers that leave overwrite at its default never took the read
            # above, so without this the comparison below is dead code for them
            # and the hatch pins whatever is on disk no matter which library
            # moved. A read failure forces regeneration because unreadable bytes
            # cannot safely satisfy the overwrite opt-out.
            try:
                with open(function_location, "r", encoding="utf-8") as f:
                    file_source = f.read()
            except Exception:
                file_source = None
                cache_read_failed = True
        if cache_read_failed:
            overwrite = True
        elif file_source is not None and "__UNSLOTH_VERSIONING__" in file_source:
            cached_versions = file_source[:file_source.find("__UNSLOTH_VERSIONING__")]
            cached_lines = [l.strip() for l in cached_versions.strip().strip('"').split("\n") if l.strip()]
            # Format: [unsloth_zoo_version, unsloth_version, transformers_version, trl_version]
            cached_tf_version = cached_lines[2] if len(cached_lines) > 2 else "0"
            cached_trl_version = cached_lines[3] if len(cached_lines) > 3 else "0"
            # Only a cache generated from TRL can go stale when TRL moves. The
            # combined model modules and the peft/torch forward patches come
            # from transformers, peft and torch source and never import trl, so
            # regenerating them on a TRL bump would only destroy the hand edit
            # this escape hatch exists to protect. Deliberately over-inclusive,
            # because a false positive costs one extra rewrite while a false
            # negative silently keeps a broken trainer: model_location covers
            # the normal path, including trl.experimental once TRL relocates a
            # trainer, and the cached body is the backstop for a model_location
            # that ever resolves outside trl, since every generated trainer
            # carries both a `from trl` import and `_tag_names = ["trl", ...]`.
            trl_dependent = (
                str(model_location).split(".", 1)[0] == "trl"
                or re.search(r"\btrl\b", file_source) is not None
            )
            changed = []
            if cached_tf_version != transformers_version:
                changed.append(f"transformers {cached_tf_version} -> {transformers_version}")
            if trl_dependent and cached_trl_version != trl_version:
                changed.append(f"trl {cached_trl_version} -> {trl_version}")
            if changed:
                logger.warning_once(
                    f"Unsloth: UNSLOTH_COMPILE_OVERWRITE=0 is set, but "
                    f"{' and '.join(changed)}. Forcing recompile of {name}."
                )
                # Don't set overwrite = False; keep overwrite = True from version mismatch detection
            else:
                overwrite = False
        else:
            overwrite = False

    # Check location
    def write_file(function_location, write_new_source):
        lock = get_lock(function_location)
        new_write_bytes = write_new_source.encode("utf-8")
        try:
            with lock:
                # existence check
                try:
                    st = os.stat(function_location)
                except Exception as e:
                    st = None

                need_write = False
                if st is None or st.st_size != len(new_write_bytes):
                    need_write = True
                else:
                    with open(function_location, "rb") as f:
                        need_write = f.read() != new_write_bytes

                if need_write:
                    _write_compiled_cache_file(function_location, new_write_bytes)
            # Did the bytes change. overwrite=True means "you may rewrite", not
            # "the content differs". This no longer decides whether the pyc is
            # dropped -- that is unconditional now, because a planted pyc does
            # not need our bytes to have changed -- so it is reported for the
            # rank agreement and for callers, not as a staleness verdict.
            return need_write
        except Exception as e:
            # consider adding logging to main_process only
            # counterpoint: we may want to see errors on all processes
            if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
                logger.error(
                    f"Unsloth: Failed to write file {function_location} because {str(e)}"
                )
            # Assume a partial write changed it: over-invalidating costs a
            # recompile, under-invalidating runs stale bytecode. That covers
            # bytes WE generated; anything else is failed rather than imported.
            # Advisory, since the lock is gone by now.
            if _compiled_cache_file_is_foreign(function_location, new_write_bytes):
                raise
            return True

    pass

    def write_file_outcome(function_location, write_new_source):
        """write_file(), reporting failure rather than raising.

        Only rank 0 runs this, and a raise would abandon the broadcast the other
        ranks are waiting in. write_file() guards its writes; get_lock() does not.
        """
        try:
            changed = write_file(function_location, write_new_source)
            return True, "", bool(changed)
        except Exception as error:
            return False, f"{type(error).__name__}: {error}", True

    pass

    def write_node_local_file(function_location, write_new_source):
        """Write this rank's own copy, then agree the outcome.

        Returns (agreed error or None, whether any rank changed its bytes).
        The temp cache is per node, so routing it through distributed_function()
        would write it on rank 0 alone and leave other nodes without the file.
        write_file() locks and compares first, so co-located ranks stay idempotent.
        """
        ok, write_error, changed = write_file_outcome(
            function_location, write_new_source,
        )
        agreed = _agreed_error(
            None if ok else RuntimeError(write_error),
            f"Compiled cache write for {name}",
        )
        # Ranks sharing a node share this file, so only the lock winner sees
        # changed=True. Left rank-local, a False rank could import first and
        # execute a pyc the writer has not dropped yet, so agree it: if any
        # rank rewrote, every rank invalidates.
        return agreed, distributed_any(changed)

    pass

    def rank0_generated_source():
        return distributed_function(
            2, _generated_cache_source, write_new_source,
        )

    pass

    def rank0_retained_source():
        cache_source, cache_digest, read_error = distributed_function(
            3, _retained_cache_source, function_location,
        )
        if read_error:
            # Rank 0 cannot preserve bytes it cannot read. Regenerate from rank
            # 0's source, matching the fallback behavior before cache verification.
            return rank0_generated_source()
        return cache_source, cache_digest

    pass

    # A rank arriving after rank 0 has written the file would skip this collective
    # and desynchronise the group, so rank 0 decides and broadcasts.
    should_write_cache_file, cache_file_digest = distributed_function(
        2, _compiled_cache_decision, function_location, write_new_source, overwrite,
        os.environ.get("UNSLOTH_COMPILE_OVERWRITE", "1") == "0",
    )
    # Tracks the WRITE, not the decision; the pyc drop is unconditional now, so
    # this is carried for the rank agreement only. Cost of that, measured: no pyc
    # is ever written or reused, so `import unsloth` spends 996 ms here against
    # 860 ms, +136 ms per start (n=12 a side, disjoint IQRs). The new checks are
    # ~185 us of it; the rest is the lost bytecode cache.
    rewrote_cache_file = False
    if should_write_cache_file:
        if UNSLOTH_COMPILE_USE_TEMP:
            # The cache is already the per-node temp directory.
            cache_source, cache_file_digest = rank0_generated_source()
            write_failure, rewrote_cache_file = write_node_local_file(
                function_location, cache_source,
            )
        else:
            wrote, write_error, rewrote_cache_file = distributed_function(
                3, write_file_outcome, function_location, write_new_source,
            )
            write_failure = RuntimeError(write_error) if not wrote else None
        pass
        # write_file() reports success even when it silently wrote nothing, so
        # read the bytes back rather than trusting the outcome.
        if write_failure is None:
            write_failure = _cache_verification_error(
                function_location,
                cache_file_digest,
                0 if UNSLOTH_COMPILE_USE_TEMP else None,
            )
        if write_failure is not None:
            if UNSLOTH_COMPILE_USE_TEMP:
                raise write_failure
            # Failed so instead use a temporary directory
            compile_folder, UNSLOTH_COMPILE_USE_TEMP = get_compile_folder(
                use_tempfile=True
            )
            function_location = os.path.join(compile_folder, f"{name}.py")
            cache_source, cache_file_digest = rank0_generated_source()
            temp_failure, rewrote_cache_file = write_node_local_file(
                function_location, cache_source,
            )
            if temp_failure is not None:
                raise temp_failure
            _verify_compiled_cache_file_collectively(
                function_location, cache_file_digest, 0,
            )
        pass
    else:
        # Rank 0 kept an existing file. Persistent-cache disagreement is a
        # configuration error, but node-local temp caches can legitimately be
        # warm on one node and cold or stale on another. Repair every local copy
        # from rank 0's retained bytes so overwrite opt-out remains intact.
        verification_error = _cache_verification_error(
            function_location,
            cache_file_digest,
            0 if UNSLOTH_COMPILE_USE_TEMP else None,
        )
        if verification_error is not None:
            cache_source, retained_digest = rank0_retained_source()
            if not UNSLOTH_COMPILE_USE_TEMP:
                compile_folder, UNSLOTH_COMPILE_USE_TEMP = get_compile_folder(
                    use_tempfile=True
                )
                function_location = os.path.join(compile_folder, f"{name}.py")
            cache_file_digest = retained_digest
            temp_failure, rewrote_cache_file = write_node_local_file(
                function_location, cache_source,
            )
            if temp_failure is not None:
                raise temp_failure
            _verify_compiled_cache_file_collectively(
                function_location, retained_digest, 0,
            )
    pass

    # Now import modules! Use a tempfile if it fails on the first try!
    old_path = None
    new_module = None

    def import_module(compile_folder, name, expected_digest):
        old_path = None
        target_name = os.path.join(compile_folder, f"{name}.py")
        lock = get_lock(target_name)
        # Verified cache first, but only once the moe_utils in it is ours: the
        # generated module's `from moe_utils import ...` resolves off this entry
        # inside `except Exception: pass`, so a foreign copy got its top level
        # run here with the failure swallowed.
        if _moe_utils_copy_is_importable(compile_folder) and (
            not sys.path or sys.path[0] != compile_folder
        ):
            old_path = list(sys.path)
            sys.path[:] = [path for path in sys.path if path != compile_folder]
            sys.path.insert(0, compile_folder)
        try:
            with lock:
                # Verify once, execute THOSE bytes: handing the name to
                # importlib reopened the path, and this lock is cooperative, so
                # it does not cover the window.
                source = _verified_cache_source(target_name, expected_digest)
                _remove_compiled_cache_bytecode(target_name)
                # The module's OWN imports still resolve by name off compile_folder.
                _reject_shadowing_import_candidates(compile_folder, name)
                importlib.invalidate_caches()
                with _untrusted_cache_kept_out_of_imports(
                    compile_folder, UNSLOTH_COMPILE_LOCATION,
                ):
                    new_module = _exec_verified_source(source, target_name, name)
                return new_module, old_path
        except Exception as e:
            if old_path is not None:
                sys.path[:] = old_path
            if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
                logger.error(
                    f"Unsloth: Failed to import module {name} because {str(e)}"
                )
            raise e

    pass

    def load_module_directly(compile_folder, name, expected_digest):
        # Plain name, not a synthetic `unsloth_cache_` alias: it goes into every
        # defined class's __module__, and only <name> is importable in a fresh
        # process, so an alias made pickled objects from this path unloadable.
        module_name = name
        file_location = os.path.join(compile_folder, name) + ".py"
        lock = get_lock(file_location)
        # exec_module() does not make the module's directory importable, and
        # sys.path is already restored by now. Generated MoE modules swallow
        # `from moe_utils import ...`, so without this the load reports success
        # with every backend name undefined. Both folders: recovery switches to
        # node-local temp, but the helper sits next to the persistent cache.
        # On the path only if the moe_utils.py in it is ours; dropping it costs
        # the backend names, which that bare import survives losing.
        search_paths = [
            folder
            for folder in dict.fromkeys([compile_folder, UNSLOTH_COMPILE_LOCATION])
            if _moe_utils_copy_is_importable(folder)
        ]
        # Outside the juggling below, so the restore cannot put a refused entry back.
        with _untrusted_cache_kept_out_of_imports(
            compile_folder, UNSLOTH_COMPILE_LOCATION,
        ):
            old_path = list(sys.path)
            sys.path[:] = search_paths + [p for p in sys.path if p not in search_paths]
            try:
                return _exec_module_under_lock(
                    lock, file_location, module_name, expected_digest,
                )
            finally:
                sys.path[:] = old_path

    pass

    def _exec_module_under_lock(lock, file_location, module_name, expected_digest):
        with lock:
            source = _verified_cache_source(file_location, expected_digest)
            _remove_compiled_cache_bytecode(file_location)
            new_module = _exec_verified_source(source, file_location, module_name)
        return new_module

    pass

    try:
        # The verified file on disk is authoritative. A prior invocation can
        # leave either alias cached, including after tempfile recovery.
        sys.modules.pop(name, None)
        sys.modules.pop(f"unsloth_cache_{name}", None)
        import_error = None
        try:
            new_module, old_path = import_module(
                compile_folder, name, cache_file_digest,
            )
        except Exception as e:
            new_module = None
            import_error = e

        # An import can fail on one rank only, but the recovery below is
        # collective, so any failure moves every rank onto it.
        if distributed_any(import_error is not None):
            # A rank whose import succeeded still holds its module. Recovery can
            # raise before the direct load replaces it, and disable=True swallows
            # that, leaving some ranks with a generated module and some without.
            # Drop it up front, not just after a direct-load failure.
            sys.modules.pop(name, None)
            sys.modules.pop(f"unsloth_cache_{name}", None)
            new_module = None
            # Try using temp directory instead!
            if not UNSLOTH_COMPILE_USE_TEMP:
                compile_folder, UNSLOTH_COMPILE_USE_TEMP = get_compile_folder(
                    use_tempfile=True
                )
                function_location = os.path.join(compile_folder, f"{name}.py")
                # Report what sent us here before anything below can raise, or
                # the trigger is lost behind the failure it caused.
                if is_main_process():
                    # None here means another rank failed, not this one.
                    reason = import_error or "an import failure on another rank"
                    logger.info(
                        f"Standard import failed for {name}: {reason}. Using tempfile instead!"
                    )
                cache_source, generated_digest = rank0_generated_source()
                cache_file_digest = generated_digest
                temp_failure, rewrote_cache_file = write_node_local_file(
                    function_location, cache_source,
                )
                if temp_failure is not None:
                    raise temp_failure
                _verify_compiled_cache_file_collectively(
                    function_location, generated_digest, 0,
                )
            pass
            # Every rank loads by path so successful ranks cannot reuse the
            # module they imported before another rank requested recovery.
            direct_load_error = None
            try:
                new_module = load_module_directly(
                    compile_folder, name, cache_file_digest,
                )
            except Exception as error:
                new_module = None
                direct_load_error = RuntimeError(
                    f"Direct module loading failed for {name}: {error}"
                )
            agreed_load_error = _agreed_error(
                direct_load_error, f"Direct module loading for {name}",
            )
            if agreed_load_error is not None:
                sys.modules.pop(name, None)
                sys.modules.pop(f"unsloth_cache_{name}", None)
                raise agreed_load_error
            # Republish under the plain name so `import <name>` keeps resolving
            # the way it does without a recovery, now pointing at what we loaded.
            sys.modules[name] = new_module
        pass
    finally:
        # Restore original sys.path if we modified it
        if old_path is not None:
            sys.path[:] = old_path
        # The snapshot predates this call and can carry an entry an earlier
        # prologue left behind, so re-check rather than trust it.
        _drop_untrusted_cache_from_sys_path([
            folder
            for folder in dict.fromkeys([compile_folder, UNSLOTH_COMPILE_LOCATION])
            if folder and not _moe_utils_copy_is_importable(folder)
        ])

    if new_module is None:
        raise ImportError(
            f"Unsloth: Cannot import {name} from {UNSLOTH_COMPILE_LOCATION}"
        )

    return new_module


pass


def fix_gemma4_audio_feature_dtype(source):
    """Align Gemma 4 audio features with the destination embedding dtype."""
    rewritten, count = re.subn(
        r"audio_features\.to\(\s*inputs_embeds\.device\s*\)",
        "audio_features.to(inputs_embeds.device, inputs_embeds.dtype)",
        source,
    )
    if count != 1:
        return source
    return rewritten
pass


_GEMMA4_PLE_CAST_HELPER = """
def _unsloth_gemma4_ple_cast_input(module, x):
    get_base_layer = getattr(module, "get_base_layer", None)
    base_layer = get_base_layer() if callable(get_base_layer) else getattr(module, "base_layer", module)
    weight = getattr(module, "weight", None)
    if weight is None:
        weight = getattr(base_layer, "weight", None)
    if weight is None:
        return x
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None:
        return x
    dtype = getattr(weight, "dtype", None)
    if dtype is None or not getattr(dtype, "is_floating_point", False):
        return x
    if getattr(dtype, "itemsize", 2) < 2:
        return x
    return x if x.dtype == dtype else x.to(dtype)
pass
"""


def fix_gemma4_forced_float32_ple_dtype(source, module = None):
    """Align only Gemma 4 PLE Linear inputs for forced-float32 residuals."""
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") != "1":
        return source

    replacements_by_module = {
        "Gemma4TextModel": (
            (
            "self.per_layer_model_projection(inputs_embeds)",
            "self.per_layer_model_projection(_unsloth_gemma4_ple_cast_input(self.per_layer_model_projection, inputs_embeds))",
            ),
        ),
        "Gemma4TextDecoderLayer": (
            (
            "self.per_layer_input_gate(hidden_states)",
            "self.per_layer_input_gate(_unsloth_gemma4_ple_cast_input(self.per_layer_input_gate, hidden_states))",
            ),
            (
            "self.per_layer_projection(hidden_states)",
            "self.per_layer_projection(_unsloth_gemma4_ple_cast_input(self.per_layer_projection, hidden_states))",
            ),
        ),
    }
    replacements = (
        tuple(item for group in replacements_by_module.values() for item in group)
        if module is None else replacements_by_module.get(module, ())
    )
    if not replacements:
        return source
    rewritten = source
    counts = [rewritten.count(old) for old, _ in replacements]
    if not any(counts):
        return source
    if (module is None and any(count > 1 for count in counts)) or \
        (module is not None and any(count != 1 for count in counts)):
        return source
    for old, new in replacements:
        if old in rewritten:
            rewritten = rewritten.replace(old, new, 1)
    return rewritten
pass


def _keep_deprecate_kwarg_decorators(definition, forward_source):
    """Re-add `forward_source`'s `@deprecate_kwarg` lines above `definition`, else a `past_key_values=` cache is dropped."""
    head = re.split(
        r"^[ \t]*(?:async[ \t]+)?def\s", forward_source, maxsplit = 1, flags = re.MULTILINE
    )[0]
    decorators = re.findall(
        r"^[ \t]*(@deprecate_kwarg\(.*\))[ \t]*$", head, flags = re.MULTILINE
    )
    indent = re.search(r"([ \t]*)def\s", definition)
    if not decorators or indent is None:
        return definition
    lines = "".join(f"{indent.group(1)}{decorator}\n" for decorator in decorators)
    return definition[: indent.start()] + lines + definition[indent.start() :]
pass


def _unwrap_undecorated_method(func, owner_qualname):
    """
    Recover the real, undecorated method hidden behind a decorator that returns
    a bare closure without `functools.wraps`.

    `functools.wraps` copies `__qualname__` and sets `__wrapped__`, and both
    `inspect.getsource` and `inspect.signature` already follow `__wrapped__`, so
    well behaved decorators need no help here and are returned unchanged by the
    `__qualname__` fast path below.

    A decorator that does NOT use `functools.wraps` leaves a class attribute
    whose source and signature belong to the wrapper, not to the method. One
    such decorator is transformers' `@force_accelerate_hooks(...)` in
    `transformers/integrations/accelerate.py`, applied to
    `Qwen3_5GatedDeltaNet.forward`: it leaves behind
    `force_accelerate_hooks.<locals>.decorator.<locals>.wrapped`, so
    `inspect.getsource` returns the wrapper (which lives in another file and
    closes over free variables that do not exist at module scope) and
    `inspect.signature` returns `(self, *args, **kwargs)`. Generating a
    standalone function from that emits `return wrapped(self, *args, **kwargs)`
    under the real named signature, which is a `NameError` at the first forward.

    A wrapper can also bind the original through a default argument (Jamba /
    Zamba `_slow_only` in `temporary_patches/misc.py`); its default names a patch
    local, so re-emitting it raises `NameError`. Such defaults are walked too.

    Walk `__wrapped__` and then single function closure cells or defaults until
    we land on a function that really belongs to `owner_qualname`. If no such
    function is found, return `func` unchanged so nothing else changes behaviour.
    """
    prefix = owner_qualname + "."
    if getattr(func, "__qualname__", "").startswith(prefix):
        return func
    seen = set()
    current = func
    for _ in range(10):
        candidate = getattr(current, "__wrapped__", None)
        if candidate is None:
            if getattr(current, "__code__", None) is None:
                break
            inner = []
            for cell in getattr(current, "__closure__", None) or ():
                try:
                    value = cell.cell_contents
                except ValueError:
                    continue
                if inspect.isfunction(value):
                    inner.append(value)
            # Defaults only when no closure cell holds a function, so every
            # wrapper the closure walk already resolved keeps its answer.
            if not inner:
                defaults = list(getattr(current, "__defaults__", None) or ())
                defaults += list((getattr(current, "__kwdefaults__", None) or {}).values())
                inner = [value for value in defaults if inspect.isfunction(value)]
            # More than one candidate is ambiguous, so leave `func` alone.
            if len(inner) != 1:
                break
            candidate = inner[0]
        if not inspect.isfunction(candidate) or id(candidate) in seen:
            break
        seen.add(id(candidate))
        current = candidate
        if getattr(current, "__qualname__", "").startswith(prefix):
            return current
    return func
pass


def _def_parameter_names(source, variadic = False):
    """Parameter names of the first `def` header, parsed from the header alone so a cut-off body still parses."""
    match = re.search(r"def\s+\w+\s*\([^)]*\)[^:]*:", source)
    if match is None:
        return None if variadic else ()
    try:
        node = ast.parse(textwrap.dedent(match.group(0)).strip() + " pass").body[0]
    except SyntaxError:
        return None if variadic else ()
    args = node.args
    names = tuple(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs))
    if variadic:
        names += tuple(a.arg for a in (args.vararg, args.kwarg) if a is not None)
    return names
pass


def constant_topk_counts(source):
    """Wrap self-rooted topk counts in len(range(...)) so Dynamo traces them as a guarded constant, not a symbolic size (108 s vs 1 s to compile)."""
    if ".topk(" not in source or os.environ.get("UNSLOTH_CONSTANT_TOPK", "1").strip() == "0":
        return source
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    spans = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "topk"):
            continue
        on_torch = isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
        counts = [keyword.value for keyword in node.keywords if keyword.arg == "k"] or node.args[on_torch:][:1]
        for count in counts:
            root = count
            while isinstance(root, ast.Attribute):
                root = root.value
            if root is not count and isinstance(root, ast.Name) and root.id == "self":
                spans.append((count.lineno, count.col_offset, count.end_lineno, count.end_col_offset))
    lines = source.encode("utf-8").split(b"\n")   # ast counts bytes
    for first, start, last, end in sorted(spans, reverse = True):
        if first != last:
            continue
        line = lines[first - 1]
        lines[first - 1] = line[:start] + b"len(range(" + line[start:end] + b"))" + line[end:]
    return b"\n".join(lines).decode("utf-8")
pass


def create_standalone_class(
    module,
    model_location,
    functions,
    fullgraph=False,
    forward_source=None,
    disable=False,
    add_loss_kwargs=False,
    new_init=None,
    new_methods=None,
    supports_return_hidden_states=False,
) -> str:
    """
    new_methods: dict[str, str] = {
        "method_name": "method_source",
    }
     method_name needs to be a valid attribute of the module class and
     method_source is the source code of the method it will be an exact string
     replacement so indentation and whitespace should be handled ahead of time!
    """
    # All Unsloth Zoo code licensed under LGPLv3
    f = eval(f"{model_location}.{module}")
    full_class = _class_source(f)
    # A decorator that returns a bare closure (no `functools.wraps`) hides the
    # real method behind the wrapper, so read the source and the signature off
    # the undecorated function instead of off the class attribute.
    real_forward = _unwrap_undecorated_method(f.forward, f.__qualname__)
    old_source = inspect.getsource(real_forward)
    # 5.24: the adapter shows `cache` but wraps past_key_values source; emit its names, re-apply the adapter.
    # functools.wraps copies the marker onto outer wrappers: walk to the innermost carrier, the adapter itself.
    cache_adapter, _adapted = None, f.forward
    for _ in range(10):
        _inner = getattr(_adapted, "__wrapped__", None)
        _marker = getattr(_adapted, "_unsloth_cache_kwarg_adapter", None)
        if _marker is not None and getattr(_inner, "_unsloth_cache_kwarg_adapter", None) is None:
            cache_adapter = _marker
            break
        if _inner is None:
            break
        _adapted = _inner
    old_init = inspect.getsource(f.__init__)
    if forward_source is None:
        forward_source = old_source
    if module == "Gemma4Model":
        forward_source = fix_gemma4_audio_feature_dtype(forward_source)
    elif module in ("Gemma4TextModel", "Gemma4TextDecoderLayer"):
        forward_source = fix_gemma4_forced_float32_ple_dtype(forward_source, module)

    # We disable this for nn.Embedding modules if torch is older than 2.5 since
    if OLD_TORCH_VERSION and "nn.Embedding(" in old_init:
        disable = True

    # Strip decorators from class source if present
    # This fixes issues with classes like Qwen3NextExperts which have decorators that cause compilation failures
    STRIP_DECORATORS = {
        "use_experts_implementation",
        "use_kernel_forward_from_hub",
        "use_kernelized_func",
        "auto_docstring",
        "merge_with_config_defaults",
        # add more here if needed
    }

    if full_class.lstrip().startswith("@"):
        start = re.search(r"^class ", full_class, flags=re.MULTILINE)
        if start:
            class_start = start.start()
            preamble = full_class[:class_start]
            class_def = full_class[class_start:]

            lines = preamble.split('\n')
            new_lines = []

            # Capture decorator head, including dotted paths: @pkg.decorator(...)
            decorator_head_re = re.compile(
                r"^\s*@\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\b"
            )

            skipping = False
            paren_depth = 0
            skip_base_name = None

            for line in lines:
                if skipping:
                    # Skip decorator args until parens balance
                    paren_depth += line.count("(") - line.count(")")
                    if paren_depth <= 0:
                        skipping = False
                        paren_depth = 0
                        skip_base_name = None
                    continue

                stripped = line.strip()
                if stripped.startswith("@"):
                    m = decorator_head_re.match(line)
                    if not m:
                        logger.warning(
                            f"Unsloth: Warning: Unparseable decorator {stripped} found for {module}."
                        )
                        new_lines.append(line)
                        continue

                    decorator_full = m.group(1)              # e.g. "foo.auto_docstring"
                    decorator_base = decorator_full.split(".")[-1]  # e.g. "auto_docstring"

                    if decorator_base in STRIP_DECORATORS:
                        logger.info(
                            f"Unsloth: stripped {decorator_full} decorator from {module}"
                        )

                        # If decorator has args and spans multiple lines, skip until parens close
                        paren_depth = line.count("(") - line.count(")")
                        if paren_depth > 0:
                            skipping = True
                            skip_base_name = decorator_base
                        continue  # Strip this decorator line

                    # Unknown decorator -> keep it but warn
                    logger.warning(
                        f"Unsloth: Warning: Unknown decorator {stripped} found for {module}."
                    )
                    new_lines.append(line)
                else:
                    new_lines.append(line)

            full_class = "\n".join(new_lines) + class_def

    # Check if forward was replaced by a temporary patch (renamed function)
    # In this case, keep the patched source as-is and replace the class forward body.
    patched_forward_info = None
    if 'gptossexperts' != module.lower():
        func_match = re.search(r"def\s+(\w+)\s*\(", forward_source)
        if func_match and func_match.group(1) != "forward":
            # Find original forward in class to replace it
            orig_fwd = re.search(r"(\n\s+def\s+forward\s*\([^)]*\)[^:]*:.*?)(?=\n\s+def\s|\n\s+@|\Z)", full_class, re.DOTALL)
            if orig_fwd:
                patched_forward_info = (func_match.group(1), orig_fwd.group(1))
                disable = None  # Keep patched source as-is for renamed forward replacements

    # Replace function name with module-specific name
    if patched_forward_info:
        source = forward_source  # Keep patched source as-is
    else:
        source = re.sub(
            "def forward",
            f"def {module}_forward",
            forward_source,
        )
    spaces = re.search(r"[^\s\n]", source).span(0)[0]
    source = source.split("\n")
    source = "\n".join(x[spaces:] for x in source)

    # For cuda_kernels_forward, we disable
    if "cuda_kernels_forward" in source:
        disable = True

    # dynamic_rope_update decorator injects data-dependent branching
    # (e.g. longrope: if seq_len > original_max_position_embeddings)
    # which is incompatible with fullgraph=True
    if "dynamic_rope_update" in source:
        fullgraph = False

    if disable is not None:
        compile = (
            f"@torch_compile_with_fallback(fullgraph = {fullgraph}, dynamic = True, options = torch_compile_options)"
            if not disable
            else (
                "@inkling2_residual_eager_unless_decode"
                if any(module.endswith(x) for x in DISABLE_COMPILE_EAGER_OP_MODULES)
                else "@torch_compiler_disable_unless_decode"
            )
        )
    else:
        compile = ""

    # Create new forward calling optimized function
    signature_source = real_forward
    if cache_adapter is not None:
        signature_source = getattr(_adapted, "__wrapped__", real_forward)
    parameters = inspect.signature(signature_source).parameters
    cache_value = {}
    if cache_adapter is not None and patched_forward_info:
        cache_value = {cache_adapter[0]: cache_adapter[1]}
    if patched_forward_info:
        # Direct-assigned replacement (Qwen4ExpTextPLELayer) keeps the old name; the emitted stock definition has `cache`.
        defined = _def_parameter_names(patched_forward_info[1])
        for old_name in ("past_key_values", "cache_params"):
            if old_name in parameters and old_name not in defined and "cache" in defined:
                cache_value.setdefault(old_name, "cache")
    # Build the forwarding call using keyword arguments (name=name) for regular
    # parameters so that decorators like @merge_with_config_defaults can find
    # them in **kwargs.  When args are passed positionally, the decorator's
    # func.__code__.co_varnames lookup fails (it sees the inner wrapper's
    # varnames, not the original function's), and it injects the arg into kwargs
    # again, causing "got multiple values for argument 'use_cache'".
    keys = list(parameters.keys())
    values = list(parameters.values())
    # Skip *args/**kwargs and defaulted names the stock definition lacks (5.18's PLE forward has no **kwargs; forwarding raised NameError).
    emitted = (
        _def_parameter_names(patched_forward_info[1], variadic = True)
        if patched_forward_info
        else None
    )
    forwarding_parts = []
    for j, (key, value) in enumerate(zip(keys, values)):
        value_str = str(value)
        if value_str.startswith("*") and emitted is not None and key not in emitted:
            continue
        if value_str.startswith("**"):
            forwarding_parts.append("**" + key)
        elif value_str.startswith("*"):
            forwarding_parts.append("*" + key)
        elif key == "self":
            forwarding_parts.append("self")
        elif (
            emitted is not None
            and cache_value.get(key, key) not in emitted
            and value.default is not inspect.Parameter.empty
        ):
            continue
        else:
            forwarding_parts.append(f"{key}={cache_value.get(key, key)}")
    pass
    parameters = ", ".join(forwarding_parts)

    # Now create the forward function!
    # When forward is patched, use the original forward definition from class source
    definition_source = patched_forward_info[1] if patched_forward_info else old_source

    # Pattern handles both simple signatures and those with return type annotations
    # e.g., "def forward(self, x):" AND "def forward(self, x) -> torch.Tensor:"
    # Use \s+ after def to avoid matching decorator names that start with "def" (e.g. "default_...")
    definition_matches = re.findall(
        r"[\s\n]{0,}def\s+[^\(]{1,}\([^)]*\)(?:\s*->\s*[^:]+)?\s*\:",
        definition_source,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not definition_matches:
        raise ValueError(
            f"Could not find function definition in source for {module}. "
            f"Source starts with: {definition_source[:200]}"
        )
    definition = definition_matches[0]
    leftover = full_class[full_class.find(definition) + len(definition) :]

    # Add **loss_kwargs
    if add_loss_kwargs and "**" not in parameters:
        # Reuse a var-keyword the count-aware rewrite already spliced in: a second one is a SyntaxError.
        spliced = None
        try:
            for node in ast.walk(ast.parse(textwrap.dedent(source))):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    spliced = node.args.kwarg.arg if node.args.kwarg is not None else None
                    break
        except SyntaxError:
            spliced = None
        name = spliced or "loss_kwargs"
        parameters += f", **{name}"
        definition = re.sub(r"(\,[\n][\s]{1,}\))", rf",**{name}\1", definition)
        if spliced is None:
            source = re.sub(r"(\,[\n]\) \-\>)", r",**loss_kwargs\1", source)
    pass

    source = f"{compile}\n{source}\n"
    # Use patched function name if forward was replaced by temporary patch
    forward_func_name = patched_forward_info[0] if patched_forward_info else f"{module}_forward"
    decorated_definition = _keep_deprecate_kwarg_decorators(definition, definition_source)
    if add_loss_kwargs and patched_forward_info is None and full_class.find(definition) == -1:
        # Inherited forward (deprecated aliases): nothing to replace, so append an override.
        body_indent = re.search(r"([ \t]*)def\s", definition).group(1) + "    "
        new_forward = decorated_definition.lstrip("\n") + "\n" + body_indent + \
            f"return {forward_func_name}({parameters})\n"
        full_class = full_class.rstrip() + "\n\n" + new_forward
    else:
        left = re.match(r"[\s\n]{4,}", leftover).span()[1]
        new_forward = decorated_definition + leftover[:left] + \
            f"return {forward_func_name}({parameters})\n"
        source_to_replace = patched_forward_info[1] if patched_forward_info else old_source
        full_class = full_class.replace(source_to_replace, new_forward)

    # New init as well
    if new_init is not None:
        full_class = full_class.replace(old_init, new_init)

    # New methods as well
    if new_methods is not None and isinstance(new_methods, dict):
        for method_name, method_source in new_methods.items():
            try:
                old_method_source = inspect.getsource(getattr(f, method_name))
                full_class = full_class.replace(old_method_source, method_source)
            except Exception as e:
                if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
                    print(
                        f"Unsloth: Failed to replace method {method_name} in {module} with error = {str(e)}"
                    )

    # Combine all into file
    source = source + full_class
    if cache_adapter is not None and not patched_forward_info:
        source += (
            "\nfrom unsloth_zoo.temporary_patches.utils import ensure_cache_kwarg as _unsloth_ensure_cache_kwarg\n"
            f"{module}.forward = _unsloth_ensure_cache_kwarg({module}.forward, {cache_adapter[0]!r}, {cache_adapter[1]!r})\n"
        )
    if supports_return_hidden_states:
        source += f"\n{module}.__UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__ = True\n"

    # Strip decorators with a paren-balanced match. A `[^\)]*` group
    # stops at the first `)` inside a string argument and leaves an
    # unterminated literal in the emitted source.
    _PAREN_GROUP = r"(?P<grp>\((?:[^()'\"]|'[^'\\]*(?:\\.[^'\\]*)*'|\"[^\"\\]*(?:\\.[^\"\\]*)*\"|(?P>grp))*\))"
    for _dec in (
        "auto_docstring", "use_kernelized_func", "check_model_inputs",
        "merge_with_config_defaults",
    ):
        source = regex.sub(rf"@{_dec}\s*(?:{_PAREN_GROUP})?", "", source)

    # Fix Gemma 3 ignore_index being not set!
    source = source.replace("self.config.ignore_index", "-100")

    # Force embeddings with offsets to clamp_(0, max_size)
    # This fixes some weird OOBs accesses for Gemma 3N for example
    source = re.sub(
        r"self\.([A-Za-z\_]{0,}embedding)\(input_ids (\-|\+) (self\.[A-Za-z\_]{1,})\)",
        r"self.\1((input_ids \2 \3).clamp_(0))",
        source,
    )

    # Fix all softmax low precisions to float32
    source = higher_precision_softmax(source)

    # Fix all sqrt(mean(X**2)) lower precisions to float32
    source = higher_precision_sqrt_mean(source)

    # Fix RotaryEmbeddings being in the wrong precision
    source = fix_rotary_embedding_dtype(source)

    # Fix Q/K/V dtype consistency after RoPE (for 4-bit BNB mode)
    source = fix_attention_dtype_consistency(source)

    source = read_vision_lengths_once(source)

    # Fix inplace ops on module outputs that have backward hooks (e.g. Gemma 3N
    # project_per_layer_inputs: per_layer_projection *= scale). Backward hooks
    # make the output a view, and inplace modification of such views is forbidden.
    source = re.sub(
        r"(per_layer_projection) \*= (self\.per_layer_projection_scale\.to\()",
        r"\1 = \1 * \2",
        source,
    )

    if module == "Gemma4Model":
        source = fix_gemma4_audio_feature_dtype(source)
    elif module in ("Gemma4TextModel", "Gemma4TextDecoderLayer"):
        source = fix_gemma4_forced_float32_ple_dtype(source, module)

    # Append the PLE cast helper only once a call to it actually exists in the
    # generated source (from the rewrite above, or from already-cast eager source
    # read back through inspect.getsource). This keeps the emitted helper name in
    # sync with the eager patch and avoids appending dead code when nothing was
    # rewritten (drift / already-fixed upstream / flag off).
    if "_unsloth_gemma4_ple_cast_input(" in source and \
        "def _unsloth_gemma4_ple_cast_input" not in source:
        source += _GEMMA4_PLE_CAST_HELPER
    if not disable:
        # Whole text: DeepSeek routers call topk in a method that forward calls.
        source = constant_topk_counts(source)
    return source


pass


_cross_entropy_code = """
from torch.nn import CrossEntropyLoss
from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback

@torch_compile_with_fallback(fullgraph = True, dynamic = True, options = torch_compile_options)
def normal_cross_entropy_loss(self, hidden_states, labels):
    logits = self.lm_head(hidden_states)
    logits = logits.float()
    # Shift so that tokens < n predict n
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    # Flatten the tokens
    loss_fct = CrossEntropyLoss()
    shift_logits = shift_logits.view(-1, self.config.vocab_size)
    shift_labels = shift_labels.view(-1)
    # Enable model parallelism
    shift_labels = shift_labels.to(shift_logits.device)
    loss = loss_fct(shift_logits, shift_labels)
    return loss, logits
pass

# We need an empty logits flag to warn people logits will not be returned anymore unless asked ie
# os.environ['UNSLOTH_RETURN_LOGITS'] = '1'
LOGITS_ERROR_STRING = \\
    "Unsloth: Logits are empty from 2024.11 onwards. To get raw logits again, please "\\
    'set the environment variable `UNSLOTH_RETURN_LOGITS` to `"1" BEFORE starting to train ie before `trainer.train()`. For example:\\n'\\
    "```\\nimport os\\n"\\
    "os.environ['UNSLOTH_RETURN_LOGITS'] = '1'\\n"\\
    "trainer.train()\\n```\\n"\\
    "No need to restart your console - just add `os.environ['UNSLOTH_RETURN_LOGITS'] = '1'` before trainer.train() and re-run the cell!"

def raise_logits_error(*args, **kwargs): raise NotImplementedError(LOGITS_ERROR_STRING)
def return_none(*args, **kwargs): return None
class EmptyLogits:
    def __init__(self): return
    def raise_getattr_error(self, attr):
        if attr == "to": return return_none
        # A catch-all __getattr__ makes hasattr() true for every name, dunders included, so the
        # sentinel answers yes to protocol probes it cannot honour. torch.distributed's output cast
        # tests `hasattr(x, "__dataclass_fields__")` and then calls `dataclasses.replace(x)` on
        # whatever said yes, so with FSDP2 mixed precision every step died in
        # `TypeError: replace() should be called on dataclass instances` (unsloth#409, reached
        # through `_fsdp_state._cast_output_dtype`). Protocol probes get an honest AttributeError;
        # ordinary attribute access still gets the callable that explains UNSLOTH_RETURN_LOGITS.
        if len(attr) > 4 and attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {attr!r}")
        return raise_logits_error
    __getitem__ = raise_logits_error
    __getattr__ = raise_getattr_error
    def __repr__(self): return LOGITS_ERROR_STRING
    def __str__ (self): return LOGITS_ERROR_STRING
    # Stateless pickling so accelerate gather_object works on the sentinel
    def __reduce__(self): return (type(self), ())
    # Gathered copies must compare equal in accelerate debug mode
    def __eq__(self, other): return type(other).__name__ == "EmptyLogits"
    __hash__ = object.__hash__
pass
EMPTY_LOGITS = EmptyLogits()
functions = dir(torch.Tensor)
for j, function in enumerate(functions):
    if function.startswith("__") and function.endswith("__"):
        exec(f"def raise_{j}(*args, **kwargs): print('{function}')", globals(), locals())
        try: exec(f"EMPTY_LOGITS.{function} = raise_{j}", globals(), locals())
        except: continue
pass
# The loop above stomps pickle hooks with stubs returning None; restore them.
for function in ("__reduce__", "__reduce_ex__", "__getstate__", "__setstate__"):
    try: delattr(EMPTY_LOGITS, function)
    except Exception: pass
pass


def mask_attention_mask_out(labels = None, attention_mask = None):
    # Only a mask over the labels' own positions: MusicGen's attention_mask is the text encoder's,
    # while its labels are decoder codebook frames.
    if (
        labels is not None and attention_mask is not None
        and tuple(attention_mask.shape) == tuple(labels.shape)
    ):
        attention_mask = attention_mask.to(device = labels.device)
        labels[attention_mask == 0] = -100
    return labels
pass

"""

__DYNAMO__RECOMPILING__ = """

    # Set compiler stance to fail on recompiles for inference
    # Skipped while tracing (set_stance raises there, and the counter would guard every step)
    # and around a compiled decode step, which eager_on_recompile would otherwise freeze.
    if not torch.compiler.is_compiling() and not UNSLOTH_DECODE_COMPILE[0]:
        if torch_dynamo_eval_frame is not None:
            old_stance = torch_dynamo_eval_frame._stance.stance
        else:
            old_stance = None
        if old_stance is not None and UNSLOTH_INFERENCE_RUNS[0] == 1:
            # Skip guards and return to eager -> we still need guards!
            # Already eager (another model's inference, or the user's choice): leave that stance
            # object, and so its ownership, as it is. Otherwise switch and claim the new object.
            if old_stance != "eager_on_recompile":
                previous = getattr(torch_dynamo_eval_frame, "_stance", None)
                torch_compiler_set_stance(stance = "eager_on_recompile", skip_guard_eval_unsafe = False)
                # The stance object itself, or True where torch keeps no such object.
                unsloth_claim_eager_stance(getattr(torch_dynamo_eval_frame, "_stance", True), previous)
            if UNSLOTH_ENABLE_LOGGING:
                logger_compiler.info(
                    f"Unsloth: Removing compiler guards after 1 inference run. "\\
                    f"DYNAMO_STANCE.stance = {torch_dynamo_eval_frame._stance.stance} "\\
                    f"DYNAMO_STANCE.skip_guard_eval_unsafe = {torch_dynamo_eval_frame._stance.skip_guard_eval_unsafe}"
                )
        elif old_stance == "eager_on_recompile":
            pass
        elif old_stance == "default" and UNSLOTH_INFERENCE_RUNS[0] > 1:
            # Reset compiler stance
            torch_compiler_set_stance(stance = "default", skip_guard_eval_unsafe = False)
            if UNSLOTH_ENABLE_LOGGING:
                logger_compiler.info(
                    f"Unsloth: Reseting guards. "\\
                    f"DYNAMO_STANCE.stance = {torch_dynamo_eval_frame._stance.stance} "\\
                    f"DYNAMO_STANCE.skip_guard_eval_unsafe = {torch_dynamo_eval_frame._stance.skip_guard_eval_unsafe}"
                )
            UNSLOTH_INFERENCE_RUNS[0] = 0
        UNSLOTH_INFERENCE_RUNS[0] += 1
"""

# is_compiling() first: Dynamo folds it to True, so traced forwards skip the call.
__DYNAMO__TRAINING_STANCE__ = """if not torch.compiler.is_compiling() and torch.is_grad_enabled() and getattr(self, "training", False):
    unsloth_training_stance()"""

_TRAINING_STANCE_MARKER = "__UNSLOTH_TRAINING_STANCE_MARKER__"
_TRAINING_STANCE_MARKER_LINE = re.compile(r"^([ \t]*)" + _TRAINING_STANCE_MARKER + r"[ \t]*\n", re.MULTILINE)


def _place_training_stance(forward):
    """Reset at forward entry: at the logits site the decoder body already ran eager."""
    def at_marker(match):
        return textwrap.indent(__DYNAMO__TRAINING_STANCE__, match.group(1)) + "\n"
    try:
        dedented = textwrap.dedent(forward)
        tree = ast.parse(dedented)
        function = next(x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)))
        body = function.body
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
            and isinstance(first.value.value, str):
            first = body[1]  # after the docstring
        lines = forward.split("\n")
        line = lines[first.lineno - 1]
        indent = line[: len(line) - len(line.lstrip())]
        shift = len(line) - len(dedented.split("\n")[first.lineno - 1])
        if first.lineno == function.lineno or first.col_offset + shift != len(indent) or not indent:
            raise ValueError("forward body does not start on its own line")
        lines.insert(first.lineno - 1, textwrap.indent(__DYNAMO__TRAINING_STANCE__, indent))
        placed = "\n".join(lines)
        placed = _TRAINING_STANCE_MARKER_LINE.sub("", placed)
        ast.parse(textwrap.dedent(placed))
        return placed
    except Exception:
        return _TRAINING_STANCE_MARKER_LINE.sub(at_marker, forward)

# Replace Cross Entropy cells with fused linear lm heads
cross_entropy_find_1 = """
logits = self.lm_head(hidden_states$INDEXING$
$LOGITSCALINGMULTIPLY$
$LOGITSCALINGDIVISION$
$LOGITSOFTCAPPING$
loss = None
if labels is not None:$SPACES$
$UPCASTING$
$LOGITSUPCAST$
$LABELSDEVICE$
shift_logits = logits[..., :-1, :]$CONTIGUOUS$
shift_labels = labels[..., 1:]$CONTIGUOUS$
loss_fct = $CROSSENTROPYLOSS$
shift_logits = shift_logits.view(-1, $VOCABSIZE$)
shift_labels = shift_labels.view(-1)
shift_labels = shift_labels.to(shift_logits.device)
loss = loss_fct(shift_logits, shift_labels)
"""

cross_entropy_replacement_1 = """
NOT_RETURN_LOGITS = os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '0'
RETURN_HIDDEN_STATES = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"

n_items = None
all_locals = locals()
if 'loss_kwargs' in all_locals:
    __kwargs = all_locals['loss_kwargs']
    if type(__kwargs) is dict:
        n_items = __kwargs.get("num_items_in_batch", None)
        if n_items is None: n_items = __kwargs.get("n_items", None)
if n_items is None and 'kwargs' in all_locals:
    __kwargs = all_locals['kwargs']
    if type(__kwargs) is dict:
        n_items = __kwargs.get("num_items_in_batch", None)
        if n_items is None: n_items = __kwargs.get("n_items", None)
if n_items is None:
    all_locals = all_locals.values()
    for __kwargs in all_locals:
        if type(__kwargs) is dict:
            n_items = __kwargs.get("num_items_in_batch", None)
            if n_items is None: n_items = __kwargs.get("n_items", None)
            break
pass

if labels is not None: unsloth_fsdp_unshard(self.lm_head)
requires_grad_ = lm_head_weight_meta(self.lm_head).requires_grad
requires_grad_ = requires_grad_ or lm_head_weight_meta(self.lm_head).dtype == torch.float32

__UNSLOTH_TRAINING_STANCE_MARKER__
if RETURN_HIDDEN_STATES:
    logits = hidden_states\\1
elif labels is None:
    __DYNAMO__RECOMPILING__
    logits = self.lm_head(lm_head_input(hidden_states\\1, self.lm_head))
    # Inference returns these logits to the caller, so they must carry the same
    # scale and softcap transforms the training branches below apply. Leaving
    # them off does not change greedy decoding, since tanh is monotonic, but it
    # does change the distribution: sampling, returned logprobs and any scoring
    # that reads the logits all see uncapped values.
    if (\\2) != ():
        logits = logits * (\\2)
    if (\\3) != ():
        logits = logits / (\\3)
    if (\\4) not in (None, (),):
        logits = logits / (\\4)
        logits = torch.tanh(logits)
        logits = logits * (\\4)
elif ((\\2) == () and (\\3) == ()) and (UNSLOTH_ENABLE_CCE and HAS_CUT_CROSS_ENTROPY) and not lm_head_on_old_cuda_arch(lm_head_weight_meta(self.lm_head)) and NOT_RETURN_LOGITS and _can_fuse_loss(self.loss_function) and labels is not None and not requires_grad_ and not lm_head_needs_module_forward(self.lm_head) and getattr(self.lm_head, "bias", None) is None:
    _hidden_states, lm_head_weight = lm_head_fake_quantize(self.lm_head, hidden_states\\1)
    loss = fused_linear_cross_entropy(
        hidden_states      = _hidden_states,
        lm_weight          = lm_head_weight,
        labels             = labels.to(lm_head_weight_meta(self.lm_head).device),
        num_items_in_batch = n_items,
        logit_softcapping  = None if (\\4) == () else (\\4),
    )
else:
    lm_head_bias   = getattr(self.lm_head, "bias", None)

    # ========= NEW fused =========
    _hidden_states, lm_head_weight = lm_head_fake_quantize(self.lm_head, hidden_states\\1)
    torch._dynamo.mark_dynamic(_hidden_states, 1)
    torch._dynamo.mark_dynamic(labels, 1)
    loss = unsloth_fused_ce_loss(
        trainer              = None,
        hidden_states        = _hidden_states,
        lm_head_weight       = lm_head_weight,
        lm_head_bias         = lm_head_bias,
        labels               = labels,
        mask                 = None,
        n_items              = n_items,
        scaling              = getattr(self, "accelerator_scaler", None),
        target_gb            = None,
        torch_compile        = not UNSLOTH_COMPILE_DISABLE and not lm_head_on_old_cuda_arch(lm_head_weight),
        lm_head_module       = self.lm_head,
        logit_scale_multiply = (\\2) if (\\2) != () else 0,
        logit_scale_divide   = (\\3) if (\\3) != () else 0,
        logit_softcapping    = (\\4) if (\\4) != () else 0,
    )
""".replace("__DYNAMO__RECOMPILING__", __DYNAMO__RECOMPILING__)

cross_entropy_find_2 = """
logits = self.lm_head(hidden_states$INDEXING$
$LOGITSCALINGMULTIPLY$
$LOGITSCALINGDIVISION$
$LOGITSOFTCAPPING$
loss = None
if labels is not None:$SPACES$
$LOGITSUPCAST$
loss = self.loss_function($NEWLINES$$LOGITS$,$NEWLINES$$LABELS$,$NEWLINES$$VOCABSIZE$$KWARGS$,?$NEWLINES$)
"""

cross_entropy_replacement_2 = """
NOT_RETURN_LOGITS = os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '0'
RETURN_HIDDEN_STATES = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"

n_items = None
if (\\9) != () and type(\\9) is dict:
    n_items = (\\9).get("num_items_in_batch", None)
    if n_items is None: n_items = (\\9).get("n_items", None)
if n_items is None:
    all_locals = locals()
    if 'loss_kwargs' in all_locals:
        __kwargs = all_locals['loss_kwargs']
        if type(__kwargs) is dict:
            n_items = __kwargs.get("num_items_in_batch", None)
            if n_items is None: n_items = __kwargs.get("n_items", None)
    if n_items is None and 'kwargs' in all_locals:
        __kwargs = all_locals['kwargs']
        if type(__kwargs) is dict:
            n_items = __kwargs.get("num_items_in_batch", None)
            if n_items is None: n_items = __kwargs.get("n_items", None)
    if n_items is None:
        all_locals = all_locals.values()
        for __kwargs in all_locals:
            if type(__kwargs) is dict:
                n_items = __kwargs.get("num_items_in_batch", None)
                if n_items is None: n_items = __kwargs.get("n_items", None)
                break
pass
# Stock ForCausalLMLoss uses caller pre-shifted targets (context parallel, padding-free) as is.
explicit_shift_labels = None
if (\\9) != () and type(\\9) is dict:
    explicit_shift_labels = (\\9).get("shift_labels", None)
    if not torch.is_tensor(explicit_shift_labels): explicit_shift_labels = None

if labels is not None: unsloth_fsdp_unshard(self.lm_head)
requires_grad_ = lm_head_weight_meta(self.lm_head).requires_grad
requires_grad_ = requires_grad_ or lm_head_weight_meta(self.lm_head).dtype == torch.float32

__UNSLOTH_TRAINING_STANCE_MARKER__
if RETURN_HIDDEN_STATES:
    logits = hidden_states\\1
elif labels is None:
    __DYNAMO__RECOMPILING__
    logits = self.lm_head(lm_head_input(hidden_states\\1, self.lm_head))
    # Inference returns these logits to the caller, so they must carry the same
    # scale and softcap transforms the training branches below apply. Leaving
    # them off does not change greedy decoding, since tanh is monotonic, but it
    # does change the distribution: sampling, returned logprobs and any scoring
    # that reads the logits all see uncapped values.
    if (\\2) != ():
        logits = logits * (\\2)
    if (\\3) != ():
        logits = logits / (\\3)
    if (\\4) not in (None, (),):
        logits = logits / (\\4)
        logits = torch.tanh(logits)
        logits = logits * (\\4)
elif ((\\2) == () and (\\3) == ()) and (UNSLOTH_ENABLE_CCE and HAS_CUT_CROSS_ENTROPY) and not lm_head_on_old_cuda_arch(lm_head_weight_meta(self.lm_head)) and NOT_RETURN_LOGITS and _can_fuse_loss(self.loss_function) and labels is not None and not requires_grad_ and not lm_head_needs_module_forward(self.lm_head) and explicit_shift_labels is None and getattr(self.lm_head, "bias", None) is None:
    _hidden_states, lm_head_weight = lm_head_fake_quantize(self.lm_head, hidden_states\\1)
    loss = fused_linear_cross_entropy(
        hidden_states      = _hidden_states,
        lm_weight          = lm_head_weight,
        labels             = labels.to(lm_head_weight_meta(self.lm_head).device),
        num_items_in_batch = n_items,
        logit_softcapping  = None if (\\4) == () else (\\4),
    )
elif _can_fuse_loss(self.loss_function) and labels is not None and NOT_RETURN_LOGITS:
    lm_head_bias   = getattr(self.lm_head, "bias", None)

    # ========= NEW fused =========
    _hidden_states, lm_head_weight = lm_head_fake_quantize(self.lm_head, hidden_states\\1)
    _labels = labels if explicit_shift_labels is None else explicit_shift_labels
    torch._dynamo.mark_dynamic(_hidden_states, 1)
    torch._dynamo.mark_dynamic(_labels, _labels.dim() - 1)
    loss = unsloth_fused_ce_loss(
        trainer              = None,
        hidden_states        = _hidden_states,
        lm_head_weight       = lm_head_weight,
        lm_head_bias         = lm_head_bias,
        labels               = _labels,
        mask                 = None,
        n_items              = n_items,
        scaling              = getattr(self, "accelerator_scaler", None),
        target_gb            = None,
        torch_compile        = not UNSLOTH_COMPILE_DISABLE and not lm_head_on_old_cuda_arch(lm_head_weight),
        lm_head_module       = self.lm_head,
        logit_scale_multiply = (\\2) if (\\2) != () else 0,
        logit_scale_divide   = (\\3) if (\\3) != () else 0,
        logit_softcapping    = (\\4) if (\\4) != () else 0,
        shift_labels         = explicit_shift_labels is None,
    )
elif _can_fuse_loss(self.loss_function) and labels is not None and not NOT_RETURN_LOGITS:
    # UNSLOTH_RETURN_LOGITS=1 path. Prepended `logits = self.lm_head(...)`
    # already materialised the full lm_head matmul; apply the captured logit
    # scale/softcap transforms and route loss through self.loss_function on
    # those logits instead of letting unsloth_fused_ce_loss redo the matmul.
    if (\\2) != ():
        logits = logits * (\\2)
    if (\\3) != ():
        logits = logits / (\\3)
    if (\\4) not in (None, (),):
        logits = logits / (\\4)
        logits = torch.tanh(logits)
        logits = logits * (\\4)
    loss = self.loss_function(logits, labels.to(lm_head_weight_meta(self.lm_head).device), vocab_size=\\8, **\\9)
else:
    logits = self.lm_head(lm_head_input(hidden_states\\1, self.lm_head))
    if (\\2) != ():
        logits = logits * (\\2)
    if (\\3) != ():
        logits = logits / (\\3)
    if (\\4) not in (None, (),):
        logits = logits / (\\4)
        logits = torch.tanh(logits)
        logits = logits * (\\4)
    loss = self.loss_function(\\6, \\7.to(lm_head_weight_meta(self.lm_head).device), vocab_size=\\8, **\\9__UNSLOTH_NON_CAUSAL__)
""".replace("__DYNAMO__RECOMPILING__", __DYNAMO__RECOMPILING__)

cross_entropy_find_3 = """
$OUTPUTLOGITS$
$LOGITSCALINGMULTIPLY$
$LOGITSCALINGDIVISION$
$LOGITSOFTCAPPING$
loss = None
if labels is not None:$SPACES$
$UPCASTING$
$LOGITSUPCAST$
$LABELSDEVICE$
$LOGITSHIFTING$
$VLMATTENTIONMASK$
loss_fct = $CROSSENTROPYLOSS$
shift_logits = shift_logits.view(-1, $VOCABSIZE$)
shift_labels = shift_labels.view(-1)###
$LOGITSDEVICE$###
loss = loss_fct(shift_logits, shift_labels)
"""

cross_entropy_replacement_3 = """
NOT_RETURN_LOGITS = os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '0'
RETURN_HIDDEN_STATES = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"

all_locals = locals()
n_items = None
if 'loss_kwargs' in all_locals:
    __kwargs = all_locals['loss_kwargs']
    if type(__kwargs) is dict:
        n_items = __kwargs.get("num_items_in_batch", None)
        if n_items is None: n_items = __kwargs.get("n_items", None)
if n_items is None and 'kwargs' in all_locals:
    __kwargs = all_locals['kwargs']
    if type(__kwargs) is dict:
        n_items = __kwargs.get("num_items_in_batch", None)
        if n_items is None: n_items = __kwargs.get("n_items", None)
if n_items is None:
    all_locals = all_locals.values()
    for __kwargs in all_locals:
        if type(__kwargs) is dict:
            n_items = __kwargs.get("num_items_in_batch", None)
            if n_items is None: n_items = __kwargs.get("n_items", None)
            break
pass

if labels is not None: unsloth_fsdp_unshard(self.lm_head)
requires_grad_ = lm_head_weight_meta(self.lm_head).requires_grad
requires_grad_ = requires_grad_ or lm_head_weight_meta(self.lm_head).dtype == torch.float32

__UNSLOTH_TRAINING_STANCE_MARKER__
if RETURN_HIDDEN_STATES:
    logits = hidden_states\\1
elif labels is None:
    __DYNAMO__RECOMPILING__
    logits = self.lm_head(lm_head_input(hidden_states\\1, self.lm_head))
    # Inference returns these logits to the caller, so they must carry the same
    # scale and softcap transforms the training branches below apply. Leaving
    # them off does not change greedy decoding, since tanh is monotonic, but it
    # does change the distribution: sampling, returned logprobs and any scoring
    # that reads the logits all see uncapped values.
    if (\\2) != ():
        logits = logits * (\\2)
    if (\\3) != ():
        logits = logits / (\\3)
    if (\\4) not in (None, (),):
        logits = logits / (\\4)
        logits = torch.tanh(logits)
        logits = logits * (\\4)
else:
    lm_head_bias   = getattr(self.lm_head, "bias", None)

    # ========= NEW fused =========
    _hidden_states, lm_head_weight = lm_head_fake_quantize(self.lm_head, hidden_states\\1)
    torch._dynamo.mark_dynamic(_hidden_states, 1)
    torch._dynamo.mark_dynamic(labels, 1)
    if attention_mask is not None:
        torch._dynamo.mark_dynamic(attention_mask, 1)
    # Prefix tuning makes the mask longer than the labels; the stock forward keeps its tail.
    _mask = \\6
    if _mask is not None and _mask.shape[-1] > labels.shape[-1]:
        _mask = _mask[..., -labels.shape[-1]:]
    loss = unsloth_fused_ce_loss(
        trainer              = None,
        hidden_states        = _hidden_states,
        lm_head_weight       = lm_head_weight,
        lm_head_bias         = lm_head_bias,
        labels               = labels,
        mask                 = _mask,
        n_items              = n_items,
        scaling              = getattr(self, "accelerator_scaler", None),
        target_gb            = None,
        torch_compile        = not UNSLOTH_COMPILE_DISABLE and not lm_head_on_old_cuda_arch(lm_head_weight),
        lm_head_module       = self.lm_head,
        logit_scale_multiply = (\\2) if (\\2) != () else 0,
        logit_scale_divide   = (\\3) if (\\3) != () else 0,
        logit_softcapping    = (\\4) if (\\4) != () else 0,
    )
""".replace("__DYNAMO__RECOMPILING__", __DYNAMO__RECOMPILING__)

ce_finders = [
    (
        cross_entropy_find_1,
        cross_entropy_replacement_1,
    ),
    (
        cross_entropy_find_2,
        cross_entropy_replacement_2,
    ),
    (
        cross_entropy_find_3,
        cross_entropy_replacement_3,
    ),
]


def _normalize_lm_head_source(forward):
    # `logits = self.lm_head(x) * self.s` on one line (HyperCLOVAX vision) -> two lines.
    forward = re.sub(
        r"^([ \t]+)logits = (self\.lm_head\([^\n]+\)) ([\*/]) (self\.[\w\.]+)[ \t]*$",
        r"\1logits = \2\n\1logits = logits \3 \4",
        forward,
        flags = re.MULTILINE,
    )
    # transformers 4.x CTRL / OpenAI GPT name it `lm_logits`; rename only if `logits` is unused.
    if re.search(r"^[ \t]+lm_logits = self\.lm_head\(", forward, flags = re.MULTILINE) \
            and not re.search(r"(?<![\w.])logits(?![\w=])", forward):
        forward = re.sub(r"\blm_logits\b", "logits", forward)
    # Multi-line masked-shift CE (Qwen2-Audio, Granite Speech) -> pattern 3; needs a local head call.
    if "self.lm_head(" not in forward:
        return forward
    forward = re.sub(
        r"^([ \t]+)loss = loss_fct\(\s*\n\s*shift_logits\.view\(-1, shift_logits\.size\(-1\)\),\s*"
        r"shift_labels\.view\(-1\)(?:\.to\(([^()\n]*)\))?,?\s*\n\s*\)[ \t]*$",
        lambda m: (
            f"{m.group(1)}shift_logits = shift_logits.view(-1, shift_logits.size(-1))\n"
            f"{m.group(1)}shift_labels = shift_labels.view(-1)\n"
            f"{m.group(1)}shift_labels = shift_labels.to({m.group(2) or 'shift_logits.device'})\n"
            f"{m.group(1)}loss = loss_fct(shift_logits, shift_labels)"
        ),
        forward,
        flags = re.MULTILINE,
    )
    return _hoist_head_to_loss_preamble(forward)


def _hoist_head_to_loss_preamble(forward):
    """Hoist head-independent rebinds between the head call and `loss = None` (Qwen2-Audio)."""
    lines = forward.split("\n")
    for i, line in enumerate(lines):
        head = re.match(r"^([ \t]+)logits = self\.lm_head\((.*)\)[ \t]*$", line)
        if head is None:
            continue
        indent, head_names = head.group(1), set(re.findall(r"\b\w+\b", head.group(2)))
        moved, j = [], i + 1
        while j < len(lines):
            current = lines[j]
            if current.strip() == "":
                j += 1
                continue
            if current == f"{indent}loss = None":
                break
            assign = re.match(rf"^{indent}(\w+) = (?!.*\blogits\b)[^\n]+$", current)
            if assign is None or assign.group(1) in head_names or assign.group(1) == "logits":
                moved = None
                break
            moved.append(current)
            j += 1
        if not moved or j == len(lines):
            continue
        rest = [x for x in lines[i + 1:j] if x not in moved]
        return "\n".join(lines[:i] + moved + [line] + rest + lines[j:])
    return forward


def apply_fused_lm_head(forward, module=None):
    # Kept only if it fuses, so unmatched sources come back byte-identical.
    normalized = _normalize_lm_head_source(forward)
    if normalized != forward:
        new_forward, fused = _apply_fused_lm_head(normalized, module)
        if fused:
            return new_forward, fused
    return _apply_fused_lm_head(forward, module)


# Patterns 1 and 3 need these tails; their regex otherwise backtracks for seconds.
_CE_TAIL_VIEW = re.compile(r"(?:shift|flat)_logits = (?:shift|flat)_logits\.view\(-1,")
_CE_TAIL_CALL = re.compile(r"loss = loss_fct\((?:shift|flat)_logits, (?:shift|flat)_labels\)")


def _labels_block_tail(forward, end, indent):
    """Labels-block source after the matched loss call; None if code shares its line."""
    rest = forward[end:]
    newline = rest.find("\n")
    if newline == -1:
        return ""
    if rest[:newline].strip():
        return None
    tail = []
    for line in rest[newline + 1:].split("\n"):
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        tail.append(line)
    return "\n".join(tail).strip("\n")


def _tail_guard(tail):
    """(COND, block) for one `if COND:` tail, ("", "") for none, None if not replayable."""
    if not tail.strip():
        return ("", "")
    block = textwrap.dedent(tail)
    try:
        body = ast.parse(block).body
    except SyntaxError:
        return None
    if not body:
        return ("", "")
    if len(body) == 1 and isinstance(body[0], ast.If) and not body[0].orelse:
        return (ast.unparse(body[0].test), block)
    return None


def _guard_loss_function_replacement(replacement, condition, block):
    """Fused branches skip `condition` (its block reads real logits); RETURN_LOGITS replays it."""
    condition = condition.replace("\\", "\\\\")
    block = block.replace("\\", "\\\\")
    lines = []
    for line in replacement.split("\n"):
        stripped = line.strip()
        indent = line[: len(line) - len(line.lstrip())]
        if stripped.startswith("elif ") and stripped.endswith(
            ("and not requires_grad_:", 'getattr(self.lm_head, "bias", None) is None:', "and NOT_RETURN_LOGITS:")
        ):
            line = f"{line[:-1]} and not ({condition}):"
        lines.append(line)
        if stripped.startswith("loss = self.loss_function(logits, labels.to("):
            lines.extend(indent + x if x.strip() else x for x in block.rstrip("\n").split("\n"))
    return "\n".join(lines)


def _apply_fused_lm_head(forward, module=None):
    # All Unsloth Zoo code licensed under LGPLv3
    UNSLOTH_ENABLE_LOGGING = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"
    # Rewrites below run on a working copy; an unmatched source must come back unchanged.
    original_forward = forward
    for jj, (cross_entropy_find, cross_entropy_replacement) in enumerate(ce_finders):
        cross_entropy_find = (
            cross_entropy_find.strip()
            .replace("*", r"\*")
            .replace("^", r"\^")
            .replace("-", r"\-")
            .replace("_", r"\_")
            .replace(":", r"\:")
            .replace("+", r"\+")
            .replace(".", r"\.")
            .replace(",", r"\,")
            .replace("(", r"\(")
            .replace(")", r"\)")
            .replace("[", r"\[")
            .replace("]", r"\]")
            .replace("\n", r"(?:[\s\n]{0,}(?:\#[^\n]{1,}[\n][\s\n]{1,})?){0,}")
        )

        # Replace $ with anything and % with num_logits_to_keep or .float()
        cross_entropy_find = (
            cross_entropy_find.replace(
                "$INDEXING$", r"([^\n^\)]{0,})\)(?:\.float\(\))?[\n][\s]{0,}"
            )
            .replace("$UPCASTING$", r"(?:\.float\(\))?")
            .replace("$SPACES$", r"[\n]([\s]{1,})(?:\#[^\n]{1,}[\n][\s\n]{1,})?")
            .replace("$LOGITS$", r"(logits=logits|logits)")
            .replace("$LABELS$", r"(labels=labels|labels)")
            .replace(
                "$VOCABSIZE$",
                r"(?:vocab_size\=)?"
                r"("
                r"self\.config\.vocab_size|"
                r"self\.vocab_size|"
                r"self\.config\.vocab_size|"
                r"self\.config\.text_config\.vocab_size|"
                r"self\.config\.get_text_config\(\)\.vocab_size|"
                r"shift\_logits\.size\(\-1\)"
                ")",
            )
            # Any kwargs name (transformers 5.17 renamed gemma3's to `lm_kwargs`); may sit on its own line.
            .replace("$KWARGS$", r"(?:,[\s\n]{0,}\*\*([A-Za-z_]\w*))?")
            .replace("$LOGITSUPCAST$", r"(?:logits = logits\.float\(\))?")
            .replace("$LABELSDEVICE$", r"(?:labels = labels\.to\([^\)]{1,}\))?")
            .replace(
                "$LOGITSCALINGMULTIPLY$",
                r"(?:[\n\s]{0,}logits = logits \* (self\.[^ \n]{1,})[^\n]{0,})?###",
            )
            .replace(
                "$LOGITSCALINGDIVISION$",
                r"(?:[\n\s]{0,}logits = logits \/ ((?:getattr\()?self\.[^ \n]{1,})[^\n]{0,})?###",
            )
            .replace(
                "$LOGITSOFTCAPPING$",
                # `getattr(self...` is the space-free form fixup_fused_lm_head gives PaliGemma's softcap.
                r"(?:[\n\s]{0,}(?:if (?:getattr\()?self\.[^\n\s]{1,} is not None:\n)?"
                r"[\s\n]{0,}logits = logits \/ ((?:getattr\()?self\.[^ \n]{1,})\n"
                r"[\s\n]{0,}logits = torch\.tanh\(logits\)\n"
                r"[\s\n]{0,}logits = logits \* (?:getattr\()?self\.[^ \n]{1,}\n)?",
            )
            .replace(
                "$CROSSENTROPYLOSS$",
                r"(?:CrossEntropyLoss\(\)|"
                r"nn\.CrossEntropyLoss\(\)|"
                r"torch\.nn\.CrossEntropyLoss\(\)"
                r")",
            )
            .replace(
                r"$VLMATTENTIONMASK$",
                r"(?:"
                r"(?:"
                r"shift_logits = logits\[\.\.\.\, :-1, :\]$CONTIGUOUS$"
                r"shift_labels = labels\[\.\.\.\, 1:\]$CONTIGUOUS$"
                r")?"
                r"if ([a-zA-Z\_]{1,}_mask) is not None:###"
                r"shift_attention_mask = @@@###"
                r"shift_logits = @@@###"
                r"shift_labels = @@@###"
                r"else:###"
                r"shift_logits = [^\n]{1,}###"
                r"shift_labels = [^\n]{1,}###"
                r")?",
            )
            .replace(
                r"$LOGITSHIFTING$",
                r"(?:"
                r"shift_logits = logits\[\.\.\.\, :-1, :\]$CONTIGUOUS$###"
                r"shift_labels = labels\[\.\.\.\, 1:\]$CONTIGUOUS$###"
                r")?",
            )
            .replace(
                r"$LOGITSDEVICE$",
                r"(?:"
                r"\.to\([^\)]{1,}\)|shift_labels = shift_labels\.to\([^\)]{1,}\)"
                r")",
            )
            .replace(
                r"$OUTPUTLOGITS$",
                r"(?:"
                r"logits = outputs\.logits|"
                r"logits = self\.lm_head\(hidden_states\)|"
                r"logits = self\.lm_head\(hidden_states$INDEXING$"
                r")",
            )
            .replace("$INDEXING$", r"([^\n^\)]{0,})\)(?:\.float\(\))?[\n][\s]{0,}")
            .replace(r"shift_", r"(?:shift_|flat_)")
            .replace("$CONTIGUOUS$", r"(?:\.contiguous\(\))?")
            .replace(r"shift\_", r"(?:shift\_|flat\_)")
            .replace(r"###", r"(?:[\s\n]{0,}(?:\#[^\n]{1,}[\n][\s\n]{1,})?){0,}")
            .replace(r"@@@", r"[^\[]{1,}\[[^\]]{1,}\][^\n]{0,}\n")
            .replace(r"$EMPTY$", r"()")
            .replace(r"$NEWLINES$", r"[\s\n]{0,}")
        )

        # print(cross_entropy_find)
        cross_entropy_replacement = cross_entropy_replacement.replace(
            "$KWARGS$", "locals().get('loss_kwargs', {}) or locals().get('kwargs', {})"
        )

        # Idefics-style loss rewrite. Anchor to start-of-line and capture
        # leading whitespace so the match doesn't fire inside e.g.
        # `lm_loss = loss_fct(...)` and so emitted lines inherit the
        # surrounding indent.
        forward = re.sub(
            r"^([ \t]+)loss = loss_fct\("
            r"shift_logits\.view\(-1, shift_logits\.size\(-1\)\), "
            r"shift_labels\.view\(-1\)\)$",
            lambda m: (
                f"{m.group(1)}shift_logits = shift_logits.view(-1, shift_logits.size(-1))\n"
                f"{m.group(1)}shift_labels = shift_labels.view(-1)\n"
                f"{m.group(1)}shift_labels = shift_labels.to(shift_logits.device)\n"
                f"{m.group(1)}loss = loss_fct(shift_logits, shift_labels)"
            ),
            forward,
            flags=re.MULTILINE,
        )

        # Find matches
        if r"loss\_function" in cross_entropy_find and "loss_function" not in forward:
            if UNSLOTH_ENABLE_LOGGING:
                print(
                    f"(1) Unsloth skipping patching fast linear cross entropy for {module}"
                )
            continue
        elif r"loss\_function" not in cross_entropy_find and "loss_function" in forward:
            if UNSLOTH_ENABLE_LOGGING:
                print(
                    f"(2) Unsloth skipping patching fast linear cross entropy for {module}"
                )
            continue
        elif (
            "CrossEntropyLoss" not in cross_entropy_find
            and "CrossEntropyLoss" in forward
        ):
            if UNSLOTH_ENABLE_LOGGING:
                print(
                    f"(3) Unsloth skipping patching fast linear cross entropy for {module}"
                )
            continue
        elif (
            "CrossEntropyLoss" in cross_entropy_find
            and "CrossEntropyLoss" not in forward
        ):
            if UNSLOTH_ENABLE_LOGGING:
                print(
                    f"(4) Unsloth skipping patching fast linear cross entropy for {module}"
                )
            continue
        if "CrossEntropyLoss" in cross_entropy_find and not (
            _CE_TAIL_VIEW.search(forward) and _CE_TAIL_CALL.search(forward)
        ):
            continue
        try:
            finder = regex.findall(
                cross_entropy_find,
                forward,
                flags=regex.DOTALL | regex.MULTILINE,
                timeout=1,
            )
        except TimeoutError:
            if UNSLOTH_ENABLE_LOGGING:
                print(
                    f"Unsloth: fast linear cross entropy pattern {jj + 1}/3 timed out for {module}"
                )
            continue
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                print(
                    f"Unsloth failed patching fast linear cross entropy with error: {str(e)}"
                )
            continue
        if len(finder) == 0:
            continue
        if UNSLOTH_ENABLE_LOGGING:
            print(
                f"[{jj + 1}/3 pattern] Successfully patched fast linear cross entropy for {module}"
            )
        pass
        # print(forward)

        spaces = finder[0][4]
        if spaces.count(" ") != len(spaces):
            spaces = finder[0][3]
        replacement = cross_entropy_replacement.strip().split("\n")
        replacement = "\n".join((len(spaces) - 4) * " " + x for x in replacement)
        # A consumed `logits = logits.float()` (transformers 4.x Granite MoE) must still reach the
        # unfused loss_function calls, which also return those logits.
        try:
            matched = regex.search(
                cross_entropy_find, forward, flags = regex.DOTALL | regex.MULTILINE, timeout = 1,
            )
        except Exception:
            continue
        if matched is None:
            continue
        # Labels-block statements after the loss call only reach the unfused `else` (Bamba z-loss).
        guard = _labels_block_tail(forward, matched.end(), len(spaces))
        guard = None if guard is None else _tail_guard(guard)
        if guard is None or (guard[0] and r"loss\_function" not in cross_entropy_find):
            continue
        if guard[0]:
            replacement = _guard_loss_function_replacement(replacement, *guard)
        if r"loss\_function" in cross_entropy_find:
            if "logits = logits.float()" in matched.group(0):
                replacement = re.sub(
                    r"^([ \t]*)(loss = self\.loss_function\()",
                    r"\1logits = logits.float()\n\1\2",
                    replacement,
                    flags = re.MULTILINE,
                )
        if "slice_indices" in forward:
            replacement = (
                "logits = self.lm_head(lm_head_input(hidden_states[:, slice_indices, :], self.lm_head)) if os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '1' else EMPTY_LOGITS\n"
                + (len(spaces) - 4) * " "
                + "loss = None\n"
                + replacement
                + "\n"
            )
        else:
            replacement = (
                "logits = self.lm_head(lm_head_input(hidden_states, self.lm_head)) if os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '1' else EMPTY_LOGITS\n"
                + (len(spaces) - 4) * " "
                + "loss = None\n"
                + replacement
                + "\n"
            )
        try:
            forward = regex.sub(
                cross_entropy_find,
                replacement,
                forward,
                flags=regex.DOTALL | regex.MULTILINE,
            )
        except:
            continue
        # Return logits back
        if "logits = outputs.logits" in cross_entropy_find:
            forward = forward.replace(
                "logits = self.lm_head(lm_head_input(hidden_states[:, slice_indices, :], self.lm_head)) if os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '1' else EMPTY_LOGITS",
                "logits = outputs.logits",
            )
            forward = forward.replace(
                "logits = self.lm_head(lm_head_input(hidden_states, self.lm_head)) if os.environ.get('UNSLOTH_RETURN_LOGITS', '0') == '1' else EMPTY_LOGITS",
                "logits = outputs.logits",
            )
        # Fix vocab_size = (vocab_size=
        forward = regex.sub(
            r"vocab_size[ ]{0,}=[ ]{0,}\(vocab_size[ ]{0,}=",
            "vocab_size = (",
            forward,
        )
        # Stock call took no kwargs: the fallbacks get the count too, but only for a loss that accepts it.
        forward = forward.replace(
            ", **__UNSLOTH_NON_CAUSAL__)",
            ", **unsloth_loss_count_kwargs(self.loss_function, n_items))",
        )
        forward = forward.replace("__UNSLOTH_NON_CAUSAL__)", ")")
        forward = forward.replace(", **)", ", **unsloth_loss_count_kwargs(self.loss_function, n_items))")
        forward = forward.replace(",**)", ", **unsloth_loss_count_kwargs(self.loss_function, n_items))")
        forward = forward.replace(",** )", ", **unsloth_loss_count_kwargs(self.loss_function, n_items))")
        forward = _place_training_stance(forward)
        # print(forward)
        return forward, True
    pass
    return original_forward, False


pass


def test_apply_fused_lm_head():
    import inspect

    forwards = []
    from transformers.models.qwen2_vl.modeling_qwen2_vl import (
        Qwen2VLForConditionalGeneration,
    )

    forwards.append(Qwen2VLForConditionalGeneration)
    from transformers.models.granite.modeling_granite import GraniteForCausalLM

    forwards.append(GraniteForCausalLM)
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridForCausalLM

    forwards.append(GraniteMoeHybridForCausalLM)
    from transformers.models.gemma2.modeling_gemma2 import Gemma2ForCausalLM

    forwards.append(Gemma2ForCausalLM)
    from transformers.models.cohere.modeling_cohere import CohereForCausalLM

    forwards.append(CohereForCausalLM)
    from transformers.models.gemma.modeling_gemma import GemmaForCausalLM

    forwards.append(GemmaForCausalLM)
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    forwards.append(LlamaForCausalLM)
    from transformers.models.mistral.modeling_mistral import MistralForCausalLM

    forwards.append(MistralForCausalLM)
    from transformers.models.paligemma.modeling_paligemma import (
        PaliGemmaForConditionalGeneration,
    )

    forwards.append(PaliGemmaForConditionalGeneration)
    from transformers.models.idefics.modeling_idefics import IdeficsForVisionText2Text

    forwards.append(IdeficsForVisionText2Text)
    from transformers.models.idefics3.modeling_idefics3 import (
        Idefics3ForConditionalGeneration,
    )

    forwards.append(Idefics3ForConditionalGeneration)
    from transformers.models.mistral3.modeling_mistral3 import (
        Mistral3ForConditionalGeneration,
    )

    forwards.append(Mistral3ForConditionalGeneration)
    from transformers.models.mllama.modeling_mllama import (
        MllamaForConditionalGeneration,
    )

    forwards.append(MllamaForConditionalGeneration)
    from transformers.models.mllama.modeling_mllama import MllamaForCausalLM

    forwards.append(MllamaForCausalLM)
    from transformers.models.llama4.modeling_llama4 import Llama4ForCausalLM

    forwards.append(Llama4ForCausalLM)
    from transformers.models.llama4.modeling_llama4 import (
        Llama4ForConditionalGeneration,
    )

    forwards.append(Llama4ForConditionalGeneration)
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    forwards.append(Qwen3ForCausalLM)
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLForConditionalGeneration,
    )

    forwards.append(Qwen2_5_VLForConditionalGeneration)
    from transformers.models.gemma3.modeling_gemma3 import (
        Gemma3ForConditionalGeneration,
    )

    forwards.append(Gemma3ForConditionalGeneration)
    forwards = [
        (
            f.__name__,
            inspect.getsource(f.forward),
        )
        for f in forwards
    ]
    for name, forward in forwards:
        forward, _ = apply_fused_lm_head(forward, name)
        if "NOT_RETURN_LOGITS" not in forward:
            print(f"Failed patching fast CE forward for {name}")
        if "loss = outputs.loss" in forward:
            print(
                f"Failed patching fast CE forward for {name} since `loss = outputs.loss` exists"
            )


pass


# Fix attention_mask not masking out labels for VLMs
def apply_mask_attention_mask_out(source):
    if not len(
        re.findall(r"attention_mask[\s]{0,}\=attention_mask[\s]{0,}\,\n", source)
    ):
        return source
    if not len(re.findall(r"labels[\s]{0,}\=labels[\s]{0,}\,\n", source)):
        return source
    if "ForConditionalGeneration" in source:
        source = re.sub(
            r"labels[\s]{0,}\=labels[\s]{0,}\,\n",
            "labels=mask_attention_mask_out(labels = labels, attention_mask = attention_mask),\n",
            source,
        )
    return source


pass


# Patch remaining functions
def convert_attention_masks_to_bool(module, old_source):
    # All Unsloth Zoo code licensed under LGPLv3
    source = re.sub(r"\([\s]{0,}", "(", old_source)
    source = re.sub(r"[\s]{0,}\)", ")", source)
    all_splits = source.strip().split("\n")
    splits = all_splits[-1].strip()
    if "return" not in splits:
        return old_source
    # Skip returns whose body contains parens. The findall regex below
    # cannot parse nested parens and would produce an unbalanced rewrite.
    return_body = splits[len("return"):].strip()
    if "(" in return_body:
        return old_source
    vars = re.findall(r"return[\s]{1,}(?:([^\,]{1,})\,[\s]{0,}){0,}([^\s]{1,})", splits)
    if len(vars) != 1:
        return old_source
    vars = vars[0]

    good_vars = []
    for var in vars:
        for split in all_splits:
            if re.search(re.escape(var) + ".+?" + r"torch\.finfo\(.+?\)\.min", split):
                good_vars.append(var)
    pass
    if len(good_vars) == 0:
        return old_source
    good_vars = set(good_vars)
    final = all_splits[-1]
    for var in good_vars:
        if len(var) == 0:
            continue
        final = final.replace(var, var + f"!=torch.finfo({var}.dtype).min")
    pass
    all_splits[-1] = final
    new_source = "\n".join(all_splits)
    print(f"Unsloth: Boolean mask for {module}")
    return new_source


pass


# We need to manually replace some items
# For example HF 4.53.1 breaks Qwen2VL since None wasn't provided
#
# patch_gradient_checkpointing() below rewrites `hidden_states = blk(...)` into
# a `self._gradient_checkpointing_func(blk.__call__, ...)` call, and on the way
# it demotes every `arg=arg` keyword to a positional (the
# `re.sub(r"([^\s]{1,})[\s]?\=[\s]?\1", ...)` a few lines further down). So the
# rewritten argument list has to line up positionally with the vision block's
# own signature, and anything the block only accepts through **kwargs has to
# stay a keyword.
#
# transformers <= 4.57 spells the block as
#   Qwen2VLVisionBlock.forward(self, hidden_states, cu_seqlens,
#                              rotary_pos_emb=None, position_embeddings=None,
#                              **kwargs)
# while the caller passes only cu_seqlens + position_embeddings, so
# `rotary_pos_emb=rotary_pos_emb` is injected to fill the third positional slot
# (that is the "missing None" HF 4.53.1 broke).
#
# transformers >= 5.0 dropped `rotary_pos_emb` from the block signature
#   Qwen2VLVisionBlock.forward(self, hidden_states, cu_seqlens,
#                              position_embeddings=None, **kwargs)
# and added `max_seqlen=max_seqlen` to the call site (transformers 5.x moved the
# cu_seqlens/max_seqlen computation into get_vision_attention_seqlens()).
# `max_seqlen` is NOT a named parameter of the block - it only rides in through
# **kwargs - so it cannot be demoted to a positional, and it must not be left as
# a bare keyword either: in the rewritten call everything after the callable is
# handed to `self._gradient_checkpointing_func`, not to the block. That function
# is not necessarily Unsloth's. It is whatever transformers installed, i.e. very
# often plain `torch.utils.checkpoint.checkpoint` (or a `functools.partial` of
# it), which raises `ValueError: Unexpected keyword arguments: max_seqlen` under
# `use_reentrant = True`. Unsloth's own `unsloth_checkpoint` raises the same way.
#
# So the 5.x entry drops `max_seqlen` from the positional argument list and asks
# for it back as a *bound* keyword via the optional third element of the entry.
# `patch_gradient_checkpointing()` then emits
#   self._gradient_checkpointing_func(
#       functools.partial(blk.__call__, max_seqlen = max_seqlen), ...)
# in the checkpointed branch and `blk(..., max_seqlen = max_seqlen)` in the else
# branch. The same reasoning applies to the `**kwargs` expansion the call site
# already had on EVERY version, 4.x included: it is a keyword expansion, so it
# is moved out of the argument list and into the same partial. It looks harmless
# only because it is usually empty; `output_hidden_states = True` reaches the
# vision tower's **kwargs on transformers 5.x and is enough to trip the same
# `Unexpected keyword arguments` error.
# Binding into the callable is exactly what transformers itself does in
# `GradientCheckpointingLayer.__call__`, so it works with every checkpoint
# implementation - reentrant or not, Unsloth's or torch's - and the value still
# reaches the block on both branches.
#
# (Were the keyword dropped instead, `VisionAttention.forward` would recompute it
# via get_max_seqlen(cu_seqlens, self.config, kwargs = {"max_seqlen": max_seqlen})
# and return the same number, so nothing breaks - but that costs a
# `.max().item()` device sync per vision layer under flash attention, which is
# why the keyword is preserved instead.)
#
# Order matters: the 5.x entries must stay AFTER the 4.x ones. The 5.x
# replacement is textually the 4.x call, and the replacement list is applied in a
# single pass, so entry 0 (which would inject `rotary_pos_emb` that 5.x blocks no
# longer accept) has already run by the time this fires.
#
# Ordering alone is not enough, though, and that is what the optional FOURTH
# element is for. transformers 5.10 - 5.14 spell the call site exactly like
# 4.53.0 - 5.9 while the block has already lost `rotary_pos_emb`, so entry 0
# matched on its own and produced
#   TypeError: Qwen2VLVisionBlock.forward() takes from 3 to 4 positional
#   arguments but 5 were given
# Entries that inject a parameter therefore declare it, and
# _replacement_fits_the_layer() checks it against the real block signature
# before the entry is allowed to fire.
#
# There is deliberately no 5.x + `attention_mask` entry. The `attention_mask=`
# spelling only ever existed in transformers 4.53.x (where the block named it as
# its fifth positional parameter, which is why the 4.x entry below demotes it);
# it was gone by 4.54 and no 5.x release pairs it with `max_seqlen`. In 5.x the
# vision attention has no `attention_mask` parameter at all and passes
# `attention_mask = None` to the attention interface itself, so any guessed
# rewrite would be untestable and wrong either way.
custom_gradient_checkpointing_replacements = [
    (
        """hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )""",
        """hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb=rotary_pos_emb,
                position_embeddings=position_embeddings,
                **kwargs,
            )""",
        None,
        # transformers 5.10 - 5.14 spell the call site exactly like 4.53.0 - 5.9
        # but dropped rotary_pos_emb from the block, so this entry must only
        # fire while the block still takes it. See _replacement_fits_the_layer.
        ("rotary_pos_emb",),
    ),
    (
        """hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                **kwargs,
            )""",
        """hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb=rotary_pos_emb,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                **kwargs,
            )""",
        None,
        ("rotary_pos_emb",),
    ),
    # transformers >= 5.0 spelling: max_seqlen leaves the positional args and returns as a keyword
    # bound into the checkpointed callable; must stay after the 4.x entries.
    (
        """hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                **kwargs,
            )""",
        """hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )""",
        ("max_seqlen",),
    ),
]
replace_gradient_checkpointing = """
for LAYER in MODULELIST_ITEM:
$if self.gradient_checkpointing and self.training:
$    hidden_states = self._gradient_checkpointing_func(
$        LAYER.__call__, ARGS
$    )
$else:
$    hidden_states = LAYER(ARGS)
"""


def _bound_keywords_of_replacement(replacement):
    """Optional third element of a ``custom_gradient_checkpointing_replacements``
    entry: keyword arguments the rewritten call must keep as keywords.

    They cannot travel in ``ARGS`` - everything there is forwarded to
    ``self._gradient_checkpointing_func``, which is frequently plain
    ``torch.utils.checkpoint.checkpoint`` and rejects unknown keywords. They are
    bound into the checkpointed callable instead, the way
    ``transformers.modeling_layers.GradientCheckpointingLayer.__call__`` does it.

    Accepts a mapping ``{keyword: expression}`` or a plain sequence of names
    (shorthand for ``{name: name}``). A 2-tuple entry declares none, so every
    pre-existing entry keeps behaving exactly as before.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if len(replacement) <= 2:
        return {}
    extra = replacement[2]
    if extra is None:
        return {}
    if isinstance(extra, dict):
        return dict(extra)
    return {name: name for name in extra}


def _modulelist_layer_class(source, init, modulelist_item):
    """The class the ``nn.ModuleList`` is filled with, or ``None``.

    ``self.blocks = nn.ModuleList([Qwen2VLVisionBlock(config) for _ in ...])``
    names it, and it is defined in the same module as ``source``. Returned so a
    replacement entry can be checked against the signature it is rewriting the
    call for, instead of trusting the call site's spelling alone.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    match = re.search(
        re.escape(modulelist_item)
        + r"[\s]*\=[\s]*.*?nn\.ModuleList\([\s]*\[?[\s]*([A-Za-z_][A-Za-z_0-9]*)[\s]*\(",
        init, flags = re.DOTALL,
    )
    if match is None:
        return None
    return getattr(
        sys.modules.get(getattr(source, "__module__", None), None),
        match.group(1), None,
    )


def _replacement_fits_the_layer(replacement, layer_class):
    """Optional 4th element: parameter names the layer's ``forward`` must have
    for the replacement to be correct.

    Two different transformers generations can spell the call site IDENTICALLY
    and still need different rewrites. transformers 4.53.0 - 5.9 and 5.10 - 5.14
    both write

        hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens,
                            position_embeddings=position_embeddings, **kwargs)

    but 5.10 dropped ``rotary_pos_emb`` from ``Qwen2VLVisionBlock.forward``. The
    entry that re-injects ``rotary_pos_emb`` (needed on <= 5.9, where the block
    still takes it as its third positional and the un-rewritten call relies on
    keyword binding) therefore has to be skipped on >= 5.10, where injecting it
    hands the block one positional too many:
    ``TypeError: Qwen2VLVisionBlock.forward() takes from 3 to 4 positional
    arguments but 5 were given``. On >= 5.10 no entry is needed at all - the
    generic ``arg=arg`` demotion already produces a call the block accepts.

    Unresolvable layer / signature means "behave exactly as before".
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if len(replacement) <= 3:
        return True
    required = replacement[3]
    if not required:
        return True
    if layer_class is None:
        return True
    try:
        parameters = inspect.signature(layer_class.forward).parameters
    except (TypeError, ValueError):
        return True
    return all(name in parameters for name in required)


def patch_gradient_checkpointing(module, source):
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        init = inspect.getsource(source.__init__)
    except:
        return None
    if "nn.ModuleList" not in init:
        return None
    try:
        forward = inspect.getsource(source.forward)
    except:
        return None
    if "_gradient_checkpointing_func" in forward:
        return None

    # No gradient checkpointing?
    modulelist_items = re.findall(r"(self\.[^\s]{1,}) = .*?nn\.ModuleList\(", init)
    if len(modulelist_items) != 1:
        return None
    modulelist_item = modulelist_items[0]

    # Fix Qwen2 missing None for gradient checkpointing
    layer_class = _modulelist_layer_class(source, init, modulelist_item)
    bound_keywords = {}
    for replacement in custom_gradient_checkpointing_replacements:
        custom_find, custom_replace = replacement[0], replacement[1]
        if custom_find not in forward:
            continue
        if not _replacement_fits_the_layer(replacement, layer_class):
            continue
        forward = forward.replace(custom_find, custom_replace)
        bound_keywords.update(_bound_keywords_of_replacement(replacement))
    pass

    # Check in forward source
    finder = (
        r"for ([^\s]{1,}) in "
        + modulelist_item
        + r"\:[\n]"
        + r"([\s]{4,})hidden_states = \1\(([^\)]{1,})\)"
    )
    find = re.findall(finder, forward)
    if len(find) == 0:
        print(f"Unsloth: Failed patching {module} with gradient checkpointing")
        return None
    pass

    layer, spaces, args = find[0]
    match = re.search(finder, forward)
    if match is None: return None
    span = match.span(0)
    replacer = replace_gradient_checkpointing.strip()

    # Gradient checkpointing calling must remove arg=arg convention
    args = re.sub(r"([^\s]{1,})[\s]?\=[\s]?\1", r"\1", args)

    # Everything left in `ARGS` is forwarded verbatim to
    # `self._gradient_checkpointing_func`, which is frequently plain
    # `torch.utils.checkpoint.checkpoint`. Positionals are fine there - that is
    # exactly what checkpointing is for - but KEYWORDS are not: reentrant
    # `torch.utils.checkpoint.checkpoint` raises `Unexpected keyword arguments`
    # on anything it does not recognise, and Unsloth's own reentrant shims can
    # only forward positionals. So every keyword has to be bound into the
    # checkpointed callable instead, the way
    # `transformers.modeling_layers.GradientCheckpointingLayer.__call__` does
    # it upstream.
    #
    # Two sources of keywords:
    #   1. `bound_keywords` - declared by a replacement entry (Qwen2-VL's
    #      `max_seqlen`, which the 5.x block only accepts through **kwargs).
    #   2. A `**kwargs` expansion the upstream call site already had. This one
    #      is the layer's own runtime keywords; leaving it in `ARGS` hands them
    #      to the checkpoint function. Empty at runtime it looks harmless, which
    #      is why it survived - `output_hidden_states = True` on transformers
    #      5.x is enough to make it non-empty and blow up.
    # The `else` branch calls the layer directly, so there they all stay
    # ordinary keywords and `ARGS` is used unchanged.
    star_kwargs = re.findall(r"\*\*[\s]*([A-Za-z_][A-Za-z_0-9]*)", args)
    checkpoint_args = args
    if star_kwargs:
        checkpoint_args = re.sub(
            r"\*\*[\s]*[A-Za-z_][A-Za-z_0-9]*[\s]*\,?", "", args
        )
    partial_keywords = [
        f"{name} = {value}" for name, value in bound_keywords.items()
    ] + [f"**{name}" for name in star_kwargs]

    if partial_keywords:
        replacer = replacer.replace(
            "LAYER.__call__, ARGS",
            "functools.partial(LAYER.__call__, "
            + ", ".join(partial_keywords)
            + "), " + checkpoint_args,
        )
    pass

    if bound_keywords:
        keywords = ", ".join(
            f"{name} = {value}" for name, value in bound_keywords.items()
        )
        args_with_keywords = args.rstrip()
        if args_with_keywords.strip() == "":
            args_with_keywords = keywords
        else:
            if not args_with_keywords.endswith(","):
                args_with_keywords += ","
            args_with_keywords += " " + keywords
        replacer = replacer.replace(
            "hidden_states = LAYER(ARGS)",
            "hidden_states = LAYER(" + args_with_keywords + ")",
        )
    pass

    replacer = (
        replacer.replace("LAYER", layer)
        .replace("MODULELIST_ITEM", modulelist_item)
        .replace("ARGS", args)
        .replace("$", spaces)
    )
    forward = forward.replace(forward[span[0] : span[1]], replacer)

    # Confirm no equal signs seen - might be "attention_mask=causal_mask_mapping" vs "attention_mask=attention_mask"
    if "=" in args:
        return None
    # Also fix init
    spaces = init.find("def")
    init = init + "\n" + (spaces + 4) * " " + "self.gradient_checkpointing = False\n\n"

    return init, forward


pass


def strip_kw_from_module_calls(src: str, modulelist_item: str) -> str:
    for_pattern = re.compile(
        rf"for (?:[^\s,]+,\s*)?(?P<layer>\w+)\s+in\s+"
        rf"(?:enumerate\({re.escape(modulelist_item)}\)|{re.escape(modulelist_item)})\s*:",
        re.MULTILINE,
    )
    layer_vars = {m.group("layer") for m in for_pattern.finditer(src)}
    if not layer_vars:
        return src

    kw_at_start_pattern = re.compile(
        r"(^|,)(\s*)([A-Za-z_]\w*)\s*=\s*",
        re.MULTILINE,
    )

    def strip_kw_names(args: str) -> str:
        return kw_at_start_pattern.sub(r"\1\2", args)

    for layer in layer_vars:
        call_pattern = re.compile(
            rf"""
            (^[ \t]+)
            (\w+)\s*=\s*
            {re.escape(layer)}
            \(
                (
                    [^)]*?
                )
            \)
            """,
            re.MULTILINE | re.DOTALL | re.VERBOSE,
        )

        def replace_call(m: re.Match) -> str:
            indent, outvar, args = m.group(1), m.group(2), m.group(3)
            new_args = strip_kw_names(args)
            return f"{indent}{outvar} = {layer}({new_args})"

        src = call_pattern.sub(replace_call, src)

    return src


def patch_gradient_checkpointing_layer_caller(module, source):
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        init = inspect.getsource(source.__init__)
    except:
        return None
    if "nn.ModuleList" not in init:
        return None
    try:
        forward = inspect.getsource(source.forward)
    except:
        return None
    if "_gradient_checkpointing_func" in forward:
        return None

    modulelist_items = re.findall(r"(self\.[^\s]{1,}) = .*?nn\.ModuleList\(", init)
    if len(modulelist_items) != 1:
        return None
    modulelist_item = modulelist_items[0]

    forward = strip_kw_from_module_calls(forward, modulelist_item)
    spaces = init.find("def")
    if "self.gradient_checkpointing =" not in init:
        init = (
            init + "\n" + (spaces + 4) * " " + "self.gradient_checkpointing = False\n\n"
        )

    return init, forward


pass

DTYPE_MISMATCH_FIND = """
attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
attention_mask_tensor = (1.0 - attention_mask_tensor).int()
"""

DTYPE_MISMATCH_REPLACE = """
if attention_mask_tensor.dtype == torch.bool:
    attention_mask_tensor = attention_mask_tensor.int()
elif torch.is_floating_point(attention_mask_tensor):
    attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
    attention_mask_tensor = (1.0 - attention_mask_tensor).int()
"""


def patch_finfo_attention_mask_dtype_mismatch(module, source):
    try:
        old_block = textwrap.dedent(DTYPE_MISMATCH_FIND).strip()
        new_block = textwrap.dedent(DTYPE_MISMATCH_REPLACE).strip()
        if not old_block or not new_block:
            return source

        first_line = old_block.split("\n")[0]
        if not first_line:
            return source

        for line in source.split("\n"):
            if first_line in line:
                indent = line[: len(line) - len(line.lstrip())]
                break
        else:
            return source

        indented_old = textwrap.indent(old_block, indent)
        indented_new = textwrap.indent(new_block, indent)

        return source.replace(indented_old, indented_new)
    except:
        return source


pass

MOE_ROUTING_WEIGHTS_CAST_PATTERN = (
    r"(\brouting_weights\s*=\s*routing_weights\.to\(\s*)hidden_states(\.dtype\s*\))"
)
MOE_ROUTING_WEIGHTS_CAST_REPLACE = r"\1router_logits\2"

# Forwards-compat secondary regex for the MoE routing-weights dtype cast.
#
# The legacy pattern only catches the EXACT form
# `routing_weights = routing_weights.to(hidden_states.dtype)` -- still
# present on mixtral / qwen2_moe / qwen3_moe in transformers 4.57.x.
#
# Newer MoE rewrites (gpt_oss, deepseek_v3, prospective 5.x shapes) may
# either drop the explicit cast entirely (no bug -> no fix needed, both
# regexes silently no-op) or rewrite it as a self-assignment with
# whitespace / line-break variation, or as `routing_weights = routing_weights.to(self.<something>.dtype)`.
# This secondary pattern is strictly broader on whitespace and tolerates
# an intermediate attribute chain on the .to() argument, so any future
# variant of "cast routing_weights to a tensor's dtype before re-using
# it" is still caught. The replacement preserves the original semantics:
# route the cast through router_logits so the higher-precision router
# graph dtype is preserved.
MOE_ROUTING_WEIGHTS_CAST_PATTERN_NEW = (
    r"(\brouting_weights\s*=\s*routing_weights\.to\(\s*)"
    r"(?:hidden_states|self\.[A-Za-z_]\w*|inputs?_dtype)"
    r"(\.dtype\s*\))"
)
MOE_ROUTING_WEIGHTS_CAST_REPLACE_NEW = r"\1router_logits\2"


def patch_moe_routing_weights_cast(
    module_cls: Any, source: str
) -> Tuple[str, Dict[str, str]]:
    new_route_sources = {}
    for method_name, obj in module_cls.__dict__.items():
        if isinstance(obj, (staticmethod, classmethod)):
            func = obj.__func__
        elif isinstance(obj, types.FunctionType):
            func = obj
        else:
            continue

        new_route_source = inspect.getsource(func)
        # Try the legacy pattern first; if it didn't match, fall through
        # to the broader forwards-compat pattern. Either pattern firing
        # produces the same router_logits-routed replacement, so the two
        # are equivalent on the source after one of them matches; we
        # never apply both in sequence (the new pattern's match space is
        # a strict superset of the legacy pattern's).
        new_route_source, replaced_count = re.subn(
            MOE_ROUTING_WEIGHTS_CAST_PATTERN,
            MOE_ROUTING_WEIGHTS_CAST_REPLACE,
            new_route_source,
        )
        if replaced_count == 0:
            new_route_source, replaced_count = re.subn(
                MOE_ROUTING_WEIGHTS_CAST_PATTERN_NEW,
                MOE_ROUTING_WEIGHTS_CAST_REPLACE_NEW,
                new_route_source,
            )
        if replaced_count > 0:
            new_route_sources[method_name] = new_route_source

    # Same two-stage strategy for the bulk class source: legacy first,
    # forwards-compat as fallback. If neither pattern matches (the cast
    # was dropped upstream entirely), we return the source unchanged,
    # which is the desired no-op behaviour.
    new_source, n_legacy = re.subn(
        MOE_ROUTING_WEIGHTS_CAST_PATTERN,
        MOE_ROUTING_WEIGHTS_CAST_REPLACE,
        source,
    )
    if n_legacy == 0:
        new_source, _ = re.subn(
            MOE_ROUTING_WEIGHTS_CAST_PATTERN_NEW,
            MOE_ROUTING_WEIGHTS_CAST_REPLACE_NEW,
            source,
        )
    return new_source, new_route_sources


pass

# Torch.compiling makes things slower - rather just leave it as addmm
COMPILED_LORA_FORWARD = """
torch_addmm = torch.addmm
torch_add   = torch.add
torch_is_compiling = torch.compiler.is_compiling
# torch 2.8 / 2.9 inductor miscompiles addmm(alpha = scaling, beta = 1) traced inside a
# compiled block (e.g. the VLM decoder MLP), forward and backward; fixed in 2.10 (unsloth#3271).
torch_lora_no_compiled_addmm = tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10)
# ROCm gfx12: the A / B weight gradients contract over tokens; pad that GEMM's K tail (rocm_gemm_ktail.py).
# Empty (and so never taken, with no guard on x) everywhere else.
from unsloth_zoo.rocm_gemm_ktail import (
    KTAIL_DEVICES as torch_lora_ktail_devices,
    KTAIL_FORCE as torch_lora_ktail_force,
    ktail_pad as torch_lora_ktail_pad,
    lora_ktail_forward as torch_lora_ktail_forward,
)
# @torch.compile(fullgraph = False, dynamic = True, options = torch_compile_options)
def lora_forward(result, lora_A, lora_B, dropout, x, scaling):
    # Use result.dtype (bfloat16 from base layer) since x may have been cast to float32
    # by _cast_input_dtype when autocast is disabled
    target_dtype = result.dtype
    if (torch_lora_ktail_devices or torch_lora_ktail_force) and torch_lora_ktail_pad(x):
        no_addmm = torch_lora_no_compiled_addmm and torch_is_compiling()
        output = torch_lora_ktail_forward(
            result,
            dropout(x).to(target_dtype),
            lora_A.weight.to(target_dtype),
            lora_B.weight.to(target_dtype),
            scaling,
            no_addmm,
        )
        bias = lora_B.bias
        if bias is not None:
            bias = bias.to(target_dtype)
            output = output + scaling * bias if no_addmm else torch_add(output, bias, alpha = scaling)
        return output
    xA = dropout(x).to(target_dtype) @ lora_A.weight.to(target_dtype).t()
    if torch_lora_no_compiled_addmm and torch_is_compiling():
        output = result + scaling * (xA @ lora_B.weight.to(target_dtype).t())
        bias = lora_B.bias
        if bias is not None:
            output = output + scaling * bias.to(target_dtype)
        return output
    # output = result + scaling * xA @ lora_B.weight.t()
    shape = result.shape
    output = torch_addmm(
        result.view(-1, shape[-1]),
        xA.view(-1, xA.shape[-1]),
        lora_B.weight.to(target_dtype).t(),
        alpha = scaling,
        beta = 1,
    ).view(shape)

    bias = lora_B.bias
    if bias is not None:
        output = torch_add(
            output,
            bias.to(target_dtype),
            alpha = scaling,
        )
    return output
pass

import sys
import os as torch_os
torch_bfloat16 = torch.bfloat16
torch_nn_Linear = torch.nn.Linear
torch_lora_first = torch_os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1") != "0"

def lora_first_wanted():
    # GRPO with vLLM turns this off for its steps: vLLM rounds the base product before it adds the LoRA term.
    utils = sys.modules.get("unsloth.kernels.utils")
    return torch_lora_first and (utils is None or getattr(utils, "LORA_FUSED_PASSES", True))

def lora_plain_module(module):
    # Nothing replaced the module's forward or hooked it. An int8 base sets both forward and _unsloth_lora_add.
    state = module.__dict__
    return not (
        ("forward" in state and "_unsloth_lora_add" not in state)
        or "_hf_hook" in state
        or state["_forward_hooks"]
        or state["_forward_pre_hooks"]
        or state["_backward_hooks"]
        or state["_backward_pre_hooks"]
    )

def lora_first_forward(self, x, args, kwargs):
    # base_layer(x) + LoRA with one rounding: the LoRA term is written first and the base GEMM adds itself onto it.
    # The other order rounds the base output to bfloat16 first, so a LoRA term under half a step of it is lost.
    # Same GEMMs and one output buffer less. None: base_layer(x), then lora_forward.
    adapters = self.active_adapters
    if args or kwargs or len(adapters) != 1 or adapters[0] not in self.lora_A.keys():
        return None
    adapter = adapters[0]
    base, lora_A, lora_B = self.base_layer, self.lora_A[adapter], self.lora_B[adapter]
    if (
        adapter in getattr(self, "lora_variant", {})
        or x.dim() < 2
        or not (self.training or x.shape[-2] > 1)
        or torch_lora_ktail_devices
        or torch_lora_ktail_force
        or not lora_first_wanted()
        or type(lora_A) is not torch_nn_Linear
        or type(lora_B) is not torch_nn_Linear
        or not lora_plain_module(base)
    ):
        return None
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
    else:
        dtype = x.dtype
    compiling = torch_is_compiling()
    if dtype is not torch_bfloat16 or (compiling and torch_lora_no_compiled_addmm):
        return None
    # 4-bit and int8 bases carry this method, set by Unsloth. Asked first: on a packed layer `weight` unpacks it all.
    add = getattr(base, "_unsloth_lora_add", None)
    if (add is None and type(base) is not torch_nn_Linear) or lora_A.weight.device != x.device:
        return None
    x2 = x.reshape(-1, x.shape[-1]).to(dtype)
    if add is not None:
        add = add(x2)
        if add is None:
            return None
    else:
        W = base.weight
        if (
            W.requires_grad
            or W.device != x.device
            or W.dtype is not torch_bfloat16
            or W.dim() != 2
            or type(W) is not torch.nn.Parameter
            or type(W.data) is not torch.Tensor
        ):
            return None
    xA = self.lora_dropout[adapter](x).to(dtype) @ lora_A.weight.to(dtype).t()
    xA = xA.reshape(-1, xA.shape[-1])
    Bt = lora_B.weight.to(dtype).t()
    scaling = self.scaling[adapter]
    bias = base.bias
    if lora_B.bias is not None:
        lora_bias = scaling * lora_B.bias.to(dtype)
        bias = lora_bias if bias is None else bias.to(dtype) + lora_bias
    if bias is None:
        delta = torch_addmm(xA.new_zeros(1), xA, Bt, alpha = scaling, beta = 0)
    else:
        delta = torch_addmm(bias.to(dtype), xA, Bt, alpha = scaling)
    if add is not None:
        output = add(delta)
    else:
        output = torch_addmm(delta, x2, W.t()) if compiling else delta.addmm_(x2, W.t())
    return output.view(*x.shape[:-1], output.shape[-1])
pass

"""

COMPILED_LORA_FORWARD_forced_float32 = """
torch_addmm = torch.addmm
torch_add   = torch.add
torch_float16 = torch.float16
torch_is_compiling = torch.compiler.is_compiling
# See COMPILED_LORA_FORWARD (unsloth#3271).
torch_lora_no_compiled_addmm = tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10)
# @torch.compile(fullgraph = False, dynamic = True, options = torch_compile_options)
def lora_forward(result, lora_A, lora_B, dropout, x, scaling):
    xA = dropout(x.to(torch_float16)) @ lora_A.weight.to(torch_float16).t()
    # output = result + scaling * xA @ lora_B.weight.t()
    # Add in result's dtype: a base layer kept in float32 (gpt-oss expert down_projs reach
    # 66795) overflows if rounded to float16 here. Float16 results take the same kernel.
    shape = result.shape
    result_dtype = result.dtype
    if torch_lora_no_compiled_addmm and torch_is_compiling():
        output = result + scaling * (xA.to(result_dtype) @ lora_B.weight.to(result_dtype).t())
        bias = lora_B.bias
        if bias is not None:
            output = output + scaling * bias.to(result_dtype)
        return output
    output = torch_addmm(
        result.view(-1, shape[-1]),
        xA.view(-1, xA.shape[-1]).to(result_dtype),
        lora_B.weight.to(result_dtype).t(),
        alpha = scaling,
        beta = 1,
    ).view(shape)

    bias = lora_B.bias
    if bias is not None:
        output = torch_add(
            output,
            bias.to(result_dtype),
            alpha = scaling,
        )
    return output
pass

"""


# Both spellings PEFT uses for the LoRA input cast, as (statement, expression).
# A rename of both no-ops every replacement, leaving PEFT's own cast, which is the safe
# direction; test_lora_input_cast_rewrite.py fails loudly on that drift.
_LORA_INPUT_CASTS = (
    (
        "x = self._cast_input_dtype(x, lora_A.weight.dtype)",
        "self._cast_input_dtype(x, lora_A.weight.dtype)",
    ),
    (
        "x = x.to(lora_A.weight.dtype)",
        "x.to(lora_A.weight.dtype)",
    ),
)


def _patch_lora_input_cast(source, force_float32 = None):
    # All Unsloth Zoo code licensed under LGPLv3
    """Rewrites PEFT's LoRA input cast inside the active-adapter loop.

    Without UNSLOTH_FORCE_FLOAT32: cast `result` and `x` when autocast is off, leaving a
    forward that branches on autocast itself alone. With it: the vanilla branch becomes
    the self-casting `lora_forward`, but variants keep PEFT's branch and take `x` directly,
    so deleting the cast left float16 meeting float32 LoRA weights (unsloth#4127). Hence
    the variant-gated cast, with `getattr` for layers that have no variant branch.
    """
    if force_float32 is None:
        force_float32 = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") != "0"

    if not force_float32:
        if "torch.is_autocast_enabled()" in source:
            return source
        # Single vanilla adapter stays in result's dtype (fp32 copies cost 1.4x time, 5x memory); variants / multi-adapter keep fp32.
        variant_only = (
            " and (active_adapter in getattr(self, 'lora_variant', {}) or len(self.active_adapters) > 1)"
            if "lora_forward(" in source
            else ""
        )
        new = (
            f"if not torch.is_autocast_enabled(){variant_only}: "
            "result, x = "
            "result.to(lora_A.weight.dtype), "
            "x.to(lora_A.weight.dtype)"
        )
        for statement, _ in _LORA_INPUT_CASTS:
            source = source.replace(statement, new)
        return source

    for statement, expression in _LORA_INPUT_CASTS:
        guarded = (
            f"x = ({expression}) if active_adapter in "
            'getattr(self, "lora_variant", {}) else x'
        )
        source = source.replace(statement, guarded)
    return source
pass


def _patch_lora_base_layer_input_cast(source):
    # Outside autocast, match x to a float base weight (fp32 SigLIP under fp16); never to 4-bit / FP8 storage ("Promotion for Float8 Types is not supported").
    # Packed bases (`_unsloth_mxfp4_packed_linear`: MXFP4, GGUF) decode a fresh 16-bit `weight` on every read, and
    # outside autocast they compute in x's dtype: x goes to their `compute_dtype` (the decoded weight's dtype) instead,
    # and the class check comes first so neither the call nor Dynamo's guards on it ever read `weight`.
    _base_layer_call = "result = self.base_layer(x, *args, **kwargs)"
    _m = re.search(r'^( *)' + re.escape(_base_layer_call), source, re.MULTILINE)
    if not _m:
        return source
    _ind = _m.group(1)
    return source.replace(
        _base_layer_call,
        f"if not torch.is_autocast_enabled() "
        f"and getattr(type(self.base_layer), '_unsloth_mxfp4_packed_linear', False):\n"
        f"{_ind}    if getattr(self.base_layer, 'compute_dtype', None) in (torch.float16, torch.bfloat16, torch.float32) "
        f"and x.dtype != self.base_layer.compute_dtype:\n"
        f"{_ind}        x = x.to(self.base_layer.compute_dtype)\n"
        f"{_ind}elif not torch.is_autocast_enabled() "
        f"and hasattr(self.base_layer, 'weight') "
        f"and self.base_layer.weight is not None "
        f"and not hasattr(self.base_layer.weight, 'quant_state') "
        f"and self.base_layer.weight.is_floating_point() "
        f"and self.base_layer.weight.element_size() > 1 "
        f"and x.dtype != self.base_layer.weight.dtype:\n"
        f"{_ind}    x = x.to(self.base_layer.weight.dtype)\n"
        f"{_ind}{_base_layer_call}",
    )


def _patch_lora_update(source):
    # All Unsloth Zoo code licensed under LGPLv3
    old1 = "output = lora_B(lora_A(dropout(x))) * scaling"
    old2 = "result = result + lora_B(lora_A(dropout(x))) * scaling"
    add = "result = result + output"

    if (old1 not in source and add not in source) and (old2 not in source):
        return source
    # Same statement as PEFT's, so PEFT's own dtype restore (after or inside the adapter loop) still runs.
    source = source.replace(old2, "result = lora_forward(result, lora_A, lora_B, dropout, x, scaling)")
    if old1 not in source:
        return source
    # bnb Linear4bit/8bitLt never set torch_result_dtype; their result stays in the base-layer dtype.
    if re.search(r"\btorch_result_dtype\s*=\s*result\.dtype\b", source):
        dtype_cast = "torch_result_dtype"
    else:
        dtype_cast = "result.dtype"
    update = f"lora_forward(result, lora_A, lora_B, dropout, x, scaling).to({dtype_cast})"
    # `continue` skips `result = result + output`; a `return` here would drop every later active adapter.
    looped = source.replace(old1, f"result = {update}; continue")
    try:
        compile(looped, "<peft lora forward>", "exec")
    except SyntaxError:
        # Update outside the adapter loop.
        return source.replace(old1, f"return {update}")
    return looped
pass


# A frozen base on Unsloth's fp8 / int8 GEMMs (float8_training with LoRA, load_in_8bit = "int8") carries
# `_unsloth_fused_lora_forward`: one autograd op running the base GEMM with the LoRA term in its epilogue and
# a fused input gradient, as FastLanguageModel's projections do. It returns None when it cannot run (several
# adapters, DoRA, mixed batches, ...) and PEFT's forward below runs unchanged.
_LORA_FROZEN_BASE_FUSED = (
    "_unsloth_fused = getattr(self.base_layer, '_unsloth_fused_lora_forward', None)\n"
    "if _unsloth_fused is not None:\n"
    "    _unsloth_out = _unsloth_fused(self, x, args, kwargs)\n"
    "    if _unsloth_out is not None:\n"
    "        return _unsloth_out\n"
)


def _patch_lora_first(source):
    # All Unsloth Zoo code licensed under LGPLv3
    """Let lora_first_forward run the base layer of the active adapter branch, the last base_layer call."""
    call = "result = self.base_layer(x, *args, **kwargs)"
    at = source.rfind(call)
    if at < 0 or "lora_forward(" not in source[at:] or source.count(call) < 2:
        return source
    start = source.rfind("\n", 0, at) + 1
    indent = source[start:at]
    if indent.strip():
        return source
    hook = (
        f"{indent}_unsloth_first = lora_first_forward(self, x, args, kwargs)\n"
        f"{indent}if _unsloth_first is not None:\n"
        f"{indent}    return _unsloth_first\n"
    )
    return source[:start] + hook + source[start:]


def _patch_lora_frozen_base_fused(source):
    # All Unsloth Zoo code licensed under LGPLv3
    """Insert the frozen-base fused LoRA call as the first statement of the forward body."""
    if "_unsloth_fused_lora_forward" in source:
        return source
    match = re.search(r"^def unsloth_forward\(self, x\b.*?\).*?:[ \t]*\n([ \t]+)", source, re.MULTILINE | re.DOTALL)
    if match is None or "*args" not in match.group(0) or "**kwargs" not in match.group(0):
        return source
    indent = match.group(1)
    hook = "".join(indent + line + "\n" for line in _LORA_FROZEN_BASE_FUSED.splitlines())
    return source[: match.start(1)] + hook + source[match.start(1) :]


def patch_lora_forwards(torch_compile_options):
    # All Unsloth Zoo code licensed under LGPLv3
    Linear_LoRA_Layers = get_lora_layer_modules()
    success = 0
    could_not_replace_modules = []
    force_float32 = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0")
    for function, parent, child in Linear_LoRA_Layers:
        if not hasattr(function, "forward"):
            continue
        original_forward = function.forward
        previous_forward = None
        if original_forward.__name__ == "unsloth_forward":
            # Built under another flag (an fp16 load before a bf16 one): rebuild from PEFT's forward.
            if getattr(original_forward, "_unsloth_force_float32", force_float32) == force_float32:
                continue
            previous_forward = original_forward
            original_forward = getattr(original_forward, "_unsloth_original_forward", None)
            if original_forward is None:
                continue
            variant = getattr(previous_forward, "_unsloth_variants", {}).get(force_float32)
            if variant is not None:
                _install_lora_forward_variant(function, previous_forward, variant)
                success += 1
                continue

        exec(f"import {parent}", locals(), globals())
        source = inspect.getsource(original_forward)

        spaces = source.find("def")
        source = source.split("\n")
        source = "\n".join(x[spaces:] for x in source)
        old_hash = hash(source)

        # Remove cloning
        source = source.replace("result = result.clone()", "")

        # Use addmm
        source = _patch_lora_update(source)

        # Update function name
        source = source.replace(
            "def forward",
            "def unsloth_forward",
            1,
        )

        # Remove variant_kwargs = {k: kwargs.pop(k, None) for k in VARIANT_KWARG_KEYS}
        # No need for alora for now
        # variant_kwarg_keys = "variant_kwargs = {k: kwargs.pop(k, None) for k in VARIANT_KWARG_KEYS}"
        # variant_found = source.find(variant_kwarg_keys)
        # if variant_found != -1:
        #     variant_end = source.find("\n", variant_found + len(variant_kwarg_keys))
        #     source = source.replace(source[variant_found : variant_end], "")

        # Check failed upcasting
        source = _patch_lora_input_cast(source)
        # getsource unwrapped the integer-input wrapper, so on 4-bit re-add the cast inline.
        check_forward_args = "self._check_forward_args(x, *args, **kwargs)"
        integer_input_inline = "4bit" in child.lower() and check_forward_args in source
        source = source.replace(
            check_forward_args,
            "if not x.is_floating_point(): x = _unsloth_lora_integer_input(self, x)"
            if integer_input_inline else "",
        )
        if child == "Linear":
            source = _patch_lora_frozen_base_fused(source)

        if child in ("Linear", "Linear4bit") and force_float32 == "0":
            source = _patch_lora_first(source)

        if hash(source) != old_hash:
            success += 1
            compiled_lora_forward = (
                COMPILED_LORA_FORWARD
                if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0"
                else COMPILED_LORA_FORWARD_forced_float32
            )

            # Fix for 8-bit layers: use torch._dynamo.disable decorator
            # to prevent bitsandbytes 8-bit ops from being compiled (causes dimension errors)
            extra_prepend = ""
            if "8bit" in child.lower():
                # Replace base_layer calls with a dynamo-disabled helper function
                source = source.replace(
                    "result = self.base_layer(x, *args, **kwargs)",
                    "result = _call_8bit_base_layer(self.base_layer, x, *args, **kwargs)",
                )
                extra_prepend = (
                    "\nimport torch._dynamo\n"
                    "@torch._dynamo.disable\n"
                    "def _call_8bit_base_layer(base_layer, x, *args, **kwargs):\n"
                    "    return base_layer(x, *args, **kwargs)\n"
                )

            # For 8-bit layers, the base_layer call was already replaced above.
            source = _patch_lora_base_layer_input_cast(source)

            # Fix for VARIANT_KWARG_KEYS (peft >= 0.18.0) - import from canonical source
            # if used in source but not available in parent module.
            # Use try/except with fallback in case peft moves the constant in future versions.
            variant_kwarg_import = ""
            if re.search(r"\bVARIANT_KWARG_KEYS\b", source):
                variant_kwarg_import = (
                    "try:\n"
                    "    from peft.tuners.lora.layer import VARIANT_KWARG_KEYS\n"
                    "except ImportError:\n"
                    "    VARIANT_KWARG_KEYS = ['alora_offsets']\n"
                )

            if integer_input_inline:
                extra_prepend += (
                    "\nfrom unsloth_zoo.temporary_patches.misc import "
                    "_lora_integer_input as _unsloth_lora_integer_input\n"
                )
            forward = create_new_function(
                f"{child}_peft_forward",
                compiled_lora_forward + source,
                parent,
                dir(eval(parent)),
                prepend=f"\n{variant_kwarg_import}torch_compile_options = {torch_compile_options}\n"
                + extra_prepend,
            ).unsloth_forward
            forward._unsloth_force_float32 = force_float32
            forward._unsloth_original_forward = original_forward
            forward._unsloth_torch_compile_options = torch_compile_options
            if integer_input_inline:
                forward._unsloth_integer_input = True
            if previous_forward is not None:
                _install_lora_forward_variant(function, previous_forward, forward)
                continue
            exec(f"{parent}.{child}.forward = forward", globals(), locals())
        else:
            could_not_replace_modules.append(parent)
    pass
    try:
        from unsloth_zoo.temporary_patches.misc import patch_peft_lora_integer_input

        patch_peft_lora_integer_input()
    except Exception:
        pass
    if success <= 5:
        print("Unsloth: Not an error, but could not optimize some PEFT modules.")

    if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        print("Unsloth: Not an error, but could not optimize some PEFT modules.")
        print(could_not_replace_modules)
    return


pass


def patch_residual_stream(source):
    # All Unsloth Zoo code licensed under LGPLv3

    # if self.is_gated: hidden_state = self.gate_ffn.tanh() * hidden_state
    # if self.is_gated: hidden_state = self.gate_attn.tanh() * hidden_state
    source = re.sub(
        r"if self\.([^\(]{2,})\:\n"
        r"[\s]{4,}"
        r"(hidden\_state(?:s)?) \= ([^\s]{4,}) \* \2\n"
        r"[\s]{4,}"
        r"\2 \= residual \+ \2",
        r"\2 = residual + \2 * (\3 if self.\1 else 1.0)",
        source,
    )

    # hidden_states = residual + self.cross_attn_mlp_gate.tanh() * hidden_states
    # hidden_states = residual + hidden_states * self.residual_multiplier
    matches = re.findall(
        r"[\s]{4,}"
        r"((hidden\_state(?:s)?) \= residual \+ "
        r"(?:"
        r"(?:\2 \* ([^\n]{3,}))"
        r"|"
        r"(?:([^\n]{3,}) \* \2)"
        r"))\n",
        source,
    )
    if len(matches) == 0:
        return source

    for (
        full_match,
        h,
        left,
        right,
    ) in matches:
        s = left or right
        replace = (
            f"s = {s}; {h} = "
            f"torch.add(residual, {h}, alpha = s) "
            f"if type(s) is float else "
            f"torch.addcmul(residual, {h}, s)\n"
        )
        source = source.replace(full_match, replace)
    pass
    return source


pass


def patch_gradient_accumulation(modeling_file, module):
    # All Unsloth Zoo code licensed under LGPLv3

    functions = dir(modeling_file)
    # `module` may be a name from dir() that isn't runtime-accessible
    # (unbound aliases in __all__). Skip rather than abort.
    try:
        module = eval(f"modeling_file.{module}")
    except AttributeError:
        return None
    try:
        forward = module.forward
        source = inspect.getsource(forward)
    except:
        return None
    has_kwargs = (
        tuple(inspect.signature(forward).parameters.values())[-1].kind
        == inspect._VAR_KEYWORD
    )
    if has_kwargs:
        return None

    __init__ = inspect.getsource(module.__init__)

    # Only get ._from_config type objects
    inner_classes = re.findall(
        r"(self\.[^ ]{1,}) \= ([^\.]{1,})\._from_config", __init__
    )
    if len(inner_classes) == 0:
        return None

    total_has_kwargs = False
    for call_class, inner_class in inner_classes:
        try:
            inner_class = eval(f"modeling_file.{inner_class}")
        except AttributeError:
            continue
        has_kwargs = (
            tuple(inspect.signature(inner_class.forward).parameters.values())[-1].kind
            == inspect._VAR_KEYWORD
        )
        if not has_kwargs:
            continue

        total_has_kwargs = True
        print(
            f"Unsloth: Patching {inner_class.__name__} within {module.__name__} to fix gradient accumulation."
        )
        regex_find = rf"{call_class}\(([^\)]{{1,}})\)"
        source = re.sub(
            regex_find,
            rf"{call_class}(\1, **kwargs)",
            source,
            flags=re.DOTALL | re.MULTILINE,
        )
    pass

    if total_has_kwargs:
        # Fix **kwargs for function def
        regex_find = r"def forward\(([^\)]{1,})\)"
        source = re.sub(
            regex_find,
            r"def forward(\1, **kwargs)",
            source,
            flags=re.DOTALL | re.MULTILINE,
        )

        # Remove double commas
        source = re.sub(r"\,[\s]{0,}\,", ",", source)
    else:
        return None

    source = _class_source(module).replace(inspect.getsource(forward), source)
    return source


pass


# transformers' AyaVision forward drops the text logit_scale CohereForCausalLM applies (Command-A vision ships 1.0).
_DROPPED_TEXT_LOGIT_SCALE = ("AyaVisionForConditionalGeneration",)


def _ast_fused_lm_head_fallback(source, module = None, module_class = None):
    """Spliced AST rewrite of a forward the regex patterns did not fuse, else None."""
    if "unsloth_fused_lm_head_loss" in source or "EMPTY_LOGITS" in source:
        return None  # already rewritten by the import hook
    try:
        from unsloth_zoo.fused_losses.ast_rewriter import rewrite_forward_source_spliced
        new_source, cap = rewrite_forward_source_spliced(source)
    except Exception as e:
        if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
            print(f"Unsloth: AST fused lm_head fallback failed for {module}: {e}")
        return None
    # The fused loss reads `.weight` / `.bias`: same head rule as the import hook.
    from unsloth_zoo.fused_losses.forward_install import _LINEAR_HEAD_ATTRS, _head_built_as_linear
    if new_source is None or cap.head_attr not in _LINEAR_HEAD_ATTRS:
        return None
    # Other head names only where the hook takes them or with a proven aligned token CE (Whisper, TrOCR).
    if cap.head_attr != "lm_head" and not str(module).endswith("ForCausalLM") and not cap.aligned_target:
        return None
    if module_class is not None and not _head_built_as_linear(module_class, cap.head_attr):
        return None
    if cap.aligned or cap.aligned_target:
        _mark_counts_unshifted_labels(module_class)
    return new_source


def _mark_counts_unshifted_labels(module_class):
    if module_class is None:
        return
    try:
        module_class._unsloth_counts_unshifted_labels = True
    except Exception:
        pass


def _count_aware_ce_fallback(source, module = None, module_class = None):
    """A forward no fused route took whose own mean token CE becomes count-aware, else None."""
    if "unsloth_fused_lm_head_loss" in source or "unsloth_count_aware_cross_entropy" in source:
        return None
    try:
        from unsloth_zoo.fused_losses.ast_rewriter import rewrite_count_aware_ce_spliced
        new_source, shifted = rewrite_count_aware_ce_spliced(source)
    except Exception as e:
        if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
            print(f"Unsloth: count aware cross entropy rewrite failed for {module}: {e}")
        return None
    if new_source is None:
        return None
    # A term the aux rewrite cannot weight would get G times its weight once Trainer stops dividing.
    from unsloth_zoo.fused_losses.aux_loss import rewrite_aux_loss_ga, unscaled_extra_loss_terms
    new_source = rewrite_aux_loss_ga(new_source)
    if unscaled_extra_loss_terms(new_source):
        return None
    if not shifted:
        _mark_counts_unshifted_labels(module_class)
    return new_source


def fused_lm_head_forward(module, module_class, modeling_module_name, source):
    """Fused-CE rewrite of one forward: (new_source, "regex" | "ast" | None, supports_return_hidden_states)."""
    out = _fused_lm_head_forward(module, module_class, modeling_module_name, source, True)
    if out[1] is None:
        # Nothing fused: keep the softcap module call as written.
        return _fused_lm_head_forward(module, module_class, modeling_module_name, source, False)
    # The materialised branches call the softcap module as upstream does (forward hooks run).
    from unsloth_zoo.fused_losses.ast_rewriter import restore_softcap_modules
    return (restore_softcap_modules(out[0], module_class), *out[1:])


def _fused_lm_head_forward(module, module_class, modeling_module_name, source, inline_softcap):
    # Fix some arguments up like for Gemma 3N
    new_source = fixup_fused_lm_head(source)
    new_source = fixup_dropped_logit_scale(new_source, module)
    if inline_softcap:
        # Inkling 2's final softcap is a module call; the fused kernel takes it as logit_softcapping.
        from unsloth_zoo.fused_losses.ast_rewriter import inline_softcap_modules
        new_source = inline_softcap_modules(new_source, module_class)
    # Fused CE reads lm_head.weight, which Roberta-style composite heads lack.
    from unsloth_zoo.fused_losses.forward_install import _head_built_as_linear
    # Only classes defined here: an imported one (4.x Blenderbot) lacks its base classes.
    defined_here = getattr(module_class, "__module__", None) == modeling_module_name
    if not _head_built_as_linear(module_class, "lm_head"):
        count_source = _count_aware_ce_fallback(new_source, module, module_class) if defined_here else None
        if count_source is not None:
            from unsloth_zoo.fused_losses.aux_loss import rewrite_aux_loss_ga
            return rewrite_aux_loss_ga(count_source), "count", False
        return new_source, None, False
    fused_source, supports_return_hidden_states = apply_fused_lm_head(new_source, module)
    route = "regex" if supports_return_hidden_states else None
    if not supports_return_hidden_states and defined_here:
        # AST fallback has no UNSLOTH_RETURN_HIDDEN_STATES branch: GRPO keeps its wrapper.
        ast_source = _ast_fused_lm_head_fallback(new_source, module, module_class)
        if ast_source is not None:
            fused_source, route = ast_source, "ast"
        else:
            count_source = _count_aware_ce_fallback(new_source, module, module_class)
            if count_source is not None:
                fused_source, route = count_source, "count"
    if route is not None:
        from unsloth_zoo.fused_losses.aux_loss import rewrite_aux_loss_ga
        fused_source = rewrite_aux_loss_ga(fused_source)
    return fused_source, route, supports_return_hidden_states


def fixup_dropped_logit_scale(source, module = None):
    if module not in _DROPPED_TEXT_LOGIT_SCALE or "logit_scale" in source:
        return source
    return re.sub(
        r"^([ \t]+)(logits = self\.lm_head\(hidden_states[^\n]*\))[ \t]*$",
        r"\1\2\n\1logits = logits * self.config.text_config.logit_scale",
        source,
        count = 1,
        flags = re.MULTILINE,
    )


def fixup_fused_lm_head(source):
    # PaliGemma (transformers 5.23): the softcap is read through getattr, since PaliGemma 1's Gemma text config has
    # none. Keep the getattr (a plain attribute read raises there) in the space-free form the softcap pattern takes.
    softcap = 'getattr(self.config.get_text_config(),"final_logit_softcapping",None)'
    source = re.sub(
        r'^([ \t]+)final_logit_softcapping = getattr\(self\.config\.get_text_config\(\), "final_logit_softcapping", None\)\n'
        r"\1if final_logit_softcapping is not None:\n"
        r"([ \t]+)logits = logits / final_logit_softcapping\n"
        r"\2logits = torch\.tanh\(logits\)\n"
        r"\2logits = logits \* final_logit_softcapping$",
        lambda m: (
            f"{m.group(1)}if {softcap} is not None:\n"
            f"{m.group(2)}logits = logits / {softcap}\n"
            f"{m.group(2)}logits = torch.tanh(logits)\n"
            f"{m.group(2)}logits = logits * {softcap}"
        ),
        source,
        flags = re.MULTILINE,
    )
    # LlavaNext (transformers 5.26): Granite-Vision divides by logits_scaling, other text configs have none. `or()` is
    # the "no scaling" sentinel every fused branch checks; 1.0 divides exactly.
    source = re.sub(
        r"^([ \t]+)(?:#[^\n]*\n[ \t]*)*logits_scaling = getattr\(self\.config\.text_config, \"logits_scaling\", None\)\n"
        r"[ \t]+if logits_scaling is not None and logits_scaling != 1\.0:\n"
        r"[ \t]+logits = logits / logits_scaling$",
        lambda m: f'{m.group(1)}logits = logits / getattr(self.config.text_config,"logits_scaling",None)or()',
        source,
        flags = re.MULTILINE,
    )
    # Gemma 3N
    source = source.replace(
        "if (final_logit_softcapping := self.config.get_text_config().final_logit_softcapping) is not None:",
        "if self.config.get_text_config().final_logit_softcapping is not None:",
    )
    source = source.replace(
        "logits = logits / final_logit_softcapping",
        "logits = logits / self.config.get_text_config().final_logit_softcapping",
    )
    source = source.replace(
        "logits = logits * final_logit_softcapping",
        "logits = logits * self.config.get_text_config().final_logit_softcapping",
    )
    # END Gemma 3N fixes

    # Gemma 4: normalize flat_logits/flat_labels to shift_logits/shift_labels
    # and split chained .view(-1).to(...) into separate lines so pattern 3 matches.
    source = source.replace(
        "flat_logits = shift_logits.view(-1,",
        "shift_logits = shift_logits.view(-1,",
    )
    source = re.sub(
        r"([ \t]+)flat_labels = shift_labels\.view\(-1\)\.to\(([^\)]+)\)",
        r"\1shift_labels = shift_labels.view(-1)\n\1shift_labels = shift_labels.to(\2)",
        source,
    )
    source = source.replace(
        "loss = loss_fct(flat_logits, flat_labels)",
        "loss = loss_fct(shift_logits, shift_labels)",
    )
    # END Gemma 4 fixes

    return source


pass


# =====================================
# Image models inside timm
def rms_norm2d(
    x: torch.Tensor,
    normalized_shape: List[int],
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
):
    assert len(normalized_shape) == 1
    original_dtype = x.dtype
    v = x.to(torch.float32).pow(2)
    v = torch.mean(v, dim=1, keepdim=True)
    x = x.to(torch.float32) * torch.rsqrt(v + eps)
    if weight is not None:
        x = x.to(torch.float32) * weight.to(torch.float32).reshape(1, -1, 1, 1)
    return x.to(original_dtype)


pass


def compile_timm_models(UNSLOTH_ENABLE_LOGGING, torch_compile_options):
    try:
        import timm
    except:
        return
    try:
        import timm.layers.fast_norm

        timm.layers.fast_norm.is_fast_norm = lambda *args, **kwargs: False
        _timm_rms_norm2d = timm.layers.fast_norm.rms_norm2d
        timm.layers.fast_norm.rms_norm2d = rms_norm2d
        # timm.layers.norm / norm_act import rms_norm2d by name; their copy returns float32 against
        # our float32 norm weights, breaking the next fp16 conv (Gemma 3N on T4). Rebind them all.
        for _name, _module in list(sys.modules.items()):
            if (_name == "timm" or _name.startswith("timm.")) and _module is not None:
                if getattr(_module, "rms_norm2d", None) is _timm_rms_norm2d:
                    _module.rms_norm2d = rms_norm2d
        if UNSLOTH_ENABLE_LOGGING:
            print("Unsloth: Compiled timm.layers.fast_norm")
    except:
        if UNSLOTH_ENABLE_LOGGING:
            print("Unsloth: Failed compiling timm.layers.fast_norm")
    pass
    # Try compiling norms and activation combinations
    try:
        import timm.layers.norm_act

        norms = dir(timm.layers.norm_act)
        norms = [x for x in norms if "Act" in x]
        for norm in norms:
            try:
                exec(f"from timm.layers.norm_act import {norm}")
            except:
                if UNSLOTH_ENABLE_LOGGING:
                    print(
                        f"Unsloth: Failed compiling from timm.layers.norm_act import {norm}"
                    )
                continue
            pass
            forward = eval(norm).forward
            if hasattr(forward, "get_compiler_config"):
                continue
            forward = torch.compile(
                forward, fullgraph=True, dynamic=None, options=torch_compile_options
            )
            exec(f"timm.layers.norm_act.{norm}.forward = forward")
            if UNSLOTH_ENABLE_LOGGING:
                print(f"Unsloth: Compiled timm.layers.norm_act.{norm}")
        pass
    except:
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: Failed compiling timm.layers.norm_act")
    pass
    # Compile EfficientNet blocks
    try:
        import timm.models._efficientnet_blocks

        efficientnet_blocks = inspect.getsource(timm.models._efficientnet_blocks)

        blocks = re.findall(r"class ([^ ]{1,})\(.*?nn\.Module\)\:", efficientnet_blocks)
        for block in blocks:
            try:
                exec(f"from timm.models._efficientnet_blocks import {block}")
            except:
                if UNSLOTH_ENABLE_LOGGING:
                    print(
                        f"Unsloth: Failed compiling from timm.models._efficientnet_blocks import {block}"
                    )
                continue
            pass
            forward = eval(block).forward
            if hasattr(forward, "get_compiler_config"):
                continue
            forward = torch.compile(
                forward, fullgraph=True, dynamic=None, options=torch_compile_options
            )
            exec(f"timm.models._efficientnet_blocks.{block}.forward = forward")
            if UNSLOTH_ENABLE_LOGGING:
                print(f"Unsloth: Compiled timm.models._efficientnet_blocks.{block}")
    except:
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: Failed compiling timm.models._efficientnet_blocks")
    pass


pass


def compile_causal_conv1d(UNSLOTH_ENABLE_LOGGING=False):
    # For Liquid, Falcon and other Mamba type models
    # We disable compiling on them!
    try:
        import causal_conv1d

        causal_conv1d.causal_conv1d_fn = torch.compiler.disable(
            causal_conv1d.causal_conv1d_fn, recursive=True
        )
        causal_conv1d.causal_conv1d_update = torch.compiler.disable(
            causal_conv1d.causal_conv1d_update, recursive=True
        )
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: Disabled compiling causal_conv1d")
        return True
    except Exception as e:
        print(e, str(e))
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: Failed compiling causal_conv1d")
        return False


pass


def compile_mamba_ssm(UNSLOTH_ENABLE_LOGGING=False):
    # Liquid, Falcon and other Mamba-type models: compiling is disabled on them.
    try:
        import mamba_ssm

        mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined = (
            torch.compiler.disable(
                mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined,
                recursive=True,
            )
        )
        mamba_ssm.ops.triton.ssd_combined.mamba_split_conv1d_scan_combined = (
            torch.compiler.disable(
                mamba_ssm.ops.triton.ssd_combined.mamba_split_conv1d_scan_combined,
                recursive=True,
            )
        )
        mamba_ssm.ops.triton.selective_state_update.selective_state_update = (
            torch.compiler.disable(
                mamba_ssm.ops.triton.selective_state_update.selective_state_update,
                recursive=True,
            )
        )
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: Disabled compiling mamba_ssm")
        return True
    except:
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: Failed compiling mamba_ssm")
        return False


pass


_MAMBA_SSM_KERNELS = frozenset((
    "mamba_chunk_scan_combined",
    "mamba_split_conv1d_scan_combined",
    "selective_state_update",
    "mamba_inner_fn",
    "selective_scan_fn",
))


def _hub_wrapper_nonlocals(obj):
    """Closure of transformers' `use_kernel_func_from_hub_with_fallback` wrapper behind a function or kernels Func."""
    fn = obj
    if isinstance(obj, torch.nn.Module):
        forward = vars(type(obj)).get("forward")
        try:
            fn = inspect.getclosurevars(forward).nonlocals.get("func") if forward else None
        except (TypeError, ValueError):
            fn = None
    for _ in range(4):
        if not callable(fn):
            return {}
        try:
            nonlocals = inspect.getclosurevars(fn).nonlocals
        except (TypeError, ValueError):
            return {}
        if "implementation" in nonlocals and "func_name" in nonlocals:
            return nonlocals
        fn = getattr(fn, "__wrapped__", None)
    return {}


# Keep scan/conv1d entry points as transformers ships them: unwrapping them changed Falcon Mamba and Nemotron-H logits.
_KERNELS_FUNC_KEEP = re.compile(r"scan|conv1d")


def _kernels_func_original(obj, modeling_file, name):
    """Unwrap a `kernels` Func module to its plain function (the compiler cannot read the Func's source), else obj."""
    if not isinstance(obj, torch.nn.Module) or _KERNELS_FUNC_KEEP.search(name):
        return obj
    forward = vars(type(obj)).get("forward")
    try:
        func = inspect.getclosurevars(forward).nonlocals.get("func") if forward else None
    except (TypeError, ValueError):
        return obj
    if (
        inspect.isfunction(func)
        and not hasattr(func, "__wrapped__")
        and func.__name__ == name
        and func.__module__ == getattr(modeling_file, "__name__", None)
    ):
        return func
    return obj


def _kernelized_now(func):
    """Same test kernels' Func.forward makes: is this Func routed to a hub kernel for the active model?"""
    try:
        from kernels._internals.layer import layer as kernels_layer
        active = kernels_layer._ACTIVE_KERNEL_FUNCS.get()
    except Exception:
        return False
    entry = active.get(id(func)) if active else None
    return entry is not None and entry[1] is not type(func).forward


def _disabled_kernel_call(obj, package_kernel):
    def run_kernel(*args, **kwargs):
        return obj(*args, **kwargs)

    # Plain disable, not _unless_decode: these kernels fail to trace in decode compile too.
    disabled = torch.compiler.disable(run_kernel, recursive = True)

    def call(*args, **kwargs):
        if package_kernel or _kernelized_now(obj):
            return disabled(*args, **kwargs)
        return obj(*args, **kwargs)

    call = functools.wraps(obj.forward if isinstance(obj, torch.nn.Module) else obj, updated = ())(call)
    call._unsloth_mamba_ssm_disabled = True
    call._unsloth_undisabled = obj
    return call


def disable_hub_mamba_ssm_kernels(modeling_file, UNSLOTH_ENABLE_LOGGING = False):
    """transformers 5.x takes mamba_ssm kernels from the package root or the kernels hub, not the
    ssd_combined attributes compile_mamba_ssm disables, so Dynamo traced them and failed on the backward.
    Route those globals through a disabled call while a real kernel runs; the torch path stays compiled."""
    if modeling_file is None:
        return 0
    wrapped = 0
    for name, obj in list(vars(modeling_file).items()):
        if getattr(obj, "_unsloth_mamba_ssm_disabled", False):
            continue
        nonlocals = _hub_wrapper_nonlocals(obj)
        if nonlocals.get("func_name") not in _MAMBA_SSM_KERNELS:
            continue
        package_kernel = bool(nonlocals.get("is_new_implementation"))
        is_module = isinstance(obj, torch.nn.Module)
        if not package_kernel and not is_module:
            continue  # torch reference only, nothing to keep out of the graph
        setattr(modeling_file, name, _disabled_kernel_call(obj, package_kernel))
        wrapped += 1
    if wrapped and UNSLOTH_ENABLE_LOGGING:
        print(f"Unsloth: Disabled compiling {wrapped} mamba_ssm kernel calls in {modeling_file.__name__}")
    return wrapped


def _try_disable_hub_mamba_ssm_kernels(module, UNSLOTH_ENABLE_LOGGING = False):
    try:
        disable_hub_mamba_ssm_kernels(module, UNSLOTH_ENABLE_LOGGING)
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: Could not disable compiling hub mamba_ssm kernels: {e}")


pass


def compile_fla_no_autotune(UNSLOTH_ENABLE_LOGGING=False):
    '''
    FLA seems to be autocompiling at every step causing severe performance downgrades.
    I noticed this on Qwen-3.5-MoE and potentially Qwen3-Next. 4-5x from initial tests.
    This function is to disable repetitive autotuning and use the first tuned kernel.
    In case one wants to override this, set UNSLOTH_DISABLE_FLA_NO_AUTOTUNE=1

    The previous version only patched fused_norm_gate and l2norm (8 kernels).
    Qwen3.5 GatedDeltaNet layers use 45+ autotuned kernels across fla.ops and
    fla.modules (chunk_delta_h, chunk_o, wy_fast, conv, activations, etc).
    We now walk all fla submodules to patch every Autotuner instance.
    '''
    if os.environ.get("UNSLOTH_DISABLE_FLA_NO_AUTOTUNE", "0") == "1":
        return False
    try:
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return False

    class _ReuseBestCache(dict):
        """Reports all keys as present once at least one entry exists,
        returning the first stored value for any unseen key.
        This lets the first autotune run find the best config normally,
        then reuses it for any unseen key (e.g. different NB from
        variable sequence lengths), preventing repeated benchmarking."""
        def __contains__(self, key):
            return len(self) > 0 or super().__contains__(key)
        def __getitem__(self, key):
            if not super().__contains__(key) and len(self) > 0:
                return next(iter(self.values()))
            return super().__getitem__(key)

    def _unwrap_autotuner(kernel):
        obj = kernel
        for _ in range(6):
            if isinstance(obj, Autotuner):
                return obj
            if not hasattr(obj, "fn"):
                return None
            obj = obj.fn
        return None

    try:
        import fla
        import pkgutil
        import importlib
    except ImportError:
        return False

    patched = []
    for _importer, modname, _ispkg in pkgutil.walk_packages(
        fla.__path__, prefix="fla.",
    ):
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        for name in dir(mod):
            obj = getattr(mod, name, None)
            if obj is None:
                continue
            autotuner = _unwrap_autotuner(obj)
            if autotuner is None:
                continue
            if not isinstance(autotuner.cache, _ReuseBestCache):
                autotuner.cache = _ReuseBestCache(autotuner.cache)
                patched.append(f"{modname}.{name}")
    pass

    if UNSLOTH_ENABLE_LOGGING and len(patched) > 0:
        logger.info(
            f"Unsloth: Patched {len(patched)} FLA autotune caches: "
            + ", ".join(patched)
        )
    return len(patched) > 0


pass


# if module ends with any of these, disable compile
DISABLE_COMPILE_MODULES = [
    "ParallelExperts",
    "GraniteMoeHybridMoE",
    "GraniteMoeHybridMambaLayer",
    "GptOssMLP",
    "GptOssExperts",
    "Gemma3nTextModel",
    "Gemma4TextMoEBlock",  # Old transformers name
    "Gemma4TextExperts",   # New transformers name (5.5+)
    "Glm4MoeLiteNaiveMoe",
    "Qwen3NextGatedDeltaNet",
    "GatedDeltaNet",
    "Qwen3_5MoeGatedDeltaNet",
    # Vision encoders and embedders: spatial precision (#6028).
    "Gemma4VisionPatchEmbedder",
    "Gemma4VisionModel",
    "Gemma4VisionEncoder",
    "Gemma4VisionEncoderLayer",
    "Gemma4MultimodalEmbedder",
    # DeepSeek-V4 mixers: HyperConnection leaves via MODULE_FORWARD_SOURCE_REWRITES (#859 saw inf grads compiled).
    "DeepseekV4HyperConnection",
    "DeepseekV4HyperHead",
    "DeepseekV41HyperConnection",
    # GLM-5.3-Flash: same Sinkhorn mixer. Its HyperHead is an unweighted mean and stays compiled.
    "Glm5NextTextHyperConnection",
    # Inkling 2 block attention residuals: compiled alone (dynamic = True, CUDA), the one-query form over 3+ stacked
    # blocks returns correct values but wrong input grads (8-34% relative); the LoRA grads of every layer drift.
    "Inkling2BlockAttentionResidual",
    "Inkling2LoopBlockAttentionResidual",
]

# Eager (fwd and bwd) via an opaque custom op, not a graph break (fullgraph=True refuses).
DISABLE_COMPILE_EAGER_OP_MODULES = [
    "Inkling2BlockAttentionResidual",
    "Inkling2LoopBlockAttentionResidual",
]

FIX_GC_LAYER_CALLER_MODULES = [
    "WhisperDecoder",
]


def patch_output_capture_targets(modeling_file, replacement_classes=None):
    """Return captured target names and retarget them after class replacement."""
    try:
        from transformers.utils.output_capturing import OutputRecorder
    except ImportError:
        # transformers 4.5x keeps it in generic; without it replaced classes are never captured.
        try:
            from transformers.utils.generic import OutputRecorder
        except ImportError:
            return set()

    replacement_classes = replacement_classes or {}
    target_names = set()

    def retarget(target):
        # Keep matching the previous generation's class: models built from it are still alive.
        targets = target if isinstance(target, tuple) else (target,)
        out = []
        for cls in targets:
            target_names.add(cls.__name__)
            replacement = replacement_classes.get(cls.__name__)
            if replacement is None or replacement is cls:
                out.append(cls)
                continue
            out.append(replacement)
            if cls.__module__ == replacement.__module__ and cls.__module__.startswith("unsloth_compiled_"):
                out.append(cls)
        out = tuple(dict.fromkeys(out))
        return out[0] if len(out) == 1 and not isinstance(target, tuple) else out

    def patch_capture_spec(spec):
        if isinstance(spec, list):
            return [patch_capture_spec(x) for x in spec]
        if isinstance(spec, OutputRecorder) and spec.target_class is not None:
            spec.target_class = retarget(spec.target_class)
        elif isinstance(spec, type) or (
            isinstance(spec, tuple) and spec and all(isinstance(c, type) for c in spec)
        ):
            return retarget(spec)
        elif isinstance(spec, tuple):
            return tuple(patch_capture_spec(x) for x in spec)
        return spec

    for item_name in dir(modeling_file):
        try:
            item = getattr(modeling_file, item_name)
            capture_flags = getattr(item, "_can_record_outputs", None)
        except Exception:
            continue
        if not isinstance(capture_flags, dict):
            continue
        for flag_name, capture_spec in capture_flags.items():
            capture_flags[flag_name] = patch_capture_spec(capture_spec)
    return target_names


def calls_output_capture_target(init, source, target_names):
    """Detect direct calls to submodules targeted by Transformers output hooks."""
    # @capture_outputs installs the hooks itself, even if submodules are built indirectly.
    if re.search(r"^\s*@capture_outputs\b", source, flags=re.MULTILINE):
        return True
    for target_name in target_names:
        assigned_names = re.findall(
            rf"self\.([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:[A-Za-z_][A-Za-z0-9_]*\.)*{re.escape(target_name)}\(",
            init,
        )
        for assigned_name in assigned_names:
            if f"self.{assigned_name}(" in source:
                return True
    return False


def _install_patched_forward(model_location, module, forward, combined_module):
    """Bind one rewritten forward everywhere the old one is reachable."""
    exec(
        f"{model_location}.torch.nn.{module}.forward = forward",
        globals(),
        locals(),
    )
    try:
        exec(f"{model_location}.nn.{module}.forward = forward", globals(), locals())
    except:
        pass
    if combined_module is not None:
        exec(
            f"combined_module.torch.nn.{module}.forward = forward",
            globals(),
            locals(),
        )
        try:
            exec(f"combined_module.nn.{module}.forward = forward", globals(), locals())
        except:
            pass
    pass


def _batchnorm_input_needs_cast(module, tensor):
    """Mirrors the disable=False source rewrite cast in _patch_torch_dtype_modules."""
    weight = getattr(module, "weight", None)
    if weight is None or tensor.dtype == weight.dtype:
        return False
    bias = getattr(module, "bias", None)
    native = (
        weight.dtype == torch.float32
        and tensor.dtype in (torch.float16, torch.bfloat16)
        and not weight.requires_grad
        and (bias is None or not bias.requires_grad)
    )
    return not native


def _no_autocast_device_types():
    # Device types torch.is_autocast_enabled raises on (meta; mps on torch 2.4).
    # A denylist so a renamed privateuse1 backend is still asked.
    names = (
        "cpu", "cuda", "mkldnn", "opengl", "opencl", "ideep", "hip", "fpga",
        "maia", "xla", "vulkan", "metal", "xpu", "mps", "meta", "hpu", "ve",
        "lazy", "ipu", "mtia", "privateuseone",
    )
    found = []
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "mkldnn" is deprecated
        for name in names:
            try:
                torch.is_autocast_enabled(name)
            except Exception:
                found.append(name)
    return tuple(found)


_NO_AUTOCAST_DEVICE_TYPES = _no_autocast_device_types()


def _conv_autocast_eligible(tensor, weight):
    # Autocast lowers a conv only when it is enabled on this device and both operands are real
    # fp32 / fp16 / bf16 (float64, complex and integer ops keep their dtype).
    return (
        tensor.device.type not in _NO_AUTOCAST_DEVICE_TYPES
        and torch.is_autocast_enabled(tensor.device.type)
        and tensor.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)
    )


def _dtype_safe_forward(original_forward, is_conv, disable, is_batchnorm = False):
    """The dtype casts of the source rewrite, without needing the source.

    Same three shapes: a conv casts its input to the weight dtype and the
    result back (to autocast's dtype under autocast, as stock conv does);
    an eager norm does the same but only when it is affine; a
    compiled norm only casts the result, since casting in changes batched
    numerics.

    The tensor is taken by whatever name the original declares, because these
    are public forwards: `RMSNorm.forward(self, x)` and `rms_norm(x = t)` both
    work today and a hard-coded `input` would start raising TypeError.

    BatchNorm casts in both modes: F.batch_norm has no autocast rule, so a
    float32 input into a bfloat16 weight raises even compiled.
    """
    try:
        first = list(inspect.signature(original_forward).parameters)[1]
    except Exception:
        first = "input"

    def forward(self, *args, **kwargs):
        if args:
            tensor, rest = args[0], args[1:]
        elif first in kwargs:
            tensor, rest = kwargs.pop(first), ()
        else:
            # Not a shape we know how to cast; leave it entirely alone.
            return original_forward(self, *args, **kwargs)
        original_dtype = tensor.dtype
        if is_conv:
            if _conv_autocast_eligible(tensor, self.weight):
                original_dtype = torch.get_autocast_dtype(tensor.device.type)
            tensor = tensor.to(self.weight.dtype)
        elif disable and getattr(self, "weight", None) is not None:
            tensor = tensor.to(self.weight.dtype)
        elif is_batchnorm and _batchnorm_input_needs_cast(self, tensor):
            tensor = tensor.to(self.weight.dtype)
        return original_forward(self, tensor, *rest, **kwargs).to(original_dtype)

    forward.__unsloth_dtype_wrapped__ = True
    # `disable` is baked into the closure; a same-process reload wraps the original, not this.
    forward.__unsloth_dtype_disable__ = disable
    forward.__unsloth_dtype_original__ = original_forward
    return forward


def _patch_torch_dtype_modules(
    model_location,
    functions,
    torch_compile_options,
    compile_torch_modules,
    disable,
    combined_module,
):
    """Patch torch.nn conv / norm forwards for mixed-precision dtypes.

    Lifted out of ``unsloth_compile_transformers`` unchanged so the
    unreadable-source path can still run it: these rewrites read torch's
    own source, never the model's, so they work when the model's does not.
    """
    # These rewrites never compile (add_torch_compile=False), so run them even
    # when compiling is disabled: norms are fp32 upcast at load regardless, and
    # eager F.layer_norm crashes on bf16 activations against fp32 weights.
    if compile_torch_modules:
        if not disable:
            # Compiled global F.layer_norm: only when compiling is allowed
            from .patch_torch_functions import patch_torch_functions

            patch_torch_functions()

        _conv_modules = frozenset([
            "Conv1d", "Conv2d", "Conv3d",
            "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d",
        ])
        for module in _patch_functions:
            try:
                source = eval(f"{model_location}.torch")
            except:
                continue
            if not hasattr(source, "nn"):
                continue
            if not hasattr(source.nn, module):
                continue
            function = eval(f"source.nn.{module}")
            if not hasattr(function, "forward"):
                continue
            if hasattr(function.forward, "get_compiler_config"):
                continue
            if getattr(function.forward, "__unsloth_dtype_wrapped__", False):
                if getattr(function.forward, "__unsloth_dtype_disable__", None) == disable:
                    continue
                # Compile mode changed since the wrapper was built. Rebuild from
                # the original so the casts match, and so wrappers never stack.
                _install_patched_forward(
                    model_location,
                    module,
                    _dtype_safe_forward(
                        function.forward.__unsloth_dtype_original__,
                        module in _conv_modules,
                        disable,
                        is_batchnorm = module.startswith("BatchNorm"),
                    ),
                    combined_module,
                )
                continue

            # Pin the pristine forward before any rewrite, and mark whatever
            # each branch installs with it, or a second pass reads its own
            # output back through inspect.getsource(). This does run twice:
            # loader.py prepends "siglip", so vision loads patch torch.nn twice.
            original_forward = function.forward
            try:
                source = inspect.getsource(original_forward).rstrip()
            except (OSError, TypeError, tokenize.TokenError):
                # A forward built by exec, or one whose file has gone. Unguarded
                # the OSError propagates out of FastModel.from_pretrained and
                # the model does not load, over source we only wanted in order
                # to patch a dtype cast. `get_compiler_config` above only covers
                # torch.compile wrappers.
                #
                # TokenError subclasses Exception directly, so neither catch above sees it: getsource
                # can read our generated forward mid-rewrite. linecache.checkcache() is NOT the fix (findsource calls it).
                #
                # The precondition is not fully characterised: two plain Qwen
                # loads do not trigger it, and after such a load no torch.nn
                # forward is unreadable (both measured). This guards a state we
                # have seen, not a theory about how it arises.
                #
                # Skipping would only move the failure to the first forward, so
                # wrap instead: the casts do not need the source, only the
                # rewrite does.
                _install_patched_forward(
                    model_location,
                    module,
                    _dtype_safe_forward(
                        original_forward,
                        module in _conv_modules,
                        disable,
                        is_batchnorm = module.startswith("BatchNorm"),
                    ),
                    combined_module,
                )
                continue

            if module in _conv_modules:
                # Conv modules: cast input to weight dtype before the conv op,
                # then cast output back to original input dtype. This prevents
                # dtype mismatches under mixed-precision autocast (eg bf16
                # weight + fp16 input crashes F.conv1d). Under autocast, return
                # autocast's dtype as stock conv does, so float32 input_features
                # don't keep the conv stem in float32.
                lines = source.split("\n")
                def_line = lines[0]
                body_lines = lines[1:]
                first_body = next((l for l in body_lines if l.strip()), "")
                body_indent = first_body[:len(first_body) - len(first_body.lstrip())]
                prologue = [
                    body_indent + "original_dtype = input.dtype",
                    body_indent + "if _conv_autocast_eligible(input, self.weight): "
                    "original_dtype = torch.get_autocast_dtype(input.device.type)",
                    body_indent + "input = input.to(self.weight.dtype)",
                ]
                source = "\n".join([def_line] + prologue + body_lines)
                append_str = ".to(original_dtype)\n"
                # Imported, not baked in: it depends on the installed torch.
                extra_prepend = "from unsloth_zoo.compiler import _conv_autocast_eligible\n"
            else:
                extra_prepend = ""
                # Norm modules: detect the actual parameter name (input or x)
                import re as _re
                m = _re.search(r"def forward\(self,\s*(\w+)", source)
                param_name = m.group(1) if m else "input"
                # F.batch_norm has no autocast rule, so a float32 input against a bfloat16 weight
                # (Canary's conformer under QLoRA) raises compiled too; matching dtypes make the cast a no-op.
                if disable or module.startswith("BatchNorm"):
                    # Eager F.layer_norm needs input dtype == weight dtype: cast in
                    # and out. Compiled path left untouched (adding the cast there
                    # changes batched numerics). weight is None when affine=False.
                    lines = source.split("\n")
                    def_line = lines[0]
                    body_lines = lines[1:]
                    first_body = next((l for l in body_lines if l.strip()), "")
                    body_indent = first_body[:len(first_body) - len(first_body.lstrip())]
                    cast_if = "self.weight is not None"
                    if not disable:
                        # fp16/bf16 into frozen fp32 params is native mixed precision (no fp32 input copy).
                        # Trainable params keep the cast: CUDA returns their grads at input-dtype precision.
                        cast_if += (
                            f" and {param_name}.dtype != self.weight.dtype and not ("
                            f"self.weight.dtype == torch.float32 and "
                            f"{param_name}.dtype in (torch.float16, torch.bfloat16) and "
                            f"not self.weight.requires_grad and "
                            f"(self.bias is None or not self.bias.requires_grad))"
                        )
                    prologue = [
                        body_indent + f"original_dtype = {param_name}.dtype",
                        body_indent + f"if {cast_if}: {param_name} = {param_name}.to(self.weight.dtype)",
                    ]
                    source = "\n".join([def_line] + prologue + body_lines)
                    append_str = ".to(original_dtype)\n"
                else:
                    append_str = f".to({param_name}.dtype)\n"

            forward = create_new_function(
                module,
                source,
                model_location,
                functions,
                prepend=_license_header
                + f"\ntorch_compile_options = {torch_compile_options}\n"
                + extra_prepend,
                append=append_str,
                overwrite=False,
                add_torch_compile=False,
            ).forward

            # Same markers _dtype_safe_forward() sets, so the guard above covers
            # this branch. Without them a second pass stacks another dtype
            # prologue and a bf16 activation comes back fp32. Carries the
            # pristine forward, so a later mode change rebuilds from torch's
            # source rather than from a rewrite.
            forward.__unsloth_dtype_wrapped__ = True
            forward.__unsloth_dtype_disable__ = disable
            forward.__unsloth_dtype_original__ = original_forward

            _install_patched_forward(
                model_location, module, forward, combined_module
            )
        pass
    pass


def _install_lora_forward_variant(function, previous_forward, forward):
    """Switch PEFT's LoRA forward; live layers (and modules, for later get_peft_model) keep their variant."""
    variants = dict(getattr(previous_forward, "_unsloth_variants", None) or {
        previous_forward._unsloth_force_float32: previous_forward,
    })
    flag = forward._unsloth_force_float32
    variants[flag] = forward
    previous_flag = previous_forward._unsloth_force_float32
    # type(), not isinstance: proxies and deprecated objects answer __class__ with errors / warnings.
    for module in gc.get_objects():
        if not issubclass(type(module), torch.nn.Module) or "_unsloth_force_float32" in module.__dict__:
            continue
        base_layer = module.__dict__.get("_modules", {}).get("base_layer")
        stamp = getattr(base_layer, "__dict__", {}).get("_unsloth_force_float32", previous_flag)
        module.__dict__["_unsloth_force_float32"] = stamp

    def unsloth_forward(self, x, *args, **kwargs):
        stamp = getattr(self, "_unsloth_force_float32", None)
        if stamp is None:
            stamp = getattr(getattr(self, "base_layer", None), "_unsloth_force_float32", None)
        variant = variants.get(stamp, forward)
        return variant(self, x, *args, **kwargs)

    for key in ("_unsloth_force_float32", "_unsloth_original_forward",
                "_unsloth_torch_compile_options", "_unsloth_integer_input"):
        if hasattr(forward, key):
            setattr(unsloth_forward, key, getattr(forward, key))
    unsloth_forward._unsloth_variants = variants
    function.forward = unsloth_forward


def _reconcile_lora_forwards():
    """PEFT's LoRA forwards are global: another model family's load may have rebuilt them under the
    other UNSLOTH_FORCE_FLOAT32, so an unchanged modeling file still rebuilds stale ones."""
    force_float32 = os.environ.get("UNSLOTH_FORCE_FLOAT32", "0")
    try:
        layers = get_lora_layer_modules()
    except Exception:
        return
    for function, parent, child in layers:
        forward = getattr(function, "forward", None)
        stamped = getattr(forward, "_unsloth_force_float32", None)
        if stamped is not None and stamped != force_float32:
            options = getattr(forward, "_unsloth_torch_compile_options", None)
            if options is not None:
                patch_lora_forwards(options)
            return


# model_location -> {(dict name or None, key): original}, recorded before the first replacement.
_MODELING_FILE_ORIGINALS = {}
# model_location -> _compiled_source_key(); not an attribute: dir() argsort reorders imports.
_MODELING_FILE_KEYS = {}


def _sync_package_classes(modeling_file, model_location, names):
    """Point the packages above modeling_file at its current classes; lazy packages cache what they were asked for."""
    parts = model_location.split(".")
    for end in range(len(parts) - 1, 0, -1):
        package = sys.modules.get(".".join(parts[:end]))
        if package is None:
            continue
        # vars(), not getattr: a lazy package would import whatever it is asked for.
        exported = vars(package)
        for name in names:
            held, current = exported.get(name), vars(modeling_file).get(name)
            if held is current or not isinstance(held, type) or not isinstance(current, type):
                continue
            if held.__module__ == modeling_file.__name__ or held.__module__.rsplit(".", 1)[
                -1
            ].startswith("unsloth_compiled_module_"):
                exported[name] = current


def _compiled_source_key():
    """Env decisions baked into the generated module source at compile time."""
    return (
        os.environ.get("UNSLOTH_FORCE_FLOAT32", "0"),
        os.environ.get("UNSLOTH_FORCE_CUSTOM_DTYPE", ""),
    )


def _unpatch_modeling_file(modeling_file, model_location = None):
    """Restore modeling_file originals and rerun pre_compile patches so the next pass regenerates. The originals are
    keyed by the location the compiler resolved (a registered native module's alias can differ from __name__)."""
    originals = _MODELING_FILE_ORIGINALS.get(model_location or modeling_file.__name__)
    if originals is None:
        originals = _MODELING_FILE_ORIGINALS.get(modeling_file.__name__, {})
    for (container, key), value in originals.items():
        try:
            if container is None:
                setattr(modeling_file, key, value)
            else:
                getattr(modeling_file, container)[key] = value
        except Exception:
            pass
    _sync_package_classes(
        modeling_file,
        model_location or modeling_file.__name__,
        [key for container, key in originals if container is None],
    )
    vars(modeling_file).pop("__UNSLOTH_PATCHED__", None)
    from unsloth_zoo.temporary_patches import TEMPORARY_PATCHES

    for temporary_patch in TEMPORARY_PATCHES:
        try:
            if "phase" in inspect.signature(temporary_patch).parameters:
                temporary_patch(phase="pre_compile")
            else:
                temporary_patch()
        except Exception:
            pass


def _unsloth_num_gpus_used(model):
    """Accelerators holding the model's parameters, for the training banner. Host RAM (16-bit masters an int8 /
    fp8 LoRA base offloads) and meta tensors are not GPUs; a CPU-only run still reports 1."""
    devices = set()
    for p in model.parameters():
        device = getattr(p, "device", None)
        if device is not None and device.type not in ("cpu", "meta"):
            devices.add(device)
    return max(len(devices), 1)


# transformers < 5.27.1: a length-less dataloader running out mid window never steps the leftover batches, so their
# gradients leak into the next epoch. 5.3+ moved the loop into `_run_epoch` (patched by Unsloth at import).
_GA_SYNC_LINE = re.compile(
    r"do_sync_step = \(step \+ 1\) % (?:self\.)?args\.gradient_accumulation_steps == 0 or \(step \+ 1\) == steps_in_epoch"
)
_GA_ALREADY_SYNCED = re.compile(r"if i == len\(batch_samples\) - 1:\s*\n\s*do_sync_step = True")
_GA_WINDOW_LOOP = "for i, inputs in enumerate(batch_samples):"


def sync_short_accumulation_windows(source):
    """`source` with the window's last batch added to the sync condition; unchanged where it does not apply."""
    if os.environ.get("UNSLOTH_GA_WINDOW_SYNC", "1").strip().lower() in ("0", "false", "no", "off"):
        return source
    if _GA_WINDOW_LOOP not in source or _GA_ALREADY_SYNCED.search(source):
        return source
    matches = _GA_SYNC_LINE.findall(source)
    if len(matches) != 1:
        return source
    return source.replace(matches[0], matches[0] + " or i == len(batch_samples) - 1", 1)


@_compile_versions_scope
def unsloth_compile_transformers(
    model_type: str = "llama",
    sdpa_dynamic_mask: bool = True,
    sdpa_bool_masks: bool = True,
    sdpa_gqa_replace: bool = True,
    sdpa_dynamic_compile: bool = True,
    compile_attention: bool = True,
    disable_causal_masks: bool = True,
    compile_torch_modules: bool = True,
    compile_custom_modules: bool = True,
    compile_function_calls: bool = True,
    fuse_lm_head: bool = True,
    gradient_checkpointing: bool = True,
    manual_replacements: bool = True,
    fast_lora_forwards: bool = True,
    fast_residual_stream: bool = False,
    accurate_accumulation: bool = True,
    epilogue_fusion: bool = True,
    max_autotune: bool = False,
    shape_padding: bool = True,
    cudagraphs: bool = False,
    debug: bool = False,
    fullgraph: bool = True,
    import_from_cache: bool = False,
    disable: bool = False,
    return_logits: bool = False,
    supports_sdpa: list = None,
):
    from transformers import logging as transformers_logging

    try:
        model_logger = transformers_logging.get_logger(f"modeling_{model_type}")
    except:
        return
    # All Unsloth Zoo code licensed under LGPLv3
    # UNSLOTH_COMPILE_DISABLE only drops torch.compile; rewritten forwards still run eagerly.
    full_disable = disable
    disable = full_disable or os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial")
    if fast_residual_stream:
        raise NotImplementedError(
            "Unsloth: Fast residual stream optimization makes things slower!"
        )
    pass

    # `get_transformers_model_type` in hf_utils.py already validates this, but that is
    # the producer and this is the sink: `model_type` is a plain parameter here, and it
    # reaches both an import path (below) and the compiled-cache filename
    # `f"{COMBINED_UNSLOTH_NAME}_{model_type}"`, which is os.path.join'd. Re-check it so
    # the sink defends itself rather than trusting every caller to have gone through the
    # choke point.
    #
    # `return`, not `raise`. This function is exported, and 38 of the model_type values
    # transformers itself ships are hyphenated (`lfm2-vl`,
    # `audio-spectrogram-transformer`, ...). A direct caller passing a raw
    # `config.model_type` used to get a silent skip here, because the import below
    # raises ModuleNotFoundError for any name that is not a plain module name, and that
    # happens before the filename is ever built. Raising would turn that skip into a
    # hard failure for real model types. Returning keeps the old behaviour exactly and
    # still stops the value short of the os.path.join.
    if not re.fullmatch(r"[a-z0-9_]+", str(model_type)):
        return

    model_location, modeling_file = resolve_modeling_module(model_type)
    if modeling_file is None:
        return
    # Later `eval(model_location)` calls need `transformers` bound in globals
    exec("import transformers", globals())
    if hasattr(modeling_file, "__UNSLOTH_PATCHED__") and _MODELING_FILE_KEYS.get(
        model_location, _compiled_source_key()
    ) != _compiled_source_key():
        _unpatch_modeling_file(modeling_file, model_location)
    if not hasattr(modeling_file, "__UNSLOTH_PATCHED__"):
        _MODELING_FILE_ORIGINALS.pop(model_location, None)
    disable_compile_functions = set(DISABLE_COMPILE_FUNCTIONS)
    disable_compile_functions.update(DISABLE_COMPILE_MODEL_FUNCTIONS.get(model_type, ()))
    function_source_rewrites = model_function_source_rewrites(modeling_file, model_type)
    disable_compile_functions.difference_update(function_source_rewrites)
    module_forward_rewrites = module_forward_source_rewrites(modeling_file, model_type)
    module_eager_rewrites = module_forward_eager_rewrites(modeling_file, model_type)

    if hasattr(modeling_file, "__UNSLOTH_PATCHED__"):
        if (not full_disable) and fast_lora_forwards:
            _reconcile_lora_forwards()
        # Get __UNSLOTH_SUPPORTS_SDPA__
        if hasattr(modeling_file, "__UNSLOTH_SUPPORTS_SDPA__"):
            if supports_sdpa is not None:
                assert type(supports_sdpa) is list and len(supports_sdpa) == 1
                supports_sdpa[0] = modeling_file.__UNSLOTH_SUPPORTS_SDPA__
        return
    pass

    # Use transformers model_type logger to suppress message: Remove `use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`
    exec(
        "model_logger.addFilter(HideLoggingMessage('`use_cache`'))", globals(), locals()
    )
    # Use transformers model_type logger to suppress message: You have set `compile_config`, but we are unable to meet the criteria for compilation.
    exec(
        "model_logger.addFilter(HideLoggingMessage('compile_config'))",
        globals(),
        locals(),
    )

    # Instead of Inductor Compilation:
    try:
        import torch._inductor.async_compile
        from torch.hub import tqdm

        def replaced_tqdm(*args, **kwargs):
            kwargs["desc"] = "Unsloth: Compiling kernels"
            return tqdm(*args, **kwargs)

        torch._inductor.async_compile.tqdm = replaced_tqdm
    except:
        print("Unsloth: Failed editing tqdm to replace Inductor Compilation:")
    pass

    # torch_compile_options
    UNSLOTH_COMPILE_DEBUG = os.environ.get("UNSLOTH_COMPILE_DEBUG", "0") == "1"
    UNSLOTH_COMPILE_MAXIMUM = os.environ.get("UNSLOTH_COMPILE_MAXIMUM", "0") == "1"
    UNSLOTH_COMPILE_IGNORE_ERRORS = (
        os.environ.get("UNSLOTH_COMPILE_IGNORE_ERRORS", "0") == "1"
    )
    UNSLOTH_ENABLE_LOGGING = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"
    torch_compile_options = get_torch_compile_options(
        epilogue_fusion=epilogue_fusion,
        max_autotune=max_autotune,
        shape_padding=shape_padding,
        debug=UNSLOTH_COMPILE_DEBUG,
        cudagraphs=cudagraphs,
        coordinate_descent_tuning=UNSLOTH_COMPILE_MAXIMUM,
        logging=UNSLOTH_ENABLE_LOGGING,
        combo_kernels=combo_kernels_supported(),  # Off before torch 2.10: incompatible gradient sizes on 2.6
        group_fusion=True,
        memory_planning=True,
        multi_kernel=False,  # Sometimes fails
        use_block_ptr=False,  # Sometimes fails
    )

    # Pre-load persisted torch.compile artifacts (Mega-cache) for this exact
    # environment + model + compile configuration. This runs during
    # from_pretrained, strictly before any @torch.compile region executes, so
    # a hit lets the first training step skip Inductor codegen and Triton
    # autotuning. A miss is silent and falls back to a normal local compile;
    # the artifacts are then saved at process exit for the next run.
    # On by default on POSIX; opt-in (=1) on Windows; kill switch =0. See compile_cache.py.
    try:
        from .compile_cache import megacache_load
        # Env vars override these arguments below (and the generated forwards
        # branch on UNSLOTH_RETURN_HIDDEN_STATES), so key on the EFFECTIVE
        # values or one mode's bundle would be a false hit for another.
        _effective_fullgraph = os.environ.get(
            "UNSLOTH_FULLGRAPH", "1" if fullgraph else "0"
        ) == "1"
        _effective_return_logits = os.environ.get(
            "UNSLOTH_RETURN_LOGITS", "1" if return_logits else "0"
        ) == "1"
        _return_hidden_states = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"
        megacache_load(
            model_type,
            compile_kwargs = {
                "sdpa_dynamic_mask"     : sdpa_dynamic_mask,
                "sdpa_bool_masks"       : sdpa_bool_masks,
                "sdpa_gqa_replace"      : sdpa_gqa_replace,
                "sdpa_dynamic_compile"  : sdpa_dynamic_compile,
                "compile_attention"     : compile_attention,
                "disable_causal_masks"  : disable_causal_masks,
                "compile_torch_modules" : compile_torch_modules,
                "compile_custom_modules": compile_custom_modules,
                "compile_function_calls": compile_function_calls,
                "fuse_lm_head"          : fuse_lm_head,
                "gradient_checkpointing": gradient_checkpointing,
                "manual_replacements"   : manual_replacements,
                "fast_lora_forwards"    : fast_lora_forwards,
                "fast_residual_stream"  : fast_residual_stream,
                "accurate_accumulation" : accurate_accumulation,
                "fullgraph"             : _effective_fullgraph,
                "disable"               : disable,
                "return_logits"         : _effective_return_logits,
                "return_hidden_states"  : _return_hidden_states,
            },
            torch_compile_options = torch_compile_options,
        )
    except Exception as _megacache_error:
        if UNSLOTH_ENABLE_LOGGING:
            print(f"Unsloth: Mega-cache skipped ({_megacache_error})")
    pass

    # Compile timm models
    compile_timm_models(UNSLOTH_ENABLE_LOGGING, torch_compile_options)

    # Disable compiling mamba type models
    has_causal_conv1d = compile_causal_conv1d(UNSLOTH_ENABLE_LOGGING)
    has_mamba_ssm = compile_mamba_ssm(UNSLOTH_ENABLE_LOGGING)
    _try_disable_hub_mamba_ssm_kernels(modeling_file, UNSLOTH_ENABLE_LOGGING)
    has_fla_no_autotune = compile_fla_no_autotune(UNSLOTH_ENABLE_LOGGING)

    # Return logits
    UNSLOTH_RETURN_LOGITS = "0" if not return_logits else "1"
    if "UNSLOTH_RETURN_LOGITS" not in os.environ:
        os.environ["UNSLOTH_RETURN_LOGITS"] = UNSLOTH_RETURN_LOGITS
    else:
        UNSLOTH_RETURN_LOGITS = os.environ["UNSLOTH_RETURN_LOGITS"] == "1"
    pass

    # Fullgraph
    UNSLOTH_FULLGRAPH = "1" if fullgraph else "0"
    if "UNSLOTH_FULLGRAPH" not in os.environ:
        os.environ["UNSLOTH_FULLGRAPH"] = UNSLOTH_FULLGRAPH
    else:
        UNSLOTH_FULLGRAPH = os.environ["UNSLOTH_FULLGRAPH"]
    pass
    UNSLOTH_FULLGRAPH = UNSLOTH_FULLGRAPH == "1"

    # Not gated on UNSLOTH_COMPILE_DISABLE: the addmm forward needs no torch.compile, and PEFT's own runs fp32 GEMMs.
    if (not full_disable) and fast_lora_forwards:
        print("Unsloth: Patching LoRA to make it faster")
        patch_lora_forwards(torch_compile_options)
    pass

    modeling_file.__UNSLOTH_PATCHED__ = True
    _MODELING_FILE_KEYS[model_location] = _compiled_source_key()
    functions = dir(modeling_file)
    try:
        full_source = inspect.getsource(modeling_file)
    except (OSError, TypeError, tokenize.TokenError) as exception:
        # Everything below is source-level feature detection, so with no source
        # there is nothing to do. Unguarded the OSError propagates out of
        # FastModel.from_pretrained and the model fails to LOAD, over a file we
        # only wanted in order to make it faster.
        #
        # TokenError is dead here (module: getsourcelines never calls getblock), kept for symmetry.
        #
        # Return rather than continue with an empty string: checks of the form
        # `"_supports_sdpa = False" not in full_source` are TRUE on empty and
        # would enable a path the model never claimed to support.
        logger.warning(
            f"Unsloth: Could not read the source of {getattr(modeling_file, '__name__', modeling_file)} "
            f"({type(exception).__name__}: {exception}), so source-level "
            f"optimisations are skipped for it. The model still works."
        )
        # Say so explicitly: the caller seeds this True and only the normal
        # path writes it, so returning silently leaves SDPA selected for a
        # model that never claimed it. Eager is always available.
        modeling_file.__UNSLOTH_SUPPORTS_SDPA__ = False
        if supports_sdpa is not None:
            assert type(supports_sdpa) is list and len(supports_sdpa) == 1
            supports_sdpa[0] = False
        # These read torch's source, not the model's, so they still work here.
        _patch_torch_dtype_modules(
            model_location,
            functions,
            torch_compile_options,
            compile_torch_modules,
            disable,
            None,
        )
        return

    # Order by definition position. A bare-name find() also matches
    # forward references in annotations, docstrings and type unions,
    # which can land subclasses before their base class and raise
    # NameError at cache import. Match the definition forms first.
    def _def_pos(name):
        for prefix in (f"class {name}(", f"class {name}:", f"def {name}("):
            i = full_source.find(prefix)
            if i != -1:
                return i
        # Module-level aliases without a def/class fall back to bare name.
        i = full_source.find(name)
        return i if i != -1 else len(full_source)

    functions = list(
        np.array(functions)[np.argsort([_def_pos(x) for x in functions])]
    )
    ordered_functions = functions.copy()

    # Check layernorms for float32 / float16
    # Sets UNSLOTH_HIGH_PRECISION_LAYERNORM
    higher_precision_layernorms(full_source)

    # If mamba type, but no fast causal functions, warn!
    if not has_causal_conv1d and (
        "causal_conv1d_fn" in full_source or "causal_conv1d_update" in full_source
    ):
        print(
            "**********\n"
            "Unsloth: Please install `causal_conv1d` to speed up Mamba training via `pip install causal_conv1d`\n"
            "If you don't, training will still work, just might be slower for Mamba type models.\n"
            "**********\n"
        )
    pass

    # If mamba type, but no fast causal functions, warn!
    if not has_mamba_ssm and (
        "mamba_chunk_scan_combined" in full_source
        or "mamba_split_conv1d_scan_combined" in full_source
        or "selective_state_update" in full_source
    ):
        print(
            "**********\n"
            "Unsloth: Please install `mamba_ssm` to speed up Mamba training via `pip install mamba_ssm`\n"
            "If you don't, training will still work, just might be slower for Mamba type models.\n"
            "**********\n"
        )
    pass

    # Get class LlamaAttention(nn.Module)
    torch_modules = re.findall(r"class ([^\s]{1,})\(.+?\.Module\)", full_source)
    # Also get class LlamaSdpaAttention(LlamaAttention)
    inherited_class = (
        "(?:"
        + "|".join(re.findall(r"class ([^\s]{1,})\(.+?\.Module\)", full_source))
        + ")"
    )
    inherited_modules = re.findall(
        r"class ([^\s]{1,})\(" + inherited_class + r"\)", full_source
    )
    # OrderedSet
    torch_modules = list(dict.fromkeys(torch_modules + inherited_modules))
    # Get all functions as well
    functions = [
        x
        for x in functions
        if x not in torch_modules
        or not compile_torch_modules
        or not compile_custom_modules
    ]

    # Get all PreTrainedModel classes
    pretrained_modules = re.findall(
        r"class ([^\s]{1,})\(.+?PreTrainedModel\)", full_source
    )

    # Remove if no forward function
    final_torch_modules = []
    for module in torch_modules:
        source = eval(f"modeling_file.{module}")
        if hasattr(source, "forward"):
            final_torch_modules.append(module)
    pass
    torch_modules = final_torch_modules

    # Remove functions which have gradient checkpointing in them
    # Also check if it's an attention module
    gradient_checkpointed_modules = []
    scaled_dot_product_attention_modules = []
    sdpa_capable_attention_modules = []
    full_attention_modules = []
    router_logit_cast_modules = []
    rnn_modules = []
    file_refuses_sdpa = "_supports_sdpa = False" in full_source

    for module in torch_modules:
        source = eval(f"modeling_file.{module}")
        try:
            source = _class_source(source)
        except:
            continue
        if "_gradient_checkpointing_func" in source:
            gradient_checkpointed_modules.append(module)
        elif re.search(r"\bnn\.(?:LSTM|GRU|RNN)\(", source):
            # Dynamo refuses to trace RNN modules (EnCodec's EncodecLSTM in MusicGen).
            rnn_modules.append(module)
        elif (
            "scaled_dot_product_attention" in source
            or "ALL_ATTENTION_FUNCTIONS" in source
        ) and not file_refuses_sdpa:
            # Must add _supports_sdpa check since now all modules use ALL_ATTENTION_FUNCTIONS
            scaled_dot_product_attention_modules.append(module)
            sdpa_capable_attention_modules.append(module)
        elif _dispatches_attention_at_runtime(source) and not any(
            module.endswith(x) for x in DISABLE_COMPILE_MODULES
        ):
            # ALL_ATTENTION_FUNCTIONS follows each module's (sub-)config, so a file-level
            # `_supports_sdpa = False` must not drop them. They do not vote on supports_sdpa.
            scaled_dot_product_attention_modules.append(module)
        elif (
            "nn.functional.softmax" in source
            or "flash_attn_varlen_func" in source
            or "_flash_attention_forward" in source
        ):
            # Check if TopK is used so Router actually
            if "torch.topk" in source:
                pass
            else:
                full_attention_modules.append(module)
        elif "routing_weights.to" in source:
            router_logit_cast_modules.append(module)
    pass
    removal = set(
        scaled_dot_product_attention_modules
        + full_attention_modules
        + gradient_checkpointed_modules
        + rnn_modules
    )
    torch_modules = [x for x in torch_modules if x not in removal]

    # Check SDPA to load as eager or SDPA (Pixtral / Mistral 3 for eg doesn't have SDPA)
    #
    # Three upstream shapes to consider:
    #   1. Pre-4.50 transformers declares `_supports_sdpa = True` (or False)
    #      directly on the modeling class. This branch reads the marker
    #      out of the source string.
    #   2. transformers 4.50+ moved per-attention dispatch to
    #      `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS` (the
    #      "attention interface" refactor). The `_supports_sdpa` class
    #      attribute is gone from most models; SDPA is selected at runtime
    #      based on `attn_implementation` and whether "sdpa" is registered
    #      in ALL_ATTENTION_FUNCTIONS.
    #   3. Hybrid models that mix old + new (e.g. an embedded vision
    #      tower carrying the legacy marker while the LM head uses
    #      ALL_ATTENTION_FUNCTIONS).
    #
    # Strategy:
    #   * If the legacy marker is present, use it (preserves old
    #     behaviour exactly).
    #   * Otherwise, if zoo already detected scaled_dot_product_attention
    #     modules in the source, assume SDPA is available (this was the
    #     fallback even on the legacy branch).
    #   * As a third fallback, probe ALL_ATTENTION_FUNCTIONS for a
    #     registered "sdpa" entry. If it is registered, the model can
    #     use SDPA via the dispatcher even without the class-level marker.
    #   * Otherwise mark SDPA off.
    final_supports_sdpa = True
    if supports_sdpa is not None:
        assert type(supports_sdpa) is list and len(supports_sdpa) == 1
        if ("_supports_sdpa = True" in full_source) and (
            "_supports_sdpa = False" not in full_source
        ):
            if supports_sdpa[0] != False:
                supports_sdpa[0] = True
        elif len(sdpa_capable_attention_modules) != 0:
            if supports_sdpa[0] != False:
                supports_sdpa[0] = True
        elif _all_attention_functions_has_sdpa():
            # transformers 4.50+ ALL_ATTENTION_FUNCTIONS dispatch path.
            # The class-level marker is gone but the runtime SDPA
            # dispatch is still healthy; treat the model as SDPA-capable.
            if supports_sdpa[0] != False:
                supports_sdpa[0] = True
        else:
            supports_sdpa[0] = False
            final_supports_sdpa = False
    pass
    # Save supports_sdpa to solve secondary imports
    modeling_file.__UNSLOTH_SUPPORTS_SDPA__ = final_supports_sdpa

    # Get functions which are called
    called_functions = []
    function_is_defined = _def_prefix_checker(full_source)
    for function in functions:
        # `called` needs `<function>(` and both must match; one match of each is enough.
        if function + "(" not in full_source:
            continue
        # Start of text
        if not function_is_defined(function):
            continue
        # Disable self.
        called = re.search(
            r"[\s]{1,}" + re.escape(function) + r"\(.+?\)", full_source, flags=re.DOTALL
        )
        if called is not None:
            if function_defined_elsewhere(modeling_file, function):
                continue
            called_functions.append(function)
    pass

    # torch_compile_with_fallback only falls back on recompile limits, so these must be disabled.
    for function in data_dependent_helpers(modeling_file, called_functions):
        if function not in disable_compile_functions:
            print(
                f"Unsloth: Will not compile function {function} since "
                f"data-dependent operations are done."
            )
            disable_compile_functions.add(function)
    pass

    # Check if fullgraph can be used
    torch_modules = {x: True for x in torch_modules}
    disabled_attention_modules = (
        full_attention_modules
        + (scaled_dot_product_attention_modules if (disable or sdpa_dynamic_compile) else [])
        if compile_attention
        else []
    )
    torch_module_inits = {}
    for module in torch_modules.keys():
        source = eval(f"modeling_file.{module}")
        try:
            source = inspect.getsource(source.__init__)
        except:
            continue
        fullgraph = not ("nn.Linear" in source or "nn.ModuleList" in source)

        # Dynamo cannot inline a compile-disabled attention forward into a fullgraph region (UMT5LayerSelfAttention).
        if any(re.search(rf"\b{re.escape(x)}\(", source) for x in disabled_attention_modules):
            fullgraph = False
        torch_module_inits[module] = source

        # Eg SiglipVisionEmbeddings and CLIPVisionEmbeddings
        if str(module).endswith("VisionEmbeddings"):
            # sometimes we attach a post forward call to make sure requires grad is set
            # this breaks full graph mode and fails so instead we relax the full graph check
            # We attach via post forward call, since the forward call only passes keyword
            # arguments in transformers and pre_forward hook doesn't pass kwargs.
            fullgraph = False

        # Check if other modules is used as well
        for another_module in torch_modules:
            if another_module in source:
                fullgraph = fullgraph and torch_modules[another_module]
        pass
        torch_modules[module] = fullgraph if UNSLOTH_FULLGRAPH else False
    pass
    disabled_attention_wrappers = modules_wrapping_disabled_attention(
        torch_module_inits, disabled_attention_modules
    )

    # Get other classes
    other_classes = re.findall(r"class ([^\s]{1,})\(.+?\)", full_source)
    other_classes = [
        x for x in other_classes if x not in torch_modules and x not in removal
    ]

    # Fix scaled dot product attention up if possible
    scaled_dot_product_attention_modules = {
        x: None for x in scaled_dot_product_attention_modules
    }
    disabled_scaled_dot_product_attention_modules = []

    for module in scaled_dot_product_attention_modules.keys():
        # Skip names that aren't runtime-accessible.
        try:
            source = eval(f"{model_location}.{module}")
        except AttributeError:
            continue
        try:
            source = inspect.getsource(source.forward)
        except:
            continue

        causal_mask_find = (
            r"(is_causal \= True if (.+?\_mask) is None and q_len \> 1 else False[\n\s]{1,})"
            r"([A-Za-z0-9\_]{1,}[\s]{1,}\=[\s]{1,}[A-Za-z\.]{1,}scaled\_dot\_product\_attention)"
            r"(.+?attn\_mask[\s]{0,}\=[\s]{0,})\2"
            r"(.+?is\_causal[\s]{0,}\=[\s]{0,})is\_causal"
        )

        scaled_dot_product_attention_find = (
            r"(\=[\s]{1,}[A-Za-z\.]{1,}scaled\_dot\_product\_attention)"
        )

        new_source = source
        if sdpa_dynamic_mask:
            new_source = re.sub(
                r"if output_attentions\:.+?return super\(\)\.forward.+?\)",
                "if output_attentions: raise RuntimeError('Unsloth: Not supported')",
                new_source,
                flags=re.DOTALL | re.MULTILINE,
            )
            new_source = sdpa_is_causal_as_bool(new_source)
        else:
            if len(re.findall(causal_mask_find, source, flags=re.DOTALL)) == 1:
                new_source = re.sub(
                    causal_mask_find,
                    r"\1\3\4None\5True",
                    source,
                    flags=re.DOTALL,
                )
                new_source = source
            else:
                new_source = re.sub(
                    scaled_dot_product_attention_find,
                    "= disable_compile_scaled_dot_product_attention",
                    source,
                    flags=re.DOTALL,
                )
                disabled_scaled_dot_product_attention_modules.append(module)
            pass
        pass
        # AMD ROCm: replace SDPA with amd-aiter Flash Attention if available.
        # Note: this fires on the model's compiled source after Unsloth's SDPA
        # rewriting. The Unsloth-rewritten SDPA calls carry attn_mask= or
        # is_causal=is_causal (variable, not literal True) and will not match
        # the aiter guards. User-added model code with bare
        # scaled_dot_product_attention(q, k, v, is_causal=True) will match.
        # A future PR can also rewrite the Unsloth SDPA shim to emit
        # is_causal=True literally where provably safe.
        new_source = replace_sdpa_with_amd_aiter(new_source)
        scaled_dot_product_attention_modules[module] = new_source
    pass

    all_standalone_classes = {}

    # Fix modules with _update_causal_mask if SDPA can be used with causal masks
    #
    # Two upstream shapes to detect:
    #   Old (transformers < 4.50 ish): the model class exposes a
    #     `_update_causal_mask` method that we replace with the no-op.
    #   New (modern Llama / Mistral / Qwen3 on transformers 4.50+):
    #     `_update_causal_mask` is gone; the model now calls
    #     `create_causal_mask` from `transformers.masking_utils` inside
    #     `forward`. We can't bind a method, but we CAN still mark the
    #     module as a causal-mask candidate so the downstream branch
    #     (line ~3815) gets a chance to no-op when the method exists,
    #     and otherwise the assignment-site `hasattr` guard short-circuits.
    remove_causal_masks = []
    if disable_causal_masks:
        for module in other_classes:
            # `other_classes` (from dir() / class regex) can include
            # names that aren't runtime-accessible: unbound entries in
            # __all__, or aliases that are missing on some transformers
            # versions.
            try:
                source = eval(f"{model_location}.{module}")
            except AttributeError:
                continue
            has_legacy_hook = hasattr(source, "_update_causal_mask")
            has_modern_create = False
            if not has_legacy_hook:
                # Modern shape probe: read forward source and look for the
                # `create_causal_mask` call (or one of its sibling helpers
                # from transformers.masking_utils that zoo already tracks
                # in `MASKING_UTILS_CALLS`). We only do this when the
                # legacy hook is absent so we don't pay the inspect.getsource
                # cost on the common path.
                try:
                    forward_src = inspect.getsource(source.forward)
                except Exception:
                    forward_src = ""
                has_modern_create = (
                    "create_causal_mask" in forward_src
                    or "transformers.masking_utils" in forward_src
                )
            if not (has_legacy_hook or has_modern_create):
                continue

            try:
                source = inspect.getsource(source.__init__)
            except:
                continue

            can_remove = True
            for x in disabled_scaled_dot_product_attention_modules:
                if x in source:
                    can_remove = False
                    break
            pass
            if can_remove:
                remove_causal_masks.append(module)
        pass
    pass

    # Remove modules which have attention mechanisms
    # since torch.compile will compile too many kernels
    bad_torch_modules = set()
    no_fullgraph_modules = set()
    # actively disable certain modules
    disable_modules = set()
    output_capture_target_names = patch_output_capture_targets(modeling_file)
    for module, fullgraph in torch_modules.items():
        try:
            source = eval(f"{model_location}.{module}")
        except AttributeError:
            continue
        if not hasattr(source, "forward"):
            continue
        try:
            init = inspect.getsource(source.__init__)
            source = inspect.getsource(source.forward)
        except:
            continue

        if (
            "attn_weights" in source
            or "self.self_attn" in source
            or "_ATTENTION_CLASSES" in init
            or module in disabled_attention_wrappers
        ):
            print(
                f"Unsloth: Will not compile {module} since it looks like it calls attention modules!"
            )
            bad_torch_modules.add(module)
        pass

        if "self.encoder" in source or "BaseModelOutput" in source:
            print(
                f"Unsloth: Will not compile {module} since it looks like a vision encoder!"
            )
            bad_torch_modules.add(module)
        pass

        # Check for data-dependent control flow that breaks torch.compile(fullgraph=True)
        # Tier 1: Direct data escapes from tensor to Python
        #   .nonzero() -> data-dependent output shape (variable-length)
        #   .tolist()  -> materializes tensor values into Python list
        #   .item()    -> materializes tensor scalar into Python
        # Tier 2: MoE expert dispatch via torch.where + index_add
        #   1-arg torch.where returns data-dependent indices; combined with
        #   index_add this is the standard MoE routing loop pattern
        if has_data_dependent_call(source):
            print(
                f"Unsloth: Will not compile {module} since data-dependent operations are done."
            )
            bad_torch_modules.add(module)
        elif "torch.where(" in source and ".index_add" in source:
            print(
                f"Unsloth: Will not compile {module} since data-dependent routing is done."
            )
            bad_torch_modules.add(module)
        elif splits_tokens_by_expert(getattr(modeling_file, module, None)):
            # Compiling it makes torch recompile the experts' forward for every new set of experts with 0 or 1 token.
            print(
                f"Unsloth: Will not compile {module} since it splits tokens by per-expert counts."
            )
            bad_torch_modules.add(module)
        pass

        # Tier 3: an imported-only callee is never in `called_functions`, so Dynamo inlines
        # the raw upstream helper. Demote the CALLER; `@torch.compiler.disable` on the
        # helper is no alternative, a disabled callee is itself a fullgraph break.
        called_disabled = calls_disable_compile_function(
            source, disable_compile_functions
        )
        if fullgraph and len(called_disabled) != 0:
            print(
                f"Unsloth: Will compile {module} without fullgraph since it calls "
                f"{', '.join(called_disabled)}, which cannot be traced."
            )
            no_fullgraph_modules.add(module)
        pass

        if (
            fullgraph
            and len(output_capture_target_names) > 0
            and calls_output_capture_target(init, source, output_capture_target_names)
        ):
            print(
                f"Unsloth: Will compile {module} without fullgraph since output capture hooks run inside it."
            )
            no_fullgraph_modules.add(module)
        pass

        # Remove decoder layers
        if "for layer in self." in source:
            print(
                f"Unsloth: Failed compiling function {module} since it looks like a decoder!"
            )
            bad_torch_modules.add(module)
        pass

        if module not in bad_torch_modules and loops_over_checkpointed_layers(
            modeling_file, init, source
        ):
            print(
                f"Unsloth: Will not compile {module} since it loops over gradient checkpointed layers."
            )
            bad_torch_modules.add(module)
        pass

        # Remove padding
        if "nn.functional.pad" in source or "padding" in source:
            print(
                f"Unsloth: Failed compiling function {module} since there is padding done."
            )
            bad_torch_modules.add(module)
        pass

        # if more modules need to be disabled consider adding to a global list
        if module not in module_forward_rewrites and any(
            [module.endswith(x) for x in DISABLE_COMPILE_MODULES]
        ):
            print(
                f"Unsloth: Disabling compile for {module} since it's marked for disabling."
            )
            bad_torch_modules.add(module)
            disable_modules.add(module)
        pass

        # Check for residual streams optimizations
        if fast_residual_stream and "residual" in source:
            new_source = patch_residual_stream(source)
            if new_source != source:
                try:
                    new_module = create_standalone_class(
                        module,
                        model_location,
                        functions,
                        fullgraph=False,
                        disable=disable,
                        forward_source=new_source,
                    )
                    print(f"Unsloth: Faster residual stream for {module}")
                    all_standalone_classes[module] = new_module
                except Exception as e:
                    print(
                        f"Unsloth: Failed faster residual stream {module} with error = {str(e)}"
                    )
                    continue
            pass
        pass
    pass
    # Import allow-list for the generated cache, not a compile list: the emitted
    # classes still reference uncompiled modules and NameError without them.
    # Definition order, not set order: set order follows PYTHONHASHSEED and the
    # cache file would be rewritten by every new process.
    functions += [module for module in torch_modules if module in bad_torch_modules]

    if len(pretrained_modules) > 0:
        for module in pretrained_modules:
            if module not in module_forward_rewrites and any(
                [module.endswith(x) for x in DISABLE_COMPILE_MODULES]
            ):
                print(
                    f"Unsloth: Disabling compile for {module} since it's marked for disabling."
                )
                disable_modules.add(module)
            pass

    if len(disable_modules) > 0:
        for module in disable_modules:
            try:
                new_module = create_standalone_class(
                    module,
                    model_location,
                    functions,
                    fullgraph=False,
                    disable=True,
                    forward_source=module_eager_rewrites.get(module),
                )
                all_standalone_classes[module] = new_module
            except Exception as e:
                print(
                    f"Unsloth: Failed disabling modules for {module} with error = {str(e)}"
                )
        pass
    pass

    # Now patch modules ie LlamaRMSNorm
    if compile_custom_modules:
        for module, fullgraph in torch_modules.items():
            if module in bad_torch_modules:
                continue
            try:
                new_module = create_standalone_class(
                    module,
                    model_location,
                    functions,
                    fullgraph=False if module in no_fullgraph_modules else fullgraph,
                    disable=disable,
                    forward_source=module_forward_rewrites.get(module),
                )
                print(f"Unsloth: Compiled module {module}.")
                all_standalone_classes[module] = new_module
            except Exception as e:
                print(f"Unsloth: Failed compiling {module} with error = {str(e)}")
        pass
    pass

    # SDPA
    if compile_attention:
        for module, forward_source in scaled_dot_product_attention_modules.items():
            if sdpa_gqa_replace:
                forward_source = replace_with_grouped_query_attention(
                    module,
                    forward_source,
                )
            pass
            try:
                new_module = create_standalone_class(
                    module,
                    model_location,
                    functions,
                    fullgraph=fullgraph,
                    disable=True if disable else sdpa_dynamic_compile,
                    forward_source=forward_source,
                )
                print(f"Unsloth: Fast Attention patch for {module}.")
                all_standalone_classes[module] = new_module
            except Exception as e:
                print(
                    f"Unsloth: Failed Fast Attention patch for {module} with error = {str(e)}"
                )
                continue
        pass

        # Patch full attention modules
        for module in full_attention_modules:
            try:
                new_module = create_standalone_class(
                    module,
                    model_location,
                    functions,
                    fullgraph=False,
                    disable=True,
                )
                print(f"Unsloth: Slow Attention patch for {module}.")
                all_standalone_classes[module] = new_module
            except Exception as e:
                print(
                    f"Unsloth: Failed Slow Attention patch {module} with error = {str(e)}"
                )
        pass
    pass

    # Remove causal masks
    do_not_remove = False
    for module in remove_causal_masks:
        if module.endswith(("ForConditionalGeneration", "Gemma3Model", "Gemma4Model")):
            do_not_remove = True
            print(
                f"Unsloth: Will not remove causal mask for {model_location} since it's a VLM!"
            )
            break
    pass
    for module in remove_causal_masks:
        if do_not_remove:
            continue

        source = eval(f"{model_location}.{module}")
        if not hasattr(source, "_update_causal_mask"):
            continue

        # Don't remove for VLMs!
        if module.endswith(("ForConditionalGeneration")):
            print(
                f"Unsloth: Will not remove causal mask for {module} since it's a VLM!"
            )
            continue

        source._update_causal_mask = make_no_update_causal_mask(source._update_causal_mask)
        print(f"Unsloth: Removed causal mask for {module} under SDPA / flash attention to reduce memory usage.")
    pass

    # Patch LM Head
    if fuse_lm_head:
        from transformers.generation import GenerationMixin

        modules = dir(modeling_file)

        for module in modules:
            # Disable if torch < 2.5 or V100s 7.0 (Tesla T4 7.5 works) or old Triton < 3
            if OLD_CUDA_ARCH_VERSION or OLD_TORCH_VERSION or OLD_TRITON_VERSION:
                continue

            module_class = getattr(modeling_file, module)
            if (
                isinstance(module_class, type)
                and hasattr(module_class, "forward")
                and issubclass(module_class, GenerationMixin)
            ):
                try:
                    source = inspect.getsource(module_class.forward)
                except:
                    continue
                new_source, _, supports_return_hidden_states = fused_lm_head_forward(
                    module, module_class, modeling_file.__name__, source,
                )
                # print(new_source)
                new_source = apply_mask_attention_mask_out(new_source)
                if new_source != source:
                    try:
                        new_module = create_standalone_class(
                            module,
                            model_location,
                            functions,
                            fullgraph=False,
                            disable=True,
                            forward_source=new_source,
                            add_loss_kwargs=True,
                            supports_return_hidden_states=supports_return_hidden_states,
                        )
                        print(
                            f"Unsloth: Fast fused linear cross entropy patch for {module}."
                        )
                        all_standalone_classes[module] = new_module
                    except Exception as e:
                        print(
                            f"Unsloth: Failed Fast fused linear cross entropy patch {module} with error = {str(e)}"
                        )
                pass
            pass
        pass
    pass

    # Allow gradient checkpointing if not enabled
    if gradient_checkpointing:
        for module in other_classes:
            # Skip names that aren't runtime-accessible.
            try:
                source = eval(f"{model_location}.{module}")
            except AttributeError:
                continue
            # huggingface/transformers#49249 renames the layer base class to ActivationCheckpointingLayer.
            if (
                "(GradientCheckpointingLayer)" in full_source
                or "(ActivationCheckpointingLayer)" in full_source
            ):
                if module in FIX_GC_LAYER_CALLER_MODULES:
                    output = patch_gradient_checkpointing_layer_caller(module, source)
                else:
                    # Uses GC layers which is in new transformers - no need to patch
                    continue
            else:
                output = patch_gradient_checkpointing(module, source)
            if output is None:
                continue

            init, forward = output
            try:
                new_module = create_standalone_class(
                    module,
                    model_location,
                    functions,
                    fullgraph=False,
                    disable=True,
                    forward_source=forward,
                    add_loss_kwargs=False,
                    new_init=init,
                )
                all_standalone_classes[module] = new_module
                print(f"Unsloth: Patched {module} by adding gradient checkpointing")
            except Exception as e:
                print(
                    f"Unsloth: Failed gradient checkpointing patch {module} with error = {str(e)}"
                )
        pass
    pass

    for module in other_classes:
        if module in all_standalone_classes:
            source = all_standalone_classes[module]
        else:
            # Skip names that aren't runtime-accessible.
            try:
                module_cls = eval(f"{model_location}.{module}")
            except AttributeError:
                continue
            if hasattr(module_cls, "forward"):
                source = inspect.getsource(module_cls.forward)
            else:
                continue
            # torch.finfo fix for transformers > 4.52.4 affect qwen2vl, qwen25vl, and glm4vl
            # Note: check if this is still valid for todays transformers
            new_source = patch_finfo_attention_mask_dtype_mismatch(module, source)

            if new_source != source:
                try:
                    new_module = create_standalone_class(
                        module,
                        model_location,
                        functions,
                        fullgraph=False,
                        disable=True,
                        forward_source=new_source,
                    )
                    all_standalone_classes[module] = new_module
                    print(
                        f"Unsloth: Patched {module} by fixing finfo dtype mismatch in attention mask"
                    )
                except Exception as e:
                    print(
                        f"Unsloth: Failed fixing finfo dtype mismatch in attention in {module} with error = {str(e)}"
                    )
            pass
        pass
    pass

    if len(router_logit_cast_modules) > 0:
        for module in router_logit_cast_modules:
            # Skip names that aren't runtime-accessible.
            try:
                module_cls = eval(f"{model_location}.{module}")
            except AttributeError:
                continue
            if hasattr(module_cls, "forward"):
                source = inspect.getsource(module_cls.forward)
            else:
                continue

            # MOE routing weights cast fix takes effect in v5
            new_source, new_methods = patch_moe_routing_weights_cast(module_cls, source)
            if new_source != source or len(new_methods) > 0:
                # Disabled, the router breaks the compiled MoE block around it (Ernie 4.5, Laguna).
                compile_router = (
                    compile_custom_modules
                    and module in torch_modules
                    and module not in bad_torch_modules
                )
                try:
                    new_module = create_standalone_class(
                        module,
                        model_location,
                        functions,
                        fullgraph=(
                            compile_router
                            and module not in no_fullgraph_modules
                            and torch_modules[module]
                        ),
                        disable=disable if compile_router else True,
                        forward_source=new_source,
                        new_methods=new_methods,
                    )
                    all_standalone_classes[module] = new_module
                    print(
                        f"Unsloth: Patched {module} by casting routing_weights to router_logits dtype"
                    )
                except Exception as e:
                    print(
                        f"Unsloth: Failed casting routing_weights to router_logits dtype in {module} with error = {str(e)}"
                    )
            pass
        pass
    pass

    # Manually replace hand written parts
    if manual_replacements:
        for module in compiler_replacements:
            if (
                module in all_standalone_classes
                or module in bad_torch_modules
                or module in remove_causal_masks
            ):
                print(f"Unsloth: Manual replacement for {module}")
                all_standalone_classes[module] = compiler_replacements[module]
        pass
    pass

    # Patch Trainer
    from transformers.trainer import Trainer

    try:
        if Trainer._inner_training_loop.__name__ != "_fast_inner_training_loop":
            inner_training_loop = inspect.getsource(Trainer._inner_training_loop)
            Trainer._original_training_loop = inner_training_loop
        else:
            inner_training_loop = Trainer._original_training_loop
    except:
        raise RuntimeError("Unsloth: Unsuccessfully patched inner_training_loop")
    pass

    import transformers.trainer

    # Not exec'd into this module's globals: Trainer's `logger` and `logging` would replace this module's.
    loop_globals = globals() | {
        name: value for name, value in vars(transformers.trainer).items() if not name.startswith("__")
    }

    start = re.search(
        r"logger\.info\([\"\'].+?Running training", inner_training_loop
    ).span(0)[0]
    end = inner_training_loop.find("\n\n", start)
    original_debug = inner_training_loop[start:end]
    spaces = re.search(r"\n([\s\t]{1,})", original_debug).group(0)[1:]
    front_spaces = re.match(r"([\s\t]{1,})", inner_training_loop).group(0)

    debug_info = """debug_info = \\
        f"==((====))==  Unsloth - 2x faster free finetuning | Num GPUs used = {_unsloth_num_gpus_used(model)}\\n"\\
        f"   {chr(92)}{chr(92)}   /|    Num examples = {num_examples:,} | Num Epochs = {num_train_epochs:,} | Total steps = {max_steps:,}\\n"\\
        f"O^O/ {chr(92)}_/ {chr(92)}    Batch size per device = {self._train_batch_size:,} | Gradient accumulation steps = {args.gradient_accumulation_steps}\\n"\\
        f"{chr(92)}        /    Data Parallel GPUs = {args.world_size} | Total batch size ({self._train_batch_size} x {args.gradient_accumulation_steps} x {args.world_size}) = {total_train_batch_size:,}\\n"\\
        f' "-____-"     Trainable parameters = {get_model_param_count(model, trainable_only=True):,} of {get_model_param_count(model):,} ({get_model_param_count(model, trainable_only=True)/get_model_param_count(model)*100:.2f}% trained)'
        f"🦥 Unsloth needs about 1-3 minutes to load everything - please wait!"
        logger.warning(debug_info)
        import gc
        for _ in range(3):
            gc.collect()
            torch.cuda.empty_cache()"""

    debug_info = debug_info.split("\n")
    debug_info = "\n".join([debug_info[0]] + [spaces + x[8:] for x in debug_info[1:]])
    inner_training_loop = inner_training_loop.replace(original_debug, debug_info)

    debug_info = """n_total_devices = total_train_batch_size // \\
            args.gradient_accumulation_steps // self._train_batch_size
        if n_total_devices > 1:
            logger.warning_once('Unsloth is running with multi GPUs - the effective batch size is multiplied by ' + str(n_total_devices))
        debug_info ="""
    debug_info = debug_info.split("\n")
    debug_info = "\n".join([debug_info[0]] + [spaces + x[8:] for x in debug_info[1:]])
    inner_training_loop = inner_training_loop.replace("debug_info =", debug_info, 1)
    inner_training_loop = sync_short_accumulation_windows(inner_training_loop)

    front_spaces = re.match(r"[\t\s]{1,}", inner_training_loop).group(0)
    inner_training_loop = re.sub(
        r"^" + front_spaces, "", inner_training_loop, flags=re.MULTILINE
    )
    inner_training_loop = inner_training_loop.replace(
        "train_dataloader = tpu_spmd_dataloader(train_dataloader)",
        "raise RuntimeError('Unsloth: TPUs are not yet supported!')",
    )
    inner_training_loop = inner_training_loop.replace(
        "_inner_training_loop",
        "_fast_inner_training_loop",
        1,
    )
    inner_training_loop = inner_training_loop.replace(
        "is_torch_tpu_available()",
        "False",
    )
    # transformers 4.43+ renamed `is_torch_tpu_available` to
    # `is_torch_xla_available`. Mirror the same hard-no-TPU stub so the
    # rewriter handles both shapes; older transformers fall through the
    # first replace, newer transformers fall through this one. Both are
    # idempotent: a second replace on already-substituted source no-ops.
    inner_training_loop = inner_training_loop.replace(
        "is_torch_xla_available()",
        "False",
    )
    exec(inner_training_loop, loop_globals)
    Trainer._inner_training_loop = loop_globals["_fast_inner_training_loop"]

    # All other functions
    if compile_function_calls:
        mask_functions = get_mask_functions()
        # Fix up function signatures
        for module in called_functions:
            function = _kernels_func_original(eval(f"{model_location}.{module}"), modeling_file, module)

            # This does not always succeed, so need to check:
            if type(function) is ScriptFunction:
                # Can't get inspect.signature and most likely scripting will work
                print(
                    f"Unsloth: Cannot patch {module} since it's a torch.jit.script function."
                )
                continue
            else:
                try:
                    # Match inspect.getsource, which unwraps past a wrapper's own __signature__.
                    parameters = inspect.signature(inspect.unwrap(function))
                except Exception as e:
                    print(f"Unsloth: Cannot patch {module} with error = {str(e)}")
                    continue
            pass

            params = list(parameters.parameters.keys())
            try:
                source = inspect.getsource(function)
            except Exception as e:
                print(f"Unsloth: Cannot run inspect.getsource on {module} with error = {e}")
                continue
            # A wrapper borrowing the original's __signature__ would be emitted with its closure body (unsloth#13245).
            if re.search(rf"^\s*def\s+{re.escape(module)}\s*\(", source, flags = re.MULTILINE) is None:
                continue

            # str(inspect.signature) can disagree with source on quote
            # style or fully-qualified annotations, so find() may return
            # -1. Fall back to the first newline so multi-line signatures
            # still split correctly; the trailing `:` is restored below.
            where = source.find(str(parameters))
            if where == -1:
                where = source.find("\n") + 1
            else:
                where = where + len(str(parameters))
            code_section = source[where:]
            cleaned_code_section = re.sub(
                r"\"\"\".+?\"\"\"", "", code_section, flags=re.DOTALL
            )

            bad_params = []
            for param in params:
                if not param in cleaned_code_section:
                    bad_params.append(param)
            pass
            if len(bad_params) == 0:
                continue

            parameters = signature_with_string_annotations(parameters)
            for bad_param in bad_params:
                parameters = re.sub(
                    re.escape(bad_param) + r"[\s]{0,}\=[\s]{0,}None[\s]{0,}\,",
                    "",  # Remove them entirely
                    str(parameters),
                    flags=re.DOTALL,
                )
            pass
            sig = f"def {module}{parameters}"
            # Restore the trailing `:` (and a newline when the find()
            # fallback consumed it) so the body lands as an indented suite.
            if code_section.lstrip(" \t").startswith(":"):
                parameters = sig + code_section
            elif code_section.startswith("\n"):
                parameters = sig + ":" + code_section
            else:
                parameters = sig + ":\n" + code_section
            print(f"Unsloth: Fixed up function {module}.")

            _mask_builders = calls_mask_creation_function(parameters)
            if module in disable_compile_functions:
                parameters = (
                    "@torch_compiler_disable_unless_decode\n"
                    + parameters
                )
            elif len(_mask_builders) != 0:
                print(
                    f"Unsloth: Cannot compile function {module} since it builds "
                    f"attention masks via {', '.join(_mask_builders)}."
                )
            elif not disable:
                _fullgraph = UNSLOTH_FULLGRAPH and not calls_disable_compile_function(
                    parameters, disable_compile_functions
                )
                parameters = f"@torch_compile_with_fallback(fullgraph = {_fullgraph}, dynamic = True, options = torch_compile_options)\n{parameters}"
            all_standalone_classes[module] = parameters
        pass

        init_only_callers = None  # lazy 1-tuple: the graph itself is None when unparseable
        for module in called_functions:
            if module in all_standalone_classes:
                continue
            function = _kernels_func_original(eval(f"{model_location}.{module}"), modeling_file, module)

            # This does not always succeed, so need to check:
            if type(function) is ScriptFunction:
                # Can't get inspect.signature and most likely scripting will work
                print(
                    f"Unsloth: Cannot patch {module} since it's a torch.jit.script function."
                )
                continue
            else:
                try:
                    source = inspect.getsource(function)
                except Exception as e:
                    print(f"Unsloth: Cannot patch {module} with error = {str(e)}")
                    continue
            pass
            if module in function_source_rewrites:
                source = source.replace(*function_source_rewrites[module])

            # Bool masks are only right for SDPA consumers; eager-only models (LED's Longformer) add them.
            if sdpa_bool_masks and len(sdpa_capable_attention_modules) != 0:
                source = convert_attention_masks_to_bool(module, source)

            # Fix dict-based attention masks for gpt_oss (transformers 5.x).
            # In v5, create_masks_for_generate returns a dict of masks keyed by
            # layer pattern instead of a single tensor.
            if "attn_weights = attn_weights + attention_mask" in source and "module" in source:
                source = re.sub(
                    r"(\s+)(if attention_mask is not None:\s*\n\s+attn_weights = attn_weights \+ attention_mask)",
                    r"\1if attention_mask is not None:\n"
                    r"\1    if isinstance(attention_mask, dict):\n"
                    r"\1        attention_mask = attention_mask.get(getattr(module, 'layer_type', None), None)\n"
                    r"\1    if attention_mask is not None:\n"
                    r"\1        attn_weights = attn_weights + attention_mask",
                    source,
                    flags=re.MULTILINE,
                )

            # Check erroring out
            bad = False
            bad_reason = ""
            for keyword in DISABLED_KEYWORDS:
                if keyword in source:
                    bad = True
                    bad_reason = "disabled keyword is in it"
                    break
            pass
            # DISABLE_COMPILE_FUNCTIONS names keep the stronger @torch.compiler.disable below.
            if not bad and module not in disable_compile_functions and is_hub_kernel_wrapper(source):
                bad = True
                bad_reason = "it dispatches to an external kernel package"
            pass
            # Skipped for a DISABLE_COMPILE_FUNCTIONS name: `@torch.compiler.disable`
            # also stops Dynamo inlining it into a compiled caller, so downgrading it
            # to "emit bare" would be weaker. Nothing on that list builds masks today.
            if not bad and module not in disable_compile_functions:
                mask_builders = calls_mask_creation_function(source)
                if len(mask_builders) != 0:
                    bad = True
                    bad_reason = (
                        f"it builds attention masks via {', '.join(mask_builders)}"
                    )
            pass
            if not bad and module not in disable_compile_functions:
                if not function_has_tensor_inputs(source):
                    bad = True
                    bad_reason = "it takes no tensor inputs"
                else:
                    if init_only_callers is None:
                        init_only_callers = (_init_only_callers_of(full_source),)
                    if _only_called_at_init(init_only_callers[0], module):
                        bad = True
                        bad_reason = "it is only called while constructing modules"
            pass
            if not bad:
                # Functions defined inside an if/else come back indented
                # from inspect.getsource; dedent before prepending the
                # decorator so the result parses.
                if source and source[0] in (" ", "\t"):
                    source = textwrap.dedent(source)
                if module in disable_compile_functions:
                    source = re.sub(
                        r"@torch.compile\([^\n]*\)\n",
                        "@torch_compiler_disable_unless_decode\n",
                        source,
                    )
                    if "@torch_compiler_disable_unless_decode\n" not in source:
                        source = "@torch_compiler_disable_unless_decode\n" + source
                elif not disable:
                    _fullgraph = UNSLOTH_FULLGRAPH and not calls_disable_compile_function(
                        source, disable_compile_functions
                    )
                    source = f"@torch_compile_with_fallback(fullgraph = {_fullgraph}, dynamic = True, options = torch_compile_options)\n{source}"
                print(f"Unsloth: Compiled function {module}.")
            else:
                print(
                    f"Unsloth: Cannot compile function {module} since {bad_reason}."
                )
            # Skip mask creation functions
            bad = False
            for mask_function in mask_functions:
                if mask_function == module:
                    bad = True
                    print(f"Unsloth: Will skip copying source of {module}.")
                    break
            pass
            if not bad:
                all_standalone_classes[module] = source
        pass
    pass

    # Fix gradient accumulation issues if there's no **kwargs
    if accurate_accumulation:
        for module in other_classes:
            new_source = patch_gradient_accumulation(modeling_file, module)
            if new_source is None:
                continue
            if module in all_standalone_classes:
                print(
                    f"Unsloth: Will override already patched {module} with gradient accumulation fix."
                )
            all_standalone_classes[module] = new_source
        pass
    pass

    # torch modules were dropped from the import list because a standalone copy was expected. One whose copy
    # failed (e.g. a forward replaced by a temporary patch whose source the rewriter cannot parse, as
    # Qwen3MoeRMSNorm under the float16 FORCE_FLOAT32 patches on transformers 4.x) would be neither defined
    # nor imported, and the first class that builds it raised NameError. Import the (patched) original.
    for module in torch_modules:
        if module not in all_standalone_classes and module not in functions and hasattr(modeling_file, module):
            functions.append(module)

    # Order all components
    final_all_standalone_classes = []
    for module in ordered_functions:
        if module in all_standalone_classes:
            final_all_standalone_classes.append(all_standalone_classes[module])
        pass
    pass

    all_code = "\n\n".join(final_all_standalone_classes)

    try:
        combined_module = create_new_function(
            f"{COMBINED_UNSLOTH_NAME}_{model_type}",
            all_code,
            model_location,
            functions,
            prepend=_disabled_sdpa_code
            + f"\ntorch_compile_options = {torch_compile_options}\n"
            + _cross_entropy_code
            + "\n",
        )
    except Exception as exception:
        if not disable:
            raise RuntimeError(exception)
        if UNSLOTH_ENABLE_LOGGING:
            print(str(exception))
            print(str(dir(combined_module)))
        combined_module = None

    _patch_torch_dtype_modules(
        model_location,
        functions,
        torch_compile_options,
        compile_torch_modules,
        disable,
        combined_module,
    )
    # Regenerated source re-applies the hub decorator: rebind before copying back into the modeling file.
    if combined_module is not None:
        _try_disable_hub_mamba_ssm_kernels(combined_module, UNSLOTH_ENABLE_LOGGING)
    # Quick exit
    if combined_module is None or full_disable:
        print(
            f"Unsloth: Exit auto compiler with combined_module = {combined_module}, disable = {disable}"
        )
        return

    # Import and replace with new module. Keep the first originals for _unpatch_modeling_file.
    originals = _MODELING_FILE_ORIGINALS.setdefault(model_location, {})
    replacement_classes = {}
    for module in all_standalone_classes.keys():
        if hasattr(modeling_file, module):
            originals.setdefault((None, module), getattr(modeling_file, module))
        try:
            # The compiled replacement class must keep the counting convention the rewrite marked.
            original = getattr(modeling_file, module, None)
            if getattr(original, "_unsloth_counts_unshifted_labels", False) is True:
                _mark_counts_unshifted_labels(getattr(combined_module, module, None))
        except Exception:
            pass
        try:
            exec(
                f"{model_location}.{module} = combined_module.{module}",
                globals(),
                locals(),
            )
            replacement_classes[module] = getattr(combined_module, module)
        except:
            pass
    pass
    _sync_package_classes(modeling_file, model_location, replacement_classes)

    patch_output_capture_targets(modeling_file, replacement_classes)

    # Finally edit dictionary items inside the target file
    replaced_classes = all_standalone_classes.keys()
    check_dicts = dir(eval(f"{model_location}"))
    for check in check_dicts:
        item = eval(f"{model_location}.{check}")
        if type(item) is not dict:
            continue

        for key, value in item.items():
            # Exact name: a substring swapped JambaAttentionDecoderLayer for JambaAttention.
            value = getattr(value, "__name__", None) if isinstance(value, type) else None
            found = False
            for replaced_class in replaced_classes:
                if replaced_class == value:
                    originals.setdefault((check, key), item[key])
                    try:
                        exec(
                            f"{model_location}.{check}['{key}'] = combined_module.{replaced_class}",
                            globals(),
                            locals(),
                        )
                        # print(f"Unsloth: Replacing {check} with {replaced_class}")
                        break
                    except:
                        pass
                pass
            pass
    pass
    return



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
