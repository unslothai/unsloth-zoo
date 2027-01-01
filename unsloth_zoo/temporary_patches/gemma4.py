# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import contextlib
import functools
import importlib.util
import inspect
import linecache
import sys

import torch
from .common import TEMPORARY_PATCHES, gemma_rms_normalize, logger, torch_compile
from .utils import raise_error, patch_function


# The num_kv_shared_layers == 0 fix is for 31B and 26B-A4B; the > 0 fix is for E4B and E2B.


# With num_kv_shared_layers == 0, layer_types[:-0] is empty and Cache.update raises IndexError.


class _Gemma4KVSharedSafeProxy:
    """Config proxy hiding num_kv_shared_layers == 0 from hasattr; writes reach the real config."""

    __slots__ = ("_real",)

    # Keep __dict__ forwarding to _real: to_dict() deepcopies it, so sealing it would drop the field. #6089

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        if name == "_real":
            # Unset slot (copy/pickle skip __init__): raise, don't recurse. object.__getattribute__ breaks Dynamo graphs.
            raise AttributeError(name)
        if name == "num_kv_shared_layers":
            raise AttributeError(
                "num_kv_shared_layers is 0 (no KV sharing) -- hidden from "
                "the cache constructor to avoid layer_types[:-0] == [] bug"
            )
        return getattr(self._real, name)

    def __setattr__(self, name, value):
        # TRL and vLLM write through get_text_config().
        if name == "_real":
            object.__setattr__(self, name, value)
        else:
            setattr(self._real, name, value)

    def __delattr__(self, name):
        delattr(self._real, name)

    def get_text_config(self, decoder=None, encoder=None):
        # Return self so recursive get_text_config calls don't unwrap the proxy.
        return self

    def __iter__(self):
        # validate_token_ids calls getattr for every yielded name, so yielding the hidden one would raise. #6089
        for name in self._real:
            if name == "num_kv_shared_layers":
                continue
            yield name

    def __len__(self):
        return sum(1 for _ in self)

    def __contains__(self, item):
        if item == "num_kv_shared_layers":
            return False
        real = self._real
        try:
            return item in real
        except TypeError:
            return item in getattr(real, "__dict__", {})

    def __getitem__(self, key):
        if key == "num_kv_shared_layers":
            raise KeyError(key)
        real = self._real
        try:
            return real[key]
        except TypeError:
            return getattr(real, key)

    def __eq__(self, other):
        if isinstance(other, _Gemma4KVSharedSafeProxy):
            other = other._real
        return self._real == other

    def __hash__(self):
        try:
            return hash(self._real)
        except TypeError:
            return id(self)

    def __bool__(self):
        return bool(self._real)

    def __repr__(self):
        return f"_Gemma4KVSharedSafeProxy({self._real!r})"


def _wrap_get_text_config_for_kv_zero(cls):
    _sentinel = "_unsloth_kv_shared_get_text_config_patched"
    if getattr(cls.get_text_config, _sentinel, False):
        return
    _orig = cls.get_text_config

    def get_text_config(self, decoder=None, encoder=None):
        result = _orig(self, decoder=decoder, encoder=encoder)
        if result is not None and getattr(result, "num_kv_shared_layers", -1) == 0:
            return _Gemma4KVSharedSafeProxy(result)
        return result

    setattr(get_text_config, _sentinel, True)
    get_text_config.__qualname__ = _orig.__qualname__
    get_text_config.__doc__ = _orig.__doc__
    cls.get_text_config = get_text_config


def patch_Gemma4Config_kv_shared_zero():
    """Patch Gemma4Config.get_text_config, the path used by StaticCache and top-level configs."""
    try:
        from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    except ImportError:
        return
    except Exception as e:
        return raise_error("Gemma4Config.get_text_config kv_shared_zero fix", e)
    try:
        _wrap_get_text_config_for_kv_zero(Gemma4Config)
    except Exception as e:
        return raise_error("Gemma4Config.get_text_config kv_shared_zero fix", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4Config_kv_shared_zero)


def patch_Gemma4TextConfig_kv_shared_zero():
    """Patch Gemma4TextConfig.get_text_config, the path used when DynamicCache is auto-constructed."""
    try:
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    except ImportError:
        return
    except Exception as e:
        return raise_error("Gemma4TextConfig.get_text_config kv_shared_zero fix", e)
    try:
        _wrap_get_text_config_for_kv_zero(Gemma4TextConfig)
    except Exception as e:
        return raise_error("Gemma4TextConfig.get_text_config kv_shared_zero fix", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4TextConfig_kv_shared_zero)


# Fallback Cache.__init__ wrapper, active only if the proxy patches did not apply.

def _make_kv_shared_zero_safe_init(_orig_init, _resolve_decoder_config):

    def __init__(self, *args, **kwargs):
        decoder_config = None
        try:
            decoder_config = _resolve_decoder_config(args, kwargs)
        except Exception:
            decoder_config = None

        if (
            decoder_config is not None
            and hasattr(decoder_config, "num_kv_shared_layers")
            and getattr(decoder_config, "num_kv_shared_layers", -1) == 0
        ):
            try:
                del decoder_config.num_kv_shared_layers
            except (AttributeError, TypeError):
                return _orig_init(self, *args, **kwargs)
            try:
                _orig_init(self, *args, **kwargs)
            finally:
                try:
                    object.__setattr__(decoder_config, "num_kv_shared_layers", 0)
                except Exception:
                    try:
                        setattr(decoder_config, "num_kv_shared_layers", 0)
                    except Exception:
                        pass
            return

        return _orig_init(self, *args, **kwargs)

    __init__._unsloth_kv_shared_zero_patched = True
    __init__.__qualname__ = getattr(_orig_init, "__qualname__", "__init__")
    __init__.__doc__ = getattr(_orig_init, "__doc__", None)
    return __init__


def patch_DynamicCache_kv_shared_zero():
    try:
        from transformers.cache_utils import DynamicCache
    except Exception as e:
        return raise_error("DynamicCache num_kv_shared_layers fix", e)

    if getattr(DynamicCache.__init__, "_unsloth_kv_shared_zero_patched", False):
        return

    def _resolve(args, kwargs):
        # DynamicCache.__init__(self, ddp_cache_data=None, config=None, ...)
        config = kwargs.get("config", None)
        if config is None and len(args) >= 2:
            config = args[1]
        if config is None:
            return None
        try:
            return config.get_text_config(decoder=True)
        except Exception:
            return None

    DynamicCache.__init__ = _make_kv_shared_zero_safe_init(DynamicCache.__init__, _resolve)
pass
TEMPORARY_PATCHES.append(patch_DynamicCache_kv_shared_zero)


def patch_StaticCache_kv_shared_zero():
    try:
        from transformers.cache_utils import StaticCache
    except Exception as e:
        return raise_error("StaticCache num_kv_shared_layers fix", e)

    if getattr(StaticCache.__init__, "_unsloth_kv_shared_zero_patched", False):
        return

    def _resolve(args, kwargs):
        # StaticCache.__init__(self, config, max_cache_len, ...)
        config = kwargs.get("config", None)
        if config is None and len(args) >= 1:
            config = args[0]
        if config is None:
            return None
        try:
            return config.get_text_config(decoder=True)
        except Exception:
            return None

    StaticCache.__init__ = _make_kv_shared_zero_safe_init(StaticCache.__init__, _resolve)
pass
TEMPORARY_PATCHES.append(patch_StaticCache_kv_shared_zero)


# transformers 5.5.0-5.5.1 recompute shared K/V from wrong hidden states without a cache (HF issue 45242).

def _gemma4_kv_sharing_needs_cache():
    """True on buggy 5.5.0-5.5.1; detected by signature, not version, to track backports."""
    try:
        import inspect
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention
        return "shared_kv_states" not in inspect.signature(Gemma4TextAttention.forward).parameters
    except Exception:
        return True  # apply by default: no-op without KV sharing, safe where needed


class _Gemma4SharedKVCarrier:
    """Carries shared K/V for one forward outside past_key_values, so it survives use_cache=False and GC."""
    __slots__ = ("shared_layers",)
    def __init__(self):
        self.shared_layers = {}
    def update(self, key_states, value_states, layer_idx, cache_kwargs = None):
        return key_states, value_states
    def get_seq_length(self, layer_idx = 0):
        return 0


def _make_gemma4_attention_carrier_forward(_orig_attn_forward):
    """Feeds the carrier as past_key_values when the real one is None (use_cache=False or nulled by GC)."""
    def forward(self, *args, **kwargs):
        carrier = getattr(self, "_unsloth_shared_kv_carrier", None)
        if carrier is not None:
            # past_key_values is the 4th positional arg (after self) or a kwarg.
            if "past_key_values" in kwargs:
                if kwargs["past_key_values"] is None:
                    kwargs["past_key_values"] = carrier
            elif len(args) >= 4:
                if args[3] is None:
                    args = args[:3] + (carrier,) + args[4:]
            else:
                kwargs["past_key_values"] = carrier
        return _orig_attn_forward(self, *args, **kwargs)
    forward._unsloth_gemma4_carrier_patched = True
    forward.__qualname__ = getattr(_orig_attn_forward, "__qualname__", "forward")
    forward.__doc__ = getattr(_orig_attn_forward, "__doc__", None)
    return forward


def _patch_gemma4_attention_carrier():
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention
    except Exception:
        return
    if getattr(Gemma4TextAttention.forward, "_unsloth_gemma4_carrier_patched", False):
        return
    Gemma4TextAttention.forward = _make_gemma4_attention_carrier_forward(Gemma4TextAttention.forward)


# Unsloth's checkpoint shims all force or route to reentrant checkpointing.
_UNSLOTH_CKPT_SHIM_NAMES = frozenset({
    "unsloth_checkpoint", "unsloth_gradient_checkpoint",
    "unsloth_offloaded_gradient_checkpoint",
})
# Taken at import, before the GC patches replace torch's checkpoint.
try:
    import torch.utils.checkpoint as _ckpt_at_import
    _PRISTINE_TORCH_CHECKPOINT = (
        _ckpt_at_import.checkpoint
        if getattr(_ckpt_at_import.checkpoint, "__name__", "") not in _UNSLOTH_CKPT_SHIM_NAMES
        else None
    )
except Exception:
    _PRISTINE_TORCH_CHECKPOINT = None


def _resolve_pristine_checkpoint(_ckpt):
    if _PRISTINE_TORCH_CHECKPOINT is not None:
        return _PRISTINE_TORCH_CHECKPOINT
    # Stashed by patch_unsloth_*_gradient_checkpointing on first patch; survives stacked shims.
    captured = getattr(_ckpt, "_unsloth_pristine_checkpoint", None)
    if captured is not None and getattr(captured, "__name__", "") not in _UNSLOTH_CKPT_SHIM_NAMES:
        return captured
    cand = getattr(_ckpt, "checkpoint", None)
    seen = set()
    while getattr(cand, "__name__", "") in _UNSLOTH_CKPT_SHIM_NAMES:
        # Prefer the shim's own _old_checkpoint: stacking overwrites the module-level one.
        nxt = getattr(cand, "_old_checkpoint", None)
        if nxt is None:
            nxt = getattr(_ckpt, "_old_checkpoint", None)
        if nxt is None or id(nxt) in seen or nxt is cand:
            break
        seen.add(id(nxt))
        cand = nxt
    # Never return a shim: forcing use_reentrant=False on it silently drops the gradient fix.
    if getattr(cand, "__name__", "") in _UNSLOTH_CKPT_SHIM_NAMES:
        return None
    return cand


# Attention classes whose KV-shared layers read K/V stored by an earlier layer in the same forward.
_GEMMA4_KV_SHARING_ATTENTIONS = frozenset({"Gemma4TextAttention", "Gemma4UnifiedTextAttention"})


def _gemma4_model_has_kv_sharing(model):
    flag = getattr(model, "_unsloth_gemma4_has_kv_sharing", None)
    if flag is None:
        flag = any(
            getattr(m, "is_kv_shared_layer", False)
            for m in model.modules() if m.__class__.__name__ in _GEMMA4_KV_SHARING_ATTENTIONS
        )
        try:
            model._unsloth_gemma4_has_kv_sharing = flag
        except Exception:
            pass
    return flag


def _gemma4_force_nonreentrant_checkpointing(model):
    """Reentrant GC gives wrong k/v_proj grads with shared K/V; non-reentrant is correct but loses CPU offload."""
    if not _gemma4_model_has_kv_sharing(model):
        return
    import functools
    try:
        import torch.utils.checkpoint as _ckpt
    except Exception:
        return
    # Unsloth's smart-GC shim forces use_reentrant=True and would ignore the False set below.
    base = _resolve_pristine_checkpoint(_ckpt)
    if base is None:
        return
    layers = getattr(model, "_unsloth_gemma4_decoder_layers", None)
    if layers is None:
        layers = [
            m for m in model.modules()
            if hasattr(m, "gradient_checkpointing")
            and type(getattr(m, "self_attn", None)).__name__ in _GEMMA4_KV_SHARING_ATTENTIONS
        ]
        try:
            model._unsloth_gemma4_decoder_layers = layers
        except Exception:
            pass
    for layer in layers:
        try:
            if not getattr(layer, "gradient_checkpointing", False):
                continue
            existing = getattr(layer, "_gradient_checkpointing_func", None)
            extra = {}
            if isinstance(existing, functools.partial):
                extra = {k: v for k, v in (existing.keywords or {}).items()
                         if k != "use_reentrant"}
            layer._gradient_checkpointing_func = functools.partial(
                base, use_reentrant = False, **extra
            )
        except Exception:
            pass


def _gemma4_attach_shared_kv_carrier(model):
    attns = getattr(model, "_unsloth_gemma4_attns", None)
    if attns is None:
        attns = [m for m in model.modules() if m.__class__.__name__ == "Gemma4TextAttention"]
        if not any(getattr(m, "is_kv_shared_layer", False) for m in attns):
            attns = []
        try:
            model._unsloth_gemma4_attns = attns
        except Exception:
            pass
    if not attns:
        return
    carrier = _Gemma4SharedKVCarrier()
    for attn in attns:
        try:
            attn._unsloth_shared_kv_carrier = carrier
        except Exception:
            pass


def _gemma4_clear_shared_kv_carrier(model):
    """Safe only when no checkpointed backward will read the carrier (grad off)."""
    attns = getattr(model, "_unsloth_gemma4_attns", None)
    if not attns:
        return
    for attn in attns:
        carrier = getattr(attn, "_unsloth_shared_kv_carrier", None)
        if carrier is not None:
            try:
                carrier.shared_layers.clear()
            except Exception:
                pass
            try:
                del attn._unsloth_shared_kv_carrier
            except Exception:
                pass


def _gemma4_carrier_overlap_unsafe(model):
    """With KV sharing and GC, recompute re-reads the carrier, so overlapping forwards corrupt grads."""
    if not _gemma4_model_has_kv_sharing(model):
        return False
    layers = getattr(model, "_unsloth_gemma4_decoder_layers", None)
    if layers is None:
        layers = [
            m for m in model.modules()
            if hasattr(m, "gradient_checkpointing")
            and type(getattr(m, "self_attn", None)).__name__ in _GEMMA4_KV_SHARING_ATTENTIONS
        ]
    return any(getattr(layer, "gradient_checkpointing", False) for layer in layers)


def _arm_carrier_outstanding_marker(model, output):
    """Marks the carrier outstanding until this forward's backward starts, so grad accumulation still works."""
    tensor = getattr(output, "last_hidden_state", None)
    if not isinstance(tensor, torch.Tensor):
        if isinstance(output, torch.Tensor):
            tensor = output
        elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
            tensor = output[0]
        else:
            tensor = None
    if tensor is None or not tensor.requires_grad or tensor.grad_fn is None:
        return
    try:
        model._unsloth_gemma4_carrier_outstanding = True
    except Exception:
        return
    def _clear(_grad):
        try: model._unsloth_gemma4_carrier_outstanding = False
        except Exception: pass
        return None
    try:
        tensor.register_hook(_clear)
    except Exception:
        # Without the auto-clear hook, a sticky marker would raise false errors later.
        try: model._unsloth_gemma4_carrier_outstanding = False
        except Exception: pass


def _make_kv_shared_use_cache_false_safe_forward(_orig_forward, attach_carrier):
    """Forces non-reentrant GC; attach_carrier (5.5.0-5.5.1) also attaches a per-forward carrier."""
    def forward(self, *args, **kwargs):
        try:
            _gemma4_force_nonreentrant_checkpointing(self)
        except Exception:
            pass
        if attach_carrier:
            # No backward reads the carrier without grad, so release its pinned K/V right away.
            if not torch.is_grad_enabled():
                try:
                    _gemma4_attach_shared_kv_carrier(self)
                except Exception:
                    pass
                try:
                    return _orig_forward(self, *args, **kwargs)
                finally:
                    try:
                        _gemma4_clear_shared_kv_carrier(self)
                    except Exception:
                        pass
            overlap_unsafe = _gemma4_carrier_overlap_unsafe(self)
            if overlap_unsafe and getattr(self, "_unsloth_gemma4_carrier_outstanding", False):
                raise RuntimeError(
                    "Unsloth: Gemma-4 E-series KV sharing on transformers 5.5.0/5.5.1 cannot run "
                    "two forward passes before a single backward (e.g. DPO/contrastive or summed "
                    "microbatch losses) while gradient checkpointing is on: the shared-KV carrier "
                    "is module-scoped, so the second forward would corrupt the first graph's "
                    "gradients. Upgrade to transformers >= 5.5.2 (function-scoped shared K/V), or "
                    "disable gradient checkpointing for these objectives."
                )
            try:
                _gemma4_attach_shared_kv_carrier(self)
            except Exception:
                pass
            out = _orig_forward(self, *args, **kwargs)
            if overlap_unsafe:
                _arm_carrier_outstanding_marker(self, out)
            return out
        return _orig_forward(self, *args, **kwargs)

    forward._unsloth_kv_shared_use_cache_false_patched = True
    forward.__qualname__ = getattr(_orig_forward, "__qualname__", "forward")
    forward.__doc__ = getattr(_orig_forward, "__doc__", None)
    return forward


def _patch_forward_for_kv_shared_no_cache(cls, attach_carrier):
    if getattr(cls.forward, "_unsloth_kv_shared_use_cache_false_patched", False):
        return
    cls.forward = _make_kv_shared_use_cache_false_safe_forward(cls.forward, attach_carrier)


def patch_Gemma4TextModel_forward_kv_shared_no_cache():
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
    except ImportError:
        return
    except Exception as e:
        return raise_error("Gemma4TextModel.forward kv-shared GC fix", e)
    try:
        needs_carrier = _gemma4_kv_sharing_needs_cache()
        if needs_carrier:
            _patch_gemma4_attention_carrier()
        _patch_forward_for_kv_shared_no_cache(Gemma4TextModel, attach_carrier = needs_carrier)
    except Exception as e:
        return raise_error("Gemma4TextModel.forward kv-shared GC fix", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4TextModel_forward_kv_shared_no_cache)


def _is_gemma4_attr(node, owner, attr):
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attr
        and isinstance(node.value, ast.Name)
        and node.value.id == owner
    )


def _gemma4_receiver_is_inputs_embeds(node):
    """Receiver must be inputs_embeds; a scratch cast would falsely read as fixed upstream."""
    while True:
        if isinstance(node, ast.Name):
            return node.id == "inputs_embeds"
        if isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        else:
            return False


def _gemma4_audio_merge_casts(forward_node):
    """Splits audio masked_scatter casts into (buggy, fixed); used by tests/test_gemma4_dtype_drift_guards.py."""
    buggy_casts = []
    fixed_casts = []
    for node in ast.walk(forward_node):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "masked_scatter"
            and len(node.args) >= 2
        ):
            continue
        if not _gemma4_receiver_is_inputs_embeds(node.func.value):
            continue
        source = node.args[1]
        if not (
            isinstance(source, ast.Call)
            and _is_gemma4_attr(source.func, "audio_features", "to")
            and source.args
            and _is_gemma4_attr(source.args[0], "inputs_embeds", "device")
        ):
            continue
        has_dtype = (
            len(source.args) >= 2
            and _is_gemma4_attr(source.args[1], "inputs_embeds", "dtype")
        ) or any(
            keyword.arg == "dtype"
            and _is_gemma4_attr(keyword.value, "inputs_embeds", "dtype")
            for keyword in source.keywords
        )
        (fixed_casts if has_dtype else buggy_casts).append(source)
    return buggy_casts, fixed_casts
pass


def _patch_gemma4_audio_feature_dtype_on_class(model_cls):
    marker = "_unsloth_audio_feature_dtype_patched"
    if getattr(model_cls, marker, False):
        return False

    module = sys.modules.get(model_cls.__module__)
    source_file = inspect.getsourcefile(model_cls)
    if module is None or source_file is None:
        return False

    module_source = inspect.getsource(module)
    tree = ast.parse(module_source, filename=source_file)
    class_nodes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == model_cls.__name__
    ]
    if len(class_nodes) != 1:
        return False
    forward_nodes = [
        node for node in class_nodes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward"
    ]
    if len(forward_nodes) != 1:
        return False
    forward_node = forward_nodes[0]

    buggy_casts, fixed_casts = _gemma4_audio_merge_casts(forward_node)

    if not buggy_casts and len(fixed_casts) == 1:
        setattr(model_cls, marker, True)
        return False
    if len(buggy_casts) != 1 or fixed_casts:
        if not buggy_casts and not fixed_casts:
            logger.warning(
                f"Unsloth: Gemma4 audio dtype patch skipped for "
                f"`{model_cls.__name__}.forward` - the expected `masked_scatter` audio "
                f"cast was not found (transformers source drift). Audio merges may hit a "
                f"dtype mismatch until the patch is updated."
            )
        return False

    buggy_cast = buggy_casts[0]
    old_cast_source = ast.get_source_segment(module_source, buggy_cast)
    if old_cast_source is None or module_source.count(old_cast_source) != 1:
        return False
    buggy_cast.args.append(
        ast.Attribute(
            value=ast.Name(id="inputs_embeds", ctx=ast.Load()),
            attr="dtype",
            ctx=ast.Load(),
        )
    )
    new_cast_source = old_cast_source[:-1] + ", inputs_embeds.dtype)"
    patched_module_source = module_source.replace(
        old_cast_source,
        new_cast_source,
        1,
    )

    # Undecorated body only: re-running a method-level @auto_docstring outside its class fails.
    forward_node.decorator_list = []
    ast.fix_missing_locations(forward_node)
    namespace = {}
    exec(
        compile(ast.Module(body=[forward_node], type_ignores=[]), source_file, "exec"),
        module.__dict__,
        namespace,
    )
    original_body = inspect.unwrap(model_cls.forward)
    patched_body = namespace["forward"]
    if original_body.__code__.co_freevars != patched_body.__code__.co_freevars:
        return False
    original_body.__code__ = patched_body.__code__
    linecache.cache[source_file] = (
        len(patched_module_source),
        None,
        patched_module_source.splitlines(keepends=True),
        source_file,
    )
    setattr(model_cls, marker, True)
    return True


def patch_Gemma4Model_audio_feature_dtype():
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4Model
    except ImportError:
        return
    except Exception as e:
        return raise_error("Gemma4Model.forward audio feature dtype fix", e)
    try:
        _patch_gemma4_audio_feature_dtype_on_class(Gemma4Model)
    except Exception as e:
        return raise_error("Gemma4Model.forward audio feature dtype fix", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4Model_audio_feature_dtype)


def patch_Gemma4Model_forward_kv_shared_no_cache():
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4Model
    except ImportError:
        return
    except Exception as e:
        return raise_error("Gemma4Model.forward kv-shared GC fix", e)
    try:
        needs_carrier = _gemma4_kv_sharing_needs_cache()
        if needs_carrier:
            _patch_gemma4_attention_carrier()
        _patch_forward_for_kv_shared_no_cache(Gemma4Model, attach_carrier = needs_carrier)
    except Exception as e:
        return raise_error("Gemma4Model.forward kv-shared GC fix", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4Model_forward_kv_shared_no_cache)


def patch_Gemma4Unified_forward_kv_shared_no_cache():
    """Unified attention always takes shared_kv_states, so it needs no carrier."""
    try:
        from transformers.models.gemma4_unified import modeling_gemma4_unified as _M
    except ImportError:
        return
    except Exception as e:
        return raise_error("Gemma4Unified.forward kv-shared GC fix", e)
    for name in ("Gemma4UnifiedTextModel", "Gemma4UnifiedModel"):
        cls = getattr(_M, name, None)
        if cls is None:
            continue
        try:
            _patch_forward_for_kv_shared_no_cache(cls, attach_carrier = False)
        except Exception as e:
            return raise_error(f"{name}.forward kv-shared GC fix", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4Unified_forward_kv_shared_no_cache)


def patch_Gemma4AudioAttention():
    try:
        import transformers.models.gemma4.modeling_gemma4
        Gemma4AudioAttention = getattr(
            transformers.models.gemma4.modeling_gemma4, "Gemma4AudioAttention", None
        )
        if Gemma4AudioAttention is None:
            return
    except Exception as e:
        return raise_error("Gemma4AudioAttention.forward", e)

    _original_audio_attn_forward = Gemma4AudioAttention.forward
    if getattr(_original_audio_attn_forward, "_unsloth_clamps_fp16", False):
        return

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        # The default -1e9 overflows fp16; bf16 can represent it.
        original_value = getattr(self.config, "attention_invalid_logits_value", -1e9)
        needs_clamp = hidden_states.dtype == torch.float16 and abs(original_value) > 65000.0
        if needs_clamp:
            self.config.attention_invalid_logits_value = -65000.0
        try:
            result = _original_audio_attn_forward(self, hidden_states, position_embeddings, attention_mask, **kwargs)
        finally:
            if needs_clamp:
                self.config.attention_invalid_logits_value = original_value
        return result
    pass
    forward._unsloth_clamps_fp16 = True
    Gemma4AudioAttention.forward = forward
pass
TEMPORARY_PATCHES.append(patch_Gemma4AudioAttention)


def patch_Gemma4AudioModel_eager_mask():
    """Older transformers 5.x: the audio attention reads True as "attend", but attn_implementation = "eager" hands it a
    float mask, where 0 means "attend". The audio encoder then saw only what it should ignore."""
    try:
        from transformers.models.gemma4 import modeling_gemma4
        attention = getattr(modeling_gemma4, "Gemma4AudioAttention", None)
        original = getattr(getattr(modeling_gemma4, "Gemma4AudioModel", None), "_convert_4d_mask_to_blocked_5d", None)
        # Newer versions pad the float mask with its blocking value.
        if attention is None or original is None or "finfo" in original.__code__.co_names:
            return
    except Exception:
        return
    if getattr(original, "_unsloth_eager_mask", False):
        return

    @functools.wraps(original)
    def _convert_4d_mask_to_blocked_5d(self, mask_4d):
        if torch.is_floating_point(mask_4d):
            mask_4d = mask_4d == 0
        return original(self, mask_4d)

    _convert_4d_mask_to_blocked_5d._unsloth_eager_mask = True
    modeling_gemma4.Gemma4AudioModel._convert_4d_mask_to_blocked_5d = _convert_4d_mask_to_blocked_5d
pass
TEMPORARY_PATCHES.append(patch_Gemma4AudioModel_eager_mask)


# Lets PeftModel.from_pretrained load adapters saved against Gemma4ClippableLinear's inner .linear.

def patch_Gemma4ClippableLinear_peft_reload():
    try:
        if "transformers.models.gemma4.modeling_gemma4" not in sys.modules and (
            importlib.util.find_spec("transformers.models.gemma4") is None
        ):
            return
        from peft.tuners.lora.model import LoraModel
    except ImportError:
        return
    except Exception as e:
        return raise_error("Gemma4ClippableLinear PEFT reload", e)

    original_create_and_replace = LoraModel._create_and_replace
    if getattr(original_create_and_replace, "_unsloth_gemma4_clippable_linear_patched", False):
        return

    def create_and_replace(
        self,
        peft_config,
        adapter_name,
        target,
        target_name,
        parent,
        current_key=None,
        **kwargs,
    ):
        # Match by name: compiled models carry a duplicate class, so isinstance fails. #6089
        if any(x.__name__ == "Gemma4ClippableLinear" for x in type(target).__mro__) and hasattr(target, "linear"):
            return original_create_and_replace(
                self,
                peft_config,
                adapter_name,
                target.linear,
                "linear",
                target,
                current_key=current_key,
                **kwargs,
            )
        return original_create_and_replace(
            self,
            peft_config,
            adapter_name,
            target,
            target_name,
            parent,
            current_key=current_key,
            **kwargs,
        )

    create_and_replace._unsloth_gemma4_clippable_linear_patched = True
    create_and_replace._unsloth_original_create_and_replace = original_create_and_replace
    LoraModel._create_and_replace = create_and_replace
    # Saved target_modules must name the inner .linear for plain PEFT; see portable_lora_target_modules.
    try:
        from .moe_utils import _patch_peft_save_pretrained_for_moe_layout
        _patch_peft_save_pretrained_for_moe_layout()
    except Exception as e:
        logger.warning(f"Unsloth: Gemma4 adapter save hook not installed ({e}).")
pass
TEMPORARY_PATCHES.append(patch_Gemma4ClippableLinear_peft_reload)


def _add_per_layer_table_resize(cls):
    """transformers 5.5 grows only the main embedding, so an added token indexes past the per-layer table."""
    def owner(self):
        for module in self.modules():
            if isinstance(getattr(module, "embed_tokens_per_layer", None), torch.nn.Embedding): return module
        raise AttributeError(f"{type(self).__name__} has no per-layer embeddings")

    def get_per_layer_input_embeddings(self):
        return owner(self).embed_tokens_per_layer

    def set_per_layer_input_embeddings(self, value):
        owner(self).embed_tokens_per_layer = value

    def _resize_per_layer_embeddings(self, new_num_tokens = None, pad_to_multiple_of = None, mean_resizing = True):
        config = self.config.get_text_config()
        config.vocab_size_per_layer_input = config.vocab_size
        if not getattr(config, "hidden_size_per_layer_input", None): return
        table = self.get_per_layer_input_embeddings()
        trainable, hook = table.weight.requires_grad, getattr(table, "_hf_hook", None)
        resized = self._get_resized_embeddings(table, new_num_tokens, pad_to_multiple_of, mean_resizing)
        if hook is not None and getattr(resized, "_hf_hook", None) is None:
            from accelerate.hooks import add_hook_to_module
            add_hook_to_module(resized, hook)
        resized.requires_grad_(trainable)
        self.set_per_layer_input_embeddings(resized)

    def resize_token_embeddings(self, new_num_tokens = None, pad_to_multiple_of = None, mean_resizing = True):
        embeddings = super(cls, self).resize_token_embeddings(new_num_tokens, pad_to_multiple_of, mean_resizing)
        if new_num_tokens is not None or pad_to_multiple_of is not None:
            self._resize_per_layer_embeddings(new_num_tokens, pad_to_multiple_of, mean_resizing)
        return embeddings

    for function in (get_per_layer_input_embeddings, set_per_layer_input_embeddings, _resize_per_layer_embeddings,
                     resize_token_embeddings):
        setattr(cls, function.__name__, function)
pass


def patch_added_token_per_layer_rows():
    """Added tokens get the pad row of the per-layer table, as image and audio tokens do: transformers' noise there is never saved."""
    import functools
    import importlib
    for family in ("gemma4", "gemma3n"):
        try:
            module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
        except ImportError:
            continue
        # Gemma 3n without the resize needs nothing: its forward sends ids past the table to row 0.
        base = getattr(module, "Gemma4PreTrainedModel", None)
        if base is not None and not hasattr(base, "_resize_per_layer_embeddings"):
            _add_per_layer_table_resize(base)
        for cls in vars(module).values():
            original = vars(cls).get("_resize_per_layer_embeddings") if isinstance(cls, type) else None
            if original is None or getattr(original, "_unsloth_pad_rows", False):
                continue

            def resize(self, new_num_tokens = None, pad_to_multiple_of = None, mean_resizing = True, _original = original):
                config = self.config.get_text_config()
                if not getattr(config, "hidden_size_per_layer_input", None):
                    return _original(self, new_num_tokens, pad_to_multiple_of, mean_resizing)
                rows = self.get_per_layer_input_embeddings().weight.shape[0]
                # The new rows are overwritten: mean_resizing would copy gigabytes to float32 for nothing.
                result = _original(self, new_num_tokens, pad_to_multiple_of, False)
                weight = self.get_per_layer_input_embeddings().weight
                if weight.shape[0] > rows and not weight.is_meta:
                    pad = getattr(config, "pad_token_id", None)
                    pad = pad if isinstance(pad, int) and 0 <= pad < rows else 0
                    with torch.no_grad():
                        weight[rows:] = weight[pad].clone()
                return result
            resize = functools.wraps(original)(resize)
            resize._unsloth_pad_rows = True
            cls._resize_per_layer_embeddings = resize
pass
TEMPORARY_PATCHES.append(patch_added_token_per_layer_rows)


# In fp16, gate * up and the down_proj matmul overflow to inf in early layers and give NaN logits.


def patch_Gemma4TextMLP():
    try:
        import transformers.models.gemma4.modeling_gemma4 as mod
    except ImportError:
        return
    try:
        Gemma4TextMLP = mod.Gemma4TextMLP
    except AttributeError as e:
        return raise_error("Gemma4TextMLP.forward", e)

    # Largest value representable in both fp16 and bf16 (65536 rounds to fp16 inf).
    _SAFE_FP16 = 65280.0

    from .gemma import _linear_boundary_dtype, _to_boundary_dtype
    mod._linear_boundary_dtype = _linear_boundary_dtype
    mod._to_boundary_dtype = _to_boundary_dtype

    def forward(self, x):
        # In forced float32 finetuning x leaves the RMSNorm as fp16 while the Linears are fp32, without autocast.
        x = _to_boundary_dtype(x, _linear_boundary_dtype(self, "gate_proj"))
        gate = self.gate_proj(x)
        # Check matmul output dtype to catch autocast / PEFT fp16 casts.
        if gate.dtype != torch.float16:
            return self.down_proj(self.act_fn(gate) * self.up_proj(x))
        product = self.act_fn(gate.float()) * self.up_proj(x).float()
        product = torch.clamp(product, min=-_SAFE_FP16, max=_SAFE_FP16)
        out = self.down_proj(product.to(gate.dtype))
        # Zero overflows so the residual identity path survives.
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        patch_function(
            Gemma4TextMLP, "forward", forward, fullgraph=False,
        )
    except Exception as e:
        return raise_error("Gemma4TextMLP.forward", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4TextMLP)


# On 26B-A4B / 31B, Gemma4VisionPooler's sqrt(hidden_size) scaling overflows fp16; fixed in transformers 5.10.1

def _gemma4_vision_pooler_status(pooler_cls):
    """Buggy (dtype-preserving scale, <=5.9.x), fixed (fp32, >=5.10.1), unknown (fails open)."""
    import inspect
    try:
        source = inspect.getsource(pooler_cls.forward)
    except Exception:
        return "unknown"
    source = source.replace(" ", "")
    if (
        "hidden_states*=self.root_hidden_size" in source
        or "hidden_states=hidden_states*self.root_hidden_size" in source
    ):
        return "buggy"
    if "hidden_states.float()*self.root_hidden_size" in source:
        return "fixed"
    return "unknown"
pass


def _gemma4_vision_cast_dtype(vision_model, pixel_values):
    """No hook: input_proj weight dtype (pixels cast to it outside autocast), else pixel dtype."""
    embedder = getattr(vision_model, "patch_embedder", None)
    weight = getattr(getattr(embedder, "input_proj", None), "weight", None)
    if torch.is_tensor(weight):
        return weight.dtype
    if torch.is_tensor(pixel_values):
        return pixel_values.dtype
    if isinstance(pixel_values, (list, tuple)) and len(pixel_values) > 0 \
            and torch.is_tensor(pixel_values[0]):
        return pixel_values[0].dtype
    return None
pass


def _patch_gemma4_vision_pooler_fp16(pooler_cls, vision_cls):
    """Wrap vision before pooler: an interrupt must not leave an fp32-emitting pooler without the cast-back."""
    import functools
    pooler_marked = getattr(pooler_cls.forward, "_unsloth_vision_pooler_fp16", False)
    vision_marked = getattr(vision_cls.forward, "_unsloth_vision_pooler_fp16", False)
    if pooler_marked and vision_marked:
        return "already"
    if not pooler_marked:
        status = _gemma4_vision_pooler_status(pooler_cls)
        if status == "fixed":
            return "fixed"
        if status == "unknown":
            raise_error(
                "Gemma4VisionPooler.forward fp16 overflow fix",
                "unrecognized upstream pooler source - skipping",
            )
            return "unknown"

    if not vision_marked:
        _original_vision_forward = vision_cls.forward

        @functools.wraps(_original_vision_forward)
        def vision_forward(self, *args, **kwargs):
            pixel_values = args[0] if args else kwargs.get("pixel_values", None)
            # Under bf16 autocast an fp16-weight input_proj emits bf16, so capture the actual embedder output dtype.
            seen = {}
            handle = None
            embedder = getattr(self, "patch_embedder", None)
            if isinstance(embedder, torch.nn.Module):
                def _capture_embed_dtype(module, hook_args, hook_output):
                    if torch.is_tensor(hook_output):
                        seen["dtype"] = hook_output.dtype
                handle = embedder.register_forward_hook(_capture_embed_dtype)
            try:
                output = _original_vision_forward(self, *args, **kwargs)
            finally:
                if handle is not None:
                    handle.remove()
            target_dtype = seen.get("dtype")
            if target_dtype is None:
                target_dtype = _gemma4_vision_cast_dtype(self, pixel_values)
            # fp16 towers only; bf16 / fp32 stay bit-identical to upstream.
            if target_dtype != torch.float16:
                return output
            is_tuple = isinstance(output, tuple)
            hidden_states = (
                output[0] if is_tuple and len(output) > 0
                else getattr(output, "last_hidden_state", None)
            )
            if (
                torch.is_tensor(hidden_states)
                and hidden_states.is_floating_point()
                and hidden_states.dtype != target_dtype
            ):
                cast = hidden_states.to(target_dtype)
                if is_tuple:
                    # return_dict=False may nest the tuple, so also swap one level down.
                    output = tuple(
                        cast if element is hidden_states else (
                            tuple(cast if item is hidden_states else item for item in element)
                            if isinstance(element, tuple) else element
                        )
                        for element in output
                    )
                else:
                    # The capture wrapper ties the final hidden_states entry to the pre-cast state, so swap it too.
                    extra = getattr(output, "hidden_states", None)
                    if isinstance(extra, tuple) and len(extra) > 0 \
                            and extra[-1] is hidden_states:
                        output.hidden_states = extra[:-1] + (cast,)
                    output.last_hidden_state = cast
            return output

        vision_forward._unsloth_vision_pooler_fp16 = True
        vision_cls.forward = vision_forward
    if pooler_marked:
        return "repaired"

    _original_pooler_forward = pooler_cls.forward

    @functools.wraps(_original_pooler_forward)
    def pooler_forward(self, *args, **kwargs):
        if args and torch.is_tensor(args[0]) and args[0].dtype == torch.float16:
            args = (args[0].float(),) + args[1:]
        elif torch.is_tensor(kwargs.get("hidden_states", None)) and \
                kwargs["hidden_states"].dtype == torch.float16:
            kwargs["hidden_states"] = kwargs["hidden_states"].float()
        return _original_pooler_forward(self, *args, **kwargs)

    pooler_forward._unsloth_vision_pooler_fp16 = True
    pooler_cls.forward = pooler_forward
    return "patched"
pass


def patch_Gemma4VisionPoolerFP16():
    try:
        import transformers.models.gemma4.modeling_gemma4 as modeling_gemma4
    except ImportError:
        return
    except Exception as e:
        return raise_error("Gemma4VisionPooler.forward", e)
    pooler_cls = getattr(modeling_gemma4, "Gemma4VisionPooler", None)
    vision_cls = getattr(modeling_gemma4, "Gemma4VisionModel", None)
    if pooler_cls is None or vision_cls is None:
        return
    try:
        _patch_gemma4_vision_pooler_fp16(pooler_cls, vision_cls)
    except Exception as e:
        return raise_error("Gemma4VisionPooler.forward", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4VisionPoolerFP16)


@torch_compile
def _Gemma4MultimodalEmbedder_RMSNorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    output = gemma_rms_normalize(self, x.float())
    if getattr(self, "with_scale", True) and hasattr(self, "weight"):
        output = output * self.weight.float()
    # Stay in float32: the caller casts next, and a bfloat16 hop here loses precision on an fp32 projector.
    return output

def patch_Gemma4MultimodalEmbedder_forward():
    try:
        import transformers.models.gemma4.modeling_gemma4 as mod
        Gemma4MultimodalEmbedder = mod.Gemma4MultimodalEmbedder
    except (ImportError, AttributeError) as e:
        return raise_error("Gemma4MultimodalEmbedder.forward", e)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        old_dtype = inputs_embeds.dtype
        emb_norm = _Gemma4MultimodalEmbedder_RMSNorm_forward(self.embedding_pre_projection_norm, inputs_embeds)
        # Call the module, never `.weight`: a PEFT lora.Linear applies its delta only in forward.
        projection = self.embedding_projection
        # Promoting a half projector needs autocast some backends refuse, or a rebuild Dynamo cannot trace.
        weight = getattr(projection, "weight", None)
        compute_dtype = torch.float32 if weight is None else weight.dtype
        # A packed 4-bit (uint8) or FP8 weight does not say what to compute in; a cast to it would destroy the features.
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64): compute_dtype = old_dtype
        # Enclosing bf16 autocast downcasts even float32 operands; autocast rejects meta and some custom backends.
        try:
            autocast_off = torch.autocast(device_type = emb_norm.device.type, enabled = False)
        except (RuntimeError, AssertionError):
            autocast_off = contextlib.nullcontext()
        with autocast_off:
            emb_norm_proj = projection(emb_norm.to(compute_dtype))
        return emb_norm_proj.to(old_dtype)
    try:
        patch_function(
            Gemma4MultimodalEmbedder, "forward", forward, fullgraph=True,
        )
    except Exception as e:
        return raise_error("Gemma4MultimodalEmbedder.forward", e)
pass
TEMPORARY_PATCHES.append(patch_Gemma4MultimodalEmbedder_forward)


def patch_Gemma4VisionPatchEmbedder_packed_input_proj():
    """Transformers below 5.13 casts pixels to input_proj's dtype, uint8 once it is packed in 4 bit. vLLM runs this class too."""
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionPatchEmbedder
    except ImportError:
        return
    original = Gemma4VisionPatchEmbedder.forward
    if getattr(original, "_unsloth_packed_input_proj", False): return
    try:
        source = "".join(inspect.getsource(original).split())
    except (OSError, TypeError) as e:
        return raise_error("Gemma4VisionPatchEmbedder.forward", e)
    if "pixel_values.to(self.input_proj.weight.dtype)" not in source: return

    @functools.wraps(original)
    def forward(self, pixel_values, pixel_position_ids, padding_positions):
        if self.input_proj.weight.dtype.is_floating_point:
            return original(self, pixel_values, pixel_position_ids, padding_positions)
        pixel_values = (2 * (pixel_values - 0.5)).to(self.position_embedding_table.dtype)
        return self.input_proj(pixel_values) + self._position_embeddings(pixel_position_ids, padding_positions)
    forward._unsloth_packed_input_proj = True
    Gemma4VisionPatchEmbedder.forward = forward
pass
TEMPORARY_PATCHES.append(patch_Gemma4VisionPatchEmbedder_packed_input_proj)


def patch_Gemma4_static_cache_backport(phase = "post_compile"):
    """With a static cache, transformers skips Gemma's bidirectional image mask at prefill on older unsloth. #6028"""
    if phase != "post_compile": return
    # unsloth_zoo must not import unsloth; absent means too early to tell.
    vision = sys.modules.get("unsloth.models.vision")
    if vision is None or hasattr(vision, "_needs_bidirectional_multimodal_mask"): return
    for name in ("gemma4", "gemma4_unified"):
        module = sys.modules.get(f"transformers.models.{name}.modeling_{name}")
        if module is None: continue
        for obj in vars(module).values():
            # Only overlay builders; causal VLMs keep the static path.
            if isinstance(obj, type) and "create_masks_for_generate" in vars(obj):
                obj._supports_static_cache = False
pass
TEMPORARY_PATCHES.append(patch_Gemma4_static_cache_backport)
