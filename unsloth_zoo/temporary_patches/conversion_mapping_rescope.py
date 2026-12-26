# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Re-scopes leaked submodule renamings: transformers 5.4.0 to 5.5.4 (PR 44300), fixed in 5.6.0 (PR 45567)."""

__all__ = [
    "patch_transformers_composite_prefix_renaming",
]

import functools
import sys

from .common import (
    TEMPORARY_PATCHES,
    RESCOPE_PATCH_FLAG,
    UNSLOTH_ENABLE_LOGGING,
    WRAPPER_INNER_ATTR,
    logger,
)
from .utils import raise_error

# unsloth's own wrapper carries this mark.
_UNSLOTH_PATCH_FLAG = "_unsloth_patched_composite_prefix_renaming"

# Several samples also cover a mapping that rewrites only some leaf names.
_RENAMING_SAMPLE = 8

_MAX_WRAPPER_DEPTH = 8


def _transformers_rescopes_submodule_prefix_renamings():
    """Probes the API, not a version; True also for unrecognised builds, which are left alone."""
    try:
        import inspect
        from transformers import conversion_mapping
        from transformers import core_model_loading
    except Exception:
        return True
    extract = getattr(conversion_mapping, "extract_weight_conversions_for_model", None)
    if extract is None:
        return True
    transform = getattr(core_model_loading, "WeightTransform", None)
    if transform is not None and hasattr(transform, "scope_prefix"):
        return True
    prefix_change = getattr(core_model_loading, "PrefixChange", None)
    if prefix_change is not None and hasattr(prefix_change, "with_submodel_prefix"):
        return True
    try:
        return "model_prefix" in inspect.signature(extract).parameters
    except Exception:
        return True


def _patterns(conversion):
    """transformers 5.5.x rewrites the live patterns in __post_init__; 5.4.0 has only the live ones."""
    source = getattr(conversion, "_original_source_patterns", None) or conversion.source_patterns
    target = getattr(conversion, "_original_target_patterns", None) or conversion.target_patterns
    return list(source), list(target)


def _renaming_signature(conversion):
    """Compare by value: get_checkpoint_conversion_mapping returns deep copies."""
    source, target = _patterns(conversion)
    return (type(conversion).__name__, tuple(source), tuple(target))


def _sample_submodule_keys(submodule, prefix):
    """Names are spelled as the parent model spells them."""
    keys = []
    try:
        for name, _ in submodule.named_parameters(recurse = True):
            keys.append(f"{prefix}.{name}")
            if len(keys) >= _RENAMING_SAMPLE:
                return keys
        for name, _ in submodule.named_buffers(recurse = True):
            keys.append(f"{prefix}.{name}")
            if len(keys) >= _RENAMING_SAMPLE:
                break
    except Exception:
        return []
    return keys


def _renaming_destroys_keys(conversion, sample_keys, model_keys):
    """True when a real key is renamed to a name the model lacks; one rename onto a real name gives False."""
    destroys = False
    for key in sample_keys:
        try:
            renamed, matched = conversion.rename_source_key(key)
        except Exception:
            return False
        if matched is None or renamed == key:
            continue
        if renamed in model_keys:
            return False
        destroys = True
    return destroys


def _prefixed_pattern(pattern, prefix):
    if pattern.startswith("^"):
        return f"^{prefix}.{pattern[1:]}"
    return f"{prefix}.{pattern}"


def _rescoped_renaming(conversion, prefix, sample_keys, model_keys):
    """None unless all source patterns are ^-anchored and no sampled key moves to a name the model lacks."""
    from transformers.core_model_loading import WeightRenaming

    source, target = _patterns(conversion)
    if not all(pattern.startswith("^") for pattern in source):
        return None

    patterns = {
        "source_patterns": [_prefixed_pattern(p, prefix) for p in source],
        "target_patterns": [_prefixed_pattern(p, prefix) for p in target],
    }
    try:
        rescoped = type(conversion)(**patterns)
    except Exception:
        # PrefixChange takes prefixes, not patterns, so fall back to WeightRenaming.
        try:
            rescoped = WeightRenaming(**patterns)
        except Exception:
            return None
    for key in sample_keys:
        try:
            renamed, matched = rescoped.rename_source_key(key)
        except Exception:
            return None
        if matched is not None and renamed != key and renamed not in model_keys:
            return None
    return rescoped


def _leaked_submodule_prefix_renamings(model):
    """The first module of each model type wins; the parent's own renamings are skipped."""
    from transformers.conversion_mapping import extract_weight_conversions_for_model
    from transformers.core_model_loading import WeightRenaming
    from transformers.modeling_utils import PreTrainedModel

    def extract(module, prefix):
        # Some transformers releases also take the submodule's dotted path.
        try:
            return extract_weight_conversions_for_model(module, prefix)
        except TypeError:
            return extract_weight_conversions_for_model(module)

    model_keys = set()
    for name, _ in model.named_parameters(remove_duplicate = False):
        model_keys.add(name)
    for name, _ in model.named_buffers(remove_duplicate = False):
        model_keys.add(name)

    own = set()
    seen_model_types = set()
    own_conversions = extract(model, "")
    if own_conversions is not None:
        seen_model_types.add(getattr(model.config, "model_type", None))
        own.update(_renaming_signature(c) for c in own_conversions)

    leaked = {}
    for name, submodule in model.named_modules():
        if submodule is model or not name or not isinstance(submodule, PreTrainedModel):
            continue
        model_type = getattr(getattr(submodule, "config", None), "model_type", None)
        if model_type is None or model_type in seen_model_types:
            continue
        conversions = extract(submodule, name)
        if conversions is None:
            continue
        seen_model_types.add(model_type)
        sample_keys = _sample_submodule_keys(submodule, name)
        if not sample_keys:
            continue
        for conversion in conversions:
            if not isinstance(conversion, WeightRenaming):
                continue
            signature = _renaming_signature(conversion)
            if signature in own or signature in leaked:
                continue
            if _renaming_destroys_keys(conversion, sample_keys, model_keys):
                leaked[signature] = (name, sample_keys)
    return leaked, model_keys


def _rescope_conversions(model, conversions):
    from transformers.core_model_loading import WeightRenaming

    leaked, model_keys = _leaked_submodule_prefix_renamings(model)
    if not leaked:
        return conversions

    rescoped_conversions = []
    fixed = 0
    dropped = 0
    for conversion in conversions:
        scoped_by_transformers = isinstance(conversion, WeightRenaming) and (
            getattr(conversion, "scope_prefix", None) is not None
        )
        entry = (
            leaked.get(_renaming_signature(conversion))
            if isinstance(conversion, WeightRenaming) and not scoped_by_transformers
            else None
        )
        if entry is None:
            rescoped_conversions.append(conversion)
            continue
        prefix, sample_keys = entry
        replacement = _rescoped_renaming(conversion, prefix, sample_keys, model_keys)
        if replacement is None:
            dropped += 1
            continue
        rescoped_conversions.append(replacement)
        fixed += 1

    if not fixed and not dropped:
        # Return the caller's own list so identity shows no change.
        return conversions

    if UNSLOTH_ENABLE_LOGGING:
        logger.info(
            f"Unsloth: re-scoped {fixed} and dropped {dropped} checkpoint renaming(s) that "
            f"transformers merged into {type(model).__name__}'s conversion mapping from a "
            f"submodule, where they rewrite the model's own weight names into names it does "
            f"not have (transformers PR #45567, released in 5.6.0)"
        )
    return rescoped_conversions


def _wrapper_chain(function):
    chain = []
    seen = 0
    while function is not None and seen < _MAX_WRAPPER_DEPTH:
        if any(function is already for already in chain):
            break
        chain.append(function)
        function = (
            getattr(function, "__wrapped__", None)
            or getattr(function, WRAPPER_INNER_ATTR, None)
        )
        seen += 1
    return chain


def _repair_already_installed(function):
    """Wrappers that must survive rescope use WRAPPER_INNER_ATTR, not __wrapped__ (moe_utils_bnb4bit.py)."""
    seen = 0
    while function is not None and seen < _MAX_WRAPPER_DEPTH:
        if getattr(function, RESCOPE_PATCH_FLAG, False):
            return True
        if getattr(function, _UNSLOTH_PATCH_FLAG, False):
            return True
        function = getattr(function, "__wrapped__", None) or getattr(function, WRAPPER_INNER_ATTR, None)
        seen += 1
    return False


def patch_transformers_composite_prefix_renaming():
    if _transformers_rescopes_submodule_prefix_renamings():
        return
    try:
        from transformers import conversion_mapping
    except Exception as e:
        return raise_error("transformers.conversion_mapping", e)

    original = getattr(conversion_mapping, "get_model_conversion_mapping", None)
    if original is None:
        return
    # unsloth may have installed its copy first, under moe_utils_bnb4bit.py's wrapper.
    if _repair_already_installed(original):
        return
    # Wrap the live function: unwrapping __wrapped__ first would drop a third party's wrapper.
    superseded = _wrapper_chain(original)

    @functools.wraps(original)
    def get_model_conversion_mapping(*args, **kwargs):
        conversions = original(*args, **kwargs)
        try:
            model = kwargs["model"] if "model" in kwargs else (args[0] if args else None)
            if model is None or not conversions:
                return conversions
            return _rescope_conversions(model, conversions)
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.info(f"Unsloth: Could not re-scope the conversion mapping ({e})")
            return conversions

    # Set explicitly so the patch stays detectable and undoable without functools.wraps.
    get_model_conversion_mapping.__wrapped__ = original
    setattr(get_model_conversion_mapping, RESCOPE_PATCH_FLAG, True)

    try:
        conversion_mapping.get_model_conversion_mapping = get_model_conversion_mapping
        # Modules that imported the name hold the old object, so rebind it in these packages only.
        owning_packages = ("transformers", "peft", "unsloth_zoo", "unsloth")
        for module_name, module in list(sys.modules.items()):
            if module is None or module is conversion_mapping:
                continue
            root = module_name.partition(".")[0]
            if root not in owning_packages:
                continue
            namespace = getattr(module, "__dict__", None)
            if not isinstance(namespace, dict):
                continue
            # getattr would trigger __getattr__ of transformers' lazy modules and walk the whole model zoo.
            try:
                bound = namespace.get("get_model_conversion_mapping", None)
                if not callable(bound) or bound is get_model_conversion_mapping:
                    continue
                # Any other binding is someone else's wrapper; overwriting it would silently drop their behaviour.
                if not any(bound is known for known in superseded):
                    if UNSLOTH_ENABLE_LOGGING:
                        logger.info(
                            f"Unsloth: leaving {module_name}.get_model_conversion_mapping "
                            f"alone, it holds another wrapper we do not supersede"
                        )
                    continue
                module.get_model_conversion_mapping = get_model_conversion_mapping
            except Exception:
                continue
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(
                "Unsloth: Patching transformers `get_model_conversion_mapping` so a "
                "pre-quantized multimodal checkpoint keeps its bitsandbytes quant_state "
                "(transformers PR #45567)"
            )
    except Exception as e:
        return raise_error("transformers.get_model_conversion_mapping", e)
pass
TEMPORARY_PATCHES.append(patch_transformers_composite_prefix_renaming)
