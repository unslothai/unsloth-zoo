# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""torch >= 2.12 config is per thread; publish values so autograd's device thread (checkpoint recompute) sees them."""

__all__ = [
    "set_torch_config",
    "publish_torch_config",
    "torch_config_is_per_thread",
    "tag_inductor_cache",
]

import os
import sys
from contextvars import ContextVar

_CACHE_VARS = (
    ("_hash_dirty_var", True),
    ("_hash_cache_var", None),
    ("_get_dict_dirty_keys_var", None),
    ("_get_dict_cache_var", None),
)


def _entry(config_module, name):
    config = getattr(config_module, "_config", None)
    if not isinstance(config, dict):
        return None
    return config.get(name)


def torch_config_is_per_thread(config_module, name = None):
    """True when assignments to `config_module` are stored per thread (torch >= 2.12)."""
    config = getattr(config_module, "_config", None)
    if not isinstance(config, dict) or not config:
        return False
    entry = config.get(name) if name is not None else next(iter(config.values()))
    return isinstance(getattr(entry, "user_override", None), ContextVar)


def _invalidate_caches(config_module):
    if hasattr(config_module, "_is_dirty"):
        config_module._is_dirty = True
    module_name = getattr(config_module, "__name__", "torch_config")
    for attr, default in _CACHE_VARS:
        if isinstance(getattr(config_module, attr, None), ContextVar):
            setattr(config_module, attr, ContextVar(f"{module_name}.{attr}", default = default))


def _publish(config_module, name, value, force, depth = 0):
    entry = _entry(config_module, name)
    if entry is None or not isinstance(getattr(entry, "user_override", None), ContextVar):
        return False
    alias = getattr(entry, "alias", None)
    if alias is not None:
        module_name, _, target = alias.rpartition(".")
        target_module = sys.modules.get(module_name)
        if target_module is None or depth > 4:
            return False
        return _publish(target_module, target, value, force, depth + 1)
    if force:
        entry.env_value_force = value
    else:
        entry.env_value_default = value
    _invalidate_caches(config_module)
    return True


def publish_torch_config(config_module, name, force = False):
    """Publish `config_module.name` to every thread; force also overrides other threads and `config.patch`."""
    if _entry(config_module, name) is None:
        return False
    return _publish(config_module, name, getattr(config_module, name), force)


def set_torch_config(config_module, name, value, force = False):
    setattr(config_module, name, value)
    _publish(config_module, name, value, force)
    return value


def tag_inductor_cache(tag):
    """Add `tag` to the compile cache key, which does not see our patches."""
    try:
        import torch.compiler.config as config
    except ImportError:
        return
    current = getattr(config, "cache_key_tag", None)
    if not isinstance(current, str):
        return
    tags = [t for t in current.split(",") if t]
    if tag not in tags:
        set_torch_config(config, "cache_key_tag", ",".join(tags + [tag]))
    # Inductor compile workers read the tag from the environment at startup.
    os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] = config.cache_key_tag
