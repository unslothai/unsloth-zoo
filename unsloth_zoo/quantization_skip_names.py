# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Keeps modules below a skipped name in 16-bit, as transformers 4.x does; 5.x matches only path start or end."""

import contextlib
import contextvars
import functools
import re
import sys

__all__ = ["patch_should_convert_module", "transformers_skip_matching", "stored_with_transformers_matching"]

_TRANSFORMERS_MATCHING = contextvars.ContextVar("unsloth_transformers_skip_matching", default = False)


@contextlib.contextmanager
def transformers_skip_matching(enabled = True):
    """Here the patched function answers as transformers."""
    token = _TRANSFORMERS_MATCHING.set(enabled)
    try:
        yield
    finally:
        _TRANSFORMERS_MATCHING.reset(token)


def stored_with_transformers_matching(quantized_modules, patterns):
    """True when a checkpoint stores a module quantized that only Unsloth's matching keeps in 16-bit."""
    import transformers.quantizers.quantizers_utils as quantizers_utils
    convert = getattr(quantizers_utils, "should_convert_module", None)
    if convert is None or not patterns:
        return False
    for name in quantized_modules:
        if not convert(name, patterns):
            with transformers_skip_matching():
                if convert(name, patterns):
                    return True
    return False


# re keeps 512 patterns and compiles again on every match once a skip list needs more.
_compiled = functools.lru_cache(maxsize = 1 << 14)(re.compile)


def patch_should_convert_module(bnb_integration = None):
    try:
        import transformers.quantizers.quantizers_utils as quantizers_utils
    except ImportError:
        return
    original = getattr(quantizers_utils, "should_convert_module", None)
    if original is None:
        return
    # unsloth wraps the patched function again for dynamic 4-bit names.
    inner = getattr(original, "_original_should_convert_module", original)
    if getattr(inner, "__name__", "") == "_unsloth_should_convert_module":
        return
    # Not __module__, which functools.wraps copies onto a wrapper.
    transformers_own = getattr(original, "__globals__", None) is vars(quantizers_utils)

    def _unsloth_should_convert_module(full_name, patterns = None):
        if patterns is None or _TRANSFORMERS_MATCHING.get():
            return original(full_name, patterns)
        should_not_convert = any(
            _compiled(key).match(full_name) or
            full_name.endswith(key) or
            f".{key}." in f".{full_name}."
            for key in patterns
        )
        if should_not_convert:
            return False
        # transformers' own rule skips nothing more and would fill re's cache again, but may refuse inline flags.
        if transformers_own and len(patterns) > 200 and not any(key.startswith("(?") for key in patterns):
            return True
        # original may be unsloth's wrapper, whose name aliases have to survive.
        return original(full_name, patterns)

    quantizers_utils.should_convert_module = _unsloth_should_convert_module
    if bnb_integration is None:
        bnb_integration = sys.modules.get("transformers.integrations.bitsandbytes")
    if bnb_integration is not None and hasattr(bnb_integration, "should_convert_module"):
        bnb_integration.should_convert_module = _unsloth_should_convert_module
