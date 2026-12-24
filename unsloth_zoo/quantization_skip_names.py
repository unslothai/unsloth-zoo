# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Makes transformers 5.x keep everything below a llm_int8_skip_modules name in 16-bit, as 4.x does: 5.x matches the start or
end of the path only, so "router" misses `layers.0.router.proj`. Shared by the GPU and CPU routes: no GPU code here."""

import contextlib
import contextvars
import re
import sys

__all__ = ["patch_should_convert_module", "transformers_skip_matching", "stored_with_transformers_matching"]

_TRANSFORMERS_MATCHING = contextvars.ContextVar("unsloth_transformers_skip_matching", default = False)


@contextlib.contextmanager
def transformers_skip_matching(enabled = True):
    """Inside, the patched function answers as transformers itself."""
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


def patch_should_convert_module(bnb_integration = None):
    """Idempotent; a no-op on transformers 4.x."""
    try:
        import transformers.quantizers.quantizers_utils as quantizers_utils
    except ImportError:
        return
    original = getattr(quantizers_utils, "should_convert_module", None)
    if original is None:
        return
    # unsloth wraps the patched function once more, for dynamic 4-bit names.
    inner = getattr(original, "_original_should_convert_module", original)
    if getattr(inner, "__name__", "") == "_unsloth_should_convert_module":
        return

    def _unsloth_should_convert_module(full_name, patterns = None):
        if patterns is None or _TRANSFORMERS_MATCHING.get():
            return original(full_name, patterns)
        should_not_convert = any(
            re.match(f"{key}\\.", full_name) or
            re.match(f"{key}", full_name) or
            full_name.endswith(key) or
            f".{key}." in f".{full_name}."
            for key in patterns
        )
        # original may be unsloth's wrapper, whose name aliases have to survive.
        return not should_not_convert and original(full_name, patterns)

    quantizers_utils.should_convert_module = _unsloth_should_convert_module
    if bnb_integration is None:
        bnb_integration = sys.modules.get("transformers.integrations.bitsandbytes")
    if bnb_integration is not None and hasattr(bnb_integration, "should_convert_module"):
        bnb_integration.should_convert_module = _unsloth_should_convert_module
