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
"""Names in llm_int8_skip_modules keep a module and everything below it in 16-bit on transformers 5.x, as on 4.x.

5.x matches a name at the start or the end of the module path only: "router" misses `model.layers.0.router.proj` and
"vision_tower" misses `model.vision_tower.encoder.layers.0`. Imported by the GPU and the CPU route, so no GPU code here."""

import re
import sys

__all__ = ["patch_should_convert_module"]


def patch_should_convert_module(bnb_integration = None):
    """Idempotent; nothing to do on transformers 4.x. `bnb_integration`: transformers.integrations.bitsandbytes, which
    holds the function under its own name once it is imported."""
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
        if patterns is None:
            return True
        should_not_convert = any(
            re.match(f"{key}\\.", full_name) or
            re.match(f"{key}", full_name) or
            full_name.endswith(key) or
            f".{key}." in f".{full_name}."
            for key in patterns
        )
        return not should_not_convert

    quantizers_utils.should_convert_module = _unsloth_should_convert_module
    if bnb_integration is None:
        bnb_integration = sys.modules.get("transformers.integrations.bitsandbytes")
    if bnb_integration is not None and hasattr(bnb_integration, "should_convert_module"):
        bnb_integration.should_convert_module = _unsloth_should_convert_module
