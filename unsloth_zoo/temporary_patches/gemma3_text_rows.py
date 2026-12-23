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

"""Gemma 3 with vision: train on text rows on Transformers 5.0.0 to 5.5.4.

Those versions refuse every training step without `token_type_ids`, which only mark image tokens. SFT adds zeros, but the
RL trainers and a custom loop call the model without them. 4.57.6 and 5.6.0+ build the plain causal mask instead,
so do that. A step with `pixel_values` still needs the ids: without them the image tokens would get a causal mask.
"""

import inspect

# Only TEMPORARY_PATCHES from .common: the CPU runtime loads this file on its own (cpu/runtime.py).
from .common import TEMPORARY_PATCHES

__all__ = ["patch_gemma3_text_rows"]


def _plain_mask_for_text_rows(original):
    names = list(inspect.signature(original).parameters)

    # No functools.wraps: the compiler would follow __wrapped__ and copy the original's source instead.
    def create_causal_mask_mapping(*args, **kwargs):
        given = {**dict(zip(names, args)), **kwargs}
        if given.get("token_type_ids") is None and given.get("pixel_values") is None:
            given["is_training"] = False
            return original(**given)
        return original(*args, **kwargs)

    create_causal_mask_mapping.__doc__ = original.__doc__
    create_causal_mask_mapping._unsloth_original = original
    return create_causal_mask_mapping


def patch_gemma3_text_rows():
    try:
        from transformers.models.gemma3 import modeling_gemma3
    except Exception:
        return False
    original = getattr(modeling_gemma3, "create_causal_mask_mapping", None)
    if original is None or hasattr(original, "_unsloth_original"):
        return False
    try:
        refuses = "`token_type_ids` is required" in inspect.getsource(original)
        names = inspect.signature(original).parameters
    except (OSError, TypeError, ValueError):
        return False
    if not refuses or not {"token_type_ids", "pixel_values", "is_training"} <= set(names):
        return False
    modeling_gemma3.create_causal_mask_mapping = _plain_mask_for_text_rows(original)
    return True


TEMPORARY_PATCHES.append(patch_gemma3_text_rows)
