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

"""Clone sliding window cache slices that would otherwise pin the whole prompt's storage."""
import functools

import torch

from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING
from .utils import logger

__all__ = ["patch_sliding_cache_storage"]


def _holds_too_much(t):
    return type(t) is torch.Tensor and t.untyped_storage().nbytes() > 2 * t.numel() * t.element_size()


def _keep_only_the_window(layer):
    if torch.compiler.is_compiling():
        return
    if _holds_too_much(layer.keys):
        layer.keys = layer.keys.clone()
    if _holds_too_much(layer.values):
        layer.values = layer.values.clone()


def patch_sliding_cache_storage():
    try:
        from transformers.cache_utils import DynamicSlidingWindowLayer
    except Exception:
        return
    original, original_crop = DynamicSlidingWindowLayer.update, DynamicSlidingWindowLayer.crop
    if getattr(original, "_unsloth_patched", False):
        return

    @functools.wraps(original)
    def update(self, key_states, value_states, *args, **kwargs):
        out = original(self, key_states, value_states, *args, **kwargs)
        if key_states.shape[-2] > 1:
            _keep_only_the_window(self)
        return out

    # Assisted decoding on transformers 5 keeps the whole prompt in update and slices it here.
    @functools.wraps(original_crop)
    def crop(self, *args, **kwargs):
        out = original_crop(self, *args, **kwargs)
        _keep_only_the_window(self)
        return out

    update._unsloth_patched = True
    DynamicSlidingWindowLayer.update = update
    DynamicSlidingWindowLayer.crop = crop
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: Patched the sliding window cache to drop the rest of a long prompt at once.")

TEMPORARY_PATCHES.append(patch_sliding_cache_storage)
