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

import functools
import inspect

import torch

from .common import TEMPORARY_PATCHES

__all__ = ["patch_NemotronAsrStreamingEncoder_eager_mask"]


def patch_NemotronAsrStreamingEncoder_eager_mask():
    """The encoder reads True as "attend", but attn_implementation = "eager" gives it a float mask, where 0 means
    "attend": the output was NaN."""
    try:
        from transformers.models.nemotron_asr_streaming import modeling_nemotron_asr_streaming as modeling
        original = modeling.create_bidirectional_mask
        attention = inspect.unwrap(modeling.NemotronAsrStreamingEncoderAttention.forward)
        if "logical_not" not in attention.__code__.co_names:
            return
    except Exception:
        return
    if getattr(original, "_unsloth_eager_mask", False):
        return

    @functools.wraps(original)
    def create_bidirectional_mask(*args, **kwargs):
        mask = original(*args, **kwargs)
        if isinstance(mask, torch.Tensor) and mask.is_floating_point():
            return mask == 0
        return mask

    create_bidirectional_mask._unsloth_eager_mask = True
    modeling.create_bidirectional_mask = create_bidirectional_mask


TEMPORARY_PATCHES.append(patch_NemotronAsrStreamingEncoder_eager_mask)
