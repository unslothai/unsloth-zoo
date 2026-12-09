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

# transformers 5.3 - 5.26 advance past a vision block by max(h, w) // merge, so text after a multi-frame video
# overlaps its positions. Restore the <= 5.0 advance (max position + 1), except in 5.3 - 5.5.4, where frames
# share one temporal position and the stock advance must stay (Qwen2.5-VL images would move).

import inspect
import linecache
import textwrap

from .common import TEMPORARY_PATCHES
from .utils import raise_error

__all__ = ["patch_vl_video_rope_index"]

_BUGGY_ADVANCE = "current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size"
_FIXED_ADVANCE = "current_pos = int(vision_position_ids.max()) + 1"

# Ernie was renamed after transformers 5.0.
_TARGETS = (
    ("transformers.models.qwen2_vl.modeling_qwen2_vl", ("Qwen2VLModel",)),
    ("transformers.models.qwen2_5_vl.modeling_qwen2_5_vl", ("Qwen2_5_VLModel",)),
    ("transformers.models.ernie4_5_vl_moe.modeling_ernie4_5_vl_moe", ("Ernie4_5_VLMoeModel", "Ernie4_5_VL_MoeModel")),
)


def _rewrite_get_rope_index_source(source):
    source = textwrap.dedent(source)
    if _BUGGY_ADVANCE not in source:
        return None
    if "vision_position_ids = self.get_vision_position_ids(" not in source:
        return None
    return source.replace(_BUGGY_ADVANCE, _FIXED_ADVANCE)


def _temporal_positions_advance(model_class):
    try:
        import torch
        get_ids = getattr(model_class, "get_vision_position_ids")
        if isinstance(inspect.getattr_static(model_class, "get_vision_position_ids"), staticmethod):
            ids = get_ids(0, torch.tensor([2, 1, 1]), 1, 1, 1)
        else:
            ids = get_ids(None, 0, torch.tensor([2, 1, 1]), 1, 1, 1)
        return int(ids[0].max()) > int(ids[0].min())
    except Exception:
        return False
pass


def _build_fixed_get_rope_index(module, model_class, original):
    source = _rewrite_get_rope_index_source(inspect.getsource(original))
    if source is None:
        return None
    filename = f"<unsloth vl_video_rope_index {model_class.__name__}.get_rope_index>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends = True), filename)
    namespace = {}
    exec(compile(source, filename, "exec"), module.__dict__, namespace)
    fixed = namespace["get_rope_index"]
    fixed.__qualname__ = f"{model_class.__qualname__}.get_rope_index"
    fixed.__module__ = module.__name__
    fixed.__doc__ = original.__doc__
    return fixed


def _patch_class(module, class_name):
    model_class = getattr(module, class_name, None)
    if model_class is None:
        return
    # Only the class that defines it; subclasses inherit the fixed function.
    original = model_class.__dict__.get("get_rope_index")
    if original is None:
        return
    if getattr(original, "_unsloth_vl_video_rope_index", False):
        return
    if not _temporal_positions_advance(model_class):
        return
    try:
        fixed = _build_fixed_get_rope_index(module, model_class, original)
    except Exception as e:
        return raise_error(f"{class_name}.get_rope_index", e)
    if fixed is None:
        return
    fixed._unsloth_vl_video_rope_index = True
    fixed._unsloth_original_get_rope_index = original
    model_class.get_rope_index = fixed


def patch_vl_video_rope_index():
    import importlib
    for module_name, class_names in _TARGETS:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        except Exception as e:
            raise_error(f"{module_name}.get_rope_index", e)
            continue
        for class_name in class_names:
            _patch_class(module, class_name)
TEMPORARY_PATCHES.append(patch_vl_video_rope_index)
