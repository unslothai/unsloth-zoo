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

"""Qwen2-VL / Qwen2.5-VL / Ernie-4.5-VL get_rope_index: text after a multi-frame video must start at
the video's max position + 1 (transformers 5.5.4 - 5.26 advance by max(h, w) // merge instead)."""

import importlib
import inspect
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

TEXT_ID = 10

MODELS = {
    "qwen2_5_vl": (("Qwen2_5_VLModel",), ("Qwen2_5_VLConfig",)),
    "qwen2_vl": (("Qwen2VLModel",), ("Qwen2VLConfig",)),
    # Renamed after transformers 5.0.
    "ernie4_5_vl_moe": (("Ernie4_5_VLMoeModel", "Ernie4_5_VL_MoeModel"), ("Ernie4_5_VLMoeConfig", "Ernie4_5_VL_MoeConfig")),
}


def _apply_patch():
    try:
        from unsloth_zoo.temporary_patches.vl_video_rope_index import patch_vl_video_rope_index
    except ImportError:
        return
    patch_vl_video_rope_index()


def _load(model_type):
    class_names, config_names = MODELS[model_type]
    try:
        modeling = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
        configuration = importlib.import_module(f"transformers.models.{model_type}.configuration_{model_type}")
    except ImportError:
        pytest.skip(reason = f"{model_type} is not in this transformers")
    model_class = next((getattr(modeling, n) for n in class_names if hasattr(modeling, n)), None)
    if model_class is None or "get_rope_index" not in model_class.__dict__:
        pytest.skip(reason = f"{model_type} has no get_rope_index in this transformers")
    _apply_patch()
    try:
        from unsloth_zoo.temporary_patches.vl_video_rope_index import _temporal_positions_advance
    except ImportError:  # merge base: no gate, every class counts as per-frame
        def _temporal_positions_advance(model_class):
            return True
    if hasattr(model_class, "get_vision_position_ids") and not _temporal_positions_advance(model_class):
        assert not getattr(model_class.get_rope_index, "_unsloth_vl_video_rope_index", False)
        pytest.skip(reason = "transformers 5.3 - 5.5.4 give a video one temporal position; patch stays off")
    config = next(getattr(configuration, n) for n in config_names if hasattr(configuration, n))()
    stub = model_class.__new__(model_class)
    object.__setattr__(stub, "config", config)  # no nn.Module init: get_rope_index only reads config
    return model_class, stub, config


def _build(config, segments):
    """segments: ("text", n) | ("image", (t, h, w)) | ("video", (t, h, w)); returns kwargs for get_rope_index."""
    vcfg = config.vision_config
    merge = vcfg.spatial_merge_size
    t_merge = getattr(vcfg, "temporal_merge_size", 1)
    image_id = getattr(config, "image_token_id", None)
    video_id = getattr(config, "video_token_id", None)
    start_id = getattr(config, "vision_start_token_id", None)
    ids, types, images, videos = [], [], [], []
    for kind, value in segments:
        if kind == "text":
            ids += [TEXT_ID] * value
            types += [0] * value
            continue
        t, h, w = value
        n = (t // (t_merge if kind == "video" else 1)) * (h // merge) * (w // merge)
        if start_id is not None:  # transformers <= 5.0 finds vision blocks via the start token
            ids.append(start_id)
            types.append(0)
        ids += [image_id if kind == "image" else video_id] * n
        types += [1 if kind == "image" else 2] * n
        (images if kind == "image" else videos).append([t, h, w])
    kwargs = dict(
        input_ids = torch.tensor([ids]),
        mm_token_type_ids = torch.tensor([types], dtype = torch.int32),
        image_grid_thw = torch.tensor(images) if images else None,
        video_grid_thw = torch.tensor(videos) if videos else None,
        attention_mask = torch.ones(1, len(ids), dtype = torch.long),
    )
    if videos:
        kwargs["second_per_grid_ts"] = torch.tensor([1.0] * len(videos))
    return kwargs, types


def _rope(fn, stub, config, segments):
    kwargs, types = _build(config, segments)
    params = inspect.signature(fn).parameters
    kwargs = {k: v for k, v in kwargs.items() if k in params}  # <= 5.0 has no mm_token_type_ids
    position_ids, deltas = fn(stub, **kwargs)
    return position_ids[:, 0], deltas, types


def _assert_blocks_follow(position_ids, types):
    """Each block (text run, image, video) starts right after everything before it."""
    blocks, start = [], 0
    for i in range(1, len(types) + 1):
        if i == len(types) or types[i] != types[start]:
            blocks.append((types[start], start, i))
            start = i
    for kind, s, e in blocks:
        if s == 0:
            continue
        prev_max = int(position_ids[:, :s].max())
        assert int(position_ids[:, s:e].min()) == prev_max + 1, (kind, s, position_ids[:, s:e].min(), prev_max)
        if kind == 0:
            expected = torch.arange(prev_max + 1, prev_max + 1 + (e - s))
            assert torch.equal(position_ids[:, s:e], expected.expand(3, -1))


# grid_thw as the processors emit it; spatial merge 2 -> Qwen: 4 x 4 x 4 tokens, Ernie (temporal merge 2): 2 x 4 x 4.
VIDEO = ("video", (4, 8, 8))
LONG_VIDEO = ("video", (16, 4, 4))  # many frames, small frames: overlaps on Ernie too
IMAGE = ("image", (1, 8, 8))


@pytest.mark.parametrize("video", [VIDEO, LONG_VIDEO], ids = ["video_4x8x8", "video_16x4x4"])
@pytest.mark.parametrize("model_type", list(MODELS))
def test_text_after_video_starts_after_video(model_type, video):
    model_class, stub, config = _load(model_type)
    segments = [("text", 3), video, ("text", 5)]
    position_ids, deltas, types = _rope(model_class.get_rope_index, stub, config, segments)
    first_text = types.index(2) + types.count(2)
    video = position_ids[:, types.index(2):first_text]
    assert int(position_ids[0, first_text]) == int(video.max()) + 1
    _assert_blocks_follow(position_ids, types)
    # Generation continues from rope_deltas: the next token must follow the last prompt token.
    assert int(deltas[0, 0]) + len(types) == int(position_ids[:, -1].max()) + 1


@pytest.mark.parametrize("model_type", list(MODELS))
def test_mixed_image_video_text(model_type):
    model_class, stub, config = _load(model_type)
    segments = [("text", 3), IMAGE, ("text", 2), VIDEO, ("text", 4), IMAGE, LONG_VIDEO, ("text", 5)]
    position_ids, deltas, types = _rope(model_class.get_rope_index, stub, config, segments)
    _assert_blocks_follow(position_ids, types)
    assert int(deltas[0, 0]) + len(types) == int(position_ids[:, -1].max()) + 1


@pytest.mark.parametrize("model_type", list(MODELS))
def test_images_unchanged(model_type):
    model_class, stub, config = _load(model_type)
    patched = model_class.get_rope_index
    original = getattr(patched, "_unsloth_original_get_rope_index", patched)
    segments = [("text", 3), IMAGE, ("text", 2), ("image", (1, 12, 8)), ("text", 4)]
    pos_a, delta_a, types = _rope(patched, stub, config, segments)
    pos_b, delta_b, _ = _rope(original, stub, config, segments)
    assert torch.equal(pos_a, pos_b) and torch.equal(delta_a, delta_b)
    _assert_blocks_follow(pos_a, types)


def test_patch_skips_source_without_needle():
    from unsloth_zoo.temporary_patches.vl_video_rope_index import (
        _BUGGY_ADVANCE, _FIXED_ADVANCE, _rewrite_get_rope_index_source,
    )
    fixed_upstream = (
        "def get_rope_index(self):\n"
        "    vision_position_ids = self.get_vision_position_ids(current_pos)\n"
        "    current_pos = vision_position_ids.max() + 1\n"
    )
    assert _rewrite_get_rope_index_source(fixed_upstream) is None
    buggy = fixed_upstream.replace("current_pos = vision_position_ids.max() + 1", _BUGGY_ADVANCE)
    rewritten = _rewrite_get_rope_index_source(buggy)
    assert rewritten is not None and _FIXED_ADVANCE in rewritten and _BUGGY_ADVANCE not in rewritten
    # Needle present but positions bound under another name: leave it alone.
    assert _rewrite_get_rope_index_source(buggy.replace("vision_position_ids =", "pos =")) is None


def test_patch_is_idempotent():
    model_class, _, _ = _load("qwen2_5_vl")
    first = model_class.get_rope_index
    _apply_patch()
    assert model_class.get_rope_index is first


def test_patch_skips_collapsed_temporal_positions():
    """transformers 5.3 - 5.5.4 give all frames one temporal position: keep the stock advance there."""
    from unsloth_zoo.temporary_patches.vl_video_rope_index import _temporal_positions_advance

    class Collapsed:
        def get_vision_position_ids(self, start_position, grid_thw, temp_merge_size = 1, spatial_merge_size = 1, time_interval = 1, device = None):
            n = int(grid_thw.prod())
            return torch.full((3, n), start_position * time_interval)

    class PerFrame:
        def get_vision_position_ids(self, start_position, grid_thw, temp_merge_size = 1, spatial_merge_size = 1, time_interval = 1, device = None):
            t = torch.arange(int(grid_thw[0])).repeat_interleave(int(grid_thw[1] * grid_thw[2]))
            return torch.stack([t + start_position, t * 0 + start_position, t * 0 + start_position])

    class Missing:
        pass

    assert not _temporal_positions_advance(Collapsed)
    assert _temporal_positions_advance(PerFrame)
    assert not _temporal_positions_advance(Missing)
