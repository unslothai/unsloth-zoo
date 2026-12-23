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

"""GRPO chunks that hold only the text rows of a mixed image / text batch: no empty image tensors reach the model."""

import pytest
import torch

from unsloth_zoo.rl_replacements import grpo_vision_chunks

IMAGE_KEYS = {
    "pixel_values", "image_grid_thw", "image_position_ids", "pixel_position_ids",
    "spatial_shapes", "pixel_attention_mask", "image_sizes",
}
# Rows 0 and 1 hold an image, rows 2 and 3 are text: one entry per tensor layout.
LAYOUTS = {
    "grid": dict(pixel_values = torch.randn(8, 12), image_grid_thw = torch.tensor([[1, 2, 2]] * 2)),
    "image_position_ids": dict(pixel_values = torch.randn(2, 16), image_position_ids = torch.ones(2, 4)),
    "pixel_position_ids": dict(pixel_values = torch.randn(2, 16), pixel_position_ids = torch.ones(2, 4)),
    "spatial_shapes": dict(
        pixel_values = torch.randn(3, 8), spatial_shapes = torch.ones(3, 2),
        pixel_attention_mask = torch.ones(3, 8), num_tiles = [2, 1, 0, 0],
    ),
    "num_tiles": dict(pixel_values = torch.randn(3, 3, 4, 4), num_tiles = [2, 1, 0, 0]),
    "flat": dict(pixel_values = torch.randn(2, 3, 4, 4), image_sizes = torch.ones(2, 2)),
    "padded": dict(pixel_values = torch.randn(4, 1, 3, 4, 4), pixel_attention_mask = torch.ones(4, 1, 4, 4)),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_text_only_chunk_has_no_image_kwargs(layout):
    types = torch.arange(24).reshape(4, 6)
    vision = dict(LAYOUTS[layout], num_images = [1, 1, 0, 0], mm_token_type_ids = types)
    images, text = grpo_vision_chunks(vision, 4, 2)
    assert images["pixel_values"].shape[0] > 0
    assert not IMAGE_KEYS & set(text)
    assert torch.equal(text["mm_token_type_ids"], types[2:])


def test_text_only_micro_batch_and_video_rows():
    empty = {
        "pixel_values": torch.empty(0, 12), "image_grid_thw": torch.empty((0, 3), dtype = torch.long),
        "num_images": [0, 0],
    }
    assert grpo_vision_chunks(empty, 2, 2) == [{}]
    video = dict(
        empty, pixel_values_videos = torch.randn(4, 12), video_grid_thw = torch.tensor([[1, 2, 2]]), num_videos = [1, 0],
    )
    first, second = grpo_vision_chunks(video, 2, 1)
    assert set(first) == {"pixel_values_videos", "video_grid_thw"} and second == {}


def _qwen():
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    config = Qwen2_5_VLConfig(
        vision_config = dict(
            depth = 1, hidden_size = 32, intermediate_size = 64, num_heads = 2, patch_size = 2, spatial_merge_size = 2,
            temporal_patch_size = 1, out_hidden_size = 32,
        ),
        text_config = dict(
            hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2,
            num_key_value_heads = 2, vocab_size = 128, pad_token_id = 0,
            rope_scaling = {"type": "mrope", "mrope_section": [2, 3, 3]},
        ),
        image_token_id = 100, video_token_id = 101, vision_start_token_id = 102, vision_end_token_id = 103,
    )
    torch.manual_seed(0)
    return Qwen2_5_VLForConditionalGeneration(config).float()


def test_split_batch_equals_the_whole_batch_on_a_real_model():
    model = _qwen()
    ids = torch.tensor([[1, 102, 100, 103, 10, 11], [1, 102, 100, 103, 12, 13], [0, 0, 1, 14, 15, 16], [0, 1, 17, 18, 19, 20]])
    mask = (ids != 0).long()
    vision = dict(LAYOUTS["grid"], num_images = [1, 1, 0, 0], mm_token_type_ids = (ids == 100).long())

    def run(batch_size):
        model.zero_grad()
        logits = []
        for start, chunk in zip(range(0, 4, batch_size), grpo_vision_chunks(vision, 4, batch_size)):
            rows = slice(start, start + batch_size)
            chunk.pop("mm_token_type_ids") if "mm_token_type_ids" not in _forward_names(model) else None
            logits.append(model(input_ids = ids[rows], attention_mask = mask[rows], **chunk).logits[:, -3:])
        logits = torch.cat(logits)
        logits.log_softmax(-1)[..., 5].sum().backward()
        return logits.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]

    whole, whole_grads = run(4)
    for batch_size in (2, 1):
        split, split_grads = run(batch_size)
        torch.testing.assert_close(split, whole, atol = 1e-5, rtol = 1e-5)
        assert len(split_grads) == len(whole_grads)
        for a, b in zip(split_grads, whole_grads):
            torch.testing.assert_close(a, b, atol = 1e-5, rtol = 1e-4)


def _forward_names(model):
    import inspect
    return inspect.signature(type(model).forward).parameters
