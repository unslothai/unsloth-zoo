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

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from unsloth_zoo.vision_utils import UnslothVisionDataCollator, _ImageSide, _array_to_pil

W, H = 80, 60
ARRAY = np.random.RandomState(0).randint(0, 256, (H, W, 3), dtype = np.uint8)


def _as(kind):
    if kind == "numpy_hwc":
        return ARRAY.copy()
    if kind == "torch_chw":
        return torch.from_numpy(ARRAY).permute(2, 0, 1).contiguous()
    if kind == "numpy_float01":
        return ARRAY.astype(np.float32) / 255
    raise ValueError(kind)


def _resizer(image_size, dimension = 0):
    collator = UnslothVisionDataCollator.__new__(UnslothVisionDataCollator)
    collator.image_size = image_size
    collator.size_func = _ImageSide(dimension)
    collator.snap_to_patch_size = False
    collator.patch_size = 14
    return collator


@pytest.mark.parametrize("kind", ["numpy_hwc", "torch_chw", "numpy_float01"])
@pytest.mark.parametrize("image_size", [40, (32, 32), 512])
def test_array_images_resize_like_pil(kind, image_size):
    want = _resizer(image_size)._resize_images_inplace([Image.fromarray(ARRAY)])[0]
    got = _resizer(image_size)._resize_images_inplace([_as(kind)])[0]
    assert isinstance(got, Image.Image)
    assert got.size == want.size
    diff = np.abs(np.asarray(got, dtype = np.int16) - np.asarray(want, dtype = np.int16))
    # Float input can be one uint8 step off before resampling; allow 2 after.
    assert diff.max() <= (0 if kind != "numpy_float01" else 2)


def test_grayscale_array_resizes():
    got = _resizer(40)._resize_images_inplace([ARRAY[..., 0].copy()])[0]
    assert isinstance(got, Image.Image) and got.mode == "L" and got.size == (40, 30)


@pytest.mark.parametrize("shape", [(6, 8, 3), (6, 8, 1), (3, 6, 8), (1, 6, 8), (6, 8), (3, 5, 3), (1, 3, 3), (3, 4, 1)])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_uint8_fast_path_matches_transformers(shape, as_tensor):
    from transformers.image_transforms import to_pil_image
    array = np.random.RandomState(1).randint(0, 256, shape, dtype = np.uint8)
    want = to_pil_image(array[..., None] if array.ndim == 2 else array)
    got = _array_to_pil(torch.from_numpy(array) if as_tensor else array)
    assert (got.mode, got.size, got.tobytes()) == (want.mode, want.size, want.tobytes())


@pytest.mark.parametrize("chw", [False, True])
def test_rgba_array_resizes(chw):
    rgba = np.random.RandomState(2).randint(0, 256, (H, W, 4), dtype = np.uint8)
    want = _resizer(40)._resize_images_inplace([Image.fromarray(rgba)])[0]
    got = _resizer(40)._resize_images_inplace([rgba.transpose(2, 0, 1) if chw else rgba])[0]
    assert got.mode == "RGBA" and got.tobytes() == want.tobytes()


def test_resize_max_passes_arrays_through():
    array, tensor = _as("numpy_hwc"), _as("torch_chw")
    got = _resizer(None)._resize_images_inplace([array, tensor])
    assert got[0] is array and got[1] is tensor


class _Tokenizer:
    pad_token_id = 0
    padding_side = "right"

    def convert_tokens_to_ids(self, tokens):
        return 0


class _Processor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.image_processor = object()
        self.calls = []

    def apply_chat_template(self, messages, tokenize = False, add_generation_prompt = False, **kwargs):
        return " ".join(part.get("text", "<image>") for m in messages for part in m["content"])

    def __call__(self, text, images = None, padding = True, padding_side = "right", return_tensors = "pt", **kwargs):
        if images is not None:
            self.calls.append(images)
        rows = [[1] * len(t.split()) for t in text]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([r + [0] * (width - len(r)) for r in rows]),
            "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]),
        }


def _collator():
    collator = UnslothVisionDataCollator.__new__(UnslothVisionDataCollator)
    collator.processor = _Processor()
    collator.formatting_func = None
    collator.max_seq_length = None
    collator.truncation = False
    collator.ignore_index = -100
    collator.completion_only_loss = True
    collator.pad_to_multiple_of = None
    collator.padding_token_ids = torch.tensor([0])
    collator.train_on_responses_only = None
    collator.assistant_single_content = False
    collator.image_size = 40
    collator.size_func = _ImageSide(0)
    collator.snap_to_patch_size = False
    collator.patch_size = 14
    return collator


USER = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]}
ASSISTANT = {"role": "assistant", "content": [{"type": "text", "text": "Noise."}]}


def _row(layout, images):
    if layout == "messages":
        return {"messages": [dict(USER), dict(ASSISTANT)], "images": images}
    return {"prompt": [dict(USER)], "completion": [dict(ASSISTANT)], "images": images}


@pytest.mark.parametrize("layout", ["messages", "prompt_completion"])
@pytest.mark.parametrize("column", ["numpy_list", "torch_list", "torch_stacked"])
def test_array_images_column_reaches_processor_resized(layout, column):
    if column == "numpy_list":
        images = [_as("numpy_hwc")]
    elif column == "torch_list":
        images = [_as("torch_chw")]
    else:  # datasets' with_format("torch") stacks the column into (N, C, H, W)
        images = _as("torch_chw").unsqueeze(0)
    collator = _collator()
    collator([_row(layout, images)])
    assert len(collator.processor.calls) == 1
    (row_images,) = collator.processor.calls[0]
    assert len(row_images) == 1
    assert isinstance(row_images[0], Image.Image) and row_images[0].size == (40, 30)
