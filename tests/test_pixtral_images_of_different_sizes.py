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

"""Ministral 3 and Devstral Small 2 ship `"do_pad": null`. From transformers 5.18 on, that left images of different sizes
in one batch as a list, and training stopped with "'list' object has no attribute 'to'"."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from unsloth_zoo.vision_utils import UnslothVisionDataCollator, patch_medias_processor

transformers = pytest.importorskip("transformers")
CLASSES = [getattr(transformers, n) for n in ("PixtralImageProcessor", "PixtralImageProcessorFast") if hasattr(transformers, n)]
SHIPPED = dict(patch_size = 14, size = {"longest_edge": 1540}, do_pad = None)


class _Processor:
    """An image processor with just enough text around it for the collator."""

    def __init__(self, image_processor):
        self.image_processor = image_processor
        self.tokenizer = SimpleNamespace(convert_tokens_to_ids = lambda tokens: [0] * len(tokens))

    def convert_tokens_to_ids(self, tokens):
        return [0] * len(tokens)

    def apply_chat_template(self, *args, **kwargs):
        return "hello"

    def __call__(self, text, images = None, return_tensors = None, **kwargs):
        ids = torch.ones(len(text), 4, dtype = torch.long)
        flat = [image for row in images or [] for image in row]
        return {"input_ids": ids, "attention_mask": ids, **self.image_processor(images = flat, return_tensors = return_tensors)}


def _image(width, height, seed):
    return Image.fromarray(np.random.RandomState(seed).randint(0, 256, (height, width, 3), dtype = np.uint8))


def _model():
    return SimpleNamespace(
        config = SimpleNamespace(torch_dtype = "float32", model_type = "mistral3", vision_config = SimpleNamespace(patch_size = 14, image_size = 1540)),
        get_input_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1)),
    )


def _tower():
    config = transformers.PixtralVisionConfig(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2, image_size = 1540, patch_size = 14,
    )
    torch.manual_seed(0)
    return transformers.PixtralVisionModel._from_config(config, attn_implementation = "eager").eval()


def _features(tower, pixel_values, image_sizes):
    with torch.no_grad():
        return tower(pixel_values, image_sizes = image_sizes).last_hidden_state.reshape(-1, 32)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("rows", [[[(112, 56)], [(84, 140)]], [[(112, 56), (84, 140)]], [[(84, 84)], [(84, 84)]]])
def test_collated_images_of_different_sizes_reach_the_vision_tower(cls, rows):
    processor = _Processor(cls(**SHIPPED))
    collator = UnslothVisionDataCollator(_model(), processor)
    images = [[_image(w, h, 10 * i + j) for j, (w, h) in enumerate(row)] for i, row in enumerate(rows)]
    batch = collator([
        {"messages": [{"role": "user", "content": [{"type": "image", "image": image} for image in row]}]} for row in images
    ])
    assert torch.is_tensor(batch["pixel_values"])
    tower = _tower()
    together = _features(tower, batch["pixel_values"], batch["image_sizes"])
    alone = []
    for image in [image for row in images for image in row]:
        one = cls(**{**SHIPPED, "do_pad": True})(images = [image], return_tensors = "pt")
        alone.append(_features(tower, one["pixel_values"], one["image_sizes"]))
    torch.testing.assert_close(together, torch.cat(alone), atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize("cls", CLASSES)
def test_loader_restores_the_padding(cls):
    # GRPO, DPO and batched inference call the processor without our collator.
    processor = _Processor(cls(**SHIPPED))
    patch_medias_processor(processor)
    out = processor.image_processor(images = [_image(112, 56, 0), _image(84, 140, 1)], return_tensors = "pt")
    assert tuple(out["pixel_values"].shape) == (2, 3, 140, 112)


@pytest.mark.parametrize("cls", CLASSES)
def test_an_explicit_choice_is_kept(cls):
    if "do_pad" not in inspect.getsource(inspect.getmodule(cls)):
        pytest.skip("this transformers always pads")
    image_processor = cls(**{**SHIPPED, "do_pad": False})
    patch_medias_processor(_Processor(image_processor))
    assert image_processor.do_pad is False


def test_processors_that_do_not_pad_by_default_are_left_alone():
    class NoPadding:  # Qwen-VL and InternVL also ship null, and their batches need no padding
        do_pad = None

    processor = _Processor(NoPadding())
    patch_medias_processor(processor)
    assert processor.image_processor.do_pad is None
