# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from unsloth_zoo.vision_utils import UnslothVisionDataCollator, _processor_image_size, fetch_image

IMAGE_PROCESSORS = {
    "gemma4": ("gemma4.image_processing_gemma4", "Gemma4ImageProcessor", {}),
    "gemma3": ("siglip", "SiglipImageProcessor", dict(size = {"height": 896, "width": 896}, resample = 2)),
    "gemma3n": ("siglip", "SiglipImageProcessor", dict(size = {"height": 768, "width": 768}, resample = 2)),
    "paligemma": ("siglip", "SiglipImageProcessor", dict(size = {"height": 448, "width": 448}, resample = 3)),
    "idefics3": ("idefics3", "Idefics3ImageProcessorPil", dict(size = {"longest_edge": 2048}, max_image_size = {"longest_edge": 512})),
    "smolvlm": ("smolvlm", "SmolVLMImageProcessorPil", dict(size = {"longest_edge": 1536}, max_image_size = {"longest_edge": 384})),
    "mllama": ("mllama", "MllamaImageProcessor", dict(size = {"height": 560, "width": 560}, max_image_tiles = 4)),
    "llava": ("clip", "CLIPImageProcessor", dict(size = {"shortest_edge": 336}, crop_size = {"height": 336, "width": 336})),
    "vipllava": ("clip", "CLIPImageProcessor", dict(size = {"shortest_edge": 336}, crop_size = {"height": 336, "width": 336})),
    "qwen2_5_vl": ("qwen2_vl", "Qwen2VLImageProcessor", {}),
    "qwen3_vl": ("qwen2_vl", "Qwen2VLImageProcessor", dict(patch_size = 16, size = {"shortest_edge": 65536, "longest_edge": 16777216})),
}
PATCH = {
    "gemma4": 16, "gemma3": 14, "gemma3n": 16, "paligemma": 14, "idefics3": 16, "smolvlm": 14, "mllama": 14,
    "llava": 14, "vipllava": 14,
    "qwen2_5_vl": 14, "qwen3_vl": 16,
}
SIDE = {"gemma3": 896, "paligemma": 448, "idefics3": 512, "smolvlm": 384, "mllama": 560, "llava": 336, "vipllava": 336}


class _Processor:
    def __init__(self, image_processor):
        self.image_processor = image_processor
        self.tokenizer = SimpleNamespace(convert_tokens_to_ids = lambda tokens: [0] * len(tokens))

    def convert_tokens_to_ids(self, tokens):
        return [0] * len(tokens)

    def apply_chat_template(self, *args, **kwargs):
        return "hello"


def _collator(family, **kwargs):
    module, name, options = IMAGE_PROCESSORS[family]
    try:
        module = importlib.import_module(f"transformers.models.{module}")
        cls = getattr(module, name if hasattr(module, name) else name.removesuffix("Pil"))  # transformers 4 has no suffix
    except (ImportError, AttributeError):
        pytest.skip(f"this transformers has no {name}")
    vision = SimpleNamespace(patch_size = PATCH[family], **({"image_size": SIDE[family]} if family in SIDE else {}))
    model = SimpleNamespace(
        config = SimpleNamespace(torch_dtype = "float32", model_type = family, vision_config = vision),
        get_input_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1)),
    )
    return UnslothVisionDataCollator(model, _Processor(cls(**options)), **kwargs)


def _image(width, height):
    pixels = np.random.RandomState(0).randint(0, 256, (height // 4 + 1, width // 4 + 1, 3), dtype = np.uint8)
    return Image.fromarray(np.kron(pixels, np.ones((4, 4, 1), dtype = np.uint8))[:height, :width])


def _seen(collator, image, **extra):
    messages = [{"role": "user", "content": [{"type": "image", "image": image, **extra}]}]
    row = collator._resize_images_inplace(collator._extract_images_videos_for_example({}, messages)[0])
    pc = collator._resize_images_inplace(collator._extract_images_for_pc({}, messages, [])[0])
    assert row[0].size == pc[0].size and row[0].tobytes() == pc[0].tobytes()
    return row[0]


def _pixels(collator, image):
    out = collator.processor.image_processor(images = [image], return_tensors = "pt")
    return out["pixel_values"].float(), {k: v for k, v in out.items() if k != "pixel_values"}


@pytest.mark.parametrize("family", list(IMAGE_PROCESSORS))
@pytest.mark.parametrize("size", [(240, 40), (320, 50), (100, 300), (500, 40)])
def test_small_images_reach_the_processor_unchanged(family, size):
    collator, image = _collator(family), _image(*size)
    seen = _seen(collator, image)
    assert seen.size == size and seen.tobytes() == image.tobytes()


@pytest.mark.parametrize("family", ["gemma4", "gemma3", "gemma3n", "paligemma", "idefics3", "smolvlm", "mllama", "llava", "vipllava"])
@pytest.mark.parametrize("size", [(640, 480), (800, 100), (1600, 900), (900, 1600), (4000, 3000), (3000, 4000), (1600, 801), (1482, 894), (3000, 1800), (4000, 300), (150, 6000)])
def test_fixed_budget_models_train_on_the_pixels_inference_sees(family, size):
    collator, image = _collator(family), _image(*size)
    seen = _seen(collator, image)
    want, want_layout = _pixels(collator, image)
    got, got_layout = _pixels(collator, seen)
    assert got.shape == want.shape
    assert all(torch.equal(torch.as_tensor(got_layout[k]), torch.as_tensor(want_layout[k])) for k in want_layout)
    # Idefics3 and SmolVLM resize with PIL, as the collator does, so nothing may differ.
    limit = 1e-6 if family in ("idefics3", "smolvlm") else 0.05
    assert float((got - want).norm() / (want - want.mean()).norm()) < limit
    assert seen.size[0] * seen.size[1] <= 5 * 896 * 896


def test_the_tile_count_of_the_processor_counts():
    collator, image = _collator("mllama"), _image(4000, 3000)
    collator.processor.image_processor.max_image_tiles = 2
    assert _seen(collator, image).size == _processor_image_size(collator.processor.image_processor, *image.size) == (746, 560)


@pytest.mark.parametrize("module, name, options", [
    ("llava", "LlavaImageProcessor", dict(do_pad = True, size = {"shortest_edge": 336})),
    ("llava", "LlavaImageProcessor", dict(do_pad = True, size = {"height": 336, "width": 336})),
    ("pixtral", "PixtralImageProcessor", dict(size = {"longest_edge": 336})),
    ("pixtral", "PixtralImageProcessor", dict(size = {"height": 336, "width": 336})),
    ("clip", "CLIPImageProcessor", dict(do_center_crop = False, size = {"shortest_edge": 336})),
])
def test_a_llava_whose_processor_keeps_the_aspect_ratio_keeps_its_limit(module, name, options, monkeypatch):
    monkeypatch.setitem(IMAGE_PROCESSORS, "llava", (module, name, options))
    assert _seen(_collator("llava"), _image(1600, 900)).size == (336, 189)


@pytest.mark.parametrize("name, options", [
    ("clip.CLIPImageProcessor", dict(size = {"shortest_edge": 384}, crop_size = {"height": 336, "width": 336})),
    ("clip.CLIPImageProcessor", dict(size = {"shortest_edge": 224}, crop_size = {"height": 336, "width": 336})),
    ("siglip.SiglipImageProcessor", dict(size = {"height": 384, "width": 384})),
])
def test_a_llava_with_another_vision_tower_uses_the_size_of_its_processor(name, options, monkeypatch):
    monkeypatch.setitem(IMAGE_PROCESSORS, "llava", (*name.split("."), options))
    test_fixed_budget_models_train_on_the_pixels_inference_sees("llava", (1600, 900))


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen3_vl"])
def test_the_512_limit_still_saves_tokens_where_tokens_follow_the_size(family):
    seen = _seen(_collator(family), _image(1600, 900))
    assert seen.size == (512, 288)


def test_an_explicit_size_wins():
    assert _seen(_collator("llava", resize = 512), _image(1600, 900)).size == (512, 288)
    assert _seen(_collator("llava", resize = (224, 224)), _image(1600, 900)).size == (224, 224)
    assert _seen(_collator("llava", resize = "max"), _image(1600, 900)).size == (1600, 900)
    assert _seen(_collator("gemma4", resize = 512), _image(1600, 900)).size == (512, 288)
    assert _seen(_collator("gemma4", resize = (224, 224)), _image(1600, 900)).size == (224, 224)
    assert _seen(_collator("gemma4"), _image(640, 480), resized_height = 100, resized_width = 200).size == (200, 100)
    limited = _seen(_collator("gemma4"), _image(640, 480), max_pixels = 10000)
    assert limited.size[0] * limited.size[1] <= 10000


@pytest.mark.parametrize("size", [(1, 1), (1, 40), (40, 3)])
def test_tiny_images_do_not_look_like_channels(size):
    collator, image = _collator("gemma3"), _image(*size)
    seen = _seen(collator, image)
    assert seen.size == (size[0] * 4, size[1] * 4)
    assert _pixels(collator, seen)[0].shape == (1, 3, 896, 896)


def test_palette_images_shrink_smoothly():
    collator, image = _collator("gemma4"), _image(1600, 900).convert("P")
    seen = collator._resize_images_inplace([image.copy()])[0]
    want, got = _pixels(collator, image)[0], _pixels(collator, seen)[0]
    assert float((got - want).norm() / (want - want.mean()).norm()) < 0.05


def test_a_larger_token_budget_gets_the_whole_picture():
    collator, image = _collator("gemma4"), _image(1600, 900)
    collator.processor.image_processor.max_soft_tokens = 1120
    assert _seen(collator, image).size == image.size


def test_fetch_image_alone_still_rounds():
    assert fetch_image({"image": _image(240, 40)}, size_factor = 32).size == (256, 32)


def test_collator_still_pickles():
    collator = pickle.loads(pickle.dumps(_collator_for_pickle()))
    assert collator._resize_images_inplace([_image(1600, 900)])[0].size != (512, 288)


class _PickleProcessor(_Processor):
    def __init__(self, image_processor):
        self.image_processor = image_processor
        self.tokenizer = None

    def __call__(self, *args, **kwargs):
        raise NotImplementedError


def _collator_for_pickle():
    collator = _collator("gemma4")
    collator.processor = _PickleProcessor(collator.processor.image_processor)
    return collator
