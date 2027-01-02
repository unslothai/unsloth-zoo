# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import base64
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import transformers
from PIL import Image, ImageDraw

from unsloth_zoo import image_alpha, vision_utils
from unsloth_zoo.vision_utils import UnslothVisionDataCollator, process_vision_info

PROCESSORS = {
    "qwen3_vl": ("Qwen2VLImageProcessor", {}),
    "gemma4": ("Gemma4ImageProcessor", {}),
    "gemma3": ("Gemma3ImageProcessor", {}),
    "mllama": ("MllamaImageProcessor", dict(size = {"height": 560, "width": 560}, max_image_tiles = 4)),
    "muse_glimmer": ("MuseGlimmerImageProcessor", {}),
    "pixtral": ("PixtralImageProcessor", dict(patch_size = 16)),
    "inkling2": ("Inkling2ImageProcessor", {}),
    "llama4": ("Llama4ImageProcessor", {}),
    "phi4_multimodal": ("Phi4MultimodalImageProcessor", {}),
    "video_llava": ("VideoLlavaImageProcessor", {}),
    "pix2struct": ("Pix2StructImageProcessor", {}),
}


def _icon(size = 224):
    """Black ellipse on transparent black: without its alpha it vanishes into the black background."""
    icon = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(icon)
    draw.ellipse((size // 5, size // 5, size * 4 // 5, size * 4 // 5), fill = (0, 0, 0, 255))
    draw.rectangle((0, 0, size // 4, size // 4), fill = (200, 30, 30, 120))
    return icon


def _keyed(mode, background, ink):
    image = Image.new(mode, (224, 224), background)
    ImageDraw.Draw(image).ellipse((40, 40, 180, 180), fill = ink)
    return image


def _palette():
    image = _keyed("P", 0, 1)
    image.putpalette([0] * 768)
    return image


def _png(image, **options):
    file = io.BytesIO()
    image.save(file, "PNG", **options)
    return file.getvalue()


PICTURES = {
    "RGBA": lambda: _png(_icon()),
    "gray and alpha": lambda: _png(_icon().convert("LA")),
    "palette with alphas": lambda: _png(_icon().quantize(16)),
    "palette with a clear color": lambda: _png(_palette(), transparency = 0),
    "gray with a clear level": lambda: _png(_keyed("L", 7, 99), transparency = 7),
    "RGB with a clear color": lambda: _png(_keyed("RGB", (1, 2, 3), (9, 9, 9)), transparency = (1, 2, 3)),
}


def _open(png):
    return Image.open(io.BytesIO(png))


def _image_processor(family):
    name, options = PROCESSORS[family]
    cls = getattr(transformers, name, None) or getattr(transformers, name + "Fast", None)
    if cls is None: pytest.skip(reason = f"this transformers has no {name}")
    try:
        return cls(**options)
    except ImportError as error:
        pytest.skip(reason = f"{name} needs a package that is not installed: {error}")


def _collator(image_processor, model_type = "qwen3_vl", **kwargs):
    processor = SimpleNamespace(
        image_processor = image_processor, convert_tokens_to_ids = lambda tokens: [0] * len(tokens),
        tokenizer = SimpleNamespace(convert_tokens_to_ids = lambda tokens: [0] * len(tokens)),
        apply_chat_template = lambda *args, **kwargs: "hello",
    )
    vision = SimpleNamespace(patch_size = 16, image_size = 512)
    model = SimpleNamespace(
        config = SimpleNamespace(torch_dtype = "float32", model_type = model_type, vision_config = vision),
        get_input_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1)),
    )
    return UnslothVisionDataCollator(model, processor, **kwargs)


def _through(collator, *, message = None, column = None):
    row = {} if column is None else {"images": [column]}
    part = {"type": "image"} if message is None else {"type": "image", "image": message}
    messages = [{"role": "user", "content": [part]}]
    images = collator._resize_images_inplace(collator._extract_images_videos_for_example(row, messages)[0])
    paired = collator._resize_images_inplace(collator._extract_images_for_pc(row, messages, [])[0])
    assert np.array_equal(np.asarray(images[0]), np.asarray(paired[0]))
    return images[0]


def _values(image_processor, image):
    output = image_processor(images = [image], return_tensors = "pt")
    return [torch.as_tensor(output[key]).float().numpy() for key in sorted(output)]


def _same(a, b):
    return len(a) == len(b) and all(map(np.array_equal, a, b))


@pytest.mark.parametrize("picture", PICTURES)
@pytest.mark.parametrize("family", PROCESSORS)
def test_the_model_sees_what_the_stock_processor_shows(family, picture, tmp_path, monkeypatch):
    image_processor, png = _image_processor(family), PICTURES[picture]()
    want = _values(image_processor, _open(png))
    path = tmp_path / "icon.png"
    path.write_bytes(png)
    monkeypatch.setattr(vision_utils, "fetch_remote_media_bytes", lambda url: io.BytesIO(png))
    collator = _collator(image_processor, family)
    sources = {
        "picture": lambda: _open(png), "path": lambda: str(path), "bytes": lambda: png,
        "row of datasets": lambda: {"bytes": png, "path": None}, "URL": lambda: "https://example.com/icon.png",
        "data URI": lambda: "data:image/png;base64," + base64.b64encode(png).decode(),
    }
    wrong = [
        (way, name) for name, source in sources.items() for way in ("message", "column")
        if not _same(_values(image_processor, _through(collator, **{way: source()})), want)
    ]
    assert not wrong


def _palette_alone(size = (2, 1)):
    """As Pillow 13.1 opens a palette PNG with an alpha per color."""
    picture = Image.new("P", size)
    picture.paste(1, (size[0] // 2, 0, *size))
    picture.putpalette([0, 0, 0, 0, 9, 9, 9, 255], "RGBA")
    return picture


@pytest.mark.parametrize("family", PROCESSORS)
def test_a_processor_called_directly_sees_alphas_kept_only_in_the_palette(family):
    image_processor, picture = _image_processor(family), _palette_alone((224, 224))
    assert _same(_values(image_processor, picture), _values(image_processor, picture.convert("RGBA")))


def test_vllm_sees_alphas_kept_only_in_the_palette(monkeypatch):
    vllm_image = ModuleType("vllm.multimodal.image")
    vllm_image._has_transparency = lambda image: image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
    multimodal = ModuleType("vllm.multimodal")
    multimodal.image = vllm_image
    for module in (ModuleType("vllm"), multimodal, vllm_image): monkeypatch.setitem(sys.modules, module.__name__, module)
    image_alpha.patch_vllm_palette_alpha()
    patched = vllm_image._has_transparency
    image_alpha.patch_vllm_palette_alpha()
    assert vllm_image._has_transparency is patched
    assert patched(_palette_alone()) and patched(_icon()) and not patched(Image.new("P", (2, 1)))
    del vllm_image._has_transparency
    image_alpha.patch_vllm_palette_alpha()  # an older vLLM


def test_alphas_kept_only_in_the_palette_are_seen():
    picture = _palette_alone()
    assert image_alpha.has_transparency(picture)
    assert np.asarray(image_alpha._on_white(picture)).tolist() == [[[255] * 3, [9] * 3]]
    opaque = Image.new("P", (2, 1))
    opaque.putpalette([0, 0, 0, 9, 9, 9])
    assert not image_alpha.has_transparency(opaque)


@pytest.mark.parametrize("family", PROCESSORS)
@pytest.mark.parametrize("picture", ["RGBA", "palette with a clear color"])
def test_a_large_picture_is_flattened_before_it_is_resized(family, picture):
    image_processor = _image_processor(family)
    large = _icon(2048) if picture == "RGBA" else _palette().resize((2048, 2048))
    if picture != "RGBA": large.info["transparency"] = 0
    flat = image_alpha.picture_to_rgb(large, image_processor)
    collator = _collator(image_processor, family)
    want = np.asarray(_through(collator, message = flat))
    assert np.array_equal(np.asarray(_through(collator, message = large)), want)
    assert np.array_equal(np.asarray(_through(collator, column = large)), want)


def test_an_rgba_array_follows_the_processor():
    image_processor, icon = _image_processor("qwen3_vl"), _icon()
    assert _same(_values(image_processor, _through(_collator(image_processor), column = np.asarray(icon))), _values(image_processor, icon))


def test_plain_rgb_pictures_are_the_same_object(monkeypatch):
    photo = Image.new("RGB", (224, 224), (10, 20, 30))
    monkeypatch.setattr(image_alpha, "_probe", lambda *args: pytest.fail("a plain picture must not cost a probe"))
    collator = _collator(_image_processor("qwen3_vl"))
    assert _through(collator, message = photo) is photo
    assert _through(collator, column = photo) is photo
    assert process_vision_info([{"content": [{"type": "image", "image": photo}]}], keep_image_size = True)[0][0] is photo


def test_without_a_processor_the_installed_transformers_decides():
    from transformers.image_transforms import convert_to_rgb
    icon = _icon()
    (image,), _ = process_vision_info([{"content": [{"type": "image", "image": icon}]}], keep_image_size = True)
    assert np.array_equal(np.asarray(image), np.asarray(convert_to_rgb(icon)))
    (image,), _ = process_vision_info([{"content": [{"type": "image", "image": icon}]}], keep_image_size = True, image_processor = False)
    assert np.array_equal(np.asarray(image), np.asarray(icon.convert("RGB")))


def test_the_processor_is_asked_once_per_object(monkeypatch):
    asked, probe = [], image_alpha._probe
    monkeypatch.setattr(image_alpha, "_probe", lambda *args: asked.append(args[0]) or probe(*args))
    first, second = _image_processor("qwen3_vl"), _image_processor("qwen3_vl")
    for image_processor in (first, first, second, first):
        image_alpha.picture_to_rgb(_icon(), image_processor)
    assert asked == [first, second]


def test_a_processor_that_only_takes_rgb_gets_rgb():
    def image_processor(images, return_tensors):
        assert images[0].mode == "RGB"
        return {"pixel_values": [np.asarray(images[0])]}
    image = _through(_collator(image_processor), column = _icon())
    assert image.mode == "RGB" and np.array_equal(np.asarray(image), np.asarray(_icon().convert("RGB")))


def test_a_processor_that_keeps_four_channels_gets_rgb():
    def image_processor(images, return_tensors):
        return {"images": [[torch.from_numpy(np.array(images[0])).permute(2, 0, 1)]]}
    assert image_alpha.picture_to_rgb(_icon(), image_processor).mode == "RGB"


def test_threads_share_a_processor():
    image_processor, icon = _image_processor("qwen3_vl"), _icon()
    want = np.asarray(image_alpha.picture_to_rgb(icon, _image_processor("qwen3_vl")))
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: np.asarray(image_alpha.picture_to_rgb(icon, image_processor)), range(32)))
    assert all(np.array_equal(x, want) for x in got)


def test_frames_of_a_video_follow_the_same_rule():
    image_processor, icon = _image_processor("qwen3_vl"), _icon()
    want = np.asarray(image_alpha.picture_to_rgb(icon, image_processor))
    frames = vision_utils.fetch_video({"video": [icon, icon.convert("RGB")] * 2}, clip_frames = 4, image_processor = image_processor)
    assert {frame.mode for frame in frames} == {"RGB"} and np.array_equal(np.asarray(frames[0]), want)


def test_white_behind_every_color_and_alpha_as_transformers_does():
    colors, alphas = np.meshgrid(np.arange(256, dtype = np.uint8), np.arange(256, dtype = np.uint8))
    image = Image.fromarray(np.stack([colors, colors, colors, alphas], axis = -1))
    want = Image.alpha_composite(Image.new("RGBA", image.size, (255,) * 4), image).convert("RGB")
    assert np.array_equal(np.asarray(image_alpha._on_white(image)), np.asarray(want))
