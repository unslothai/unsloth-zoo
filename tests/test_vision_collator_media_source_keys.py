# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Image and video parts may keep their file under `url`, `path` or `base64`, as transformers' chat format does."""

import base64
import copy
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from unsloth_zoo import vision_utils
from unsloth_zoo.vision_utils import UnslothVisionDataCollator, process_vision_info

URL = "https://example.com/red.png"


def _png():
    file = io.BytesIO()
    Image.new("RGB", (56, 56), (200, 10, 20)).save(file, "PNG")
    return file.getvalue()


@pytest.fixture
def sources(tmp_path, monkeypatch):
    path = tmp_path / "red.png"
    path.write_bytes(_png())
    fetched = []
    monkeypatch.setattr(
        vision_utils, "fetch_remote_media_bytes", lambda url: fetched.append(url) or io.BytesIO(_png()),
    )
    return SimpleNamespace(fetched = fetched, parts = {
        "url": {"type": "image", "url": URL},
        "file url": {"type": "image", "url": path.as_uri()},
        "path": {"type": "image", "path": str(path)},
        "base64": {"type": "image", "base64": base64.b64encode(_png()).decode()},
    })


@pytest.fixture
def clips(monkeypatch):
    seen = []

    def fetch_video(ele, **kwargs):
        seen.append(ele["video"])
        return [Image.new("RGB", (56, 56))] * 2, 2.0

    monkeypatch.setattr(vision_utils, "fetch_video", fetch_video)
    return seen


def _collator():
    processor = SimpleNamespace(
        image_processor = lambda images, return_tensors: {"pixel_values": [np.asarray(images[0])]},
        convert_tokens_to_ids = lambda tokens: [0] * len(tokens),
        tokenizer = SimpleNamespace(convert_tokens_to_ids = lambda tokens: [0] * len(tokens)),
        apply_chat_template = lambda *args, **kwargs: "hello",
    )
    model = SimpleNamespace(
        config = SimpleNamespace(
            torch_dtype = "float32", model_type = "qwen3_vl",
            vision_config = SimpleNamespace(patch_size = 16, image_size = 512),
        ),
        get_input_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1)),
    )
    return UnslothVisionDataCollator(model, processor)


def _user(*parts):
    return [{"role": "user", "content": [*parts, {"type": "text", "text": "What is this?"}]}]


@pytest.mark.parametrize("key", ["url", "file url", "path", "base64"])
def test_both_row_formats_load_the_image(sources, key):
    messages = _user(sources.parts[key])
    before = copy.deepcopy(messages)
    collator = _collator()
    from_messages = collator._extract_images_videos_for_example({}, messages)[0]
    from_prompt = collator._extract_images_for_pc({}, messages, [])[0]
    for images in (from_messages, from_prompt):
        assert len(images) == 1
        assert np.asarray(images[0]).shape == (56, 56, 3)
        assert (np.asarray(images[0]) == (200, 10, 20)).all()
    assert messages == before  # the row belongs to the dataset
    assert sources.fetched == ([URL] * 2 if key == "url" else [])


def test_images_keep_their_order_and_size_hints(sources):
    blue = Image.new("RGB", (56, 56), (0, 0, 255))
    hinted = {**sources.parts["path"], "resized_height": 112, "resized_width": 112}
    images, _ = process_vision_info(_user({"type": "image", "image": blue}, hinted), keep_image_size = True)
    assert images[0] is blue
    assert images[1].size == (112, 112)


def test_a_named_image_wins_and_empty_keys_are_skipped(sources):
    blue = Image.new("RGB", (56, 56), (0, 0, 255))
    path = sources.parts["path"]["path"]
    images, _ = process_vision_info(_user(
        {"type": "image", "image": blue, "url": URL},
        {"type": "image", "image": None, "url": None, "path": path},
    ), keep_image_size = True)
    assert images[0] is blue
    assert np.asarray(images[1])[0, 0].tolist() == [200, 10, 20]
    assert sources.fetched == []


def test_private_addresses_stay_blocked(monkeypatch):
    monkeypatch.delenv("UNSLOTH_ALLOW_PRIVATE_URL_FETCH", raising = False)
    for key in ("url", "path"):
        with pytest.raises(ValueError, match = "(?i)private|blocked|refus"):
            process_vision_info(_user({"type": "image", key: "http://169.254.169.254/latest/meta-data/"}))


@pytest.mark.parametrize("key", ["url", "path"])
def test_both_row_formats_load_the_video(clips, key):
    messages, collator = _user({"type": "video", key: "clip.mp4"}), _collator()
    assert len(collator._extract_images_videos_for_example({}, messages)[1]) == 1
    assert len(collator._extract_images_for_pc({}, messages, [])[1]) == 1
    assert clips == ["clip.mp4"] * 2


@pytest.mark.parametrize("key", ["url", "path"])
def test_a_video_beside_an_images_column_is_loaded(clips, key):
    row = {"images": [Image.new("RGB", (56, 56))]}
    messages, collator = _user({"type": "image"}, {"type": "video", key: "clip.mp4"}), _collator()
    assert len(collator._extract_images_videos_for_example(row, messages)[1]) == 1
    assert len(collator._extract_images_for_pc(row, messages, [])[1]) == 1
    assert clips == ["clip.mp4"] * 2
