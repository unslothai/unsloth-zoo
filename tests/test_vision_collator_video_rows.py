# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import re

import pytest

transformers = pytest.importorskip("transformers")
from PIL import Image

import unsloth_zoo.vision_utils as vu

QWEN3_VL = "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration"
QWEN2_5_VL = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"


def _collator(name):
    try:
        processor = transformers.AutoProcessor.from_pretrained(name)
        config = transformers.AutoConfig.from_pretrained(name)
    except (OSError, ValueError, KeyError) as e:
        pytest.skip(f"{name} is not available here: {e}")
    model = transformers.AutoModelForImageTextToText.from_config(config)
    return vu.UnslothVisionDataCollator(model, processor)


def _video(n, **sampling):
    frames = [Image.new("RGB", (64, 64), (i * 7 % 255, 0, 0)) for i in range(n)]
    return {"type": "video", "video": frames, **sampling}


def _row(*parts, **columns):
    return {"messages": [
        {"role": "user", "content": [*parts, {"type": "text", "text": "What happens?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "It gets redder."}]},
    ], **columns}


def _pc_row(*parts, **columns):
    user, assistant = _row(*parts)["messages"]
    return {"prompt": [user], "completion": [assistant], **columns}


def _grid(batch):
    return [int(row[0]) for row in batch["video_grid_thw"]]


@pytest.mark.parametrize("name", [QWEN3_VL, QWEN2_5_VL])
@pytest.mark.parametrize("make", [_row, _pc_row])
def test_every_frame_of_a_four_fps_clip_is_trained_on(name, make):
    batch = _collator(name)([make(_video(16, fps = 4.0))])
    assert _grid(batch) == [8]


def test_frame_times_follow_the_asked_rate():
    collator = _collator(QWEN3_VL)
    batch = collator([_row(_video(16, fps = 4.0))])
    text = collator.processor.tokenizer.decode(batch["input_ids"][0])
    times = [float(t) for t in re.findall(r"<([\d.]+) seconds>", text)]
    assert len(times) == 8
    assert all(abs(t - (0.125 + 0.5 * i)) < 0.06 for i, t in enumerate(times))


def test_clips_of_different_rates_in_one_batch_all_keep_their_frames():
    batch = _collator(QWEN3_VL)([_row(_video(16, fps = 4.0)), _row(_video(8)), _row(_video(6, fps = 1.0))])
    assert _grid(batch) == [8, 4, 3]


def test_files_of_different_lengths_in_one_batch():
    clips = []
    for total in (41, 60):
        n = vu.smart_nframes({}, total_frames = total, video_fps = 10)
        clips.append(_video(n, fps = n / total * 10))
    assert _grid(_collator(QWEN3_VL)([_row(clip) for clip in clips])) == [4, 6]


def test_the_processor_still_samples_a_clip_at_its_own_rate(monkeypatch):
    seen = {}
    collator = _collator(QWEN3_VL)
    call = vu.UnslothVisionDataCollator._call_processor
    monkeypatch.setattr(
        vu.UnslothVisionDataCollator, "_call_processor",
        lambda self, kwargs, *a: (seen.update(kwargs), call(self, kwargs, *a))[1],
    )
    assert _grid(collator([_row(_video(8))])) == [4]
    assert "do_sample_frames" not in seen


@pytest.mark.parametrize("make", [_row, _pc_row])
@pytest.mark.parametrize("name", [QWEN3_VL, QWEN2_5_VL])
def test_a_video_is_read_next_to_an_images_column(name, make):
    image = Image.new("RGB", (64, 64), (0, 200, 0))
    collator = _collator(name)
    batch = collator([make({"type": "image"}, _video(8), images = [image])])
    embedded = collator([make({"type": "image", "image": image}, _video(8))])
    assert _grid(batch) == [4]
    assert batch["image_grid_thw"].tolist() == embedded["image_grid_thw"].tolist()
    assert batch["input_ids"].tolist() == embedded["input_ids"].tolist()
    assert (batch["pixel_values_videos"] == embedded["pixel_values_videos"]).all()


def test_an_empty_images_column_does_not_hide_the_video():
    # Mixed image and video datasets store [] for rows without an image.
    batch = _collator(QWEN3_VL)([_row(_video(8), images = [])])
    assert _grid(batch) == [4]


def test_a_row_without_a_video_is_unchanged_next_to_an_images_column():
    image = Image.new("RGB", (64, 64), (0, 200, 0))
    row = _row({"type": "image"}, images = [image])
    row["messages"].insert(0, {"role": "system", "content": "Answer in one line."})
    batch = _collator(QWEN3_VL)([row])
    assert len(batch["image_grid_thw"]) == 1
    assert "pixel_values_videos" not in batch
