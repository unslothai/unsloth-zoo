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


"""Video collator passes video_metadata so transformers 5 reads the decoded rate, not fps= (else 24 fps); see unslothai/unsloth 3357."""

import types

import pytest
import torch

import unsloth_zoo.vision_utils as vu


def _video(n):
    return torch.zeros(n, 3, 8, 8, dtype = torch.uint8)


def _processor(do_sample_frames = False, num_frames = None, sampler = None):
    from transformers.video_processing_utils import BaseVideoProcessor

    cls = type("VP", (), {"sample_frames": sampler or BaseVideoProcessor.sample_frames})
    video_processor = cls()
    video_processor.do_sample_frames = do_sample_frames
    video_processor.num_frames = num_frames
    return types.SimpleNamespace(video_processor = video_processor)


def test_rate_travels_in_video_metadata_on_transformers_5(monkeypatch):
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vu, "_VIDEO_RATE_FROM_METADATA", True)
    videos = [[_video(4)], [_video(6), _video(2)]]
    out_videos, kwargs = vu.video_processor_kwargs(_processor(), videos, [2.0, 1.0, 4.0])
    assert out_videos is not None and [len(v) for v in out_videos] == [1, 2]
    assert "fps" not in kwargs  # a list fps= is rejected by transformers 5
    meta = kwargs["video_metadata"]
    assert [m["fps"] for m in meta] == [2.0, 1.0, 4.0]
    assert [m["total_num_frames"] for m in meta] == [4, 6, 2]
    assert meta[1]["frames_indices"] == list(range(6))
    assert meta[0]["duration"] == 2.0


def test_transformers_4_keeps_fps_for_qwen2_5_vl(monkeypatch):
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vu, "_VIDEO_RATE_FROM_METADATA", False)
    _, kwargs = vu.video_processor_kwargs(_processor(), [[_video(4)], [_video(4)]], [2.0, 2.0])
    assert kwargs["fps"] == 2.0
    assert len(kwargs["video_metadata"]) == 2


def test_no_metadata_support_falls_back_to_fps(monkeypatch):
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", False)
    videos = [[_video(4)]]
    out_videos, kwargs = vu.video_processor_kwargs(_processor(), videos, [2.0])
    assert out_videos is videos
    assert kwargs == {"fps": 2.0}


def test_fixed_count_sampler_gets_exactly_its_frame_count(monkeypatch):
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vu, "_VIDEO_RATE_FROM_METADATA", True)
    long_video = torch.arange(10).view(10, 1, 1, 1).expand(10, 3, 2, 2)
    short_video = torch.arange(3).view(3, 1, 1, 1).expand(3, 3, 2, 2)
    out_videos, kwargs = vu.video_processor_kwargs(
        _processor(do_sample_frames = True, num_frames = 4), [[long_video], [short_video]], [2.0, 2.0],
    )
    assert kwargs["do_sample_frames"] is False
    assert out_videos[0][0][:, 0, 0, 0].tolist() == [0, 3, 6, 9]
    assert kwargs["video_metadata"][0]["frames_indices"] == [0, 3, 6, 9]
    assert kwargs["video_metadata"][0]["total_num_frames"] == 10
    # same length as the others, so the processor can stack the batch
    assert out_videos[1][0].shape[0] == 4
    assert kwargs["video_metadata"][1]["frames_indices"] == [0, 1, 1, 2]


def test_short_clips_are_not_repeated_when_the_processor_counts_frames_per_clip(monkeypatch):
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vu, "_VIDEO_RATE_FROM_METADATA", True)
    processor = _processor(do_sample_frames = True, num_frames = 4)
    processor.video_processor.model_input_names = ["pixel_values_videos", "num_frames_per_video"]
    long_video = torch.arange(10).view(10, 1, 1, 1).expand(10, 3, 2, 2)
    out_videos, kwargs = vu.video_processor_kwargs(processor, [[long_video], [_video(3)]], [2.0, 2.0])
    assert [v[0].shape[0] for v in out_videos] == [4, 3]
    assert [m["frames_indices"] for m in kwargs["video_metadata"]] == [[0, 3, 6, 9], [0, 1, 2]]
    assert kwargs["do_sample_frames"] is False


@pytest.mark.parametrize("module, name", [
    ("gemma4", "Gemma4VideoProcessor"), ("gemma4_unified", "Gemma4UnifiedVideoProcessor"),
])
def test_real_gemma4_processor_takes_clips_of_different_lengths(module, name):
    pytest.importorskip("torchvision")
    module = pytest.importorskip(f"transformers.models.{module}.video_processing_{module}")
    video_processor = getattr(module, name)()
    if "num_frames_per_video" not in video_processor.model_input_names:
        pytest.skip(reason = "this transformers stacks the clips of a batch")
    clips = [[torch.randint(0, 255, (n, 3, 96, 96), dtype = torch.uint8)] for n in (4, 40)]
    videos, kwargs = vu.video_processor_kwargs(
        types.SimpleNamespace(video_processor = video_processor), clips, [2.0, 2.0],
    )
    out = video_processor([v for row in videos for v in row], return_tensors = "pt", **kwargs)
    assert [int(n) for n in out["num_frames_per_video"]] == [4, 32]
    assert torch.unique(out["pixel_values_videos"].flatten(1), dim = 0).shape[0] == 36


def _fake_decoder(monkeypatch, total, rate = 30.0):
    """Every decoder picks its frames with smart_nframes; this one hands out numbered frames without a real file."""
    def read(ele):
        n = vu.smart_nframes(ele, total_frames = total, video_fps = rate)
        idx = torch.linspace(0, total - 1, n).round().long()
        return idx.view(-1, 1, 1, 1).expand(-1, 3, 56, 56).float(), n / total * rate
    monkeypatch.setattr(vu, "get_video_reader_backend", lambda: "fake")
    monkeypatch.setitem(vu.VIDEO_READER_BACKENDS, "fake", read)


@pytest.mark.parametrize("total, hints, want", [
    (150, {}, 32),                 # 5 s at 30 fps: 32 different frames, not 10 of them repeated
    (1200, {}, 32),
    (20, {}, 20),                  # a clip with fewer frames than that gives all it has
    (150, {"fps": 1.0}, 4),        # the message decides when it asks for something
    (150, {"nframes": 8}, 8),
])
def test_a_file_is_sampled_like_the_processor_samples_it(monkeypatch, total, hints, want):
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vu, "_VIDEO_RATE_FROM_METADATA", True)
    _fake_decoder(monkeypatch, total)
    collator = vu.UnslothVisionDataCollator.__new__(vu.UnslothVisionDataCollator)
    collator.processor, collator.patch_size = _processor(do_sample_frames = True, num_frames = 32), 14
    collator.processor.video_processor.model_input_names = ["num_frames_per_video"]
    messages = [{"role": "user", "content": [{"type": "video", "video": "clip.mp4", **hints}]}]
    for images in (None, []):   # videos alone, and beside an images column
        example = {} if images is None else {"images": images}
        _, videos, rates = collator._extract_images_videos_for_example(example, messages)
        (clip,), = vu.video_processor_kwargs(collator.processor, [videos], rates["fps"])[0]
        assert clip.shape[0] == want and torch.unique(clip[:, 0, 0, 0]).numel() == want


@pytest.mark.parametrize("count", [1, 5, 31])
def test_an_odd_fixed_count_is_read_in_full(monkeypatch, count):
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vu, "_VIDEO_RATE_FROM_METADATA", True)
    _fake_decoder(monkeypatch, 150)
    clip, rate = vu.fetch_video({"video": "clip.mp4"}, return_video_sample_fps = True, clip_frames = count)
    (clip,), = vu.video_processor_kwargs(_processor(do_sample_frames = True, num_frames = count), [[clip]], [rate])[0]
    assert torch.unique(clip[:, 0, 0, 0]).numel() == clip.shape[0] == count


def test_processors_without_a_fixed_count_keep_two_frames_per_second(monkeypatch):
    _fake_decoder(monkeypatch, 150)
    messages = [{"content": [{"type": "video", "video": "clip.mp4"}]}]
    clip = vu.process_vision_info(messages)[1][0]
    assert clip.shape[0] == 10 and clip.shape[-1] > 56   # resized here, as before


def test_a_fixed_count_processor_does_the_only_resize(monkeypatch):
    _fake_decoder(monkeypatch, 150)
    part = {"type": "video", "video": "clip.mp4"}
    size = lambda **hints: vu.process_vision_info([{"content": [{**part, **hints}]}], clip_frames = 32)[1][0].shape[-2:]
    assert size() == (56, 56)
    assert size(resized_height = 112, resized_width = 112) == (112, 112)   # asked for in the message
    from PIL import Image
    frames = [Image.new("RGB", (50, 40), (i, 0, 0)) for i in range(3)]
    clip = vu.process_vision_info([{"content": [{"type": "video", "video": frames}]}], clip_frames = 32)[1][0]
    assert [frame.size for frame in clip] == [(50, 40)] * 3   # an odd count gets no copy of its last frame either


def test_a_custom_sampler_keeps_its_own_frame_count(monkeypatch):
    # GLM4V keeps num_frames = 16 but sizes clips by duration and fps in its own sample_frames.
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    monkeypatch.setattr(vu, "_VIDEO_RATE_FROM_METADATA", True)
    videos = [[_video(20)]]
    out_videos, kwargs = vu.video_processor_kwargs(
        _processor(do_sample_frames = True, num_frames = 16, sampler = lambda self, *a, **k: None),
        videos, [2.0],
    )
    assert out_videos[0][0].shape[0] == 20
    assert "do_sample_frames" not in kwargs


def test_mismatched_rates_fall_back_to_fps(monkeypatch):
    monkeypatch.setattr(vu, "_PROCESSOR_TAKES_VIDEO_METADATA", True)
    _, kwargs = vu.video_processor_kwargs(_processor(), [[_video(4)], [_video(4)]], [2.0])
    assert kwargs == {"fps": 2.0}


def test_real_qwen2_5_vl_processor_gets_the_rate():
    transformers = pytest.importorskip("transformers")
    processor = transformers.AutoProcessor.from_pretrained(
        "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
    )
    text = "<|vision_start|><|video_pad|><|vision_end|>hi"
    videos = [[torch.randint(0, 255, (4, 3, 56, 56), dtype = torch.uint8)]]
    videos, kwargs = vu.video_processor_kwargs(processor, videos, [1.0])
    out = processor(text = [text], videos = videos, return_tensors = "pt", **kwargs)
    assert out["second_per_grid_ts"].tolist() == [2.0]


def test_collator_puts_qwen2_5_vl_frames_at_their_real_rate():
    transformers = pytest.importorskip("transformers")
    from PIL import Image
    name = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
    processor = transformers.AutoProcessor.from_pretrained(name)
    config = transformers.AutoConfig.from_pretrained(name)
    model = transformers.AutoModelForImageTextToText.from_config(config)
    collator = vu.UnslothVisionDataCollator(model, processor)
    frames = [Image.new("RGB", (56, 56), (i * 40, 0, 0)) for i in range(4)]
    row = {"messages": [
        {"role": "user", "content": [
            {"type": "video", "video": frames, "fps": 1.0},
            {"type": "text", "text": "What changes?"},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": "It gets redder."}]},
    ]}
    batch = collator([row])
    # 4 frames at 1 fps, temporal_patch_size 2: each grid step spans 2 seconds, not 2 / 24.
    assert batch["second_per_grid_ts"].tolist() == [2.0]
