# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
# Video rows decode through vision_utils, which needs torch (the MLX extra does not install it).
pytest.importorskip("torch")
if "mlx_simulation" in str(getattr(mx, "__file__", "")):
    pytest.skip("requires real MLX runtime, not the tests/mlx_simulation torch shim", allow_module_level=True)

from unsloth_zoo.mlx.utils import (
    _extract_vlm_images,
    _extract_vlm_media,
    _extract_vlm_pc_media,
    _processor_vlm_inputs,
)


class _FakeTokenizer:
    pad_token_id = 0
    eos_token = "<eos>"

    def __call__(self, text, **kwargs):
        return {"input_ids": np.ones((len(text), 4), dtype = np.int32)}


class _FakeVideoProcessor:
    """Records processor kwargs; videos land in batch the way Qwen-VL processors emit them."""

    def __init__(self, accepts_video = True):
        self.tokenizer = _FakeTokenizer()
        self.image_processor = object()
        self.seen = None
        self._accepts_video = accepts_video

    def _call(self, text, padding, return_tensors, add_special_tokens, videos = None, fps = None, **kwargs):
        self.seen = {"videos": videos, "fps": fps, **kwargs}
        rows = len(text)
        return {
            "input_ids": np.ones((rows, 8), dtype = np.int32),
            "attention_mask": np.ones((rows, 8), dtype = np.int32),
            "pixel_values_videos": np.zeros((4, 8), dtype = np.float32) if videos else None,
            "video_grid_thw": np.array([[1, 2, 2]]) if videos else None,
            **({"second_per_grid_ts": [2.0]} if videos else {}),
        }

    def __call__(self, text = None, padding = None, return_tensors = None, add_special_tokens = None, videos = None, fps = None, **kwargs):
        if not self._accepts_video and videos is not None:
            raise AssertionError("videos kwarg must be filtered before reaching __call__")
        return self._call(text, padding, return_tensors, add_special_tokens, videos, fps, **kwargs)


class _NoVideoProcessor(_FakeVideoProcessor):
    def __init__(self):
        super().__init__(accepts_video = False)

    def __call__(self, text = None, padding = None, return_tensors = None, add_special_tokens = None):
        return self._call(text, padding, return_tensors, add_special_tokens, None, None)


def _video_messages(path):
    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": path},
                {"type": "text", "text": "what happens?"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "it rolls"}]},
    ]


def _bare_video_messages():
    return [
        {
            "role": "user",
            "content": [{"type": "video"}, {"type": "text", "text": "what happens?"}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "it rolls"}]},
    ]


def test_video_part_payload_decodes_through_fetch_video(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    calls = []

    def fake_fetch_video(info, **kwargs):
        calls.append((info, kwargs))
        return np.zeros((4, 8, 8, 3), dtype = np.uint8), 1.5

    monkeypatch.setattr(vu, "fetch_video", fake_fetch_video)
    monkeypatch.setattr(
        vu, "process_vision_info", lambda *a, **k: (_ for _ in ()).throw(AssertionError("pvi unused"))
    )

    images, videos, video_kwargs = _extract_vlm_media(
        {}, _video_messages("clips/a.mp4"), None,
    )
    assert images == []
    assert len(videos) == 1
    assert video_kwargs["fps"] == [1.5]
    assert calls and calls[0][0] == {"type": "video", "video": "clips/a.mp4"}


def test_a_missing_clip_file_names_its_path(monkeypatch, tmp_path):
    import unsloth_zoo.vision_utils as vu

    def unreadable(info, **kwargs):
        raise ValueError("nframes should in interval [2, 0], but got 0.")

    monkeypatch.setattr(vu, "fetch_video", unreadable)
    with pytest.raises(FileNotFoundError, match = "video file not found: .*gone.mp4"):
        _extract_vlm_media({}, _video_messages((tmp_path / "gone.mp4").as_uri()), None)
    (tmp_path / "broken.mp4").write_bytes(b"")
    for source in (str(tmp_path), str(tmp_path / "broken.mp4"), "concat:a.mp4|b.mp4", "file://host/share/gone.mp4"):
        with pytest.raises(ValueError, match = "nframes"):
            _extract_vlm_media({}, _video_messages(source), None)


def test_top_level_videos_column_and_bare_placeholder(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 2.0))

    _, videos, video_kwargs = _extract_vlm_media(
        {"videos": "clips/b.mp4"}, _bare_video_messages(), None,
    )
    assert videos == [decoded]
    assert video_kwargs["fps"] == [2.0]


def test_singular_video_column_falls_back_for_bare_placeholder(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 2.0))

    _, videos, _ = _extract_vlm_media(
        {"video": "clips/c.mp4"}, _bare_video_messages(), None,
    )
    assert videos == [decoded]


def test_image_only_rows_are_unchanged():
    pil = pytest.importorskip("PIL.Image")
    img = pil.new("RGB", (8, 8))
    messages = [{"role": "user", "content": [{"type": "image"}]}]
    images, videos, video_kwargs = _extract_vlm_media({"image": img}, messages, None)
    assert images == [img]
    assert videos == []
    assert video_kwargs == {}
    assert _extract_vlm_images({"image": img}, messages, None) == [img]


def test_no_media_row_stays_empty():
    images, videos, video_kwargs = _extract_vlm_media(
        {}, [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], None,
    )
    assert images == [] and videos == [] and video_kwargs == {}


def test_processor_receives_nested_videos_and_rate_metadata():
    processor = _FakeVideoProcessor()
    inputs = _processor_vlm_inputs(
        processor, ["t1", "t2"], [[], []], 32,
        all_videos = [["clip-a"], []],
        all_video_kwargs = [{"fps": [1.0]}, {}],
    )
    assert processor.seen["videos"] == ["clip-a"]
    # The clip timing reaches the position builder under a private key, never the model call.
    assert "second_per_grid_ts" not in inputs and inputs["_unsloth_second_per_grid_ts"] == (2.0,)
    # transformers 5.x reads per-clip rates from video_metadata; 4.x takes fps=.
    rate = processor.seen.get("video_metadata") or processor.seen.get("fps")
    assert rate is not None


def test_video_only_row_does_not_need_images():
    processor = _FakeVideoProcessor()
    _processor_vlm_inputs(
        processor, ["t1"], [[]], 32,
        all_videos = [["clip-a"]],
        all_video_kwargs = None,
    )
    assert processor.seen["videos"] == ["clip-a"]


def test_processor_without_videos_param_raises_clear_error():
    processor = _NoVideoProcessor()
    with pytest.raises(ValueError, match = "does not accept video"):
        _processor_vlm_inputs(
            processor, ["t1"], [[]], 32,
            all_videos = [["clip-a"]],
        )


def test_pc_media_carries_videos(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 3.0))

    prompt = _video_messages("clips/p.mp4")
    _, videos, video_kwargs = _extract_vlm_pc_media({}, prompt, None, None)
    assert videos == [decoded]
    assert video_kwargs["fps"] == [3.0]


def test_pc_media_reads_top_level_videos_behind_bare_placeholders(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 1.0))

    prompt = [
        {
            "role": "user",
            "content": [{"type": "video"}, {"type": "text", "text": "which way?"}],
        }
    ]
    _, videos, _ = _extract_vlm_pc_media(
        {"videos": "clips/a.mp4"}, prompt, [{"role": "assistant", "content": "right"}], None,
    )
    assert videos == [decoded]


def test_pc_media_video_keys_survive_an_images_column(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 1.0))

    prompt = [
        {
            "role": "user",
            "content": [{"type": "video"}, {"type": "text", "text": "which way?"}],
        }
    ]
    _, videos, _ = _extract_vlm_pc_media(
        {"videos": "clips/a.mp4", "images": ["x.png"]}, prompt, None, None,
    )
    assert videos == [decoded]


def _collate_row(path, answer = "it rolls"):
    # The shape _adapt_for_mlx_vlm emits: bare placeholder in content, payload at top level.
    return {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "video"}, {"type": "text", "text": "what happens?"}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ],
        "videos": path,
    }


def test_collate_vlm_batch_reaches_the_processor_with_videos(monkeypatch):
    import unsloth_zoo.vision_utils as vu
    from unsloth_zoo.mlx.utils import _collate_vlm_batch

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 1.0))

    processor = _FakeVideoProcessor()
    items = [_collate_row("clips/a.mp4"), _collate_row("clips/b.mp4")]
    batch = _collate_vlm_batch(items, processor, 64, None)
    assert processor.seen["videos"] == [decoded, decoded]
    assert batch.inputs["pixel_values_videos"] is not None
    assert batch.inputs["video_grid_thw"] is not None
    assert batch.inputs["input_ids"].shape[0] == 2


@pytest.mark.parametrize(
    "patch, factor",
    [(16, 32), (14, 28), ((16, 16), 32), ([16, 32], 64), ({"height": 14, "width": 14}, 28), (None, None)],
)
def test_collate_resizes_frames_with_the_cuda_factor(monkeypatch, patch, factor):
    import types

    import unsloth_zoo.vision_utils as vu
    from unsloth_zoo.mlx.utils import _collate_vlm_batch

    factors = []
    monkeypatch.setattr(
        vu, "fetch_video",
        lambda info, **k: (factors.append(k.get("image_factor")), (np.zeros((2, 4, 4, 3), np.uint8), 1.0))[1],
    )
    processor = _FakeVideoProcessor()
    processor.video_processor = types.SimpleNamespace(patch_size = patch)
    _collate_vlm_batch([_collate_row("clips/a.mp4")], processor, 64, None)
    # CUDA's collator resizes with the vision patch size * 2; without one, fetch_video's default applies.
    assert factors == [factor]


@pytest.mark.parametrize("num_frames, frames", [(32, 32), (None, None)])
def test_collate_reads_the_frame_count_of_the_processor(monkeypatch, num_frames, frames):
    """Gemma 4 takes 32 frames per clip: the file is read at that count, as on CUDA."""
    import unsloth_zoo.vision_utils as vu
    from transformers.video_processing_utils import BaseVideoProcessor
    from unsloth_zoo.mlx.grpo import _grpo_media
    from unsloth_zoo.mlx.preference import _encode_vision_kto_row, tokenize_vision_preference_row
    from unsloth_zoo.mlx.utils import _collate_vlm_batch

    counts = []
    monkeypatch.setattr(
        vu, "fetch_video",
        lambda info, **k: (counts.append(k.get("clip_frames")), (np.zeros((2, 4, 4, 3), np.uint8), 1.0))[1],
    )
    processor = _FakeVideoProcessor()
    processor.video_processor = type("VP", (), {
        "sample_frames": BaseVideoProcessor.sample_frames, "do_sample_frames": True,
        "num_frames": num_frames, "patch_size": 16, "model_input_names": ["num_frames_per_video"],
    })()
    _collate_vlm_batch([_collate_row("clips/a.mp4")], processor, 64, None)
    prompt = [{"role": "user", "content": [{"type": "video", "video": "clips/b.mp4"}]}]
    answer = [{"role": "assistant", "content": "ok"}]
    row = {"prompt": prompt, "completion": answer}
    try:
        _collate_vlm_batch([row], processor, 64, None)
    except Exception:
        pass   # the stand-in processor cannot finish a prompt / completion row; the clip is read before that
    assert len(counts) == 2 and set(counts) == {frames}

    counts.clear()
    _grpo_media({"prompt": prompt}, processor)
    for read in (
        lambda: tokenize_vision_preference_row(
            processor, {"prompt": prompt, "chosen": answer, "rejected": answer}, length_policy=None),
        lambda: _encode_vision_kto_row(
            processor, {"prompt": prompt, "completion": answer}, extracted=False, image_size=None, image_reader=None),
    ):
        try:
            read()
        except Exception:
            pass
    assert counts == [frames] * 3


def _collated_media(monkeypatch, kind, parts, form = "messages", **columns):
    """What the collator hands the processor for one row: image widths, or the shade of each clip."""
    from unsloth_zoo.mlx import utils

    class Reached(Exception):
        pass

    def stop(processor, texts, images, *args, all_videos = None, **kwargs):
        raise Reached(images[0], all_videos[0])

    monkeypatch.setattr(utils, "_processor_vlm_inputs", stop)
    user, answer = [{"role": "user", "content": parts}], [{"role": "assistant", "content": "ok"}]
    row = {"messages": user + answer} if form == "messages" else {"prompt": user, "completion": answer}
    processor = _FakeVideoProcessor()
    processor.video_token = "<video>"
    with pytest.raises(Reached) as reached:
        utils._collate_vlm_batch([{**row, **columns}], processor, 64, None)
    images, videos = reached.value.args
    return [getattr(image, "width", None) or image.shape[1] for image in images] if kind == "image" else [int(clip.flat[0]) for clip in videos]


@pytest.mark.parametrize("form", ["messages", "prompt and completion"])
@pytest.mark.parametrize("kind", ["image", "video"])
def test_collate_fills_empty_slots_beside_inline_media(monkeypatch, kind, form):
    from PIL import Image

    def media(n):
        return Image.new("RGB", (n, 40)) if kind == "image" else np.full((2, 4, 4, 3), n, np.uint8)

    def seen(*parts, **columns):
        return _collated_media(monkeypatch, kind, list(parts), form, **columns)

    own, empty, column = {"type": kind, kind: media(30)}, {"type": kind}, kind + "s"
    assert seen(own, empty, **{column: [media(31)]}) == [30, 31]
    assert seen(empty, own, empty, **{column: [media(31), media(32)]}) == [31, 30, 32]
    assert seen(empty, own, **{kind: media(31)}) == [31, 30]
    assert empty == {"type": kind}
    # One item per slot replaces the inline media too.
    assert seen(own, empty, **{column: [media(31), media(32)]}) == [31, 32]
    with pytest.raises(ValueError, match = f"1 bare {kind} placeholders but 3 column items"):
        seen(own, empty, **{column: [media(31)] * 3})
    # With nothing to fill it, an empty slot is left to the template, which may skip it.
    nothing = []
    assert seen(own, empty) == seen(own, empty, **{column: nothing}) == [30]
    assert nothing == []


@pytest.mark.parametrize("form", ["messages", "prompt and completion"])
def test_collate_fills_slots_before_the_template_reads_them(monkeypatch, form):
    from unsloth_zoo.mlx import utils

    rendered, render = [], utils._render_vlm_messages
    monkeypatch.setattr(utils, "_render_vlm_messages", lambda processor, messages, **options: (
        rendered.append([part.get("video") is not None for part in messages[0]["content"]]),
        render(processor, messages, **options))[1])
    clip = np.zeros((2, 4, 4, 3), np.uint8)
    _collated_media(monkeypatch, "video", [{"type": "video", "video": clip}, {"type": "video"}], form, videos = [clip])
    assert rendered[0] == [True, True]


@pytest.mark.parametrize("kind", ["image", "video"])
def test_collate_reads_a_full_column_as_it_is(monkeypatch, kind):
    from PIL import Image
    from unsloth_zoo.mlx.utils import _bind_mixed_media

    media = [Image.new("RGB", (n, 40)) if kind == "image" else np.full((2, 4, 4, 3), n, np.uint8) for n in (30, 31, 32, 33)]
    own, column = {"type": kind, kind: media[0]}, kind + "s"
    resized = {"type": kind, "resized_height": 56, "resized_width": 56}
    numbered = {"type": "text", "text": "<|image_1|>"}
    for parts in ([own, resized], [own, resized, numbered]):
        assert _collated_media(monkeypatch, kind, parts, **{column: [media[1], None, media[2]]}) == [31, 32]
    stack = np.full((2, 40, 31, 3) if kind == "image" else (2, 2, 4, 4, 3), 31, np.uint8)
    assert _collated_media(monkeypatch, kind, [own, {"type": kind}], **{column: stack}) == [31, 31]
    # Nested media stay nested: the extractor does not resize them.
    for nested in (media[1:3], stack):
        messages = [{"role": "user", "content": [own, {"type": kind}]}]
        assert _bind_mixed_media({column: [nested, None]}, messages, _FakeVideoProcessor())[column][0] is nested
    # A marker in the text is a slot as well.
    marked = [own, {"type": kind}, {"type": "text", "text": f"<{kind}>"}]
    assert _collated_media(monkeypatch, kind, marked, **{column: media[1:]}) == [31, 32, 33]


def test_collate_vlm_batch_mixed_video_and_text_rows(monkeypatch):
    import unsloth_zoo.vision_utils as vu
    from unsloth_zoo.mlx.utils import _collate_vlm_batch

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 1.0))

    processor = _FakeVideoProcessor()
    items = [
        _collate_row("clips/a.mp4"),
        {"messages": [{"role": "user", "content": "plain question"},
                      {"role": "assistant", "content": "plain answer"}]},
        _collate_row("clips/c.mp4"),
    ]
    batch = _collate_vlm_batch(items, processor, 64, None)
    assert processor.seen["videos"] == [decoded, decoded]
    assert batch.inputs["input_ids"].shape[0] == 3


def test_all_video_payloads_in_one_message_are_collected(monkeypatch):
    """Regression: guards must not sit inside the part loop and drop later clips."""
    import unsloth_zoo.vision_utils as vu

    calls = []

    def fake_fetch_video(info, **kwargs):
        calls.append(info["video"])
        return np.zeros((2, 4, 4, 3), dtype = np.uint8), 1.0

    monkeypatch.setattr(vu, "fetch_video", fake_fetch_video)
    monkeypatch.setattr(
        vu, "process_vision_info",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("pvi unused")),
    )

    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": "clips/a.mp4"},
            {"type": "video", "video": "clips/b.mp4"},
            {"type": "text", "text": "compare them"},
        ],
    }]
    _, videos, _ = _extract_vlm_media({}, messages, None)
    assert calls == ["clips/a.mp4", "clips/b.mp4"]
    assert len(videos) == 2


def test_per_part_video_hints_reach_fetch_video(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    calls = []
    monkeypatch.setattr(
        vu, "fetch_video",
        lambda info, **k: calls.append(info) or (np.zeros((2, 4, 4, 3), dtype = np.uint8), 4.0),
    )

    messages = [{
        "role": "user",
        "content": [{"type": "video", "video": "clips/a.mp4", "fps": 4.0, "nframes": 8}],
    }]
    _, videos, _ = _extract_vlm_media({}, messages, None)
    assert calls == [{"type": "video", "video": "clips/a.mp4", "fps": 4.0, "nframes": 8}]
    assert len(videos) == 1


def test_top_level_video_without_placeholder_is_dropped(monkeypatch):
    """`video` is a weak key like `image`: no bare placeholder, nothing to pair with."""
    import unsloth_zoo.vision_utils as vu

    monkeypatch.setattr(
        vu, "fetch_video",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not decode")),
    )
    text_only = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    _, videos, _ = _extract_vlm_media({"video": "clips/a.mp4"}, text_only, None)
    assert videos == []


def test_video_url_and_input_video_part_aliases(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    calls = []
    monkeypatch.setattr(
        vu, "fetch_video",
        lambda info, **k: calls.append(info["video"]) or (
            np.zeros((2, 4, 4, 3), dtype = np.uint8), 1.0
        ),
    )

    for part in (
        {"type": "video_url", "video_url": "clips/a.mp4"},
        {"type": "input_video", "input_video": "clips/b.mp4"},
    ):
        calls.clear()
        messages = [{"role": "user", "content": [part, {"type": "text", "text": "?"}]}]
        _, videos, _ = _extract_vlm_media({}, messages, None)
        assert len(calls) == 1 and len(videos) == 1


def test_messageless_pc_row_keeps_top_level_videos(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 1.0))

    images, videos, _ = _extract_vlm_pc_media(
        {"videos": "clips/a.mp4"}, None, None, None,
    )
    assert images == []
    assert videos == [decoded]


@pytest.mark.parametrize("model_type", ["glm4v", "GLM4V", "ernie4_5_moe_vl"])
def test_video_refused_for_families_whose_embedder_drops_videos(model_type):
    processor = _FakeVideoProcessor()
    processor._unsloth_model_type = model_type
    with pytest.raises(ValueError, match = "video training is not supported"):
        _processor_vlm_inputs(processor, ["t1"], [[]], 32, all_videos = [["clip-a"]])


def test_unknown_clip_rate_is_omitted_not_passed_as_none():
    class Processor(_FakeVideoProcessor):
        def __call__(self, **kwargs):
            assert "fps" not in kwargs
            return super().__call__(**kwargs)

    processor = Processor()
    _processor_vlm_inputs(processor, ["t1"], [[]], 32, all_videos = [["clip-a"]], all_video_kwargs = [{}])
    assert processor.seen["videos"] == ["clip-a"]


def test_video_accepted_for_qwen_vl_stamp():
    processor = _FakeVideoProcessor()
    processor._unsloth_model_type = "qwen2_5_vl"
    _processor_vlm_inputs(processor, ["t1"], [[]], 32, all_videos = [["clip-a"]])
    assert processor.seen["videos"] == ["clip-a"]


@pytest.mark.parametrize("model_type", [None, "lfm3_vl", "qwen2_5_vl"])
def test_mixed_image_and_video_batch_is_refused_for_single_stream_embedders(model_type, monkeypatch):
    import sys
    from types import SimpleNamespace

    model = SimpleNamespace(get_input_embeddings=lambda: None)
    monkeypatch.setitem(sys.modules, f"mlx_vlm.models.{model_type}", SimpleNamespace(Model=model))
    processor = _FakeVideoProcessor()
    processor._unsloth_model_type = model_type
    with pytest.raises(ValueError, match = "cannot mix images and videos"):
        _processor_vlm_inputs(
            processor, ["t1", "t2"], [["img"], []], 32,
            all_videos = [[], ["clip-a"]],
        )


@pytest.mark.parametrize("model_type", [
    "qwen2_5_vl", "qwen3_5", "qwen3_vl_moe", "qwen4", "prism_hadamard_qwen35", "qwen3_omni_moe", "gemma4",
])
def test_mixed_image_and_video_batch_reaches_two_stream_embedders(model_type):
    import unsloth_zoo.mlx.compile as mc

    pytest.importorskip(f"mlx_vlm.models.{model_type}")
    mc.install_mlx_compile_patches()
    processor = _FakeVideoProcessor()
    processor._unsloth_model_type = model_type
    _processor_vlm_inputs(processor, ["t1", "t2"], [["img"], []], 32, all_videos = [[], ["clip-a"]])
    assert processor.seen["videos"] == ["clip-a"] and processor.seen["images"] is not None


def test_pc_video_decode_failure_is_raised_not_trained_as_text(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    def broken(info, **kwargs):
        raise FileNotFoundError(info["video"])

    monkeypatch.setattr(vu, "fetch_video", broken)
    prompt = [{"role": "user", "content": [{"type": "video", "video": "missing.mp4"}, {"type": "text", "text": "q"}]}]
    completion = [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}]
    with pytest.raises(FileNotFoundError, match = "missing.mp4"):
        _extract_vlm_pc_media({}, prompt, completion, None)


def test_pc_bare_video_placeholder_without_a_clip_is_refused():
    prompt = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "q"}]}]
    with pytest.raises(ValueError, match = "video placeholder but no video"):
        _extract_vlm_pc_media({}, prompt, [{"role": "assistant", "content": "a"}], None)


@pytest.mark.parametrize("images", [None, []])
def test_messageless_pc_row_keeps_videos_beside_an_empty_images_column(monkeypatch, images):
    import unsloth_zoo.vision_utils as vu

    decoded = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (decoded, 1.0))
    got_images, videos, kwargs = _extract_vlm_pc_media({"images": images, "videos": ["clips/a.mp4"]}, None, None, None)
    assert got_images == [] and len(videos) == 1 and kwargs == {"fps": [1.0]}


@pytest.mark.parametrize("model_type,module", [
    ("qwen3_vl", "qwen3_vl"), ("qwen3_5", "qwen3_5"), ("prism_hadamard_qwen35", "qwen3_5"), ("qwen2_5_vl", "qwen2_5_vl"),
])
def test_video_positions_match_mlx_vlm_rope_index(model_type, module):
    """Qwen3 processors put a timestamp between temporal patches; positions must equal mlx-vlm's own."""
    import importlib
    import types
    from unsloth_zoo.mlx.utils import _vlm_positions_for_compile

    import inspect

    language = importlib.import_module(f"mlx_vlm.models.{module}.language")
    if model_type != "qwen2_5_vl" and "rows.extend" not in inspect.getsource(language.LanguageModel.get_rope_index):
        pytest.skip("this mlx-vlm predates the per-frame video grid split that HF's Qwen3-VL get_rope_index does")
    start, end, video, image = 90, 91, 92, 93
    frame = [start] + [video] * 4 + [end]
    batch, timing = {}, ()
    if model_type == "qwen2_5_vl":
        # At 1.2 fps grid 4 is 10 in float32 but 9 in float64.
        ids = [1, 2] + [start] + [video] * 8 + [end] + [5] + [start] + [video] * 16 + [end] + [6]
        grid = np.array([[2, 4, 4], [4, 4, 4]], dtype = np.int32)
        timing = (1.0, float(np.float32(2 / 1.2)))
        batch["_unsloth_second_per_grid_ts"] = timing
    else:
        ids = [1, 2, 7, 8] + frame + [7, 9] + frame + [5, 6]
        grid = np.array([[2, 4, 4]], dtype = np.int32)
    ids = np.array([ids], dtype = np.int32)
    mask = np.ones_like(ids)
    config = {"model_type": model_type, "image_token_id": image, "video_token_id": video,
              "vision_start_token_id": start, "vision_config": {"spatial_merge_size": 2, "tokens_per_second": 2}}
    collated = _vlm_positions_for_compile(
        {"input_ids": ids, "attention_mask": mask, "video_grid_thw": grid, **batch}, config,
    )
    assert "_unsloth_second_per_grid_ts" not in collated
    ours = collated["position_ids"]
    owner = types.SimpleNamespace(config = types.SimpleNamespace(
        vision_config = types.SimpleNamespace(spatial_merge_size = 2, tokens_per_second = 2),
        image_token_id = image, video_token_id = video, vision_start_token_id = start,
    ))
    args = [owner, mx.array(ids), None, mx.array(grid), mx.array(mask)]
    if "second_per_grid_ts" in inspect.signature(language.LanguageModel.get_rope_index).parameters:
        args.append(mx.array(timing) if timing else None)
    ref, _ = language.LanguageModel.get_rope_index(*args)
    np.testing.assert_array_equal(np.asarray(ours), np.asarray(ref))


def test_openai_style_video_url_is_unwrapped(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    seen = []
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (seen.append(info["video"]), (np.zeros((2, 4, 4, 3), np.uint8), 1.0))[1])
    messages = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "clips/a.mp4"}}, {"type": "text", "text": "q"}]}]
    _, videos, _ = _extract_vlm_media({}, messages, None)
    assert seen == ["clips/a.mp4"] and len(videos) == 1


def test_video_rows_without_torch_name_the_install(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "torch" else real(name, *a))
    with pytest.raises(ImportError, match = "pip install torch torchvision"):
        _extract_vlm_media({}, _video_messages("clips/a.mp4"), None)


@pytest.mark.parametrize("part", [
    {"type": "video_url", "video_url": "clips/a.mp4"},
    {"type": "video_url", "video_url": {"url": "clips/a.mp4"}},
    {"type": "input_video", "input_video": "clips/a.mp4"},
    {"video_url": "clips/a.mp4"},
])
def test_video_aliases_are_canonical_before_the_template_renders(part):
    from unsloth_zoo.mlx.utils import _normalize_mlx_messages

    messages = [{"role": "user", "content": [part, {"type": "text", "text": "q"}]}]
    (message,) = _normalize_mlx_messages(messages, is_vlm = True)
    assert message["content"][0] == {"type": "video", "video": "clips/a.mp4"}


def test_video_part_with_a_datasets_path_dict_decodes(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    seen = []
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (seen.append(info), (np.zeros((2, 4, 4, 3), np.uint8), 1.0))[1])
    messages = [{"role": "user", "content": [{"type": "video", "video": {"path": "clips/a.mp4", "bytes": None}, "nframes": 4}, {"type": "text", "text": "q"}]}]
    _, videos, _ = _extract_vlm_media({}, messages, None)
    assert len(videos) == 1 and seen[0]["video"] == "clips/a.mp4" and seen[0]["nframes"] == 4


def test_decoded_frames_in_a_video_part_skip_the_decoder(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    monkeypatch.setattr(vu, "fetch_video", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not decode")))
    frames = np.zeros((2, 4, 4, 3), dtype = np.uint8)
    messages = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "q"}]}]
    _, videos, kwargs = _extract_vlm_media({}, messages, None)
    assert len(videos) == 1 and videos[0] is frames and kwargs == {}
    messages[0]["content"][0]["fps"] = 1.0
    _, videos, kwargs = _extract_vlm_media({}, messages, None)
    assert videos[0] is frames and kwargs == {"fps": [1.0]}


def test_video_in_the_completion_half_is_refused():
    from unsloth_zoo.mlx.utils import _collate_vlm_prompt_completion_batch

    row = {
        "prompt": [{"role": "user", "content": [{"type": "text", "text": "q"}]}],
        "completion": [{"role": "assistant", "content": [{"type": "video", "video": "clips/a.mp4"}, {"type": "text", "text": "a"}]}],
    }
    with pytest.raises(ValueError, match = "video in the completion half"):
        _collate_vlm_prompt_completion_batch([row], _FakeVideoProcessor(), 64, None)


def test_video_part_given_as_frame_paths_is_loaded_per_frame(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    seen = []
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (seen.append(info["video"]), (np.zeros((2, 4, 4, 3), np.uint8), 2.0))[1])
    frames = ["clips/f0.jpg", "clips/f1.jpg"]
    messages = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "q"}]}]
    _, videos, kwargs = _extract_vlm_media({}, messages, None)
    assert seen == [frames] and len(videos) == 1 and kwargs == {"fps": [2.0]}


def test_bare_placeholder_hints_reach_the_row_clip(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    seen = []
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (seen.append(dict(info)), (np.zeros((2, 4, 4, 3), np.uint8), 1.0))[1])
    messages = [{"role": "user", "content": [
        {"type": "video", "video_start": 120, "video_end": 121, "nframes": 8},
        {"type": "text", "text": "q"},
    ]}]
    _, videos, _ = _extract_vlm_media({"videos": "clips/a.mp4"}, messages, None)
    assert len(videos) == 1
    assert seen == [{"video_start": 120, "video_end": 121, "nframes": 8, "video": "clips/a.mp4"}]


def test_row_frame_list_clip_keeps_its_placeholder_fps(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    monkeypatch.setattr(vu, "fetch_video", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not decode")))
    frames = [np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4, 3), np.uint8)]
    messages = [{"role": "user", "content": [{"type": "video", "fps": 2.0}, {"type": "text", "text": "q"}]}]
    _, videos, kwargs = _extract_vlm_media({"videos": [frames]}, messages, None)
    assert videos == [frames] and kwargs == {"fps": [2.0]}


def test_processor_that_drops_videos_is_refused():
    class _SilentVideoProcessor(_FakeVideoProcessor):
        def _call(self, text, padding, return_tensors, add_special_tokens, videos = None, fps = None, **kwargs):
            out = super()._call(text, padding, return_tensors, add_special_tokens, None, fps, **kwargs)
            return {k: v for k, v in out.items() if "video" not in k}

    with pytest.raises(ValueError, match = "returned no video features"):
        _processor_vlm_inputs(_SilentVideoProcessor(), ["t1"], [[]], 32, all_videos = [["clip-a"]])


def test_a_dataset_frames_field_cannot_skip_the_guarded_decoder(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    seen = []
    monkeypatch.setattr(vu, "fetch_video", lambda info, **k: (seen.append(info["video"]), (np.zeros((2, 4, 4, 3), np.uint8), 1.0))[1])
    part = {"type": "video", "video": "clips/a.mp4", "_frames": "http://127.0.0.1:8080/private.mp4"}
    messages = [{"role": "user", "content": [part, {"type": "text", "text": "q"}]}]
    _, videos, _ = _extract_vlm_media({}, messages, None)
    assert seen == ["clips/a.mp4"] and all(hasattr(v, "shape") for v in videos)


def test_embedded_decoded_frame_list_survives_hint_pairing(monkeypatch):
    import unsloth_zoo.vision_utils as vu

    monkeypatch.setattr(vu, "fetch_video", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not decode")))
    frames = [np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4, 3), np.uint8)]
    messages = [{"role": "user", "content": [{"type": "video", "video": frames, "fps": 2.0}, {"type": "text", "text": "q"}]}]
    _, videos, kwargs = _extract_vlm_media({}, messages, None)
    assert videos == [frames] and kwargs == {"fps": [2.0]}
