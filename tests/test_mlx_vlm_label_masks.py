from __future__ import annotations

import inspect
import types
import re
import warnings

import numpy as np
import pytest
from PIL import Image
from pathlib import Path
from unittest import mock


mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
if "mlx_simulation" in str(getattr(mx, "__file__", "")):
    pytest.skip("requires real MLX runtime", allow_module_level=True)


class _FakeTokenizer:
    pad_token_id = 0
    unk_token_id = -1
    image_token = "<image>"

    _vocab = {
        "<image>": 200,
        "<|image_pad|>": 201,
        "<|media_pad|>": 163592,
    }

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, list):
            return [self._vocab.get(token, self.unk_token_id) for token in tokens]
        return self._vocab.get(tokens, self.unk_token_id)


class _FakeProcessor:
    tokenizer = _FakeTokenizer()
    image_processor = object()
    chat_template = "{{ messages }}"

    def __call__(self, text, **_kwargs):
        rows = []
        masks = []
        for idx, _ in enumerate(text):
            if idx == 0:
                row = [101, 10, 200, 11, 0]
                mask = [1, 1, 1, 1, 0]
            else:
                row = [101, 12, 13, 0, 0]
                mask = [1, 1, 1, 0, 0]
            rows.append(row)
            masks.append(mask)
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(masks, dtype=np.int32),
        }


class _ResponseMaskFilteringProcessor:
    tokenizer = _FakeTokenizer()
    image_processor = object()
    chat_template = "{{ messages }}"

    def __call__(self, text, **_kwargs):
        rows = []
        masks = []
        for value in text:
            if "bad" in value:
                row = [101, 10, 0, 0]
                mask = [1, 1, 0, 0]
            else:
                row = [101, 12, 13, 0]
                mask = [1, 1, 1, 0]
            rows.append(row)
            masks.append(mask)
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(masks, dtype=np.int32),
        }


class _VisionFeatureProcessor:
    tokenizer = _FakeTokenizer()
    image_processor = object()
    chat_template = "{{ messages }}"

    def __call__(self, text, **_kwargs):
        rows = [[101, 200, 102, 0] for _ in text]
        masks = [[1, 1, 1, 0] for _ in text]
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(masks, dtype=np.int32),
            "pixel_values": np.ones((len(text), 2), dtype=np.float32),
            "image_grid_thw": np.ones((len(text), 3), dtype=np.int32),
        }


class _PromptCompletionProcessor:
    tokenizer = _FakeTokenizer()
    image_processor = object()
    chat_template = "{{ messages }}"

    def __call__(self, text, **_kwargs):
        rows = []
        masks = []
        for value in text:
            if value == "prompt":
                row = [101, 0, 0, 0]
                mask = [1, 0, 0, 0]
            else:
                row = [101, 102, 103, 0]
                mask = [1, 1, 1, 0]
            rows.append(row)
            masks.append(mask)
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(masks, dtype=np.int32),
        }


class _ConversationalPromptCompletionProcessor:
    tokenizer = _FakeTokenizer()
    image_processor = object()
    chat_template = "{{ messages }}"

    def __init__(self):
        self.images_seen = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        parts = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            if message.get("role") == "user":
                parts.append(f"USER:{content}")
            elif message.get("role") == "assistant":
                parts.append(f"ASSISTANT:{content}")
        if add_generation_prompt:
            parts.append("ASSISTANT:")
        return "\n".join(parts)

    def __call__(self, text, images=None, **_kwargs):
        self.images_seen.append(images)
        rows = []
        masks = []
        for value in text:
            if value == "USER:Q\nASSISTANT:":
                row = [101, 102, 0]
                mask = [1, 1, 0]
            elif value == "A":
                row = [103, 0, 0]
                mask = [1, 0, 0]
            else:
                row = [999, 0, 0]
                mask = [1, 0, 0]
            rows.append(row)
            masks.append(mask)
        return {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(masks, dtype=np.int32),
        }


def _finalized_collate(*args, **kwargs):
    """Direct-collate tests exercise the production staged+finalize composition."""
    from unsloth_zoo.mlx.utils import _collate_vlm_batch, _finalize_vlm_batch
    result = _collate_vlm_batch(*args, **kwargs)
    if isinstance(result, tuple):
        staged, is_pc = result
        return _finalize_vlm_batch(staged), is_pc
    return _finalize_vlm_batch(result)


def test_vlm_collate_creates_sft_labels_and_masks_special_tokens():
    from unsloth_zoo.mlx.utils import (
        _collate_vlm_batch,
        _get_vlm_ignore_token_ids,
    )

    processor = _FakeProcessor()
    ignore_ids = _get_vlm_ignore_token_ids(
        processor=processor,
        config={"image_token_id": 200},
    )
    batch = _finalized_collate(
        [{"text": "first"}, {"text": "second"}],
        processor,
        max_seq_length=8,
        image_size=16,
        ignore_token_ids=ignore_ids,
    )

    assert "labels" in batch
    assert batch["input_ids"].tolist() == [
        [101, 10, 200, 11, 0],
        [101, 12, 13, 0, 0],
    ]
    assert batch["labels"].tolist() == [
        [101, 10, -100, 11, -100],
        [101, 12, 13, -100, -100],
    ]
    assert set(_get_vlm_ignore_token_ids(processor=type("_Kimi", (_FakeProcessor,), {"image_token": "<|media_pad|>"})())) == {200, 201, 163592}


def test_vlm_response_mask_reapplies_special_token_masks():
    from unsloth_zoo.mlx.utils import _apply_response_mask_to_vlm_batch

    batch = {
        "input_ids": mx.array([[101, 200, 13, 0]], dtype=mx.int32),
        "attention_mask": mx.array([[1, 1, 1, 0]], dtype=mx.int32),
        "labels": mx.array([[101, -100, 13, -100]], dtype=mx.int32),
    }

    def mask_fn(_batch):
        return {"labels": [[-100, 200, 13, 0]]}

    out = _apply_response_mask_to_vlm_batch(
        batch,
        mask_fn,
        ignore_token_ids=[0, 200],
    )

    assert out["labels"].tolist() == [[-100, -100, 13, -100]]


def test_vlm_response_mask_preserves_existing_labels_like_cuda():
    from unsloth_zoo.mlx.utils import _apply_response_mask_to_vlm_batch

    batch = {
        "input_ids": mx.array([[101, 12, 13, 0]], dtype=mx.int32),
        "attention_mask": mx.array([[1, 1, 1, 0]], dtype=mx.int32),
        "labels": mx.array([[-100, 777, -100, -100]], dtype=mx.int64),
    }

    def mask_fn(mask_batch):
        old_labels = mask_batch["labels"].tolist()
        return {"labels": [[-100, old_labels[0][1], old_labels[0][2], -100]]}

    out = _apply_response_mask_to_vlm_batch(batch, mask_fn, ignore_token_ids=[0])

    assert out["labels"].tolist() == [[-100, 777, -100, -100]]


def test_vlm_response_mask_drops_fully_masked_rows():
    from unsloth_zoo.mlx.utils import create_vlm_batches

    def mask_fn(batch):
        labels = []
        for row in batch["input_ids"]:
            if 10 in row:
                labels.append([-100] * len(row))
            else:
                labels.append([-100, 12, 13, 0])
        return {"labels": labels}

    batches = create_vlm_batches(
        dataset=[{"text": "bad"}, {"text": "good"}],
        processor=_ResponseMaskFilteringProcessor(),
        config={},
        batch_size=2,
        max_seq_length=8,
        response_mask_fn=mask_fn,
        dataset_order="sequential",
    )

    assert len(batches) == 1
    assert batches[0]["input_ids"].tolist() == [[101, 12, 13, 0]]
    assert batches[0]["labels"].tolist() == [[-100, 12, 13, -100]]


def test_vlm_response_mask_filters_before_batching_like_cuda():
    from unsloth_zoo.mlx.utils import create_vlm_batches

    def mask_fn(batch):
        labels = []
        for row in batch["input_ids"]:
            if 10 in row:
                labels.append([-100] * len(row))
            else:
                labels.append([-100, 12, 13, 0])
        return {"labels": labels}

    batches = create_vlm_batches(
        dataset=[{"text": "good-1"}, {"text": "bad"}, {"text": "good-2"}],
        processor=_ResponseMaskFilteringProcessor(),
        config={},
        batch_size=2,
        max_seq_length=8,
        response_mask_fn=mask_fn,
        dataset_order="sequential",
    )

    assert len(batches) == 1
    assert batches[0]["input_ids"].tolist() == [
        [101, 12, 13, 0],
        [101, 12, 13, 0],
    ]
    assert batches[0]["labels"].tolist() == [
        [-100, 12, 13, -100],
        [-100, 12, 13, -100],
    ]


def test_vlm_empty_eval_padding_keeps_forward_valid_with_vision_features():
    from unsloth_zoo.mlx.utils import create_vlm_batches

    class FakeWorld:
        def rank(self): return 1
        def size(self): return 2

    batches = create_vlm_batches(
        dataset=[{"text": "0"}, {"text": "1"}, {"text": "2"}],
        processor=_VisionFeatureProcessor(),
        config={"image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        dataset_order="sequential",
        comm_group=FakeWorld(),
        distributed_pad_mode="empty",
    )

    empty_batch = batches[1]
    assert empty_batch["input_ids"].tolist()[0] == [101, 200, 102, 0]
    assert empty_batch["attention_mask"].tolist()[0] == [1, 1, 1, 0]
    assert empty_batch["labels"].tolist()[0] == [-100, -100, -100, -100]
    assert empty_batch["pixel_values"].shape[0] == 1
    assert len(empty_batch["image_grid_thw"]) == 1


def test_vlm_streaming_response_mask_skips_fully_masked_rows():
    from unsloth_zoo.mlx.utils import iterate_vlm_training_batches

    class StreamingDataset:
        def __iter__(self):
            return iter([{"text": "bad"}, {"text": "good"}])

    def mask_fn(batch):
        labels = []
        for row in batch["input_ids"]:
            if 10 in row:
                labels.append([-100] * len(row))
            else:
                labels.append([-100, 12, 13, 0])
        return {"labels": labels}

    batches = iterate_vlm_training_batches(
        dataset=StreamingDataset(),
        processor=_ResponseMaskFilteringProcessor(),
        config={},
        batch_size=2,
        max_seq_length=8,
        response_mask_fn=mask_fn,
    )
    batch = next(batches)

    assert batch["input_ids"].tolist() == [[101, 12, 13, 0]]
    assert batch["labels"].tolist() == [[-100, 12, 13, -100]]


def test_vlm_response_mask_formats_each_filtered_row_once():
    from unsloth_zoo.mlx.utils import create_vlm_batches

    calls = []

    def formatting_func(item):
        calls.append(item["text"])
        return {"text": item["text"]}

    def mask_fn(batch):
        return {"labels": [[-100, 12, 13, 0] for _ in batch["input_ids"]]}

    batches = create_vlm_batches(
        dataset=[{"text": "good-1"}, {"text": "good-2"}],
        processor=_ResponseMaskFilteringProcessor(),
        config={},
        batch_size=2,
        max_seq_length=8,
        response_mask_fn=mask_fn,
        formatting_func=formatting_func,
        dataset_order="sequential",
    )

    assert calls == ["good-1", "good-2"]
    assert len(batches) == 1


def test_vlm_filter_caches_only_kept_formatted_rows():
    from unsloth_zoo.mlx.utils import _filter_trainable_vlm_indices

    def formatting_func(item):
        return {"text": item["text"]}

    def mask_fn(batch):
        labels = []
        for row in batch["input_ids"]:
            if 10 in row:
                labels.append([-100] * len(row))
            else:
                labels.append([-100, 12, 13, 0])
        return {"labels": labels}

    kept, removed, formatted_items, _supervision = _filter_trainable_vlm_indices(
        [{"text": "bad"}, {"text": "good"}],
        [0, 1],
        _ResponseMaskFilteringProcessor(),
        {},
        max_seq_length=8,
        image_size=16,
        response_mask_fn=mask_fn,
        formatting_func=formatting_func,
    )

    assert kept == [1]
    assert removed == 1
    assert formatted_items == {1: {"text": "good"}}


def test_vlm_prompt_completion_skips_response_mask_like_cuda():
    from unsloth_zoo.mlx.utils import create_vlm_batches

    def mask_fn(_batch):
        raise AssertionError("CUDA VLM prompt/completion returns before response masking")

    batches = create_vlm_batches(
        dataset=[{"prompt": "prompt", "completion": "completion"}],
        processor=_PromptCompletionProcessor(),
        config={},
        batch_size=1,
        max_seq_length=8,
        response_mask_fn=mask_fn,
        dataset_order="sequential",
    )

    assert batches[0]["labels"].tolist() == [[-100, 101, 102, 103]]


def test_vlm_prompt_completion_honors_completion_only_loss_false():
    from unsloth_zoo.mlx.utils import _collate_vlm_batch

    default_batch = _finalized_collate(
        [{"prompt": "prompt", "completion": "completion"}],
        _PromptCompletionProcessor(),
        max_seq_length=8,
        image_size=16,
    )
    batch = _finalized_collate(
        [{"prompt": "prompt", "completion": "completion"}],
        _PromptCompletionProcessor(),
        max_seq_length=8,
        image_size=16,
        completion_only_loss=False,
    )

    assert default_batch["labels"].tolist() == [[-100, 101, 102, 103]]
    assert batch["labels"].tolist() == [[101, 101, 102, 103]]


def test_vlm_prompt_completion_conversational_uses_cuda_prompt_split():
    from unsloth_zoo.mlx.utils import _collate_vlm_batch

    processor = _ConversationalPromptCompletionProcessor()
    batch = _finalized_collate(
        [{
            "prompt": [{"role": "user", "content": [{"type": "text", "text": "Q"}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": "A"}]}],
        }],
        processor,
        max_seq_length=8,
        image_size=16,
    )

    assert batch["input_ids"].tolist() == [[101, 102, 103]]
    assert batch["labels"].tolist() == [[-100, -100, 103]]


def test_vlm_prompt_completion_prefers_embedded_images_like_cuda():
    from unsloth_zoo.mlx.utils import _collate_vlm_batch

    processor = _ConversationalPromptCompletionProcessor()
    _finalized_collate(
        [{
            "image": Image.new("RGB", (8, 8), "red"),
            "prompt": [{
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.new("RGB", (8, 8), "blue")},
                    {"type": "text", "text": "Q"},
                ],
            }],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": "A"}]}],
        }],
        processor,
        max_seq_length=8,
        image_size=16,
    )

    assert processor.images_seen[0] == [Image.new("RGB", (8, 8), "blue")]


def test_vlm_prompt_completion_uses_top_level_image_for_bare_placeholder():
    from unsloth_zoo.mlx.utils import _extract_vlm_pc_images

    messages = [{"role": "user", "content": [{"type": "image"}]}]
    assert _extract_vlm_pc_images(
        {"image": Image.new("RGB", (8, 8), "red")}, messages, [], image_size=16,
    ) == [Image.new("RGB", (8, 8), "red")]


def test_vlm_collate_passes_studio_top_level_image_to_processor():
    from unsloth_zoo.mlx.utils import _collate_vlm_batch

    processor = _ConversationalPromptCompletionProcessor()
    _collate_vlm_batch(
        [{
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Q"},
                ],
            }],
            "image": Image.new("RGB", (8, 8), "red"),
        }],
        processor,
        max_seq_length=8,
        image_size=16,
    )

    assert processor.images_seen == [[Image.new("RGB", (8, 8), "red")]]


def test_vlm_top_level_images_key_still_wins_over_image_key():
    from unsloth_zoo.mlx.utils import _extract_vlm_images

    assert _extract_vlm_images(
        {"images": [Image.new("RGB", (8, 8), "red")], "image": Image.new("RGB", (8, 8), "blue")},
        [],
        image_size=16,
    ) == [Image.new("RGB", (8, 8), "red")]


def test_vlm_top_level_image_key_requires_bare_image_placeholder():
    from unsloth_zoo.mlx.utils import _extract_vlm_images

    messages = [{"role": "user", "content": [{"type": "text", "text": "Q"}]}]
    assert _extract_vlm_images({"image": "top-level"}, messages, image_size=16) == []
    assert _extract_vlm_images({"image": "top-level"}, [], image_size=16) == []


def test_vlm_top_level_image_key_rejects_mixed_bare_placeholders():
    from unsloth_zoo.mlx.utils import _extract_vlm_images

    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "video"},
        ],
    }]
    with pytest.raises(ValueError, match="image, image_url or video"):
        _extract_vlm_images({"image": "top-level"}, messages, image_size=16)


def test_vlm_image_extraction_raises_process_errors_like_cuda(monkeypatch):
    import unsloth_zoo.vision_utils as vision_utils
    from unsloth_zoo.mlx.utils import _extract_vlm_images

    def fail_process_vision_info(*_args, **_kwargs):
        raise ValueError("bad image")

    monkeypatch.setattr(
        vision_utils,
        "process_vision_info",
        fail_process_vision_info,
    )

    with pytest.raises(ValueError, match="bad image"):
        _extract_vlm_images(
            [{"role": "user", "content": [{"type": "image"}]}],
            [{"role": "user", "content": [{"type": "image"}]}],
            image_size=16,
        )


def test_vlm_prompt_completion_top_level_image_errors_are_suppressed_like_cuda(monkeypatch):
    import unsloth_zoo.vision_utils as vision_utils
    from unsloth_zoo.mlx.utils import _extract_vlm_pc_images

    def fail_process_vision_info(*_args, **_kwargs):
        raise ValueError("bad top-level image")

    monkeypatch.setattr(
        vision_utils,
        "process_vision_info",
        fail_process_vision_info,
    )

    assert _extract_vlm_pc_images({"images": ["bad"]}, [], [], image_size=16) == []


def test_vlm_prompt_completion_top_level_images_use_cuda_process_shape(monkeypatch):
    import unsloth_zoo.vision_utils as vision_utils
    from unsloth_zoo.mlx.utils import _extract_vlm_pc_images

    seen = {}

    def fake_process_vision_info(conversations, **kwargs):
        seen["conversations"] = conversations
        seen["kwargs"] = kwargs
        return [Image.new("RGB", (8, 8), "blue")], None, {"fps": []}

    monkeypatch.setattr(
        vision_utils,
        "process_vision_info",
        fake_process_vision_info,
    )

    assert _extract_vlm_pc_images({"images": [Image.new("RGB", (8, 8), "red")]}, [], [], image_size=16) == [Image.new("RGB", (8, 8), "blue")]
    assert seen == {
        "conversations": [{"image": Image.new("RGB", (8, 8), "red")}],
        "kwargs": {"return_video_kwargs": True, "keep_image_size": True},
    }


def test_vlm_prompt_completion_message_rows_do_not_fallback_to_top_level_images(monkeypatch):
    import unsloth_zoo.vision_utils as vision_utils
    from unsloth_zoo.mlx.utils import _extract_vlm_pc_images

    def fake_process_vision_info(_conversations, **_kwargs):
        return None, None, {"fps": []}

    monkeypatch.setattr(
        vision_utils,
        "process_vision_info",
        fake_process_vision_info,
    )

    assert _extract_vlm_pc_images(
        {"images": ["top-level"]},
        [{"role": "user", "content": [{"type": "text", "text": "Q"}]}],
        [{"role": "assistant", "content": [{"type": "text", "text": "A"}]}],
        image_size=16,
    ) == []


def test_vlm_render_falls_back_to_content_part_templates():
    from unsloth_zoo.mlx.utils import _render_vlm_messages

    class ContentPartProcessor:
        chat_template = "parts"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            assert tokenize is False
            if messages and all(isinstance(part, dict) and "type" in part for part in messages):
                return "parts:" + ",".join(part["type"] for part in messages) + ":" + "".join(part.get("text", "") for part in messages)
            raise ValueError("expected content parts")

    rendered = _render_vlm_messages(
        ContentPartProcessor(),
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q"}]}],
    )

    assert rendered == "parts:image,text:Q"


def test_vlm_render_falls_back_to_text_templates():
    from unsloth_zoo.mlx.utils import _render_vlm_messages

    class TextTemplateProcessor:
        chat_template = "text"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            assert tokenize is False
            if messages and all(isinstance(message.get("content"), str) for message in messages):
                return "|".join(message["content"] for message in messages)
            raise ValueError("expected text content")

    rendered = _render_vlm_messages(
        TextTemplateProcessor(),
        [
            {"role": "user", "content": [{"type": "text", "text": "Q"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "A"}]},
        ],
    )

    assert rendered == "Q|A"


def test_vlm_processor_inputs_flattens_qwen_style_images():
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    class QwenLikeProcessor:
        __module__ = "mlx_vlm.models.qwen3_vl.processing_qwen3_vl"

        def __init__(self):
            self.seen_images = None

        def __call__(self, text, images=None, **_kwargs):
            self.seen_images = images
            return {
                "input_ids": np.ones((len(text), 2), dtype=np.int32),
                "attention_mask": np.ones((len(text), 2), dtype=np.int32),
            }

    processor = QwenLikeProcessor()
    _processor_vlm_inputs(processor, ["a", "b"], [["img0"], ["img1"]], 8)

    assert processor.seen_images == ["img0", "img1"]


def test_vlm_processor_inputs_preserves_nested_image_processors():
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    class PixtralLikeProcessor:
        __module__ = "mlx_vlm.models.pixtral.processing_pixtral"

        def __init__(self):
            self.seen_images = None

        def __call__(self, text, images=None, **_kwargs):
            self.seen_images = images
            return {
                "input_ids": np.ones((len(text), 2), dtype=np.int32),
                "attention_mask": np.ones((len(text), 2), dtype=np.int32),
            }

    processor = PixtralLikeProcessor()
    _processor_vlm_inputs(processor, ["a", "b"], [["img0"], ["img1", "img2"]], 8)

    assert processor.seen_images == [["img0"], ["img1", "img2"]]


@pytest.mark.parametrize(
    "module_name, expected",
    (
        ("mlx_vlm.models.qwen2_5_vl.processing_qwen2_5_vl", ["img0", "img1"]),
        ("mlx_vlm.models.qwen3_5.processing_qwen3_vl", ["img0", "img1"]),
        ("mlx_vlm.models.gemma4.processing_gemma4", ["img0", "img1"]),
        ("mlx_vlm.models.gemma3.processing_gemma3", [["img0"], ["img1"]]),
        ("mlx_vlm.models.idefics3.processing_idefics3", [["img0"], ["img1"]]),
        ("mlx_vlm.models.deepseek_vl_v2.processing_deepsek_vl_v2", [["img0"], ["img1"]]),
        ("mlx_vlm.models.falcon_ocr.processing_falcon_ocr", [["img0"], ["img1"]]),
    ),
)
def test_vlm_processor_inputs_known_arch_image_layouts(module_name, expected):
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    def call(self, text, images=None, **_kwargs):
        self.seen_images = images
        return {
            "input_ids": np.ones((len(text), 2), dtype=np.int32),
            "attention_mask": np.ones((len(text), 2), dtype=np.int32),
        }

    Processor = type("Processor", (), {"__module__": module_name, "__call__": call})
    processor = Processor()
    _processor_vlm_inputs(processor, ["a", "b"], [["img0"], ["img1"]], 8)

    assert processor.seen_images == expected


def test_vlm_resize_int_does_not_upscale_small_images():
    from PIL import Image

    from unsloth_zoo.mlx.utils import _resize_vlm_images

    image = Image.new("RGB", (512, 512))
    resized = _resize_vlm_images([image], 896)

    assert resized[0].size == (512, 512)


def test_vlm_resize_int_downscales_large_images_like_cuda_collator():
    from PIL import Image

    from unsloth_zoo.mlx.utils import _resize_vlm_images

    image = Image.new("RGB", (1024, 512))
    resized = _resize_vlm_images([image], 512)

    assert resized[0].size == (512, 256)


def test_vlm_phone_photo_files_are_turned_upright(tmp_path):
    from unsloth_zoo.mlx.utils import _resize_vlm_images

    photo = Image.new("RGB", (20, 10))
    exif = photo.getexif()
    exif[0x0112] = 6  # rotate by 90 degrees to display, as phones store portrait photos
    path = tmp_path / "photo.jpg"
    photo.save(path, exif = exif)
    for image in (str(path), {"bytes": path.read_bytes(), "path": None}):
        assert _resize_vlm_images([image], 512)[0].size == (10, 20)


def test_vlm_gemma4_images_reach_the_processor_unshrunk():
    """Gemma 4's processor resizes to its soft-token budget (about 768 px square); its nominal 224 `size` used to
    pre-shrink every training image to 224 px before that upsampling."""
    from types import SimpleNamespace

    processing = pytest.importorskip("mlx_vlm.models.gemma4.processing_gemma4")
    from unsloth_zoo.mlx.utils import _resize_vlm_images, _resolve_vlm_image_size

    gemma4 = SimpleNamespace(image_processor=processing.Gemma4ImageProcessor())
    assert gemma4.image_processor.size == {"height": 224, "width": 224}
    size = _resolve_vlm_image_size(None, {"vision_config": {}}, gemma4)
    assert size is None
    assert _resize_vlm_images([Image.new("RGB", (1024, 768))], size)[0].size == (1024, 768)
    sized = SimpleNamespace(image_processor=SimpleNamespace(size={"height": 448, "width": 448}))
    assert _resolve_vlm_image_size(None, {"vision_config": {}}, sized) == 448


def test_vlm_image_size_skips_encoder_tile_size():
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _resolve_vlm_image_size

    inkling2_cfg = {"vision_config": {"native_patch_size": 20, "adapter_merge_size": 2}}
    inkling2_proc = SimpleNamespace(image_processor=SimpleNamespace(size={"height": 40, "width": 40}))
    assert _resolve_vlm_image_size(None, inkling2_cfg, inkling2_proc) == 512
    sub_tile_proc = SimpleNamespace(image_processor=SimpleNamespace(size={"height": 20, "width": 20}))
    assert _resolve_vlm_image_size(None, inkling2_cfg, sub_tile_proc) == 512

    inkling1_cfg = SimpleNamespace(vision_config=SimpleNamespace(patch_size=40))
    inkling1_proc = SimpleNamespace(
        image_processor=SimpleNamespace(size={"height": 40, "width": 40}, patch_size=40)
    )
    assert _resolve_vlm_image_size(None, inkling1_cfg, inkling1_proc) == 512

    ip_only_proc = SimpleNamespace(image_processor=SimpleNamespace(size=40, patch_size=40))
    assert _resolve_vlm_image_size(None, {"vision_config": {}}, ip_only_proc) == 512

    small_cfg = {"vision_config": {"patch_size": 14, "spatial_merge_size": 2}}
    tile_merged_proc = SimpleNamespace(image_processor=SimpleNamespace(size={"height": 28, "width": 28}))
    assert _resolve_vlm_image_size(None, small_cfg, tile_merged_proc) == 512
    small_proc = SimpleNamespace(image_processor=SimpleNamespace(size={"height": 224, "width": 224}))
    assert _resolve_vlm_image_size(None, small_cfg, small_proc) == 224


def test_vlm_processor_inputs_retries_duplicate_add_special_tokens():
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    class PaddleLikeProcessor:
        __module__ = "mlx_vlm.models.paddleocr_vl.processing_paddleocr_vl"

        def __init__(self):
            self.calls = []

        def __call__(self, text, images=None, **kwargs):
            self.calls.append(dict(kwargs))
            if "add_special_tokens" in kwargs:
                raise TypeError(
                    "got multiple values for keyword argument 'add_special_tokens'"
                )
            return {
                "input_ids": np.ones((len(text), 2), dtype=np.int32),
                "attention_mask": np.ones((len(text), 2), dtype=np.int32),
            }

    processor = PaddleLikeProcessor()
    _processor_vlm_inputs(processor, ["a"], [["img0"]], 8)

    assert "add_special_tokens" in processor.calls[0]
    assert "add_special_tokens" not in processor.calls[1]


def test_vlm_processor_inputs_skip_truncation_a_processor_does_not_take():
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    # A closed signature with no truncation keywords, as LFM3-Audio's processor.
    class ClosedSignatureProcessor:
        def __init__(self):
            self.calls = []

        def __call__(self, text, images=None, padding=False, return_tensors=None):
            self.calls.append({"padding": padding, "return_tensors": return_tensors})
            return {
                "input_ids": np.ones((len(text), 2), dtype=np.int32),
                "attention_mask": np.ones((len(text), 2), dtype=np.int32),
            }

    processor = ClosedSignatureProcessor()
    _processor_vlm_inputs(processor, ["a"], [["img0"]], 8)

    # One call, keeping the keywords the processor does take.
    assert processor.calls == [{"padding": True, "return_tensors": "np"}]


def test_vlm_processor_inputs_retry_only_exact_pytorch_output_error():
    import torch

    from unsloth_zoo.mlx.utils import _call_vlm_processor

    class Batch(dict):
        pass

    calls = []
    def pytorch_only(*_args, return_tensors=None, **_kwargs):
        calls.append(return_tensors)
        if return_tensors != "pt":
            raise ValueError("Only returning PyTorch tensors is currently supported.")
        return Batch({
            "ids": torch.tensor([[1, 2]], dtype=torch.int64),
            "nested": [torch.tensor([1.5], dtype=torch.float16), ("meta",)],
        })

    converted = _call_vlm_processor(
        pytorch_only, (), {"return_tensors": "np"}
    )
    assert calls == ["np", "pt"] and isinstance(converted, Batch)
    assert converted["ids"].dtype == np.int64
    assert converted["nested"][0].dtype == np.float16
    assert converted["nested"][1] == ("meta",)

    converted = _call_vlm_processor(
        pytorch_only, (), {"return_tensors": "mlx"}
    )
    # A sibling module can swap the util's mx for a simulation stub whose array is a factory, not a type.
    from unsloth_zoo.mlx import utils as mlx_utils

    if "mlx_simulation" not in str(getattr(mlx_utils.mx, "__file__", "")):
        assert isinstance(converted["ids"], mx.array)
        assert converted["ids"].dtype == mx.int64

    native, native_calls = object(), []
    assert _call_vlm_processor(lambda **kw: native_calls.append(kw["return_tensors"]) or native, (), {"return_tensors": "np"}) is native
    assert native_calls == ["np"]
    unrelated = ValueError("unrelated")
    with pytest.raises(ValueError) as raised:
        _call_vlm_processor(lambda **_kwargs: (_ for _ in ()).throw(unrelated), (), {"return_tensors": "np"})
    assert raised.value is unrelated


def test_vlm_processor_multimodal_token_type_ownership():
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs
    def call(self, text, **kwargs):
        self.request = kwargs.get("return_mm_token_type_ids")
        output = {"input_ids": np.ones((len(text), 2))}
        if self.native_types or self.request is True:
            output["token_type_ids"] = np.zeros((len(text), 2))
        return output
    def processor(model, name="Processor", base=object, native_types=False, inherit_call=False):
        attrs = {"__module__": f"mlx_vlm.models.{model}.processing", "native_types": native_types}
        if not inherit_call:
            attrs["__call__"] = call
        return type(name, (base,), attrs)()
    gemma3n = processor("gemma3n", "Gemma3nProcessor", native_types=True)
    relocated = processor("custom", "CustomGemma3nProcessor", type(gemma3n), True, True)
    owners = [processor("gemma3", "Gemma3NextProcessor")]
    for model in ("gemma3", "gemma4", "qwen3_vl", "qwen3_5"):
        native = processor(model)
        owners.extend((native, processor("custom", f"Custom{model}Processor", type(native), inherit_call=True)))
    owners.append(processor("custom", "Gemma3nFlagProcessor", type(gemma3n)))
    owners.append(processor("custom", "Gemma3nProcessor", type(gemma3n)))
    for candidate in owners:
        assert "token_type_ids" in _processor_vlm_inputs(candidate, ["x"], [[]], 8) and candidate.request is True
    for candidate in (gemma3n, relocated):
        assert "token_type_ids" in _processor_vlm_inputs(candidate, ["x"], [[]], 8) and candidate.request is None


def test_deepseek_ocr_loader_patches_removed_llama_flash_attention(monkeypatch):
    import sys
    import types

    from unsloth_zoo.mlx.loader import _patch_deepseek_ocr_transformers_import_compat

    llama_module = types.SimpleNamespace(LlamaAttention=object)
    package = types.ModuleType("transformers.models.llama")
    package.modeling_llama = llama_module
    monkeypatch.setitem(sys.modules, "transformers.models.llama", package)
    import transformers.utils.import_utils as import_utils
    monkeypatch.delattr(import_utils, "is_torch_fx_available", raising=False)

    _patch_deepseek_ocr_transformers_import_compat("deepseekocr")

    assert llama_module.LlamaFlashAttention2 is llama_module.LlamaAttention
    assert import_utils.is_torch_fx_available() is False


def test_deepseek_ocr_loader_patch_tolerates_torch_free_transformers(monkeypatch):
    import sys
    import types

    from unsloth_zoo.mlx.loader import _patch_deepseek_ocr_transformers_import_compat

    class TorchFreeLlama(types.ModuleType):
        def __getattr__(self, name):
            raise ImportError(f"{name} requires the PyTorch library")

    package = types.ModuleType("transformers.models.llama")
    package.modeling_llama = TorchFreeLlama("transformers.models.llama.modeling_llama")
    monkeypatch.setitem(sys.modules, "transformers.models.llama", package)
    import transformers.utils.import_utils as import_utils
    monkeypatch.delattr(import_utils, "is_torch_fx_available", raising=False)

    _patch_deepseek_ocr_transformers_import_compat("deepseek_vl_v2")

    assert import_utils.is_torch_fx_available() is False


def test_mlx_vlm_loads_install_the_torch_free_image_processor_lookup():
    from unsloth_zoo.mlx import loader

    source = inspect.getsource(loader.FastMLXModel.from_pretrained)
    patch = source.index("_patch_torch_free_image_processor_lookup()")
    assert patch < source.index("if want_runtime_quant:\n                print(")


def test_torch_free_image_processor_lookup_resolves_mis_tagged_pil_class(monkeypatch):
    import sys
    import types

    from transformers.models.auto import image_processing_auto
    from transformers.utils.import_utils import DummyObject

    from unsloth_zoo.mlx.loader import _patch_torch_free_image_processor_lookup

    class Placeholder(metaclass=DummyObject):
        _backends = ["torch", "torchvision"]

    pil_class = type("FakeVlmImageProcessorPil", (), {})
    kept = type("KeptImageProcessorPil", (), {})
    package = types.ModuleType("transformers.models.fakevlm")
    package._class_to_module = {"FakeVlmImageProcessorPil": "image_processing_pil_fakevlm"}
    submodule = types.ModuleType("transformers.models.fakevlm.image_processing_pil_fakevlm")
    submodule.FakeVlmImageProcessorPil = pil_class
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, submodule.__name__, submodule)
    monkeypatch.setitem(
        vars(image_processing_auto)["IMAGE_PROCESSOR_MAPPING_NAMES"],
        "fakevlm",
        {"torchvision": "FakeVlmImageProcessor", "pil": "FakeVlmImageProcessorPil"},
    )
    # Transformers 4 shape: a (slow, fast) tuple, which the lookup must step over.
    monkeypatch.setitem(
        vars(image_processing_auto)["IMAGE_PROCESSOR_MAPPING_NAMES"],
        "oldvlm",
        ("OldVlmImageProcessor", "OldVlmImageProcessorFast"),
    )
    resolved = {"FakeVlmImageProcessorPil": Placeholder, "FakeVlmImageProcessor": Placeholder, "KeptImageProcessorPil": kept}
    monkeypatch.setattr(image_processing_auto, "get_image_processor_class_from_name", resolved.get)

    _patch_torch_free_image_processor_lookup()
    lookup = image_processing_auto.get_image_processor_class_from_name
    _patch_torch_free_image_processor_lookup()

    assert image_processing_auto.get_image_processor_class_from_name is lookup
    assert lookup("FakeVlmImageProcessorPil") is pil_class
    assert lookup("FakeVlmImageProcessor") is Placeholder
    assert lookup("KeptImageProcessorPil") is kept
    assert lookup("Missing") is None


def test_torch_free_image_processor_lookup_ignores_lazy_placeholder_attribute(monkeypatch):
    import transformers.models.auto as auto_package
    from transformers.models.auto import image_processing_auto
    from transformers.utils.import_utils import DummyObject

    from unsloth_zoo.mlx.loader import _patch_torch_free_image_processor_lookup

    # Torch-free, the package attribute is a placeholder until the real submodule is imported.
    class Placeholder(metaclass=DummyObject):
        _backends = ["torch", "torchvision"]

    monkeypatch.setattr(auto_package, "image_processing_auto", Placeholder)
    monkeypatch.setattr(
        image_processing_auto,
        "get_image_processor_class_from_name",
        image_processing_auto.get_image_processor_class_from_name,
    )

    _patch_torch_free_image_processor_lookup()

    assert image_processing_auto.get_image_processor_class_from_name._unsloth_torch_free


def test_deepseek_rendering_repairs_missing_image_token():
    from unsloth_zoo.mlx.utils import _render_vlm_messages

    class DeepseekProcessor:
        __module__ = "mlx_vlm.models.deepseekocr.processing_deepseekocr"
        image_token = "<image>"
        chat_template = "deepseek"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "".join(part.get("text", "") for m in messages for part in m["content"])

    text = _render_vlm_messages(
        DeepseekProcessor(),
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "question"}]}],
    )

    assert text == "<image>question"


def test_token_expansion_masks_inserted_label_positions():
    from unsloth_zoo.mlx.utils import _expand_token_runs

    input_ids = mx.array([[1, 200, 3, 0]], dtype=mx.int32)
    attention_mask = mx.array([[1, 1, 1, 0]], dtype=mx.int32)
    labels = mx.array([[1, -100, 3, -100]], dtype=mx.int32)

    expanded_ids, expanded_mask, expanded_labels = _expand_token_runs(
        input_ids=input_ids,
        attention_mask=attention_mask,
        replacements_by_batch=(((1, 2, 200, 3),),),
        labels=labels,
    )

    assert expanded_ids.tolist() == [[1, 200, 200, 200, 3, 0]]
    assert expanded_mask.tolist() == [[1, 1, 1, 1, 1, 0]]
    assert expanded_labels.tolist() == [[1, -100, -100, -100, 3, -100]]


def test_mlx_trainer_does_not_attach_processor_for_loss_masking():
    trainer_source = (
        Path(__file__).resolve().parents[1]
        / "unsloth_zoo"
        / "mlx"
        / "trainer.py"
    ).read_text()

    assert "self.model._processor =" not in trainer_source
    assert "_get_vlm_ignore_token_ids(" in trainer_source


def test_text_only_vlm_wrapper_uses_text_training_path():
    from unsloth_zoo.mlx.utils import _is_vlm_model

    class TextOnlyVLMWrapper:
        _is_vlm_model = True
        _unsloth_text_only_vlm = True
        language_model = object()
        vision_tower = object()

    assert _is_vlm_model(TextOnlyVLMWrapper()) is False


_VLM_CONFIG = {"model_type": "fake_vlm", "vision_config": {"hidden_size": 8}}


def _skip_unless_mlx_vlm_ships(model_type):
    """Asking the resolver would turn its own regressions into skips."""
    import pkgutil

    import mlx_vlm.models

    shipped = {module.name for module in pkgutil.iter_modules(mlx_vlm.models.__path__)}
    if model_type not in shipped:
        pytest.skip(f"installed mlx-vlm does not ship {model_type}")


class _VLMOnlyClass:
    """Stands in for a class only mlx-vlm ships; routing never calls it."""


def _route_text_only(monkeypatch, *, mlx_lm_class, vlm_class, config=_VLM_CONFIG):
    from unsloth_zoo.mlx import loader

    monkeypatch.setattr(loader, "_get_mlx_lm_model_class", lambda _t: mlx_lm_class)
    monkeypatch.setattr(loader, "_resolve_mlx_vlm_model_class", lambda _t: vlm_class)
    return loader._prefer_vlm_loader_for_text(config, config["model_type"])


class _StripSanitizeModel:
    def sanitize(self, weights):
        return {k: v for k, v in weights.items() if not k.startswith("vision_tower")}


class _PlainModel:
    def sanitize(self, weights):
        return weights


@pytest.mark.parametrize(
    "model_type",
    ["qwen4_exp", "glm5_next", "lfm2_vl", "mage_vl"],
)
def test_vlm_only_families_reach_the_text_path_without_being_listed(model_type):
    """Against the installed packages rather than a monkeypatched resolver."""
    from unsloth_zoo.mlx import loader

    _skip_unless_mlx_vlm_ships(model_type)
    config = {"model_type": model_type, "vision_config": {"hidden_size": 8}}
    assert loader._get_mlx_lm_model_class(model_type) is None
    assert loader._prefer_vlm_loader_for_text(config, model_type) is True


def test_a_capitalised_model_type_routes_like_its_lowercase_spelling():
    """mlx-vlm lower-cases before it remaps, so a `Muse_Glimmer` config loads."""
    from unsloth_zoo.mlx import loader

    _skip_unless_mlx_vlm_ships("muse_glimmer")

    def route(model_type):
        config = {"model_type": model_type, "vision_config": {"hidden_size": 8}}
        return loader._prefer_vlm_loader_for_text(config, model_type)

    assert route("Muse_Glimmer") is route("muse_glimmer") is True


@pytest.mark.parametrize("alias, target", [("qwen2_5_vl", "qwen2_vl"), ("llava", "mistral3")])
def test_an_aliased_model_type_loads_like_the_architecture_it_aliases(alias, target):
    """mlx_lm remaps before it imports, so both spellings must decide alike."""
    from unsloth_zoo.mlx import loader

    assert loader._get_mlx_lm_model_class(alias) is loader._get_mlx_lm_model_class(target)

    def route(model_type):
        config = {"model_type": model_type, "vision_config": {"hidden_size": 8}}
        return loader._prefer_vlm_loader_for_text(config, model_type)

    assert route(alias) == route(target)


def _causal_logits(input_ids, vocab=7):
    running = mx.cumsum(input_ids.astype(mx.float32), axis=1)
    return mx.repeat(running[:, :, None], vocab, axis=2)


def _sees_everything(values):
    """What bidirectional attention looks like from outside."""
    everything = values.astype(mx.float32).sum(axis=1, keepdims=True)
    return mx.repeat(mx.broadcast_to(everything, values.shape)[:, :, None], 5, axis=2)


class _PooledOutput:
    """Shaped like mlx-vlm's pooled wrappers: no `logits` at all."""
    text_embeds = "embeddings"


@pytest.mark.parametrize(
    "call, expected",
    [
        pytest.param(
            lambda self, ids: (_ for _ in ()).throw(ValueError("You have to specify pixel_values")),
            "cannot be fine-tuned on text alone",
            id="demands pixels it was not given",
        ),
        pytest.param(
            lambda self, ids: mx.zeros((1, ids.shape[1] + 3, 7)),
            "not a causal language model",
            id="answers a different sequence length",
        ),
        pytest.param(
            lambda self, ids: _PooledOutput(),
            "cannot be fine-tuned on text alone",
            id="returns pooled embeddings",
        ),
        pytest.param(
            lambda self, ids, a, b, c, d: _causal_logits(ids),
            "cannot be fine-tuned on text alone",
            id="demands more modalities than the path can invent",
        ),
        pytest.param(
            lambda self, ids: _sees_everything(ids),
            "attends bidirectionally",
            id="sees the whole sequence",
        ),
        pytest.param(
            lambda self, ids: _sees_everything(mx.maximum(ids, 4)),
            "attends bidirectionally",
            id="sees it only above the ids that share an embedding row",
        ),
        pytest.param(
            lambda self, ids: mx.repeat(
                mx.broadcast_to(1.0 + ids[:, -1:].astype(mx.float32) * 1e-6, ids.shape)[:, :, None], 5, axis=2),
            "attends bidirectionally",
            id="leaks far below any numerical tolerance",
        ),
        pytest.param(
            lambda self, ids: mx.zeros((*ids.shape, 5)),
            "answered every probe identically",
            id="no probe can move it",
        ),
    ],
)
def test_a_wrapper_that_cannot_be_trained_on_text_is_refused_by_name(call, expected):
    """Only running one tells these apart, and the refusal has to name it."""
    from unsloth_zoo.mlx import loader

    cls = type("Wrapper", (), {"__call__": call})
    try:
        with pytest.raises(ValueError, match=expected) as raised:
            loader._verify_text_only_wrapper(cls(), "fake_vlm")
    finally:
        loader._TEXT_ONLY_CALL_PATCHED.discard(cls)
    assert "fake_vlm" in str(raised.value)


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda self, ids: _causal_logits(ids), id="plain causal"),
        pytest.param(
            lambda self, ids: _causal_logits(mx.where(ids < 4, ids // 2, ids)),
            id="two probe pairs cannot move it",
        ),
    ],
)
def test_a_causal_wrapper_is_accepted_and_left_unpatched(call):
    """The second ties ids 0/1 and 2/3, so only the wider pairs settle it."""
    from unsloth_zoo.mlx import loader

    cls = type("Wrapper", (), {"__call__": call})
    original, model = cls.__call__, cls()
    loader._mark_text_only_vlm(model, "fake_vlm")
    assert model._unsloth_text_only_vlm is True
    assert cls.__call__ is original


def test_the_text_only_path_flags_the_model_makes_it_callable_and_checks_it():
    """Checked but not bound, or bound but not flagged, fails on the first step."""
    from unsloth_zoo.mlx import loader

    class Wrapper:
        def __call__(self, input_ids, pixel_values, mask):
            return _causal_logits(input_ids)

    model = Wrapper()
    try:
        loader._mark_text_only_vlm(model, "fake_vlm")
        assert model._unsloth_text_only_vlm is True
        assert model(mx.ones((1, 2), dtype=mx.int32)).shape == (1, 2, 7)
    finally:
        loader._TEXT_ONLY_CALL_PATCHED.discard(Wrapper)


def test_a_refused_wrapper_leaves_the_process_as_it_found_it():
    """A class patch would outlive the refusal and reach the next load."""
    from unsloth_zoo.mlx import loader

    class Bidirectional:
        def __call__(self, input_ids, pixel_values):
            return _sees_everything(input_ids)

    original, model = Bidirectional.__call__, Bidirectional()
    try:
        with pytest.raises(ValueError, match="attends bidirectionally"):
            loader._mark_text_only_vlm(model, "fake_vlm")
    finally:
        loader._TEXT_ONLY_CALL_PATCHED.discard(Bidirectional)

    assert Bidirectional.__call__ is original
    assert not hasattr(model, "_unsloth_text_only_vlm")


def test_a_wrapper_bound_for_text_still_takes_its_modalities_by_name():
    """The image path names `pixel_values`; that must not become a duplicate."""
    from unsloth_zoo.mlx import loader

    class Wrapper:
        def __call__(self, input_ids, pixel_values, mask=None):
            if pixel_values is None:
                return _causal_logits(input_ids)
            return pixel_values, mask

    model = Wrapper()
    ids = mx.ones((1, 2), dtype=mx.int32)
    try:
        loader._mark_text_only_vlm(model, "fake_vlm")
        assert model(ids).shape == (1, 2, 7)
        assert model(ids, pixel_values="pixels", mask="mask") == ("pixels", "mask")
    finally:
        loader._TEXT_ONLY_CALL_PATCHED.discard(Wrapper)


def test_a_wrapper_whose_signature_hides_what_it_demands_is_still_called():
    """`_install_paligemma_causal_mask` rewrites `__call__` as `(*args, **kwargs)`."""
    from unsloth_zoo.mlx import loader

    class Wrapper:
        def _forward(self, input_ids, pixel_values, mask=None):
            return _causal_logits(input_ids)

        def __call__(self, *args, **kwargs):
            return self._forward(*args, **kwargs)

    assert str(inspect.signature(Wrapper.__call__)) == "(self, *args, **kwargs)"

    model = Wrapper()
    try:
        loader._mark_text_only_vlm(model, "fake_vlm")
        assert model(mx.ones((1, 2), dtype=mx.int32)).shape == (1, 2, 7)
    finally:
        loader._TEXT_ONLY_CALL_PATCHED.discard(Wrapper)


class _ToyVLM(nn.Module):
    def __init__(self, text_reads_tower=False, tie_projector=False):
        super().__init__()
        self.language_model = nn.Embedding(16, 7)
        self.vision_tower = [nn.Linear(64, 64), nn.Linear(64, 64)]
        self.multi_modal_projector = self.language_model if tie_projector else nn.Linear(64, 7)
        self.text_reads_tower = text_reads_tower

    def get_input_embeddings(self, input_ids=None, pixel_values=None):
        if self.text_reads_tower:
            self.vision_tower[0].weight.sum()
        return self.language_model(input_ids)

    def __call__(self, input_ids):
        return self.language_model(input_ids).cumsum(axis=1)


@pytest.mark.parametrize(
    "text_reads_tower,tie_projector,released",
    [
        pytest.param(False, False, ("vision_tower", "multi_modal_projector"), id="frees the tower and projector"),
        pytest.param(False, True, ("vision_tower",), id="keeps a module the language model shares"),
        pytest.param(True, False, (), id="keeps everything the text path still reads"),
    ],
)
def test_releasing_vision_weights_frees_only_what_text_never_reads(text_reads_tower, tie_projector, released):
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx import loader

    model = _ToyVLM(text_reads_tower, tie_projector)
    model._unsloth_supports_images = True
    ids = mx.array([[1, 2, 3]])
    before = model(ids)
    sizes = {n: sum(v.nbytes for _, v in tree_flatten(p)) for n, p in model.parameters().items()}
    freed = loader.release_vision_weights(model)
    assert freed == sum(sizes[name] for name in released)
    assert all(name not in model for name in released)
    assert all(name in model for name in sizes if name not in released)
    assert mx.array_equal(model(ids), before).item()
    assert model._unsloth_supports_images is not bool(released)


def test_released_vision_keeps_audio_and_refuses_a_whole_save():
    from unsloth_zoo.mlx import loader

    from unsloth_zoo.mlx import utils

    model = _ToyVLM()
    model.audio_tower = nn.Linear(64, 64)
    model.sound_encoder = nn.Linear(64, 64)
    assert loader.release_vision_weights(model) > 0
    assert "audio_tower" in model and "sound_encoder" in model and "vision_tower" not in model
    with pytest.raises(ValueError, match="drop_vision_weights"):
        utils.save_merged_model(model, None, "unused")
    with pytest.raises(ValueError, match="drop_vision_weights"):
        loader._mlx_save_pretrained_merged(model, "unused", types.SimpleNamespace())
    with pytest.raises(ValueError, match="drop_vision_weights"):
        loader._mlx_save_pretrained_gguf(model, "unused")
    model._unsloth_full_finetuning = True
    with pytest.raises(ValueError, match="drop_vision_weights"):
        loader.FastMLXModel.get_peft_model(model)


@pytest.mark.parametrize("flag", ["train_vision", "finetune_vision_layers", "train_projector"])
def test_released_vision_refuses_vision_lora(flag):
    from unsloth_zoo.mlx import loader

    model = _ToyVLM()
    assert loader.release_vision_weights(model) > 0
    with pytest.raises(ValueError, match=f"{flag}=True.*drop_vision_weights"):
        loader.FastMLXModel.get_peft_model(model, **{flag: True})


def test_released_vision_adapter_keeps_the_full_base_quantization_map():
    from unsloth_zoo.mlx import loader, utils

    def quantized_vlm():
        model = _ToyVLM()
        model.language_model = nn.QuantizedEmbedding(16, 64, group_size=64, bits=4)
        model.vision_tower[1] = nn.QuantizedLinear(64, 64, group_size=64, bits=8)
        return model

    kept, dropped = quantized_vlm(), quantized_vlm()
    packed = {"vision_tower.0": {"bits": 8, "group_size": 32, "mode": "mxfp8"}}
    kept._config = {"quantization": packed}
    dropped._unsloth_packed_quantization = packed
    assert loader.release_vision_weights(dropped) > 0
    kept_map = utils._enrich_mlx_adapter_config(kept, {})["base_resolved_quantization_map"]
    saved = utils._enrich_mlx_adapter_config(dropped, {})
    assert saved["base_resolved_quantization_map"] == kept_map
    assert kept_map["vision_tower.1"]["bits"] == 8 and kept_map["vision_tower.0"]["mode"] == "mxfp8"
    for base in (kept, dropped):
        loader._validate_mlx_adapter_base(base, saved)
    loader._validate_mlx_adapter_base(dropped, {"base_resolved_quantization_map": kept_map})


def test_released_vision_saves_lora_adapters(tmp_path):
    import json
    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx import loader, utils

    model = _ToyVLM()
    assert loader.release_vision_weights(model) > 0
    model.head = LoRALinear.from_base(nn.Linear(7, 7), r=2)
    utils.save_lora_adapters(model, tmp_path, adapter_config={"fine_tune_type": "lora"})
    assert "head.lora_a" in mx.load(str(tmp_path / "adapters.safetensors"))
    assert json.loads((tmp_path / "adapter_config.json").read_text())["fine_tune_type"] == "lora"
    tokenizer = types.SimpleNamespace(save_pretrained=lambda path: None)
    loader._mlx_save_pretrained_merged(model, tmp_path / "via_merged", tokenizer, save_method="lora")
    assert (tmp_path / "via_merged" / "adapters.safetensors").exists()


@pytest.mark.parametrize("state", ["vision LoRA", "frozen reloaded projector", "trained projector"])
def test_released_adapter_state_refuses_an_adapter_save(tmp_path, state):
    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx import loader, utils

    model = _ToyVLM()
    if state == "vision LoRA":
        model.vision_tower[0] = LoRALinear.from_base(model.vision_tower[0], r=2)
    elif state == "frozen reloaded projector":
        model._unsloth_reloaded_parameter_keys = {"multi_modal_projector.weight"}
        model.freeze()
    else:
        from mlx_lm.tuner.lora import LoRAEmbedding

        model.language_model = LoRAEmbedding.from_base(model.language_model, r=2)
        model.freeze()
        model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
        model.multi_modal_projector.unfreeze()
    assert loader.release_vision_weights(model) > 0
    model.head = LoRALinear.from_base(nn.Linear(7, 7), r=2)
    for save in (utils.save_lora_adapters, utils.save_trainable_adapters):
        with pytest.raises(ValueError, match="adapter state trained on them"):
            save(model, tmp_path)


_DETACHED_QUANT_OVERRIDES = {
    "none": None,
    "selects": lambda path, module: path.endswith("1"),
    "dict": lambda path, module: {"bits": 8, "mode": "mxfp8"} if path.endswith("2") else True,
    "input, no width": lambda path, module: {"mode": "nvfp4", "quantize_input": True} if path.endswith("0") else True,
    "input, width": lambda path, module: (
        {"mode": "nvfp4", "bits": 4, "group_size": 16, "quantize_input": True} if path.endswith("0") else True
    ),
}


@pytest.mark.parametrize("mode", ["affine", "nf4_dense"])
@pytest.mark.parametrize("override", list(_DETACHED_QUANT_OVERRIDES))
def test_detached_quantization_record_matches_a_kept_load(mode, override):
    from unsloth_zoo.mlx import loader

    def build():
        model = _ToyVLM()
        model.tts = nn.Sequential(
            nn.Linear(128, 128, bias=False), nn.Linear(64, 64), nn.Linear(256, 64, bias=False),
            nn.Linear(48, 64), nn.LayerNorm(64),
        )
        return model

    spec = loader._MLXQuantizationSpec(enabled=True, bits=2 if mode == "nf4_dense" else 4, group_size=64, mode=mode)
    predicate = _DETACHED_QUANT_OVERRIDES[override]
    kept, dropped = build(), build()
    kept, _ = loader._apply_mlx_quantization(kept, {}, spec, is_vlm=True, user_predicate=predicate)
    kept_map = {
        path: entry for path, entry in loader._effective_mlx_quantization_map(kept).items() if path.startswith("tts")
    }
    detached = loader._detach_vision_modules(dropped)
    mx.random.seed(0)
    loader._record_detached_quantization(dropped, detached, spec, predicate)
    drawn = mx.random.uniform(shape=(2,))
    mx.random.seed(0)
    assert mx.array_equal(drawn, mx.random.uniform(shape=(2,))).item()
    assert [type(layer) for layer in detached["tts"].layers] == [type(layer) for layer in build().tts.layers]
    assert loader._settle_detached_vision(dropped, detached) > 0
    assert kept_map
    assert dropped._unsloth_released_quantization_map == kept_map



def test_detached_quantization_record_skips_a_weight_its_module_reads():
    from unsloth_zoo.mlx import loader

    class _Speech(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj, self.out = nn.Linear(64, 64), nn.Linear(64, 64)

        def __call__(self, x):
            return self.out(x)[: self.proj.weight.shape[0]]

    def build():
        model = _ToyVLM()
        model.tts = _Speech()
        return model

    spec = loader._MLXQuantizationSpec(enabled=True, bits=4, group_size=64, mode="affine")
    kept, dropped = build(), build()
    kept, _ = loader._apply_mlx_quantization(kept, {}, spec, is_vlm=True)
    kept_map = {
        path: entry for path, entry in loader._effective_mlx_quantization_map(kept).items() if path.startswith("tts")
    }
    detached = loader._detach_vision_modules(dropped)
    loader._record_detached_quantization(dropped, detached, spec, None)
    assert loader._settle_detached_vision(dropped, detached) > 0
    assert list(kept_map) == ["tts.out"]
    assert dropped._unsloth_released_quantization_map == kept_map


@pytest.mark.parametrize("mode", ["affine", "nf4_dense"])
@pytest.mark.parametrize("override", ["none", "selects"])
def test_detached_quantization_record_matches_a_forced_requantize(mode, override):
    from unsloth_zoo.mlx import loader

    def build():
        model = _ToyVLM()
        model.tts = nn.Sequential(
            nn.QuantizedLinear(128, 64, group_size=64, bits=8), nn.QuantizedLinear(256, 64, group_size=32, bits=4),
            nn.Linear(64, 64),
        )
        return model

    packed = {"tts.layers.0": {"bits": 8, "group_size": 64}, "tts.layers.1": {"bits": 4, "group_size": 32}}
    spec = loader._MLXQuantizationSpec(
        enabled=True, bits=2 if mode == "nf4_dense" else 4, group_size=64, mode=mode, force_requantize=True,
    )
    predicate = _DETACHED_QUANT_OVERRIDES[override]
    kept, dropped = build(), build()
    kept, _ = loader._apply_mlx_quantization(kept, {"quantization": dict(packed)}, spec, is_vlm=True, user_predicate=predicate)
    kept_map = {
        path: entry for path, entry in loader._effective_mlx_quantization_map(kept).items() if path.startswith("tts")
    }
    dropped._unsloth_packed_quantization = packed
    detached = loader._detach_vision_modules(dropped)
    loader._record_detached_quantization(dropped, detached, spec, predicate)
    assert [type(layer) for layer in detached["tts"].layers] == [type(layer) for layer in build().tts.layers]
    assert loader._settle_detached_vision(dropped, detached) > 0
    released = {path: entry for path, entry in dropped._unsloth_released_quantization_map.items() if path.startswith("tts")}
    assert loader._normalize_quantization_map(released) == loader._normalize_quantization_map(kept_map)


def test_vision_kept_for_text_gets_the_load_dtype():
    from unsloth_zoo.mlx import loader

    model = _ToyVLM(text_reads_tower=True)
    detached = loader._detach_vision_modules(model)
    loader._convert_mlx_dtype(model, mx.bfloat16)
    assert loader._settle_detached_vision(model, detached, mx.bfloat16) == 0
    assert model.vision_tower[0].weight.dtype == mx.bfloat16
    assert model.multi_modal_projector.weight.dtype == mx.bfloat16


def test_a_failed_drop_leaves_disk_backed_tables_unread(monkeypatch):
    from unsloth_zoo.mlx import loader

    model = _ToyVLM(text_reads_tower=True)
    detached = loader._detach_vision_modules(model)
    evaluated = []
    monkeypatch.setattr(loader, "_resident_parameters", lambda m: evaluated.append(m) or [])
    assert loader._settle_detached_vision(model, detached) == 0
    assert evaluated == [model]


def test_a_released_model_skips_legacy_image_binding():
    from types import SimpleNamespace
    from mlx_vlm.models.base import BaseImageProcessor
    from unsloth_zoo.mlx import loader, utils

    class Legacy(BaseImageProcessor):
        def preprocess(self, images):
            raise AssertionError("probed a released tower")

    class LegacyVLM(_ToyVLM):
        def _prepare_inputs_for_multimodal(self, image_features, inputs_embeds, input_ids):
            return inputs_embeds

    model = LegacyVLM()
    model.config = SimpleNamespace(image_token_index=5)
    model._unsloth_supports_images = True
    assert loader.release_vision_weights(model) > 0
    utils.bind_legacy_image_processor(model, SimpleNamespace(image_processor=Legacy()))


def test_the_check_leaves_no_state_behind_for_the_first_training_batch():
    """qwen2_vl reuses a cached `_position_ids` without checking it still fits."""
    from unsloth_zoo.mlx import loader

    class Cacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = mx.ones((4, 5))
            self._position_ids = None

        def __call__(self, input_ids):
            self._position_ids = mx.arange(input_ids.shape[1])
            return _causal_logits(input_ids, vocab=5)

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = Cacher()

        def __call__(self, input_ids):
            return self.language_model(input_ids)

    model = Wrapper()
    weight = model.language_model.weight
    loader._verify_text_only_wrapper(model, "fake_vlm")

    assert model.language_model._position_ids is None
    assert model.language_model.weight is weight


def _loaded_wrapper(**flags):
    from unsloth_zoo.mlx.loader import _finish_load

    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.embed = nn.Linear(2, 2)
    model.vision_tower = nn.Linear(2, 2)
    model.audio_tower = _AudioAttention()
    model.embed_audio = nn.Module()
    model.embed_audio.proj = nn.Linear(2, 2)
    model.embed_audio.tied = model.language_model.embed
    model.image_newline = mx.zeros((2,))
    for name, value in flags.items():
        setattr(model, name, value)
    _finish_load(model, None)
    return model


def _ids(tree):
    from mlx.utils import tree_flatten

    return {id(value) for _, value in tree_flatten(tree)}


def test_a_text_only_full_finetune_trains_only_the_language_model():
    model = _loaded_wrapper(_unsloth_full_finetuning=True, _unsloth_text_only_vlm=True)
    assert _ids(model.trainable_parameters()) == _ids(model.language_model.parameters())
    assert len(_ids(model.language_model.trainable_parameters())) == 2


@pytest.mark.parametrize("flags", [
    {"_unsloth_full_finetuning": False, "_unsloth_text_only_vlm": True},
    {"_unsloth_full_finetuning": True, "_unsloth_text_only_vlm": False},
])
def test_other_loads_keep_every_parameter_trainable(flags):
    model = _loaded_wrapper(**flags)
    assert _ids(model.trainable_parameters()) == _ids(model.parameters())


@pytest.mark.parametrize("model_type", ["lfm2-vl", "lille-130m", "nemotron-nas"])
def test_a_hyphenated_model_type_keeps_its_hyphens(model_type):
    """mlx_lm names these modules after the raw config spelling; only the module name is asserted, since the class
    lookup is None on Windows (mlx_lm/utils.py imports Unix-only resource)."""
    from unsloth_zoo.mlx import loader

    assert loader._mlx_lm_module_name(model_type) == model_type

    try:
        import mlx_lm  # noqa: F401
    except Exception as error:
        pytest.skip(f"installed mlx_lm does not import here ({error})")
    assert loader._get_mlx_lm_model_class(model_type) is not None


def test_vlm_generate_prefers_the_processor_over_the_published_tokenizer():
    """A text-only multimodal load stays on the vision path but publishes its inner tokenizer, which cannot drive mlx-vlm preprocessing."""
    from types import SimpleNamespace

    from unsloth_zoo.mlx import loader

    seen = {}

    def fake_stream_generate(model, processor, *args, **kwargs):
        seen["processor"] = processor
        raise _StopProbe

    class _StopProbe(Exception):
        pass

    model = SimpleNamespace(
        _processor = "the-processor",
        _tokenizer = "the-inner-tokenizer",
        _is_vlm_model = True,
    )
    with mock.patch.dict(
        "sys.modules",
        {"mlx_vlm": SimpleNamespace(stream_generate = fake_stream_generate)},
    ):
        with pytest.raises(Exception):
            loader._mlx_generate_vlm(model, input_ids = [[1, 2]])

    assert seen.get("processor", "the-inner-tokenizer") == "the-processor"


def test_text_capable_mlx_lm_architecture_still_decides_by_its_sanitize(monkeypatch):
    """An mlx_lm class keeps deciding on whether its sanitize strips towers."""
    assert _route_text_only(
        monkeypatch, mlx_lm_class=_StripSanitizeModel, vlm_class=_VLMOnlyClass
    ) is True
    assert _route_text_only(
        monkeypatch, mlx_lm_class=_PlainModel, vlm_class=_VLMOnlyClass
    ) is False


def test_a_tower_stripping_mlx_lm_class_stays_when_mlx_vlm_lacks_the_type(monkeypatch):
    """Muse Spark: mlx_lm drops its audio tower in sanitize, and mlx-vlm has no muse_spark."""
    assert _route_text_only(
        monkeypatch, mlx_lm_class=_StripSanitizeModel, vlm_class=None
    ) is False


def _mlx_lm_architecture(monkeypatch):
    """A Model whose mlx_lm module's ModelArgs need rope_theta and refuse engram layers."""
    import dataclasses
    import sys
    import types

    module = types.ModuleType("_unsloth_fake_mlx_lm_architecture")

    @dataclasses.dataclass
    class ModelArgs:
        rope_theta: float
        engram_layer_ids: list = None
        vision_config: dict = None

        @classmethod
        def from_dict(cls, params):
            names = inspect.signature(cls).parameters
            return cls(**{key: value for key, value in params.items() if key in names})

        def __post_init__(self):
            self.vision_config["hidden_size"] = 0
            if self.engram_layer_ids:
                raise NotImplementedError("Engram layers are not supported.")

    class Model(_PlainModel):
        def embed_inputs(self, inputs, *, pixel_values=None):
            raise AssertionError("routing never builds the model")

    Model.__module__ = ModelArgs.__module__ = module.__name__
    module.Model, module.ModelArgs = Model, ModelArgs
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return Model


def test_mlx_lm_keeps_a_wrapper_only_while_its_model_args_take_the_config(monkeypatch):
    """DeepSeek-V4.1: mlx_lm's ModelArgs refuse the published engram layers, which mlx-vlm builds."""
    model = _mlx_lm_architecture(monkeypatch)
    # rope_theta is backfilled from rope_parameters, as mlx_lm's load is handed it.
    takes = {**_VLM_CONFIG, "rope_parameters": {"rope_theta": 1e4}}
    refused = {**takes, "engram_layer_ids": [1, 14]}

    def route(config, vlm_class):
        return _route_text_only(monkeypatch, mlx_lm_class=model, vlm_class=vlm_class, config=config)

    assert route(takes, _VLMOnlyClass) is False
    assert route(refused, _VLMOnlyClass) is True
    assert route(_VLM_CONFIG, _VLMOnlyClass) is True
    assert route(refused, None) is False
    assert _VLM_CONFIG["vision_config"] == takes["vision_config"] == {"hidden_size": 8}


def test_mlx_lm_serves_images_by_its_own_processor_rule(monkeypatch):
    """Muse Spark: mlx_lm.processors registers a processor per model module, keyed by processor_type if the config names one, and only for a populated vision_config."""
    import sys
    import types
    from unsloth_zoo.mlx import loader

    model = _mlx_lm_architecture(monkeypatch)
    monkeypatch.setattr(loader, "_get_mlx_lm_model_class", lambda _t: model)
    processors = types.ModuleType("mlx_lm.processors")
    processors.PROCESSORS = {model.__module__: object, "named": object}
    monkeypatch.setitem(sys.modules, "mlx_lm.processors", processors)
    config = {**_VLM_CONFIG, "rope_theta": 1e4}

    def serves(**changes):
        return loader._mlx_lm_serves_images({**config, **changes}, "fake_vlm")

    assert serves() is True
    assert serves(vision_config={}) is False
    assert serves(processor_type="unregistered") is False
    assert serves(processor_type="named") is True
    assert serves(engram_layer_ids=[1]) is False
    monkeypatch.setattr(model, "embed_inputs", None)
    assert serves() is False


def test_text_only_config_is_never_routed_to_the_vlm_loader(monkeypatch):
    assert _route_text_only(
        monkeypatch,
        mlx_lm_class=None,
        vlm_class=_VLMOnlyClass,
        config={"model_type": "fake_text"},
    ) is False


def test_text_path_fallback_resolves_mlx_vlm_model_type_aliases():
    """mlx-vlm maps several config spellings onto one module."""
    from unsloth_zoo.mlx import loader

    _skip_unless_mlx_vlm_ships("fastvlm")
    with mock.patch.dict(
        "mlx_vlm.utils.MODEL_REMAPPING", {"llava_qwen2": "fastvlm"}, clear = False,
    ):
        # Only the remap reaches fastvlm, and only from the lower-cased spelling.
        fastvlm = loader._resolve_mlx_vlm_model_class("fastvlm")
        assert loader._resolve_mlx_vlm_model_class("llava_qwen2") is fastvlm
        assert loader._resolve_mlx_vlm_model_class("LLaVA_Qwen2") is fastvlm
        assert loader._resolve_mlx_vlm_model_class("not_a_real_arch") is None


def test_gemma3_vlm_cce_does_not_forward_outer_product_attention_mask():
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _unpack_embed_result

    embeds = mx.ones((1, 4, 8))
    outer_mask = mx.ones((1, 1, 4, 4), dtype=mx.int32)
    embed_result = SimpleNamespace(
        inputs_embeds=embeds,
        attention_mask_4d=outer_mask,
    )

    _merged, kwargs = _unpack_embed_result(
        embed_result,
        SimpleNamespace(config=SimpleNamespace(model_type="gemma3")),
    )

    assert "attention_mask_4d" not in kwargs


def test_non_gemma3_vlm_cce_keeps_embedder_attention_mask():
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _unpack_embed_result

    embeds = mx.ones((1, 4, 8))
    outer_mask = mx.ones((1, 1, 4, 4), dtype=mx.int32)
    embed_result = SimpleNamespace(
        inputs_embeds=embeds,
        attention_mask_4d=outer_mask,
    )

    _merged, kwargs = _unpack_embed_result(
        embed_result,
        SimpleNamespace(config=SimpleNamespace(model_type="gemma3n")),
    )

    assert kwargs["attention_mask_4d"] is outer_mask


def test_gemma_image_attention_mask_allows_bidirectional_image_block():
    from unsloth_zoo.mlx.utils import _build_gemma_image_attention_mask

    token_type_ids = mx.array([[0, 1, 1, 0]], dtype=mx.int32)
    mask = _build_gemma_image_attention_mask(token_type_ids)[0, 0].tolist()

    assert mask[0] == [True, False, False, False]
    assert mask[1] == [True, True, True, False]
    assert mask[2] == [True, True, True, False]
    assert mask[3] == [True, True, True, True]


def test_gemma3_vlm_hidden_stack_uses_image_mask_and_embed_scale():
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _forward_text_hidden_states

    class RecordingLayer:
        def __init__(self):
            self.seen_h = None
            self.seen_mask = None

        def __call__(self, h, mask, _cache):
            self.seen_h = h
            self.seen_mask = mask
            return h

    class IdentityNorm:
        weight = mx.ones((4,), dtype=mx.float32)

        def __call__(self, h):
            return h

    layer = RecordingLayer()
    stack = SimpleNamespace(
        config=SimpleNamespace(model_type="gemma3_text", hidden_size=4),
        embed_tokens=object(),
        layers=[layer],
        norm=IdentityNorm(),
        sliding_window_pattern=1,
        window_size=2,
    )
    model = SimpleNamespace(language_model=SimpleNamespace(model=stack))
    embeds = mx.ones((1, 4, 4), dtype=mx.float32)
    token_type_ids = mx.array([[0, 1, 1, 0]], dtype=mx.int32)

    out = _forward_text_hidden_states(
        model,
        mx.array([[1, 2, 3, 4]], dtype=mx.int32),
        inputs_embeds=embeds,
        token_type_ids=token_type_ids,
    )

    assert mx.allclose(out, mx.full((1, 4, 4), 2.0))
    assert mx.allclose(layer.seen_h, mx.full((1, 4, 4), 2.0))
    assert layer.seen_mask[0, 0].tolist()[1] == [True, True, True, False]


class _LifecycleVLMRows:
    """Unsized replayable VLM source with consumption/epoch instrumentation."""

    def __init__(self, count=6):
        self.count, self.pulls, self.epochs = count, 0, []

    def set_epoch(self, epoch):
        self.epochs.append(epoch)

    def __iter__(self):
        def _gen():
            for i in range(self.count):
                self.pulls += 1
                yield {"text": str(101 + i)}
        return _gen()


def _lazy_vlm(dataset, **kwargs):
    from unsloth_zoo.mlx.utils import iterate_vlm_training_batches
    options = dict(processor=_FakeProcessor(), config={}, batch_size=2, max_seq_length=8)
    return iterate_vlm_training_batches(dataset=dataset, **(options | kwargs))


def test_vlm_lazy_lifecycle_replay_oneshot_and_fast_forward():
    source = _LifecycleVLMRows(6)
    stream = _lazy_vlm(source)
    assert source.pulls == 0 and source.epochs == []      # construction-lazy
    first = next(stream)["input_ids"].tolist()
    assert source.pulls == 2 and source.epochs == [0]     # bounded first yield
    for _ in range(2):
        next(stream)
    assert next(stream)["input_ids"].tolist() == first    # replay restart
    assert source.epochs == [0, 1]

    rows = [{"text": str(101 + i)} for i in range(4)]
    one_shot = _lazy_vlm(iter(list(rows)))
    for _ in range(2):
        next(one_shot)
    with pytest.raises(RuntimeError, match="one-shot"):
        next(one_shot)

    consumed = []
    def counting():
        for row in rows:
            consumed.append(row)
            yield row
    with pytest.raises(RuntimeError, match="replayable"):
        next(_lazy_vlm(counting(), require_replayable=True))
    assert consumed == []                                  # rejected pre-consumption

    steady = _lazy_vlm(_LifecycleVLMRows(6))
    uninterrupted = [next(steady)["input_ids"].tolist() for _ in range(5)]
    resumed = _lazy_vlm(_LifecycleVLMRows(6), require_replayable=True)
    for _ in range(4):
        next(resumed)
    assert next(resumed)["input_ids"].tolist() == uninterrupted[4]


def test_vlm_lazy_declared_epochs_and_pre_consumption_rejections():
    exact = _lazy_vlm(_LifecycleVLMRows(4), expected_rows_per_pass=4)
    seen = [next(exact)["input_ids"].tolist() for _ in range(4)]
    assert seen[0] == seen[2]                              # deferred final + replay

    overrun, emitted = _lazy_vlm(_LifecycleVLMRows(4), expected_rows_per_pass=3), []
    with pytest.raises(ValueError, match="declared length"):
        while True:
            emitted.append(next(overrun))
    assert len(emitted) == 1                               # deferred final withheld

    underrun = _lazy_vlm(_LifecycleVLMRows(4), expected_rows_per_pass=5)
    for _ in range(2):
        next(underrun)
    with pytest.raises(ValueError, match="declared length"):
        next(underrun)

    def mask_fn(batch):
        return {"labels": [[-100] * len(r) if r[0] == 101 else list(r)
                           for r in batch["input_ids"]]}
    filtered = _lazy_vlm(_LifecycleVLMRows(4), expected_rows_per_pass=4,
                         processor=_ResponseMaskFilteringProcessor(),
                         response_mask_fn=mask_fn)
    with pytest.raises(ValueError, match="exactly one trainable"):
        for _ in range(4):
            next(filtered)

    class FakeWorld:
        def rank(self): return 0
        def size(self): return 2
    ddp_probe = _LifecycleVLMRows(4)
    with pytest.raises(ValueError, match="DDP training"):
        next(_lazy_vlm(ddp_probe, comm_group=FakeWorld()))
    assert ddp_probe.pulls == 0 and ddp_probe.epochs == []
    with pytest.raises(ValueError, match="torch_randperm"):
        next(_lazy_vlm(_LifecycleVLMRows(4), dataset_order="torch_randperm"))


def test_vlm_sized_index_routing_guard_and_cleanup():
    from unsloth_zoo.mlx.utils import create_vlm_batches, iterate_vlm_training_batches

    class SizedIterableMap:
        """Map-style dataset that ALSO iterates (must stay on the sized path)."""
        def __init__(self):
            self.rows = [{"text": str(101 + i)} for i in range(4)]
        def __len__(self): return len(self.rows)
        def __getitem__(self, idx): return self.rows[idx]
        def __iter__(self): return iter(self.rows)


    # A sized iterable-map hybrid passes the DDP gate and batches via the sized path.
    sized_trainer = _vlm_trainer_shell_for(world_size=2, dataset=SizedIterableMap())
    _batches, sized_stream = sized_trainer._prepare_data(is_vlm=True)
    assert next(sized_stream)["input_ids"].shape[0] == 1
    knob_trainer = _vlm_trainer_shell_for(world_size=1, dataset=SizedIterableMap())
    knob_trainer.args.streaming_prefetch_batches = 1
    _b2, s2 = knob_trainer._prepare_data(is_vlm=True)  # notice path must not crash
    assert next(s2)["input_ids"].shape[0] == 1
    # A genuinely unsized source is rejected before consumption.
    lazy_probe = _LifecycleVLMRows(4)
    with pytest.raises(ValueError, match="DDP training"):
        _vlm_trainer_shell_for(world_size=2, dataset=lazy_probe)._prepare_data(is_vlm=True)
    assert lazy_probe.pulls == 0 and lazy_probe.epochs == []

    with pytest.raises(ValueError, match="__len__ and __getitem__"):
        create_vlm_batches(dataset=_LifecycleVLMRows(4), processor=_FakeProcessor(),
                           config={}, batch_size=2, max_seq_length=8)

    class LenOnlyRows(_LifecycleVLMRows):
        def __len__(self): return self.count
    assert next(_lazy_vlm(LenOnlyRows(4)))["input_ids"].shape[0] == 2

    import torch.utils.data as tud
    class TorchStyleRows(_LifecycleVLMRows, tud.IterableDataset):
        def __init__(self): _LifecycleVLMRows.__init__(self, 4)
        def __len__(self): return self.count
    assert next(_lazy_vlm(TorchStyleRows()))["input_ids"].shape[0] == 2

    class GetattrProxyRows(_LifecycleVLMRows):
        """Instance __getattr__ proxies must not classify as sized."""
        def __len__(self): return self.count
        def __getattr__(self, name):
            if name == "__getitem__":
                return lambda idx: {"text": "999"}
            raise AttributeError(name)
    proxied = GetattrProxyRows(4)
    assert next(_lazy_vlm(proxied))["input_ids"].shape[0] == 2
    assert proxied.pulls == 2                              # iterated, not indexed

    closed = []
    class RecordingCursor:
        def __init__(self, name, rows, explode_on_close=False):
            self._name, self._rows, self._explode = name, iter(rows), explode_on_close
        def __iter__(self): return self
        def __next__(self): return next(self._rows)
        def close(self):
            closed.append(self._name)
            if self._explode:
                raise RuntimeError("close exploded")
    class ClosingRows:
        def __init__(self): self.handed = 0
        def __iter__(self):
            self.handed += 1
            name = "serving" if self.handed == 1 else "cached"
            return RecordingCursor(name, [{"text": "101"}, {"text": "boom"}],
                                   explode_on_close=(name == "serving"))
    class ExplodingProcessor(_FakeProcessor):
        def __call__(self, text, **kwargs):
            if any("boom" in str(item) for item in text):
                raise RuntimeError("processor exploded")
            return super().__call__(text, **kwargs)
    stream = _lazy_vlm(ClosingRows(), processor=ExplodingProcessor(), batch_size=1,
                       require_replayable=True)
    next(stream)
    with pytest.raises(RuntimeError, match="processor exploded"):
        next(stream)
    stream.close()
    assert sorted(closed) == ["cached", "serving"]         # both closed, error kept


def test_vlm_host_label_authority_and_staged_finalize():
    import numpy as np
    import mlx.core as mx
    from unsloth_zoo.mlx.utils import (
        _HostStagedVLMBatch, _collate_vlm_batch, _finalize_vlm_batch,
        _stage_vlm_label_mask_np, _vlm_inputs_host_valued,
        _RAW_INPUT_IDS_FOR_LABELS,
    )

    # Mask ignore ids, attention zeros and existing -100s; floats narrow as finalized.
    mask = _stage_vlm_label_mask_np(
        {"input_ids": np.array([[101, 200, 2, 7]]),
         "attention_mask": np.array([[1, 1, 0, 1]])},
        ignore_token_ids=[200])
    assert mask.tolist() == [[False, True, True, False]]
    fractional = _stage_vlm_label_mask_np(
        {"input_ids": [[7, 8, 9]], "attention_mask": [[1, 0.5, 0.99999999]]})
    assert fractional.tolist() == [[False, True, False]]

    # Non-integer id streams never stage: legacy path in sync, reject in producer.
    from unsloth_zoo.mlx.utils import _vlm_ids_integer_host
    assert _vlm_ids_integer_host({"input_ids": np.array([[1, 2]])}) is True
    assert _vlm_ids_integer_host(
        {"input_ids": np.array([[1.0, 2.0]], dtype=np.float64)}) is False
    assert _vlm_ids_integer_host({"input_ids": [[1, 2.5]]}) is False
    assert _vlm_ids_integer_host({"input_ids": [[1, True]]}) is False
    with pytest.raises(ValueError, match="streaming_prefetch_batches=0"):
        _collate_vlm_batch(
            [{"text": "101", "images": [mx.array([1.0])]}],
            _FakeProcessor(), 8, None, reject_mlx_valued=True)
    with pytest.raises(ValueError, match="streaming_prefetch_batches=0"):
        _collate_vlm_batch(
            [{"text": "101"}], _FakeProcessor(), 8, None,
            reject_mlx_valued=True,
            formatting_func=lambda item: {
                "text": item["text"], "images": [mx.array([1.0])],
            })
    class FloatProcessor(_FakeProcessor):
        def __call__(self, text, **kwargs):
            out = super().__call__(text, **kwargs)
            out["input_ids"] = np.asarray(out["input_ids"], dtype=np.float32)
            return out
    floaty = _collate_vlm_batch([{"text": "101"}], FloatProcessor(), 8, None)
    assert floaty.prefinalized is not None  # sync legacy route
    with pytest.raises(ValueError, match="streaming_prefetch_batches=0"):
        _collate_vlm_batch([{"text": "101"}], FloatProcessor(), 8, None,
                           reject_mlx_valued=True)
    with pytest.raises(ValueError, match="streaming_prefetch_batches=0"):
        _collate_vlm_batch(
            [{"prompt": "101", "completion": "102"}], FloatProcessor(), 8,
            None, reject_mlx_valued=True)

    # Finalized values ride the same converted ids as legacy, incl. int64 widening.
    plain = _finalized_collate([{"text": "101"}], _FakeProcessor(), 8, None)
    assert plain["labels"].dtype == plain["input_ids"].dtype
    assert _RAW_INPUT_IDS_FOR_LABELS not in plain
    pc = _finalized_collate(
        [{"prompt": "101", "completion": "102"}], _FakeProcessor(), 8, None)
    assert pc["labels"].dtype == mx.int64  # legacy completion branch widens
    off = _finalized_collate(
        [{"prompt": "101", "completion": "102"}], _FakeProcessor(), 8, None,
        completion_only_loss=False)
    assert off["labels"].dtype == off["input_ids"].dtype

    assert _vlm_inputs_host_valued(
        {"input_ids": np.array([[1]])}) is True
    assert _vlm_inputs_host_valued(
        {"pixel_values": {"tensor": mx.array([1])}}) is False

    class MxProcessor(_FakeProcessor):
        def __call__(self, text, **kwargs):
            out = super().__call__(text, **kwargs)
            return {k: mx.array(v) for k, v in out.items()}
    # Processor-owned MLX outputs stage opaquely: labels defer to the finalizer.
    opaque = _collate_vlm_batch([{"text": "101"}], MxProcessor(), 8, None,
                                reject_mlx_valued=True)
    assert opaque.host_valued is False and opaque.label_mask is None
    finalized_opaque = _finalize_vlm_batch(opaque)
    assert "labels" in finalized_opaque
    from unsloth_zoo.mlx.utils import _build_response_masked_vlm_batch as _brm
    with pytest.raises(ValueError, match="streaming_prefetch_batches=0"):
        _brm([{"text": "101"}], _FakeProcessor(), {}, 8, None,
             response_mask_fn=lambda b: {"labels": b["input_ids"]},
             yield_host_staged=True)
    # Zero-touch iterator rejection: no set_epoch, no pull, no processor call.
    from unsloth_zoo.mlx.utils import _iterate_lazy_vlm_training_batches
    probe = _LifecycleVLMRows(4)
    with pytest.raises(ValueError, match="streaming_prefetch_batches=0"):
        next(_iterate_lazy_vlm_training_batches(
            probe, _FakeProcessor(), {}, 2, 8,
            response_mask_fn=lambda b: {"labels": b["input_ids"]},
            yield_host_staged=True))
    assert probe.pulls == 0 and probe.epochs == []

    from unsloth_zoo.mlx.utils import _build_response_masked_vlm_batch
    def _value_closure(mask_batch):
        width = len(mask_batch["input_ids"][0])
        return {"labels": [[-100, 777] + [-100] * (width - 2)]}
    routed = _build_response_masked_vlm_batch(
        [{"text": "101"}], _FakeProcessor(), {}, 8, None,
        response_mask_fn=_value_closure,
    )
    assert routed["labels"].tolist()[0][1] == 777  # custom value preserved
    assert routed["labels"].dtype == mx.int64  # legacy value-pipeline dtype

    # The raw wide-id carrier survives finalize: the closure sees the uint32 id.
    class WideProcessor(_FakeProcessor):
        def __call__(self, text, **kwargs):
            out = super().__call__(text, **kwargs)
            ids = np.asarray(out["input_ids"], dtype=np.uint32)
            ids[0, 0] = np.uint32(2**32 - 100)
            out["input_ids"] = ids
            return out
    seen = {}
    def identity_closure(mask_batch):
        seen["first"] = int(mask_batch["input_ids"][0][0])
        return {"labels": [list(row) for row in mask_batch["input_ids"]]}
    _build_response_masked_vlm_batch(
        [{"text": "101"}], WideProcessor(), {}, 8, None,
        response_mask_fn=identity_closure)
    assert seen["first"] == 2**32 - 100


def _vlm_trainer_shell_for(dataset, world_size=1, prefetch=0):
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig
    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.args = MLXTrainingConfig(
        per_device_train_batch_size=1, max_seq_length=8, streaming=True,
        streaming_prefetch_batches=prefetch,
    )
    class Model(nn.Module):
        def __call__(self, ids):
            return ids[..., None].astype(mx.float32)

    trainer.model = Model()
    trainer.model._config = {}
    trainer.tokenizer = _FakeProcessor()
    trainer.processor = trainer.tokenizer
    trainer.train_dataset = dataset
    trainer.formatting_func = None
    trainer._batches = None
    trainer._distributed_initialized = True
    trainer._distributed_world = None
    trainer._distributed_world_size = world_size
    return trainer


def test_vlm_prefetch_identity_laziness_and_masked_rejection():
    from unsloth_zoo.mlx.utils import iterate_vlm_training_batches

    class ContentProcessor(_FakeProcessor):
        """Encodes each row's text so batch content tracks source order."""
        def __call__(self, text, **kwargs):
            out = super().__call__(text, **kwargs)
            ids = np.asarray(out["input_ids"]).copy()
            for row, value in enumerate(text):
                ids[row, 0] = int(str(value).split()[0])
            out["input_ids"] = ids
            return out

    def stream(source, **kwargs):
        return iterate_vlm_training_batches(
            dataset=source, processor=ContentProcessor(), config={},
            batch_size=2, max_seq_length=8, **kwargs)

    sync = [b["input_ids"].tolist()
            for b in (lambda it: [next(it) for _ in range(4)])(
                iter(stream(_LifecycleVLMRows(6))))]
    assert sync[0] != sync[1]  # content varies with source rows
    control = {}
    prefetched_iter = iter(stream(_LifecycleVLMRows(6), prefetch_batches=2,
                                  prefetch_control=control))
    prefetched = [next(prefetched_iter)["input_ids"].tolist() for _ in range(4)]
    assert prefetched == sync  # bit-for-bit consumer-visible sequence
    assert control["prefetcher"].close()

    shell_probe = _LifecycleVLMRows(6)
    trainer = _vlm_trainer_shell_for(shell_probe, prefetch=2)
    _b, shell_stream = trainer._prepare_data(is_vlm=True)
    assert trainer._mlx_prefetch_control.get("eligible") is True
    assert next(iter(shell_stream))["input_ids"].shape[0] == 1
    shell_pf = trainer._mlx_prefetch_control.get("prefetcher")
    assert shell_pf is not None
    trainer._active_batch_iter = shell_stream
    trainer._close_active_batch_iterator()
    assert trainer._mlx_prefetch_control.get("prefetcher") is None

    probe = _LifecycleVLMRows(6)
    lazy = iter(stream(probe, prefetch_batches=2))
    assert probe.pulls == 0  # construction-lazy at P>0
    next(lazy)
    assert probe.pulls >= 2

    masked_probe = _LifecycleVLMRows(4)
    with pytest.raises(ValueError, match="streaming_prefetch_batches=0"):
        next(iter(stream(masked_probe, prefetch_batches=1,
                         response_mask_fn=lambda b: {"labels": b["input_ids"]})))
    assert masked_probe.pulls == 0 and masked_probe.epochs == []


def test_vlm_prefetch_opaque_lazy_mx_processor_paths(monkeypatch):
    """Lazy processor-owned MLX graphs must cross the prefetch boundary: without the producer-side materialization
    barrier, consumer evaluation raises 'There is no Stream ... in current thread'; label decisions for both opaque
    routes run on the consumer thread only."""
    import threading

    import mlx.core as mx

    from unsloth_zoo.mlx import utils as U

    class LazyMxProcessor(_FakeProcessor):
        def __call__(self, text, **kwargs):
            out = super().__call__(text, **kwargs)
            rows, width = np.asarray(out["input_ids"]).shape
            return {
                "input_ids": mx.broadcast_to(mx.arange(1, width + 1), (rows, width)),
                "attention_mask": mx.broadcast_to(mx.array(1), (rows, width)),
            }

    label_threads = []
    legacy_masks = U._apply_vlm_label_masks

    def _spy(*args, **kwargs):
        label_threads.append(threading.current_thread())
        return legacy_masks(*args, **kwargs)

    monkeypatch.setattr(U, "_apply_vlm_label_masks", _spy)

    def stream(source, **kwargs):
        kwargs.setdefault("batch_size", 2)
        return U.iterate_vlm_training_batches(
            dataset=source, processor=LazyMxProcessor(), config={},
            max_seq_length=8, **kwargs)

    it = iter(stream(_LifecycleVLMRows(4), prefetch_batches=1))
    batch = next(it)
    mx.eval(batch["input_ids"], batch["labels"])  # consumer-side evaluation
    assert np.asarray(batch["input_ids"]).tolist() == [[1, 2, 3, 4, 5]] * 2
    it.close()

    class _PCRows:  # replayable unsized source
        def __iter__(self):
            return iter([{"prompt": "101", "completion": "102"},
                         {"prompt": "103", "completion": "104"}])

    def take(iterator, count):
        taken = []
        for _ in range(count):
            b = next(iterator)
            taken.append((np.asarray(b["input_ids"]).tolist(),
                          np.asarray(b["labels"]).tolist(), b["labels"].dtype))
        return taken

    for pc_loss in (None, False):
        sync_seq = take(iter(stream(
            _PCRows(), batch_size=1, completion_only_loss=pc_loss)), 2)
        pf_it = iter(stream(_PCRows(), batch_size=1, prefetch_batches=1,
                            completion_only_loss=pc_loss))
        assert take(pf_it, 2) == sync_seq  # parity incl. label dtypes
        pf_it.close()
    assert label_threads and set(label_threads) == {threading.main_thread()}

    # pc_opaque holds no live tokenizer: finalize works after it is torn down.
    class _PoisonedTokenizer:
        def __getattr__(self, name):
            raise AssertionError(f"finalize dereferenced tokenizer.{name}")

    proc = LazyMxProcessor()
    staged = U._collate_vlm_prompt_completion_batch(
        [{"prompt": "101", "completion": "102"}], proc, 8, None,
        reject_mlx_valued=True)
    assert staged.pc_opaque is not None
    proc.tokenizer = _PoisonedTokenizer()
    poisoned = U._finalize_vlm_batch(staged)
    assert np.asarray(poisoned["input_ids"]).tolist() == sync_seq[0][0]


def test_gemma3n_token_type_ownership_survives_module_relocation():
    """Gemma3n builds token types itself however its module is named."""
    from unsloth_zoo.mlx.utils import _vlm_processor_requests_mm_token_type_ids

    def processor(module, name="Gemma3nProcessor"):
        def __call__(self, *_args, **_kwargs):
            return {}
        return type(name, (object,), {"__module__": module, "__call__": __call__})()

    # Remote-code and single-file modules carry the marker only as a name suffix, not a path component.
    for module in (
        "transformers.models.gemma3n.processing_gemma3n",
        "google.gemma-3n-E4B-it.a1b2c3.processing_gemma3n",
        "processing_gemma3n",
        "mlx_vlm.models.gemma3n.processing",
    ):
        assert _vlm_processor_requests_mm_token_type_ids(processor(module)) is False

    # Gemma3 proper still asks the processor for the multimodal token types.
    assert _vlm_processor_requests_mm_token_type_ids(
        processor("transformers.models.gemma3.processing_gemma3", "Gemma3Processor")
    ) is True


# --- causality: a padding mask must never become the attention mask ---------


def _utils_mx():
    """The mlx the module under test is bound to (a sibling test may shim it)."""
    from unsloth_zoo.mlx import utils
    return utils.mx


def _run_loss(model_type, kv_shared=0):
    """Run the baseline loss and report what the model was handed."""
    from types import SimpleNamespace
    from unsloth_zoo.mlx.utils import make_vlm_baseline_loss_fn

    mx_ = _utils_mx()
    seen = {}
    ids = mx_.array([[1, 2, 3, 4]], dtype=mx_.int32)
    batch = {"input_ids": ids, "labels": ids,
             "attention_mask": mx_.ones(ids.shape, dtype=mx_.int32)}

    class _Model:
        config = SimpleNamespace(model_type=model_type)

        # Declared and never read, exactly as molmo_point declares it.
        def get_input_embeddings(self, input_ids=None, pixel_values=None, mask=None):
            return None

        # Keyword-only required mask in thirteen families; omitting it is a TypeError, so each case sends it.
        def __call__(self, inputs, pixel_values=None, *, mask, cache=None, **kw):
            seen["mask"], seen["cache"] = mask, cache
            return SimpleNamespace(
                logits=mx_.zeros((*inputs.shape, 16), dtype=mx_.float32))

    model = _Model()
    if kv_shared:
        model.language_model = SimpleNamespace(model=SimpleNamespace(
            first_kv_shared_layer_idx=15,
            config=SimpleNamespace(num_kv_shared_layers=kv_shared)))
    make_vlm_baseline_loss_fn(model=None, ignore_token_ids=[])(model, batch)
    return seen, batch


# mlx-vlm model_type values, not module names: FastVLM reports either.
_MASK_KEEPING_FAMILIES = (
    "gemma3", "paligemma", "llava_qwen2", "fastvlm",
    "falcon_ocr", "falcon_perception", "falcon-perception",
)


@pytest.mark.parametrize("model_type,keeps", [
    *[(family, True) for family in _MASK_KEEPING_FAMILIES],
    # mlx-vlm resolves the module case-insensitively, the config keeps its own.
    ("Gemma3", True), ("FALCON-PERCEPTION", True),
    ("qwen2_vl", False),
    ("molmo_point", False),
])
def test_baseline_loss_fn_sends_the_padding_mask_only_where_it_is_read(
        model_type, keeps):
    # Elsewhere a forwarded padding mask would replace causality and let positions read their own target.
    seen, batch = _run_loss(model_type)
    assert seen["mask"] is (batch["attention_mask"] if keeps else None)


def test_mask_keeping_allowlist_is_exactly_these_families_and_all_their_aliases():
    from unsloth_zoo.mlx.utils import _VLM_FAMILIES_KEEPING_FORWARDED_MASK as listed
    assert set(listed) == set(_MASK_KEEPING_FAMILIES)
    # Config model_type survives mlx-vlm's remap, so an alias onto a listed module must be listed too.
    remap = pytest.importorskip("mlx_vlm.utils").MODEL_REMAPPING
    assert not {a for a, t in remap.items() if t in listed and a not in listed}


class _NoPadIdTokenizer(_FakeTokenizer):
    pad_token_id = None


class _LayoutProcessor(_FakeProcessor):
    """Emits one fixed layout, honouring padding_side only when asked; Instruct checkpoints ship padding_side: left, and
    deepseek_vl_v2 and the falcon pair always left-pad multimodal rows."""

    def __init__(self, rows, masks, honours_side=False, tokenizer=None, **extras):
        self.rows, self.masks, self.extras = rows, masks, extras
        self.honours_side = honours_side
        self.tokenizer = tokenizer or _FakeTokenizer()

    def __call__(self, text, padding_side=None, **_kwargs):
        flush = self.honours_side and padding_side == "right"
        ids, mask = [], []
        for row, keep in zip(self.rows, self.masks):
            body = [t for t, k in zip(row, keep) if k]
            pad = [0] * (len(row) - len(body))
            ids.append(body + pad if flush else list(row))
            mask.append([1] * len(body) + pad if flush else list(keep))
        out = {"input_ids": np.array(ids, dtype=np.int32),
               "attention_mask": np.array(mask, dtype=np.int32)}
        out.update({key: np.asarray(value) for key, value in self.extras.items()})
        return out


# One row already flush, one left-padded, so a repair has something to move.
_RAGGED = ([[101, 10, 200, 11], [0, 0, 101, 200]],
           [[1, 1, 1, 1], [0, 0, 1, 1]])
_MARKS = np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int32)


@pytest.mark.parametrize("honours_side", [True, False])
def test_collation_delivers_content_then_padding(honours_side):
    # With the mask withheld, causality alone excludes trailing pads, not leading ones.
    batch = _finalized_collate(
        [{"text": "a"}] * 2, _LayoutProcessor(*_RAGGED, honours_side=honours_side),
        8, None)
    ids, mask = np.asarray(batch["input_ids"]), np.asarray(batch["attention_mask"])
    assert mask.tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
    assert ids[1][:2].tolist() == [101, 200]


@pytest.mark.parametrize("key", ["mm_token_type_ids", "images_seq_mask"])
def test_collation_moves_token_aligned_sidecars_with_their_tokens(key):
    # gemma4 builds its bidirectional multimodal blocks from
    # `mm_token_type_ids`, the deepseek pair place image embeddings at
    # `images_seq_mask` indices; left behind, row 1's mark sits on a pad.
    batch = _finalized_collate(
        [{"text": "a"}] * 2,
        _LayoutProcessor(*_RAGGED, mm_token_type_ids=_MARKS,
                         images_seq_mask=_MARKS.astype(bool)), 8, None)
    ids, marked = np.asarray(batch["input_ids"]), np.asarray(batch[key]).astype(bool)
    assert marked.sum() == 2 and (ids[marked] == 200).all()
    assert marked[1].tolist() == [False, True, False, False]


@pytest.mark.parametrize("key", ["image_grid_hw", "some_unlisted_field"])
def test_collation_leaves_an_unlisted_field_alone(key):
    # Match sidecars by name: per-image grids can share a per-token shape and must not be compacted.
    grid = np.array([[2, 3], [4, 5], [6, 7]], dtype=np.int32)
    batch = _finalized_collate(
        [{"text": "a"}] * 3,
        _LayoutProcessor([[101, 200], [0, 200], [101, 200]],
                         [[1, 1], [0, 1], [1, 1]],
                         image_grid_hw=grid, some_unlisted_field=grid + 10),
        8, None)
    assert np.asarray(batch["input_ids"])[1].tolist() == [200, 0]
    assert np.asarray(batch[key]).tolist() == (grid if key == "image_grid_hw"
                                               else grid + 10).tolist()


@pytest.mark.parametrize("key", ["position_ids", "rope_deltas"])
def test_collation_refuses_a_processor_authored_layout_coordinate(key, monkeypatch):
    # Layout coordinates such as rope_deltas are refused; the pipeline injects it into its own set.
    from unsloth_zoo.mlx import utils

    monkeypatch.setattr(utils, "_VLM_WIDTH_GENERATED_KEYS",
                        tuple(utils._VLM_WIDTH_GENERATED_KEYS) + ("rope_deltas",))
    coords = np.tile(np.arange(4), (2, 1))
    with pytest.raises(ValueError, match=key):
        _finalized_collate([{"text": "a"}] * 2,
                           _LayoutProcessor(*_RAGGED, **{key: coords}), 8, None)


@pytest.mark.parametrize("honours_side", [True, False])
def test_collation_does_not_require_a_pad_id(honours_side):
    # falcon_ocr and falcon_perception ship no pad id and pad with 0, so a pad id must not be required.
    batch = _finalized_collate(
        [{"text": "a"}] * 2,
        _LayoutProcessor(*_RAGGED, honours_side=honours_side,
                         tokenizer=_NoPadIdTokenizer()), 8, None)
    ids, mask = np.asarray(batch["input_ids"]), np.asarray(batch["attention_mask"])
    assert mask[:, 0].tolist() == [1, 1] and (ids[mask == 0] == 0).all()


# --- KV-shared layers borrow their K/V through the cache --------------------


def test_baseline_loss_fn_forwards_real_shared_kv_slots():
    # Shared layers need one real slot per producer; Nones rebuild K/V; a repeated slot reads the last.
    from unsloth_zoo.mlx.utils import _SharedKVSlot

    seen, _batch = _run_loss("gemma4", kv_shared=20)
    caches = seen["cache"]
    assert caches is not None and len(caches) == 15
    assert all(isinstance(c, _SharedKVSlot) for c in caches)
    assert len({id(c) for c in caches}) == 15
    keys, values = object(), object()
    # The producer stores through `update_and_fetch`, shared layers read `state`.
    assert caches[0].offset == 0 and caches[0].borrow() is None
    assert caches[0].update_and_fetch(keys, values) == (keys, values)
    assert caches[0].state == (keys, values)


def test_a_natively_shared_backbone_gets_no_legacy_slots():
    """mlx-vlm 0.5.0+ shares K/V itself so _fix_gemma4_kv_sharing skips it; the legacy slot list is short by
    num_kv_shared_layers, so passing it as cache truncates the layer zip and drops the shared tail."""
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _build_shared_kv_caches

    def _model(layers, shared, native):
        backbone = SimpleNamespace(
            layers=[object() for _ in range(layers)],
            config=SimpleNamespace(num_kv_shared_layers=shared,
                                   model_type="gemma4_text"),
            first_kv_shared_layer_idx=layers - shared,
        )
        if native:                       # the marker mlx-vlm 0.5.0+ exposes
            backbone.previous_kvs = [None] * layers
        return SimpleNamespace(language_model=SimpleNamespace(model=backbone))

    # Native: no slots at all, so `cache` stays unset and every layer runs.
    assert _build_shared_kv_caches(_model(4, 2, native=True)) is None

    legacy = _build_shared_kv_caches(_model(4, 2, native=False))
    assert legacy is not None and len(legacy) == 2

    assert _build_shared_kv_caches(_model(4, 0, native=False)) is None
    assert _build_shared_kv_caches(_model(4, 0, native=True)) is None


# --- gemma3n: the ids-path embedding scale a merge leaves off ---------------


def _scale_probe(model_type, hidden_size=16):
    """Middle position carries a merged feature; the others are plain tokens."""
    from types import SimpleNamespace
    from unsloth_zoo.mlx import utils

    mx_ = _utils_mx()
    # All positions share one token id, so only a difference can flag the merged position.
    ids = mx_.array([[7, 7, 7]], dtype=mx_.int32)
    raw = mx_.ones((1, 3, hidden_size), dtype=mx_.float32)

    class _Backbone:
        config = SimpleNamespace(model_type=model_type, hidden_size=hidden_size)
        def embed_tokens(self, _ids): return raw

    merged = mx_.concatenate(
        [raw[:, :1], mx_.full((1, 1, hidden_size), 9.0), raw[:, 2:]], axis=1)
    out = utils._apply_vlm_embed_scale(
        SimpleNamespace(language_model=SimpleNamespace(model=_Backbone())),
        ids, merged)
    return np.asarray(out)[0], hidden_size ** 0.5


@pytest.mark.parametrize("model_type,scaled", [
    ("gemma3n_text", True),
    # gemma3_text is compensated in _run_hidden_stack; scaling it here would apply the factor twice.
    ("qwen2_vl", False), ("gemma3_text", False), ("gemma4_text", False),
])
def test_embed_scale_lifts_only_gemma3n_plain_tokens(model_type, scaled):
    out, scale = _scale_probe(model_type)
    assert out[0][0] == pytest.approx(scale if scaled else 1.0)
    assert out[2][0] == pytest.approx(scale if scaled else 1.0)
    # Merged features already carry the scaled magnitude; rescaling inflates.
    assert out[1][0] == pytest.approx(9.0)


def _baseline_scale_model(model_type, hidden_size=16):
    """Models mlx-vlm 0.4.4, whose __call__ re-embeds ids and drops supplied
    inputs_embeds, losing the sqrt(hidden_size) scale the ids path applies; 0.5.0+ forwards them."""
    from types import SimpleNamespace

    mx_ = _utils_mx()
    seen = {}

    class _Backbone:
        config = SimpleNamespace(model_type=model_type, hidden_size=hidden_size)
        def embed_tokens(self, ids):
            return mx_.ones((*ids.shape, hidden_size), dtype=mx_.float32)

    class _LanguageModel:
        model = _Backbone()

        def __call__(self, inputs=None, inputs_embeds=None, **kwargs):
            seen["forwarded"] = inputs_embeds
            seen["kwargs"] = kwargs
            width = (inputs_embeds if inputs_embeds is not None else inputs).shape[1]
            return SimpleNamespace(
                logits=mx_.zeros((1, width, 8), dtype=mx_.float32))

    class _Model:
        language_model = _LanguageModel()
        config = SimpleNamespace(model_type=model_type)

        def get_input_embeddings(self, inputs, pixel_values=None, **_kwargs):
            seen["merged"] = True
            return SimpleNamespace(
                inputs_embeds=_Backbone().embed_tokens(inputs))

        def __call__(self, inputs, pixel_values=None, **kwargs):
            seen["outer"] = kwargs
            # mlx-vlm 0.4.4 re-embeds from ids whatever it is handed; embed here so merged marks the loss merge.
            return self.language_model(
                inputs, inputs_embeds=_Backbone().embed_tokens(inputs),
            )

    return _Model(), seen, hidden_size ** 0.5


@pytest.mark.parametrize("model_type,rescaled", [
    ("gemma3n_text", True),
    ("qwen2_vl", False),
])
def test_the_baseline_loss_backend_restores_the_gemma3n_embed_scale(
        model_type, rescaled):
    """use_cce={True,False} must agree: _vlm_cce_forward merges and rescales itself, but ids on the baseline path
    skipped the factor, leaving text embeddings ~sqrt(hidden_size) times too small beside merged audio or image
    features."""
    from unsloth_zoo.mlx.utils import make_vlm_baseline_loss_fn

    mx_ = _utils_mx()
    model, seen, scale = _baseline_scale_model(model_type)
    ids = mx_.array([[3, 4, 5]], dtype=mx_.int32)
    loss_fn = make_vlm_baseline_loss_fn(model, ignore_token_ids=[])
    loss_fn(model, {
        "input_ids": ids,
        "attention_mask": mx_.ones((1, 3), dtype=mx_.int32),
        "labels": ids,
    })

    if not rescaled:
        # Other families keep the untouched ids path; the outer model is entered and does the embedding.
        assert "outer" in seen and "merged" not in seen
        assert seen["forwarded"] is not None
        assert np.asarray(seen["forwarded"])[0][0][0] == pytest.approx(1.0)
        return

    assert seen.get("merged"), "the loss backend never merged"
    embeds = seen.get("forwarded")
    assert embeds is not None, "the language model still received bare ids"
    # mlx-vlm 0.4.4 Model.__call__ drops rescaled embeddings, re-embeds from ids; factor arrives as 1.0.
    assert np.asarray(embeds)[0][0][0] == pytest.approx(scale)
    assert "outer" not in seen, (
        "the rescaled embeddings went through Model.__call__, which drops them "
        "on every mlx-vlm up to the declared floor"
    )


@pytest.mark.parametrize("model_type,call_forwards,forwarded", [
    ("gemma4", True, True), ("gemma4_unified", True, True),
    ("gemma4_unified", False, False), ("qwen3_vl", True, False),
])
def test_cce_forwards_mm_token_types_where_the_model_does(model_type, call_forwards, forwarded):
    """CCE loss passes `mm_token_type_ids` only where `Model.__call__` does."""
    from types import SimpleNamespace
    from unsloth_zoo.mlx.utils import _vlm_cce_forward

    mx_ = _utils_mx()
    seen = {}

    class _Backbone:
        config = SimpleNamespace(model_type=f"{model_type}_text")

        def __call__(self, inputs=None, inputs_embeds=None, mask=None, cache=None,
                     mm_token_type_ids=None, token_type_ids=None):
            seen["ids"] = mm_token_type_ids
            return inputs_embeds

    class _Model:
        language_model = SimpleNamespace(model=_Backbone())
        config = SimpleNamespace(model_type=model_type)

        def get_input_embeddings(self, inputs, pixel_values=None, **_kwargs):
            return SimpleNamespace(
                inputs_embeds=mx_.zeros((*inputs.shape, 4), dtype=mx_.float32))

    def forwarding_call(self, inputs, mm_token_type_ids=None, **_kwargs):
        return self.language_model.model(inputs, mm_token_type_ids=mm_token_type_ids)

    def dropping_call(self, inputs, **_kwargs):
        return self.language_model.model(inputs)

    _Model.__call__ = forwarding_call if call_forwards else dropping_call
    ids = mx_.array([[5, 6, 7, 8], [5, 6, 7, 8]], dtype=mx_.int32)
    types = mx_.array([[0, 1, 1, 0], [0, 0, 1, 1]], dtype=mx_.int32)
    _vlm_cce_forward(_Model(), {
        "input_ids": ids, "attention_mask": mx_.ones_like(ids), "mm_token_type_ids": types,
    })
    if forwarded:
        assert seen["ids"] is not None and seen["ids"].tolist() == types.tolist()
    else:
        assert seen["ids"] is None


# --- paligemma: a prefix-LM mask, not a padding outer product ---------------


def test_paligemma_mask_is_bidirectional_on_the_prefix_and_causal_on_the_suffix():
    """PaliGemma's own mask is an outer product of the padding mask, so with nothing padded the trained suffix reads the tokens after it (not causal)."""
    from unsloth_zoo.mlx.loader import (
        _VLM_MODEL_FIXUPS, _fix_paligemma_multimodal_causal_mask,
        _paligemma_prefix_lm_mask,
    )

    # Loading a VLM has to apply the correction, not just define it.
    assert _fix_paligemma_multimodal_causal_mask in _VLM_MODEL_FIXUPS

    mx_ = _utils_mx()
    seq = 8
    # 0 marks the prefix, 1 the suffix: the reverse of Gemma3's convention.
    token_type_ids = mx_.array([[0, 0, 0, 0, 1, 1, 0, 0]], dtype=mx_.int32)
    padding = mx_.array([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=mx_.int32)
    m = np.asarray(
        _paligemma_prefix_lm_mask(token_type_ids, padding)
    ).reshape(-1, seq, seq)[0].astype(bool)

    q_idx, kv_idx = np.indices(m.shape)
    real = np.asarray(padding)[0] == 1
    prefix = (np.asarray(token_type_ids)[0] == 0) & real
    both_real = real[q_idx] & real[kv_idx]
    both_prefix = prefix[q_idx] & prefix[kv_idx]
    ahead = q_idx < kv_idx
    # The suffix must stay causal: an outer-product mask would make every future position visible.
    assert not m[ahead & ~both_prefix & both_real].any()
    # The prefix stays bidirectional, which is what PaliGemma is trained for.
    assert m[both_prefix].all()
    # The past is always visible, so this is a mask and not all-zeros.
    assert m[(q_idx >= kv_idx) & both_real].all()
    # And the pads are excluded, which the outer product did do and this must too.
    assert not m[~both_real].any()


def test_paligemma_mask_is_left_alone_without_token_types():
    """Model.__call__ forwards no extra kwargs, so on the plain loss path token types never arrive and there is no prefix boundary to derive."""
    from types import SimpleNamespace
    from unsloth_zoo.mlx.loader import (
        _paligemma_causal_mask_wrapper, _paligemma_replace_mask,
    )

    mx_ = _utils_mx()
    outer_product = mx_.ones((1, 1, 4, 4), dtype=mx_.bool_)
    padding = mx_.ones((1, 4), dtype=mx_.int32)

    untouched = _paligemma_replace_mask(
        SimpleNamespace(attention_mask_4d=outer_product), None, padding)
    assert untouched.attention_mask_4d is outer_product
    text_mask = _paligemma_replace_mask(
        SimpleNamespace(attention_mask_4d=None),
        mx_.array([[0, 0, 1, 1], [0, 0, 0, 1]]), mx_.ones((2, 4)),
    ).attention_mask_4d
    visible = np.asarray(text_mask).reshape(2, 4, 4)
    assert visible[0, 0, 1] and visible[1, 0, 2]
    assert not visible[0, 0, 2] and not visible[1, 2, 3]
    replaced = _paligemma_replace_mask(
        SimpleNamespace(attention_mask_4d=outer_product),
        mx_.array([[0, 0, 1, 1]], dtype=mx_.int32), padding)
    assert replaced.attention_mask_4d is not outer_product
    assert not np.asarray(replaced.attention_mask_4d).reshape(4, 4)[2, 3]


@pytest.mark.parametrize("has_native_mask", [False, True])
def test_paligemma_embedder_wrapper_replaces_the_mask_it_wrapped(has_native_mask):
    """The wrapper is what reaches a loaded model, so it must pass the token types on rather than return upstream's mask untouched."""
    from types import SimpleNamespace
    from unsloth_zoo.mlx.loader import _paligemma_causal_mask_wrapper

    mx_ = _utils_mx()
    outer_product = mx_.ones((1, 1, 4, 4), dtype=mx_.bool_) if has_native_mask else None
    seen = {}

    def original(_self, input_ids=None, pixel_values=None, mask=None, **kwargs):
        seen["kwargs"] = kwargs
        return SimpleNamespace(attention_mask_4d=outer_product)

    wrapped = _paligemma_causal_mask_wrapper(original)
    got = wrapped(object(), mx_.zeros((1, 4), dtype=mx_.int32), None,
                  mx_.ones((1, 4), dtype=mx_.int32),
                  token_type_ids=mx_.array([[0, 0, 1, 1]], dtype=mx_.int32))
    assert "token_type_ids" in seen["kwargs"]
    # And its all-visible mask does not survive: the suffix cannot read ahead.
    assert got.attention_mask_4d is not outer_product
    assert not np.asarray(got.attention_mask_4d).reshape(4, 4)[2, 3]


@pytest.mark.parametrize("has_native_mask", [False, True])
def test_paligemma_plain_loss_path_also_gets_the_causal_suffix(has_native_mask):
    """Upstream's call embeds with three fixed arguments and drops the token types, so without threading them the use_cce=False path keeps leaking."""
    from types import SimpleNamespace
    from unsloth_zoo.mlx.loader import (
        _paligemma_call_wrapper, _paligemma_causal_mask_wrapper,
        _paligemma_pending_token_types,
    )

    mx_ = _utils_mx()
    outer_product = mx_.ones((1, 1, 4, 4), dtype=mx_.bool_) if has_native_mask else None
    padding = mx_.ones((1, 4), dtype=mx_.int32)
    seen = {}

    def upstream_embed(_self, input_ids=None, pixel_values=None, mask=None, **kw):
        return SimpleNamespace(attention_mask_4d=outer_product)

    class _Model:
        get_input_embeddings = _paligemma_causal_mask_wrapper(upstream_embed)

        def __call__(self, input_ids, pixel_values=None, mask=None, **kwargs):
            # Upstream drops kwargs here, exactly as PaliGemma does.
            seen["mask"] = self.get_input_embeddings(
                input_ids, pixel_values, mask).attention_mask_4d
            return seen["mask"]

    _Model.__call__ = _paligemma_call_wrapper(_Model.__call__)
    model = _Model()
    model(mx_.zeros((1, 4), dtype=mx_.int32), None, padding,
          token_type_ids=mx_.array([[0, 0, 1, 1]], dtype=mx_.int32))

    assert seen["mask"] is not outer_product
    assert not np.asarray(seen["mask"]).reshape(4, 4)[2, 3]
    assert _paligemma_pending_token_types() is None


class _FakePaligemma:
    """Upstream's __call__ embeds with three fixed arguments, so token types it is given never reach the embedder on their own."""

    outer_product = None          # set per test, so identity can be compared
    seen = None

    def get_input_embeddings(self, input_ids=None, pixel_values=None, mask=None,
                             **kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(attention_mask_4d=self.outer_product)

    def __call__(self, input_ids, pixel_values=None, mask=None, **kwargs):
        import threading
        from unsloth_zoo.mlx.loader import _paligemma_pending_token_types
        if self.seen is not None:
            self.seen[threading.current_thread().name] = \
                _paligemma_pending_token_types()
        return self.get_input_embeddings(input_ids, pixel_values, mask)


def test_paligemma_install_puts_both_wrappers_on_the_class():
    """Removing either assignment leaves its production loss path unfixed, so the install itself must be checked, not just the wrappers."""
    from unsloth_zoo.mlx.loader import _install_paligemma_causal_mask

    mx_ = _utils_mx()
    padding = mx_.ones((1, 4), dtype=mx_.int32)
    token_type_ids = mx_.array([[0, 0, 1, 1]], dtype=mx_.int32)

    class _Model(_FakePaligemma):
        outer_product = mx_.ones((1, 1, 4, 4), dtype=mx_.bool_)
        seen = {}

    assert _install_paligemma_causal_mask(_Model)
    model, ids = _Model(), mx_.zeros((1, 4), dtype=mx_.int32)

    # The plain path: the call wrapper has to carry the token types across.
    plain = model(ids, None, padding, token_type_ids=token_type_ids)
    assert not np.asarray(plain.attention_mask_4d).reshape(4, 4)[2, 3]
    # The cross-entropy path: the embedder wrapper receives them itself.
    direct = model.get_input_embeddings(
        ids, None, padding, token_type_ids=token_type_ids).attention_mask_4d
    assert not np.asarray(direct).reshape(4, 4)[2, 3]


def test_paligemma_token_types_do_not_cross_between_concurrent_callers():
    """One model can serve several concurrent callers, so token types must not live on the model, or one caller would read another's batch."""
    import threading
    from unsloth_zoo.mlx.loader import (
        _install_paligemma_causal_mask, _paligemma_pending_token_types,
    )

    mx_ = _utils_mx()
    padding = mx_.ones((1, 4), dtype=mx_.int32)
    entered = threading.Barrier(2)

    class _Model(_FakePaligemma):
        outer_product = mx_.ones((1, 1, 4, 4), dtype=mx_.bool_)
        seen = {}

        def __call__(self, *args, **kwargs):
            entered.wait(timeout=5)      # both callers inside their own call
            return _FakePaligemma.__call__(self, *args, **kwargs)

    assert _install_paligemma_causal_mask(_Model)
    model = _Model()
    marks = {"a": mx_.array([[0, 0, 1, 1]], dtype=mx_.int32),
             "b": mx_.array([[0, 1, 1, 1]], dtype=mx_.int32)}
    threads = [
        threading.Thread(name=name, target=model,
                         args=(mx_.zeros((1, 4), dtype=mx_.int32), None, padding),
                         kwargs={"token_type_ids": mark})
        for name, mark in marks.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    for name, mark in marks.items():
        assert _Model.seen[name] is mark, f"{name} saw another caller's batch"
    assert _paligemma_pending_token_types() is None


class _FakeGemmaAudioProcessor(_ConversationalPromptCompletionProcessor):
    """Gemma-style: one delimited soft-token run per clip."""
    tokenizer = type("_AudioTok", (_FakeTokenizer,), {
        "audio_token": "<audio_soft_token>",
        "_vocab": dict(_FakeTokenizer._vocab, **{"<audio_soft_token>": 300})})()
    feature_extractor = type("_Extractor", (), {"sampling_rate": 16000})()
    soft_tokens = 3
    def __init__(self, truncates=False):
        super().__init__()
        self.truncates = truncates
    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=False):
        # Real templates emit a placeholder per audio part.
        marked = [dict(m, content=[
            {"type": "text", "text": "<audio>"} if p.get("type") == "audio" else p
            for p in m.get("content", [])
        ] if isinstance(m.get("content"), list) else m.get("content", ""))
            for m in messages]
        return super().apply_chat_template(marked, tokenize=tokenize,
                                           add_generation_prompt=add_generation_prompt)
    def __call__(self, text, audio=None, max_length=None, **_kwargs):
        # Delimited (301/302) as real templates do, so runs stay separable.
        rows = [[101] + sum(([301] + [300] * self.soft_tokens + [302]
                             for _ in range(v.count("<audio>"))), []) + [11]
                for v in text]
        width = max(len(r) for r in rows)
        cut = max_length if self.truncates else width
        pad = lambda r, v: r + [v] * (width - len(r))
        out = {
            "input_ids": np.array([pad(r, 0) for r in rows], np.int32)[:, :cut],
            "attention_mask": np.array(
                [pad([1] * len(r), 0) for r in rows], np.int32)[:, :cut],
        }
        if audio:  # equal-length clips; ragged batches are qualification work
            feats = np.stack([np.asarray(c) for c in audio]).astype(np.float32)
            out["input_features"] = feats
            out["input_features_mask"] = np.ones(feats.shape, dtype=bool)
        return out


class _FakeAudioDecoder:  # datasets 4.x: output rate fixed at construction
    def __init__(self, data, sample_rate=16000):
        self._s = type("_D", (), {"data": data, "sample_rate": sample_rate})()
    def get_all_samples(self):
        return self._s


def _audio_row(clip, text="hi", placeholder_only=False):
    part = {"type": "audio"} if placeholder_only else {"type": "audio", "audio": clip}
    content = [part] if placeholder_only or clip is not None else []
    return {"messages": [
        {"role": "user", "content": content + [{"type": "text", "text": text}]},
        {"role": "assistant", "content": "ok"}]}


def _qualify(monkeypatch, processor=None, version=None):
    from unsloth_zoo.mlx import utils as mlx_utils
    family = mlx_utils._audio_family_from_processor(
        processor or _FakeGemmaAudioProcessor())
    pinned = version or mlx_utils._installed_mlx_vlm_version()
    monkeypatch.setattr(mlx_utils, "_AUDIO_QUALIFIED_FAMILIES",
                        {family: mlx_utils._AudioVersions(pinned)})


@pytest.mark.parametrize("gate,message", [
    ({}, "not enabled for any model family"),
    ({"otherfam": frozenset({"9.9.9"})}, "is not supported for"),
    (None, "only been verified"),
])
def test_audio_gate_refuses_unverified_family_or_version(monkeypatch, gate, message):
    from unsloth_zoo.mlx import utils as mlx_utils
    if gate is None:  # this family, but a version nothing was probed on
        _qualify(monkeypatch, version="0.0.1-never")
    else:
        monkeypatch.setattr(mlx_utils, "_AUDIO_QUALIFIED_FAMILIES", gate)
    with pytest.raises(NotImplementedError, match=message):
        _finalized_collate([_audio_row(_CLIP)], _FakeGemmaAudioProcessor(), 16, None)


_MONO = np.full(10, 0.5, dtype=np.float32)
_STEREO = np.stack([np.zeros(10, np.float32), np.ones(10, np.float32)])
_CLIP = {"array": _MONO, "sampling_rate": 16000}


def _audio_hiding_plan_kwargs(**extra):
    dataset = [
        {"audio": [{"array": np.zeros(1600, dtype=np.float32),
                    "sampling_rate": 16000}],
         "text": "a"},
    ]
    return dict(
        dataset=dataset,
        processor=_FakeProcessor(),
        config={"image_size": 16, "image_token_id": 200},
        batch_size=1,
        max_seq_length=8,
        formatting_func=lambda row: {"text": row["text"]},
        **extra,
    )


def test_batch_plan_gates_audio_a_formatter_hides_under_response_masking():
    """With a response mask the plan filters rows first, formatting there and collating with no formatter, so it needs the same audio gate."""
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    with pytest.raises((NotImplementedError, ValueError), match="audio"):
        _create_vlm_batch_plan(**_audio_hiding_plan_kwargs(
            response_mask_fn=lambda b: {"labels": b["input_ids"]},
        ))


def test_batch_plan_gates_audio_that_a_formatter_would_hide():
    """The plan formats at construction and collates with no formatter, so the collation gate never sees the audio the user supplied."""
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    dataset = [
        {"audio": [{"array": np.zeros(1600, dtype=np.float32),
                    "sampling_rate": 16000}],
         "text": "a"},
    ]
    with pytest.raises((NotImplementedError, ValueError), match="audio"):
        _create_vlm_batch_plan(
            dataset=dataset,
            processor=_FakeProcessor(),
            config={"image_size": 16, "image_token_id": 200},
            batch_size=1,
            max_seq_length=8,
            formatting_func=lambda row: {"text": row["text"]},
        )


# Channel-first stereo averages to one mono waveform, never a concatenation of both channels.
@pytest.mark.parametrize("clip", [_CLIP, _FakeAudioDecoder(_MONO),
                                  _FakeAudioDecoder(_STEREO)],
                         ids=["datasets3_mapping", "datasets4_decoder", "stereo"])
def test_audio_source_forms_reach_the_processor_as_mono(monkeypatch, clip):
    _qualify(monkeypatch)
    row = _audio_row(clip)
    feats = np.asarray(_finalized_collate([row], _FakeGemmaAudioProcessor(),
                                          16, None)["input_features"])
    assert feats.shape == (1, 10) and np.allclose(feats[0], 0.5)
    # A bare message list must reach extraction; a dict rendering with no audio placeholder is refused.
    bare = _finalized_collate([row["messages"]], _FakeGemmaAudioProcessor(), 16, None)
    assert np.asarray(bare["input_features"]).shape[0] == 1
    with pytest.raises(ValueError, match="0 placeholder run"):
        _finalized_collate([dict(row["messages"][0], text="hi")],
                           _FakeGemmaAudioProcessor(), 16, None)


def test_multiple_clips_keep_their_order_and_untyped_parts_count(monkeypatch):
    _qualify(monkeypatch)
    quiet = {"array": np.full(10, 0.25, np.float32), "sampling_rate": 16000}
    loud = {"array": np.full(10, 0.75, np.float32), "sampling_rate": 16000}
    row = {"messages": [{"role": "user", "content": [
        {"type": "audio", "audio": quiet},
        {"audio": loud},
        {"type": "text", "text": "hi"}]}, {"role": "assistant", "content": "ok"}]}
    feats = np.asarray(_finalized_collate([row], _FakeGemmaAudioProcessor(),
                                          32, None)["input_features"])
    # Clip order must survive extraction, or features pair with the wrong runs.
    assert np.allclose(feats[0], 0.25) and np.allclose(feats[1], 0.75)


# over_cap models a processor diverting truncation to its audio extractor.
@pytest.mark.parametrize("clip,message,max_len", [
    ({"path": "a.wav", "bytes": b""}, "datasets.Audio", 16),
    (_MONO, "must carry their sampling rate", 16),  # no rate: untrustworthy
    ({"array": _MONO, "sampling_rate": 8000}, "8000 Hz", 16),
    (None, "no audio data", 16),
    (_CLIP, "did not apply truncation", 3),
], ids=["undecoded", "no_rate", "rate_mismatch", "no_data", "over_cap"])
def test_unusable_audio_rows_are_rejected(monkeypatch, clip, message, max_len):
    processor = _FakeGemmaAudioProcessor()
    _qualify(monkeypatch, processor=processor)
    row = _audio_row(clip, placeholder_only=clip is None)
    with pytest.raises(ValueError, match=message):
        _finalized_collate([row], processor, max_len, None)


def test_an_audio_free_row_over_the_cap_still_collates(monkeypatch):
    """over_cap refusal is for audio rows; an omni checkpoint resolves its soft token regardless, so without a
    clip-count guard the cap would refuse text and image training too; rows wider than max_seq_length are planned
    for, not rejected."""
    processor = _FakeGemmaAudioProcessor()
    _qualify(monkeypatch, processor=processor)
    row = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": "ok"}]}

    batch = _finalized_collate([row], processor, 1, None)
    ids = np.asarray(batch["input_ids"])
    assert ids.shape[0] == 1
    assert int(np.asarray(batch["attention_mask"]).sum()) > 1, (
        "the row is deliberately wider than the cap it was collated under"
    )


def test_fixed_budget_families_reject_shortened_runs(monkeypatch):
    class _Budgeted(_FakeGemmaAudioProcessor):
        audio_seq_length = 3

    processor = _Budgeted(truncates=True)
    _qualify(monkeypatch, processor=processor)
    # Truncation leaves 2 of 3 placeholders, one run survives, so only the budget reveals the clipping.
    with pytest.raises(ValueError, match="merges 3 per clip"):
        _finalized_collate([_audio_row(_CLIP)], processor, 4, None)


def test_a_prompt_completion_combine_cannot_clip_a_fixed_budget_run(monkeypatch):
    """The combine truncates after the halves are checked, so it can cut a run short; one run per clip still survives,
    so the budget must reach the post-combine check too."""
    class _Budgeted(_FakeGemmaAudioProcessor):
        audio_seq_length = 3

    processor = _Budgeted()
    _qualify(monkeypatch, processor=processor)
    # Each half passes untruncated; the combined row is cut to 2 of 3, which the count check accepts.
    with pytest.raises(ValueError, match="merges 3 per clip"):
        _finalized_collate([_PC_AUDIO_ROW], processor, 4, None,
                           return_prompt_completion=True)


def test_processors_taking_audio_pairs_are_accommodated(monkeypatch):
    """Some processors want (samples, rate) pairs and reject add_special_tokens."""
    class _PairsOnly(_FakeGemmaAudioProcessor):
        """Takes (samples, rate) pairs, no add_special_tokens, like phi4mm; rate comes only from extraction."""
        feature_extractor = None
        seen = {}

        def __call__(self, text, audio=None, padding=True, return_tensors="np",
                     truncation=False, max_length=None):
            # Accepts neither add_special_tokens nor padding_side, like phi4mm.
            self.seen["pairs"] = [isinstance(c, tuple) for c in (audio or [])]
            if audio and not all(self.seen["pairs"]):
                raise ValueError("too many values to unpack (expected 2)")
            self.seen["rates"] = [r for _, r in (audio or [])]
            return _FakeGemmaAudioProcessor.__call__(
                self, text, [s for s, _ in (audio or [])], max_length)

    processor = _PairsOnly()
    _qualify(monkeypatch, processor=processor)
    batch = _finalized_collate([_audio_row(_CLIP)], processor, 16, None)
    assert "input_features" in batch
    # The paired form is retried with the rate extraction verified.
    assert processor.seen["pairs"] == [True] and processor.seen["rates"] == [16000]
    # Prompt/completion also sends padding_side: one-at-a-time recovery fails.
    pc_row = {"prompt": _audio_row(_CLIP)["messages"][:1],
              "completion": [{"role": "assistant", "content": "ok"}]}
    batch, is_pc = _finalized_collate([pc_row], processor, 16, None,
                                      return_prompt_completion=True)
    assert is_pc and "input_features" in batch


def test_placeholders_without_features_are_rejected(monkeypatch):
    _qualify(monkeypatch)
    # Pre-rendered text can keep the placeholder after the clip is gone.
    with pytest.raises(ValueError) as caught:
        _finalized_collate([{"raw": "x"}], _FakeGemmaAudioProcessor(), 16, None,
                           formatting_func=lambda _: {"text": "<audio>hi"})
    message = str(caught.value)
    assert "returned no audio features" in message
    # The processor is healthy and never saw a clip, so the message has to reach that cause; only the hedge introducing
    # the checkpoint as an example is pinned, not every blame wording.
    assert "never received" in message
    assert "for instance the checkpoint" in message


def test_a_checkpoint_that_drops_its_audio_is_named_as_the_cause(monkeypatch):
    """An export whose preprocessor config omits its audio half accepts audio and skips it, so the refusal must name the checkpoint, not the dataset."""
    class _Drops(_FakeGemmaAudioProcessor):
        def __call__(self, text, audio=None, max_length=None, **kwargs):
            out = super().__call__(text, audio, max_length, **kwargs)
            out.pop("input_features", None)
            out.pop("input_features_mask", None)
            return out

    processor = _Drops()
    _qualify(monkeypatch, processor=processor)
    audio_row = dict(_audio_row(None, placeholder_only=True), audio=_CLIP)
    with pytest.raises(ValueError) as caught:
        _finalized_collate([audio_row], processor, 16, None)
    message = str(caught.value)
    assert "preprocessor configuration" in message
    assert "audio feature extractor" in message
    # Actionable, not just diagnostic.
    assert "train on the text and image parts" in message
    # One message serves both callers; the other has a healthy processor, so the checkpoint stays introduced as an example.
    assert "for instance the checkpoint" in message
    assert "never received" in message


def test_audio_placeholders_masked_and_mixed_batches_collate(monkeypatch):
    from unsloth_zoo.mlx.utils import _get_vlm_ignore_token_ids
    _qualify(monkeypatch)
    processor = _FakeGemmaAudioProcessor()
    audio_row = dict(_audio_row(None, placeholder_only=True), audio=_CLIP)
    batch = _finalized_collate(
        [audio_row, _audio_row(None, text="plain")], processor, 16, None,
        ignore_token_ids=_get_vlm_ignore_token_ids(processor=processor))
    ids, labels = np.asarray(batch["input_ids"]), np.asarray(batch["labels"])
    # The column feeds only the row carrying the placeholder.
    assert ids.shape[0] == 2 and np.asarray(batch["input_features"]).shape[0] == 1
    assert (ids[1] != 300).all() and (labels[ids == 300] == -100).all()


_PC_AUDIO_ROW = {
    "prompt": [{"role": "user", "content": [
        {"type": "audio", "audio": _CLIP},
        {"type": "text", "text": "transcribe"}]}],
    "completion": [{"role": "assistant", "content": "done"}],
}


def test_prompt_completion_audio_rides_the_prompt_half(monkeypatch):
    _qualify(monkeypatch)
    batch, is_pc = _finalized_collate([_PC_AUDIO_ROW], _FakeGemmaAudioProcessor(),
                                      16, None, return_prompt_completion=True)
    assert is_pc and "input_features" in batch
    # The host combine re-verifies after truncating: here the run is dropped.
    with pytest.raises(ValueError, match="0 placeholder run"):
        _finalized_collate([_PC_AUDIO_ROW], _FakeGemmaAudioProcessor(truncates=True),
                           2, None, return_prompt_completion=True)
    # Audio may not sit in the completion half, payload or not.
    for part in ({"type": "audio", "audio": _CLIP}, {"type": "audio"}):
        moved = {"prompt": [{"role": "user",
                             "content": [{"type": "text", "text": "q"}]}],
                 "completion": [{"role": "assistant", "content": [part]}]}
        with pytest.raises(ValueError, match="audio in the completion half"):
            _finalized_collate([moved], _FakeGemmaAudioProcessor(), 16, None,
                               return_prompt_completion=True)


def test_prompt_completion_refuses_audio_stated_as_spans(monkeypatch):
    """A span is an absolute coordinate into the half it was measured on, yet the combine joins halves before flushing
    and truncating, so stated spans would misplace audio."""
    class _Spans(_FakeGemmaAudioProcessor):
        def __call__(self, text, audio=None, max_length=None, **kwargs):
            out = super().__call__(text, audio, max_length, **kwargs)
            out["audio_bounds"] = [
                np.array([[1, 4]] * v.count("<audio>"), np.int32) for v in text
            ]
            return out

    processor = _Spans()
    _qualify(monkeypatch, processor=processor)
    with pytest.raises(NotImplementedError,
                       match="spans, which prompt/completion collation can move"):
        _finalized_collate([_PC_AUDIO_ROW], processor, 16, None,
                           return_prompt_completion=True)
    # Only audio rows are refused; the format itself still works for this family.
    text_only = {"prompt": [{"role": "user", "content": "q"}],
                 "completion": [{"role": "assistant", "content": "a"}]}
    _finalized_collate([text_only], processor, 16, None,
                       return_prompt_completion=True)
    _finalized_collate([text_only, text_only], processor, 16, None,
                       return_prompt_completion=True)
    # The audio is on the later row: a first-row check would let this through.
    with pytest.raises(NotImplementedError,
                       match="spans, which prompt/completion collation can move"):
        _finalized_collate([text_only, _PC_AUDIO_ROW], processor, 16, None,
                           return_prompt_completion=True)


def test_the_deferred_combine_carries_the_fixed_budget_too(monkeypatch):
    """MLX-valued halves defer the combine to the consumer thread, so the fixed budget must survive the carrier too; the count check alone would accept a cut run."""
    import mlx.core as current_mx
    if current_mx is not mx:
        pytest.skip("requires real MLX runtime without mlx_simulation monkeypatch")
    from unsloth_zoo.mlx.utils import _collate_vlm_batch, _finalize_vlm_batch

    class _BudgetedMLXValued(_FakeGemmaAudioProcessor):
        audio_seq_length = 3

        def __call__(self, text, audio=None, max_length=None, **_kw):
            return {k: mx.array(v)
                    for k, v in super().__call__(text, audio, max_length).items()}

    processor = _BudgetedMLXValued()
    _qualify(monkeypatch, processor=processor)
    staged, _ = _collate_vlm_batch([_PC_AUDIO_ROW], processor, 4, None,
                                   reject_mlx_valued=True,
                                   return_prompt_completion=True)
    assert staged.pc_audio == ([1], [300], 3)
    # The combine truncates to 4, cutting the run to 2 of 3.
    with pytest.raises(ValueError, match="merges 3 per clip"):
        _finalize_vlm_batch(staged)


def test_deferred_prompt_completion_staging_rechecks_audio_runs(monkeypatch):
    """Production must build the pc_audio carrier and honor it at finalize."""
    import mlx.core as current_mx
    if current_mx is not mx:
        pytest.skip("requires real MLX runtime without mlx_simulation monkeypatch")
    from unsloth_zoo.mlx.utils import _collate_vlm_batch, _finalize_vlm_batch

    class _MLXValued(_FakeGemmaAudioProcessor):
        def __call__(self, text, audio=None, max_length=None, **_kw):
            return {k: mx.array(v)
                    for k, v in super().__call__(text, audio, max_length).items()}

    processor = _MLXValued()
    _qualify(monkeypatch, processor=processor)
    staged, _ = _collate_vlm_batch([_PC_AUDIO_ROW], processor, 2, None,
                                   reject_mlx_valued=True,
                                   return_prompt_completion=True)
    # MLX-valued halves defer the combine, so the counts must ride pc_audio for the post-combine check on the consumer
    # thread; this family has no fixed budget, so the third slot is empty.
    assert staged.pc_opaque is not None
    assert staged.pc_audio == ([1], [300], None)
    # Truncation drops the run; the deferred check must catch it.
    with pytest.raises(ValueError, match="0 placeholder run"):
        _finalize_vlm_batch(staged)


def test_audio_merge_compacts_valid_features_per_row():
    """Padded rows must not spill their tails into the next row's placeholders."""
    import mlx.core as mx_
    from unsloth_zoo.mlx.utils import _compact_audio_features

    embeds = mx_.array([[[1.0], [2.0], [9.0]], [[3.0], [4.0], [5.0]]])
    padded = mx_.array([[False, False, True], [False, False, False]])
    # Row 0 keeps 2 of 3 positions and row 1 keeps 3; compaction takes the valid positions in row order so the merge's running count lines up.
    out = _compact_audio_features(embeds, padded, [2, 3])
    assert out.flatten().tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    # Each row must pair exactly: clip counts [2, 3] against rows [3, 2] sum to five either way, yet everything after the first position is mispaired.
    with pytest.raises(ValueError, match="cannot be paired for this row"):
        _compact_audio_features(embeds, padded, [3, 2])
    with pytest.raises(ValueError, match="cannot be paired for this row"):
        _compact_audio_features(embeds, padded, [2, 4])


def test_qualified_families_carry_their_probed_requirements():
    """Gemma 4 floor is 0.6.2: below it mlx-vlm cannot load E2B, whose KV-shared layers ship no k_proj/v_proj/k_norm;
    mlx-vlm built those regardless until Blaizzy/mlx-vlm 1301."""
    from unsloth_zoo.mlx import utils as mlx_utils

    versions = mlx_utils._AudioVersions
    assert mlx_utils._AUDIO_QUALIFIED_FAMILIES == {
        "gemma3n": versions("0.4.4"),
        "gemma4": versions("0.6.2"),
        "gemma4_unified": versions("0.6.5"),
        "nemotron_h_nano_omni": versions("0.6.10"),
        "qwen3_omni_moe": versions("0.6.7"),
        "phi4mm": versions("0.4.4"),
        "minicpmo": versions("0.4.4"),
        "lfm3_audio": versions("0.7.11"),
        "lfm3_omni": versions("0.7.11"),
    }


@pytest.mark.parametrize("installed,admitted", [
    ("0.4.4", False),        # loads nothing: 60 KV-shared tensors missing
    ("0.5.0", False),
    ("0.6.0", False),
    ("0.6.1", False),        # last release before #1301
    ("0.6.2", True),         # #1301: KV-shared layers stop building k/v proj
    ("0.6.3", True),
    ("0.6.4", True),         # double conv transpose, undone by loader.py (PR 879)
    ("0.6.5", True),         # later compatible final releases follow the floor
    ("0.6.2.post1", False),  # post-releases and prereleases were not probed
    ("0.6.2rc1", False),
])
def test_gemma4_admits_final_releases_from_the_loadable_floor(
        installed, admitted):
    """The boundary, measured rather than argued.

    Every released row from 0.4.4 to 0.6.4 was run end to end on macos-14
    against mlx-community/gemma-4-e2b-it-4bit: model load, placeholder counts
    against what the audio tower returns, and two clips giving two losses.
    0.6.1 red, 0.6.2 green.

    Later compatible final releases follow the package resolver policy.
    """
    from unsloth_zoo.mlx import utils as mlx_utils

    floor = mlx_utils._AUDIO_QUALIFIED_FAMILIES["gemma4"]
    assert floor.admits(installed) is admitted, installed


@pytest.mark.parametrize("installed,admitted", [
    ("0.4.3", False),        # below the probed floor
    ("0.4.4", True),         # the probed version
    ("0.5.0", True),
    ("0.6.4", True),
    ("0.6.5", True),
    ("99.0.0", True),        # no manually maintained release ceiling
    ("0.5.0rc1", False),     # prereleases above the floor: never qualified
    ("0.4.5.dev0", False),
    ("0.4.4.post1", False),  # nor post-releases or local builds
    ("0.6.4.post1", False),
    ("0.4.4+local", False),
    ("", False),             # unreadable: not evidence of anything
    ("not-a-version", False),
])
def test_the_gate_admits_final_releases_at_or_above_its_floor(installed, admitted):
    from unsloth_zoo.mlx import utils as mlx_utils

    floor = mlx_utils._AUDIO_QUALIFIED_FAMILIES["gemma3n"]
    assert floor.admits(installed) is admitted, installed


@pytest.mark.parametrize("installed,allowed", [
    ("0.4.3", False),
    ("0.4.4", True),
    ("0.4.4.post1", False),
    ("0.5.0", True),
    ("0.5.0rc1", False),
    ("0.6.4", True),
    ("0.6.5", True),
    ("99.0.0", True),
])
def test_the_gate_itself_honours_the_floor_not_just_the_version_object(
        monkeypatch, installed, allowed):
    """Drives _check_audio_family_gate, not _AudioVersions.admits, because whether an audio row trains or is refused is decided in the gate."""
    from unsloth_zoo.mlx import utils as mlx_utils

    monkeypatch.setattr(mlx_utils, "_AUDIO_MIN_TRANSFORMERS", {})
    monkeypatch.setattr(mlx_utils, "_installed_mlx_vlm_version",
                        lambda: installed)
    gemma3n_like = type("Proc", (), {})
    gemma3n_like.__module__ = "mlx_vlm.models.gemma3n.processing_gemma3n"

    if allowed:
        assert mlx_utils._check_audio_family_gate(gemma3n_like()) == "gemma3n"
    else:
        with pytest.raises(NotImplementedError, match="only been verified"):
            mlx_utils._check_audio_family_gate(gemma3n_like())


def test_only_a_published_final_release_is_at_or_above_the_floor():
    """Only final releases qualify: post-releases and local builds are not enforced to match the code, and mlx-vlm has
    published no prerelease, post-release or local build across 73 releases."""
    from unsloth_zoo.mlx import utils as mlx_utils

    gemma4 = mlx_utils._AUDIO_QUALIFIED_FAMILIES["gemma4"]
    assert gemma4.admits("0.6.2") is True
    for unqualified in ("0.6.2.post1", "0.6.2.post2", "0.6.2+local",
                        "0.6.2rc1", "0.6.2.dev0"):
        assert gemma4.admits(unqualified) is False, unqualified
    # The measured floor stays closed while later compatible finals stay open.
    assert gemma4.admits("0.6.1") is False
    assert gemma4.admits("99.0.0") is True


def test_new_audio_families_start_at_their_complete_audio_implementation(monkeypatch):
    from unsloth_zoo.mlx import utils as mlx_utils
    def make_processor(module):
        cls = type("Processor", (), {})
        cls.__module__ = f"mlx_vlm.models.{module}.processing_{module}"
        return cls()
    unified = make_processor("gemma4_unified")
    assert mlx_utils._audio_family_from_processor(unified) == "gemma4_unified"
    for processor, family, floor, below in (
        (unified, "gemma4_unified", "0.6.5", "0.6.4"),
        (make_processor("nemotron_h_nano_omni"), "nemotron_h_nano_omni", "0.6.10", "0.6.7"),
        (make_processor("qwen3_omni_moe"), "qwen3_omni_moe", "0.6.7", "0.6.6"),
    ):
        monkeypatch.setattr(
            mlx_utils, "_installed_mlx_vlm_version", lambda floor=floor: floor,
        )
        assert mlx_utils._check_audio_family_gate(processor) == family
        monkeypatch.setattr(
            mlx_utils, "_installed_mlx_vlm_version", lambda: "99.0.0",
        )
        assert mlx_utils._check_audio_family_gate(processor) == family
        monkeypatch.setattr(
            mlx_utils, "_installed_mlx_vlm_version", lambda below=below: below,
        )
        with pytest.raises(NotImplementedError, match="only been verified"):
            mlx_utils._check_audio_family_gate(processor)


def test_diffusion_gemma_uses_the_generic_unsupported_family_refusal():
    from unsloth_zoo.mlx import utils as mlx_utils
    processor = type("DiffusionGemmaProcessor", (), {})
    processor.__module__ = "mlx_vlm.models.diffusion_gemma.processing_diffusion_gemma"
    with pytest.raises(
        NotImplementedError,
        match="audio training is not supported for 'diffusion_gemma'",
    ) as excinfo:
        mlx_utils._check_audio_family_gate(processor())
    assert "published checkpoint" not in str(excinfo.value)


def test_the_transformers_floor_refuses_a_prerelease_for_the_right_reason(
        monkeypatch):
    """Parsing with int() per version part rejected 5.5rc1 and v5.5.0 as unreadable; prereleases stay refused as the
    older version they sort to, since older transformers expand audio tokens differently."""
    import sys
    import types

    from unsloth_zoo.mlx import utils as mlx_utils

    mlx_utils._check_audio_transformers_floor("gemma3n")  # no floor recorded

    def _pin(spelling):
        fake = types.ModuleType("transformers")
        fake.__version__ = spelling
        monkeypatch.setitem(sys.modules, "transformers", fake)

    for spelling in ("5.5.0", "v5.5.0", "5.6.0", "5.5.1"):
        _pin(spelling)
        mlx_utils._check_audio_transformers_floor("gemma4")  # must not raise

    # Older releases, and prereleases of the floor, are refused as such.
    for spelling in ("4.57.6", "5.4.0", "5.5rc1", "5.5.0.dev0"):
        _pin(spelling)
        with pytest.raises(NotImplementedError, match="was verified on"):
            mlx_utils._check_audio_transformers_floor("gemma4")

    # Only an unreadable version reports that reason now.
    _pin("not-a-version")
    with pytest.raises(NotImplementedError, match="could not be determined"):
        mlx_utils._check_audio_transformers_floor("gemma4")


class _Gemma4Extractor:
    """Gemma 4 framing for mlx-vlm 0.4.4 and 0.5.0, both padding to a multiple of 128 samples; 0.5.0 adds semicausal
    left-pad and marks a frame valid only if its whole window is real audio. Frame counts and mask sums match; mel
    values are not modelled."""
    sampling_rate = 16000
    frame_length, hop_length, pad_multiple = 320, 160, 128

    def __init__(self, semicausal_pad, emit_mask=True):
        self.semicausal_pad = semicausal_pad
        self.emit_mask = emit_mask

    def __call__(self, waveforms, sampling_rate=None, return_attention_mask=True):
        lengths = [len(w) for w in waveforms]
        target = max(lengths)
        if target % self.pad_multiple:
            target = (target // self.pad_multiple + 1) * self.pad_multiple
        left = self.frame_length // 2 if self.semicausal_pad else 0
        frames = (target + left - (self.frame_length + 1)) // self.hop_length + 1
        out = {"input_features": np.zeros(
            (len(waveforms), max(frames, 0), 128), np.float32)}
        if self.emit_mask:
            offsets = np.arange(max(frames, 0)) * self.hop_length
            out["input_features_mask"] = np.stack([
                (offsets + self.frame_length < length + left) if left
                else (offsets < length)
                for length in lengths
            ])
        return out


class Gemma4Processor:  # named as mlx-vlm's, so the family resolves to gemma4
    tokenizer = type("_AudioTok", (_FakeTokenizer,), {
        "audio_token": "<|audio|>",
        "_vocab": dict(_FakeTokenizer._vocab, **{"<|audio|>": 300})})()

    def __init__(self, extractor):
        self.feature_extractor = extractor

    def _compute_audio_num_tokens(self, waveform, sampling_rate):
        raise AssertionError("the shipped duration rule must not be reached")

    def __call__(self, text=None, audio=None, **_kwargs):
        extracted = self.feature_extractor(audio, sampling_rate=16000)
        runs = [[101] + [300] * self._compute_audio_num_tokens(clip, 16000) + [11]
                for clip in audio]
        width = max(len(run) for run in runs)
        return {
            "input_ids": np.array(
                [run + [0] * (width - len(run)) for run in runs], np.int32),
            "attention_mask": np.array(
                [[1] * len(run) + [0] * (width - len(run)) for run in runs],
                np.int32),
            "input_features": extracted["input_features"],
            "input_features_mask": extracted["input_features_mask"],
        }


class _ForwardsTheHook(Gemma4Processor):
    """Keeps its own attributes but forwards writes to _compute_audio_num_tokens to the origin; any other attribute name stays an independent copy."""
    def __setattr__(self, name, value):
        origin = self.__dict__.get("_origin")
        if origin is not None and name == "_compute_audio_num_tokens":
            return setattr(origin, name, value)
        return object.__setattr__(self, name, value)

    def __delattr__(self, name):
        origin = self.__dict__.get("_origin")
        if origin is not None and name == "_compute_audio_num_tokens":
            return delattr(origin, name)
        return object.__delattr__(self, name)

    def __copy__(self):
        twin = type(self)(self.feature_extractor)
        object.__setattr__(twin, "_origin", self)
        return twin


@pytest.mark.parametrize("samples,reference,floor_044,mask_blind", [
    # At 5.855 s, ceil(duration / 40 ms) gives 147 like the reference, but 0.4.4 emits 146, so copying the formula predicts a frame never produced.
    (93680, 147, 146, 147),
    # 2.245 s: both extractors emit 56; only the duration rule is over, at 57.
    (35920, 56, 56, 56),
    # The reference's trailing frames are all padding at this length, so counting frames instead of the mask gives two, not one.
    (769, 1, 1, 2),
])
def test_gemma4_audio_placeholders_track_the_installed_extractor(
        samples, reference, floor_044, mask_blind):
    from unsloth_zoo.mlx import utils as mlx_utils

    clip = np.zeros(samples, dtype=np.float32)
    counts = []
    for semicausal_pad in (True, False):
        processor = Gemma4Processor(_Gemma4Extractor(semicausal_pad))
        mlx_utils._repair_gemma4_audio_processor(processor)
        counts.append(processor._compute_audio_num_tokens(clip, 16000))
    assert counts == [reference, floor_044]

    # mask_blind is what a count ignoring the mask would produce; the cases where it differs from the reference show the mask is load-bearing.
    frames = _Gemma4Extractor(True)([clip])["input_features"].shape[1]
    assert mlx_utils._gemma4_audio_encoder_positions(
        np.ones(frames, dtype=bool)) == mask_blind
    # With no mask from the extractor the encoder has none either, so every frame counts and gives the same number as the mask-blind count.
    maskless = Gemma4Processor(_Gemma4Extractor(True, emit_mask=False))
    mlx_utils._repair_gemma4_audio_processor(maskless)
    assert maskless._compute_audio_num_tokens(clip, 16000) == mask_blind


@pytest.mark.parametrize("order", [(93680, 35920), (35920, 93680)])
@pytest.mark.parametrize("emit_mask", [True, False])
def test_padded_audio_batch_masks_each_clip_to_its_own_audio(order, emit_mask):
    """Batch padding must not hand a short clip frames that are silence."""
    from unsloth_zoo.mlx import utils as mlx_utils

    # Covers the 0.4.4 mask rule being corrected and an extractor reporting no mask: once a batch is padded, padding looks like real audio either way.
    extractor = _Gemma4Extractor(False, emit_mask=emit_mask)
    processor = Gemma4Processor(extractor)
    clips = [np.zeros(samples, np.float32) for samples in order]
    solo = [223 if samples == 35920 else 584 for samples in order]

    batched = dict(extractor(clips))
    as_collated = batched.get("input_features_mask")
    features = batched["input_features"]
    if emit_mask:
        # The short clip keeps two frames of pure padding, and how many it keeps depends on what it was batched against.
        assert sorted(int(m.sum()) for m in as_collated) == [225, 584]

    corrected = mlx_utils._audio_repaired_processor(processor)
    repaired = mlx_utils._repair_audio_batch(batched, clips, corrected)
    counts = [corrected._compute_audio_num_tokens(clip, 16000) for clip in clips]
    mask = repaired["input_features_mask"]
    # Checks the kept frames, not just the count: they must be that clip's own at its own offsets, or the encoder reads silence for real audio.
    assert mask.shape == (2, 584) and mask.dtype == np.dtype(bool)
    for row, keep in enumerate(solo):
        assert mask[row][:keep].all() and not mask[row][keep:].any()
    # Each row's surviving positions match the run written for its clip, and the feature rows those positions index are still present.
    assert [mlx_utils._gemma4_audio_encoder_positions(row)
            for row in mask] == counts
    assert repaired["input_features"] is features

    # The mask is left alone when the processor's count is; a clip list that does not pair with the feature rows, in
    # either direction, is left alone too, so collation reports the mismatch instead of a plausible mask hiding it.
    three = [*clips, np.zeros(74000, np.float32)]
    left_alone = [
        mlx_utils._repair_audio_batch(dict(extractor(clips)), clips, processor),
        mlx_utils._repair_audio_batch(dict(extractor(clips)), three, corrected),
        mlx_utils._repair_audio_batch(dict(extractor(three)), clips, corrected),
    ]
    for untouched, source in zip(left_alone, (clips, clips, three)):
        expected = extractor(source).get("input_features_mask")
        assert (untouched.get("input_features_mask") is None if not emit_mask
                else untouched["input_features_mask"].tolist()
                == expected.tolist())

    # A mask that does not cover its features must not be left to broadcast, since no other check compares the two.
    if emit_mask:
        for batch_clips in (clips, clips[:1]):
            ragged = dict(extractor(batch_clips))
            ragged["input_features_mask"] = (
                ragged["input_features_mask"][:, :1])
            with pytest.raises(ValueError, match="paired with their clips"):
                mlx_utils._repair_audio_batch(ragged, batch_clips, corrected)


def test_collation_repairs_the_audio_batch_before_the_model_sees_it():
    import pickle

    from unsloth_zoo.mlx import utils as mlx_utils

    processor = Gemma4Processor(_Gemma4Extractor(False))
    clips = [np.zeros(93680, np.float32), np.zeros(35920, np.float32)]
    inputs = mlx_utils._processor_vlm_inputs(
        processor, ["<|audio|>", "<|audio|>"], [[], []], 1024,
        all_audio=[[clips[0]], [clips[1]]],
    )
    assert [int(m.sum()) for m in inputs["input_features_mask"]] == [584, 223]
    assert inputs["input_features"].shape[:2] == (2, 584)
    # The shared processor is never touched: a corrected count on it would meet an uncorrected mask in other users, concurrently or later.
    assert "_compute_audio_num_tokens" not in vars(processor)
    assert not mlx_utils._audio_count_corrected(processor)
    pickle.loads(pickle.dumps(processor))


def test_the_corrected_count_rides_a_copy_and_only_for_its_family(monkeypatch):
    """The correction must not be observable through the shared processor."""
    from unsloth_zoo.mlx import utils as mlx_utils

    monkeypatch.setattr(mlx_utils, "_AUDIO_MIN_TRANSFORMERS", {})
    _here = mlx_utils._installed_mlx_vlm_version()
    monkeypatch.setattr(mlx_utils, "_AUDIO_QUALIFIED_FAMILIES", {
        "gemma4": mlx_utils._AudioVersions(_here),
        "fakegemmaaudio": mlx_utils._AudioVersions(_here),
    })
    processor = Gemma4Processor(_Gemma4Extractor(True))
    assert mlx_utils._check_audio_family_gate(processor) == "gemma4"

    corrected = mlx_utils._audio_repaired_processor(processor)
    assert corrected is not processor and type(corrected) is type(processor)
    assert corrected.feature_extractor is processor.feature_extractor
    assert corrected._compute_audio_num_tokens(
        np.zeros(35920, dtype=np.float32), 16000) == 56
    # Built on the copy, not installed on the original and moved across.
    assert corrected._compute_audio_num_tokens.args[0] is corrected

    # Same family name so the repair is reached, but not independently copyable: correcting either would correct the caller's own processor.
    for cls in (type("Gemma4Processor", (Gemma4Processor,),
                     {"__copy__": lambda self: self}),
                type("Gemma4Processor", (_ForwardsTheHook,), {})):
        for own in (lambda clip, rate: 7, None):
            shared = cls(_Gemma4Extractor(True))
            if own is not None:
                shared._compute_audio_num_tokens = own
            with pytest.raises(NotImplementedError, match="independent object"):
                mlx_utils._audio_repaired_processor(shared)
            assert not mlx_utils._audio_count_corrected(shared)
            # Refusing must leave the processor exactly as it was: its own attributes kept, and nothing set where it had been inheriting.
            if own is not None:
                assert shared._compute_audio_num_tokens is own
            else:
                assert "_compute_audio_num_tokens" not in vars(shared)
    # The gate only decides support and changes nothing on the original, so a concurrent user cannot pick up half the correction.
    assert "_compute_audio_num_tokens" not in vars(processor)
    assert not mlx_utils._audio_count_corrected(processor)

    other = _FakeGemmaAudioProcessor()
    assert mlx_utils._check_audio_family_gate(other) == "fakegemmaaudio"
    assert mlx_utils._audio_repaired_processor(other) is other


def test_gemma4_repair_refuses_a_processor_it_cannot_correct():
    """A renamed hook would silently restore the defect the gate says is fixed."""
    from unsloth_zoo.mlx import utils as mlx_utils

    renamed = type("_Renamed", (), {})()
    renamed.feature_extractor = _Gemma4Extractor(True)
    with pytest.raises(NotImplementedError, match="_compute_audio_num_tokens"):
        mlx_utils._repair_gemma4_audio_processor(renamed)

    no_extractor = Gemma4Processor(None)
    mlx_utils._repair_gemma4_audio_processor(no_extractor)
    with pytest.raises(NotImplementedError, match="audio feature extractor"):
        no_extractor._compute_audio_num_tokens(np.zeros(16000, np.float32), 16000)


def test_the_merge_correction_follows_the_family_not_its_spelling():
    """mlx-vlm lowercases model_type when selecting the module, so any spelling loads the same family; an exact match would silently skip the merge correction."""
    from unsloth_zoo.mlx.utils import audio_merge_patch_needed

    # Checks every casing of gemma4, not a sample: a short list could pass by matching those exact strings, the defect this guards against.
    import itertools
    for chars in itertools.product(*({c.lower(), c.upper()} for c in "gemma4")):
        spelling = "".join(chars)
        assert audio_merge_patch_needed({"model_type": spelling}), spelling
    # Families whose merge is already per row must still be left alone.
    for other in ("gemma3n", "phi4mm", "minicpmo", None):
        assert not audio_merge_patch_needed({"model_type": other}), other


def test_audio_merge_patch_is_held_and_restored_exactly():
    """Overlapping runs share the correction; the last one puts it back."""
    from unsloth_zoo.mlx.utils import (
        install_audio_merge_patch, remove_audio_merge_patch,
    )

    class _Model:
        def get_input_embeddings(self, *a, **k):
            return "class method"

    model = _Model()
    original = model.get_input_embeddings
    assert install_audio_merge_patch(model, 1) is True
    assert install_audio_merge_patch(model, 1) is True    # second holder
    assert remove_audio_merge_patch(model) is False       # first release
    assert model.get_input_embeddings.__name__ == "patched"
    assert remove_audio_merge_patch(model) is True        # last release
    assert model.get_input_embeddings() == original()
    assert remove_audio_merge_patch(model) is False

    # Someone else's instance-level wrapper must survive.
    model.get_input_embeddings = lambda *a, **k: "instance wrapper"
    install_audio_merge_patch(model, 1)
    remove_audio_merge_patch(model)
    assert model.get_input_embeddings() == "instance wrapper"


def test_concurrent_installs_take_one_wrapper_and_one_hold_each():
    """The hold count read-decide-write is not atomic under the GIL: unlocked installs can both read zero, both wrap,
    and leave the count at one, so the first finisher restores the embedder under the other."""
    import threading

    from unsloth_zoo.mlx.utils import (
        _AUDIO_MERGE_HOLDERS, install_audio_merge_patch, remove_audio_merge_patch,
    )

    class _Model:
        def get_input_embeddings(self, *a, **k):
            return "original"

    workers = 8
    model = _Model()
    original = model.get_input_embeddings
    barrier = threading.Barrier(workers)
    granted = []

    def _install():
        barrier.wait()
        granted.append(install_audio_merge_patch(model, 1))

    threads = [threading.Thread(target=_install) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert granted == [True] * workers, "every caller must be told it holds"
    assert getattr(model, _AUDIO_MERGE_HOLDERS) == workers
    assert model.get_input_embeddings.__name__ == "patched", "exactly one wrapper"
    # This alone does not prove serialization: the assertions above hold by luck even unlocked, as the read and write
    # are adjacent and the GIL rarely switches; the regression guard is the test below, which checks the lock is
    # entered.

    # And the correction survives until the last release, not the first.
    for _ in range(workers - 1):
        assert remove_audio_merge_patch(model) is False
        assert model.get_input_embeddings.__name__ == "patched"
    assert remove_audio_merge_patch(model) is True
    assert model.get_input_embeddings() == original()


def test_the_hold_count_is_only_touched_under_the_lock(monkeypatch):
    """Counts lock acquisitions to assert the read/decide/write runs under the lock, which the threaded test cannot show; dropping the with leaves the count at zero."""
    from unsloth_zoo.mlx import utils as mlx_utils

    acquired = []

    class _RecordingLock:
        def __init__(self):
            self._lock = __import__("threading").Lock()

        def __enter__(self):
            acquired.append("in")
            return self._lock.__enter__()

        def __exit__(self, *exc):
            return self._lock.__exit__(*exc)

    monkeypatch.setattr(mlx_utils, "_AUDIO_MERGE_LOCK", _RecordingLock())

    class _Model:
        def get_input_embeddings(self, *a, **k):
            return "original"

    model = _Model()
    mlx_utils.install_audio_merge_patch(model, 1)
    assert len(acquired) == 1, "install did not serialize the hold count"
    mlx_utils.install_audio_merge_patch(model, 1)
    assert len(acquired) == 2, "the second hold bypassed the lock"
    mlx_utils.remove_audio_merge_patch(model)
    mlx_utils.remove_audio_merge_patch(model)
    assert len(acquired) == 4, "release did not serialize the hold count"
    assert model.get_input_embeddings() == "original"


def test_the_wrapper_swap_happens_inside_the_critical_section(monkeypatch):
    """Capture, install and restore must all sit inside the lock, or an installer can capture the outgoing wrapper and
    the remover overwrites it; checked by comparing get_input_embeddings at lock entry and exit."""
    import threading

    from unsloth_zoo.mlx import utils as mlx_utils

    spans = []

    class _ObservingLock:
        def __init__(self):
            self._lock = threading.Lock()
            self._model = None

        def watch(self, model):
            self._model = model

        def __enter__(self):
            self._entry = getattr(self._model, "get_input_embeddings", None)
            return self._lock.__enter__()

        def __exit__(self, *exc):
            spans.append((
                getattr(self._entry, "__name__", None),
                getattr(getattr(self._model, "get_input_embeddings", None),
                        "__name__", None),
            ))
            return self._lock.__exit__(*exc)

    lock = _ObservingLock()
    monkeypatch.setattr(mlx_utils, "_AUDIO_MERGE_LOCK", lock)

    class _Model:
        def get_input_embeddings(self, *a, **k):
            return "original"

    model = _Model()
    lock.watch(model)

    mlx_utils.install_audio_merge_patch(model, 1)
    assert spans[-1] == ("get_input_embeddings", "patched"), (
        "the wrapper was installed outside the lock: " + repr(spans[-1]))

    mlx_utils.remove_audio_merge_patch(model)
    assert spans[-1] == ("patched", "get_input_embeddings"), (
        "the wrapper was restored outside the lock: " + repr(spans[-1]))


def test_patched_audio_merge_places_each_row_own_features():
    """The correction must actually re-pair features, not just wrap the call."""
    import mlx.core as current_mx
    if current_mx is not mx:
        pytest.skip("requires real MLX runtime without mlx_simulation monkeypatch")
    mx_ = mx
    from unsloth_zoo.mlx.utils import (
        install_audio_merge_patch, remove_audio_merge_patch,
    )

    embed_dim, token = 1, 7

    class _Tower:
        def __call__(self, features, padding):
            # Row 0 has one valid frame, row 1 two; the tail is what leaks.
            return features, mx_.array([[False, True], [False, False]])

    class _Model:
        audio_tower = _Tower()
        embed_audio = staticmethod(lambda x: x)

        def get_input_embeddings(self, input_ids=None, pixel_values=None, **kw):
            # Text embeddings carry the model dtype; audio arrives wider.
            return mx_.zeros((*input_ids.shape, embed_dim), dtype=mx_.bfloat16)

    model = _Model()
    install_audio_merge_patch(model, token)
    try:
        # Row 0 wants 1 placeholder, row 1 wants 2.
        features = mx_.array([[[1.0], [99.0]], [[2.0], [3.0]]], dtype=mx_.float32)
        ids = mx_.array([[token, 0], [token, token]])
        out = model.get_input_embeddings(
            input_ids=ids, input_features=features,
            input_features_mask=mx_.array([[True, False], [True, True]]),
        )
        # 99.0 is padding: it must not appear; row 1 keeps its own values.
        assert out.flatten().tolist() == [1.0, 0.0, 2.0, 3.0]
        # Merging must not widen the LM input dtype.
        assert out.dtype == mx_.bfloat16
    finally:
        remove_audio_merge_patch(model)


def test_phi4mm_token_ids_fall_back_to_the_mlx_vlm_defaults():
    """Phi-4-multimodal's config.json declares neither token index, and training passes the checkpoint mapping, so the
    ids are resolved from mlx-vlm's dataclass defaults."""
    from unsloth_zoo.mlx.utils import _phi4mm_token_ids

    config_cls = pytest.importorskip("mlx_vlm.models.phi4mm.config").ModelConfig
    fields = config_cls.__dataclass_fields__
    expected = (int(fields["image_token_index"].default),
                int(fields["audio_token_index"].default))

    # The real checkpoint's shape: model_type present, neither index declared.
    assert _phi4mm_token_ids({"model_type": "phi4mm"}) == expected
    assert _phi4mm_token_ids(
        {"image_token_index": -7, "audio_token_index": 11}
    ) == (-7, 11)
    # Only the missing index falls back when one is present and one absent, so neither explicit value is overwritten by the other's gap.
    assert _phi4mm_token_ids({"image_token_index": -7}) == (-7, expected[1])
    assert _phi4mm_token_ids({"audio_token_index": 11}) == (expected[0], 11)


def test_phi4mm_position_resize_matches_the_installed_release():
    import textwrap

    from unsloth_zoo.mlx import compile as patches

    vision = pytest.importorskip("mlx_vlm.models.phi4mm.vision")
    patches._install_phi4_multimodal_patches()
    # The release's own body, rebuilt from source since the class now holds the compile-safe one.
    namespace = dict(vars(vision))
    exec(textwrap.dedent(inspect.getsource(vision.VisionEmbeddings)), namespace)
    native = namespace["VisionEmbeddings"].resize_positional_embeddings
    patched = vision.VisionEmbeddings.resize_positional_embeddings
    table = mx.random.normal((8, 8, 4), key=mx.random.key(0)).astype(mx.bfloat16)
    shapes = [(3, 5), (6, 2)]
    trains = "training" in inspect.signature(native).parameters
    for options in ({"training": False}, {"training": True}) if trains else ({},):
        expected = native(table, mx.array(shapes), 20, **options)
        assert mx.array_equal(patched(table, shapes, 20, **options), expected).item()
    if trains:
        grad = mx.grad(lambda t: patched(t, shapes, 20, training=True).sum())(table.astype(mx.float32))
        assert float(mx.abs(grad).sum()) > 0
    else:
        assert mx.array_equal(patched(table, shapes, 20, training=True), patched(table, shapes, 20)).item()


def test_phi4mm_switches_to_its_speech_weights_under_lora_adapters():
    from types import SimpleNamespace

    from mlx_lm.tuner.lora import LoRALinear
    from unsloth_zoo.mlx import compile as patches

    phi4mm = pytest.importorskip("mlx_vlm.models.phi4mm.phi4mm").Model
    patches._install_phi4_multimodal_patches()

    class Decoder(nn.Module):
        set_modality, apply_speech_lora, apply_base_weights = phi4mm.set_modality, phi4mm.apply_speech_lora, phi4mm.apply_base_weights
        _set_weight_by_key, get_input_embeddings = phi4mm._set_weight_by_key, phi4mm.get_input_embeddings

    model = Decoder()
    model.layers = [nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)]
    model.layers[0] = LoRALinear.from_base(model.layers[0], r=1)
    keys = [f"layers.{index}.weight" for index in range(2)]
    model._base_weights = {key: mx.ones((2, 2)) for key in keys}
    model._speech_lora_a = {key: mx.ones((1, 2)) for key in keys}
    model._speech_lora_b = {key: mx.ones((2, 1)) for key in keys}
    model._speech_lora_scale, model._active_lora = 2.0, "vision"
    model.set_modality(has_audio=True)
    # A fresh adapter adds nothing, so either linear computes with base + scale * B @ A = 3 everywhere.
    assert [layer(mx.ones((1, 2))).tolist() for layer in model.layers] == [[[6.0, 6.0]]] * 2
    # A row of text alone switches back to the base weights, as the reference model's does.
    model.language_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda ids: mx.zeros((1, 2, 2))))
    model.get_input_embeddings(mx.array([[1, 2]]))
    assert [layer(mx.ones((1, 2))).tolist() for layer in model.layers] == [[[2.0, 2.0]]] * 2


@pytest.mark.parametrize("full_finetuning", [True, False])
def test_phi4mm_full_finetuning_keeps_one_set_of_decoder_weights(full_finetuning):
    from types import SimpleNamespace

    from unsloth_zoo.mlx import compile as patches
    from unsloth_zoo.mlx.loader import _finish_load

    phi4mm = pytest.importorskip("mlx_vlm.models.phi4mm.phi4mm").Model
    patches._install_phi4_multimodal_patches()

    class Decoder(nn.Module):
        set_modality, apply_both_loras, apply_base_weights = phi4mm.set_modality, phi4mm.apply_both_loras, phi4mm.apply_base_weights
        _set_weight_by_key, get_input_embeddings = phi4mm._set_weight_by_key, phi4mm.get_input_embeddings

    model = Decoder()
    model.layers = [nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)]
    keys = [f"layers.{index}.weight" for index in range(2)]
    model._base_weights = {key: mx.ones((2, 2)) for key in keys}
    for kind, scale in (("vision", 1.0), ("speech", 2.0)):
        setattr(model, f"_{kind}_lora_a", {key: mx.ones((1, 2)) for key in keys})
        setattr(model, f"_{kind}_lora_b", {key: mx.ones((2, 1)) for key in keys})
        setattr(model, f"_{kind}_lora_scale", scale)
    model._active_lora, model._unsloth_full_finetuning = "vision", full_finetuning
    model.language_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda ids: mx.zeros((1, 2, 2))))
    _finish_load(model, None)
    # What training changed, then a row of text alone.
    model.layers[1].weight = model.layers[1].weight + 1
    model.get_input_embeddings(mx.array([[1, 2]]))
    outputs = [layer(mx.ones((1, 2))).tolist() for layer in model.layers]
    # Base 1 with both adapters merged (+1, +2) is 4 everywhere; swapping sets the base 1 back.
    assert outputs == ([[[8.0, 8.0]], [[10.0, 10.0]]] if full_finetuning else [[[2.0, 2.0]]] * 2)


@pytest.mark.parametrize("full_finetuning", [True, False])
def test_phi4mm_weight_swaps_keep_the_requested_dtype(full_finetuning):
    from types import SimpleNamespace

    from unsloth_zoo.mlx import compile as patches
    from unsloth_zoo.mlx.loader import _finish_load

    phi4mm = pytest.importorskip("mlx_vlm.models.phi4mm.phi4mm").Model
    patches._install_phi4_multimodal_patches()

    class Decoder(nn.Module):
        set_modality, apply_both_loras, apply_base_weights = phi4mm.set_modality, phi4mm.apply_both_loras, phi4mm.apply_base_weights
        apply_speech_lora = phi4mm.apply_speech_lora
        _set_weight_by_key, get_input_embeddings = phi4mm._set_weight_by_key, phi4mm.get_input_embeddings

    model = Decoder()
    # The loader has cast the decoder to float32; the copies the sanitizer kept are the checkpoint's bfloat16.
    model.layers = [nn.Linear(2, 2, bias=False)]
    model.layers[0].weight = mx.ones((2, 2), dtype=mx.float32)
    key = "layers.0.weight"
    model._base_weights = {key: mx.ones((2, 2), dtype=mx.bfloat16)}
    for kind in ("vision", "speech"):
        setattr(model, f"_{kind}_lora_a", {key: mx.ones((1, 2), dtype=mx.bfloat16)})
        setattr(model, f"_{kind}_lora_b", {key: mx.ones((2, 1), dtype=mx.bfloat16)})
        setattr(model, f"_{kind}_lora_scale", 1.0)
    model._active_lora, model._unsloth_full_finetuning = "vision", full_finetuning
    model.language_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda ids: mx.zeros((1, 2, 2))))
    _finish_load(model, None)
    model.get_input_embeddings(mx.array([[1, 2]]))
    assert model.layers[0].weight.dtype == mx.float32
    model.set_modality(has_audio=True)
    assert model.layers[0].weight.dtype == mx.float32


def test_phi4mm_weight_swaps_run_on_a_thread_other_than_the_loader():
    import threading
    from types import SimpleNamespace

    from unsloth_zoo.mlx import compile as patches
    from unsloth_zoo.mlx.loader import _finish_load

    phi4mm = pytest.importorskip("mlx_vlm.models.phi4mm.phi4mm").Model
    patches._install_phi4_multimodal_patches()

    class Decoder(nn.Module):
        set_modality, apply_speech_lora, apply_base_weights = phi4mm.set_modality, phi4mm.apply_speech_lora, phi4mm.apply_base_weights
        _set_weight_by_key, get_input_embeddings = phi4mm._set_weight_by_key, phi4mm.get_input_embeddings

    model = Decoder()
    model.layers = [nn.Linear(2, 2, bias=False)]
    model.language_model = SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda ids: mx.zeros((1, 2, 2))))
    key = "layers.0.weight"

    def load():
        # The tables a checkpoint load leaves lazy on the loading thread's stream.
        model.layers[0].weight = mx.ones((2, 2), dtype=mx.float32)
        model._base_weights = {key: mx.ones((2, 2), dtype=mx.bfloat16) * 1}
        model._speech_lora_a, model._speech_lora_b = {key: mx.ones((1, 2), dtype=mx.bfloat16) * 1}, {key: mx.ones((2, 1), dtype=mx.bfloat16) * 1}
        model._speech_lora_scale, model._active_lora = 1.0, "vision"
        _finish_load(model, None)

    loader = threading.Thread(target=load)
    loader.start()
    loader.join()
    model.get_input_embeddings(mx.array([[1, 2]]))
    assert model.layers[0](mx.ones((1, 2))).tolist() == [[2.0, 2.0]]
    model.set_modality(has_audio=True)
    assert model.layers[0](mx.ones((1, 2))).tolist() == [[4.0, 4.0]]


def test_phi4mm_keeps_a_merged_decision_adapter_across_its_weight_swaps(tmp_path):
    import json

    from unsloth_zoo.mlx import compile as patches
    from unsloth_zoo.mlx.decision import _merge_lora

    phi4mm = pytest.importorskip("mlx_vlm.models.phi4mm.phi4mm").Model
    patches._install_phi4_multimodal_patches()

    class Decoder(nn.Module):
        set_modality, apply_vision_lora, apply_base_weights = phi4mm.set_modality, phi4mm.apply_vision_lora, phi4mm.apply_base_weights
        _set_weight_by_key, get_input_embeddings = phi4mm._set_weight_by_key, phi4mm.get_input_embeddings

    model = Decoder()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    model.language_model.model.layers = [nn.Linear(2, 2, bias=False)]
    model.language_model.model.embed_tokens = lambda ids: mx.zeros((1, 2, 2))
    key = "language_model.model.layers.0.weight"
    model._base_weights = {key: mx.ones((2, 2))}
    model._vision_lora_a, model._vision_lora_b, model._vision_lora_scale = {key: mx.ones((1, 2))}, {key: mx.ones((2, 1))}, 1.0
    model.language_model.model.layers[0].weight = mx.ones((2, 2)) * 2
    model._active_lora = "vision"
    mx.save_safetensors(str(tmp_path / "adapter_model.safetensors"), {
        "base_model.model.model.layers.0.lora_A.weight": mx.ones((1, 2)), "base_model.model.model.layers.0.lora_B.weight": mx.ones((2, 1)) * 5,
    })
    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 1, "lora_alpha": 1, "target_modules": ["layers.0"]}))
    _merge_lora(model, tmp_path)

    def layer():
        return model.language_model.model.layers[0](mx.ones((1, 2))).tolist()

    # Base 1, vision +1, adapter +5: a row of text runs on base and adapter, an image adds the vision weights back.
    assert layer() == [[14.0, 14.0]]
    model.get_input_embeddings(mx.array([[1, 2]]))
    assert layer() == [[12.0, 12.0]]
    model.set_modality(has_image=True)
    assert layer() == [[14.0, 14.0]]


def test_compile_preparation_finds_phi4mm_positions_without_token_indices():
    """Guards the compile-preparation branch: the checkpoint mapping declares neither index and int(None) raised before
    the first step; positions must land on the real marker ids."""
    from unsloth_zoo.mlx.utils import _prepare_vlm_batch_for_compile

    config_cls = pytest.importorskip("mlx_vlm.models.phi4mm.config").ModelConfig
    fields = config_cls.__dataclass_fields__
    image_id = int(fields["image_token_index"].default)
    audio_id = int(fields["audio_token_index"].default)

    def _prepared(config, ids):
        return _prepare_vlm_batch_for_compile({
            "input_ids": mx.array([ids], dtype=mx.int32),
            "attention_mask": mx.array([[1] * len(ids)], dtype=mx.int32),
        }, config)

    # The real checkpoint's config.json shape: model_type only.
    prepared = _prepared({"model_type": "phi4mm"}, [7, image_id, 8, audio_id, 9])
    assert prepared["image_token_positions"] == ((1,),)
    assert prepared["audio_token_spans"] == (((3, 4),),)
    # Markers are also resolved a second time to rewrite the ids; a pair corrupted only there would leave the metadata above intact.
    assert np.asarray(prepared["input_ids"]).tolist() == [
        [7, image_id, 8, audio_id, 9]
    ]
    # An explicit config must win at the call site and in both resolutions, not only in the helper; ignoring it in the rewrite restores the defaults.
    declared = _prepared({"model_type": "phi4mm", "image_token_index": 7,
                          "audio_token_index": 9}, [7, image_id, 8, audio_id, 9])
    assert declared["image_token_positions"] == ((0,),)
    assert declared["audio_token_spans"] == (((4, 5),),)
    assert np.asarray(declared["input_ids"]).tolist() == [
        [7, image_id, 8, audio_id, 9]
    ]

@pytest.mark.parametrize("array_factory", [mx.array, np.array, tuple])
@pytest.mark.parametrize("key,rows", [
    ("image_grid_thw", [[1, 16, 12], [2, 8, 4]]),
    ("video_grid_thw", [[2, 12, 8], [3, 4, 2]]),
    ("spatial_shapes", [[16, 12], [8, 4]]),
    ("image_sizes", [[16, 12], [8, 4]]),
    ("images_spatial_crop", [[2, 3], [4, 5]]),
])
def test_processor_grid_structure_survives_compile_preparation(array_factory, key, rows):
    from unsloth_zoo.mlx.utils import _prepare_vlm_batch_for_compile

    value = array_factory(rows)
    batch = _prepare_vlm_batch_for_compile({"input_ids": mx.array([[1, 2, 3], [4, 5, 6]]), key: value},
                                           {"model_type": "new_architecture"}, phase="content")
    expected = tuple(tuple(row) for row in rows)
    assert batch["_unsloth_static_vlm_metadata"][key] == expected
    if array_factory is tuple:
        assert batch[key] == expected
    else:
        assert batch[key] is value
        assert batch[key].tolist() == rows


def _prepared_positions(model_type):
    from unsloth_zoo.mlx.utils import _prepare_vlm_batch_for_compile

    return _prepare_vlm_batch_for_compile({
        "input_ids": mx.array([[1, 5, 5, 5, 5, 2]], dtype=mx.int32),
        "attention_mask": mx.array([[1] * 6], dtype=mx.int32),
        "image_grid_thw": mx.array([[1, 4, 4]], dtype=mx.int32),
    }, {"model_type": model_type, "image_token_id": 5, "video_token_id": 6,
        "vision_config": {"spatial_merge_size": 2}})


def test_qwen_mrope_families_get_pipeline_built_position_ids():
    """Without pipeline-built position ids the decoder falls back to mlx-vlm's get_rope_index, which calls .item() on grid entries given as plain ints."""
    for model_type in ("qwen2_vl", "qwen3_vl", "qwen3_5", "qwen4_exp"):
        prepared = _prepared_positions(model_type)
        assert prepared["_unsloth_collated_position_ids"] is True, model_type
        assert np.asarray(prepared["position_ids"]).shape == (3, 1, 6), model_type

    # GLM-5.x reaches its vision grid directly instead, so it must not be here.
    assert "position_ids" not in _prepared_positions("glm5_next")


def test_qwen3_omni_pipeline_positions_equal_its_upstream_rope_index():
    """qwen3_omni_moe has no builder of its own, so the qwen builder must reproduce upstream rope index across rows, several images and right padding."""
    from types import SimpleNamespace

    arch = "qwen3_omni_moe"
    language = pytest.importorskip(f"mlx_vlm.models.{arch}.language")
    from unsloth_zoo.mlx.utils import _vlm_positions_for_compile

    image, start, end = 151343, 151339, 151340
    config = {"model_type": arch, "image_token_id": image, "video_token_id": 151344,
              "vision_start_token_id": start, "vision_config": {"spatial_merge_size": 2}}
    grids = ((1, 8, 8), (1, 8, 12), (1, 4, 8))
    rows = [[5, start] + [image] * 16 + [end, 6, 7],
            [5, start] + [image] * 24 + [end, 6, start] + [image] * 8 + [end, 7]]
    width = max(map(len, rows))
    ids = np.array([row + [0] * (width - len(row)) for row in rows], np.int32)
    mask = np.array([[1] * len(row) + [0] * (width - len(row)) for row in rows], np.int32)

    # Qwen3-Omni nests its multimodal settings under the thinker.
    outer = {"model_type": arch, "thinker_config": config}
    built = _vlm_positions_for_compile(
        {"input_ids": ids, "attention_mask": mask, "image_grid_thw": grids}, outer)
    upstream, _ = language.LanguageModel.get_rope_index(
        SimpleNamespace(config=SimpleNamespace(**{
            **config, "vision_config": SimpleNamespace(spatial_merge_size=2)})),
        mx.array(ids), mx.array(grids), None, mx.array(mask))

    real = mask.astype(bool)
    np.testing.assert_array_equal(
        np.asarray(built["position_ids"])[:, real], np.asarray(upstream)[:, real])


@pytest.mark.parametrize("arch", ["glm4v", "glm4v_moe"])
def test_glm4v_pipeline_positions_equal_its_upstream_rope_index(arch):
    """glm4v has no builder of its own, so the qwen builder must reproduce upstream rope index across rows, several images and right padding."""
    from types import SimpleNamespace

    language = pytest.importorskip(f"mlx_vlm.models.{arch}.language")
    from unsloth_zoo.mlx.utils import _vlm_positions_for_compile

    image, start, end = 151343, 151339, 151340
    config = {"model_type": arch, "image_token_id": image, "video_token_id": 151344,
              "vision_start_token_id": start, "vision_config": {"spatial_merge_size": 2}}
    grids = ((1, 8, 8), (1, 8, 12), (1, 4, 8))
    rows = [[5, start] + [image] * 16 + [end, 6, 7],
            [5, start] + [image] * 24 + [end, 6, start] + [image] * 8 + [end, 7]]
    width = max(map(len, rows))
    ids = np.array([row + [0] * (width - len(row)) for row in rows], np.int32)
    mask = np.array([[1] * len(row) + [0] * (width - len(row)) for row in rows], np.int32)

    built = _vlm_positions_for_compile(
        {"input_ids": ids, "attention_mask": mask, "image_grid_thw": grids}, config)
    upstream, _ = language.LanguageModel.get_rope_index(
        SimpleNamespace(config=SimpleNamespace(**{
            **config, "vision_config": SimpleNamespace(spatial_merge_size=2)})),
        mx.array(ids), mx.array(grids), None, mx.array(mask))

    real = mask.astype(bool)
    np.testing.assert_array_equal(
        np.asarray(built["position_ids"])[:, real], np.asarray(upstream)[:, real])


def test_glm_ocr_pipeline_positions_cover_every_image_in_a_row():
    """Every image in a row gets its own grid, not just the first."""
    from unsloth_zoo.mlx.utils import _vlm_positions_for_compile

    start, end, image = 59256, 59257, 59280
    config = {"model_type": "glm_ocr", "image_start_token_id": start, "image_token_id": image,
              "video_token_id": 59281, "vision_config": {"spatial_merge_size": 2}}
    grids = ((1, 4, 4), (1, 4, 6), (1, 2, 4))
    rows = [[1, 2, start] + [image] * 4 + [end, 3, start] + [image] * 6 + [end, 4, 5],
            [6, start] + [image] * 2 + [end, 7, 8, 9]]
    width = max(map(len, rows))
    ids = np.array([row + [0] * (width - len(row)) for row in rows], np.int32)
    mask = np.array([[1] * len(row) + [0] * (width - len(row)) for row in rows], np.int32)

    built = np.asarray(_vlm_positions_for_compile(
        {"input_ids": ids, "attention_mask": mask, "image_grid_thw": grids}, config)["position_ids"])

    # transformers' GlmOcrModel.get_rope_index on this batch.
    expected = [
        [[0, 1, 2, 3, 3, 3, 3, 5, 6, 7, 8, 8, 8, 8, 8, 8, 11, 12, 13],
         [0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 9, 9, 11, 12, 13],
         [0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 8, 9, 10, 11, 12, 13]],
        [[0, 1, 2, 2, 4, 5, 6, 7],
         [0, 1, 2, 2, 4, 5, 6, 7],
         [0, 1, 2, 3, 4, 5, 6, 7]],
    ]
    for row, positions in enumerate(expected):
        np.testing.assert_array_equal(built[:, row, :len(rows[row])], positions)


# --- audio alignment from stated spans, for families whose run carries no id ---


def _bounds_inputs(bounds, width=8, rows=1, features=1):
    """MiniCPM-o-shaped output with audio_bounds spans, not identifiable runs; ids are one repeated token, so tests needing ordinary text overwrite them."""
    return {
        "input_ids": np.zeros((rows, width), dtype=np.int32),
        "attention_mask": np.ones((rows, width), dtype=np.int32),
        "audio_bounds": bounds,
        "audio_features": np.zeros((features, 80, 4), dtype=np.float32),
    }


def test_the_delimiters_around_an_audio_run_are_not_targets():
    """A stated span covers only the run interior, so the processor's delimiters around it would otherwise stay supervised, since they are generated the same way."""
    from unsloth_zoo.mlx.utils import _get_vlm_ignore_token_ids

    class _Delimited(_FakeProcessor):
        tokenizer = type("_Tok", (_FakeTokenizer,), {
            "audio_start_id": 151697, "audio_end_id": 151699})()

    assert {151697, 151699} <= set(_get_vlm_ignore_token_ids(processor=_Delimited()))


def test_nemotron_declares_its_sampling_rate_on_the_processor():
    from unsloth_zoo.mlx.utils import audio_extractor_sampling_rate
    processor = type("NemotronProcessor", (), {"audio_sampling_rate": 16000})()
    assert audio_extractor_sampling_rate(processor) == 16000


def test_a_bare_message_list_row_is_scanned_for_audio(monkeypatch):
    """A message-list row is a supported shape and must be scanned before the formatter, or a formatting_func that drops
    clips leaves the family gate nothing to refuse."""
    from unsloth_zoo.mlx.utils import (
        _format_vlm_row_gating_audio, _raw_row_has_audio,
    )

    clip = {"array": np.zeros(16, np.float32), "sampling_rate": 16000}
    messages = [
        {"role": "user", "content": [{"type": "audio", "audio": clip},
                                     {"type": "text", "text": "transcribe"}]},
        {"role": "assistant", "content": "ok"},
    ]

    assert _raw_row_has_audio({"messages": messages}) is True
    assert _raw_row_has_audio(messages) is True, "the same row, unwrapped"

    from unsloth_zoo.mlx import utils as mlx_utils

    monkeypatch.setattr(
        mlx_utils, "_AUDIO_QUALIFIED_FAMILIES", {"other": frozenset({"0.0.0"})},
    )
    strip_audio = lambda row: {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "transcribe"}]},
        {"role": "assistant", "content": "ok"}]}
    with pytest.raises(NotImplementedError):
        _format_vlm_row_gating_audio(messages, strip_audio, _FakeGemmaAudioProcessor())


def test_a_row_that_is_one_message_dict_is_scanned_for_audio(monkeypatch):
    """A single role/content message dict is a supported row too; a `candidate is item` guard dropped it unscanned, so the audio gate never ran."""
    from unsloth_zoo.mlx.utils import (
        _format_vlm_row_gating_audio, _normalize_vlm_messages,
        _raw_row_has_audio,
    )

    clip = {"array": np.zeros(16, np.float32), "sampling_rate": 16000}
    row = {"role": "user", "content": [{"type": "audio", "audio": clip},
                                       {"type": "text", "text": "transcribe"}]}

    assert len(_normalize_vlm_messages(row)) == 1
    assert _raw_row_has_audio(row) is True

    assert _raw_row_has_audio(
        {"role": "user", "content": [{"type": "text", "text": "hi"}]}
    ) is False

    from unsloth_zoo.mlx import utils as mlx_utils

    monkeypatch.setattr(
        mlx_utils, "_AUDIO_QUALIFIED_FAMILIES", {"other": frozenset({"0.0.0"})},
    )
    strip_audio = lambda _row: {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "transcribe"}]}]}
    with pytest.raises(NotImplementedError):
        _format_vlm_row_gating_audio(
            row, strip_audio, _FakeGemmaAudioProcessor())


def test_gemma4_audio_delimiters_are_not_targets():
    """Gemma 4 spells audio delimiters boa/eoa, not audio_start/audio_end, wrapping each clip (boa_token_id,
    eoa_token_id in gemma4/config.py); without them they stay supervised."""
    from unsloth_zoo.mlx.utils import _get_vlm_ignore_token_ids

    class _Gemma4(_FakeProcessor):
        tokenizer = type("_Tok", (_FakeTokenizer,), {
            "boa_token": "<|begin_of_audio|>",
            "eoa_token": "<|end_of_audio|>",
            "_vocab": dict(_FakeTokenizer._vocab, **{
                "<|begin_of_audio|>": 256000, "<|end_of_audio|>": 258883}),
        })()

    by_token = set(_get_vlm_ignore_token_ids(processor=_Gemma4()))
    assert {256000, 258883} <= by_token, "resolved from the tokenizer attributes"

    # And from the checkpoint config, which is where gemma4 actually declares them.
    by_config = set(_get_vlm_ignore_token_ids(
        processor=_FakeProcessor(),
        config={"boa_token_id": 256000, "eoa_token_id": 258883},
    ))
    assert {256000, 258883} <= by_config


def test_an_audio_part_canonicalizes_whichever_alias_it_uses(monkeypatch):
    """Audio parts are canonicalized to type 'audio'; untyped aliases skip the family gate and extractor, and explicit ones reach them but render no placeholder."""
    from unsloth_zoo.mlx.utils import (
        _extract_vlm_audio, _normalize_vlm_messages, _raw_row_has_audio,
    )

    processor = _FakeGemmaAudioProcessor()
    _qualify(monkeypatch, processor=processor)
    # Uses a ramp rather than the shared constant clip, so a clip substituted for the caller's cannot coincide with it.
    ramp = {"array": np.linspace(-0.5, 0.5, 16, dtype=np.float32),
            "sampling_rate": 16000}
    text = {"type": "text", "text": "hi"}
    for alias in ("audio", "audio_url", "input_audio"):
        for part in ({alias: ramp}, {"type": alias, alias: ramp}):
            # Clips at the first, an interior and the last position on both axes (entry within a message, message within
            # the conversation); two-clip layouts catch partial, tied or early-stopping walks.
            for content in ([[dict(part), text]],
                            [[text, dict(part)]],
                            [[text, dict(part), text]],
                            [[text, text, dict(part)]],
                            [[dict(part), text], [text]],
                            [[text], [text, dict(part)]],
                            [[text], [dict(part), text], [text]],
                            [[text], [text], [text, dict(part)]],
                            [[dict(part), text], [text, dict(part)]],
                            [[dict(part), text, dict(part)]]):
                row = {"messages": [{"role": "user", "content": entries}
                                    for entries in content]}
                messages = _normalize_vlm_messages(row["messages"])
                # Normalization retypes in place: the conversation keeps its shape and every clip keeps its coordinates,
                # so a pass that relocated or dropped one fails here.
                at = [(index, position)
                      for index, entries in enumerate(content)
                      for position, entry in enumerate(entries) if alias in entry]
                assert [len(message["content"]) for message in messages] == \
                    [len(entries) for entries in content], (part, content)
                assert [(index, position)
                        for index, message in enumerate(messages)
                        for position, entry in enumerate(message["content"])
                        if alias in entry] == at, (part, content)
                for index, position in at:
                    # The type must be audio, not the alias: Gemma 3n's template renders a placeholder for that spelling alone.
                    assert messages[index]["content"][position]["type"] == \
                        "audio", (part, content)
                assert _raw_row_has_audio(row) is True, (part, content)
                # The caller's own clips still reach the extractor, which reads the payload from the key the caller used.
                clips = _extract_vlm_audio(row, messages, processor)
                assert len(clips) == len(at), (part, content)
                for clip in clips:
                    assert np.array_equal(
                        np.asarray(clip), ramp["array"]), (part, content)

    kept = _normalize_vlm_messages(
        [{"role": "user", "content": [{"type": "video", "video": "v.mp4"}]}])
    assert kept[0]["content"][0]["type"] == "video"


def test_a_fixed_budget_row_cannot_hide_a_short_run_behind_a_long_one():
    """Runs of wrong lengths can still total correctly and start once per clip, so the total cannot replace per-run checks; a clip then spills into the next run."""
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact_ids

    # Runs of 3, 2 and 4 pass the total and run-count checks; the aligned row comes first so a check reading only row 0 cannot pass.
    ids = np.array([[1, 7, 7, 7, 1, 7, 7, 7, 1, 7, 7, 7, 1],
                    [1, 7, 7, 7, 1, 7, 7, 1, 7, 7, 7, 7, 1]])
    with pytest.raises(ValueError,
                       match=r"row 1 .*run\(s\) of length \[3, 2, 4\]"):
        _assert_audio_runs_intact_ids(
            ids, np.ones_like(ids), [3, 3], [7], None, budget=3)

    # One wrong run in each position catches skipped positions; case four puts bad runs past a three-run prefix, which
    # prefix-only checks would clear; the uniformly wrong last case would pass a check comparing runs to each other.
    for lengths in ([2, 3, 3], [3, 2, 3], [3, 3, 2], [3, 3, 3, 2, 4], [4, 4]):
        row = [1]
        for length in lengths:
            row += [7] * length + [1]
        row = np.array([row])
        with pytest.raises(ValueError,
                           match=re.escape(f"length {lengths}")):
            _assert_audio_runs_intact_ids(
                row, np.ones_like(row), [len(lengths)], [7], None, budget=3)

    assert _assert_audio_runs_intact_ids(
        ids[:1], np.ones_like(ids[:1]), [3], [7], None, budget=3) == 3


def test_audio_bounds_are_read_per_row():
    from unsloth_zoo.mlx.utils import _audio_bounds_per_row

    assert _audio_bounds_per_row({"input_ids": np.zeros((1, 4))}) is None
    assert _audio_bounds_per_row(_bounds_inputs([[[1, 5]], [[2, 3], [4, 6]]])) == [
        [(1, 5)], [(2, 3), (4, 6)]
    ]


@pytest.mark.parametrize("bounds, counts, message", [
    ([[[1, 5]]], [2], "none may be dropped by truncation"),   # a clip lost its run
    ([[[1, 3], [4, 6]]], [1], "no extra may be added"),       # one clip, two spans
    ([[[3, 3]]], [1], "does not run forwards"),          # a run with no positions
    ([[[5, 3]]], [1], "does not run forwards"),          # ends before it starts
    ([[[1, 99]]], [1], "outside its 8 position"),        # truncation cut the run
    # A negative start slices empty, which reads as "every position attended".
    ([[[-1, 3]]], [1], "outside its 8 position"),
    # The mismatch is on row 1: a check reading only the first row misses it.
    ([[[1, 3]], [[1, 3]]], [1, 2], "row 1 carries 2 audio clip"),
])
def test_audio_bounds_reject_a_batch_that_cannot_be_aligned(bounds, counts, message):
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact

    with pytest.raises(ValueError, match=message):
        _assert_audio_runs_intact(
            _bounds_inputs(bounds, rows=len(counts), features=sum(counts)),
            counts, _FakeProcessor(), 8,
        )


def test_the_projection_after_the_audio_tower_is_frozen_too():
    """Freezing only the encoder leaves its projection into the language model trainable, pulling it into the optimizer; families name that layer differently."""
    from unsloth_zoo.mlx.utils import freeze_audio_modules

    class _Module:
        def __init__(self):
            self.frozen = False

        def freeze(self, recurse=False):
            self.frozen = True

    class _MiniCPMOish:
        def __init__(self):
            self.audio_tower = _Module()
            self.audio_projection_layer = _Module()

    model = _MiniCPMOish()
    assert set(freeze_audio_modules(model)) == {
        "audio_tower", "audio_projection_layer",
    }
    assert model.audio_tower.frozen and model.audio_projection_layer.frozen


class _FrozenAudioModule:
    frozen = False
    def freeze(self, recurse=False):
        self.frozen = recurse


def test_nemotron_sound_modules_are_frozen_and_not_quantized():
    import unsloth_zoo.mlx.loader as mlx_loader
    from unsloth_zoo.mlx.utils import freeze_audio_modules
    names = ("sound_encoder", "sound_projection")
    model = type("Nemotron", (), {name: _FrozenAudioModule() for name in names})()
    assert set(freeze_audio_modules(model)) == set(names)
    assert all(getattr(model, name).frozen for name in names)
    predicate = mlx_loader._compose_mlx_quant_predicate(model, mlx_loader._MLXQuantizationSpec(), is_vlm=True)
    assert all(not predicate(name, object()) for name in names)


def test_connectors_between_a_tower_and_the_decoder_are_not_quantized():
    import unsloth_zoo.mlx.loader as mlx_loader
    predicate = mlx_loader._compose_mlx_quant_predicate(object(), mlx_loader._MLXQuantizationSpec(), is_vlm=True)
    kept = ("resampler.attn.q_proj", "audio_projection_layer.linear1", "resampler_model.mlp", "mlp1.layers.1", "mlp1.3", "model.mlp1.1")
    assert [path for path in kept if predicate(path, object())] == []
    # Whole path components only: a decoder layer whose name merely contains one is still quantized.
    quantized = ("language_model.model.layers.0.mlp.down_proj", "language_model.model.layers.0.mlp1x.proj", "language_model.upsampler.proj")
    assert all(predicate(path, object()) for path in quantized)
    # A text model's own layers of the same names are still quantized.
    text = mlx_loader._compose_mlx_quant_predicate(object(), mlx_loader._MLXQuantizationSpec(), is_vlm=False)
    assert all(text(path, object()) for path in kept)


def test_a_linear_whose_weight_an_ancestor_reads_is_not_quantized():
    import unsloth_zoo.mlx.loader as mlx_loader

    class _Router(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 2)

        def __call__(self, x):
            return x.astype(mx.float32) @ self.linear.weight.astype(mx.float32).T

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _module_tree(q_proj=nn.Linear(4, 4), o_proj=nn.Linear(4, 4))
            self.mlp = _module_tree(gate=_Router(), down_proj=nn.Linear(4, 4))

        def __call__(self, x):
            return x.astype(self.self_attn.o_proj.weight.dtype)

    model = _module_tree(layers=[_Layer(), _Layer()])
    for spec in (
        mlx_loader._MLXQuantizationSpec(),
        mlx_loader._MLXQuantizationSpec(quantize_embeddings=True),
        mlx_loader._MLXQuantizationSpec(quantize_modules=("mlp", "self_attn")),
    ):
        predicate = mlx_loader._compose_mlx_quant_predicate(model, spec, is_vlm=False)
        quantized = {path for path, module in model.named_modules() if isinstance(module, nn.Linear) and predicate(path, module)}
        assert quantized == {f"layers.{i}.{leaf}" for i in (0, 1) for leaf in ("self_attn.q_proj", "mlp.down_proj")}, spec


def _module_tree(base=nn.Module, **children):
    module = base()
    for name, child in children.items():
        setattr(module, name, child)
    return module


def test_a_quantizing_load_skips_whatever_sits_beside_the_text_decoder():
    import unsloth_zoo.mlx.loader as mlx_loader
    linear = lambda: nn.Linear(2, 2)

    class _Nested(nn.Module):
        language_model = property(lambda self: self.thinker.language_model)

    # A decoder may hold layers named like a connector or a speech module (Gemma's `per_layer_projection`).
    decoder = _module_tree(per_layer_projection=linear(), image_proj=linear(), tts=linear(), layers=[_module_tree(q_proj=linear())])
    model = _module_tree(
        _Nested,
        thinker=_module_tree(language_model=decoder, bridge=linear(), language_model_norm=linear()),
        image_proj=_module_tree(linear1=linear()),
        spatial_projectors=[_module_tree(dense=linear())],
        tts_adapter=linear(),
        talker=_module_tree(text_projection=linear(), code_predictor=linear()),
        wrapper=_module_tree(tts=_module_tree(head=linear())),
    )

    def quantized(model, spec=mlx_loader._MLXQuantizationSpec(), is_vlm=True):
        predicate = mlx_loader._compose_mlx_quant_predicate(model, spec, is_vlm=is_vlm)
        return {path for path, module in model.named_modules() if hasattr(module, "to_quantized") and predicate(path, module)}

    inside = {f"thinker.language_model.{leaf}" for leaf in ("per_layer_projection", "image_proj", "tts", "layers.0.q_proj")}
    # Speech generators are quantized like the decoder, wherever they sit; mlx-vlm keeps the code predictor dense.
    assert quantized(model) == inside | {"talker.text_projection", "wrapper.tts.head"}
    # Naming a module beside the decoder does not bring it back.
    assert quantized(model, mlx_loader._MLXQuantizationSpec(quantize_modules=("image_proj",))) == {"thinker.language_model.image_proj"}
    assert "image_proj.linear1" in quantized(model, is_vlm=False)
    predicate =mlx_loader._compose_mlx_quant_predicate(model, mlx_loader._MLXQuantizationSpec(), is_vlm=True)
    assert predicate("thinker.language_model.layers.0.q_proj", linear())

    # Without a decoder of its own to go by (Molmo Point), only names are skipped.
    class _Flat(nn.Module):
        language_model = property(lambda self: self)

    flat = _module_tree(_Flat, lm=_module_tree(q_proj=linear()), point_predictor=linear(), build_vit_embedding=linear())
    assert quantized(flat) == {"lm.q_proj", "point_predictor"}


def test_qwen3_omni_nested_audio_tower_is_frozen():
    from unsloth_zoo.mlx.utils import freeze_audio_modules
    audio_tower = _FrozenAudioModule()
    model = type("Qwen3Omni", (), {
        "thinker": type("Thinker", (), {"audio_tower": audio_tower})(),
    })()
    assert freeze_audio_modules(model) == ["audio_tower"]
    assert audio_tower.frozen


def test_qwen3_omni_audio_output_modules_are_frozen():
    from unsloth_zoo.mlx.utils import freeze_audio_modules
    model = type("Qwen3Omni", (), {
        "talker": _FrozenAudioModule(),
        "code2wav": _FrozenAudioModule(),
    })()
    assert set(freeze_audio_modules(model)) == {"talker", "code2wav"}
    assert model.talker.frozen and model.code2wav.frozen


def test_every_owner_of_an_audio_name_is_frozen_not_just_the_first():
    """Stopping at the first owner left a distinct nested tower trainable."""
    from unsloth_zoo.mlx.utils import freeze_audio_modules

    outer, nested = _FrozenAudioModule(), _FrozenAudioModule()
    model = type("TwoLevel", (), {
        "audio_tower": outer,
        "thinker": type("Thinker", (), {"audio_tower": nested})(),
    })()

    assert freeze_audio_modules(model).count("audio_tower") == 2
    assert outer.frozen and nested.frozen


def test_a_module_shared_by_two_owners_is_frozen_once():
    """Identity dedupe: an alias must not be reported as a second module."""
    from unsloth_zoo.mlx.utils import freeze_audio_modules

    shared = _FrozenAudioModule()
    model = type("Aliased", (), {
        "audio_tower": shared,
        "language_model": type("LM", (), {"audio_tower": shared})(),
    })()

    assert freeze_audio_modules(model) == ["audio_tower"]
    assert shared.frozen


class _RelativePosition(nn.Module):
    def __init__(self):
        super().__init__()


class _AudioAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.relative_k_proj = nn.Linear(2, 2)
        # As mlx-vlm's Gemma 4 audio attention builds it: no Module.__init__.
        self._rel_pos = _RelativePosition.__new__(_RelativePosition)
        self._rel_pos.pos_proj = self.relative_k_proj


def test_a_loaded_model_freezes_modules_built_without_init():
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx.loader import _finish_load
    from unsloth_zoo.mlx.utils import freeze_audio_modules

    model = nn.Module()
    model.language_model = nn.Linear(2, 2)
    model.audio_tower = _AudioAttention()
    _finish_load(model, None)

    assert freeze_audio_modules(model) == ["audio_tower"]
    assert {name for name, _ in tree_flatten(model.trainable_parameters())} == {
        "language_model.weight", "language_model.bias",
    }


def test_nemotron_floor_clears_the_unconditional_sound_conv_sanitize():
    """Below 0.6.10, sanitize_audio_weights double-transposes a pre-converted sound conv ((128,3,3,1) -> (128,3,1,3)) so the checkpoint cannot load."""
    from unsloth_zoo.mlx import utils as mlx_utils

    floor = mlx_utils._AUDIO_QUALIFIED_FAMILIES["nemotron_h_nano_omni"]
    assert floor.minimum == "0.6.10"
    assert not floor.admits("0.6.7")
    assert floor.admits("0.6.10")


def test_a_turn_without_content_is_returned_untouched():
    """A message dict without a content key must come back unchanged; indexing it raised KeyError, unlike every other shape check in this helper."""
    from unsloth_zoo.mlx.loader import _normalize_qwen3_omni_counted_message

    for message in ({"role": "user"}, {"role": "assistant", "content": None}):
        assert _normalize_qwen3_omni_counted_message(message, 1, 1, {}) == message


def test_stated_spans_refuse_the_left_padding_repair():
    """The left-padding repair moves tokens but re-derives nothing, so stated spans keep stale positions and misplace audio; no later check would catch it."""
    from unsloth_zoo.mlx.utils import _right_pad_vlm_rows

    left_padded = _bounds_inputs([[[4, 6]]], width=8)
    left_padded["attention_mask"] = np.array([[0, 0, 1, 1, 1, 1, 1, 1]], np.int32)
    with pytest.raises(ValueError, match=r"row\(s\) \[0\] content-first"):
        _right_pad_vlm_rows(left_padded, _FakeProcessor())

    # Interior padding moves tokens just as leading padding does, so the refusal covers it and must not call the layout merely left-padded.
    interior = _bounds_inputs([[[5, 7]]], width=8)
    interior["attention_mask"] = np.array([[1, 1, 0, 0, 1, 1, 1, 1]], np.int32)
    with pytest.raises(ValueError, match=r"row\(s\) \[0\] content-first"):
        _right_pad_vlm_rows(interior, _FakeProcessor())

    # Already content-first: the repair is a no-op and must not refuse.
    right_padded = _bounds_inputs([[[1, 3]]], width=8)
    right_padded["attention_mask"] = np.array([[1, 1, 1, 1, 1, 1, 0, 0]], np.int32)
    _right_pad_vlm_rows(right_padded, _FakeProcessor())

    # These processors report the field on every batch, empty without audio, so keying the refusal on the field would strand text-only rows.
    no_audio = _bounds_inputs([[], []], width=8, rows=2, features=0)
    no_audio["attention_mask"] = np.array([[0, 0, 1, 1, 1, 1, 1, 1],
                                           [0, 1, 1, 1, 1, 1, 1, 1]], np.int32)
    repaired = _right_pad_vlm_rows(no_audio, _FakeProcessor())
    assert np.asarray(repaired["attention_mask"])[:, 0].tolist() == [1, 1]

    # Only the text-only row moves; the audio row keeps its layout, so its spans keep naming the same tokens and the batch stays repairable.
    neighbour_moves = _bounds_inputs([[[1, 3]], []], width=8, rows=2)
    neighbour_moves["attention_mask"] = np.array([[1, 1, 1, 1, 1, 1, 0, 0],
                                                  [0, 0, 1, 1, 1, 1, 1, 1]], np.int32)
    repaired = _right_pad_vlm_rows(neighbour_moves, _FakeProcessor())
    assert np.asarray(repaired["attention_mask"])[:, 0].tolist() == [1, 1]

    # The moving span-bearing row is not row 0; checking only the first row's spans would repair this batch and strand row 1's coordinates.
    later_row = _bounds_inputs([[[1, 3]], [[4, 6]]], width=8, rows=2, features=2)
    later_row["attention_mask"] = np.array([[1, 1, 1, 1, 1, 1, 0, 0],
                                            [0, 0, 1, 1, 1, 1, 1, 1]], np.int32)
    with pytest.raises(ValueError, match=r"row\(s\) \[1\] content-first"):
        _right_pad_vlm_rows(later_row, _FakeProcessor())


def _image_bound_inputs(bounds, mask):
    """A MiniCPM-shaped batch: per-row (images, 2) columns into the ids."""
    mask = np.array(mask, np.int32)
    return {
        "input_ids": np.arange(1, mask.size + 1, dtype=np.int32).reshape(mask.shape),
        "attention_mask": mask,
        "image_bound": [
            np.array(row, np.int32).reshape(-1, 2) if row else np.zeros((0, 2), np.int32)
            for row in bounds
        ],
    }


def test_stated_image_bounds_refuse_the_left_padding_repair():
    """image_bound, like audio_bounds, holds absolute columns that the sidecar relocation leaves stale, so the repair
    refuses it rather than scatter images onto moved tokens."""
    from unsloth_zoo.mlx.utils import _right_pad_vlm_rows

    moved = _image_bound_inputs([[[2, 4]]], [[0, 0, 1, 1, 1]])
    with pytest.raises(ValueError, match=r"row\(s\) \[0\] content-first"):
        _right_pad_vlm_rows(moved, _FakeProcessor())
    with pytest.raises(ValueError, match="image positions as spans"):
        _right_pad_vlm_rows(
            _image_bound_inputs([[[2, 4]]], [[0, 0, 1, 1, 1]]), _FakeProcessor())

    # Interior padding moves tokens exactly as leading padding does.
    with pytest.raises(ValueError, match=r"row\(s\) \[0\] content-first"):
        _right_pad_vlm_rows(
            _image_bound_inputs([[[3, 4]]], [[1, 0, 0, 1, 1]]), _FakeProcessor())

    # Already content-first: the repair is a no-op and must not refuse.
    _right_pad_vlm_rows(
        _image_bound_inputs([[[0, 2]]], [[1, 1, 1, 0, 0]]), _FakeProcessor())

    # Reported on every batch and empty when the row has no image, so keying the refusal on the field would strand text-only rows.
    repaired = _right_pad_vlm_rows(
        _image_bound_inputs([[], []], [[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]]),
        _FakeProcessor())
    assert np.asarray(repaired["attention_mask"])[:, 0].tolist() == [1, 1]

    # Only the bound-free row moves, so the batch is still repairable.
    repaired = _right_pad_vlm_rows(
        _image_bound_inputs([[[0, 2]], []], [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]]),
        _FakeProcessor())
    assert np.asarray(repaired["attention_mask"])[:, 0].tolist() == [1, 1]

    # The moving bound-bearing row is not row 0.
    with pytest.raises(ValueError, match=r"row\(s\) \[1\] content-first"):
        _right_pad_vlm_rows(
            _image_bound_inputs([[[0, 2]], [[2, 4]]],
                                [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]]),
            _FakeProcessor())


def test_spans_that_do_not_name_a_placeholder_run_are_refused():
    """Processors pair the n-th opening delimiter with the n-th closing one, so a delimiter in the rendered text shifts
    later pairs onto ordinary tokens; only the named tokens reveal it."""
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact

    shifted = _bounds_inputs([[[1, 4]]], width=8)
    # start delimiter, prefix, start delimiter, placeholder, end delimiter, ...
    shifted["input_ids"] = np.array([[9, 5, 9, 0, 8, 6, 6, 6]], dtype=np.int32)
    with pytest.raises(ValueError, match="does not name a placeholder run"):
        _assert_audio_runs_intact(shifted, [1], _FakeProcessor(), 8)

    # Two rows whose runs disagree: one of them is not the placeholder token.
    mixed = _bounds_inputs([[[1, 3]], [[1, 3]]], width=8, rows=2, features=2)
    mixed["input_ids"] = np.array([[9, 0, 0, 8, 6, 6, 6, 6],
                                   [9, 4, 4, 8, 6, 6, 6, 6]], dtype=np.int32)
    with pytest.raises(ValueError, match="does not name a placeholder run"):
        _assert_audio_runs_intact(mixed, [1, 1], _FakeProcessor(), 8)

    # Two spans in one row, the second naming a different repeated token; comparing only each row's first span would wrongly accept this.
    within_row = _bounds_inputs([[[1, 3], [4, 6]]], width=8, features=2)
    within_row["input_ids"] = np.array([[9, 0, 0, 9, 4, 4, 8, 6]], dtype=np.int32)
    with pytest.raises(ValueError, match="does not name a placeholder run"):
        _assert_audio_runs_intact(within_row, [2], _FakeProcessor(), 8)

    # And the batch this is all protecting: two rows, two clips, one marker.
    valid = _bounds_inputs([[[1, 3]], [[1, 3], [4, 6]]], width=8, rows=2,
                           features=3)
    valid["input_ids"] = np.array([[9, 0, 0, 8, 6, 6, 6, 6],
                                   [9, 0, 0, 9, 0, 0, 8, 6]], dtype=np.int32)
    _assert_audio_runs_intact(valid, [1, 2], _FakeProcessor(), 8)


def test_clips_the_extractor_would_truncate_are_refused():
    """Clips past the extractor window are refused; a run sized from the waveform sits a position or two above the
    embeddings on ordinary clips (upstream rounding) and must still be accepted."""
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact

    class _Windowed(_FakeProcessor):
        audio_processor = type("_Ex", (), {"n_samples": 16, "sampling_rate": 16})()

    inputs = _bounds_inputs([[], [[1, 3]]], width=8, rows=2)
    with pytest.raises(ValueError, match="row 1 carries a 17-sample audio clip"):
        _assert_audio_runs_intact(inputs, [0, 1], _Windowed(), 8,
                                  clips=[[], [np.zeros(17, np.float32)]])

    # The second clip is the long one: checking only the first would miss it.
    two_clips = _bounds_inputs([[], [[1, 3], [4, 6]]], width=8, rows=2, features=2)
    with pytest.raises(ValueError, match="row 1 carries a 17-sample audio clip"):
        _assert_audio_runs_intact(
            two_clips, [0, 2], _Windowed(), 8,
            clips=[[], [np.zeros(16, np.float32), np.zeros(17, np.float32)]],
        )

    _assert_audio_runs_intact(inputs, [0, 1], _Windowed(), 8,
                              clips=[[], [np.zeros(16, np.float32)]])


def test_text_carrying_the_audio_delimiters_itself_is_refused(monkeypatch):
    """Text carrying the audio delimiters itself is refused before expansion: the processor pairs delimiters across the
    row, so a foreign one can stand in for the generated span."""
    class _Delimited(_FakeGemmaAudioProcessor):
        tokenizer = type("_Tok", (_FakeGemmaAudioProcessor.tokenizer.__class__,), {
            "audio_start_id": 301, "audio_end_id": 302,
            "convert_ids_to_tokens": staticmethod(
                lambda i: {301: "<|audio_start|>", 302: "<|audio_end|>"}.get(i)),
        })()

    processor = _Delimited()
    _qualify(monkeypatch, processor=processor)
    # Either delimiter alone is enough to shift the pairing, so each is refused on its own, not only a well-formed pair.
    for text, named in (("<|audio_start|>x<|audio_end|> hi", "<|audio_start|>"),
                        ("<|audio_start|> hi", "<|audio_start|>"),
                        ("<|audio_end|> hi", "<|audio_end|>")):
        row = _audio_row(_CLIP)
        row["messages"][0]["content"][1]["text"] = text
        with pytest.raises(ValueError, match=f"already contains {re.escape(named)}"):
            _finalized_collate([row], processor, 16, None)

    # The delimiter is on the second audio row; a check reading only the first would let it through and shift that row's spans.
    later = _audio_row(_CLIP)
    later["messages"][0]["content"][1]["text"] = "<|audio_start|> hi"
    with pytest.raises(ValueError, match="row 1 already contains"):
        _finalized_collate([_audio_row(_CLIP), later], processor, 16, None)

    # Pairing is per row, so a row with no clip has none to disturb: a text-only sibling may say whatever it likes beside an audio row.
    sibling = _audio_row(None, text="<|audio_start|> plain")
    _finalized_collate([_audio_row(_CLIP), sibling], processor, 16, None)


def test_ragged_image_metadata_survives_an_audio_batch():
    """Audio rows may carry images; their per-row image coordinates are ragged like audio spans, and the model indexes both by row, so both must survive batching."""
    from unsloth_zoo.mlx.utils import _to_mx_vlm_batch

    batch = _to_mx_vlm_batch({
        "input_ids": np.zeros((2, 8), dtype=np.int32),
        "audio_bounds": [np.zeros((0, 2), np.int32), np.array([[1, 3]])],
        "image_bound": [np.array([[1, 3], [4, 6]]), np.array([[2, 5]])],
        "tgt_sizes": [np.array([[4, 4], [4, 4]]), np.array([[8, 8]])],
    })
    assert [np.asarray(r).tolist() for r in batch["image_bound"]] == [
        [[1, 3], [4, 6]], [[2, 5]]
    ]
    assert [np.asarray(r).tolist() for r in batch["tgt_sizes"]] == [
        [[4, 4], [4, 4]], [[8, 8]]
    ]


def test_clips_of_unequal_duration_all_reach_the_model():
    """Audio features are ragged (one array per clip) and cannot stack; keeping only the first silently trains other clips against features from another clip."""
    from unsloth_zoo.mlx.utils import (
        _assert_audio_features_present, _to_mx_vlm_batch,
        _vlm_batch_carries_audio,
    )

    inputs = {
        "input_ids": np.zeros((1, 8), dtype=np.int32),
        "input_features": [np.zeros((80, 300), np.float32),
                           np.zeros((80, 137), np.float32)],
    }
    # The count the collation established, before the conversion touches it.
    _assert_audio_features_present(inputs, 2, _FakeProcessor())

    features = _to_mx_vlm_batch(inputs)["input_features"]
    assert len(features) == 2, "a clip was dropped by the conversion"
    assert [tuple(f.shape) for f in features] == [(80, 300), (80, 137)]
    # The batch still reports itself as audio, so it is routed eagerly rather than into a compiled signature with no fixed shape.
    assert _vlm_batch_carries_audio({"input_features": features}) is True

    # Equal-length clips stack as before -- the fallback is not the usual path.
    stacked = _to_mx_vlm_batch({
        "input_features": [np.zeros((80, 300), np.float32)] * 2,
    })["input_features"]
    assert tuple(stacked.shape) == (2, 80, 300)


def test_nemotron_sound_clips_stay_a_list_even_when_shapes_match():
    """Equal-length Nemotron waveforms must retain the list contract."""
    from unsloth_zoo.mlx.utils import (
        _assert_audio_features_present, _to_mx_vlm_batch,
        _vlm_batch_carries_audio,
    )
    inputs = {"sound_clips": [np.zeros(1600, np.float32),
                              np.ones(1600, np.float32)]}
    _assert_audio_features_present(inputs, 2, _FakeProcessor())
    clips = _to_mx_vlm_batch(inputs)["sound_clips"]
    assert isinstance(clips, list) and len(clips) == 2
    assert all(tuple(clip.shape) == (1600,) for clip in clips)
    assert _vlm_batch_carries_audio({"sound_clips": clips}) is True


def test_mixed_aspect_ratio_images_all_reach_the_model():
    """Gemma 4 keeps differently shaped images as a ragged list; the generic conversion must keep every image in row order, not only the first tensor."""
    from unsloth_zoo.mlx.utils import _to_mx_vlm_batch

    source = (
        np.full((3, 4, 7), 11, dtype=np.float32),
        np.full((3, 6, 5), 29, dtype=np.float32),
    )
    for images in (source, source[::-1]):
        pixels = _to_mx_vlm_batch({"pixel_values": list(images)})["pixel_values"]

        assert isinstance(pixels, list)
        assert [tuple(image.shape) for image in pixels] == [tuple(image.shape) for image in images]
        assert [float(np.asarray(image)[1, -1, -1]) for image in pixels] == [
            float(image[1, -1, -1]) for image in images
        ]


def test_equal_shape_images_stack_without_data_loss():
    from unsloth_zoo.mlx.utils import _to_mx_vlm_batch

    dense_source = [
        np.full((3, 4, 7), 41, dtype=np.float32),
        np.full((3, 4, 7), 73, dtype=np.float32),
    ]
    dense = _to_mx_vlm_batch({"pixel_values": dense_source})["pixel_values"]
    assert tuple(dense.shape) == (2, *dense_source[0].shape)
    assert [float(np.asarray(dense)[row, 1, -1, -1]) for row in (0, 1)] == [41.0, 73.0]


def test_nested_audio_rows_are_paired_clip_by_clip():
    """Processors wanting (samples, rate) pairs may nest audio per row (MiniCPM-o); pairing must go clip by clip, or
    rows fuse into one rateless 2-D clip, or numpy raises when clip lengths differ."""
    from unsloth_zoo.mlx.utils import (
        _AudioClip, _audio_payload_as_pairs, _format_vlm_audio_for_processor,
    )

    nesting = type("_MiniCPMOProcessor", (), {})
    nesting.__module__ = "transformers.models.minicpmo.processing_minicpmo"

    rows = [[_AudioClip(np.zeros(1600, np.float32), 16000),
             _AudioClip(np.zeros(800, np.float32), 22050)],
            [_AudioClip(np.zeros(1600, np.float32), 16000)]]
    payload = _format_vlm_audio_for_processor(rows, processor=nesting())
    paired = _audio_payload_as_pairs(payload, nesting())

    assert [len(row) for row in paired] == [2, 1], "the row layout was lost"
    assert [[rate for _, rate in row] for row in paired] == [
        [16000, 22050], [16000]
    ], "clips took a neighbour's rate"
    assert [[tuple(s.shape) for s, _ in row] for row in paired] == [
        [(1600,), (800,)], [(1600,)]
    ]


def test_collation_hands_the_clip_lengths_to_the_window_check(monkeypatch):
    """The window check can only see clips that collation passes it, so dropping that wiring would leave it live but blind."""
    class _Spans(_FakeGemmaAudioProcessor):
        audio_processor = type("_Ex", (), {"n_samples": 4, "sampling_rate": 16})()

        def __call__(self, text, audio=None, max_length=None, **kwargs):
            out = super().__call__(text, audio, max_length, **kwargs)
            out["audio_bounds"] = [
                np.array([[2, 5]] * v.count("<audio>"), np.int32) for v in text
            ]
            return out

    processor = _Spans()
    _qualify(monkeypatch, processor=processor)
    # Pre-rendered text cannot be given a placeholder per piece.
    with pytest.raises(ValueError, match="audio clip"):
        _finalized_collate([{"text": "<audio>", "audio": [_CLIP]}], processor, 16, None)


def _run_capped_processor(window=None, n_samples=None, cap=True):
    """A cap of 8 samples: two tokens of 250 ms at 16 Hz."""
    class _Extractor:
        sampling_rate = 16

    if window is not None:
        _Extractor.__call__ = lambda self, audio, max_length=window, truncation=True: None
    if n_samples is not None:
        _Extractor.n_samples = n_samples

    class _Processor:
        feature_extractor = _Extractor()
        audio_seq_length = 2 if cap else None
        audio_ms_per_token = 250 if cap else None

    return _Processor()


@pytest.mark.parametrize("window", [None, 16])
def test_a_clip_longer_than_its_capped_run_is_refused_when_its_audio_is_kept(
        monkeypatch, window):
    """Gemma 4 unified caps the run but keeps every frame, and placeholders fill in order, so surplus frames would merge
    into the next clip's positions; refuse when audio is kept."""
    from unsloth_zoo.mlx import utils

    monkeypatch.setattr(utils, "_reported_cut_audio", set())
    processor = _run_capped_processor(window=window)
    fits, long = np.zeros(8, np.float32), np.zeros(9, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        utils._assert_audio_runs_cover_their_clips([[fits], [fits, fits]], processor)
    # The batch's last clip has no next one for its surplus to land on.
    with pytest.warns(UserWarning, match="first 8 samples"):
        utils._assert_audio_runs_cover_their_clips([[fits], [fits, long]], processor)
    with pytest.raises(ValueError, match="row 1 carries a 9-sample.*at most 8 samples"):
        utils._assert_audio_runs_cover_their_clips([[fits], [long, fits]], processor)


@pytest.mark.parametrize("kwargs", [
    dict(window=8), dict(window=6), dict(n_samples=8, cap=False),
    dict(window=8, cap=False),
])
def test_a_clip_its_extractor_cuts_is_warned_about_once(monkeypatch, kwargs):
    """Gemma 4, Gemma 3n and Qwen3-Omni cut the waveform and size the run from what remains, so rows stay aligned and only lose audio."""
    from unsloth_zoo.mlx import utils

    monkeypatch.setattr(utils, "_reported_cut_audio", set())
    processor = _run_capped_processor(**kwargs)
    limit = kwargs.get("window") or kwargs["n_samples"]
    fits, long = np.zeros(limit, np.float32), np.zeros(limit + 1, np.float32)
    rows = [[fits, long], [fits]]
    with pytest.warns(UserWarning, match=f"first {limit} samples"):
        utils._assert_audio_runs_cover_their_clips(rows, processor)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        utils._assert_audio_runs_cover_their_clips(rows, processor)
        utils._assert_audio_runs_cover_their_clips(
            rows, _run_capped_processor(cap=False))


def test_a_cap_the_corrected_count_ignores_refuses_nothing(monkeypatch):
    """Gemma 4's placeholder count is read off the extractor's frames instead of the configured cap, so clips past the cap are still fully covered."""
    from unsloth_zoo.mlx import utils

    monkeypatch.setattr(utils, "_reported_cut_audio", set())
    processor = _run_capped_processor(window=16)
    monkeypatch.setattr(utils, "_AUDIO_PROCESSOR_REPAIRS", {
        utils._audio_family_from_processor(processor): None})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        utils._assert_audio_runs_cover_their_clips(
            [[np.zeros(16, np.float32)]], processor)
    with pytest.warns(UserWarning, match="first 16 samples"):
        utils._assert_audio_runs_cover_their_clips(
            [[np.zeros(17, np.float32)]], processor)


@pytest.mark.parametrize("row", ["messages", "prompt_completion"])
def test_collation_hands_the_clip_lengths_to_the_run_cap_check(monkeypatch, row):
    class _Capped(_FakeGemmaAudioProcessor):  # a cap of 16 samples
        audio_seq_length = 1
        audio_ms_per_token = 1

    processor = _Capped()
    _qualify(monkeypatch, processor=processor)
    # Pre-rendered text cannot be given a placeholder per piece.
    audio = [{"array": np.zeros(17, np.float32), "sampling_rate": 16000}]
    item = {"text": "<audio>", "audio": audio}
    if row == "prompt_completion":
        item = {"prompt": "<audio>", "completion": "ok", "audio": audio}
    with pytest.raises(ValueError, match="Split the clip"):
        _finalized_collate([item, item], processor, 16, None)


def test_a_clip_past_the_window_is_split_into_near_equal_pieces():
    from unsloth_zoo.mlx.utils import _AudioClip, _split_audio_past_the_window

    processor = _run_capped_processor()  # keeps 8 samples of a clip
    short = _AudioClip(np.arange(8, dtype=np.float32), 16)
    long = _AudioClip(np.arange(17, dtype=np.float32), 16)
    messages = [
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "A"}]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "B"}, {"type": "audio"}]},
    ]
    split, pieces = _split_audio_past_the_window(messages, [short, long], processor)
    assert [[part["type"] for part in m["content"]] if isinstance(m["content"], list)
            else m["content"] for m in split] == [
        ["audio", "text"], "ok", ["text", "audio", "audio", "audio"]]
    assert [len(piece) for piece in pieces] == [8, 6, 6, 5]
    assert np.array_equal(np.concatenate(pieces[1:]), long)
    assert {piece.sampling_rate for piece in pieces} == {16}

    empty = _AudioClip(np.zeros(0, dtype=np.float32), 16)
    split, pieces = _split_audio_past_the_window(messages, [empty, long], processor)
    assert pieces[0] is empty and [len(piece) for piece in pieces[1:]] == [6, 6, 5]

    for unsplit in ([short, short], [long]):  # nothing over; parts and clips differ
        same, clips = _split_audio_past_the_window(messages, unsplit, processor)
        assert same is messages and clips is unsplit
    for rendered, clips in (("Hello.", []), ("<audio>", [long])):
        assert _split_audio_past_the_window(rendered, clips, processor)[0] is rendered


@pytest.mark.parametrize("row", ["messages", "bare_list", "prompt_completion"])
def test_collation_gives_each_piece_of_a_long_clip_its_own_run(monkeypatch, row):
    """Otherwise the audio past the window is never trained on."""
    seen = {}

    class _Capped(_FakeGemmaAudioProcessor):  # a cap of 16 samples
        audio_seq_length = 1
        audio_ms_per_token = 1

        def __call__(self, text, audio=None, max_length=None, **kwargs):
            seen["audio"] = audio or seen.get("audio")
            return super().__call__(text, audio, max_length, **kwargs)

    processor = _Capped()
    _qualify(monkeypatch, processor=processor)
    wave = np.arange(32, dtype=np.float32)
    item = _audio_row({"array": wave, "sampling_rate": 16000})
    if row == "prompt_completion":
        item = {"prompt": item["messages"][:1], "completion": item["messages"][1:]}
    if row == "bare_list":
        item = item["messages"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        batch = _finalized_collate([item], processor, 64, None)
    batch = batch[0] if isinstance(batch, tuple) else batch
    assert [np.asarray(piece).tolist() for piece in seen["audio"]] == [
        wave[:16].tolist(), wave[16:].tolist()]
    ids = np.asarray(batch["input_ids"])[0].tolist()
    assert ids.count(301) == 2 and ids.count(300) == 2 * processor.soft_tokens


def test_ids_the_run_path_rejects_are_rejected_on_the_bounds_path_too():
    """Rows and width must not be read from shape[0] and shape[1], which would take a 3-D batch for an 8-wide one and pass its extra axis on."""
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact

    inputs = _bounds_inputs([[[1, 3]]], width=8)
    inputs["input_ids"] = np.zeros((1, 8, 1), dtype=np.int32)
    inputs.pop("attention_mask")
    with pytest.raises(ValueError, match="cannot verify audio alignment"):
        _assert_audio_runs_intact(inputs, [1], _FakeProcessor(), 8)


def test_audio_clips_are_grouped_per_row_when_the_processor_assigns_them():
    """A flat audio list leaves row assignment to a marker count in the rendered text, which a chat template need not emit, so clips land on row 0; group per row."""
    from unsloth_zoo.mlx.utils import _format_vlm_audio_for_processor

    class _MiniCPMOProcessor(_FakeProcessor):  # matched by class name, as images are
        pass

    # A row with two clips: keeping only the first would drop one, and the span count would then disagree with what the row carries.
    clips = [[], ["one", "two"]]
    assert _format_vlm_audio_for_processor(clips, _MiniCPMOProcessor()) == [
        [], ["one", "two"]
    ]
    assert _format_vlm_audio_for_processor(clips, _FakeProcessor()) == ["one", "two"]
    assert _format_vlm_audio_for_processor([[], []], _MiniCPMOProcessor()) is None


def test_collation_hands_the_processor_the_grouping_it_assigns_by(monkeypatch):
    """The grouping the helper decides is lost if collation calls it without the processor; the payload then silently reverts to flat and rows are guessed."""
    seen = {}

    class _MiniCPMOish(_FakeGemmaAudioProcessor):
        def __call__(self, text, audio=None, max_length=None, **kwargs):
            seen["audio"] = audio
            flat = [clip for row in audio for clip in row] if audio else audio
            return super().__call__(text, flat, max_length, **kwargs)

    processor = _MiniCPMOish()
    _qualify(monkeypatch, processor=processor)
    audio_row = dict(_audio_row(None, placeholder_only=True), audio=_CLIP)
    _finalized_collate([_audio_row(None, text="plain"), audio_row], processor, 16, None)
    assert [len(row) for row in seen["audio"]] == [0, 1]


def test_stated_spans_are_checked_instead_of_soft_token_runs():
    """Run interiors need not be audio-specific tokens, so stated spans are checked rather than counted runs; spans with no payload behind them must fail."""
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact

    _assert_audio_runs_intact(_bounds_inputs([[[1, 5]]]), [1], _FakeProcessor(), 8)

    without_payload = _bounds_inputs([[[1, 5]]])
    without_payload.pop("audio_features")
    with pytest.raises(ValueError, match="audio"):
        _assert_audio_runs_intact(without_payload, [1], _FakeProcessor(), 8)

    # Presence is not enough: the payload needs exactly one entry per span, or a clip's placeholders would be filled from another clip's features.
    for features in (1, 3):
        with pytest.raises(ValueError, match="audio"):
            _assert_audio_runs_intact(
                _bounds_inputs([[[1, 3], [4, 6]]], features=features), [2],
                _FakeProcessor(), 8,
            )
    _assert_audio_runs_intact(
        _bounds_inputs([[[1, 3], [4, 6]]], features=2), [2], _FakeProcessor(), 8,
    )


def test_audio_span_positions_are_excluded_from_the_loss():
    """Placeholder positions are inputs, not targets, and cannot be masked by id when the marker is the unknown token; each row must be masked by its own spans."""
    from unsloth_zoo.mlx.utils import _stage_vlm_label_mask_np

    inputs = _bounds_inputs([[[2, 5]], [], [[0, 1], [6, 8]]], width=8, rows=3)
    mask = _stage_vlm_label_mask_np(inputs)
    assert mask[0].tolist() == [0, 0, 1, 1, 1, 0, 0, 0]
    assert mask[1].tolist() == [0] * 8
    assert mask[2].tolist() == [1, 0, 0, 0, 0, 0, 1, 1]


@pytest.mark.parametrize("bounds, expected", [
    # Rows with different clip counts cannot be stacked; keeping only the first row would tell later rows they have no
    # audio while placeholders still occupy the sequence.
    ([np.array([[1, 3]]), np.array([[1, 3], [4, 7]])], [[[1, 3]], [[1, 3], [4, 7]]]),
    # A row without audio beside one with it: the empty row must stay empty and stay a row, or the audio row's index moves.
    ([np.zeros((0, 2), np.int32), np.array([[1, 3]])], [[], [[1, 3]]]),
])
def test_ragged_audio_bounds_survive_conversion_to_mlx(bounds, expected):
    from unsloth_zoo.mlx.utils import _to_mx_vlm_batch

    batch = _to_mx_vlm_batch({
        "input_ids": np.zeros((2, 8), dtype=np.int32),
        "audio_bounds": bounds,
        # Nested ints, the shape MiniCPM-o reports: no array to stack, so this rides the ordinary passthrough with no per-row handling.
        "audio_feature_lens": [[9], [9, 4]],
    })
    assert [np.asarray(r).tolist() for r in batch["audio_bounds"]] == expected
    assert batch["audio_feature_lens"] == [[9], [9, 4]]


def test_audio_spans_are_masked_on_the_deferred_label_path_too():
    """Labels decided at finalize must also exclude audio spans; masking only in host staging would supervise audio under train_on_responses_only."""
    import mlx.core as current_mx
    if current_mx is not mx:
        pytest.skip("requires real MLX runtime without mlx_simulation monkeypatch")
    from unsloth_zoo.mlx.utils import _apply_vlm_label_masks

    batch = {
        "input_ids": mx.array([[5, 6, 7, 8, 9, 10]], dtype=mx.int32),
        "attention_mask": mx.array([[1, 1, 1, 1, 1, 1]], dtype=mx.int32),
        "audio_bounds": [mx.array([[2, 5]], dtype=mx.int32)],
    }
    derived = np.asarray(_apply_vlm_label_masks(batch)).tolist()
    assert derived == [[5, 6, -100, -100, -100, 10]]

    supplied = mx.array([[-100, -100, 7, 8, 9, 10]], dtype=mx.int32)
    responses_only = np.asarray(_apply_vlm_label_masks(batch, supplied)).tolist()
    assert responses_only == [[-100, -100, -100, -100, -100, 10]]

    # Each row uses its own spans: broadcasting row 0's would supervise row 1's audio positions and mask text it should be learning.
    rows = {
        "input_ids": mx.array([[5, 6, 7, 8, 9, 10]] * 2, dtype=mx.int32),
        "attention_mask": mx.array([[1] * 6] * 2, dtype=mx.int32),
        "audio_bounds": [mx.array([[0, 2]], dtype=mx.int32),
                         mx.array([[4, 6]], dtype=mx.int32)],
    }
    assert np.asarray(_apply_vlm_label_masks(rows)).tolist() == [
        [-100, -100, 7, 8, 9, 10], [5, 6, 7, 8, -100, -100],
    ]


def test_an_empty_audio_payload_is_not_audio():
    """MiniCPM-o hands text-only batches audio_features shaped (0, 80, 0); treating that as audio would route the run eagerly and abort a strict one."""
    from unsloth_zoo.mlx.utils import _vlm_batch_carries_audio

    assert not _vlm_batch_carries_audio({"audio_features": np.zeros((0, 80, 0), np.float32)})
    assert _vlm_batch_carries_audio({"audio_features": np.zeros((1, 80, 4), np.float32)})
    # A payload can arrive as a plain sequence too, and an empty one is no more audio than an empty array is.
    assert not _vlm_batch_carries_audio({"input_audio_embeds": []})
    assert _vlm_batch_carries_audio({"input_audio_embeds": [object()]})
    assert not _vlm_batch_carries_audio({"sound_clips": []})


def test_audio_spans_are_checked_against_attended_positions():
    """A span covering padding is not placed on attended tokens; rows arrive content-first, so the check runs per row over the positions each span names."""
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact

    # Row 1's span starts on content and runs into padding; row 0 attends everything, and a check of only the first span position also misses it.
    straddling = _bounds_inputs([[[1, 3]], [[3, 6]]], width=8, rows=2, features=2)
    straddling["attention_mask"] = np.array([[1, 1, 1, 1, 1, 1, 1, 1],
                                             [1, 1, 1, 1, 0, 0, 0, 0]], np.int32)
    with pytest.raises(ValueError, match="row 1 .* covering padding"):
        _assert_audio_runs_intact(straddling, [1, 1], _FakeProcessor(), 8)


def test_audio_bounds_require_a_row_per_tokenized_row():
    """Bounds are indexed per row by the model, so a row count that disagrees with the tokenized rows silently leaves audio unplaced; all three counts must agree."""
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact

    # Dataset rows and tokenized rows agree; only the bounds disagree, so a check comparing just those two would pass this batch.
    inputs = _bounds_inputs([[[1, 3]]], width=8, rows=2, features=2)
    with pytest.raises(ValueError, match="tokenized row"):
        _assert_audio_runs_intact(inputs, [1, 1], _FakeProcessor(), 8)

    # Bounds and dataset rows agree; the tokenized rows do not.
    fewer_ids = _bounds_inputs([[[1, 3]], [[1, 3]]], width=8, rows=1, features=2)
    with pytest.raises(ValueError, match="tokenized row"):
        _assert_audio_runs_intact(fewer_ids, [1, 1], _FakeProcessor(), 8)

    # And the other direction: more bounds rows than the batch has.
    extra_bounds = _bounds_inputs([[[1, 3]], [[1, 3]], [[1, 3]]], width=8,
                                  rows=2, features=2)
    with pytest.raises(ValueError, match="tokenized row"):
        _assert_audio_runs_intact(extra_bounds, [1, 1], _FakeProcessor(), 8)

    # Bounds and tokenized rows agree but dataset rows do not; a check comparing only those two would accept this.
    extra_counts = _bounds_inputs([[[1, 3]], [[1, 3]]], width=8, rows=2, features=2)
    with pytest.raises(ValueError, match="dataset row"):
        _assert_audio_runs_intact(extra_counts, [1, 1, 1], _FakeProcessor(), 8)


def test_overlong_rows_are_refused_by_what_the_model_attends():
    """Caps each row's attended tokens, not padded width, since padding is not the row's own length."""
    from unsloth_zoo.mlx.utils import _assert_audio_runs_intact

    padded = _bounds_inputs([[[1, 3]]], width=12)
    padded["attention_mask"] = np.array([[1] * 6 + [0] * 6], dtype=np.int32)
    _assert_audio_runs_intact(padded, [1], _FakeProcessor(), 8)

    with pytest.raises(ValueError, match="row 0 is 12 tokens"):
        _assert_audio_runs_intact(_bounds_inputs([[[1, 3]]], width=12), [1],
                                  _FakeProcessor(), 8)

    # Row 1 is the one over the cap; reading row 0's mask every time would accept it, since row 0 stays under.
    later_row = _bounds_inputs([[[1, 3]], [[1, 3]]], width=12, rows=2, features=2)
    later_row["attention_mask"] = np.array([[1] * 6 + [0] * 6, [1] * 12], np.int32)
    with pytest.raises(ValueError, match="row 1 is 12 tokens"):
        _assert_audio_runs_intact(later_row, [1, 1], _FakeProcessor(), 8)


# --- can this checkpoint take audio at all: behaviour, not configuration ---


class _ProbeProcessor:

    def __init__(self, needs_text=None):
        self.needs_text = needs_text
        self.calls = 0

    @staticmethod
    def _samples(audio):
        clip = audio[0][0] if isinstance(audio[0], (list, tuple)) else audio[0]
        return np.asarray(clip, dtype=np.float32)

    def __call__(self, text, audio=None, **kwargs):
        self.calls += 1
        if self.needs_text is not None and text[0] != self.needs_text:
            raise ValueError("this processor wants its own marker")
        return {"input_ids": np.zeros((1, 8), np.int32),
                "audio_features": self._samples(audio)[:16].copy()}


class _AudioModel:
    def __init__(self, names=("language_model", "audio_tower")):
        self._names = names

    def named_modules(self):
        return [(name, None) for name in self._names]


def test_the_mlx_vlm_boundary_reshapes_audio_a_processor_cannot_unpack():
    """mlx-vlm sends bare waveforms and refuses tuples, so pair-taking processors are adapted here."""
    from unsloth_zoo.mlx.utils import _mlx_vlm_process_inputs_adapter

    class _Processor:
        # A rate mlx-vlm never consults, to catch a pairing that resolves the rate itself instead of using the samples' actual rate.
        sampling_rate = 22050

    def pairs_only(processor, prompts, images=None, audio=None, **kwargs):
        calls.append(audio)
        if any(not isinstance(entry, tuple) for entry in audio or ()):
            raise ValueError("too many values to unpack (expected 2)")
        return {"input_audio_embeds": audio}

    calls = []
    patched = _mlx_vlm_process_inputs_adapter(pairs_only)
    clip = np.zeros(4, dtype=np.float32)
    out = patched(_Processor(), ["hi"], audio=[clip])
    # mlx-vlm resamples a decoded file to feature_extractor.sampling_rate and falls back to 16 kHz, so that is the rate it assumes.
    assert [(int(np.asarray(s).size), r)
            for s, r in out["input_audio_embeds"]] == [(4, 16000)]
    assert len(calls) == 2, "the pair shape is a retry, not the first guess"

    # ...and when mlx-vlm has a rate of its own, that one is used.
    class _Resampled(_Processor):
        feature_extractor = type("_FE", (), {"sampling_rate": 24000})()

    calls = []
    out = _mlx_vlm_process_inputs_adapter(pairs_only)(
        _Resampled(), ["hi"], audio=[clip])
    assert [r for _s, r in out["input_audio_embeds"]] == [24000]

    # A request with no audio must not touch audio attributes at all, since processors expose some through properties that warn or raise.
    class _Hostile:
        @property
        def feature_extractor(self):
            raise AssertionError("a non-audio request asked for the audio rate")

    def text_only(processor, prompts, images=None, audio=None, **kwargs):
        return {"input_ids": prompts}

    assert _mlx_vlm_process_inputs_adapter(text_only)(
        _Hostile(), ["hi"])["input_ids"] == ["hi"]

    # Only a ValueError is a payload-shape refusal; another exception type carrying the same word is the processor's own failure, raised on the first call.
    seen = []

    def wrong_type(processor, prompts, images=None, audio=None, **kwargs):
        seen.append(audio)
        raise RuntimeError("cannot unpack, but not as a ValueError")

    with pytest.raises(RuntimeError, match="not as a ValueError"):
        _mlx_vlm_process_inputs_adapter(wrong_type)(
            _Processor(), ["hi"], audio=[clip])
    assert len(seen) == 1

    # Neither guard may go: a non-unpacking refusal, or an unpacking refusal with no audio to reshape, raises on the first call instead of retrying.
    for label, message, audio in (("not an unpacking refusal", "some other complaint", [clip]),
                                  ("nothing to reshape", "too many values to unpack", [])):
        seen = []

        def refuses(processor, prompts, images=None, audio=None,
                    _message=message, _seen=seen, **kwargs):
            _seen.append(audio)
            raise ValueError(_message)

        with pytest.raises(ValueError, match=re.escape(message)):
            _mlx_vlm_process_inputs_adapter(refuses)(
                _Processor(), ["hi"], audio=audio)
        assert len(seen) == 1, label

    # Only the retried call is answered with the first refusal; a failure while building the pairs says nothing about
    # what the processor wanted, so it is raised as itself.
    from unsloth_zoo.mlx.utils import _call_pairing_audio_on_refusal

    def always_refuses(call_kwargs):
        raise ValueError("too many values to unpack (expected 2)")

    def cannot_pair(_clips):
        raise RuntimeError("building the pairs failed on its own terms")

    with pytest.raises(RuntimeError, match="on its own terms"):
        _call_pairing_audio_on_refusal(
            always_refuses, {"audio": [clip]}, "audio", cannot_pair)

    # Every other argument the caller passed survives the retry, or a mixed image-and-audio request would silently lose its image.
    retries = []

    def records(processor, prompts, images=None, audio=None, **kwargs):
        retries.append({"images": images, "prompts": prompts, **kwargs})
        if any(not isinstance(entry, tuple) for entry in audio or ()):
            raise ValueError("too many values to unpack (expected 2)")
        return {"ok": True}

    _mlx_vlm_process_inputs_adapter(records)(
        _Processor(), ["hi"], images=["an image"], audio=[clip],
        padding_side="right")
    assert len(retries) == 2 and retries[0] == retries[1], retries

    def still_broken(processor, prompts, images=None, audio=None, **kwargs):
        if any(isinstance(entry, tuple) for entry in audio or ()):
            raise RuntimeError("the retry's error, which must not surface")
        raise ValueError("too many values to unpack (expected 2)")

    with pytest.raises(ValueError, match="too many values"):
        _mlx_vlm_process_inputs_adapter(still_broken)(
            _Processor(), ["hi"], audio=[clip])


def test_a_pair_taking_processor_is_not_reported_unusable():
    """A pair-taking processor's first refusal of a bare waveform is not proof it is unusable (Phi-4)."""
    from unsloth_zoo.mlx.utils import (
        _AUDIO_PROBE_RATE, _AUDIO_PROBE_TONES, _audio_payload_as_pairs,
        _audio_probe_tone, audio_input_capability,
    )

    class _PairsOnly(_ProbeProcessor):
        def __init__(self):
            super().__init__()
            self.seen = []

        def __call__(self, text, audio=None, **kwargs):
            for entry in audio or ():
                samples, rate = entry  # a bare waveform raises here
                self.seen.append((len(samples), rate))
            return super().__call__(text, audio=audio, **kwargs)

    processor = _PairsOnly()
    verdict = audio_input_capability(_AudioModel(), processor)
    assert verdict.capable is True and verdict.processor_ok is True
    # The whole waveform arrives, with the rate it was built at alongside it.
    whole = len(_audio_probe_tone(_AUDIO_PROBE_RATE, _AUDIO_PROBE_TONES[0]))
    assert processor.seen and set(processor.seen) == {(whole, _AUDIO_PROBE_RATE)}

    # A clip with no rate of its own, as a dataset column yields, takes the extractor's rate; Phi-4 keeps that on a separate audio extractor, not the processor.
    rated = type("_Rated", (_ProbeProcessor,), {
        "audio_processor": type("_Extractor", (), {"sampling_rate": 22050})(),
    })()
    bare = np.zeros(4, dtype=np.float32)
    assert _audio_payload_as_pairs([bare], rated)[0][1] == 22050


def test_a_checkpoint_that_drops_its_audio_is_not_capable():
    """Audio dropped from preprocessor config raises nothing; only a content differential catches it."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _Drops(_ProbeProcessor):
        def __call__(self, text, audio=None, **kwargs):
            self.calls += 1
            return {"input_ids": np.zeros((1, 8), np.int32)}

    verdict = audio_input_capability(_AudioModel(), _Drops())
    assert verdict.capable is False and verdict.processor_ok is False
    assert "no audio-dependent output" in verdict.reason
    # The model half is not what refused it; the audio modules are present.
    assert verdict.model_ok is True


def test_output_that_follows_only_the_clip_length_is_not_capable():
    """Both probe tones have equal duration, so a length-only processor matches one that ignores audio."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _LengthOnly(_ProbeProcessor):
        def __call__(self, text, audio=None, **kwargs):
            self.calls += 1
            return {"input_ids": np.zeros((1, len(self._samples(audio))), np.int32)}

    assert audio_input_capability(_AudioModel(), _LengthOnly()).capable is False


def test_a_processor_that_cannot_repeat_itself_is_not_capable():
    """Repeated calls on one tone must agree; alternating outputs would read as an audio difference."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _Alternates(_ProbeProcessor):
        def __call__(self, text, audio=None, **kwargs):
            self.calls += 1
            # A period that also makes the two tones' outputs differ, so only the same-tone agreement check can refuse this.
            return {"input_ids": np.full((1, 8), self.calls % 3, np.int32)}

    assert audio_input_capability(_AudioModel(), _Alternates()).capable is False


def test_keying_on_the_buffer_instead_of_its_samples_is_not_capable():
    """Fresh buffer per call exposes identity-keyed processors; one buffer per tone would hide them."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _KeysOnIdentity(_ProbeProcessor):
        def __init__(self):
            super().__init__()
            self.seen = {}

        def __call__(self, text, audio=None, **kwargs):
            self.calls += 1
            clip = audio[0][0] if isinstance(audio[0], (list, tuple)) else audio[0]
            index = self.seen.setdefault(id(clip), len(self.seen))
            return {"input_ids": np.full((1, 8), index, np.int32)}

    assert audio_input_capability(_AudioModel(), _KeysOnIdentity()).capable is False


def test_a_processor_that_warms_up_on_its_first_call_is_still_capable():
    """Discarded first call absorbs one-time state; processors differing only on call one stay capable."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _Warms(_ProbeProcessor):
        def __call__(self, text, audio=None, **kwargs):
            if self.calls == 0:
                self.calls += 1
                return {"input_ids": np.full((1, 8), 99, np.int32)}
            return super().__call__(text, audio, **kwargs)

    assert audio_input_capability(_AudioModel(), _Warms()).capable is True


def test_a_caller_supplied_text_answers_for_a_processor_that_needs_a_marker():
    """Marker candidates come from the caller; a lone string is one candidate, not a char sequence."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    processor = _ProbeProcessor(needs_text="<|audio|> transcribe")
    assert audio_input_capability(_AudioModel(), processor).capable is False
    verdict = audio_input_capability(
        _AudioModel(), _ProbeProcessor(needs_text="<|audio|> transcribe"),
        texts="<|audio|> transcribe",
    )
    assert verdict.capable is True


def test_a_processor_that_raises_answers_not_capable_without_escaping():
    """Totality: this runs at model-load time and may never fail a load."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _Raises(_ProbeProcessor):
        def __call__(self, text, audio=None, **kwargs):
            raise RuntimeError("no audio machinery here")

    verdict = audio_input_capability(_AudioModel(), _Raises())
    assert verdict.capable is False and "raised" in verdict.reason

    # A model that raises escapes the probe's own guards, so only the outer guard keeps this total.
    class _BrokenModel:
        def named_modules(self):
            raise RuntimeError("this model cannot be walked")

    broken = audio_input_capability(_BrokenModel(), _ProbeProcessor())
    assert broken.capable is False and "could not run" in broken.reason


def test_audio_modules_are_found_wherever_the_family_nests_them():
    """Audio modules are matched by name, not a fixed attribute list that would miss nested layouts."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    for names in (("audio_tower", "embed_audio"),
                  ("audio_tower", "audio_projection_layer"),
                  ("embed_tokens_extend.audio_embed.audio_encoder",),
                  ("sound_encoder", "sound_projection")):
        verdict = audio_input_capability(_AudioModel(names), _ProbeProcessor())
        assert verdict.model_ok is True and verdict.capable is True, names
    absent = audio_input_capability(
        _AudioModel(("language_model", "vision_tower")), _ProbeProcessor())
    assert absent.model_ok is False and absent.capable is False


def test_without_a_model_the_check_can_refute_but_never_affirm():
    """A processor-only call still answers for an unloadable export, and says
    plainly that it did not look at a model."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    verdict = audio_input_capability(None, _ProbeProcessor())
    assert verdict.capable is False
    assert verdict.processor_ok is True and verdict.model_ok is None


def test_mlx_array_outputs_are_fingerprinted_by_their_own_values():
    """Real processors return MLX arrays; exact integer outputs must not pass through a lossy cast."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _MXOut(_ProbeProcessor):
        def __call__(self, text, audio=None, **kwargs):
            self.calls += 1
            # Two values a float32 round-trip cannot tell apart.
            value = 16777216 + int(abs(self._samples(audio)[1]) > 0.05)
            return {"input_ids": mx.array([[value]], dtype=mx.int32)}

    assert audio_input_capability(_AudioModel(), _MXOut()).capable is True


def test_a_later_candidate_text_still_answers():
    """A marker found only in a later candidate still counts; the contract takes a sequence."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    processor = _ProbeProcessor(needs_text="second <|audio|>")
    verdict = audio_input_capability(
        _AudioModel(), processor, texts=["first", "second <|audio|>"],
    )
    assert verdict.capable is True


def test_a_processor_taking_only_audios_is_called_with_that_keyword():
    """Families disagree on the keyword; a wrong choice refuses capable checkpoints for non-audio reasons."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _AudiosOnly(_ProbeProcessor):
        def __call__(self, text, audios=None, **kwargs):
            self.calls += 1
            return {"input_ids": np.zeros((1, 8), np.int32),
                    "audio_features": self._samples(audios)[:16].copy()}

    assert audio_input_capability(_AudioModel(), _AudiosOnly()).capable is True


def test_even_a_base_exception_cannot_escape_the_capability_check():
    """Runs at model load, so no exception may escape, even interrupt-shaped BaseException subclasses."""
    from unsloth_zoo.mlx.utils import audio_input_capability

    class _Interrupts:
        def named_modules(self):
            raise KeyboardInterrupt("interrupted mid-walk")

    verdict = audio_input_capability(_Interrupts(), _ProbeProcessor())
    assert verdict.capable is False and "could not run" in verdict.reason


def test_the_repeated_audio_placeholder_is_never_a_target(monkeypatch):
    """Undeclared Phi-4 <|endoftext11|> audio placeholder was supervised; resolve it as run counting does."""
    from unsloth_zoo.mlx.utils import (
        _get_vlm_audio_soft_token_ids, _get_vlm_ignore_token_ids,
    )

    class _UndeclaredPlaceholder(_FakeProcessor):
        # Phi-4's shape: the placeholder is in the vocabulary and nowhere else, with no audio_token attribute or config index, only the spelling.
        tokenizer = type("_Tok", (_FakeTokenizer,), {
            "_vocab": dict(_FakeTokenizer._vocab, **{"<|endoftext11|>": 200011}),
        })()

    processor = _UndeclaredPlaceholder()
    assert not hasattr(processor.tokenizer, "audio_token")
    soft = _get_vlm_audio_soft_token_ids(processor)
    assert soft, "this fixture must have a resolvable placeholder"
    ignored = _get_vlm_ignore_token_ids(processor=processor) or []
    for token_id in soft:
        assert token_id in ignored, token_id


class _TruncationDivertingAudioProcessor:
    """Mimics _merge_kwargs fanning flat max_length into the audio extractor; an empty audio_kwargs stops it, but the
    text side must keep reading its flat keywords or padding and add_special_tokens go"""

    tokenizer = _FakeTokenizer()
    image_processor = object()
    feature_extractor = object()
    chat_template = "{{ messages }}"

    def __init__(self):
        self.text_saw = {}

    def __call__(self, text, audio=None, **kwargs):
        # The `_merge_kwargs` rule, both ways round.
        audio_reads_flat = "audio_kwargs" not in kwargs
        text_reads_flat = "text_kwargs" not in kwargs
        self.text_saw = {
            "max_length": kwargs.get("max_length") if text_reads_flat else None,
            "padding": kwargs.get("padding") if text_reads_flat else None,
        }
        cap = kwargs.get("max_length")

        rows = [[101, 10, 11, 0] for _ in text]
        out = {
            "input_ids": np.array(rows, dtype=np.int32),
            "attention_mask": np.array(
                [[1, 1, 1, 0] for _ in text], dtype=np.int32),
        }
        clips = len(audio) if audio is not None else 0
        if clips:
            # The waveform is cut to the cap when the audio side reads it.
            frames = 0 if (audio_reads_flat and cap is not None) else 97
            out["input_features"] = np.zeros((clips, frames, 128), np.float32)
            out["input_features_mask"] = np.ones((clips, frames), np.int32)
        return out


def test_a_text_cap_does_not_reach_the_audio_extractor():
    """max_length is a token budget; if it reaches audio, clips lose their audio but keep placeholders."""
    from unsloth_zoo.mlx import utils as mlx_utils

    processor = _TruncationDivertingAudioProcessor()
    inputs = mlx_utils._processor_vlm_inputs(
        processor, ["<|audio|>"], [[]], 512,
        all_audio=[[np.zeros(16000, np.float32)]],
    )

    assert inputs["input_features"].shape[1] > 0, (
        "the clip was truncated to the token budget and framed to nothing"
    )


def test_shielding_the_audio_side_leaves_the_text_side_flat():
    """Shield audio_kwargs only: text_kwargs would drop padding and add_special_tokens, doubling the BOS."""
    from unsloth_zoo.mlx import utils as mlx_utils

    processor = _TruncationDivertingAudioProcessor()
    mlx_utils._processor_vlm_inputs(
        processor, ["<|audio|>"], [[]], 512,
        all_audio=[[np.zeros(16000, np.float32)]],
    )
    assert processor.text_saw == {"max_length": 512, "padding": True}


def test_processor_forwarding_kwargs_to_its_tokenizer_drops_audio_shield():
    """Drop Gemma 4's modality shield before its tokenizer sees it."""
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs
    class _Gemma4Style(_FakeProcessor):
        feature_extractor = type("_Extractor", (), {"sampling_rate": 16000})()
        def __init__(self):
            self.calls = []
        def __call__(self, text, audio=None, **kwargs):
            self.calls.append(dict(kwargs))
            if "audio_kwargs" in kwargs:
                raise TypeError(
                    "PreTrainedTokenizerFast._batch_encode_plus() got an "
                    "unexpected keyword argument 'audio_kwargs'"
                )
            return {
                "input_ids": np.ones((len(text), 4), np.int32),
                "attention_mask": np.ones((len(text), 4), np.int32),
                "input_features": np.ones((len(audio), 8, 4), np.float32),
            }
    processor = _Gemma4Style()
    result = _processor_vlm_inputs(
        processor, ["prompt"], [[]], 128, all_audio=[[_CLIP]],
    )
    assert result["input_features"].shape[0] == 1
    assert len(processor.calls) == 2
    assert processor.calls[1]["max_length"] == 128
    assert "audio_kwargs" not in processor.calls[1]


def test_a_text_only_batch_is_collated_exactly_as_before():
    """The shield applies only to batches with audio; text-only batches are collated exactly as before."""
    from unsloth_zoo.mlx import utils as mlx_utils

    processor = _TruncationDivertingAudioProcessor()
    mlx_utils._processor_vlm_inputs(processor, ["hello"], [[]], 512)
    assert processor.text_saw == {"max_length": 512, "padding": True}


def test_qwen3_omni_counts_video_url_as_video():
    """video_url must count as video; grouping only, since the native template renders no placeholder."""
    from unsloth_zoo.mlx.loader import (
        _qwen3_omni_media_counts,
        _normalize_qwen3_omni_counted_message,
        _structured_multimodal_counts,
    )

    item = {"type": "video_url", "video_url": "v.mp4"}
    assert _qwen3_omni_media_counts([item]) == (0, 0, 1)
    # Agrees with the structured counter, which already accepted the alias.
    assert _structured_multimodal_counts(item) == (0, 0, 1)

    message = {"role": "user", "content": [item, {"type": "text", "text": "describe"}]}
    ordered = _normalize_qwen3_omni_counted_message(message, 0, 1, {})
    assert [part.get("type") for part in ordered["content"]] == ["video_url", "audio", "text"]


def test_qwen3_omni_normalizes_media_turns_after_the_first():
    """Later turns must be normalized too, or a text-then-audio turn drops audio's Thinker conditioning."""
    from mlx_vlm import prompt_utils
    from unsloth_zoo.mlx.loader import _prepare_vlm_template_messages

    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
        {"role": "user", "content": [
            {"type": "text", "text": "transcribe"},
            {"type": "audio", "audio": "a.wav"},
        ]},
    ]
    _, template, _ = _prepare_vlm_template_messages(
        prompt_utils, "qwen3_omni_moe", messages, num_images = 0, num_audios = 1, kwargs = {},
    )

    assert [part.get("type") for part in template[2]["content"]] == ["audio", "text"]
    # The assistant turn is left alone and the caller's list is not mutated.
    assert [part.get("type") for part in template[1]["content"]] == ["text"]
    assert [part.get("type") for part in messages[2]["content"]] == ["text", "audio"]


def test_dots_ocr_system_and_assistant_parts_render_as_mlx_vlm_formats_them():
    from mlx_vlm import prompt_utils
    from unsloth_zoo.mlx.loader import _prepare_vlm_template_messages

    if not hasattr(prompt_utils, "_dots_ocr_role_text"):
        pytest.skip("mlx-vlm < 0.8.5 passes these parts through")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "Be brief. "}]},
        {"role": "user", "content": [{"type": "image", "image": "i.png"}, {"type": "text", "text": "read"}]},
        {"role": "assistant", "content": [{"type": "text", "text": " done"}]},
        {"role": "user", "content": "again"},
    ]
    _, template, structured = _prepare_vlm_template_messages(
        prompt_utils, "dots_ocr", messages, num_images = 1, num_audios = 0, kwargs = {},
    )
    assert structured
    assert (template[0]["content"], template[2]["content"]) == ("Be brief. ", " done")
    assert template[1]["content"] == messages[1]["content"]
    counted = [messages[0], {"role": "user", "content": "read"}, {"role": "assistant", "content": [{"type": "text", "text": "  done\n"}]}]
    _, template, anchored = _prepare_vlm_template_messages(
        prompt_utils, "dots_ocr", counted, num_images = 1, num_audios = 0, kwargs = {},
    )
    assert anchored
    assert (template[0]["content"], template[2]["content"]) == ("Be brief. ", "  done\n")


def test_qwen3_omni_deficit_still_lands_only_on_the_anchor():
    """Normalizing every turn must not scatter the conversation-wide deficit."""
    from mlx_vlm import prompt_utils
    from unsloth_zoo.mlx.loader import _prepare_vlm_template_messages

    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "one"},
            {"type": "image", "image": "i.png"},
        ]},
        {"role": "user", "content": [
            {"type": "text", "text": "two"},
            {"type": "audio", "audio": "a.wav"},
        ]},
    ]
    _, template, _ = _prepare_vlm_template_messages(
        prompt_utils, "qwen3_omni_moe", messages, num_images = 1, num_audios = 2, kwargs = {},
    )

    assert [part.get("type") for part in template[0]["content"]] == ["image", "audio", "text"]
    assert [part.get("type") for part in template[1]["content"]] == ["audio", "text"]


def test_key_only_audio_parts_are_extracted_like_the_template_renders_them():
    """Key-only audio parts get a placeholder from Qwen's template, so extraction must read them too."""
    import numpy as np
    from unsloth_zoo.mlx.loader import _qwen3_omni_media_counts
    from unsloth_zoo.mlx.utils import _vlm_audio_part_state

    clip = np.zeros(16000, dtype = np.float32)
    for part in (
        {"type": "audio", "audio": clip},
        {"type": "input_audio", "audio": clip},
        {"audio": clip},                          # key-only, the regression
    ):
        messages = [{"role": "user", "content": [part, {"type": "text", "text": "t"}]}]
        bare, payloads = _vlm_audio_part_state(messages)
        # Whatever the counter counts, the extractor must supply.
        assert _qwen3_omni_media_counts([part])[1] == len(payloads) == 1
        assert bare is False


def test_a_bare_audio_placeholder_still_reports_itself_as_bare():
    """A typed part with no payload still signals a bare placeholder; non-audio parts are ignored."""
    from unsloth_zoo.mlx.utils import _vlm_audio_part_state

    bare, payloads = _vlm_audio_part_state(
        [{"role": "user", "content": [{"type": "audio"}]}]
    )
    assert bare is True and payloads == []

    bare, payloads = _vlm_audio_part_state(
        [{"role": "user", "content": [
            {"type": "text", "text": "hello"},
            {"type": "image", "image": "i.png"},
        ]}]
    )
    assert bare is False and payloads == []


def test_qwen3_omni_normalizes_embedded_media_without_scalar_counts():
    """Embedded media leaves num_images/num_audios at zero, so normalization must not depend on counts."""
    from mlx_vlm import prompt_utils
    from unsloth_zoo.mlx.loader import _prepare_vlm_template_messages

    messages = [{"role": "user", "content": [
        {"type": "text", "text": "transcribe"},
        {"type": "audio", "audio": "a.wav"},
    ]}]
    _, template, _ = _prepare_vlm_template_messages(
        prompt_utils, "qwen3_omni_moe", messages, num_images = 0, num_audios = 0, kwargs = {},
    )

    assert [part.get("type") for part in template[0]["content"]] == ["audio", "text"]
    # Counts still drive the deficit, they just no longer gate the reordering.
    assert [part.get("type") for part in messages[0]["content"]] == ["text", "audio"]


def test_qwen3_omni_leaves_assistant_turns_alone_without_counts():
    """Reordering must skip non-user roles, or assistant history gets rewritten."""
    from mlx_vlm import prompt_utils
    from unsloth_zoo.mlx.loader import _prepare_vlm_template_messages

    messages = [
        {"role": "assistant", "content": [
            {"type": "text", "text": "prior"},
            {"type": "audio", "audio": "a.wav"},
        ]},
        {"role": "user", "content": [
            {"type": "audio", "audio": "b.wav"},
            {"type": "text", "text": "next"},
        ]},
    ]
    _, template, _ = _prepare_vlm_template_messages(
        prompt_utils, "qwen3_omni_moe", messages, num_images = 0, num_audios = 0, kwargs = {},
    )

    assert [part.get("type") for part in template[0]["content"]] == ["text", "audio"]
    assert [part.get("type") for part in template[1]["content"]] == ["audio", "text"]


@pytest.mark.parametrize("drops_padding", [False, True])
def test_vlm_component_kwargs_preserve_expansion_and_modality_options(drops_padding):
    from unsloth_zoo.mlx.utils import _call_vlm_processor
    class Tokenizer:
        def __call__(self, text, padding):
            return {"input_ids": [[len(t)] for t in text], "padding": padding}

    class Images:
        def __call__(self, images, size):
            return {"pixel_values": [i * size for i in images]}

    class Processor:
        tokenizer, image_processor = Tokenizer(), Images()
        def __call__(self, text, images, **kwargs):
            if drops_padding:
                kwargs.pop("padding")
            return {**self.image_processor(images, **kwargs),
                    **self.tokenizer([t.replace("#", "##") for t in text], **kwargs)}

    output = _call_vlm_processor(Processor(), (), dict(text=["a#", "bb#"], images=[2, 3], size=4, padding=True))
    assert output == {"input_ids": [[3], [4]], "pixel_values": [8, 12], "padding": True}
@pytest.mark.parametrize("existing_pad", [None, "[UNK]"])
def test_image_free_vlm_calls_use_the_padded_tokenizer(existing_pad):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1, "a": 2, "b": 3}))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[EOS]",
                                       unk_token="[UNK]", pad_token=existing_pad, model_input_names=["input_ids", "attention_mask"])
    processor = mock.Mock(spec=["tokenizer", "image_processor"], tokenizer=tokenizer, image_processor=object())
    processor.side_effect = AssertionError("image processor must not receive text-only calls")
    inputs = _processor_vlm_inputs(processor, ["a b", "b"], [[], []], 8)
    assert inputs["input_ids"].tolist() == [[2, 3], [3, 1 if existing_pad is None else 0]]
    assert inputs["attention_mask"].tolist() == [[1, 1], [1, 0]]
    processor.assert_not_called()
    assert tokenizer.pad_token == (existing_pad or "[EOS]")


@pytest.mark.parametrize("key", ["image_sizes", "images_spatial_crop"])
def test_nested_size_metadata_preserves_image_and_slice_axes(key):
    from unsloth_zoo.mlx.utils import _normalize_size_tuples, _prepare_vlm_batch_for_compile
    assert _normalize_size_tuples([[[2, 3], [4, 5]], [[6, 7]]]) == (((2, 3), (4, 5)), ((6, 7),))
    raw = mx.array([[[2, 3], [4, 5]], [[6, 7], [8, 9]]])
    batch = _prepare_vlm_batch_for_compile({key: raw}, {}, phase="content")
    assert batch[key] is raw and batch[key].shape == (2, 2, 2)
    assert batch["_unsloth_static_vlm_metadata"][key] == (((2, 3), (4, 5)), ((6, 7), (8, 9)))


@pytest.mark.parametrize("image_type", ["image", "image_url", "input_image"])
@pytest.mark.parametrize("stringify", [False, True])
def test_vlm_rendering_keeps_image_order_without_stringifying_parts(tmp_path, monkeypatch, image_type, stringify):
    from types import SimpleNamespace
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.utils import _render_vlm_messages
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"x": 0})))
    expression = "m['content']" if stringify else "'' + m['content']"
    tokenizer.chat_template = "{% for m in messages %}{{ " + expression + " }}{% endfor %}"
    processor = SimpleNamespace(tokenizer=tokenizer, image_token="<|picture|>")
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "before"}, {"type": image_type},
        {"type": "text", "text": "after"}]}]
    assert _render_vlm_messages(processor, messages) == "before<|picture|>after"


@pytest.mark.parametrize("layout", ["nested", "decoder", "view"])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("use_dora", [False, True])
def test_decoder_containers_support_lora(layout, count, use_dora):
    from types import SimpleNamespace as NS
    import mlx.nn as nn
    from unsloth_zoo.mlx.loader import linear_to_lora_layers
    from unsloth_zoo.mlx.utils import _get_transformer_layers
    stack = nn.Module()
    stack.layers = [nn.Module(), nn.Module()]
    for layer in stack.layers:
        layer.proj = nn.Linear(4, 4)
    root = {"nested": NS(model=NS(layers=stack)), "decoder": NS(layers=range(2), model=NS(decoder=stack)),
            "view": NS(model=stack)}[layout]
    assert _get_transformer_layers(root) is stack.layers
    assert linear_to_lora_layers(root, count, dict(keys=["proj"], rank=2, scale=2, dropout=0, use_dora=use_dora)) == count
    assert [hasattr(layer.proj, "lora_a") for layer in stack.layers] == [count == 2, True]


def test_crop_arrays_reach_the_image_tower_without_boolean_conversion(monkeypatch):
    from collections import defaultdict
    from types import SimpleNamespace as NS
    from unsloth_zoo.mlx import compile as patches
    modules = defaultdict(lambda: NS(**{name: type(name, (), {}) for name in (
        "Model", "MlpProjector", "VisionEmbeddings", "VisionModel", "InputEmbeddingsFeatures")}))
    monkeypatch.setattr(patches, "importlib", NS(import_module=lambda name: modules[name]))
    monkeypatch.setattr(patches, "_PATCHED_ARCHES", set())
    monkeypatch.setattr(patches, "_patch_method", setattr)
    patches._install_deepseek_ocr_compile_patches()
    model = NS(language_model=NS(model=NS(embed_tokens=lambda ids: mx.zeros((1, 2, 4)))),
               sam_model=mock.Mock(side_effect=RuntimeError("image tower reached")))
    with pytest.raises(RuntimeError, match="image tower reached"):
        modules["mlx_vlm.models.deepseekocr.deepseekocr"].Model.get_input_embeddings(
            model, mx.array([[1, 2]]), (mx.zeros((0, 3, 1, 1)), mx.zeros((2, 3, 1, 1))),
            images_spatial_crop=mx.array([[1, 1], [2, 1]]))


class _PairTokenizer:
    """Tokenizer with real `text_pair` semantics: 1 marks the second segment."""
    eos_token = "<eos>"
    pad_token_id = None
    pad_token = None
    model_input_names = ["input_ids", "attention_mask"]

    def __call__(self, text=None, text_pair=None, return_token_type_ids=None, **kwargs):
        self.seen = dict(kwargs, text=text, text_pair=text_pair)
        pairs = text_pair if text_pair is not None else [None] * len(text)
        rows = [([1] * len(a), [2] * len(b or "")) for a, b in zip(text, pairs)]
        width = max(len(a) + len(b) for a, b in rows)
        pad = lambda values: np.array([v + [0] * (width - len(v)) for v in values])
        out = {"input_ids": pad([a + b for a, b in rows]),
               "attention_mask": pad([[1] * (len(a) + len(b)) for a, b in rows])}
        if return_token_type_ids:
            out["token_type_ids"] = pad([[0] * len(a) + [1] * len(b) for a, b in rows])
        return out


def _suffix_pair_batch(suffixes=("answer",)):
    from types import SimpleNamespace
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs
    processor = SimpleNamespace(tokenizer=_PairTokenizer(), image_processor=None)
    return _processor_vlm_inputs(
        processor, ["prompt"] * len(suffixes), [[] for _ in suffixes], 64,
        suffixes=list(suffixes),
    )


def test_suffix_pair_markers_never_reach_the_text_stack():
    """Pair-encoded token_type_ids (1 = suffix) must not reach the text stack: Gemma3 reads 1 as image and makes marked
    spans bidirectional, so the answer sees its own future tokens; model-level kwargs keep them for PaliGemma"""
    from unsloth_zoo.mlx.utils import _drop_pair_token_type_ids

    batch = _suffix_pair_batch()
    assert batch["_unsloth_suffix_only_loss"] is True
    forwarded = {"token_type_ids": batch["token_type_ids"], "position_ids": None}
    assert "token_type_ids" not in _drop_pair_token_type_ids(batch, forwarded)
    assert "position_ids" in _drop_pair_token_type_ids(batch, forwarded)

    # Real image markers, from a processor rather than a pair, still go through.
    image_batch = {k: v for k, v in batch.items() if k != "_unsloth_suffix_only_loss"}
    assert "token_type_ids" in _drop_pair_token_type_ids(image_batch, forwarded)


def test_gemma_image_mask_is_bidirectional_over_a_marked_span():
    """Pins why the test above matters, independently of the collator."""
    from unsloth_zoo.mlx.utils import _build_gemma_image_attention_mask

    token_type_ids = mx.array([[0, 0, 0, 1, 1, 1, 1]], dtype=mx.int32)
    built = _build_gemma_image_attention_mask(
        token_type_ids, attention_mask=mx.ones((1, 7), dtype=mx.int32))
    visible = np.asarray(built).reshape(7, 7)
    assert visible[3, 6] and not visible[1, 2]


@pytest.mark.parametrize("template,expected", [
    # Qwen3 / QwQ / DeepSeek-R1 strip <think> from history.
    ("{% for m in messages %}{{ m['content'].split('</think>')[-1] }}{% endfor %}",
     "answer"),
    # Templates that transform the case of what they render.
    ("{% for m in messages %}{{ m['content']|upper }}{% endfor %}",
     "<THINK>R</THINK>ANSWER"),
])
def test_a_template_that_transforms_content_still_renders(template, expected):
    """Content-preservation checks pick between candidates and never fail a render the template accepted."""
    from unsloth_zoo.mlx.utils import _render_vlm_messages

    class _Processor:
        image_token = None
        boi_token = None
        chat_template = template

        def apply_chat_template(self, messages, tokenize=False,
                                add_generation_prompt=False):
            import jinja2
            return jinja2.Template(template).render(messages=messages)

    messages = [{"role": "user", "content": "<think>r</think>answer"}]
    assert _render_vlm_messages(_Processor(), messages) == expected


def test_a_template_that_renders_nothing_is_still_an_error():
    from unsloth_zoo.mlx.utils import _render_vlm_messages

    class _Empty:
        image_token = None
        boi_token = None
        chat_template = "x"

        def apply_chat_template(self, messages, **kwargs):
            return "   "

    with pytest.raises(RuntimeError):
        _render_vlm_messages(_Empty(), [{"role": "user", "content": "hi"}])


def test_rendering_does_not_copy_the_row_media():
    """Rendering runs per training sample, so deep-copying the message list would clone every image."""
    from unsloth_zoo.mlx.utils import _render_vlm_messages

    copied = []

    class _CountingImage:
        def __deepcopy__(self, memo):
            copied.append(self)
            return self

    class _Processor:
        image_token = "<image>"
        boi_token = None
        chat_template = "x"

        def apply_chat_template(self, messages, **kwargs):
            return "<image>Q"

    messages = [{"role": "user",
                 "content": [{"type": "image", "image": _CountingImage()},
                             {"type": "text", "text": "Q"}]}]
    assert _render_vlm_messages(_Processor(), messages) == "<image>Q"
    assert copied == []


@pytest.mark.parametrize("stem, expected", [
    ("<|audio_", "<user><|audio_1|>A<|audio_2|>B<assistant>ok"
                 "<user>D<|audio_3|>\n<|audio_4|>C"),
    (None, "<user>AB<assistant>ok<user>DC"),
])
def test_string_only_templates_number_the_audio_parts_a_processor_declares(
        monkeypatch, stem, expected):
    """String-only templates see audio parts only as the <|audio_N|> tokens the processor declares."""
    import sys
    from unsloth_zoo.mlx.utils import _render_vlm_messages

    monkeypatch.setattr(sys.modules[__name__], "AUDIO_PLACEHOLDER_PATTERN", stem,
                        raising=False)

    class _Processor:
        image_token = None
        boi_token = None
        chat_template = ("{% for m in messages %}"
                         "{{ '<' + m['role'] + '>' + m['content'] }}{% endfor %}")

        def apply_chat_template(self, messages, **kwargs):
            import jinja2
            return jinja2.Template(self.chat_template).render(messages=messages)

    clip = {"array": np.zeros(8, dtype=np.float32), "sampling_rate": 16000}
    messages = [
        {"role": "user", "content": [
            {"type": "audio", "audio": clip}, {"type": "text", "text": "A"},
            {"type": "audio", "audio": clip}, {"type": "text", "text": "B"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        # Back to back, the two expanded runs would read as one clip.
        {"role": "user", "content": [
            {"type": "text", "text": "D"}, {"type": "audio"}, {"type": "text", "text": ""},
            {"type": "audio"}, {"type": "text", "text": "C"}]},
    ]
    assert _render_vlm_messages(_Processor(), messages) == expected


def test_compile_preparation_adds_no_metadata_key_without_metadata():
    """Every VLM batch goes through compile prep, so no metadata key may enter text-only batches."""
    from unsloth_zoo.mlx.utils import _prepare_vlm_batch_for_compile

    text_only = _prepare_vlm_batch_for_compile(
        {"input_ids": mx.array([[1, 2, 3]]), "attention_mask": mx.array([[1, 1, 1]])},
        {"model_type": "some_new_arch"}, phase="content")
    assert "_unsloth_static_vlm_metadata" not in text_only

    with_grid = _prepare_vlm_batch_for_compile(
        {"input_ids": mx.array([[1, 2, 3]]), "image_grid_thw": mx.array([[1, 16, 12]])},
        {"model_type": "some_new_arch"}, phase="content")
    assert with_grid["_unsloth_static_vlm_metadata"] == {"image_grid_thw": ((1, 16, 12),)}


@pytest.mark.parametrize("model_type,wants_array", [
    ("glm4v", True), ("glm_ocr", True), ("muse_glimmer", True), ("glm5_next", True),
    ("qwen2_vl", False), ("qwen2_5_vl", False), ("qwen3_vl", False), ("paddleocr_vl", False),
])
def test_grid_form_follows_the_family_when_the_processor_emits_a_list(model_type, wants_array):
    """Towers need an array for .tolist(); Qwen/Paddle compile needs a tuple, since an array traces."""
    from unsloth_zoo.mlx.utils import _prepare_vlm_batch_for_compile

    out = _prepare_vlm_batch_for_compile(
        {"input_ids": mx.array([[1, 2, 3]]), "image_grid_thw": [[1, 16, 16]]},
        {"model_type": model_type, "vision_config": {"hidden_size": 8}},
        phase="content")
    if wants_array:
        assert isinstance(out["image_grid_thw"], mx.array), model_type
        assert out["image_grid_thw"].tolist() == [[1, 16, 16]], model_type
    else:
        assert out["image_grid_thw"] == ((1, 16, 16),), model_type


def test_a_processor_emitted_grid_array_is_never_downgraded():
    """A grid array the processor built stays an array, even for families whose default form is a tuple."""
    from unsloth_zoo.mlx.utils import _prepare_vlm_batch_for_compile

    out = _prepare_vlm_batch_for_compile(
        {"input_ids": mx.array([[1, 2, 3]]), "image_grid_thw": mx.array([[1, 16, 16]])},
        {"model_type": "qwen2_vl", "vision_config": {"hidden_size": 8}},
        phase="content")
    assert isinstance(out["image_grid_thw"], mx.array)
    assert out["_unsloth_static_vlm_metadata"]["image_grid_thw"] == ((1, 16, 16),)


@pytest.mark.parametrize("model_type,declared,undeclared", [
    ("pixtral", "image_sizes", "image_grid_thw"),
    ("mistral3", "image_sizes", "image_grid_thw"),
    ("mage_vl", "image_grid_thw", "image_sizes"),
    ("mage_vl", "video_grid_thw", "image_sizes"),
    ("dots_ocr", "image_grid_thw", "video_grid_thw"),
    ("muse_glimmer", "video_grid_thw", "image_sizes"),
    ("minimax_m3_vl", "image_grid_thw", "image_sizes"),
    ("kimi_k3", "grid_thws", "image_grid_thw"),
    ("kimi_k3", "image_grid_hws", "image_grid_thw"),
    ("kimi_k3", "video_grid_hws", "image_grid_thw"),
    ("ernie4_5_moe_vl", "image_grid_thw", "image_sizes"),
    ("glm5_next", "image_grid_thw", "image_sizes"),
])
def test_a_family_without_a_patched_embedder_still_gets_its_static_metadata(
    model_type, declared, undeclared,
):
    """Towers with no patched embedder still get static metadata, read on the host where an array is a tracer under
    mx.compile; keys the family does not read stay as the processor emitted them"""
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _apply_static_vlm_metadata

    model = SimpleNamespace(
        config=SimpleNamespace(model_type=model_type),
        _unsloth_compile_decision=SimpleNamespace(enabled=True))
    batch = {"_unsloth_static_vlm_metadata": {
        declared: ((1, 16, 16),), undeclared: ((2, 8, 8),)}}
    kwargs = {declared: mx.array([[1, 16, 16]]), undeclared: mx.array([[2, 8, 8]])}

    _apply_static_vlm_metadata(model, batch, kwargs)

    assert kwargs[declared] == ((1, 16, 16),)
    assert isinstance(kwargs[undeclared], mx.array)


@pytest.mark.parametrize("ids,rows,expected_rows", [
    ([[10, 20, 10]], 2, [0, None, 1]),
    ([[20, 5, 20]], 2, [0, None, 1]),
    # One image placeholder, so one feature row: the video token stays text.
    ([[10, 20, 20]], 1, [0, None, None]),
    # Image token away from position zero: reading presence off the first token alone would pick the video placeholders here.
    ([[20, 10, 10]], 2, [None, 0, 1]),
])
def test_the_exclusive_merge_fills_video_placeholders_only_without_images(
    ids, rows, expected_rows,
):
    """Upstream dots_ocr and glm_ocr fill video placeholders only in sequences with no image placeholder."""
    from unsloth_zoo.mlx.compile import _merge_exclusive_special_token_features

    inputs_embeds = mx.zeros((1, 3, 2))
    features = mx.array([[1.0, 1.0], [2.0, 2.0]])[:rows]

    merged = _merge_exclusive_special_token_features(
        10, 20, features, inputs_embeds, mx.array(ids))

    for position, row in enumerate(expected_rows):
        got = merged[0, position].tolist()
        assert got == ([0.0, 0.0] if row is None else features[row].tolist()), position


def test_the_exclusive_merge_carries_the_dots_ocr_count_contract():
    """Upstream prefix-slices per row, so extra feature rows are ignored; only a shortfall is refused."""
    from unsloth_zoo.mlx.compile import _merge_exclusive_special_token_features

    inputs_embeds = mx.zeros((1, 3, 2))
    features = mx.array([[1.0, 1.0], [2.0, 2.0]])

    surplus = _merge_exclusive_special_token_features(
        10, 20, features, inputs_embeds, mx.array([[10, 0, 0]]))
    assert surplus[0, 0].tolist() == [1.0, 1.0]

    untouched = _merge_exclusive_special_token_features(
        10, 20, features, inputs_embeds, mx.array([[0, 0, 0]]))
    assert untouched[0, 0].tolist() == [0.0, 0.0]

    with pytest.raises(ValueError, match="tokens=3, features=2"):
        _merge_exclusive_special_token_features(
            10, 20, features, inputs_embeds, mx.array([[10, 10, 10]]))


@pytest.mark.parametrize("key", ["grid_thws", "image_grid_hws", "video_grid_hws"])
@pytest.mark.parametrize("row", [[1, 16, 16], [16, 16]])
def test_the_kimi_grid_key_names_are_measured_too(key, row):
    """Kimi's grid key differs and stills drop the frame axis, so measure at the row's own width."""
    from unsloth_zoo.mlx.utils import _prepare_vlm_batch_for_compile

    raw = mx.array([row])
    out = _prepare_vlm_batch_for_compile(
        {"input_ids": mx.array([[1, 2, 3]]), key: raw},
        {"model_type": "kimi_k3"},
        phase="content")

    assert out[key] is raw
    assert out["_unsloth_static_vlm_metadata"][key] == (tuple(row),)


def test_a_tower_that_indexes_the_grid_as_an_array_is_left_alone():
    """glm4v indexes the grid as an array (.tolist() and mx.max), so a Python value would break it."""
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _apply_static_vlm_metadata

    model = SimpleNamespace(
        config=SimpleNamespace(model_type="glm4v"),
        _unsloth_compile_decision=SimpleNamespace(enabled=True))
    kwargs = {"image_grid_thw": mx.array([[1, 16, 16]])}

    _apply_static_vlm_metadata(
        model, {"_unsloth_static_vlm_metadata": {"image_grid_thw": ((1, 16, 16),)}}, kwargs)

    assert isinstance(kwargs["image_grid_thw"], mx.array)


# Two placeholders two elements wide: every layout holding four elements can fill them, but (2, 1) cannot however its axes are read.
@pytest.mark.parametrize("shape,fills", [
    ((2, 2), True), ((1, 2, 2), True), ((2, 1, 2), True), ((4,), True),
    ((1, 4), True), ((2, 1), False), ((1, 1, 2), False),
])
def test_the_count_is_of_placeholders_the_features_can_fill(shape, fills):
    """minimax_m3_vl compares scattered elements, not rows; measuring an axis would refuse valid batches."""
    from unsloth_zoo.mlx.compile import _raise_on_feature_count_mismatch

    mask, inputs_embeds = mx.array([[True, True, False]]), mx.zeros((1, 3, 2))

    if fills:
        _raise_on_feature_count_mismatch(mask, mx.zeros(shape), inputs_embeds)
    else:
        with pytest.raises(ValueError, match="tokens=2, features=[01]"):
            _raise_on_feature_count_mismatch(mask, mx.zeros(shape), inputs_embeds)


def test_a_block_that_does_not_divide_into_rows_fills_nothing():
    """Three elements cannot be rows two wide; as one row they would pass the check and fail in the merge."""
    from unsloth_zoo.mlx.compile import _raise_on_feature_count_mismatch

    with pytest.raises(ValueError, match="tokens=1, features=0"):
        _raise_on_feature_count_mismatch(
            mx.array([[True, False, False]]), mx.zeros((3,)), mx.zeros((1, 3, 2)),
            exact=False)


@pytest.mark.parametrize("shape", [(2, 2), (1, 2, 2), (2, 1, 2), (4,), (1, 4)])
def test_the_merge_indexes_a_folded_feature_block_by_its_elements(shape):
    """Merge indexes by element, as upstream scatters; accepting a block it then cannot index is worse."""
    from unsloth_zoo.mlx.compile import _merge_sequence_mask_features

    merged, _ = _merge_sequence_mask_features(
        mx.array([[True, True, False]]),
        mx.array([0.0, 1.0, 2.0, 3.0]).reshape(shape),
        mx.zeros((1, 3, 2)),
    )

    assert merged.tolist() == [[[0.0, 1.0], [2.0, 3.0], [0.0, 0.0]]]


def test_the_shared_merge_itself_refuses_nothing():
    """Idefics gives every padded image slot a feature row; the count belongs to its tower, not the merge."""
    from unsloth_zoo.mlx.compile import _merge_sequence_mask_features

    merged, _ = _merge_sequence_mask_features(
        mx.array([[True, False, False]]),
        mx.array([[1.0, 1.0], [2.0, 2.0]]),
        mx.zeros((1, 3, 2)),
    )

    assert merged[0, 0].tolist() == [1.0, 1.0]


def test_the_count_check_steps_aside_for_a_mask_it_cannot_read():
    """A mask derived from compiled inputs is a tracer with no host value, so the count check is skipped."""
    from unsloth_zoo.mlx.compile import _raise_on_feature_count_mismatch

    features = mx.array([[1.0, 1.0], [2.0, 2.0]])

    @mx.compile
    def check(input_ids):
        _raise_on_feature_count_mismatch(
            input_ids == 1, features, mx.zeros((1, 3, 2)))
        return input_ids * 2

    assert check(mx.array([[1, 0, 0]])).shape == (1, 3)


@pytest.mark.parametrize("decision", [None, "disabled"])
def test_the_family_table_stays_off_when_compile_is_not_running(decision):
    """Keys name what patched towers read; unpatched upstream towers still call .tolist() on the array."""
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _apply_static_vlm_metadata

    model = SimpleNamespace(config=SimpleNamespace(model_type="mage_vl"))
    if decision == "disabled":
        model._unsloth_compile_decision = SimpleNamespace(enabled=False)
    kwargs = {"image_grid_thw": mx.array([[1, 16, 16]])}

    _apply_static_vlm_metadata(
        model, {"_unsloth_static_vlm_metadata": {"image_grid_thw": ((1, 16, 16),)}}, kwargs)

    assert isinstance(kwargs["image_grid_thw"], mx.array)


def test_a_patched_embedder_declaration_still_applies_without_a_decision():
    """The patch declaring keys is the tower reading them, so the declaration cannot outlive the patch."""
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _apply_static_vlm_metadata

    def embedder():
        raise AssertionError("never called")

    embedder._unsloth_static_vlm_metadata = ("image_grid_thw",)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="phi3_v"), get_input_embeddings=embedder)
    kwargs = {"image_grid_thw": mx.array([[1, 16, 16]])}

    _apply_static_vlm_metadata(
        model, {"_unsloth_static_vlm_metadata": {"image_grid_thw": ((1, 16, 16),)}}, kwargs)

    assert kwargs["image_grid_thw"] == ((1, 16, 16),)


def test_a_patched_embedder_declaration_wins_over_the_family_table():
    """A compile patch knows which keys its own rewritten tower reads."""
    from types import SimpleNamespace

    from unsloth_zoo.mlx.utils import _apply_static_vlm_metadata

    def embedder():
        raise AssertionError("never called")

    embedder._unsloth_static_vlm_metadata = ("image_grid_thw",)
    # With an enabled compile decision the competing table path is live; pixtral's entry names `image_sizes`, which the declaration must keep out of kwargs.
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="pixtral"), get_input_embeddings=embedder,
        _unsloth_compile_decision=SimpleNamespace(enabled=True))
    kwargs = {"image_sizes": mx.array([[16, 16]]),
              "image_grid_thw": mx.array([[1, 16, 16]])}

    _apply_static_vlm_metadata(model, {"_unsloth_static_vlm_metadata": {
        "image_sizes": ((16, 16),), "image_grid_thw": ((1, 16, 16),)}}, kwargs)

    assert kwargs["image_grid_thw"] == ((1, 16, 16),)
    assert isinstance(kwargs["image_sizes"], mx.array)


def test_a_sidecar_symlink_out_of_the_model_is_not_dereferenced(tmp_path):
    """Symlinked sidecars pointing outside the model must not be followed, or credentials get published."""
    from unsloth_zoo.mlx.utils import _save_vlm_processor_assets

    secret = tmp_path / "credentials.json"
    secret.write_text('{"token": "SECRET"}')
    src = tmp_path / "model"; src.mkdir()
    (src / "config.json").write_text('{"model_type": "x"}')
    (src / "generation_config.json").symlink_to(secret)
    out = tmp_path / "out"; out.mkdir()

    class _P:
        def save_pretrained(self, directory):
            Path(directory, "tokenizer_config.json").write_text("{}")

    _save_vlm_processor_assets(_P(), out, (str(src),))
    assert (out / "config.json").is_file()
    assert not (out / "generation_config.json").exists()
    assert "SECRET" not in "".join(p.read_text() for p in out.rglob("*.json"))


def test_a_hugging_face_snapshot_symlink_is_still_followed(tmp_path):
    """Snapshot files symlink into a sibling blobs/ dir, so the source-confinement rule cannot apply."""
    from unsloth_zoo.mlx.utils import _save_vlm_processor_assets

    repo = tmp_path / "models--org--name"
    blobs = repo / "blobs"; blobs.mkdir(parents=True)
    snapshot = repo / "snapshots" / "abc123"; snapshot.mkdir(parents=True)
    (blobs / "deadbeef").write_text('{"model_type": "real"}')
    (snapshot / "config.json").symlink_to(blobs / "deadbeef")
    out = tmp_path / "out"; out.mkdir()

    class _P:
        def save_pretrained(self, directory):
            Path(directory, "tokenizer_config.json").write_text("{}")

    _save_vlm_processor_assets(_P(), out, (str(snapshot),))
    assert (out / "config.json").read_text() == '{"model_type": "real"}'


@pytest.mark.parametrize("legacy_render", [None, "transformed history"])
def test_typed_role_fallback_preserves_existing_render(monkeypatch, legacy_render):
    import unsloth_zoo.mlx.utils as utils

    class Processor:
        image_token = "<image>"
        chat_template = "typed"
        def apply_chat_template(self, messages, **kwargs):
            import jinja2
            if isinstance(messages[0].get("content"), str) and legacy_render:
                return legacy_render
            template = "{% for m in messages %}{{ m.role }}:{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% elif p.type == 'image' %}{{ image_prompt_token }}{% endif %}{% endfor %};{% endfor %}"
            return jinja2.Environment(undefined=jinja2.StrictUndefined).from_string(template).render(messages=messages)

    monkeypatch.setattr(utils, "_vlm_token_messages", lambda p, ms: utils._flatten_vlm_content_for_text_template(ms, "<image>"))
    messages = [
        {"role":"user", "content":[{"type":"text", "text":"first"}]},
        {"role":"assistant", "content":[{"type":"text", "text":"second"}]},
        {"role":"user", "content":[{"type":"image"}, {"type":"text", "text":"third"}]},
    ]
    assert utils._render_vlm_messages(Processor(), messages) == (legacy_render or "user:first;assistant:second;user:<image>third;")


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("template", ["source template", {"tool_use": "tool template", "default": "source template"}])
def test_missing_processor_template_recovers_legacy_json(tmp_path, remote, template):
    import json
    from types import SimpleNamespace
    from unsloth_zoo.mlx.utils import normalize_vlm_processor_chat_template

    (tmp_path / "chat_template.json").write_text(json.dumps({"chat_template": template}))
    tokenizer = SimpleNamespace(chat_template=None)
    processor = SimpleNamespace(tokenizer=tokenizer, chat_template=None)
    kwargs = {"model_name": "org/model", "model_path": str(tmp_path)} if remote else {"model_name": str(tmp_path)}
    normalize_vlm_processor_chat_template(processor, **kwargs)
    assert processor.chat_template == tokenizer.chat_template == "source template"
    processor.chat_template = "existing template"
    normalize_vlm_processor_chat_template(processor, model_name=str(tmp_path))
    assert processor.chat_template == "existing template"


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("opaque", [False, True])
@pytest.mark.parametrize("prompt_completion", [False, True])
def test_image_truncation_checks_each_row_and_prompt_completion(side, opaque, prompt_completion):
    from unsloth_zoo.mlx import utils as u

    class Processor(_FakeProcessor):
        def __call__(self, text, truncation=False, max_length=None, **kwargs):
            rows = [[11, 12, 13, 14, 15, 16, 17, 18],
                    [11, 200, 200, 12, 13, 200, 200, 14]]
            if text == ["completion", "completion"]:
                rows = [[15], [15]]
            ids = np.asarray(rows, dtype=np.int32)
            if truncation and max_length:
                ids = ids[:, -max_length:] if side == "left" else ids[:, :max_length]
            result = dict(input_ids=ids, attention_mask=np.ones_like(ids),
                          pixel_values=np.ones((2, 3), dtype=np.float32))
            return {k: mx.array(v) for k, v in result.items()} if opaque else result

    processor = Processor()
    processor.tokenizer = _FakeTokenizer()
    processor.tokenizer.padding_side = side
    rows = [{"text": "sample", "images": [Image.new("RGB", (2, 2))]} for _ in range(2)]
    bad_rows = ([{"prompt": "prompt", "completion": "completion", "images": row["images"]}
                 for row in rows] if prompt_completion else rows)
    required = 9 if prompt_completion else 8
    with pytest.raises(ValueError, match=rf"batch row 1.*max_seq_length>={required}"):
        staged = u._collate_vlm_batch(bad_rows, processor, 6, None, ignore_token_ids=[200],
                                    reject_mlx_valued=opaque)
        u._finalize_vlm_batch(staged)
    with pytest.raises(ValueError, match=rf"batch row 1.*max_seq_length>={required}"):
        u._finalize_vlm_batch(u._collate_vlm_batch(
            bad_rows, processor, 6, None, image_context_limit=required - 1,
            ignore_token_ids=[200], reject_mlx_valued=opaque,
        ))
    with pytest.warns(UserWarning, match=rf"1 row.*to {required} tokens"):
        expanded = u._finalize_vlm_batch(u._collate_vlm_batch(
            bad_rows, processor, 6, None, image_context_limit=required,
            ignore_token_ids=[200], reject_mlx_valued=opaque,
        ))
    assert expanded["input_ids"].shape[1] == required
    assert np.asarray(expanded["input_ids"])[1].tolist().count(200) == 4
    if prompt_completion:
        assert np.asarray(expanded["labels"])[1].tolist() == [-100] * 8 + [15]
    with pytest.raises(ValueError, match="padded image batch width"):
        u._finalize_vlm_batch_width(expanded, required + 1, 0)
    for cap in (7, 8):
        fitting = _finalized_collate(rows, processor, cap, None, ignore_token_ids=[200])
        expected = processor(["sample", "sample"], truncation=True, max_length=cap)
        for key in expected:
            assert np.asarray(fitting[key]).tobytes() == np.asarray(expected[key]).tobytes()


@pytest.mark.parametrize("phase", [None, "content"])
def test_restored_image_context_bound_covers_placeholder_expansion(phase):
    from unsloth_zoo.mlx import utils as u

    config = dict(model_type="multi_modality", image_token_index=200, num_image_tokens=8)
    def batch(limit):
        return dict(input_ids=mx.array([[1, 2, 3, 4, 200, 5]]),
                    attention_mask=mx.ones((1, 6), dtype=mx.int32),
                    _unsloth_image_context_limit=limit)

    with pytest.raises(ValueError, match="expanded image batch width 13.*context limit 8"):
        u._prepare_vlm_batch_for_compile(batch(8), config, phase=phase)
    out = u._prepare_vlm_batch_for_compile(batch(13), config, phase=phase)
    assert out["input_ids"].shape[1] == 13
    assert np.asarray(out["input_ids"])[0].tolist() == [1, 2, 3, 4] + [200] * 8 + [5]


@pytest.mark.parametrize("left_padded", [False, True])
@pytest.mark.parametrize("opaque", [False, True])
def test_image_rescue_is_sized_by_the_affected_rows(opaque, left_padded):
    from unsloth_zoo.mlx import utils as u

    class Processor(_FakeProcessor):
        def __call__(self, text, truncation=False, max_length=None, **kwargs):
            rows = [[200, 200] + list(range(20, 38)), [11, 200, 200, 12, 13, 200, 200, 14]]
            if truncation and max_length:
                rows = [row[:max_length] for row in rows]
            width = max(map(len, rows))
            ids = np.zeros((2, width), dtype=np.int32)
            mask = np.zeros_like(ids)
            for index, row in enumerate(rows):
                cols = slice(width - len(row), None) if left_padded else slice(0, len(row))
                ids[index, cols], mask[index, cols] = row, 1
            result = dict(input_ids=ids, attention_mask=mask,
                          pixel_values=np.ones((2, 3), dtype=np.float32))
            return {k: mx.array(v) for k, v in result.items()} if opaque else result

    processor = Processor()
    processor.tokenizer = _FakeTokenizer()
    rows = [{"text": "sample", "images": [Image.new("RGB", (2, 2))]} for _ in range(2)]
    with pytest.warns(UserWarning, match="1 row.*to 8 tokens"):
        batch = u._finalize_vlm_batch(u._collate_vlm_batch(
            rows, processor, 6, None, image_context_limit=10,
            ignore_token_ids=[200], reject_mlx_valued=opaque,
        ))
    ids = np.asarray(batch["input_ids"])
    assert ids.shape[1] == 8
    assert ids[1].tolist().count(200) == 4
    assert ids[0].tolist() == [200, 200] + list(range(20, 26))


@pytest.mark.parametrize("eos", [None, "[EOS]"])
@pytest.mark.parametrize("texts", [["a b", "b"], ["a", "a b"]])
def test_forwarding_image_processor_uses_its_text_tokenizer(eos, texts):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[EOS]": 1, "a": 2, "b": 3}))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token=eos, unk_token="[UNK]",
        model_input_names=["input_ids", "attention_mask"],
    )

    class Processor:
        def __init__(self):
            self.tokenizer = tokenizer
        def __getattr__(self, name):
            return getattr(self.tokenizer, name)
        def __call__(self, text, images, **kwargs):
            raise AssertionError("image processor received text")

    batch = _processor_vlm_inputs(Processor(), texts, [[], []], 8)
    pad = 0 if eos is None else 1
    expected = [[2, 3], [3, pad]] if len(texts[0]) > 1 else [[2, pad], [2, 3]]
    mask = [[1, 1], [1, 0]] if len(texts[0]) > 1 else [[1, 0], [1, 1]]
    assert batch["input_ids"].tolist() == expected
    assert batch["attention_mask"].tolist() == mask
    assert tokenizer.pad_token_id == pad
    assert len(tokenizer) == 4


@pytest.mark.parametrize("image_first", [False, True])
def test_text_wrapper_rejects_image_generation_in_every_row(image_first):
    from types import SimpleNamespace
    from unsloth_zoo.mlx.generate import GenerationRequest, generate_batch

    model = SimpleNamespace(_is_vlm_model=True, _unsloth_supports_images=False,
                            _unsloth_modality_model_type="text_wrapper")
    rows = [GenerationRequest(prompt="a"), GenerationRequest(prompt="b", image=object())]
    if image_first:
        rows.reverse()
    with pytest.raises(ValueError, match="`text_wrapper` has no vision path"):
        generate_batch(model, None, rows)


@pytest.mark.parametrize("row", [
    {"text": "caption", "images": [object()]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]},
    {"prompt": [{"role": "user", "content": [{"type": "input_image"}]}], "completion": "x"},
    {"messages": [{"role": "user", "content": [{"input_image": "x"}]}]},
])
def test_text_wrapper_rejects_image_training_before_formatting(row):
    from types import SimpleNamespace
    from unsloth_zoo.mlx.utils import _format_vlm_row_gating_audio, render_mlx_chat_example

    target = SimpleNamespace(_unsloth_supports_images=False,
                             _unsloth_modality_model_type="text_wrapper")
    with pytest.raises(ValueError, match="`text_wrapper` has no vision path"):
        _format_vlm_row_gating_audio(row, lambda _: "hidden", target)
    with pytest.raises(ValueError, match="`text_wrapper` has no vision path"):
        render_mlx_chat_example(target, row)
    assert render_mlx_chat_example(target, {"text": "plain"}) == "plain"


def test_default_vlm_training_probes_text_before_building_batches():
    from types import SimpleNamespace
    from unsloth_zoo.mlx.trainer import MLXTrainer
    from unsloth_zoo.mlx.utils import _create_vlm_batch_plan

    class Model(nn.Module):
        def __call__(self, ids, pixel_values=None):
            if pixel_values is None:
                raise ValueError("You have to specify pixel_values")

    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.args = SimpleNamespace()
    trainer.model = Model()
    trainer.model._config = {"model_type": "needs_pixels"}
    trainer.tokenizer = _FakeTokenizer()
    trainer.processor = _FakeProcessor()
    processor = trainer._resolve_vlm_processor()
    with pytest.raises(ValueError, match="`needs_pixels` cannot be fine-tuned on text alone"):
        _create_vlm_batch_plan([{"text": "plain"}], processor, {}, 1, 16)
    image_row = {"text": "caption", "image": Image.new("RGB", (2, 2))}
    assert _create_vlm_batch_plan([image_row], processor, {}, 1, 16) is not None


def test_all_linear_error_reports_unsupported_projection_types():
    from unsloth_zoo.mlx.loader import FastMLXModel

    class SparseLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = mx.ones((2, 2))

    model = nn.Module()
    model.layers = [nn.Module(), nn.Module()]
    for layer in model.layers:
        layer.q_proj = SparseLinear()
    with pytest.raises(ValueError) as exc:
        FastMLXModel.get_peft_model(model, target_modules="all-linear")
    message = str(exc.value)
    assert "target_modules='all-linear'" in message
    assert "Found module types:" in message and "SparseLinear" in message
    assert "SparseLinear is not supported" in message
    assert "or use" not in message


@pytest.mark.parametrize("path", ["model.encoder.vision_tower", "language_model.model.img_projector"])
def test_image_capability_includes_nested_encoders_and_pixel_projections(path):
    from unsloth_zoo.mlx.loader import _model_supports_images

    root = nn.Module()
    root.language_model = nn.Module()
    root.language_model.layers = [nn.Linear(2, 2)]
    assert _model_supports_images(root) is False
    owner = root
    for segment in path.split(".")[:-1]:
        if not hasattr(owner, segment):
            setattr(owner, segment, nn.Module())
        owner = getattr(owner, segment)
    setattr(owner, path.split(".")[-1], nn.Linear(3, 2))
    assert _model_supports_images(root) is True


@pytest.mark.parametrize("supports_images, message", [
    (False, "`text_wrapper` has no vision path"),
    # An mlx_lm image model (not built by mlx-vlm) takes images in generation only.
    (True, "`text_wrapper` takes images in generation only"),
])
def test_text_training_checks_model_capability_with_a_replacement_tokenizer(tmp_path, supports_images, message):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    model = nn.Linear(2, 2)
    model._unsloth_supports_images = supports_images
    model._config = {"model_type": "text_wrapper"}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"a": 0})))
    trainer = MLXTrainer(
        model=model, tokenizer=tokenizer,
        train_dataset=[{"input_ids": [0, 0], "image": Image.new("RGB", (2, 2))}],
        args=MLXTrainingConfig(max_steps=1, output_dir=str(tmp_path), report_to="none"),
    )
    with pytest.raises(ValueError, match=message):
        trainer._prepare_data(False)


def test_text_forwarding_probe_leaves_dropout_rng_and_mode_untouched():
    from unsloth_zoo.mlx.loader import _verify_text_only_wrapper

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(512, 8)
            self.drop = nn.Dropout(0.5)
            self.head = nn.Linear(8, 512)

        def __call__(self, ids):
            return self.head(self.drop(self.embed(ids)))

    model = Wrapper()
    model.train()
    mx.random.seed(7)
    _verify_text_only_wrapper(model, "wrapper", check_causality=False)
    probed = mx.random.uniform(shape=(4,))
    mx.random.seed(7)
    assert mx.array_equal(probed, mx.random.uniform(shape=(4,))).item()
    assert model.training and model.drop.training


@pytest.mark.parametrize("row", [
    {"input_ids": [1, 2, 3], "pixel_values_videos": np.ones((2, 3), dtype=np.float32)},
    {"messages": [{"role": "user", "content": [{"type": "video", "video": "clip.mp4"}]}]},
    {"text": [{"role": "user", "content": [{"type": "image", "image": "cat.png"}]}]},
])
def test_text_wrapper_rejects_video_rows(row):
    from unsloth_zoo.mlx import utils as u

    tokenizer = _FakeTokenizer()
    tokenizer._unsloth_supports_images = False
    tokenizer._unsloth_modality_model_type = "text_wrapper"
    with pytest.raises(ValueError, match="`text_wrapper` has no vision path"):
        u._prepare_pretokenized_text_dataset([row], tokenizer=tokenizer)


def test_text_wrapper_rejects_images_added_by_a_streaming_formatter():
    from unsloth_zoo.mlx import utils as u

    tokenizer = _FakeTokenizer()
    tokenizer._unsloth_supports_images = False
    tokenizer._unsloth_modality_model_type = "text_wrapper"
    rows = u._iter_lazy_tokenized_text_rows(
        [{"image_path": "cat.png"}], tokenizer,
        formatting_func=lambda row: {"input_ids": [1, 2, 3], "image": row["image_path"]},
    )
    with pytest.raises(ValueError, match="`text_wrapper` has no vision path"):
        list(rows)


@pytest.mark.parametrize("media", [{"images": []}, {"videos": ()}, {"images": ["cat.png"]}])
def test_text_wrapper_generate_ignores_empty_media_containers(media):
    from types import SimpleNamespace
    from unsloth_zoo.mlx import loader

    class _ReachedGeneration(Exception):
        pass

    def fake_stream_generate(*args, **kwargs):
        raise _ReachedGeneration

    model = SimpleNamespace(_processor="processor", _tokenizer="tokenizer", _is_vlm_model=True,
                            _unsloth_supports_images=False,
                            _unsloth_modality_model_type="text_wrapper")
    expected = (_ReachedGeneration, Exception) if not any(media.values()) else ValueError
    with mock.patch.dict("sys.modules",
                         {"mlx_vlm": SimpleNamespace(stream_generate=fake_stream_generate)}):
        with pytest.raises(expected) as raised:
            loader._mlx_generate_vlm(model, input_ids=[[1, 2]], **media)
    assert ("no vision path" in str(raised.value)) == bool(any(media.values()))


def test_text_wrapper_rejects_images_added_by_an_eager_formatter():
    from unsloth_zoo.mlx import utils as u

    tokenizer = _FakeTokenizer()
    tokenizer._unsloth_supports_images = False
    tokenizer._unsloth_modality_model_type = "text_wrapper"
    with pytest.raises(ValueError, match="`text_wrapper` has no vision path"):
        u._prepare_labeled_text_dataset(
            [{"image_path": "cat.png"}], tokenizer,
            formatting_func=lambda row: {"prompt": "p", "completion": "c",
                                         "images": [row["image_path"]]},
        )
