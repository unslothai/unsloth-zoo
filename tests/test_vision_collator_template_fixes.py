# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Vision collator fixes: Command A Vision marker split by an image, Nemotron Omni pixel lists, MiniMax-M3 and Step-3.7 remote processors; hermetic CPU tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

tokenizers = pytest.importorskip("tokenizers")

SPECIALS = [
    "<BOS>", "<|START_OF_TURN_TOKEN|>", "<|END_OF_TURN_TOKEN|>", "<|USER_TOKEN|>",
    "<|CHATBOT_TOKEN|>", "<|START_TEXT|>", "<|END_TEXT|>", "<|START_THINKING|>", "<|IMG_PATCH|>",
]

# Command A Vision shaped: generation prompt opens a thinking block, assistant turn a text block.
TEMPLATE = (
    "{{ '<BOS>' }}"
    "{% for m in messages %}"
    "{% if m['content'] is string %}{% set parts = [{'type': 'text', 'text': m['content']}] %}"
    "{% else %}{% set parts = m['content'] %}{% endif %}"
    "{% if m['role'] == 'user' %}<|START_OF_TURN_TOKEN|><|USER_TOKEN|><|START_TEXT|>"
    "{% for p in parts %}{% if p['type'] == 'text' %}{{ p['text'] }}{% endif %}{% endfor %}<|END_TEXT|>"
    "{% for p in parts %}{% if p['type'] == 'image' %}<|IMG_PATCH|>{% endif %}{% endfor %}"
    "<|END_OF_TURN_TOKEN|>"
    "{% else %}<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_TEXT|>"
    "{% for p in parts %}{{ p['text'] }}{% endfor %}<|END_TEXT|><|END_OF_TURN_TOKEN|>"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|>{% endif %}"
)


def _tokenizer(template = TEMPLATE):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    core = Tokenizer(models.BPE(vocab = vocab, merges = []))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    core.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object = core, bos_token = "<BOS>", eos_token = "<|END_OF_TURN_TOKEN|>",
                                  pad_token = "<BOS>")
    tok.add_special_tokens({"additional_special_tokens": SPECIALS[1:]})
    tok.chat_template = template
    return tok


def _conversation(image = True):
    user = [{"type": "text", "text": "Write the LaTeX."}] + ([{"type": "image"}] if image else [])
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": [{"type": "text", "text": "x^2 + y^2"}]}]


def test_marker_drops_the_user_terminator_when_the_generation_prompt_differs():
    from unsloth_zoo.dataset_utils import get_chat_template_parts
    instruction_part, response_part = get_chat_template_parts(_tokenizer())
    assert response_part == "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_TEXT|>"
    assert instruction_part == "<|START_OF_TURN_TOKEN|><|USER_TOKEN|><|START_TEXT|>"


def test_detected_markers_supervise_the_answer_of_an_image_turn():
    from unsloth_zoo.dataset_utils import get_chat_template_parts, train_on_responses_only
    tok = _tokenizer()
    instruction_part, response_part = get_chat_template_parts(tok)
    mask = train_on_responses_only(None, instruction_part = instruction_part, response_part = response_part,
                                   tokenizer = tok, return_function = True)
    text = tok.apply_chat_template(_conversation(image = True), tokenize = False)
    assert "<|END_TEXT|><|IMG_PATCH|><|END_OF_TURN_TOKEN|>" in text
    ids = torch.tensor([tok(text, add_special_tokens = False)["input_ids"]])
    labels = mask({"input_ids": ids, "labels": ids.clone()})["labels"][0]
    supervised = tok.decode(ids[0][labels != -100].tolist())
    assert "x^2 + y^2" in supervised
    assert "Write the LaTeX" not in supervised


def _bare_collator():
    from unsloth_zoo.vision_utils import UnslothVisionDataCollator
    collator = UnslothVisionDataCollator.__new__(UnslothVisionDataCollator)
    collator.ignore_index = -100
    return collator


def test_a_batch_with_no_trainable_token_raises_before_any_supervised_batch():
    collator = _bare_collator()
    with pytest.raises(ValueError, match = "no trainable"):
        collator._check_supervised(torch.full((2, 5), -100))


def test_after_a_supervised_batch_an_empty_example_only_warns():
    collator = _bare_collator()
    ok = torch.full((2, 5), -100)
    ok[:, 3] = 7
    collator._check_supervised(ok)
    collator._check_supervised(torch.full((2, 5), -100))
    partial = ok.clone()
    partial[1] = -100
    collator._check_supervised(partial)


def test_a_partially_supervised_first_batch_counts_as_supervised():
    collator = _bare_collator()
    partial = torch.full((2, 5), -100)
    partial[0, 3] = 7
    collator._check_supervised(partial)
    collator._check_supervised(torch.full((2, 5), -100))


def test_a_non_default_ignore_index_still_sees_response_only_masking():
    collator = _bare_collator()
    collator.ignore_index = -1
    with pytest.raises(ValueError, match = "no trainable"):
        collator._check_supervised(torch.full((2, 5), -100))


def test_a_first_batch_emptied_by_truncation_only_warns():
    collator = _bare_collator()
    collator.max_seq_length = 5
    collator._check_supervised(torch.full((2, 5), -100), torch.ones(2, 5, dtype = torch.long))
    with pytest.raises(ValueError, match = "no trainable"):
        fresh = _bare_collator()
        fresh.max_seq_length = 8
        fresh._check_supervised(torch.full((2, 5), -100), torch.ones(2, 5, dtype = torch.long))


def test_ragged_pixel_values_stay_a_list_and_text_fields_become_tensors():
    from unsloth_zoo.vision_utils import _tensorize_ragged_batch
    batch = _tensorize_ragged_batch({
        "input_ids": [[1, 2, 3], [4, 5, 6]],
        "attention_mask": [[1, 1, 1], [1, 1, 0]],
        "pixel_values": [torch.zeros(3, 16, 32), torch.zeros(3, 24, 16)],
        "imgs_sizes": [(16, 32), (24, 16)],
    })
    assert torch.is_tensor(batch["input_ids"]) and batch["input_ids"].shape == (2, 3)
    assert torch.is_tensor(batch["attention_mask"])
    assert isinstance(batch["pixel_values"], list) and len(batch["pixel_values"]) == 2
    same = _tensorize_ragged_batch({"pixel_values": [torch.zeros(3, 8, 8), torch.zeros(3, 8, 8)]})
    assert torch.is_tensor(same["pixel_values"]) and same["pixel_values"].shape == (2, 3, 8, 8)


def test_processor_without_a_chat_template_adopts_its_tokenizers():
    from unsloth_zoo.vision_utils import _adopt_tokenizer_chat_template

    class _Processor:
        chat_template = None

        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

    tok = _tokenizer()
    processor = _Processor(tok)
    assert _adopt_tokenizer_chat_template(processor)
    assert processor.chat_template == tok.chat_template
    processor.chat_template = "{{ 'own' }}"
    assert not _adopt_tokenizer_chat_template(processor)
    assert processor.chat_template == "{{ 'own' }}"


def test_an_empty_tokenizer_template_is_not_adopted():
    # Qwen4's processor renders chats in Python and stops at any chat_template, also at its tokenizer's "".
    from unsloth_zoo.vision_utils import UnslothVisionDataCollator

    class _Processor:
        chat_template, image_processor, tokenizer = None, SimpleNamespace(), _tokenizer()

        def convert_tokens_to_ids(self, tokens):
            return [0] * len(tokens)

        def apply_chat_template(self, conversation, chat_template = None, **kwargs):
            if chat_template is not None or self.chat_template is not None:
                raise ValueError("this processor does not use a Jinja `chat_template`")
            return " ".join(part["text"] for turn in conversation for part in turn["content"] if "text" in part)

    processor = _Processor()
    processor.tokenizer.chat_template = ""
    model = SimpleNamespace(
        config = SimpleNamespace(torch_dtype = "float32"),
        get_input_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1)),
    )
    collator = UnslothVisionDataCollator(model, processor)
    assert processor.chat_template is None and not collator.assistant_single_content


def test_content_list_rendered_as_repr_is_detected():
    from unsloth_zoo.vision_utils import _renders_content_list_as_repr
    repr_template = (
        "{% for m in messages %}<|START_OF_TURN_TOKEN|>{{ m['content'] }}<|END_OF_TURN_TOKEN|>{% endfor %}"
    )
    tok = _tokenizer(repr_template)
    rendered = tok.apply_chat_template(_conversation(), tokenize = False)
    assert _renders_content_list_as_repr(rendered, "x^2 + y^2")
    clean = _tokenizer().apply_chat_template(_conversation(), tokenize = False)
    assert not _renders_content_list_as_repr(clean, "x^2 + y^2")


def test_processor_with_a_differently_named_image_component_is_accepted():
    from unsloth_zoo.vision_utils import _processor_takes_images

    class _StepLike:
        image_preprocessor = object()

        def __call__(self, text = None, images = None, return_tensors = None, **kwargs):
            return {}

    class _TextOnly:
        def __call__(self, text = None, **kwargs):
            return {}

    assert _processor_takes_images(_StepLike())
    assert not _processor_takes_images(_TextOnly())


def test_string_content_keeps_every_assistant_text_part():
    collator = _bare_collator()
    messages = [{"role": "assistant", "content": [
        {"type": "text", "text": "first "}, {"type": "image"}, {"type": "text", "text": "second"}]}]
    assert collator._collapse_assistant_content(messages)[0]["content"] == "first second"


class _RaggedProcessor:
    def __call__(self, text = None, images = None, return_tensors = None, **kwargs):
        from transformers import BatchFeature
        out = {"input_ids": [[1, 2, 3] for _ in text], "attention_mask": [[1, 1, 1] for _ in text]}
        if images:
            out["pixel_values"] = [torch.zeros(3, 8 + 8 * i, 8).numpy() for i in range(len(images))]
        # The installed BatchFeature raises its own wording (differs between 4.x and 5.x).
        return BatchFeature(out, tensor_type = return_tensors)


def test_the_ragged_fallback_serves_every_processor_call():
    collator = _bare_collator()
    collator.processor = _RaggedProcessor()
    batch = collator._call_processor(
        {"text": ["a", "b"], "images": ["x", "y"], "return_tensors": "pt"}, True)
    assert torch.is_tensor(batch["input_ids"]) and batch["input_ids"].shape == (2, 3)
    assert isinstance(batch["pixel_values"], list)
    with pytest.raises(ValueError, match = "Unable to (convert output|create tensor)"):
        collator._call_processor({"text": ["a", "b"], "images": ["x", "y"], "return_tensors": "pt"}, False)


def test_prompt_completion_path_goes_through_the_shared_processor_call():
    import inspect
    from unsloth_zoo.vision_utils import UnslothVisionDataCollator
    source = inspect.getsource(UnslothVisionDataCollator._collate_prompt_completion)
    assert "self._call_processor(" in source
