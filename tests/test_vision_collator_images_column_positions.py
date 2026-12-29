# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Rows in TRL's format, an `images` column and plain text turns, train as if the image parts were written out."""

from __future__ import annotations

import copy
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("tokenizers")
from PIL import Image

from unsloth_zoo.vision_utils import UnslothVisionDataCollator
from unsloth_zoo.vlm_tokens import place_column_images

IMAGE_ID = 4
RED, BLUE = Image.new("RGB", (28, 28), "red"), Image.new("RGB", (28, 28), "blue")
Q, A = "What is this?", "A cat."

# READS_BOTH takes strings and lists of parts, as Qwen's and Gemma's do; ONLY_PARTS stops at a string, as Pixtral's does.
PARTS = "{% for p in m['content'] %}{% if p['type'] == 'image' %}<image>{% else %}{{ p['text'] + '' }}{% endif %}{% endfor %}"
TURNS = (
    "{% for m in messages %}<|{{ m['role'] }}|>CONTENT<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)
ONLY_PARTS = TURNS.replace("CONTENT", PARTS)
READS_BOTH = TURNS.replace("CONTENT", "{% if m['content'] is string %}{{ m['content'] }}{% else %}" + PARTS + "{% endif %}")
SKIPS_SYSTEM = ONLY_PARTS.replace("in messages %}", "in messages if m['role'] != 'system' %}")


def _collator(template = READS_BOTH, **kwargs):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import CLIPImageProcessor, LlavaProcessor, PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    names = ["<unk>", "<pad>", "<|end|>", "<s>", "<image>", "<|user|>", "<|assistant|>", "<|system|>"]
    core = Tokenizer(models.BPE(vocab = {token: i for i, token in enumerate(names + alphabet)}, merges = [], unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, pad_token = "<pad>", eos_token = "<|end|>", unk_token = "<unk>")
    tokenizer.add_special_tokens({"additional_special_tokens": names[4:]})
    tokenizer.chat_template = template
    processor = LlavaProcessor(
        image_processor = CLIPImageProcessor(size = {"shortest_edge": 28}, crop_size = {"height": 28, "width": 28}),
        tokenizer = tokenizer, patch_size = 14, vision_feature_select_strategy = "default", image_token = "<image>",
        num_additional_image_tokens = 1, chat_template = template,
    )
    config = SimpleNamespace(
        model_type = "llava", torch_dtype = torch.float32, dtype = torch.float32, image_token_index = IMAGE_ID,
        vision_config = SimpleNamespace(patch_size = 14, image_size = 28),
    )
    model = SimpleNamespace(config = config, max_seq_length = None, get_input_embeddings = lambda: torch.nn.Embedding(1, 1))
    return UnslothVisionDataCollator(model, processor, **kwargs)


def _user(content): return {"role": "user", "content": content}
def _answer(content): return {"role": "assistant", "content": content}
def _system(content): return {"role": "system", "content": content}
def _text(text): return [{"type": "text", "text": text}]


IMAGE = {"type": "image"}


def _trl(messages, images = ()):
    """What TRL's own function makes of the row; the pictures stay in the column."""
    prepare = pytest.importorskip("trl.data_utils").prepare_multimodal_messages
    messages = copy.deepcopy(messages)
    if "images" in inspect.signature(prepare).parameters:
        messages = prepare(messages, images = list(images))
    else:
        messages = prepare(messages, num_images = len(images)) or messages
    return [
        {**m, "content": [{"type": "image"} if part["type"] == "image" else part for part in m["content"]]} for m in messages
    ]


def _same(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key]), key


def _images_in(batch): return (batch["input_ids"] == IMAGE_ID).sum(-1).tolist()


ROWS = {
    "one image": ([RED], [_user(Q), _answer(A)]),
    "two images": ([RED, BLUE], [_user(Q), _answer(A)]),
    "two images, two turns": ([RED, BLUE], [_user(Q), _answer(A), _user("And now?"), _answer(A)]),
    "system turn first": ([RED], [_system("Be short."), _user(Q), _answer(A)]),
    "system turn as parts": ([RED], [_system(_text("Be short.")), _user(Q), _answer(A)]),
    "first user turn as parts": ([RED], [_user(_text("Hi.")), _answer(_text(A)), _user(Q), _answer(A)]),
    "html in the answer": ([RED], [_user(Q), _answer("Use <img> and </img>.")]),
}


@pytest.mark.parametrize("template", [READS_BOTH, ONLY_PARTS], ids = ["reads both", "only parts"])
@pytest.mark.parametrize("name", ROWS)
def test_images_of_the_column_go_where_trl_puts_them(name, template):
    images, messages = ROWS[name]
    collator = _collator(template)
    row = {"images": images, "messages": messages}
    before = copy.deepcopy(messages)
    batch = collator([row])
    _same(batch, collator([{"images": images, "messages": _trl(messages, images)}]))
    assert _images_in(batch) == [4 * len(images)] and len(batch["pixel_values"]) == len(images)
    assert messages == before, "the row of the dataset must stay as it is"
    _same(batch, collator([row]))


def test_prompt_completion_rows():
    collator = _collator()
    prompt, completion = [_system("Be short."), _user(Q)], [_answer(A)]
    batch = collator([{"images": [RED, BLUE], "prompt": prompt, "completion": completion}])
    _same(batch, collator([{"images": [RED, BLUE], "prompt": _trl(prompt, [RED, BLUE]), "completion": _trl(completion)}]))
    assert _images_in(batch) == [8]
    assert prompt[1] == _user(Q)


def test_rows_with_and_without_an_image_share_a_batch():
    for template in (READS_BOTH, ONLY_PARTS):
        batch = _collator(template)([
            {"images": [RED], "messages": [_user(Q), _answer(A)]},
            {"images": [], "messages": [_user(Q), _answer(A)]},
            {"images": [None, BLUE], "messages": [_user(Q), _answer(A)]},
        ])
        assert _images_in(batch) == [4, 0, 4] and len(batch["pixel_values"]) == 2


@pytest.mark.parametrize("messages", [
    [_user("<image>" + Q), _answer(A)],
    [_user(Q), _answer(A), _user("<image>And here?"), _answer(A)],
    [_system("<image>Be short."), _user(Q), _answer(A)],
    [_user(_text(Q) + [IMAGE]), _answer(_text(A))],
    [_user(Q), _answer(A), _user([IMAGE] + _text("And here?")), _answer(A)],
    [_system("Be short."), _user([IMAGE] + _text(Q)), _answer(A)],
], ids = ["marker", "marker in the second turn", "marker in the system turn", "part", "part in the second turn", "system"])
def test_rows_that_place_their_image_stay_as_they_are(messages):
    assert place_column_images(messages, 1, ["<image>"]) is messages
    assert _images_in(_collator()([{"images": [RED], "messages": messages}])) == [4]


@pytest.mark.parametrize("images", [[], None, [None], "no column"])
def test_rows_without_an_image_never_reach_the_rule(monkeypatch, images):
    import unsloth_zoo.vision_utils as vision_utils

    monkeypatch.setattr(vision_utils, "place_column_images", lambda *args: pytest.fail("called"))
    row = {"messages": [_user(Q), _answer(A)], **({} if images == "no column" else {"images": images})}
    assert _images_in(_collator()([row])) == [0]


def test_a_marker_the_template_would_drop_still_stops():
    row = {"images": [RED], "messages": [_system("<image>Be short."), _user(Q), _answer(A)]}
    with pytest.raises(Exception, match = "text"):
        _collator(SKIPS_SYSTEM)([row])


def test_told_once(capsys):
    from unsloth_zoo.vlm_tokens import tell_column_images_placed

    tell_column_images_placed.cache_clear()
    collator = _collator()
    capsys.readouterr()
    for _ in range(2):
        collator([{"images": [RED], "messages": [_user(Q), _answer(A)]}])
    assert capsys.readouterr().out.count("in front of the first user turn") == 1


def test_tool_calls_without_content_do_not_get_in_the_way():
    call = {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {}}}]}
    messages = [_user(Q), call, {"role": "tool", "content": "3"}, _answer(A)]
    placed = place_column_images(messages, 2, ["<image>"])
    assert placed[0]["content"] == [IMAGE, IMAGE] + _text(Q) and placed[1] is call and messages[0] == _user(Q)
