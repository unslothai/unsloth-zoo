# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import copy
import inspect
import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("tokenizers")
from PIL import Image
from transformers import LlavaProcessor

from unsloth_zoo.vision_utils import UnslothVisionDataCollator
from unsloth_zoo.vlm_tokens import PictureRows, as_image_column, column_image_count, place_column_images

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
    from transformers import CLIPImageProcessor, PreTrainedTokenizerFast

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


PIXELS = np.zeros((28, 30, 3), np.uint8)
OBJECTS = np.empty(2, dtype = object)
OBJECTS[0] = RED


@pytest.mark.parametrize("images, count", [
    ([RED], 1), ((RED, BLUE), 2), ([None, RED], 1), ([PIXELS], 1), ([{"path": "a.png"}], 1), (["a.png"], 1),
    (PIXELS[None], 1), (torch.zeros(2, 3, 28, 30), 2), (OBJECTS, 1), ([], 0), (np.zeros((0,)), 0),
    (PIXELS, 0), (torch.zeros(3, 28, 30), 0), (PIXELS.tolist(), 0), ("", 0), ({}, 0),
    (RED, 1), ("a.png", 1), (b"data", 1), ({"path": "a.png"}, 1),
])
def test_only_a_column_of_pictures_is_counted(images, count):
    assert column_image_count(as_image_column(images)) == count


def _png(image):
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def _row(images, prompt_completion):
    turns = [_user(Q), _answer(A)]
    return {"images": images, **({"prompt": turns[:1], "completion": turns[1:]} if prompt_completion else {"messages": turns})}


@pytest.mark.parametrize("kind", ["picture", "path", "dict"])
@pytest.mark.parametrize("prompt_completion", [False, True])
def test_one_bare_picture_is_a_column_of_one(tmp_path, kind, prompt_completion):
    RED.save(tmp_path / "red.png")
    bare = {"picture": RED, "path": str(tmp_path / "red.png"), "dict": {"bytes": _png(RED), "path": None}}[kind]
    collator = _collator()
    batch = collator([_row(bare, prompt_completion)])
    assert _images_in(batch) == [4]
    _same(batch, collator([_row([RED], prompt_completion)]))


@pytest.mark.parametrize("images", ["no_such.png", ["no_such.png"], [RED, "no_such.png"], {"bytes": b"no picture", "path": None}])
def test_a_prompt_completion_row_without_a_readable_picture_trains_on_its_text(images):
    collator = _collator()
    batch = collator([_row(images, True)])
    _same(batch, collator([{key: value for key, value in _row(images, True).items() if key != "images"}]))


def test_a_bare_picture_without_a_place_in_the_text_changes_nothing(monkeypatch):
    collator = _collator()
    row = {"prompt": Q, "completion": A}
    _same(collator([{**row, "images": RED}]), collator([row]))
    assert _images_in(collator([{"prompt": "<image>" + Q, "completion": A, "images": RED}])) == [4]
    assert collator._takes_one_image("<image>" + Q) and not collator._takes_one_image(Q)
    monkeypatch.setattr(UnslothVisionDataCollator, "_call_processor", lambda *args: 1 / 0)
    assert not collator._takes_one_image("<image>" + Q)


@pytest.mark.parametrize("pixels", [PIXELS, torch.zeros(3, 28, 30)], ids = ["array", "tensor"])
@pytest.mark.parametrize("prompt", [[_user(Q)], [_user([IMAGE] + _text(Q))], [_user("<image>" + Q)], "<image>" + Q, Q])
@pytest.mark.parametrize("prompt_completion", [False, True])
def test_one_array_is_never_taken_apart(pixels, prompt, prompt_completion):
    if isinstance(prompt, str):
        row = {"prompt": prompt, "completion": A}
    else:
        row = {"prompt": prompt, "completion": [_answer(A)]} if prompt_completion else {"messages": prompt + [_answer(A)]}
    with pytest.raises(ValueError, match = "one array of shape"):
        _collator()([{**row, "images": pixels}])


def test_a_stack_of_grey_pictures_with_a_place_for_each_is_not_refused():
    turns = [_user([IMAGE, IMAGE] + _text(Q)), _answer(_text(A))]
    assert _collator()._place_column_images({"images": np.zeros((2, 28, 28), np.uint8)}, turns) is turns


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


@pytest.mark.parametrize("workers", [0, pytest.param(2, marks = pytest.mark.skipif(sys.platform != "linux", reason = "forks"))])
def test_told_once(capfd, workers):
    from unsloth_zoo import vlm_tokens

    vlm_tokens._images_placed_told[0] = 0
    collator, rows = _collator(), [_row([RED], False)] * 4
    context = "fork" if workers else None
    capfd.readouterr()
    for _ in range(2):
        loader = torch.utils.data.DataLoader(rows, 1, collate_fn = collator, num_workers = workers, multiprocessing_context = context)
        assert [_images_in(batch) for batch in loader] == [[4]] * 4
    assert capfd.readouterr().out.count("in front of the first user turn") == 1


def test_tool_calls_without_content_do_not_get_in_the_way():
    call = {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {}}}]}
    messages = [_user(Q), call, {"role": "tool", "content": "3"}, _answer(A)]
    placed = place_column_images(messages, 2, ["<image>"])
    assert placed[0]["content"] == [IMAGE, IMAGE] + _text(Q) and placed[1] is call and messages[0] == _user(Q)


def _single(value, prompt_completion, turns = (_user(Q), _answer(A))):
    turns = copy.deepcopy(list(turns))
    return {"image": value, **({"prompt": turns[:-1], "completion": turns[-1:]} if prompt_completion else {"messages": turns})}


@pytest.mark.parametrize("prompt_completion", [False, True])
@pytest.mark.parametrize("kind", ["picture", "path", "dict", "array", "list"])
def test_a_single_image_column_is_read_as_trl_reads_it(tmp_path, kind, prompt_completion):
    RED.save(tmp_path / "red.png")
    value = {
        "picture": RED, "path": str(tmp_path / "red.png"), "dict": {"bytes": _png(RED), "path": None},
        "array": np.asarray(RED), "list": [RED],
    }[kind]
    collator, row = _collator(), _single(value, prompt_completion)
    batch = collator([row])
    assert _images_in(batch) == [4]
    _same(batch, collator([_row([RED], prompt_completion)]))
    assert "images" not in row, "the row of the dataset must stay as it is"
    for content in ("<image>" + Q, [IMAGE] + _text(Q)):
        batch = collator([_single(value, prompt_completion, [_user(content), _answer(A)])])
        assert _images_in(batch) == [4] and len(batch["pixel_values"]) == 1


@pytest.mark.parametrize("prompt_completion", [False, True])
@pytest.mark.parametrize("value, turns", [
    (RED, [_user([{**IMAGE, "image": BLUE}] + _text(Q)), _answer(A)]),
    (RED, [_user([{**IMAGE, "path": "blue.png"}] + _text(Q)), _answer(A)]),
    (RED, [_user(_text(Q)), _answer(A)]),
    (RED, [_user("<|image_1|>" + Q), _answer(A)]),
    (RED, [_user("<image><image>" + Q), _answer(A)]),
    ("a red cat", [_user(Q), _answer(A)]),
    ("no_such.png", [_user(Q), _answer(A)]),
    (7, [_user(Q), _answer(A)]),
    (None, [_user(Q), _answer(A)]),
], ids = ["own picture", "own path", "text parts", "marker of another model", "two markers", "words", "missing file", "number", "none"])
def test_a_single_image_column_changes_no_other_row(value, turns, prompt_completion):
    def result(row):
        try: return _collator()([row])
        except Exception as error: return {"error": str(error)}

    row = _single(value, prompt_completion, turns)
    left, right = result(row), result({key: value for key, value in row.items() if key != "image"})
    if "error" in left: assert left == right
    else: _same(left, right)


def test_the_images_column_wins_over_the_single_one():
    collator = _collator()
    _same(collator([{**_row([RED], False), "image": BLUE}]), collator([_row([RED], False)]))


NO_PICTURE_WITH_SYSTEM = "{% if messages[0]['role'] == 'system' %}{{ raise_exception('no') if '<image>' in (messages | string) or 'image' in (messages | string) }}{% endif %}" + READS_BOTH


@pytest.mark.parametrize("prompt_completion", [False, True])
def test_a_row_the_template_refuses_with_a_picture_still_trains_on_its_text(prompt_completion):
    collator = _collator(NO_PICTURE_WITH_SYSTEM)
    row = lambda: _single(RED, prompt_completion, [_system("Be short."), _user(Q), _answer(A)])
    text = {key: value for key, value in row().items() if key != "image"}
    for _ in range(2): _same(collator([row()]), collator([text]))
    assert _images_in(collator([row(), _single(RED, prompt_completion)])) == [0, 4]
    assert len(collator._picture_rows) == 2


def test_the_model_is_asked_once_per_kind_of_row(monkeypatch):
    collator, tried = _collator(), []
    collate = UnslothVisionDataCollator._collate_rows
    monkeypatch.setattr(UnslothVisionDataCollator, "_collate_rows", lambda self, rows: tried.append(len(rows)) or collate(self, rows))
    rows = [_single(RED, False, [_user(f"{Q} {i}"), _answer(A * (i + 1))]) for i in range(8)]
    for row in rows: collator([row])
    assert len(tried) == len(rows) + 1


class _Limits(LlavaProcessor):
    def __call__(self, text = None, images = None, max_length = None, **kwargs):
        for picture in [picture for pictures in (images or ()) for picture in pictures]:
            if picture.size[0] > 200 * picture.size[1]: raise ValueError("aspect ratio")
        batch = super().__call__(text = text, images = images, **kwargs)
        if images and max_length and batch["input_ids"].shape[1] > max_length: raise ValueError("Mismatch in image token count")
        return batch


def _limited(max_seq_length = None):
    collator = _collator()
    collator.processor.__class__ = _Limits
    collator.max_seq_length, collator.truncation = max_seq_length, max_seq_length is not None
    return collator


@pytest.mark.parametrize("prompt_completion", [False, True])
def test_a_picture_that_stops_the_batch_is_left_out_and_its_neighbours_keep_theirs(prompt_completion):
    wide, collator = Image.new("RGB", (900, 2)), _limited()
    rows = lambda *values: [_single(value, prompt_completion) for value in values]
    _same(collator(rows(wide)), collator(rows(None)))
    _same(collator(rows(RED, wide, BLUE)), collator(rows(RED, None, BLUE)))
    marked = _single(wide, prompt_completion, [_user([IMAGE] + _text(Q)), _answer(A)])
    with pytest.raises(ValueError, match = "aspect ratio"): collator([marked])


def test_a_picture_that_does_not_fit_max_seq_length_is_left_out():
    room = _limited()([_single(None, False)])["input_ids"].shape[1]
    collator, row = _limited(room + 1), _single(RED, False)
    _same(collator([row]), _limited(room + 1)([_single(None, False)]))


def test_long_chats_are_no_new_kind_and_kinds_are_limited():
    collator, turns = _collator(), [_user(Q), _answer(A)]
    for count in range(1, 9): collator([_single(RED, False, turns * count)])
    assert len(collator._picture_rows) == 1
    collator([{**_single(RED, False), "tools": [{"type": "function", "function": {"name": "f"}}]}])
    assert len(collator._picture_rows) == 2
    tried, known = [], PictureRows()
    assert all(known.takes(kind, lambda: tried.append(1), print) for kind in range(200)) and len(tried) == 64


@pytest.mark.parametrize("prompt_completion", [False, True])
def test_template_options_of_a_row_are_a_kind_of_their_own(prompt_completion):
    refuses = "{% if text_only and '<image>' in (messages | string) or text_only and 'image' in (messages | string) %}{{ raise_exception('no') }}{% endif %}"
    collator = _collator(refuses + READS_BOTH)
    row = lambda text_only: {**_single(RED, prompt_completion), "chat_template_kwargs": {"text_only": text_only}}
    assert [_images_in(collator([row(text_only)])) for text_only in (True, False)] == [[0], [4]]


def test_warnings_and_dead_links_do_not_repeat_for_every_row(monkeypatch):
    clock, told, asked = [0.0], [], []
    monkeypatch.setattr("unsloth_zoo.vlm_tokens.time.monotonic", lambda: clock[0])

    def load(images):
        asked.append(images[0]); clock[0] += 30
        if "ok" not in images[0]: raise OSError("timed out")
        return images

    known = PictureRows()
    for i in range(100): assert known.read([f"https://dead.example/{i}"], load, told.append) is None
    assert len(asked) == len(told) == 8
    assert known.read(["ok.png"], load, told.append) == ["ok.png"]
    known, asked[:] = PictureRows(), []
    known.read(["https://ok.example"], load, told.append)
    for i in range(20): known.read([{"path": f"https://dead.example/{i}"}], lambda images: load([images[0]["path"]]), told.append)
    assert len(asked) == 21, "a run that has read a link goes on asking"
