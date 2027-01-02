# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
import pickle
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.vision_utils import UnslothVisionDataCollator

transformers = pytest.importorskip("transformers")
pytest.importorskip("torchvision")
Image = pytest.importorskip("PIL.Image")

NAME = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
PART = (
    "{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for p in m['content'] %}{% if p['type'] == 'image' %}"
    "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ p['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n"
)
ANY_ROLE ="{% for m in messages %}<|im_start|>{{ m['role'] }}\n" + PART + "{% endfor %}"
CALLS = "{% for c in m['tool_calls'] or [] %}CALL {{ c['function']['name'] }} {% endfor %}"
TWO_ROLES = (
    "{% for m in messages %}{% if m['role'] in ['user', 'assistant', 'tool'] %}<|im_start|>{{ m['role'] }}\n"
    + CALLS + PART + "{% endif %}{% endfor %}"
)
OWN_NAMES = TWO_ROLES.replace("'user', 'assistant'", "'human', 'gpt'")
TEMPLATES = {"any role": ANY_ROLE, "two roles": TWO_ROLES}
PICTURE = Image.new("RGB", (56, 56), (200, 30, 30))


def _text(text):
    return [{"type": "text", "text": text}]


def _chat(user = "user", assistant = "assistant", picture = True, last = None):
    return [
        {"role": user, "content": [{"type": "image", "image": PICTURE}] * picture + _text("What is red?")},
        {"role": assistant, "content": _text("The square.")},
        {"role": last or user, "content": _text("And blue?")},
        {"role": assistant, "content": _text("Nothing.")},
    ]


def _from(chat):
    return [{"from": turn["role"], "value": turn["content"]} for turn in chat]


def _pair(chat):
    return {"prompt": chat[:3], "completion": chat[3:]}


@pytest.fixture(scope = "module")
def processor():
    try:
        return transformers.AutoProcessor.from_pretrained(NAME)
    except Exception as e:
        pytest.skip(reason = f"offline runner, processor download failed: {e}")


def _collator(processor, template = None, **settings):
    processor = copy.deepcopy(processor)
    if template is not None: processor.chat_template = template
    model = SimpleNamespace(
        config = SimpleNamespace(torch_dtype = torch.float32, model_type = "qwen2_5_vl"),
        get_input_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1)),
    )
    return UnslothVisionDataCollator(model, processor, max_seq_length = 2048, **settings)


def _batch(collator, *rows):
    batch = collator(list(copy.deepcopy(rows)))
    return {key: value.tolist() if torch.is_tensor(value) else value for key, value in batch.items()}


@pytest.mark.parametrize("template", TEMPLATES)
def test_every_turn_trains(processor, template):
    collator = _collator(processor, TEMPLATES[template])
    for picture in (True, False):
        plain, named = _chat(picture = picture), _chat("human", "gpt", picture)
        expected = _batch(collator, {"messages": plain}, {"messages": plain})
        text = collator.processor.tokenizer.decode(expected["input_ids"][0])
        assert all(word in text for word in ("What is red?", "The square.", "And blue?", "Nothing."))
        for row in (
            {"messages": named}, {"conversations": named}, {"messages": _chat("User", "Assistant", picture)},
            {"messages": _from(named)}, {"conversations": _from(named)}, {"messages": _chat("input", "output", picture)},
        ):
            assert _batch(collator, {"messages": plain}, row) == expected
        pair = _batch(collator, _pair(plain))
        assert _batch(collator, _pair(named)) == pair and -100 in pair["labels"][0]


@pytest.mark.parametrize("template", TEMPLATES)
def test_only_the_answers_train(processor, template):
    masked = dict(
        train_on_responses_only = True, instruction_part = "<|im_start|>user\n", response_part = "<|im_start|>assistant\n",
    )
    collator = _collator(processor, TEMPLATES[template], **masked)
    expected = _batch(collator, {"messages": _chat()})
    trained = collator.processor.tokenizer.decode([token for token in expected["labels"][0] if token != -100])
    assert "The square." in trained and "Nothing." in trained and "blue" not in trained
    assert _batch(collator, {"messages": _chat("human", "gpt")}) == expected


def test_a_turn_that_is_left_out_stops(processor):
    collator = _collator(processor, TWO_ROLES)
    for chat in (_chat(last = "narrator"), _chat("human", "gpt", last = "narrator")):
        for row in ({"messages": chat}, {"conversations": chat}, _pair(chat)):
            with pytest.raises(ValueError, match = "leaves out turns with the role 'narrator'.*And blue"):
                _batch(collator, {"messages": _chat()}, row)
    shown = _batch(_collator(processor, ANY_ROLE), {"messages": _chat(last = "narrator")})
    assert "<|im_start|>narrator\nAnd blue?" in collator.processor.tokenizer.decode(shown["input_ids"][0])


def test_the_template_in_use_decides(processor):
    plain, named = {"messages": _chat()}, {"messages": _chat("human", "gpt")}
    own = _collator(processor, OWN_NAMES)
    decode = own.processor.tokenizer.decode
    expected = _batch(own, named)
    assert "<|im_start|>gpt\nThe square." in decode(expected["input_ids"][0])
    for settings in ({"chat_template": OWN_NAMES}, None):
        collator = _collator(processor, TWO_ROLES, chat_template_kwargs = settings)
        row = named if settings else {**named, "chat_template_kwargs": {"chat_template": OWN_NAMES}}
        assert _batch(collator, row) == expected
    renamed =_batch(collator, plain)
    assert _batch(collator, named) == renamed != expected
    collator.processor.chat_template = OWN_NAMES
    assert _batch(collator, named) == expected


def test_tool_calls_are_not_lost(processor):
    call = '{"name": "crop", "arguments": {"x": 1}}'
    chat = _chat("human", "gpt")
    chat[1:1] = [{"role": "function_call", "content": _text(call)}, {"role": "observation", "content": _text("Seen.")}]
    linked = _chat()
    function = {"name": "crop", "arguments": '{"x": 1}'}
    linked[1:1] = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": function}]},
        {"role": "tool", "content": "Seen.", "tool_call_id": "call00001"},
    ]
    collator = _collator(processor, TWO_ROLES)
    got = _batch(collator, {"messages": chat})
    decode = collator.processor.tokenizer.decode
    assert got == _batch(collator, {"messages": linked}) and "CALL crop" in decode(got["input_ids"][0])
    shown = decode(_batch(_collator(processor, ANY_ROLE), {"messages": chat})["input_ids"][0])
    assert f"<|im_start|>function_call\n{call}" in shown and "<|im_start|>observation\nSeen." in shown
    assert "<|im_start|>assistant\nThe square." in shown


@pytest.mark.parametrize("single", (False, True))
@pytest.mark.parametrize("content", ([], None))
def test_a_tool_call_alone_is_an_answer(processor, content, single):
    call = {"type": "function", "function": {"name": "crop", "arguments": {"x": 1}}}

    def row(content): return {"prompt": _chat()[:1], "completion": [{"role": "assistant", "content": content, "tool_calls": [call]}]}

    collator = _collator(processor, TWO_ROLES)
    collator.assistant_single_content = single
    batch = _batch(collator, row(content))
    trained = collator.processor.tokenizer.decode([token for token in batch["labels"][0] if token != -100])
    assert "CALL crop <|im_end|>" in trained and "What is red?" not in trained
    assert "pixel_values" in batch and batch == _batch(collator, row(""))
    with pytest.raises(ValueError, match = "leaves out `tool_calls`"):
        _batch(_collator(processor, ANY_ROLE), row(content))


# As Mistral's: reads content[0], and refuses a turn with neither content nor calls.
FIRST_PART = (
    "{% for m in messages %}{% if m['content'] is string and not m['content'] and not m['tool_calls'] %}"
    "{{ raise_exception('an empty turn') }}{% endif %}<|im_start|>{{ m['role'] }}\n" + CALLS
    + "{% if m['content'] is not string and m['content'][0]['type'] %}{% endif %}" + PART + "{% endfor %}"
)
NO_NONE = TWO_ROLES.replace("{% if m['content'] is string", "{% if m['content'] is none %}{{ raise_exception('None') }}{% elif m['content'] is string")


@pytest.mark.parametrize("content", ("", " \n", _text(""), [], None))
def test_a_left_out_tool_call_is_not_an_empty_answer(processor, content):
    call = {"type": "function", "function": {"name": "crop", "arguments": {"x": 1}}}
    row = {"prompt": _chat()[:1], "completion": [{"role": "assistant", "content": content, "tool_calls": [call]}]}
    _batch(_collator(processor, TWO_ROLES), row)
    with pytest.raises(ValueError, match = "leaves out `tool_calls`"):
        _batch(_collator(processor, ANY_ROLE), row)
    row["completion"][0]["content"] = _text("Cropping.")
    _batch(_collator(processor, ANY_ROLE), row)  # the text is an answer


@pytest.mark.parametrize("single", (False, True))
@pytest.mark.parametrize("template", (TWO_ROLES, FIRST_PART, NO_NONE), ids = ("two roles", "first part", "no None"))
def test_turns_that_are_only_a_tool_call(processor, template, single):
    def call(content, name): return {"role": "assistant", "content": content, "tool_calls": [{"type": "function", "function": {"name": name, "arguments": {}}}]}
    def chat(content):
        seen = {"role": "tool", "content": "Seen."}
        return [*_chat()[:1], call(content, "crop"), seen, call(content, "zoom"), seen, {"role": "assistant", "content": _text("Blue.")}]

    collator = _collator(processor, template)
    collator.assistant_single_content = single
    for start in (1, 3, 5):
        rows = [{"prompt": chat(content)[:start], "completion": chat(content)[start:]} for content in ("", [], None)]
        expected = _batch(collator, rows[0])
        trained = collator.processor.tokenizer.decode([token for token in expected["labels"][0] if token != -100])
        assert [word in trained for word in ("CALL crop", "CALL zoom", "Blue.")] == [start < 2, start < 4, True]
        assert all(_batch(collator, row) == expected for row in rows[1:])
    whole = _batch(collator, {"messages": chat("")})
    assert _batch(collator, {"messages": chat([])}) == whole == _batch(collator, {"messages": chat(None)})


def test_other_rows_are_rendered_once(processor, monkeypatch):
    collator, renders = _collator(processor, TWO_ROLES), []
    render = collator._apply_chat_template
    monkeypatch.setattr(UnslothVisionDataCollator, "_apply_chat_template", lambda self, *a, **k: renders.append(1) or render(*a, **k))
    _batch(collator, _pair(_chat()))
    renders.clear()
    _batch(collator, _pair(_chat()))
    assert len(renders) == 2  # the prompt, and the prompt with its answer


def test_a_picture_as_tool_result_stays(processor):
    def chat(**more):
        turns = _chat("human", "gpt", picture = False)
        result = [{"type": "image", "image": PICTURE, **more}]
        turns[1:1] = [{"role": "function_call", "content": '{"name": "crop"}'}, {"role": "observation", "content": result}]
        return {"messages": turns}
    collator = _collator(processor, TWO_ROLES)
    expected = _batch(collator, chat())
    assert "pixel_values" in expected and _batch(collator, chat(text = "")) == expected


def test_plain_chats_are_handed_on(processor):
    collator = _collator(processor, TWO_ROLES)
    _batch(collator, {"messages": _chat("human", "gpt")})
    for row in ({"messages": _chat()}, {"conversations": _chat()}, _pair(_chat())):
        assert collator._read_chat(row) is row
    restored = pickle.loads(pickle.dumps(collator))
    assert _batch(restored, {"messages": _chat("human", "gpt")}) == _batch(collator, {"messages": _chat()})
