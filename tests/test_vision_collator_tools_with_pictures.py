# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A row with a picture and a `tools` column, for templates that write the prompt differently because of the tools."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.vision_utils import UnslothVisionDataCollator

transformers = pytest.importorskip("transformers")
pytest.importorskip("torchvision")
Image = pytest.importorskip("PIL.Image")

TOOLS = [{"type": "function", "function": {"name": "crop", "description": "Crop it.", "parameters": {"type": "object", "properties": {}}}}]
PICTURE = Image.new("RGB", (56, 56), (200, 30, 30))
CALL = {"type": "function", "function": {"name": "crop", "arguments": {}}}
# As Mistral Small 3.2's: the tools stand before the last turn when it is the user's, or before the first one after a tool result.
TOOLS_BEFORE_LAST_USER = (
    "{%- for m in messages %}{% if tools and m['role'] == 'user' and (loop.last or loop.first and messages[-1]['role'] == 'tool') %}"
    "[TOOLS]{{ tools | tojson }}[/TOOLS]{% endif %}"
    "{{ '[INST]' if m['role'] == 'user' else '' }}{% for c in m['tool_calls'] or [] %}[CALL]{{ c['function']['name'] }}{% endfor %}"
    "{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for p in m['content'] %}{% if p['type'] == 'image' %}"
    "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ p['text'] }}{% endif %}{% endfor %}{% endif %}"
    "{{ '[/INST]' if m['role'] == 'user' else '<|im_end|>' }}{% endfor %}"
)

# Llama 3.2 Vision's, without the dates and the tool turns.
LLAMA = (
    "{{- bos_token }}{%- if not tools is defined %}{%- set tools = none %}{%- endif %}"
    "{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content']|trim %}{%- set messages = messages[1:] %}"
    "{%- else %}{%- set system_message = '' %}{%- endif %}{% set image_ns = namespace(has_images=false) %}"
    "{%- for message in messages %}{%- for content in message['content'] %}{%- if content['type'] == 'image' %}"
    "{%- set image_ns.has_images = true %}{%- endif %}{%- endfor %}{%- endfor %}"
    "{%- if image_ns.has_images and not system_message == '' %}"
    "{{- raise_exception('Prompting with images is incompatible with system messages.') }}{%- endif %}"
    "{%- if not image_ns.has_images %}{{- '<|start_header_id|>system<|end_header_id|>\n\n' }}"
    "{%- if tools is not none %}{{- 'Environment: ipython\n' }}{%- endif %}{{- '\n\n' + system_message }}{{- '<|eot_id|>' }}{%- endif %}"
    "{%- if not tools is none %}{%- set first_user_message = messages[0]['content']|trim %}{%- set messages = messages[1:] %}"
    "{{- '<|start_header_id|>user<|end_header_id|>\n\n' -}}{%- for t in tools %}{{- t | tojson(indent=4) }}{{- '\n\n' }}{%- endfor %}"
    "{{- first_user_message + '<|eot_id|>'}}{%- endif %}"
    "{%- for message in messages %}{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}"
    "{%- if message['content'] is string %}{{- message['content'] }}{%- else %}{%- for content in message['content'] %}"
    "{%- if content['type'] == 'image' %}{{- '<|image|>' }}{%- elif content['type'] == 'text' %}{{- content['text'] }}{%- endif %}"
    "{%- endfor %}{%- endif %}{{- '<|eot_id|>' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{%- endif %}"
)


def _user(text = "What is red?", picture = True):
    return {"role": "user", "content": [{"type": "image", "image": PICTURE}] * picture + [{"type": "text", "text": text}] * bool(text)}


def _says(text):
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def _processor(name):
    try:
        return transformers.AutoProcessor.from_pretrained(f"trl-internal-testing/{name}")
    except Exception as e:
        pytest.skip(reason = f"offline runner, processor download failed: {e}")


@pytest.fixture(scope = "module")
def qwen():
    return _processor("tiny-Qwen2_5_VLForConditionalGeneration")


@pytest.fixture(scope = "module")
def llama(qwen):
    tokenizer = copy.deepcopy(qwen.tokenizer)
    tokenizer.add_special_tokens({"bos_token": "<|begin_of_text|>", "additional_special_tokens": ["<|image|>", "<|eot_id|>"]})
    images = transformers.MllamaImageProcessor(size = {"height": 56, "width": 56}, max_image_tiles = 1)
    return transformers.MllamaProcessor(images, tokenizer, chat_template = LLAMA)


def _collator(processor, template = None):
    processor = copy.deepcopy(processor)
    if template is not None: processor.chat_template = template
    model = SimpleNamespace(
        config = SimpleNamespace(torch_dtype = torch.float32, model_type = "test"),
        get_input_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1)),
    )
    return UnslothVisionDataCollator(model, processor, max_seq_length = 2048)


def _batch(collator, *rows):
    batch = collator(list(copy.deepcopy(rows)))
    return {key: value.tolist() if torch.is_tensor(value) else value for key, value in batch.items()}


def _texts(collator, batch, row = 0):
    decode = collator.processor.tokenizer.decode
    return decode(batch["input_ids"][row]), decode([token for token in batch["labels"][row] if token != -100])


SEEN = {"role": "tool", "content": "Seen."}
PROMPTS = {
    "picture first": [_user()],
    "picture last": [{"role": "user", "content": _user()["content"][::-1]}],
    "picture only": [_user("")],
    "no picture": [_user(picture = False)],
    "spaces": [_user("  What is red?\n")],
    "later turn": [_user("Hi.", False), _says("Hello."), _user()],
    "same turn twice": [_user(), _says("Hello."), _user()],
    "after a tool": [_user(), {"role": "assistant", "content": "", "tool_calls": [CALL]}, SEEN],
    "same again after a tool": [_user("Seen."), {"role": "assistant", "content": "", "tool_calls": [CALL]}, SEEN],
}


@pytest.mark.parametrize("prompt", PROMPTS)
def test_tools_before_the_last_user_turn(qwen, prompt):
    collator = _collator(qwen, TOOLS_BEFORE_LAST_USER)
    row = {"prompt": PROMPTS[prompt], "completion": [_says("The square.")]}
    plain = _batch(collator, row)
    assert _texts(collator, plain)[1] == "The square.<|im_end|>"
    for tools in (TOOLS, json.dumps(TOOLS), None, []):
        assert _batch(collator, {**row, "tools": tools}) == plain
    both = _batch(collator, {**row, "tools": TOOLS}, {"prompt": [_user("Hi.")], "completion": [_says("Hello.")]})
    assert [_texts(collator, both, i)[1] for i in (0, 1)] == ["The square.<|im_end|>", "Hello.<|im_end|>"]


def test_a_tool_call_as_the_answer(qwen):
    collator = _collator(qwen, TOOLS_BEFORE_LAST_USER)
    batch = _batch(collator, {"prompt": [_user()], "completion": [{"role": "assistant", "content": "", "tool_calls": [CALL]}], "tools": TOOLS})
    assert _texts(collator, batch)[1] == "[CALL]crop<|im_end|>" and "pixel_values" in batch


def test_another_rewritten_prompt_is_split_as_before(qwen):
    # The prompt ends in something the whole chat does not have, and nothing of the last turn is lost.
    template = TOOLS_BEFORE_LAST_USER + "{% if add_generation_prompt %}<think>{% endif %}"
    collator = _collator(qwen, template)
    assert _texts(collator, _batch(collator, {"prompt": [_user()], "completion": [_says("The square.")]}))[1] == "The square.<|im_end|>"


def _llama_rows(prompt):
    answer = [_says("The square.")]
    return {"messages": prompt + answer}, {"prompt": prompt, "completion": answer}


@pytest.mark.parametrize("tools", (TOOLS, json.dumps(TOOLS)), ids = ("list", "json"))
def test_llama_shows_the_first_turn_beside_tools(llama, tools):
    collator = _collator(llama)
    for picture in (True, False):
        for row in _llama_rows([_user(picture = picture)]):
            batch = _batch(collator, {**row, "tools": tools})
            text, trained = _texts(collator, batch)
            assert "\n\n" + "<|image|>" * picture + "What is red?<|eot_id|>" in text
            assert text.count('"name": "crop"') == 1 and "'type'" not in text and ("pixel_values" in batch) == picture
            if "prompt" in row: assert trained == "The square.<|eot_id|>"
            assert _batch(collator, {**row, "tools": []}) == _batch(collator, row)
        later = {"messages": [_user("Hi.", False), _says("Hello."), _user(picture = picture), _says("The square.")], "tools": tools}
        assert "\n\nHi.<|eot_id|>" in _texts(collator, _batch(collator, later))[0]


@pytest.mark.parametrize("tools", (None, TOOLS), ids = ("no tools", "tools"))
@pytest.mark.parametrize("system", ("Be brief.", [{"type": "text", "text": "Be brief."}]), ids = ("text", "parts"))
def test_llama_shows_the_system_turn(llama, system, tools):
    collator = _collator(llama)
    for row in _llama_rows([{"role": "system", "content": system}, _user(picture = False)]):
        text = _texts(collator, _batch(collator, {**row, "tools": tools}))[0]
        assert "\n\nBe brief.<|eot_id|>" in text and "What is red?<|eot_id|>" in text and "'type'" not in text


def test_llama_still_refuses_a_picture_with_a_system_turn(llama):
    for row in _llama_rows([{"role": "system", "content": "Be brief."}, _user()]):
        with pytest.raises(Exception, match = "incompatible with system messages"):
            _batch(_collator(llama), row)


def test_llama_rows_without_either_stay(llama):
    chat = [_user(), _says("The square."), _user("And blue?", False), _says("None.")]
    assert _texts(collator := _collator(llama), _batch(collator, {"messages": chat}))[0] == llama.apply_chat_template(chat, tokenize = False)
    template = collator.processor.chat_template
    _collator(collator.processor)
    assert collator.processor.chat_template == template != llama.chat_template


def test_other_templates_are_left_alone(qwen):
    for template in (None, TOOLS_BEFORE_LAST_USER, "{% if messages[0]['content'] is string %}{{ messages[0]['content']|trim }}{% endif %}<|image|>"):
        collator = _collator(qwen, template)
        assert collator.processor.chat_template == (template or qwen.chat_template)
