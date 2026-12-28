# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Per-part message templates (Inkling, Muse Glimmer): the response marker must open reasoning and tool-call parts too."""

import pytest

from unsloth_zoo.dataset_utils import get_chat_template_parts, train_on_responses_only


def _tokenizer(specials):
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(BPE({c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object = backend, additional_special_tokens = list(specials))


INKLING_SPECIALS = (
    "<|message_user|>", "<|message_model|>", "<|message_tool|>", "<|content_text|>", "<|content_thinking|>",
    "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>",
)
INKLING = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'user' %}{{ '<|message_user|><|content_text|>' + m['content'] + '<|end_message|>' }}"
    "{%- elif m['role'] == 'tool' %}{{ '<|message_tool|><|content_text|>' + m['content'] + '<|end_message|>' }}"
    "{%- else %}"
    "{%- if m['reasoning_content'] is defined and m['reasoning_content'] %}"
    "{{ '<|message_model|><|content_thinking|>' + m['reasoning_content'] + '<|end_message|>' }}{%- endif %}"
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c in m['tool_calls'] %}"
    "{{ '<|message_model|><|content_invoke_tool_json|>' + c['function']['name'] + '<|end_message|>' }}"
    "{%- endfor %}{%- endif %}"
    "{%- if m['content'] %}{{ '<|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}{%- endif %}"
    "{{ '<|content_model_end_sampling|>' }}"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|message_model|>' }}{%- endif %}"
)

INKLING_NO_PROMPT = INKLING.replace("{%- if add_generation_prompt %}{{ '<|message_model|>' }}{%- endif %}", "")

INKLING_EMPTY_TEXT = INKLING.replace(
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c",
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}"
    "{{ '<|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}{%- for c",
)

GLIMMER_SPECIALS = ("<|start|>", "<|message|>", "<|eot|>", "<|eom|>")
GLIMMER = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'user' %}{{ '<|start|>user<|message|>' + m['content'] + '<|eot|>' }}"
    "{%- elif m['role'] == 'tool' %}{{ '<|start|>tool<|message|>' + m['content'] + '<|eot|>' }}"
    "{%- else %}"
    "{%- if m['reasoning_content'] is defined and m['reasoning_content'] %}"
    "{{ '<|start|>assistant to=self<|message|>' + m['reasoning_content'] + '<|eom|>' }}{%- endif %}"
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c in m['tool_calls'] %}"
    "{{ '<|start|>assistant to=' + c['function']['name'] + '<|message|>CALLARGS<|eot|>' }}"
    "{%- endfor %}{%- endif %}"
    "{%- if m['content'] %}{{ '<|start|>assistant to=user<|message|>' + m['content'] + '<|eot|>' }}{%- endif %}"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|start|>assistant' }}{%- endif %}"
)

MSGS = [
    {"role": "user", "content": "Q1 alpha"},
    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "lookupfn", "arguments": {}}}]},
    {"role": "tool", "name": "lookupfn", "content": "TOOLRESULT"},
    {"role": "assistant", "content": "ANSWERONE"},
    {"role": "user", "content": "Q2 bravo"},
    {"role": "assistant", "reasoning_content": "REASONTWO", "content": "ANSWERTWO"},
]


def _trained(tok, ins, res):
    text = tok.apply_chat_template(MSGS, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    fn = train_on_responses_only(None, instruction_part=ins, response_part=res, tokenizer=tok, return_function=True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    def flags(sub):
        s = text.index(sub)
        e = s + len(sub)
        return [labels[j] != -100 for j, (a, b) in enumerate(offs) if b > a and a < e and b > s]

    return (lambda sub: all(flags(sub))), (lambda sub: not any(flags(sub)))


@pytest.mark.parametrize("template, specials, header", [
    (INKLING, INKLING_SPECIALS, "<|message_model|>"),
    (INKLING_NO_PROMPT, INKLING_SPECIALS, "<|message_model|>"),
    (INKLING_EMPTY_TEXT, INKLING_SPECIALS, "<|message_model|>"),
    (GLIMMER, GLIMMER_SPECIALS, "<|start|>assistant"),
], ids=["inkling", "inkling-no-generation-prompt", "inkling-empty-text-before-call", "muse-glimmer"])
def test_reasoning_and_tool_call_parts_are_trained(template, specials, header):
    tok = _tokenizer(specials)
    tok.chat_template = template
    ins, res = get_chat_template_parts(tok)
    assert res == header, res
    trained, masked = _trained(tok, ins, res)
    assert trained("lookupfn") and trained("REASONTWO") and trained("ANSWERONE") and trained("ANSWERTWO")
    assert masked("Q1 alpha") and masked("Q2 bravo") and masked("TOOLRESULT")


def test_native_renderer_without_jinja():
    tok = _tokenizer(["<|user|>", "<|assistant|>", "<|end|>"])
    tok.eos_token = "<|end|>"

    def render(messages, tokenize, add_generation_prompt = False, **kwargs):
        text = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)
        return text + ("<|assistant|>" if add_generation_prompt else "")

    tok.apply_chat_template = render
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True)
    ids = tok("<|user|>question<|end|><|assistant|>answer<|end|>", add_special_tokens = False).input_ids
    kept = [i for i in fn({"input_ids": [ids]})["labels"][0] if i != -100]
    assert tok.decode(kept) == "answer<|end|>"


def test_message_tool_typed_in_an_answer_is_trained():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING
    ins, res = get_chat_template_parts(tok)
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "HEAD <|message_tool|> TAIL"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, instruction_part = ins, response_part = res, tokenizer = tok, return_function = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    assert "HEAD <|message_tool|> TAIL" in tok.decode([i for i, label in zip(ids, labels) if label != -100])


SHARED_OPENER_SPECIALS = (
    "<|message_start|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>", "<|content_text|>",
    "<|content_call|>", "<|end_message|>",
)
SHARED_OPENER = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'user' %}{{ '<|message_start|><|message_user|><|content_text|>' + m['content'] + '<|end_message|>' }}"
    "{%- elif m['role'] == 'tool' %}{{ '<|message_start|><|message_tool|><|content_text|>' + m['content'] + '<|end_message|>' }}"
    "{%- else %}"
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c in m['tool_calls'] %}"
    "{{ '<|message_start|><|message_model|>' + c['function']['name'] + '<|content_call|><|end_message|>' }}"
    "{%- endfor %}{%- endif %}"
    "{%- if m['content'] %}{{ '<|message_start|><|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}{%- endif %}"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|message_start|>' }}{%- endif %}"
)


SHARED_OPENER_NEWLINE = SHARED_OPENER.replace("+ m['content'] + '<|end_message|>' }}{%- endif %}{%- endif %}",
                                              "+ m['content'] + '<|end_message|>\\n' }}{%- endif %}{%- endif %}")


def test_generation_prompt_shared_by_every_role_is_not_the_marker():
    tok = _tokenizer(SHARED_OPENER_SPECIALS)
    tok.chat_template = SHARED_OPENER
    ins, res = get_chat_template_parts(tok)
    assert res == "<|message_start|><|message_model|>", res
    trained, masked = _trained(tok, ins, res)
    assert trained("lookupfn") and trained("ANSWERONE") and trained("ANSWERTWO")
    assert masked("Q1 alpha") and masked("Q2 bravo") and masked("TOOLRESULT")


def test_user_image_part_after_an_answer_stays_masked():
    tok = _tokenizer(INKLING_SPECIALS + ("<|content_image|>",))
    tok.chat_template = INKLING.replace(
        "{%- if m['role'] == 'user' %}{{ '<|message_user|><|content_text|>' + m['content'] + '<|end_message|>' }}",
        "{%- if m['role'] == 'user' %}{%- if m['image'] is defined %}{{ '<|message_user|><|content_image|>IMAGEPART<|end_message|>' }}"
        "{%- endif %}{{ '<|message_user|><|content_text|>' + m['content'] + '<|end_message|>' }}",
    ).replace("'<|content_model_end_sampling|>'", "''")
    msgs = [
        {"role": "user", "content": "Q1 alpha"}, {"role": "assistant", "content": "ANSWERONE"},
        {"role": "user", "content": "Q2 bravo", "image": True}, {"role": "assistant", "content": "ANSWERTWO"},
    ]
    ins, res = get_chat_template_parts(tok)
    text = tok.apply_chat_template(msgs, tokenize = False)
    ids = tok(text, add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, instruction_part = ins, response_part = res, tokenizer = tok, return_function = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ANSWERONE" in trained and "ANSWERTWO" in trained
    assert "IMAGEPART" not in trained and "bravo" not in trained


def test_shared_opener_after_a_newline_keeps_the_full_marker():
    # The user marker opens with "\n", so the shared opener cannot end an answer: shortening would leak user turns.
    tok = _tokenizer(SHARED_OPENER_SPECIALS)
    tok.chat_template = SHARED_OPENER_NEWLINE
    ins, res = get_chat_template_parts(tok)
    assert res == "<|message_start|><|message_model|><|content_text|>", res
    trained, masked = _trained(tok, ins, res)
    assert trained("ANSWERONE") and trained("ANSWERTWO")
    assert masked("Q1 alpha") and masked("Q2 bravo") and masked("TOOLRESULT")


def test_shared_opener_after_a_newline_on_every_message_keeps_user_turns_masked():
    tok = _tokenizer(SHARED_OPENER_SPECIALS)
    tok.chat_template = SHARED_OPENER.replace("'<|message_start|>", "'\\n<|message_start|>")
    ins, res = get_chat_template_parts(tok)
    trained, masked = _trained(tok, ins, res)
    assert trained("ANSWERONE") and trained("ANSWERTWO")
    assert masked("Q1 alpha") and masked("Q2 bravo") and masked("TOOLRESULT")


@pytest.mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
@pytest.mark.parametrize("last_response_only", [False, True])
def test_parts_of_one_turn_are_one_span(last_response_only, reasoning_field):
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING_EMPTY_TEXT.replace("reasoning_content", reasoning_field)
    ins, res = get_chat_template_parts(tok)
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": calls}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, instruction_part = None, response_part = None, tokenizer = tok,
                                 return_function = True, last_response_only = last_response_only)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert trained == "<|content_text|><|end_message|><|message_model|><|content_invoke_tool_json|>fnone<|end_message|>" \
                      "<|message_model|><|content_invoke_tool_json|>fntwo<|end_message|><|content_model_end_sampling|>", trained


@pytest.mark.parametrize("newline", [False, True])
def test_last_response_only_keeps_only_the_last_of_two_answers(newline):
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace("'<|content_model_end_sampling|>'", "'<|content_model_end_sampling|>\\n'") \
        if newline else INKLING
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"}, {"role": "assistant", "content": "ATWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ATWO" in trained and "AONE" not in trained, trained


TOOL_SHARED_SPECIALS = ("<|message_user|>", "<|start|>", "<|message|>", "<|eot|>")
TOOL_SHARED = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'user' %}{{ '<|message_user|>' + m['content'] + '<|eot|>' }}"
    "{%- elif m['role'] == 'tool' %}{{ '<|start|>tool<|message|>' + m['content'] + '<|eot|>' }}"
    "{%- else %}"
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c in m['tool_calls'] %}"
    "{{ '<|start|>assistant to=' + c['function']['name'] + '<|message|>CALLARGS<|eot|>' }}"
    "{%- endfor %}{%- endif %}"
    "{%- if m['content'] %}{{ '<|start|>assistant to=user<|message|>' + m['content'] + '<|eot|>' }}{%- endif %}"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|start|>' }}{%- endif %}"
)


@pytest.mark.parametrize("named", [False, True])
def test_shortened_marker_never_opens_a_tool_result(named):
    tok = _tokenizer(TOOL_SHARED_SPECIALS)
    tok.chat_template = TOOL_SHARED.replace("'<|start|>tool<|message|>'", "'<|start|>tool ' + m['name'] + '<|message|>'") \
        if named else TOOL_SHARED
    ins, res = get_chat_template_parts(tok)
    assert res.startswith("<|start|>assistant"), res
    trained, masked = _trained(tok, ins, res)
    assert trained("ANSWERONE") and trained("ANSWERTWO")
    assert masked("Q1 alpha") and masked("Q2 bravo") and masked("TOOLRESULT")


CHATML_PARTS = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'assistant' and m['reasoning_content'] is defined and m['reasoning_content'] %}"
    "{{ '<|im_start|>assistant\\n' + m['reasoning_content'] + '<|im_end|>\\n' }}{%- endif %}"
    "{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}"
)


def test_parts_without_a_turn_terminator_are_not_joined():
    tok = _tokenizer(("<|im_start|>", "<|im_end|>"))
    tok.chat_template = CHATML_PARTS
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"}, {"role": "assistant", "content": "ATWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ATWO" in trained and "AONE" not in trained, trained


def test_name_checking_template_keeps_tool_results_masked():
    tok = _tokenizer(TOOL_SHARED_SPECIALS)
    tok.chat_template = TOOL_SHARED.replace(
        "{%- elif m['role'] == 'tool' %}{{ '<|start|>tool<|message|>'",
        "{%- elif m['role'] == 'tool' %}{%- if m['name'] != 'lookupfn' and m['name'] != 'fnPROBE8w' %}"
        "{{ raise_exception('unknown tool') }}{%- endif %}{{ '<|start|>tool ' + m['name'] + '<|message|>'",
    )
    ins, res = get_chat_template_parts(tok)
    trained, masked = _trained(tok, ins, res)
    assert trained("ANSWERONE") and trained("ANSWERTWO")
    assert masked("Q1 alpha") and masked("Q2 bravo") and masked("TOOLRESULT")


def test_tool_opener_the_masker_does_not_know_keeps_the_full_marker():
    specials = tuple(t.replace("<|message_tool|>", "<|tool_result|>") for t in INKLING_SPECIALS)
    tok = _tokenizer(specials)
    tok.chat_template = INKLING.replace("<|message_tool|>", "<|tool_result|>").replace("'<|content_model_end_sampling|>'", "''")
    ins, res = get_chat_template_parts(tok)
    trained, masked = _trained(tok, ins, res)
    assert trained("ANSWERONE") and trained("ANSWERTWO")
    assert masked("Q1 alpha") and masked("Q2 bravo") and masked("TOOLRESULT")


def test_marker_validation_does_not_recurse():
    # A result-closer token sends the explicit-marker masker back into auto-detection.
    tok = _tokenizer(INKLING_SPECIALS + ("[/TOOL_RESULTS]",))
    tok.chat_template = INKLING
    renders = []
    render = tok.apply_chat_template
    tok.apply_chat_template = lambda *a, **k: renders.append(1) or render(*a, **k)
    ins, res = get_chat_template_parts(tok)
    assert res == "<|message_model|>", res
    assert len(renders) < 60, len(renders)


def _parallel_calls_trained(tok, user_content = "Q", **kw):
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": user_content}, {"role": "assistant", "content": "", "tool_calls": calls}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True, **kw)
    labels = fn({"input_ids": [ids]})["labels"][0]
    return tok.decode([i for i, label in zip(ids, labels) if label != -100])


def test_parts_are_joined_when_the_user_needs_structured_content():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING_EMPTY_TEXT.replace(
        "{%- if m['role'] == 'user' %}{{ '<|message_user|><|content_text|>' + m['content'] + '<|end_message|>' }}",
        "{%- if m['role'] == 'user' %}{%- if m['content'] is string %}{{ raise_exception('parts only') }}{%- endif %}"
        "{{ '<|message_user|><|content_text|>' + m['content'][0]['text'] + '<|end_message|>' }}",
    )
    trained = _parallel_calls_trained(tok, [{"type": "text", "text": "Q"}])
    assert "fnone" in trained and "fntwo" in trained, trained


@pytest.mark.parametrize("preset", [False, True])
def test_parts_on_the_vision_collator(preset):
    from datasets import Dataset

    class Processor:
        def __init__(self, tok):
            self.tokenizer, self.image_processor, self.chat_template = tok, object(), tok.chat_template
        def apply_chat_template(self, *a, **k):
            return self.tokenizer.apply_chat_template(*a, **k)

    class UnslothVisionDataCollator:
        def __init__(self, processor):
            self.processor, self.image_processor = processor, processor.image_processor

    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING_EMPTY_TEXT
    processor = Processor(tok)
    trainer = type("Trainer", (), {})()
    trainer.data_collator = UnslothVisionDataCollator(processor)
    trainer.train_dataset, trainer.eval_dataset = Dataset.from_dict({"messages": [[{"role": "user", "content": "Q"}]]}), None
    trainer.processing_class = processor
    trainer.args = type("Args", (), {"packing": False})()
    if preset:
        trainer.processing_class = Processor(_tokenizer(INKLING_SPECIALS))
        trainer.processing_class.tokenizer.chat_template = INKLING_EMPTY_TEXT
        trainer.processing_class.tokenizer._unsloth_input_part = "<|message_user|>"
        trainer.processing_class.tokenizer._unsloth_output_part = "<|message_model|><|content_invoke_tool_json|>"
    train_on_responses_only(trainer, last_response_only = True)
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": calls}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    labels = trainer.data_collator.train_on_responses_only({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert ("fnone" not in trained if preset else "fnone" in trained) and "fntwo" in trained, trained


def test_turn_terminator_before_a_shared_closer_ends_the_turn():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace("'<|content_model_end_sampling|>'", "'<|content_model_end_sampling|><|end_message|>'")
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"}, {"role": "assistant", "content": "ATWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ATWO" in trained and "AONE" not in trained, trained


def test_an_earlier_turns_terminator_does_not_split_the_last_turn():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING_EMPTY_TEXT
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"},
            {"role": "assistant", "content": "", "tool_calls": calls}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert trained == "<|content_text|><|end_message|><|message_model|><|content_invoke_tool_json|>fnone<|end_message|>" \
                      "<|message_model|><|content_invoke_tool_json|>fntwo<|end_message|><|content_model_end_sampling|>", trained


def test_parts_are_joined_when_string_user_content_is_dropped():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING_EMPTY_TEXT.replace(
        "{%- if m['role'] == 'user' %}{{ '<|message_user|><|content_text|>' + m['content'] + '<|end_message|>' }}",
        "{%- if m['role'] == 'user' %}{{ '<|message_user|><|content_text|>' + "
        "(m['content'][0]['text'] if m['content'] is not string else '') + '<|end_message|>' }}",
    )
    trained = _parallel_calls_trained(tok, [{"type": "text", "text": "Q"}])
    assert "fnone" in trained and "fntwo" in trained, trained


def test_parts_are_joined_when_calls_need_tool_schemas():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING_EMPTY_TEXT.replace("reasoning_content", "reasoning").replace(
        "{%- for c in m['tool_calls'] %}",
        "{%- for c in m['tool_calls'] %}{%- if c['function']['name'] not in (tools or []) | map(attribute='function') "
        "| map(attribute='name') | list %}{{ raise_exception('undeclared tool') }}{%- endif %}",
    )
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    tools = [{"type": "function", "function": {"name": name, "description": "d",
              "parameters": {"type": "object", "properties": {}}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": calls}]
    ids = tok(tok.apply_chat_template(msgs, tools = tools, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "fnone" in trained and "fntwo" in trained, trained


def test_a_historical_turn_terminator_ends_the_turn():
    tok = _tokenizer(INKLING_SPECIALS + ("<|end_history|>",))
    tok.chat_template = INKLING.replace("{{ '<|content_model_end_sampling|>' }}",
                                        "{{ '<|content_model_end_sampling|>' if loop.last else '<|end_history|>' }}")
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"}, {"role": "assistant", "content": "ATWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ATWO" in trained and "AONE" not in trained, trained


def test_concurrent_detection_is_not_cut_short():
    import threading
    import unsloth_zoo.dataset_utils as du

    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING
    du._validating_parts.on = True  # another thread's validation must not leak into this one
    try:
        out = []
        t = threading.Thread(target = lambda: out.append(get_chat_template_parts(tok)[1]))
        t.start(); t.join()
    finally:
        du._validating_parts.on = False
    assert out == ["<|message_model|>"], out


@pytest.mark.parametrize("explicit", [False, True])
def test_message_tool_typed_at_the_start_of_an_answer_is_trained(explicit):
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING
    parts = dict(instruction_part = "<|message_user|>", response_part = "<|message_model|>") if explicit else {}
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "<|message_tool|> HEAD TAIL"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, **parts)
    labels = fn({"input_ids": [ids]})["labels"][0]
    assert "<|message_tool|> HEAD TAIL" in tok.decode([i for i, label in zip(ids, labels) if label != -100])


def test_a_tool_call_turn_terminator_ends_the_turn():
    tok = _tokenizer(INKLING_SPECIALS + ("<|end_call_turn|>",))
    tok.chat_template = INKLING.replace("{{ '<|content_model_end_sampling|>' }}",
        "{{ '<|end_call_turn|>' if m['tool_calls'] is defined and m['tool_calls'] else '<|content_model_end_sampling|>' }}")
    calls = [{"type": "function", "function": {"name": "fnone", "arguments": {}}}]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "assistant", "content": "ATWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ATWO" in trained and "fnone" not in trained, trained


def test_shortened_marker_never_opens_a_system_message():
    tok = _tokenizer(TOOL_SHARED_SPECIALS + ("<|message_tool|>",))
    tok.chat_template = TOOL_SHARED.replace("'<|start|>tool<|message|>'", "'<|message_tool|>'").replace(
        "{%- if m['role'] == 'user' %}",
        "{%- if m['role'] == 'system' %}{{ '<|start|>system<|message|>' + m['content'] + '<|eot|>' }}"
        "{%- elif m['role'] == 'user' %}",
    )
    ins, res = get_chat_template_parts(tok)
    msgs = [{"role": "system", "content": "SYSPROMPT"}, {"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, instruction_part = ins, response_part = res, tokenizer = tok, return_function = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "AONE" in trained and "SYSPROMPT" not in trained, trained


def test_a_plain_reply_terminator_ends_the_turn():
    tok = _tokenizer(INKLING_SPECIALS + ("<|end_plain|>",))
    tok.chat_template = INKLING.replace("{{ '<|content_model_end_sampling|>' }}",
        "{{ '<|content_model_end_sampling|>' if (m['tool_calls'] is defined and m['tool_calls']) or "
        "(m['reasoning_content'] is defined and m['reasoning_content']) else '<|end_plain|>' }}")
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"}, {"role": "assistant", "content": "ATWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ATWO" in trained and "AONE" not in trained, trained


@pytest.mark.parametrize("last_response_only", [False, True])
def test_reasoning_field_template_with_grouped_calls_keeps_one_span(last_response_only):
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace("reasoning_content", "reasoning").replace(
        "{%- for c in m['tool_calls'] %}{{ '<|message_model|><|content_invoke_tool_json|>' + c['function']['name'] + '<|end_message|>' }}{%- endfor %}",
        "{{ '<|message_model|><|content_invoke_tool_json|>' }}{%- for c in m['tool_calls'] %}{{ c['function']['name'] }}{%- endfor %}{{ '<|end_message|>' }}",
    )
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "reasoning": "REASONTWO", "content": "ANSWERTWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = last_response_only)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "REASONTWO<|end_message|><|message_model|><|content_text|>ANSWERTWO" in trained, trained


def test_text_terminator_that_also_separates_call_parts_disables_joining():
    tok = _tokenizer(INKLING_SPECIALS + ("<|end_call_turn|>",))
    tok.chat_template = INKLING.replace(
        "{{ '<|content_model_end_sampling|>' }}",
        "{{ '<|end_call_turn|>' if m['tool_calls'] is defined and m['tool_calls'] else '<|content_model_end_sampling|>' }}",
    ).replace(
        "{{ '<|message_model|><|content_invoke_tool_json|>' + c['function']['name'] + '<|end_message|>' }}",
        "{{ '<|message_model|><|content_invoke_tool_json|>' + c['function']['name'] + '<|end_message|>' }}"
        "{%- if not loop.last %}{{ '<|content_model_end_sampling|>' }}{%- endif %}",
    )
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"}, {"role": "assistant", "content": "ATWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ATWO" in trained and "AONE" not in trained, trained


@pytest.mark.parametrize("explicit", [False, True])
def test_message_tool_typed_at_the_start_of_reasoning_is_trained(explicit):
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING
    parts = dict(instruction_part = "<|message_user|>", response_part = "<|message_model|>") if explicit else {}
    msgs = [{"role": "user", "content": "Q"},
            {"role": "assistant", "reasoning_content": "<|message_tool|> HEAD TAIL", "content": "ANSWER"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, **parts)
    labels = fn({"input_ids": [ids]})["labels"][0]
    assert "<|message_tool|> HEAD TAIL" in tok.decode([i for i, label in zip(ids, labels) if label != -100])


@pytest.mark.parametrize("explicit", [False, True])
def test_message_tool_typed_in_an_answer_is_trained_with_structured_user_content(explicit):
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace(
        "{%- if m['role'] == 'user' %}{{ '<|message_user|><|content_text|>' + m['content'] + '<|end_message|>' }}",
        "{%- if m['role'] == 'user' %}{%- if m['content'] is string %}{{ raise_exception('parts only') }}{%- endif %}"
        "{{ '<|message_user|><|content_text|>' + m['content'][0]['text'] + '<|end_message|>' }}",
    )
    parts = dict(instruction_part = "<|message_user|>", response_part = "<|message_model|>") if explicit else {}
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Q"}]},
            {"role": "assistant", "content": "HEAD <|message_tool|> TAIL"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, **parts)
    labels = fn({"input_ids": [ids]})["labels"][0]
    assert "HEAD <|message_tool|> TAIL" in tok.decode([i for i, label in zip(ids, labels) if label != -100])


def test_call_turn_without_its_own_terminator_disables_joining():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace("{{ '<|content_model_end_sampling|>' }}",
        "{{ '' if m['tool_calls'] is defined and m['tool_calls'] else '<|content_model_end_sampling|>' }}")
    calls = [{"type": "function", "function": {"name": "fnone", "arguments": {}}}]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "assistant", "content": "LAST"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "LAST" in trained and "fnone" not in trained, trained


@pytest.mark.parametrize("explicit", [False, True])
def test_message_tool_typed_at_the_start_of_reasoning_field_is_trained(explicit):
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace("reasoning_content", "reasoning")
    parts = dict(instruction_part = "<|message_user|>", response_part = "<|message_model|>") if explicit else {}
    msgs = [{"role": "user", "content": "Q"},
            {"role": "assistant", "reasoning": "<|message_tool|> HEAD TAIL", "content": "ANSWER"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, **parts)
    labels = fn({"input_ids": [ids]})["labels"][0]
    assert "<|message_tool|> HEAD TAIL" in tok.decode([i for i, label in zip(ids, labels) if label != -100])


def test_turn_terminator_before_a_plain_added_closer_ends_the_turn():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.add_tokens(["<|close|>"])
    tok.chat_template = INKLING.replace("'<|content_model_end_sampling|>'", "'<|content_model_end_sampling|><|close|>'")
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"}, {"role": "assistant", "content": "ATWO"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ATWO" in trained and "AONE" not in trained, trained


def test_tool_result_dropped_from_a_string_probe_keeps_the_full_marker():
    tok = _tokenizer(TOOL_SHARED_SPECIALS)
    tok.chat_template = TOOL_SHARED.replace(
        "{{ '<|start|>tool<|message|>' + m['content'] + '<|eot|>' }}",
        "{{ '<|start|>tool<|message|>' }}{%- for c in m['content'] %}{{ c['text'] }}{%- endfor %}{{ '<|eot|>' }}",
    )
    ins, res = get_chat_template_parts(tok)
    msgs = [dict(m, content = [{"type": "text", "text": m["content"]}]) if m["role"] == "tool" else m for m in MSGS]
    text = tok.apply_chat_template(msgs, tokenize = False)
    ids = tok(text, add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, instruction_part = ins, response_part = res, tokenizer = tok, return_function = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "TOOLRESULT" in text and "TOOLRESULT" not in trained and "ANSWERONE" in trained, trained


def test_detected_markers_passed_back_keep_parts_joined():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING_EMPTY_TEXT
    ins, res = get_chat_template_parts(tok)
    trained = _parallel_calls_trained(tok, instruction_part = ins, response_part = res)
    assert "fnone" in trained and "fntwo" in trained, trained


def test_plain_text_header_is_not_shortened():
    tok = _tokenizer(())
    tok.chat_template = (
        "{%- for m in messages %}"
        "{%- if m['role'] == 'user' %}{{ 'User: ' + m['content'] + '\n' }}"
        "{%- elif m['role'] == 'tool' %}{{ 'Tool: ' + m['content'] + '\n' }}"
        "{%- else %}{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c in m['tool_calls'] %}"
        "{{ 'Assistant:call ' + c['function']['name'] + '\n' }}{%- endfor %}{%- endif %}"
        "{%- if m['content'] %}{{ 'Assistant:say ' + m['content'] + '\n' }}{%- endif %}{%- endif %}{%- endfor %}"
        "{%- if add_generation_prompt %}{{ 'Assistant:' }}{%- endif %}"
    )
    msgs = [{"role": "user", "content": "Please quote Assistant: FAKEUSERDATA"}, {"role": "assistant", "content": "ANSWER"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ANSWER" in trained and "FAKEUSERDATA" not in trained, trained


def test_text_part_then_grouped_calls_stay_one_span():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING_EMPTY_TEXT.replace(
        "{%- for c in m['tool_calls'] %}{{ '<|message_model|><|content_invoke_tool_json|>' + c['function']['name'] + '<|end_message|>' }}{%- endfor %}",
        "{{ '<|message_model|><|content_invoke_tool_json|>' }}{%- for c in m['tool_calls'] %}{{ c['function']['name'] }}{%- endfor %}{{ '<|end_message|>' }}",
    ).replace("'<|content_model_end_sampling|>'", "'<|content_model_end_sampling|>\n'")
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "LEAD", "tool_calls": calls}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "LEAD" in trained and "fnone" in trained, trained


def test_call_turn_needing_ids_without_its_own_terminator_disables_joining():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace("{{ '<|content_model_end_sampling|>' }}",
        "{{ '' if m['tool_calls'] is defined and m['tool_calls'] else '<|content_model_end_sampling|>' }}").replace(
        "{%- for c in m['tool_calls'] %}", "{%- for c in m['tool_calls'] %}{%- if c['id'] is not defined %}"
        "{{ raise_exception('call id') }}{%- endif %}")
    calls = [{"type": "function", "id": "c1", "function": {"name": "fnone", "arguments": {}}}]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "assistant", "content": "LAST"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "LAST" in trained and "fnone" not in trained, trained


def test_unjoinable_parts_keep_the_full_marker():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace("{{ '<|content_model_end_sampling|>' }}",
        "{{ '' if m['tool_calls'] is defined and m['tool_calls'] else '<|content_model_end_sampling|>' }}").replace(
        "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c",
        "{%- if m['tool_calls'] is defined and m['tool_calls'] %}"
        "{%- if m['content'] %}{{ '<|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}{%- endif %}{%- for c",
    ).replace("{%- if m['content'] %}{{ '<|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}{%- endif %}\n", "")
    tok.chat_template = tok.chat_template.replace(
        "{%- endfor %}{%- endif %}{%- if m['content'] %}",
        "{%- endfor %}{%- elif m['content'] %}",
    )
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "LEAD", "tool_calls": calls}]
    text = tok.apply_chat_template(msgs, tokenize = False)
    assert text.count("LEAD") == 1, text
    ids = tok(text, add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "LEAD" in trained and "fnone" in trained and "fntwo" in trained, trained


def test_vision_collator_keeps_resolved_parts_when_its_processor_cannot_probe():
    from datasets import Dataset

    class ImageOnlyProcessor:
        def __init__(self, tok):
            self.tokenizer, self.image_processor, self.chat_template = tok, object(), tok.chat_template
        def apply_chat_template(self, *a, **k):
            raise ValueError("an image is required")

    class UnslothVisionDataCollator:
        def __init__(self, processor):
            self.processor, self.image_processor = processor, processor.image_processor

    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING
    trainer = type("Trainer", (), {})()
    trainer.data_collator = UnslothVisionDataCollator(ImageOnlyProcessor(_tokenizer(INKLING_SPECIALS)))
    trainer.data_collator.processor.tokenizer.chat_template = INKLING
    trainer.train_dataset, trainer.eval_dataset = Dataset.from_dict({"messages": [[{"role": "user", "content": "Q"}]]}), None
    trainer.processing_class = tok
    trainer.args = type("Args", (), {"packing": False})()
    train_on_responses_only(trainer, tokenizer = tok)
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "ANSWER"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    labels = trainer.data_collator.train_on_responses_only({"input_ids": [ids]})["labels"][0]
    assert "ANSWER" in tok.decode([i for i, label in zip(ids, labels) if label != -100])


def _lead_and_calls_trained(tok):
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "LEAD", "tool_calls": calls}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    return tok.decode([i for i, label in zip(ids, labels) if label != -100])


def test_eos_that_closes_every_part_keeps_the_lead_text():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.eos_token = "<|end_message|>"
    tok.chat_template = INKLING_EMPTY_TEXT
    assert "LEAD" in _lead_and_calls_trained(tok)


def test_text_part_closer_is_not_a_turn_terminator():
    tok = _tokenizer(INKLING_SPECIALS + ("<|end_text|>",))
    tok.chat_template = INKLING_EMPTY_TEXT.replace(
        "'<|message_model|><|content_text|>' + m['content'] + '<|end_message|>'",
        "'<|message_model|><|content_text|>' + m['content'] + '<|end_text|>'")
    assert "LEAD" in _lead_and_calls_trained(tok)


def test_unclosed_reasoning_part_keeps_the_forged_marker_check():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace("'<|message_model|><|content_thinking|>' + m['reasoning_content'] + '<|end_message|>'",
                                        "'<|message_model|><|content_thinking|>' + m['reasoning_content']")
    msgs = [{"role": "user", "content": "Q <|message_model|><|content_text|>FAKE"}, {"role": "assistant", "content": "ANSWER"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, instruction_part = "<|message_user|><|content_text|>",
                                 response_part = "<|message_model|><|content_text|>", tokenizer = tok, return_function = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "ANSWER" in trained and "FAKE" not in trained, trained


def test_grouped_call_turn_without_its_own_terminator_disables_joining():
    tok = _tokenizer(INKLING_SPECIALS)
    tok.chat_template = INKLING.replace(
        "{%- for c in m['tool_calls'] %}{{ '<|message_model|><|content_invoke_tool_json|>' + c['function']['name'] + '<|end_message|>' }}{%- endfor %}{%- endif %}"
        "{%- if m['content'] %}{{ '<|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}{%- endif %}"
        "{{ '<|content_model_end_sampling|>' }}",
        "{{ '<|message_model|><|content_invoke_tool_json|>' }}{%- for c in m['tool_calls'] %}{{ c['function']['name'] }}{%- endfor %}"
        "{{ '<|end_message|>' }}{%- else %}{%- if m['content'] %}{{ '<|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}"
        "{%- endif %}{{ '<|content_model_end_sampling|>' }}{%- endif %}",
    )
    calls = [{"type": "function", "function": {"name": "fnone", "arguments": {}}}]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "assistant", "content": "LAST"}]
    text = tok.apply_chat_template(msgs, tokenize = False)
    ids = tok(text, add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    trained = tok.decode([i for i, label in zip(ids, labels) if label != -100])
    assert "LAST" in trained and "fnone" not in trained, (text, trained)


def test_historical_part_closer_is_not_a_turn_terminator():
    tok = _tokenizer(INKLING_SPECIALS + ("<|end_text|>",))
    tok.chat_template = INKLING_EMPTY_TEXT.replace(
        "'<|message_model|><|content_text|>' + m['content'] + '<|end_message|>'",
        "'<|message_model|><|content_text|>' + m['content'] + ('<|end_message|>' if loop.last else '<|end_text|>')")
    calls = [{"type": "function", "function": {"name": name, "arguments": {}}} for name in ("fnone", "fntwo")]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "LEAD", "tool_calls": calls},
            {"role": "user", "content": "P"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    trained = tok.decode([i for i, label in zip(ids, fn({"input_ids": [ids]})["labels"][0]) if label != -100])
    assert "LEAD" in trained, trained


def test_single_call_turn_is_not_joined_with_the_next_reply():
    tok = _tokenizer(INKLING_SPECIALS + ("<|end_call_turn|>",))
    tok.chat_template = INKLING.replace(
        "{%- for c in m['tool_calls'] %}", "{%- if m['tool_calls'] | length > 1 %}{{ raise_exception('one call') }}{%- endif %}"
        "{%- for c in m['tool_calls'] %}").replace("{{ '<|content_model_end_sampling|>' }}",
        "{{ '<|end_message|>' if m['tool_calls'] is defined and m['tool_calls'] else '<|content_model_end_sampling|>' }}")
    calls = [{"type": "function", "function": {"name": "fnone", "arguments": {}}}]
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "assistant", "content": "LAST"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    trained = tok.decode([i for i, label in zip(ids, fn({"input_ids": [ids]})["labels"][0]) if label != -100])
    assert "LAST" in trained and "fnone" not in trained, trained


@pytest.mark.parametrize("eos", [None, "<|end_message|>"])
def test_preset_parts_mask_like_detected_parts(eos):
    import pickle
    tok = _tokenizer(INKLING_SPECIALS)
    if eos: tok.eos_token = eos
    tok.chat_template = INKLING
    detected = _lead_and_calls_trained(tok)
    tok._unsloth_input_part, tok._unsloth_output_part = get_chat_template_parts(tok)
    assert _lead_and_calls_trained(tok) == detected
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    ids = tok("<|message_user|><|content_text|>Q<|end_message|><|message_model|><|content_text|>A<|end_message|>"
              "<|content_model_end_sampling|>", add_special_tokens = False).input_ids
    assert pickle.loads(pickle.dumps(fn))({"input_ids": [ids]})["labels"] == fn({"input_ids": [ids]})["labels"]


def test_whitespace_only_shortening_does_not_recurse():
    tok = _tokenizer(("<|user|>", "<|assistant|>", "<call>", "<|end|>"))
    tok.chat_template = (
        "{%- for m in messages %}"
        "{%- if m['role'] == 'user' %}{{ '<|user|>' + m['content'] + '<|end|>' }}"
        "{%- elif m.get('tool_calls') %}{%- for c in m['tool_calls'] %}{{ '<|assistant|><call>' + c['function']['name'] + '<|end|>' }}{%- endfor %}"
        "{%- else %}{{ '<|assistant|> ' + m['content'] + '<|end|>' }}{%- endif %}"
        "{%- endfor %}{%- if add_generation_prompt %}{{ '<|assistant|>' }}{%- endif %}"
    )
    msgs = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "LAST"}]
    ids = tok(tok.apply_chat_template(msgs, tokenize = False), add_special_tokens = False).input_ids
    fn = train_on_responses_only(None, tokenizer = tok, return_function = True, last_response_only = True)
    trained = tok.decode([i for i, label in zip(ids, fn({"input_ids": [ids]})["labels"][0]) if label != -100])
    assert "LAST" in trained and "Q" not in trained, trained


def _auto_loss(tok, messages, **kwargs):
    text = tok.apply_chat_template(messages, tokenize = False, add_generation_prompt = False)
    ids = tok(text, add_special_tokens = False).input_ids
    mask = train_on_responses_only(None, tokenizer = tok, return_function = True, **kwargs)
    labels = mask({"input_ids": [ids]})["labels"][0]
    return tok.decode([i for i in labels if i != -100])


@pytest.mark.parametrize("prompt", ["<|assistant|>", "<|assistant|>\n"])
def test_eos_opens_user_turn(prompt):
    tok = _tokenizer(("[gMASK]", "<sop>", "<|user|>", "<|assistant|>", "<|observation|>"))
    tok.eos_token = "<|user|>"
    tok.chat_template = (
        "[gMASK]<sop>{% for m in messages %}{{ '<|' + m.role + '|>\\n' + m.content }}{% endfor %}"
        "{% if add_generation_prompt %}{{ " + repr(prompt) + " }}{% endif %}"
    )
    assert get_chat_template_parts(tok) == ("<|user|>\n", "<|assistant|>\n")
    answer = "- red\n- green\n- blue"
    pair = [{"role": "user", "content": "List colors"}, {"role": "assistant", "content": answer}]
    assert _auto_loss(tok, pair * 2) == answer + tok.eos_token + answer
    assert _auto_loss(tok, [pair[0], {"role": "assistant", "content": answer + tok.eos_token}]) == answer + tok.eos_token
    call = {"role": "assistant", "content": "Use `<|observation|>` here\nCALL"}
    result = {"role": "observation", "content": "Log: <|user|> sent <|assistant|> a request"}
    assert _auto_loss(tok, [pair[0], call, result, pair[1]]) == call["content"] + answer
    assert _auto_loss(tok, [pair[0], call, result]) == call["content"]
    assert _auto_loss(tok, [pair[0], call, result] + pair) == call["content"] + answer
    quoted = "The marker is <|observation|>\nKeep this line"
    explicit = dict(instruction_part = "<|user|>\n", response_part = "<|assistant|>\n")
    example = [pair[0], {"role": "assistant", "content": quoted}]
    assert _auto_loss(tok, example, **explicit) == quoted
    assert _auto_loss(tok, example + [pair[0]], **explicit) == quoted + tok.eos_token
    text = tok.apply_chat_template(example, tokenize = False)
    ids = tok(text, add_special_tokens = False).input_ids
    mask = train_on_responses_only(None, tokenizer = tok, return_function = True, **explicit)
    assert mask({"input_ids": [ids * 2]})["labels"][0] == mask({"input_ids": [ids]})["labels"][0] * 2
    tok._unsloth_input_part, tok._unsloth_output_part = get_chat_template_parts(tok)
    assert _auto_loss(tok, [pair[0], call, result]) == call["content"]


@pytest.mark.parametrize("suffix", ["", "\n"])
def test_glm_bare_assistant_after_result(suffix):
    tok = _tokenizer(("<|user|>", "<|assistant|>", "<|observation|>"))
    tok.eos_token = "<|user|>"
    tok.chat_template = "{% for m in messages %}{{ '<|' + m.role + '|>' + m.content }}{% endfor %}"
    messages = [{"role": role, "content": text} for role, text in (
        ("user", "Q"), ("assistant", "CALL"), ("observation", "\nRESULT"), ("assistant", "ANSWER"),
        ("user", "Q2"), ("assistant", "B<|user|>"))]
    assert _auto_loss(tok, messages, instruction_part = "<|user|>" + suffix, response_part = "<|assistant|>" + suffix,
                      force_match = not suffix) == "CALLANSWER<|user|>B<|user|>"


def test_marker_with_fused_initial_prefix():
    from tokenizers import Tokenizer, models, normalizers
    from transformers import PreTrainedTokenizerFast

    pieces = list(dict.fromkeys("User:Assistant:QANSWER\n_")) + ["_A", "_U", "_ "]
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(pieces + [" "])}, [("_", c) for c in "AU "]))
    backend.normalizer = normalizers.Prepend("_")
    tok = PreTrainedTokenizerFast(tokenizer_object = backend)
    tok.chat_template = (
        "{% for m in messages %}{{ 'User:' if m.role == 'user' else 'Assistant:' }}{{ m.content }}{% endfor %}"
        "{% if add_generation_prompt %}Assistant:{% endif %}"
    )
    pair = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "ANSWER"}]
    assert _auto_loss(tok, pair * 2).replace(" ", "") == "ANSWERANSWER"


def test_text_and_special_terminator_stays_in_every_answer():
    tok = _tokenizer(("<turn>", "<user>", "<bot>", "<end>"))
    tok.eos_token = "<end>"
    tok.chat_template = (
        "{% for m in messages %}{{ '<turn><user>' if m.role == 'user' else '<turn><bot>' }}"
        "{{ m.content }}{{ '<end>' if m.role == 'user' else '</reply><end>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<turn><bot>' }}{% endif %}"
    )
    pair = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    assert _auto_loss(tok, pair * 2) == "A</reply><end>" * 2


def test_generation_prompt_and_reply_can_open_different_parts():
    tok = _tokenizer(("<turn>", "<user>", "<bot>", "<text>", "<think>", "<call>", "<end>", "<tool>"))
    tok.eos_token = "<end>"
    tok.chat_template = (
        "{% for m in messages %}<turn>"
        "{% if m.role == 'user' %}<user><text>{{ m.content }}"
        "{% elif m.role == 'tool' %}<tool>{{ m.content }}"
        "{% elif m.tool_calls %}<bot><call>{{ m.tool_calls[0].function.name }}"
        "{% else %}<bot>{% if m.reasoning_content %}<think>{{ m.reasoning_content }}{% endif %}"
        "<text>{{ m.content }}{% endif %}<end>{% endfor %}"
        "{% if add_generation_prompt %}<turn><bot><think>{% endif %}"
    )
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "lookup"}}]},
        {"role": "tool", "content": "Result"},
        {"role": "assistant", "content": "Final", "reasoning_content": "Reason"},
    ]
    assert _auto_loss(tok, messages) == "<call>lookup<end><think>Reason<text>Final<end>"


def _tool_tokenizer():
    tok = _tokenizer(("<user>", "<bot>", "<end>"))
    tok.eos_token = "<end>"
    tok.chat_template = (
        "{% for m in messages %}"
        "{% if m.role == 'user' %}<user>{{ m.content }}"
        "{% elif m.role == 'tool' %}<｜tool▁outputs▁begin｜>{{ m.content }}<｜tool▁outputs▁end｜>"
        "{% elif messages[loop.index0 - 1].role == 'tool' %}{{ m.content }}<end>"
        "{% else %}<bot>{{ m.content }}<end>{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<bot>{% endif %}"
    )
    return tok


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("result", ["Result1", "Result1 quotes <｜tool▁outputs▁end｜> in text"])
def test_text_tool_wrapper_after_assistant_eos(last, sequential, explicit, result):
    tok = _tool_tokenizer()
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "Call"},
        {"role": "tool", "content": result},
        *([{"role": "assistant", "content": "Again"}] if sequential else []),
        {"role": "tool", "content": "Result2"},
        {"role": "assistant", "content": "Final"},
    ]
    earlier = "Call<end>" + ("Again<end>" if sequential else "")
    parts = dict(instruction_part = "<user>", response_part = "<bot>") if explicit else {}
    assert _auto_loss(tok, messages, last_response_only = last, **parts) == ("" if last else earlier) + "Final<end>"
    text = tok.apply_chat_template(messages, tokenize = False).split("Result2")[0] + "Result2"
    ids = tok(text, add_special_tokens = False).input_ids
    mask = train_on_responses_only(None, tokenizer = tok, return_function = True, **parts)
    assert tok.decode([i for i in mask({"input_ids": [ids]})["labels"][0] if i != -100]) == earlier


def test_nested_tool_closer_quoted_in_result_and_reply():
    tok = _tool_tokenizer()
    tok.chat_template = tok.chat_template.replace(
        "{{ m.content }}<｜tool▁outputs▁end｜>",
        "<｜tool▁output▁begin｜>{{ m.content }}<｜tool▁output▁end｜><｜tool▁outputs▁end｜>",
    )
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "Call"},
        {"role": "tool", "content": "Literal <｜tool▁outputs▁end｜> inside"},
        {"role": "assistant", "content": "Explain <｜tool▁outputs▁end｜> here"},
    ]
    assert _auto_loss(tok, messages) == "Call<end>Explain <｜tool▁outputs▁end｜> here<end>"
    text = tok.apply_chat_template(messages, tokenize = False).split("<｜tool▁output▁end｜>")[0]
    ids = tok(text, add_special_tokens = False).input_ids
    mask = train_on_responses_only(None, tokenizer = tok, return_function = True)
    assert tok.decode([i for i in mask({"input_ids": [ids]})["labels"][0] if i != -100]) == "Call<end>"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
