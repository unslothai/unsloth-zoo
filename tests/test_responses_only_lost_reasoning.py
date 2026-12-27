# SPDX-License-Identifier: AGPL-3.0-only

"""Chat templates drop the reasoning of earlier answers. Training on what is left teaches the model not to reason."""

from types import SimpleNamespace

import pytest

from unsloth_zoo.dataset_utils import train_on_responses_only

# Like Qwen3 and GLM-4.5 (<think>, only after the last question) and Gemma 4 (a channel).
THINK = (
    "{%- set ns = namespace(last = 0) %}"
    "{%- for m in messages %}{%- if m.role == 'user' and '<tool_response>' not in m.content %}{%- set ns.last = loop.index0 %}{%- endif %}{%- endfor %}"
    "{%- for m in messages %}"
    "{%- if m.role != 'assistant' %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}"
    "{%- else %}{%- set text, why = m.content, m.reasoning_content or '' %}"
    "{%- if '</think>' in text %}"
    "{%- set why = text.split('</think>')[0].split('<think>')[-1].strip() %}{%- set text = text.split('</think>')[-1].lstrip() %}{%- endif %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{%- if why and loop.index0 > ns.last %}{{ '<think>\n' + why + '\n</think>\n\n' }}{%- else %}EMPTY{%- endif %}"
    "{{ text + '<|im_end|>\n' }}{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{%- endif %}"
)
QWEN3 = THINK.replace("EMPTY", "")
GLM = THINK.replace("EMPTY", "{{ '<think></think>\n' }}")
GEMMA4 = QWEN3.replace("<think>", "<|channel>thought").replace("\n</think>\n\n", "\n<channel|>")
KEEPS = QWEN3.replace("loop.index0 > ns.last", "true")
PREFILLS = QWEN3.replace("prompt %}{{ '<|im_start|>assistant\n", "prompt %}{{ '<|im_start|>assistant\n<think>\n")
QWQ = PREFILLS.replace("{%- if '</think>' in text %}", "{%- if '</think>' in text and not loop.last %}")
PREFILLS_EMPTY = GLM.replace("prompt %}{{ '<|im_start|>assistant\n", "prompt %}{{ '<|im_start|>assistant\n<think></think>\n")


def _tokenizer(template):
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(BPE({c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|channel>", "<channel|>"]
    return PreTrainedTokenizerFast(tokenizer_object = backend, additional_special_tokens = specials,
        eos_token = "<|im_end|>", chat_template = template)


def _user(text): return {"role": "user", "content": text}
def _answer(text, why = None, inline = False):
    if inline: return {"role": "assistant", "content": f"<think>{why}</think>{text}"}
    return {"role": "assistant", "content": text, **({"reasoning_content": why} if why else {})}


def _trained(template, *chats, packing = "bfd"):
    """The answers that are trained; several chats are packed into one row."""
    from itertools import groupby

    tokenizer = _tokenizer(template)
    documents = [tokenizer(tokenizer.apply_chat_template(chat, tokenize = False), add_special_tokens = False).input_ids for chat in chats]
    trainer = SimpleNamespace(args = SimpleNamespace(packing = len(chats) > 1, packing_strategy = packing))
    masker = train_on_responses_only(
        trainer, "<|im_start|>user\n", "<|im_start|>assistant\n", tokenizer = tokenizer, return_function = True)
    row = {"input_ids": [sum(documents, [])]}
    if packing == "bfd": row["seq_lengths"] = [[len(x) for x in documents]]
    groups = groupby(zip(row["input_ids"][0], masker(row)["labels"][0]), key = lambda pair: pair[1] != -100)
    return [tokenizer.decode([token for token, _ in group]).replace("<|im_end|>", "") for kept, group in groups if kept]


CHAT = [_user("Q1"), _answer("A1", "why1"), _user("Q2"), _answer("A2", "why2"), _user("Q3"), _answer("A3", "why3")]
INLINE = [_user("Q1"), _answer("A1", "why1", True), _user("Q2"), _answer("A2", "why2", True)]
DIRECT = [_user("Q1"), _answer("A1"), _user("Q2"), _answer("A2")]


@pytest.mark.parametrize("template, last", [
    (QWEN3, "<think>\nwhy3\n</think>\n\nA3"),
    (GLM, "<think>\nwhy3\n</think>\n\nA3"),
    (GEMMA4, "<|channel>thought\nwhy3\n<channel|>A3"),
    (PREFILLS, "<think>\nwhy3\n</think>\n\nA3"),
], ids = ["Qwen3", "GLM", "Gemma 4", "prompt opens it"])
def test_an_answer_that_lost_its_reasoning_is_not_trained(template, last):
    assert _trained(template, CHAT) == [last]


def test_reasoning_typed_into_the_content():
    assert _trained(QWEN3, INLINE) == ["<think>\nwhy2\n</think>\n\nA2"]
    assert _trained(QWQ, INLINE) == ["<think>why2</think>A2"]


@pytest.mark.parametrize("template, empty", [(QWEN3, ""), (GLM, "<think></think>\n")], ids = ["Qwen3", "GLM"])
def test_a_chat_without_reasoning_trains_every_answer(template, empty):
    assert _trained(template, DIRECT) == [empty + "A1", empty + "A2"]


def test_every_step_after_the_last_question_is_trained():
    tool = {"role": "tool", "content": "R"}
    chat = [_user("Q1"), _answer("C1", "w1"), tool, _answer("A1", "w2"), _user("Q2"), _answer("C2", "w3"), tool, _answer("A2")]
    assert _trained(QWEN3, chat) == ["<think>\nw3\n</think>\n\nC2", "A2"]


@pytest.mark.parametrize("result", [
    {"role": "tool", "content": "R"},
    _user("<tool_response>\nR\n</tool_response>"),
], ids = ["own role", "as a user turn"])
def test_calls_before_a_reasoned_answer_are_trained(result):
    chat = [_user("Q1"), _answer("A1", "w1"), _user("Q2"), _answer("C1"), result, _answer("C2"), result, _answer("A2", "w2")]
    assert _trained(QWEN3, chat) == ["C1", "C2", "<think>\nw2\n</think>\n\nA2"]


def test_packed_chats_are_judged_one_by_one():
    assert _trained(QWEN3, DIRECT, INLINE, DIRECT) == ["A1", "A2", "<think>\nwhy2\n</think>\n\nA2", "A1", "A2"]


def test_packing_that_hides_where_a_chat_starts_trains_every_answer():
    assert _trained(QWEN3, DIRECT, INLINE, packing = "wrapped") == ["A1", "A2", "A1", "<think>\nwhy2\n</think>\n\nA2"]


@pytest.mark.parametrize("template, earlier", [
    (KEEPS, "<think>\nwhy{}\n</think>\n\nA{}"),
    (PREFILLS_EMPTY, "<think></think>\nA{}"),
], ids = ["keeps the reasoning", "prompt turns it off"])
def test_templates_that_leave_no_wrong_lesson_train_every_answer(template, earlier):
    assert _trained(template, CHAT)[:2] == [earlier.replace("{}", str(i)) for i in (1, 2)]


@pytest.mark.parametrize("others, trained", [
    ([CHAT, CHAT], False),
    ([CHAT, CHAT, DIRECT], True),
    ([CHAT, CHAT, DIRECT[:2]], True),
    ([DIRECT, DIRECT], True),
], ids = ["they lost reasoning", "one did not", "one plain answer", "they never had any"])
def test_a_chat_cut_before_its_reasoning_is_judged_by_the_others(others, trained):
    tokenizer = _tokenizer(QWEN3)
    rows = [tokenizer(tokenizer.apply_chat_template(chat, tokenize = False), add_special_tokens = False).input_ids for chat in (*others, CHAT)]
    cut = rows[-1].index(tokenizer.convert_tokens_to_ids("<think>"))
    masker = train_on_responses_only(SimpleNamespace(args = SimpleNamespace(max_length = cut)),
        "<|im_start|>user\n", "<|im_start|>assistant\n", tokenizer = tokenizer, return_function = True)
    labels = masker({"input_ids": [*rows[:-1], rows[-1][:cut]]})["labels"]
    assert any(label != -100 for label in labels[-1]) == trained
    assert all(any(label != -100 for label in row) for row in labels[:-1])
