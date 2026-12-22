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

"""train_on_responses_only around tool turns: GLM <|observation|>, Mistral [/TOOL_RESULTS], gpt-oss tool calls, DeepSeek tool outputs."""

import re

import pytest

from unsloth_zoo.dataset_utils import train_on_responses_only


class _AddedToken:
    def __init__(self, content):
        self.content, self.special = content, True


class _Tokenizer:
    bos_token_id = None
    all_special_ids = ()

    def __init__(self, markers, eos = None):
        self.markers = {marker: i for i, marker in enumerate(markers, start = 1)}
        self.eos_token_id = self.markers.get(eos)
        self.added_tokens_decoder = {i: _AddedToken(marker) for marker, i in self.markers.items()}
        self.pattern = "|".join(map(re.escape, self.markers)) + "|(?s:.)"

    def __call__(self, text, add_special_tokens = False):
        ids = [self.markers.get(p) or 100 + ord(p) for p in re.findall(self.pattern, text)]
        return type("Encoding", (), {"input_ids": ids})()

    def convert_ids_to_tokens(self, ids):
        return str(ids)

    def decode(self, ids):
        names = {i: marker for marker, i in self.markers.items()}
        return "".join(names.get(i) or chr(i - 100) for i in ids)


def _trained(markers, text, instruction_part, response_part, eos = None, **kwargs):
    tokenizer = _Tokenizer(markers, eos)
    masker = train_on_responses_only(
        None, tokenizer = tokenizer, return_function = True,
        instruction_part = instruction_part, response_part = response_part, **kwargs,
    )
    input_ids = tokenizer(text).input_ids
    labels = masker({"input_ids": [input_ids]})["labels"][0]
    return tokenizer.decode([label for label in labels if label != -100])


def test_glm_observation_ends_the_assistant_span():
    markers = ("<|user|>", "<|assistant|>", "<|observation|>")
    text = "<|user|>Q<|assistant|>CALL<|observation|>RESULT<|assistant|>ANSWER<|user|>Q2<|assistant|>B"
    assert _trained(markers, text, "<|user|>", "<|assistant|>") == "CALLANSWERB"


def test_phi_tool_ends_the_assistant_span():
    markers = ("<|user|>", "<|assistant|>", "<|tool|>", "<|end|>")
    text = "<|user|>Q<|end|><|assistant|>CALL<|end|><|tool|>RESULT<|end|><|assistant|>ANSWER<|end|><|user|>Q2<|end|><|assistant|>B<|end|>"
    assert _trained(markers, text, "<|user|>", "<|assistant|>") == "CALL<|end|>ANSWER<|end|>B<|end|>"


@pytest.mark.parametrize("last_response_only, expected", [(False, "CALL</s>ANSWER</s>"), (True, "ANSWER</s>")])
def test_mistral_answer_after_tool_results_is_trained(last_response_only, expected):
    markers = ("[INST]", "[/INST]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "</s>")
    text = "[INST]Q[/INST]CALL</s>[TOOL_RESULTS]R1[/TOOL_RESULTS][TOOL_RESULTS]R2[/TOOL_RESULTS]ANSWER</s>[INST]Q2"
    assert _trained(
        markers, text, "[INST]", "[/INST]", eos = "</s>", last_response_only = last_response_only,
    ) == expected


DEEPSEEK = ("<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>", "<｜tool▁outputs▁begin｜>",
    "<｜tool▁output▁begin｜>", "<｜tool▁output▁end｜>", "<｜tool▁outputs▁end｜>")


@pytest.mark.parametrize("results", [
    "<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>R1<｜tool▁output▁end｜>\n"
    "<｜tool▁output▁begin｜>R2<｜tool▁output▁end｜><｜tool▁outputs▁end｜>",
    "<｜tool▁output▁begin｜>R1<｜tool▁output▁end｜><｜tool▁output▁begin｜>R2<｜tool▁output▁end｜>",
], ids = ["r1", "v3.1"])
@pytest.mark.parametrize("last_response_only", [False, True])
def test_deepseek_answer_after_tool_results_is_trained(results, last_response_only):
    user, assistant, eos = DEEPSEEK[:3]
    text = f"{user}Q{assistant}CALL{eos}{results}ANSWER{eos}{user}Q2"
    expected = f"ANSWER{eos}" if last_response_only else f"CALL{eos}ANSWER{eos}"
    assert _trained(
        DEEPSEEK, text, user, assistant, eos = eos, last_response_only = last_response_only,
    ) == expected


@pytest.mark.parametrize("last_response_only", [False, True])
def test_deepseek_r1_row_cut_inside_the_tool_results_trains_no_result_text(last_response_only):
    user, assistant, eos = DEEPSEEK[:3]
    text = (f"{user}Q{assistant}CALL{eos}<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>R1<｜tool▁output▁end｜>\n"
        "<｜tool▁output▁begin｜>R")
    assert _trained(
        DEEPSEEK, text, user, assistant, eos = eos, last_response_only = last_response_only,
    ) == f"CALL{eos}"


@pytest.mark.parametrize("template, expected", [
    ("<｜tool▁outputs▁end｜><｜tool▁output▁end｜>", ""), ("<｜tool▁output▁end｜>", "\nX<｜end▁of▁sentence｜>"),
], ids = ["r1", "v3.1"])
def test_deepseek_chunk_without_wrapper_markers_follows_the_template(monkeypatch, template, expected):
    monkeypatch.setattr(_Tokenizer, "chat_template", template, raising = False)
    user, assistant, eos = DEEPSEEK[:3]
    text = "R1<｜tool▁output▁end｜>\nX<｜end▁of▁sentence｜>"
    assert _trained(DEEPSEEK, text, user, assistant, eos = eos) == expected


@pytest.mark.parametrize("last_response_only", [False, True])
def test_explicit_response_marker_keeps_reasoning_after_a_tool_result_masked(last_response_only):
    user, assistant, eos = DEEPSEEK[:3]
    text = (f"{user}Q{assistant}</think>CALL{eos}<｜tool▁output▁begin｜>R<｜tool▁output▁end｜>"
        f"<think>why</think>ANSWER{eos}{user}Q2")
    expected = f"ANSWER{eos}" if last_response_only else f"CALL{eos}ANSWER{eos}"
    assert _trained(
        DEEPSEEK + ("</think>",), text, user, "</think>", eos = eos, last_response_only = last_response_only,
    ) == expected


@pytest.mark.parametrize("last_response_only", [False, True])
def test_deepseek_v3_results_after_an_unclosed_call_are_masked(monkeypatch, last_response_only):
    monkeypatch.setattr(_Tokenizer, "chat_template", "<｜tool▁outputs▁end｜>", raising = False)
    user, assistant, eos = DEEPSEEK[:3]
    text = (f"{user}Q{assistant}CALL<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>R<｜tool▁output▁end｜>"
        f"<｜tool▁outputs▁end｜>ANSWER{eos}{user}Q2")
    expected = f"ANSWER{eos}" if last_response_only else f"CALLANSWER{eos}"
    assert _trained(DEEPSEEK, text, user, assistant, eos = eos, last_response_only = last_response_only) == expected


def test_deepseek_r1_row_keeps_its_wrapper_under_a_v3_1_template(monkeypatch):
    monkeypatch.setattr(_Tokenizer, "chat_template", "<｜tool▁output▁end｜>", raising = False)
    user, assistant, eos = DEEPSEEK[:3]
    text = (f"{user}Q{assistant}CALL{eos}<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>R1<｜tool▁output▁end｜>\n"
        f"<｜tool▁output▁begin｜>R2<｜tool▁output▁end｜><｜tool▁outputs▁end｜>ANSWER{eos}")
    assert _trained(DEEPSEEK, text, user, assistant, eos = eos) == f"CALL{eos}ANSWER{eos}"


@pytest.mark.parametrize("response_part, expected", [
    ("<｜Assistant｜>", "<think>why"), ("</think>", ""),
])
def test_truncated_post_tool_reasoning_stays_behind_an_inner_response_marker(response_part, expected):
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("unsloth/DeepSeek-R1-0528")
    except Exception as e:  # offline runner
        pytest.skip(f"cannot load unsloth/DeepSeek-R1-0528: {e}")
    text = ("<｜User｜>Q<｜Assistant｜>CALL<｜end▁of▁sentence｜><｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>R"
        "<｜tool▁output▁end｜><｜tool▁outputs▁end｜><think>why")
    input_ids = tokenizer(text, add_special_tokens = False).input_ids
    labels = train_on_responses_only(
        None, tokenizer = tokenizer, return_function = True,
        instruction_part = "<｜User｜>", response_part = response_part,
    )({"input_ids": [input_ids]})["labels"][0]
    assert tokenizer.decode([label for label in labels if label != -100]).replace("CALL<｜end▁of▁sentence｜>", "") == expected


TOOLS = [{"type": "function", "function": {
    "name": "multiply", "description": "Multiply.",
    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
}}]
CALL = {"id": "abcdefghi", "type": "function", "function": {"name": "multiply", "arguments": {"a": 77, "b": 88}}}
TOOL_CHAT = [
    {"role": "user", "content": "USERQ"},
    {"role": "assistant", "content": "", "tool_calls": [CALL]},
    {"role": "tool", "tool_call_id": "abcdefghi", "name": "multiply", "content": "TOOLOUT_9137"},
    {"role": "assistant", "content": "FINALANS_5521"},
]


@pytest.mark.parametrize("repo, call_text", [
    ("unsloth/GLM-4.5-Air", "<arg_value>77</arg_value>"),
    ("unsloth/Mistral-Small-3.2-24B-Instruct-2506", '{"a": 77, "b": 88}'),
    ("unsloth/gpt-oss-20b", '{"a": 77, "b": 88}<|call|>'),
    ("unsloth/DeepSeek-V3.1", '{"a": 77, "b": 88}'),
    ("unsloth/DeepSeek-R1-0528", '{"a": 77, "b": 88}'),
])
def test_cached_tokenizer_tool_conversation(repo, call_text):
    transformers = pytest.importorskip("transformers")
    kwargs = {}
    if "Mistral" in repo:
        try:
            from mistral_common.protocol.instruct.validator import ValidationMode
            kwargs["mode"] = ValidationMode.finetuning
        except ImportError:
            kwargs["mode"] = "finetuning"
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(repo, **kwargs)
    except Exception as e:  # offline runner
        pytest.skip(f"cannot load {repo}: {e}")
    chat = TOOL_CHAT
    if "DeepSeek" in repo:  # these templates concatenate the arguments as a JSON string
        function = {"name": "multiply", "arguments": '{"a": 77, "b": 88}'}
        chat = [TOOL_CHAT[0], TOOL_CHAT[1] | {"tool_calls": [CALL | {"function": function}]}, *TOOL_CHAT[2:]]
    input_ids = tokenizer.apply_chat_template(chat, tools = TOOLS, tokenize = True, return_dict = False)
    labels = train_on_responses_only(None, tokenizer = tokenizer, return_function = True)(
        {"input_ids": [input_ids]}
    )["labels"][0]
    trained = tokenizer.decode([t for t, label in zip(input_ids, labels) if label != -100])
    assert call_text in trained and "FINALANS_5521" in trained, trained
    assert "TOOLOUT" not in trained and "USERQ" not in trained, trained


@pytest.mark.parametrize("tool_special", [True, False])
def test_phi_tool_typed_in_an_answer_is_trained(tool_special):
    from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(BPE({c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object = backend, eos_token = "<|endoftext|>",
        additional_special_tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"] + (["<|tool|>"] if tool_special else []),
    )
    if not tool_special: tok.add_tokens([AddedToken("<|tool|>", special = False, normalized = False)])
    tok.chat_template = (
        "{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] + '<|end|>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
    )
    fn = train_on_responses_only(None, "<|user|>", "<|assistant|>", tokenizer = tok, return_function = True)

    def trained(messages):
        ids = tok(tok.apply_chat_template(messages, tokenize = False), add_special_tokens = False).input_ids
        labels = fn({"input_ids": [ids]})["labels"][0]
        return tok.decode([i for i, label in zip(ids, labels) if label != -100])

    assert trained([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "See <|tool|> here. TAIL"}]) == \
        "See <|tool|> here. TAIL<|end|>"
    assert trained([
        {"role": "user", "content": "Q"}, {"role": "assistant", "content": "CALL"},
        {"role": "tool", "content": "RESULT"}, {"role": "assistant", "content": "ANSWER"},
    ]) == "CALL<|end|>ANSWER<|end|>"
    assert trained([
        {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A1"},
        {"role": "system", "content": "SYSNOTE <|tool|>DEFS<|/tool|>"},
        {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"},
    ]) == "A1<|end|>A2<|end|>"


def test_glm_system_after_a_reply_is_masked():
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(BPE({c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object = backend, eos_token = "<|endoftext|>",
        additional_special_tokens = ["[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"],
    )
    tok.chat_template = (
        "[gMASK]<sop>{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
    )
    fn = train_on_responses_only(None, "<|user|>", "<|assistant|>", tokenizer = tok, return_function = True)
    ids = tok(tok.apply_chat_template([
        {"role": "user", "content": "Q"}, {"role": "assistant", "content": "AONE"},
        {"role": "system", "content": "SYSTEXT"},
        {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "ATWO"},
    ], tokenize = False), add_special_tokens = False).input_ids
    labels = fn({"input_ids": [ids]})["labels"][0]
    assert tok.decode([i for i, label in zip(ids, labels) if label != -100]) == "AONEATWO"


@pytest.fixture
def native_tokenizer():
    from types import SimpleNamespace

    tokenizer = _Tokenizer(("[OTHER]",))
    tokenizer.tokenizer = SimpleNamespace(instruct_tokenizer = object())
    tokenizer.eos_token_id = 2
    tokenizer.all_special_tokens = ["</s>", "[INST]", "[/INST]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]"]
    tokenizer.all_special_ids = [2, 3, 4, 7, 8, 9]
    tokenizer.added_tokens_decoder = None
    return tokenizer


@pytest.mark.parametrize("last_response_only", [False, True])
def test_mistral_common_uses_native_chat_ids(native_tokenizer, last_response_only):
    tokenizer = native_tokenizer
    mask = train_on_responses_only(None, tokenizer = tokenizer, return_function = True, last_response_only = last_response_only)
    row = [3, 101, 4, 102, 2, 7, 103, 8, 104, 2]
    expected = [-100] * 8 + [104, 2]
    if not last_response_only:
        expected[3:5] = [102, 2]
    assert mask({"input_ids": [row]})["labels"] == [expected]


def test_native_exclusion_preserves_literal_text(native_tokenizer):
    literal = native_tokenizer("[TOOL_CALLS]").input_ids
    mask = train_on_responses_only(None, tokenizer = native_tokenizer, return_function = True,
                                   mask_out_tokens = ["[TOOL_CALLS]"])
    row = [3, 101, 4, 9, 102] + literal + [2]
    assert mask({"input_ids": [row]})["labels"] == [[-100] * 4 + [102] + literal + [2]]


@pytest.mark.parametrize("tekken", [False, True])
def test_legacy_native_token_ids(native_tokenizer, tekken):
    from types import SimpleNamespace

    names = dict(zip(native_tokenizer.all_special_ids, native_tokenizer.all_special_tokens))
    del native_tokenizer.all_special_tokens
    vocab = SimpleNamespace(id_to_piece = names.__getitem__)
    native_tokenizer.tokenizer.instruct_tokenizer = SimpleNamespace(tokenizer = vocab)
    if tekken:
        native_tokenizer._all_special_ids = lambda: set(names)
    else:
        vocab._control_tokens = set(names)
    mask = train_on_responses_only(None, tokenizer = native_tokenizer, return_function = True)
    assert mask({"input_ids": [[3, 101, 4, 102, 2]]})["labels"] == [[-100] * 3 + [102, 2]]


def test_flexible_native_markers(native_tokenizer):
    mask = train_on_responses_only(None, " [INST]", "[/INST] ", force_match = False,
                                   tokenizer = native_tokenizer, return_function = True)
    assert mask({"input_ids": [[3, 101, 4, 102, 2]]})["labels"] == [[-100] * 3 + [102, 2]]


def test_native_processor_preserves_control_ids(native_tokenizer):
    from types import SimpleNamespace

    processor = SimpleNamespace(tokenizer = native_tokenizer, chat_template = "native",
                                apply_chat_template = lambda *a, **kw: "[INST]Q[/INST]A")
    mask = train_on_responses_only(None, tokenizer = processor, return_function = True)
    assert mask({"input_ids": [[3, 101, 4, 102, 2]]})["labels"] == [[-100] * 3 + [102, 2]]


def test_native_pretokenized_sft_preserves_wrapper(native_tokenizer):
    from types import SimpleNamespace
    from datasets import Dataset
    from unsloth_zoo.dataset_utils import sft_prepare_dataset

    native_tokenizer.pad = lambda *args: None
    trainer = SimpleNamespace()
    dataset = Dataset.from_dict({"input_ids": [[3, 101, 4, 102, 2]]})
    sft_prepare_dataset(trainer, dataset, native_tokenizer, SimpleNamespace(max_length = 64), False, None, "train")
    assert trainer.data_collator.tokenizer is native_tokenizer
