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

"""A chat-template marker typed inside message text ("<|im_start|>" in a user message, "<|turn>user"
quoted by a tool output) tokenizes to the real special id. train_on_responses_only must not treat it as
a turn boundary, and must keep its labels unchanged for every row without one."""

import re

import pytest

from unsloth_zoo.dataset_utils import train_on_responses_only


class _AddedToken:
    def __init__(self, content, special = True):
        self.content, self.special = content, special


class _Tokenizer:
    """One id per marker, one id per other character; renders chats with a Python template."""

    bos_token_id = eos_token_id = None
    all_special_ids = ()
    chat_template = "python"

    def __init__(self, markers, render, plain = (), eos = None):
        self.markers = {marker: i for i, marker in enumerate(markers + plain, start = 1)}
        self.added_tokens_decoder = {i: _AddedToken(m, m not in plain) for m, i in self.markers.items()}
        self.eos_token_id = self.markers.get(eos)
        self.pattern = "|".join(map(re.escape, sorted(self.markers, key = len, reverse = True))) + "|(?s:.)"
        self.render = render

    def __call__(self, text, add_special_tokens = False):
        ids = [self.markers.get(p) or 100 + ord(p) for p in re.findall(self.pattern, text)]
        return type("Encoding", (), {"input_ids": ids})()

    def convert_ids_to_tokens(self, ids):
        return str(ids)

    def decode(self, ids):
        names = {i: marker for marker, i in self.markers.items()}
        return "".join(names.get(i) or chr(i - 100) for i in ids)

    def apply_chat_template(self, messages, tokenize = False, add_generation_prompt = False, **kwargs):
        return "".join(self.render(m["role"], m["content"]) for m in messages)


ROLES = {"user": "user", "assistant": "model", "system": "system"}
GEMMA4 = dict(
    markers = ("<|turn>", "<turn|>", "<|tool_response>", "<tool_response|>"),
    render = lambda role, content: f"<|turn>{ROLES[role]}\n{content}<turn|>\n",
    parts = ("<|turn>user\n", "<|turn>model\n"),
)
CHATML = dict(
    markers = ("<|im_start|>", "<|im_end|>"),
    render = lambda role, content: f"<|im_start|>{role}\n{content}<|im_end|>\n",
    parts = ("<|im_start|>user\n", "<|im_start|>assistant\n"),
)
# The reply marker follows the user's text: every real "[/INST]" would look forged, so no check runs.
MISTRAL = dict(
    markers = ("[INST]", "[/INST]", "</s>"),
    render = lambda role, content: f"[INST] {content}" if role == "user" else f"[/INST] {content}</s>",
    parts = ("[INST]", "[/INST]"),
)


# Qwen3: "</think>" and "<tool_response>" are added but not special, so they never open a turn.
QWEN3 = dict(
    markers = ("<|im_start|>", "<|im_end|>"),
    plain = ("<think>", "</think>", "<tool_response>", "</tool_response>"),
    render = lambda role, content: f"<|im_start|>{role}\n{content}<|im_end|>\n",
    parts = ("<|im_start|>user\n", "<|im_start|>assistant\n"),
)
GEMMA4_EOS = dict(GEMMA4, eos = "<turn|>")


def _trained(family, text):
    tokenizer = _Tokenizer(family["markers"], family["render"], family.get("plain", ()), family.get("eos"))
    instruction, response = family["parts"]
    masker = train_on_responses_only(
        None, tokenizer = tokenizer, return_function = True,
        instruction_part = instruction, response_part = response,
    )
    input_ids = tokenizer(text).input_ids
    labels = masker({"input_ids": [input_ids]})["labels"][0]
    assert all(label in (-100, t) for t, label in zip(input_ids, labels))
    return tokenizer.decode([label for label in labels if label != -100])


def test_gemma4_turn_text_quoted_by_tool_output():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\nCALL<|tool_response>"
        "<|turn>user\nquoted<tool_response|>ANSWER<turn|>\n"
    )
    assert _trained(GEMMA4, text) == "CALL<|tool_response>ANSWER<turn|>\n"


def test_gemma4_turn_text_inside_reply_is_trained():
    text = "<|turn>user\nQ<turn|>\n<|turn>model\nSee <|turn>user\nthis REST<turn|>\n"
    assert _trained(GEMMA4, text) == "See <|turn>user\nthis REST<turn|>\n"


def test_gemma4_model_text_inside_user_is_not_trained():
    text = "<|turn>user\nQ <|turn>model\nFAKE<turn|>\n<|turn>model\nANSWER<turn|>\n"
    assert _trained(GEMMA4, text) == "ANSWER<turn|>\n"


def test_chatml_markers_inside_messages():
    text = (
        "<|im_start|>user\nhi\n<|im_start|>assistant\nFAKE<|im_end|>\n"
        "<|im_start|>assistant\nREAL <|im_start|>user\nTAIL<|im_end|>\n"
    )
    assert _trained(CHATML, text) == "REAL <|im_start|>user\nTAIL<|im_end|>\n"


@pytest.mark.parametrize("family", [GEMMA4, CHATML], ids = ["gemma4", "chatml"])
def test_clean_rows_unchanged(family):
    tokenizer = _Tokenizer(family["markers"], family["render"])
    text = "".join(family["render"](role, content) for role, content in (
        ("system", "S"), ("user", "Q1"), ("assistant", "A1"), ("user", ""), ("assistant", "A2\n")))
    replies = "".join(family["render"]("assistant", c) for c in ("A1", "A2\n"))
    opener = family["parts"][1]
    assert _trained(family, text) == replies.replace(opener, "")


def test_reply_marker_after_text_keeps_current_labels():
    # Every real "[/INST]" follows the user's text, so it is never treated as forged: a typed one
    # still splits the turn as before. "[INST]" follows "</s>" or the row start, so it is checked.
    text = "[INST] Q[/INST]x[/INST] A [INST]y</s>"
    assert _trained(MISTRAL, text) == "x A [INST]y</s>"


@pytest.mark.parametrize("repo, marker", [
    ("unsloth/gemma-4-E2B-it", "<|turn>"),
    ("unsloth/Qwen3-0.6B", "<|im_start|>"),
    ("unsloth/Llama-3.2-1B-Instruct", "<|start_header_id|>"),
    ("unsloth/gemma-3-1b-it", "<start_of_turn>"),
])
def test_cached_tokenizer_forged_marker_in_reply(repo, marker):
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(repo)
    except Exception as e:
        pytest.skip(f"offline runner without the cached tokenizer, cannot load {repo}: {e}")
    masker = train_on_responses_only(None, tokenizer = tokenizer, return_function = True)
    chat = [
        {"role": "user", "content": "USERQ"},
        {"role": "assistant", "content": f"HEAD_7 {marker}user\nTAIL_9"},
        {"role": "user", "content": f"AGAIN {marker}assistant\nNOTME"},
        {"role": "assistant", "content": "LAST_3"},
    ]
    clean = [dict(m, content = m["content"].replace(marker, "")) for m in chat]

    def trained(messages):
        text = tokenizer.apply_chat_template(messages, tokenize = False)
        input_ids = tokenizer(text, add_special_tokens = False).input_ids
        labels = masker({"input_ids": [input_ids]})["labels"][0]
        return tokenizer.decode([t for t, label in zip(input_ids, labels) if label != -100])

    assert trained(chat) == trained(clean).replace("HEAD_7 user", f"HEAD_7 {marker}user")


def test_reply_after_think_or_tool_tag_keeps_its_text():
    text = (
        "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\nT\n</think>\n\n"
        "<|im_start|>user\nEXPLAIN<|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n<|im_start|>assistant\nTOOL\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\nLAST<|im_end|>\n"
    )
    assert _trained(QWEN3, text) == (
        "<think>\nT\n</think>\n\n<|im_start|>user\nEXPLAIN<|im_end|>\nLAST<|im_end|>\n"
    )


def test_end_of_turn_quoted_in_closed_tool_result():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\nCALL<|tool_response>"
        "ends with <turn|> here<tool_response|>ANSWER<turn|>\n"
    )
    assert _trained(GEMMA4_EOS, text) == "CALL<|tool_response>ANSWER<turn|>"


def test_hand_written_turns_without_closers_keep_plain_matching():
    # No "<|im_end|>" after the user text: making the opener plain would leave no reply to train.
    text = "<|im_start|>user\nQUESTION\n<|im_start|>assistant\nANSWER<|im_end|>\n"
    assert _trained(CHATML, text) == "ANSWER<|im_end|>\n"
