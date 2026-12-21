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

"""Chat-template markers typed in message text tokenize to special ids; they must not split turns."""

import re

import pytest

from unsloth_zoo.dataset_utils import train_on_responses_only


class _AddedToken:
    def __init__(self, content, special = True):
        self.content, self.special = content, special


class _Tokenizer:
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
    markers = ("<|turn>", "<turn|>", "<|tool_response>", "<tool_response|>", "<|tool_call>", "<tool_call|>"),
    render = lambda role, content: f"<|turn>{ROLES[role]}\n{content}<turn|>\n",
    parts = ("<|turn>user\n", "<|turn>model\n"),
)
CHATML = dict(
    markers = ("<|im_start|>", "<|im_end|>"),
    render = lambda role, content: f"<|im_start|>{role}\n{content}<|im_end|>\n",
    parts = ("<|im_start|>user\n", "<|im_start|>assistant\n"),
)
MISTRAL = dict(
    markers = ("[INST]", "[/INST]", "</s>"),
    render = lambda role, content: f"[INST] {content}" if role == "user" else f"[/INST] {content}</s>",
    parts = ("[INST]", "[/INST]"),
)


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
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>"
        "response:f{value:<|turn>user\nquoted}<tool_response|>ANSWER<turn|>\n"
    )
    assert _trained(GEMMA4, text) == "<|tool_call>C<tool_call|><|tool_response>ANSWER<turn|>\n"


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
    # "[/INST]" follows user text, so it is never checked; "[INST]" after " A " is forged and stays in the reply.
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


class _Qwen4Tokenizer(_Tokenizer):
    eos_token = "<|im_end|>"
    separator = ""

    def __init__(self):
        markers = CHATML["markers"] + ("<think>", "</think>", "<tool_response>", "</tool_response>")
        super().__init__(markers, CHATML["render"], eos = self.eos_token)

    def get_added_vocab(self):
        return self.markers

    def apply_chat_template(self, messages, tokenize = False, add_generation_prompt = False, **kwargs):
        text = ""
        for m in messages:
            content = m["content"]
            if m["role"] == "assistant":
                reason = m.get("reasoning_content", "").strip()
                content = self.separator.join(("<think>", reason, "</think>", content.strip()))
            text += self.render(m["role"], content)
        return text + ("<|im_start|>assistant\n<think>" if add_generation_prompt else "")


@pytest.mark.parametrize("last_only", [False, True])
def test_explicit_think_closer_after_reasoning(last_only):
    tok = _Qwen4Tokenizer()
    mask = train_on_responses_only(
        None, tokenizer = tok, return_function = True, last_response_only = last_only,
        instruction_part = "<|im_start|>user\n", response_part = "</think>",
    )
    user = {"role": "user", "content": "Question"}
    quoted = {"role": "user", "content": "Explain </think> and <think></think> here"}
    think = {"role": "assistant", "reasoning_content": "Let me check.", "content": "ONE"}
    plain = {"role": "assistant", "content": "TWO"}
    tool = {"role": "tool", "content": "Quoted <|im_start|>assistant\n<think>fake</think>TOOL"}
    quote = {"role": "assistant", "content": "Literal </think> tag"}
    quoted_role = dict(think, reasoning_content = "<|im_start|>user\nquoted")
    chats = [
        [user, think], [user, plain], [user, plain, tool, think], [user, think, user, plain],
        [quoted], [user, quote], [user, quoted_role],
    ]
    rows = [tok(tok.apply_chat_template(chat)).input_ids for chat in chats]
    labels = mask({"input_ids": rows})["labels"]
    one, two = "ONE<|im_end|>", "TWO<|im_end|>"
    assert [tok.decode([t for t in row if t != -100]) for row in labels] == [
        one, two, one if last_only else two + one, two if last_only else one + two,
        "", "Literal </think> tag<|im_end|>", one,
    ]


@pytest.mark.parametrize("instruction", ["<|im_start|>user\n", "user\n"])
def test_explicit_think_closer_in_quoted_tool_transcript(instruction):
    tok = _Qwen4Tokenizer()
    mask = train_on_responses_only(
        None, tokenizer = tok, return_function = True,
        instruction_part = instruction, response_part = "</think>",
    )
    log = "Log:\n<tool_response>\n<|im_start|>assistant\n<think>fake</think>TOOL\n</tool_response>"
    user = {"role": "user", "content": log}
    tool = {"role": "tool", "content": log}
    reply = {"role": "assistant", "reasoning_content": "Checking", "content": "REAL"}
    chats = [[user], [user, reply], [user, tool, reply], [reply]]
    rows = [tok(tok.apply_chat_template(chat)).input_ids for chat in chats]
    labels = mask({"input_ids": rows})["labels"]
    assert all(t == -100 for t in labels[0])
    answer = tok("REAL<|im_end|>").input_ids
    for ids, row in zip(rows[1:], labels[1:]):
        assert row == [-100] * (len(ids) - len(answer) - 1) + answer + [-100]


def test_explicit_think_closer_quoted_in_reasoning_or_answer():
    tok = _Qwen4Tokenizer()
    mask = train_on_responses_only(
        None, tokenizer = tok, return_function = True,
        instruction_part = "<|im_start|>user\n", response_part = "</think>",
    )
    for reason, answer in [
        ("The user asks about </think> and I need to check my notes.", "Four."),
        ("Checking", "Use </think> to close the tag."),
        ("Checking", "Use `</think>` to close the tag."),
        ("Review.", "Example: <think>text</think>."),
        ("Review <think>text</think>.", "Done."),
        ("Compare </think> and <think> in the prompt.", "Done."),
        ("Review <think>x</think>. Then review <think>y</think>.", "REAL"),
        ("Review <think>x</think>. I should say 'yes'", "'yes'"),
        ("The user asks about </think> so I should say 'yes'", "'yes'"),
        ("The user asks about `</think>` so I should say 'yes'", "'yes'"),
    ]:
        chat = [{"role": "assistant", "reasoning_content": reason, "content": answer}]
        ids = tok(tok.apply_chat_template(chat)).input_ids
        labels = mask({"input_ids": [ids]})["labels"][0]
        assert tok.decode([t for t in labels if t != -100]) == answer + "<|im_end|>"


@pytest.mark.parametrize("quote", ["", "`", '"', "'"])
def test_explicit_think_closer_truncated_before_or_after_real_marker(quote):
    tok = _Qwen4Tokenizer()
    tok.pad_token_id = tok.eos_token_id
    mask = train_on_responses_only(
        None, tokenizer = tok, return_function = True,
        instruction_part = "<|im_start|>user\n", response_part = "</think>",
    )
    prefix = f"<|im_start|>assistant\n<think>The user asks about {quote}</think>{quote} so I should check my notes."
    reasoning = tok(prefix).input_ids
    # Cut the answer immediately after the literal tag, before any closing quote.
    answer = f"Use {quote}</think>"
    partial = tok(prefix + "</think>" + answer).input_ids
    before, after = mask({"input_ids": [reasoning, partial]})["labels"]
    assert before == [-100] * len(reasoning)
    assert after == [-100] * (len(reasoning) + 1) + tok(answer).input_ids
    padded = reasoning + [tok.pad_token_id] * 2
    labels = mask({"input_ids": [padded], "attention_mask": [[1] * len(reasoning) + [0, 0]]})["labels"]
    assert labels == [[-100] * len(padded)]
    packed = mask({
        "input_ids": [padded + partial],
        "attention_mask": [[1] * len(reasoning) + [0, 0] + [1] * len(partial)],
        "seq_lengths": [[len(padded), len(partial)]],
    })
    assert packed["labels"] == [labels[0] + after]


def test_explicit_think_closer_with_required_newlines():
    tok = _Qwen4Tokenizer()
    mask = train_on_responses_only(
        None, tokenizer = tok, return_function = True,
        instruction_part = "<|im_start|>user\n", response_part = "</think>\n\n",
    )
    answer = "The closing tag is:</think>.<|im_end|>"
    for reason in ("Checking.", "The opening tag is <think>"):
        ids = tok(f"<|im_start|>assistant\n<think>{reason}</think>\n\n" + answer).input_ids
        labels = mask({"input_ids": [ids]})["labels"][0]
        assert tok.decode([i for i in labels if i != -100]) == answer


def test_explicit_think_closer_with_only_eos_id():
    tok = _Qwen4Tokenizer()
    tok.eos_token = tok.get_added_vocab = None
    mask = train_on_responses_only(
        None, tokenizer = tok, return_function = True,
        instruction_part = "<|im_start|>user\n", response_part = "</think>",
    )
    chat = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "reasoning_content": "Checking", "content": "REAL"},
    ]
    ids = tok(tok.apply_chat_template(chat)).input_ids
    labels = mask({"input_ids": [ids]})["labels"][0]
    assert tok.decode([t for t in labels if t != -100]) == "REAL<|im_end|>"


def test_explicit_think_closer_with_extra_whitespace_before_opener():
    tok = _Qwen4Tokenizer()
    mask = train_on_responses_only(
        None, tokenizer = tok, return_function = True,
        instruction_part = "<|im_start|>user\n", response_part = "</think>",
    )
    rows = [tok(f"<|im_start|>assistant\n\n<think>{reason}</think>OK<|im_end|>").input_ids
            for reason in ("", "reasoning")]
    for ids, labels in zip(rows, mask({"input_ids": rows})["labels"]):
        start = ids.index(tok.markers["</think>"]) + 1
        assert labels == [-100] * start + ids[start:]

    tok = _Qwen4Tokenizer()
    tok.separator = "\n"
    mask = train_on_responses_only(
        None, tokenizer = tok, return_function = True,
        instruction_part = "<|im_start|>user\n", response_part = "</think>",
    )
    ids = tok(tok.apply_chat_template([{"role": "assistant", "content": "REAL"}])).input_ids
    labels = mask({"input_ids": [ids]})["labels"][0]
    assert tok.decode([i for i in labels if i != -100]) == "\nREAL<|im_end|>"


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
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>"
        "response:f{value:ends with <turn|> here}<tool_response|>ANSWER<turn|>\n"
    )
    assert _trained(GEMMA4_EOS, text) == "<|tool_call>C<tool_call|><|tool_response>ANSWER<turn|>"


def test_user_only_row_with_typed_reply_marker_stays_masked():
    # A reply opener right after user text is typed text, also in a row that ends on the user's closer.
    text = "<|im_start|>user\nExplain <|im_start|>assistant\nEXAMPLE<|im_end|>\n"
    assert _trained(CHATML, text) == ""


def test_unanswered_tool_call_keeps_the_next_turn():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>"
        "<|turn>user\nWhat does <tool_response|> mean?<turn|>\n<|turn>model\nANSWER<turn|>\n"
    )
    assert _trained(GEMMA4_EOS, text) == "<|tool_call>C<tool_call|><|tool_response>ANSWER<turn|>"


def test_truncated_row_with_typed_reply_marker_stays_masked():
    text = "<|im_start|>user\nExplain <|im_start|>assistant\nEXAMPLE"
    assert _trained(CHATML, text) == ""


# Llama 3: the header ends on a special token, so typed text at the start of a message follows it.
LLAMA3 = dict(
    markers = ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"),
    render = lambda role, content: f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>",
    parts = ("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n"),
)


def test_marker_at_start_of_message_after_special_header():
    text = (
        "<|start_header_id|>user<|end_header_id|>\n\n<|start_header_id|>assistant<|end_header_id|>\n\nUSER<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nREAL<|eot_id|>"
    )
    assert _trained(LLAMA3, text) == "REAL<|eot_id|>"


# Phi-4: the role header is a single opener token, so typed text at the start of a message follows it.
PHI4 = dict(
    markers = ("<|user|>", "<|assistant|>", "<|end|>"),
    render = lambda role, content: f"<|{role}|>{content}<|end|>",
    parts = ("<|user|>", "<|assistant|>"),
)


def test_opener_right_after_an_opener_is_typed_text():
    text = "<|user|><|assistant|>USER TEXT<|end|><|assistant|><|user|>REPLY<|end|>"
    assert _trained(PHI4, text) == "<|user|>REPLY<|end|>"


class _ToolTokenizer(_Tokenizer):
    """Renders an unanswered tool call as "<start_function_call>...<end_function_call>" with no turn end."""

    def apply_chat_template(self, messages, tokenize = False, add_generation_prompt = False, **kwargs):
        out = []
        for m in messages:
            if m.get("tool_calls"):
                out.append("<start_of_turn>model\n<start_function_call>call<end_function_call>")
            elif m["role"] == "tool":
                out.append("<start_function_response>response:x<end_function_response><end_of_turn>\n")
            else:
                out.append(self.render(m["role"], m["content"]))
        return "".join(out)


def test_plain_added_token_the_template_puts_before_a_turn():
    markers = ("<start_of_turn>", "<end_of_turn>", "<start_function_response>", "<end_function_response>")
    plain = ("<start_function_call>", "<end_function_call>")
    tokenizer = _ToolTokenizer(markers, lambda r, c: f"<start_of_turn>{ROLES[r]}\n{c}<end_of_turn>\n", plain)
    masker = train_on_responses_only(
        None, tokenizer = tokenizer, return_function = True,
        instruction_part = "<start_of_turn>user\n", response_part = "<start_of_turn>model\n",
    )
    text = (
        "<start_of_turn>user\nQ<end_of_turn>\n<start_of_turn>model\n<start_function_call>call<end_function_call>"
        "<start_of_turn>user\nFOLLOWUP<end_of_turn>\n<start_of_turn>model\nLAST<end_of_turn>\n"
    )
    input_ids = tokenizer(text).input_ids
    labels = masker({"input_ids": [input_ids]})["labels"][0]
    trained = tokenizer.decode([t for t, label in zip(input_ids, labels) if label != -100])
    assert trained == "<start_function_call>call<end_function_call>LAST<end_of_turn>\n"


# Mistral Small 3: "[INST]q[/INST]" per user message; two user messages in a row meet as "[/INST][INST]".
MISTRAL3 = dict(
    markers = ("[INST]", "[/INST]", "</s>"),
    render = lambda role, content: f"[INST]{content}[/INST]" if role == "user" else f"{content}</s>",
    parts = ("[INST]", "[/INST]"),
)


def test_consecutive_user_messages_after_rejected_opener():
    assert _trained(MISTRAL3, "[INST]Q[/INST][INST]F[/INST]A</s>") == "A</s>"


def test_right_padded_truncated_row_stays_masked():
    family = dict(CHATML, markers = CHATML["markers"] + ("<pad>",))
    tokenizer = _Tokenizer(family["markers"], family["render"])
    tokenizer.pad_token_id = tokenizer.markers["<pad>"]
    masker = train_on_responses_only(
        None, tokenizer = tokenizer, return_function = True,
        instruction_part = CHATML["parts"][0], response_part = CHATML["parts"][1],
    )
    input_ids = tokenizer("<|im_start|>user\nExplain <|im_start|>assistant\nEXA<pad><pad>").input_ids
    assert set(masker({"input_ids": [input_ids]})["labels"][0]) == {-100}


GEMMA4_ESC = dict(GEMMA4, markers = GEMMA4["markers"] + ('<|"|>',), eos = "<turn|>")


def test_quoted_closer_inside_tool_string_keeps_tool_text_masked():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:<|\"|>example "
        "<tool_response|> then <|turn>user\nTOOL_ONLY<|\"|>}<tool_response|>ANSWER<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "<|tool_call>C<tool_call|><|tool_response>ANSWER<turn|>"


def test_tool_tags_typed_in_separate_messages_do_not_pair():
    text = (
        "<|turn>user\nShow how <|tool_response> is used<turn|>\n"
        "<|turn>model\nThe closing tag is <tool_response|>. More.<turn|>\n"
    )
    # The quoted pair masks only its own range (as before); the real model turn between them survives.
    assert _trained(GEMMA4_EOS, text) == ". More.<turn|>"


def test_closed_turn_before_typed_marker_keeps_row_masked():
    text = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nExplain <|im_start|>assistant\nFAKE<|im_end|>\n"
    assert _trained(CHATML, text) == ""


def test_lone_escape_typed_in_tool_result_keeps_answer():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:<|\"|>a <|\"|> b<|\"|>}"
        "<tool_response|>FINAL<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "<|tool_call>C<tool_call|><|tool_response>FINAL<turn|>"


def test_lone_escape_does_not_pair_with_a_later_message():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:<|\"|>a <|\"|> b<|\"|>}"
        "<tool_response|>FIRST<turn|>\n<|turn>user\nsee <|\"|> and <tool_response|><turn|>\n"
        "<|turn>model\nSECOND<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "<|tool_call>C<tool_call|><|tool_response>FIRST<turn|>SECOND<turn|>"


def test_tool_opener_quoted_inside_a_result():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:<|\"|>first <|tool_response> "
        "X <turn|> Y<|\"|>}<tool_response|>FINAL<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "<|tool_call>C<tool_call|><|tool_response>FINAL<turn|>"


def test_unfinished_tool_example_in_a_message_does_not_pair_later():
    text = (
        "<|turn>user\nlike <|tool_response>response:lookup{<turn|>\n<|turn>model\nR1<turn|>\n"
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:1}<tool_response|>R2<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "R1<turn|><|tool_call>C<tool_call|><|tool_response>R2<turn|>"


def test_quoted_tags_inside_result_keep_tool_text_masked():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:<|\"|>Example <turn|> "
        "<|tool_response> query <tool_response|> TOOL_DATA<|\"|>}<tool_response|>FINAL<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "<|tool_call>C<tool_call|><|tool_response>FINAL<turn|>"


def test_brace_before_quoted_closer_in_balanced_string():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:<|\"|>Example }"
        "<tool_response|> text <turn|> TOOL_DATA<|\"|>}<tool_response|>FINAL<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "<|tool_call>C<tool_call|><|tool_response>FINAL<turn|>"


def test_tool_example_typed_in_a_user_message_is_not_a_result():
    text = (
        "<|turn>user\nQ <|tool_response>response:read{value:<|\"|><turn|>\n<|turn>model\nFIRST<turn|>\n"
        "<|turn>user\nQ2<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:1}"
        "<tool_response|>SECOND<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "FIRST<turn|><|tool_call>C<tool_call|><|tool_response>SECOND<turn|>"


def test_escape_and_closer_typed_in_the_reply_after_a_result():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:<|\"|>"
        "A literal <|\"|> here<|\"|>}<tool_response|>The token <|\"|> is not <tool_response|>. END<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == (
        "<|tool_call>C<tool_call|><|tool_response>The token <|\"|> is not <tool_response|>. END<turn|>"
    )


def test_quoted_closer_and_turn_inside_one_balanced_value():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_call>C<tool_call|><|tool_response>response:f{value:<|\"|>"
        "a }<tool_response|> b <|turn>user\nTOOL_ONLY<|\"|>}<tool_response|>FINAL<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "<|tool_call>C<tool_call|><|tool_response>FINAL<turn|>"


def test_native_result_right_after_the_model_header():
    text = (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|tool_response>response:f{value:<|\"|>echo <turn|><|\"|>}"
        "<tool_response|>ANSWER<turn|>\n"
    )
    assert _trained(GEMMA4_ESC, text) == "<|tool_response>ANSWER<turn|>"


def test_media_delimiter_does_not_anchor_a_typed_marker():
    family = dict(CHATML, markers = CHATML["markers"] + ("<|vision_start|>", "<|vision_end|>"))
    text = (
        "<|im_start|>user\n<|vision_start|>x<|vision_end|><|im_start|>assistant\nUSER<|im_end|>\n"
        "<|im_start|>assistant\nREAL<|im_end|>\n"
    )
    assert _trained(family, text) == "REAL<|im_end|>\n"
