# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest

tokenizers = pytest.importorskip("tokenizers")
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from unsloth_zoo.dataset_utils import train_on_responses_only  # noqa: E402

LLAMA3_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
GPT2_SPLIT = r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
INSTRUCTION_PART = "\n\n### Instruction:\n"
RESPONSE_PART = "\n\n### Response:\n"
EOS = "<|end_of_text|>"


def _render(turns):
    text = "Below are some instructions that describe some tasks."
    for question, answer in turns:
        text += f"{INSTRUCTION_PART}{question}{RESPONSE_PART}{answer}{EOS}"
    return text


def _tokenizer(split = LLAMA3_SPLIT, extra = ()):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(split), behavior = "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space = False, use_regex = False),
    ])
    tok.decoder = decoders.ByteLevel()
    questions = ["Explain gravity.", "Why is the sky blue?", "Name a color", "List two fruits!"]
    corpus = [_render([(q, "Mass attracts mass.")]) + "\n\n\n" for q in questions] * 50
    corpus += [_render([("Name a color", "\nRed.")])] * 50 + list(extra) * 50
    trainer = trainers.BpeTrainer(
        vocab_size = 400, special_tokens = [EOS],
        initial_alphabet = pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus, trainer = trainer)
    return PreTrainedTokenizerFast(tokenizer_object = tok, eos_token = EOS, pad_token = EOS)


def _trained(tok, turns, instruction_part = INSTRUCTION_PART, response_part = RESPONSE_PART):
    masker = train_on_responses_only(
        None, instruction_part, response_part, tokenizer = tok, return_function = True,
    )
    text = _render(turns)
    if instruction_part:
        text = text.replace(INSTRUCTION_PART, instruction_part).replace(RESPONSE_PART, response_part)
    ids = tok(text, add_special_tokens = False).input_ids
    labels = masker({"input_ids": [ids]})["labels"][0]
    return tok.decode([t for t, lab in zip(ids, labels) if lab != -100])


def test_premise_marker_newline_merges_with_punctuation():
    tok = _tokenizer()
    marker = tok(RESPONSE_PART, add_special_tokens = False).input_ids
    row = tok(_render([("Explain gravity.", "Mass attracts mass.")]), add_special_tokens = False).input_ids
    assert not any(row[i : i + len(marker)] == marker for i in range(len(row)))


@pytest.mark.parametrize("question", ["Explain gravity.", "Why is the sky blue?", "Explain gravity.\n", "Name a color"])
def test_answer_trained_whatever_the_question_ends_with(question):
    text = _trained(_tokenizer(), [(question, "Mass attracts mass.")])
    assert "Mass attracts mass." + EOS in text
    assert question.strip().rstrip(".?") not in text and "###" not in text


def test_every_turn_of_a_conversation_is_trained():
    turns = [("Explain gravity.", "Mass attracts mass."), ("Why is the sky blue?", "Light scatters."), ("Name a color", "Red.")]
    text = _trained(_tokenizer(), turns)
    assert text == "Mass attracts mass." + EOS + "Light scatters." + EOS + "Red." + EOS


def test_a_marker_with_a_final_space_still_needs_that_space():
    turns = [("Why is the sky ### Reply:blue?", "Light scatters."), ("Explain gravity.", "Mass attracts mass.")]
    text = _trained(_tokenizer(), turns, "\n\n### Ask: ", "\n\n### Reply: ")
    assert text.replace(" ", "") == f"Lightscatters.{EOS}Massattractsmass.{EOS}"


@pytest.mark.parametrize("before", ["1", "Quote", "a\n"])
def test_a_marker_typed_without_its_newlines_is_user_text(before):
    tok = _tokenizer()
    question = f"{before}### Response:\nExplain gravity."
    assert _trained(tok, [(question, "Mass attracts mass.")]) == "Mass attracts mass." + EOS


def test_a_marker_typed_without_its_final_newline_is_user_text():
    tok = _tokenizer(GPT2_SPLIT)
    question = f"Quote{RESPONSE_PART.rstrip()}Explain gravity."
    assert _trained(tok, [(question, "Mass attracts mass.")]) == "Mass attracts mass." + EOS


def test_a_marker_that_starts_with_spaces_keeps_them():
    tok = _tokenizer(GPT2_SPLIT, ["\n  ### Ask"])
    text = _trained(tok, [("Quote ### Response:\nExplain gravity.", "Mass attracts mass.")], "  ### Instruction:\n", "  ### Response:\n")
    assert text == "Mass attracts mass." + EOS


def test_a_marker_that_drops_one_of_its_two_newlines_finds_every_answer():
    tok = _tokenizer(GPT2_SPLIT)
    turns = [("Explain gravity.", "Mass attracts mass."), ("Name a color", "Red.")]
    assert _trained(tok, turns) == "Mass attracts mass." + EOS + "Red." + EOS


TEMPLATE = (
    "Below are some instructions that describe some tasks.{% for m in messages %}{% if m['role'] == 'user' %}"
    "{{ '\n\n### Instruction:\n' + m['content'] }}{% else %}{{ '\n\n### Response:\n' + m['content'] + eos_token }}"
    "{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '\n\n### Response:' }}{% endif %}"
)


@pytest.mark.parametrize("question", ["Name a color", "Explain gravity.", "1### Response:\n\nExplain gravity."])
def test_auto_detection_trains_an_answer_that_starts_with_a_newline(question):
    tok = _tokenizer()
    tok.chat_template = TEMPLATE
    text = _trained(tok, [(question, "\nMass attracts mass.")], None, None)
    assert text.strip("\n") == "Mass attracts mass." + EOS


def test_markers_with_more_newlines_than_the_template_use_the_ones_of_the_template():
    tok = _tokenizer()
    tok.chat_template = TEMPLATE.replace("\n\n###", "\n###")
    turns = [("Explain gravity.", "Mass attracts mass."), ("Name a color", "Red.")]
    chat = [{"role": r, "content": c} for turn in turns for r, c in zip(("user", "assistant"), turn)]
    ids = tok(tok.apply_chat_template(chat, tokenize = False), add_special_tokens = False).input_ids
    masker = train_on_responses_only(None, INSTRUCTION_PART, RESPONSE_PART, tokenizer = tok, return_function = True)
    labels = masker({"input_ids": [ids]})["labels"][0]
    assert tok.decode([i for i in labels if i != -100]) == "Mass attracts mass." + EOS + "Red." + EOS


def test_plain_markers_of_a_native_tokenizer_need_their_newline_too(monkeypatch):
    from unsloth_zoo import dataset_utils

    monkeypatch.setattr(dataset_utils, "_response_tokenizer", lambda tok: (tok, {EOS: tok.eos_token_id}))
    turns = [("Quote ### Response:\nExplain gravity.", "Mass attracts mass."), ("1### Response:\nExplain gravity.", "Red.")]
    assert _trained(_tokenizer(), turns) == "Mass attracts mass." + EOS + "Red." + EOS


@pytest.mark.parametrize("parts", [("\nUser:", "\nSuperUser:"), ("\nSuperUser:", "\nUser:")])
def test_a_marker_that_holds_the_text_of_the_other_one_is_found(parts):
    turns = [("Name a color", "Red."), ("Name two colors", "Mass attracts mass.")]
    text = _trained(_tokenizer(), turns, *parts)
    assert text == "Red." + EOS + "Mass attracts mass." + EOS


def test_a_question_that_starts_with_the_marker_is_user_text():
    # The marker needs two newlines. The one here is the end of the instruction marker.
    turns = [("### Response:\nExplain gravity.", "Mass attracts mass.")]
    assert _trained(_tokenizer(GPT2_SPLIT), turns) == "Mass attracts mass." + EOS


def test_the_template_decides_for_markers_that_hold_each_other_too():
    tok = _tokenizer()
    tok.chat_template = TEMPLATE.replace("### Instruction:\n", "User:").replace("### Response:\n", "SuperUser:").replace("### Response:", "SuperUser:")
    ids = tok("Intro.\n\nUser:Name a color\n\nSuperUser:Red." + EOS, add_special_tokens = False).input_ids
    masker = train_on_responses_only(None, "\nUser:", "\nSuperUser:", tokenizer = tok, return_function = True)
    assert tok.decode([i for i in masker({"input_ids": [ids]})["labels"][0] if i != -100]) == "Red." + EOS
