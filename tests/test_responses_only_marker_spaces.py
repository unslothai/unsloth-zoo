# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Markers that differ from the chat template only by a space must find every answer."""

import pytest

tokenizers = pytest.importorskip("tokenizers")
dataset_utils = pytest.importorskip("unsloth_zoo.dataset_utils")

TEMPLATE = (
    "{% for m in messages %}{% if m['role'] == 'user' %}{{ '>>> User: ' + m['content'] + '\n' }}"
    "{% else %}{{ '>>> Assistant: ' + m['content'] + eos_token + '\n' }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '>>> Assistant: ' }}{% endif %}"
)
CHAT = [
    {"role": "user", "content": "What now"},
    {"role": "assistant", "content": "Four is right"},
    {"role": "user", "content": "And then"},
    {"role": "assistant", "content": "Yes"},
]


def make_tokenizer(kind):
    """Byte-level: a space joins the next word. SentencePiece: the text also starts with a space of its own."""
    from transformers import PreTrainedTokenizerFast

    tok = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token = "<unk>"))
    alphabet = [chr(c) for c in range(32, 127)] + ["\n"]
    if kind == "byte-level":
        tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space = False)
        tok.decoder = tokenizers.decoders.ByteLevel()
        alphabet = tokenizers.pre_tokenizers.ByteLevel.alphabet()
    else:
        tok.normalizer = tokenizers.normalizers.Sequence([
            tokenizers.normalizers.Prepend("▁"), tokenizers.normalizers.Replace(" ", "▁"),
        ])
        tok.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex("\n|:|▁?[^▁\n:]+"), "isolated")
        tok.decoder = tokenizers.decoders.Replace("▁", " ")
        alphabet.append("▁")
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size = 1000, min_frequency = 1, special_tokens = ["<unk>", "</s>"], initial_alphabet = alphabet,
        show_progress = False,
    )
    text = ">>> User: What now And then a\n>>> Assistant: Four is right Yes"
    tok.train_from_iterator([text, ">>> x", "Four is right Yes"] * 4, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object = tok, eos_token = "</s>", unk_token = "<unk>")
    tok.chat_template = TEMPLATE
    return tok


def trained(tok, instruction_part, response_part, text = None):
    if text is None:
        text = tok.apply_chat_template(CHAT, tokenize = False)
    ids = tok(text, add_special_tokens = False).input_ids
    mask = dataset_utils.train_on_responses_only(
        None, instruction_part = instruction_part, response_part = response_part, tokenizer = tok, return_function = True,
    )
    labels = list(mask({"input_ids": [ids]})["labels"][0])
    return tok.decode([t for t in labels if t != -100]).replace("</s>", "|").replace(" ", "")


@pytest.mark.parametrize("kind", ["byte-level", "sentencepiece"])
@pytest.mark.parametrize("space", ["", " "])
def test_the_template_markers_find_every_answer(kind, space):
    tok = make_tokenizer(kind)
    assert trained(tok, ">>> User:" + space, ">>> Assistant:" + space) == "Fourisright|Yes|"


def test_a_marker_that_is_only_found_at_the_start_of_the_text_is_replaced():
    tok = make_tokenizer("sentencepiece")
    tok.chat_template = TEMPLATE.replace("'>>>", "'\\n>>>")
    ids = tok(tok.apply_chat_template(CHAT, tokenize = False)[1:], add_special_tokens = False).input_ids
    assert masked(tok, ids, " >>> User:", " >>> Assistant:") == masked(tok, ids, None, None)


@pytest.mark.parametrize("chat_template", [None, TEMPLATE])
def test_a_final_space_needs_no_chat_template(chat_template):
    tok = make_tokenizer("byte-level")
    tok.chat_template = chat_template
    text = "### Q: What now\n### A: Four is right</s>### Q: And then\n### A: Yes</s>"
    assert trained(tok, "### Q: ", "### A: ", text) == "Fourisright|Yes|"


def masked(tok, ids, instruction_part, response_part, **options):
    mask = dataset_utils.train_on_responses_only(
        None, instruction_part = instruction_part, response_part = response_part, tokenizer = tok,
        return_function = True, **options,
    )
    return list(mask({"input_ids": [ids]})["labels"][0])


def test_a_final_space_that_stays_alone_is_not_trained():
    tok = make_tokenizer("byte-level")
    ids = tok("### Q: a\n### A: ", add_special_tokens = False).input_ids
    answer = tok("Yes</s>", add_special_tokens = False).input_ids
    assert masked(tok, ids + answer, "### Q: ", "### A: ") == [-100] * len(ids) + answer


def test_more_spaces_than_the_marker_has_belong_to_the_answer():
    tok = make_tokenizer("byte-level")
    ids = tok("User:   What now\nBot:   Yes</s>", add_special_tokens = False).input_ids
    space = tok(" ", add_special_tokens = False).input_ids
    answer = tok(" Yes</s>", add_special_tokens = False).input_ids
    assert [t for t in masked(tok, ids, "User: ", "Bot: ") if t != -100] == space + answer
    assert [t for t in masked(tok, ids, "User:  ", "Bot:  ") if t != -100] == answer


def test_text_without_the_space_is_not_the_marker():
    tok = make_tokenizer("byte-level")
    text = "### Q: is ### A:x or ### A:\n right\n### A: Four ### Q:x is right</s>"
    assert trained(tok, "### Q: ", "### A: ", text) == "Four###Q:xisright|"


def test_a_marker_that_would_become_the_start_of_the_other_keeps_its_space():
    tok = make_tokenizer("byte-level")
    ids = tok("### User: What now\n### Four</s>", add_special_tokens = False).input_ids
    assert set(masked(tok, ids, "### User: ", "### ")) == {-100}


HEADER_TEMPLATE = (
    "{% for m in messages %}{{ '<|open|>' + m['role'] + '\n' + m['content'] + eos_token + '\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|open|>assistant\n' }}{% endif %}"
)


def header_chat():
    tok = make_tokenizer("byte-level")
    tok.add_special_tokens({"additional_special_tokens": ["<|open|>"]})
    tok.chat_template = HEADER_TEMPLATE
    return tok, tok(tok.apply_chat_template(CHAT, tokenize = False), add_special_tokens = False).input_ids


def test_a_header_found_without_its_space_keeps_its_labels():
    # The added token anchors the header, so its space was optional already.
    tok, ids = header_chat()
    labels = masked(tok, ids, "<|open|>user ", "<|open|>assistant ")
    assert tok.decode([t for t in labels if t != -100]) == "\nFour is right</s>\nYes</s>"


@pytest.mark.parametrize("space", ["  ", " \n"])
def test_a_space_the_template_does_not_write_labels_like_auto_detection(space):
    tok, ids = header_chat()
    auto = masked(tok, ids, None, None)
    assert tok.decode([t for t in auto if t != -100]).startswith("Four is right</s>")
    assert masked(tok, ids, "<|open|>user" + space, "<|open|>assistant" + space) == auto


def test_a_newline_before_the_markers_still_ends_the_answer_there():
    # The first turn has no newline before it, which is no reason to replace the marker.
    tok, ids = header_chat()
    newline = tok("\n", add_special_tokens = False).input_ids[0]
    labels = masked(tok, ids, "\n<|open|>user\n", "\n<|open|>assistant\n")
    second = len(ids) - ids[::-1].index(tok.convert_tokens_to_ids("<|open|>"), len(ids) // 3) - 1
    assert ids[second - 1] == newline and labels[second - 1] == -100 and labels[second - 2] == tok.eos_token_id


@pytest.mark.parametrize("options", [{"force_match": False}, {"last_response_only": True}, {}])
def test_markers_without_a_final_space_keep_their_labels(options):
    tok = make_tokenizer("byte-level")
    ids = tok(tok.apply_chat_template(CHAT, tokenize = False), add_special_tokens = False).input_ids
    labels = masked(tok, ids, ">>> User:", ">>> Assistant:", **options)
    expected = "Yes|" if "last_response_only" in options else "Fourisright|Yes|"
    assert tok.decode([t for t in labels if t != -100]).replace("</s>", "|").replace(" ", "") == expected


def test_the_masker_is_the_same_after_pickling():
    import pickle

    tok = make_tokenizer("sentencepiece")
    ids = tok(tok.apply_chat_template(CHAT, tokenize = False), add_special_tokens = False).input_ids
    mask = dataset_utils.train_on_responses_only(
        None, instruction_part = ">>> User: ", response_part = ">>> Assistant: ", tokenizer = tok, return_function = True,
    )
    labels = mask({"input_ids": [ids]})["labels"]
    assert pickle.loads(pickle.dumps(mask))({"input_ids": [ids]})["labels"] == labels and set(labels[0]) != {-100}
