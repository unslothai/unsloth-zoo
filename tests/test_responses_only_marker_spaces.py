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


@pytest.mark.parametrize("chat_template", [None, TEMPLATE])
def test_a_final_space_needs_no_chat_template(chat_template):
    tok = make_tokenizer("byte-level")
    tok.chat_template = chat_template
    text = "### Q: What now\n### A: Four is right</s>### Q: And then\n### A: Yes</s>"
    assert trained(tok, "### Q: ", "### A: ", text) == "Fourisright|Yes|"


def test_a_final_space_that_stays_alone_is_not_trained():
    tok = make_tokenizer("byte-level")
    space = tok(" ", add_special_tokens = False).input_ids
    core, _, right = dataset_utils._find_common_token_ids("Assistant: ", tok, True)
    assert core == tok("Assistant:", add_special_tokens = False).input_ids and right == space


def test_other_markers_keep_their_tokens():
    tok = make_tokenizer("byte-level")
    for marker in (">>> Assistant:", "Assistant:\n", " Assistant:"):
        assert dataset_utils._find_common_token_ids(marker, tok, True) == \
            (tok(marker, add_special_tokens = False).input_ids, [], [])
