# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Generation prompt ending in a space the tokenizer fuses into the answer (unslothai/notebooks#149)."""

from __future__ import annotations

import re

import pytest
import torch

from unsloth_zoo.vision_utils import UnslothVisionDataCollator, _generation_prompt_fuses_answer

PAD_ID = 0
_PIECE = re.compile(r" ?[A-Za-z]+|\n|:|<s>|</s>| ")


class _FakeTokenizer:
    pad_token_id = PAD_ID
    padding_side = "right"

    def __init__(self):
        self.vocab = {"<pad>": PAD_ID}

    def encode(self, text):
        assert "".join(_PIECE.findall(text)) == text, text
        return [self.vocab.setdefault(p, len(self.vocab)) for p in _PIECE.findall(text)]

    def decode(self, ids):
        inverse = {v: k for k, v in self.vocab.items()}
        return "".join(inverse[i] for i in ids)

    def __call__(self, text, add_special_tokens = False, **kwargs):
        return {"input_ids": self.encode(text)}


def _text(content):
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content)


class _FakeProcessor:
    def __init__(self, generation_prompt = "Assistant: "):
        self.tokenizer = _FakeTokenizer()
        self.generation_prompt = generation_prompt

    def apply_chat_template(self, messages, tokenize = False, add_generation_prompt = False,
                            continue_final_message = False, **kwargs):
        out = "<s>"
        for m in messages:
            if m["role"] == "user":
                out += "User: " + _text(m["content"]) + "\n"
            else:
                out += self.generation_prompt + _text(m["content"]) + "</s>"
        return out + (self.generation_prompt if add_generation_prompt else "")

    def __call__(self, text, padding = True, padding_side = "right", return_tensors = "pt",
                 add_special_tokens = False, truncation = False, max_length = None, **kwargs):
        rows = [self.tokenizer.encode(t) for t in text]
        if truncation and max_length:
            left = getattr(self.tokenizer, "truncation_side", "right") == "left"
            rows = [r[-max_length:] if left else r[:max_length] for r in rows]
        width = max(len(r) for r in rows)

        def pad(r, v):
            return [v] * (width - len(r)) + r if padding_side == "left" else r + [v] * (width - len(r))
        return {
            "input_ids": torch.tensor([pad(r, PAD_ID) for r in rows]),
            "attention_mask": torch.tensor([pad([1] * len(r), 0) for r in rows]),
        }


def make_collator(processor, split):
    collator = UnslothVisionDataCollator.__new__(UnslothVisionDataCollator)
    collator.processor = processor
    collator.formatting_func = None
    collator.max_seq_length = None
    collator.truncation = False
    collator.ignore_index = -100
    collator.completion_only_loss = True
    collator.pad_to_multiple_of = None
    collator.image_size = None
    collator.patch_size = 14
    collator.padding_token_ids = torch.tensor([PAD_ID])
    collator.assistant_single_content = False
    collator.chat_template_kwargs = {}
    collator.split_generation_prompt = split
    collator.train_on_responses_only = lambda batch: {"labels": batch["labels"].clone()}
    return collator


def chat(*answers):
    messages = [{"role": "user", "content": [{"type": "text", "text": "OCR:"}]}]
    for i, answer in enumerate(answers):
        if i:
            messages.append({"role": "user", "content": [{"type": "text", "text": "Again:"}]})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return {"messages": messages}


def trained_pieces(processor, out, row = 0):
    ids, labels = out["input_ids"][row].tolist(), out["labels"][row].tolist()
    first = next(i for i, label in enumerate(labels) if label != -100)
    return [processor.tokenizer.decode([t]) for t in ids[first - 2:first + 1]], labels[first - 1]


def test_probe_flags_only_a_fused_trailing_space():
    assert _generation_prompt_fuses_answer(_FakeProcessor("Assistant: "))
    assert not _generation_prompt_fuses_answer(_FakeProcessor("Assistant:"))
    assert not _generation_prompt_fuses_answer(_FakeProcessor("Assistant:\n"))


def test_answer_boundary_matches_generation():
    processor = _FakeProcessor()
    out = make_collator(processor, _generation_prompt_fuses_answer(processor))([chat("Zuh tee"), chat("Hi")])
    prompt = processor.apply_chat_template(chat()["messages"], add_generation_prompt = True)
    for row, answer in enumerate(["Zuh tee", "Hi"]):
        expected = processor.tokenizer.encode(prompt) + processor.tokenizer.encode(answer + "</s>")
        ids = [t for t, m in zip(out["input_ids"][row].tolist(), out["attention_mask"][row].tolist()) if m]
        assert ids == expected
    pieces, before = trained_pieces(processor, out)
    assert pieces == [":", " ", "Zuh"] and before == -100


def test_without_split_the_space_fuses():
    processor = _FakeProcessor()
    out = make_collator(processor, False)([chat("Zuh tee")])
    pieces = [processor.tokenizer.decode([t]) for t in out["input_ids"][0].tolist()]
    at = pieces.index("Assistant")
    assert pieces[at:at + 3] == ["Assistant", ":", " Zuh"]


def answers_only(processor, batch):
    """What train_on_responses_only keeps: all that follows "Assistant:" up to the end of the turn."""
    ids, labels = batch["input_ids"], batch["labels"].clone()
    start = processor.tokenizer.encode("Assistant:")
    end = processor.tokenizer.encode("</s>")[0]
    for row, label in zip(ids.tolist(), labels):
        inside = False
        for i, token in enumerate(row):
            if not inside:
                label[i] = -100
            inside = (inside or row[max(i - len(start) + 1, 0):i + 1] == start) and token != end
    return {"labels": labels}


def make_answer_collator(processor, padding_side = "right"):
    processor.tokenizer.padding_side = padding_side
    collator = make_collator(processor, True)
    collator.train_on_responses_only = lambda batch: answers_only(processor, batch)
    return collator


def valid(batch, row):
    keep = batch["attention_mask"][row].bool()
    return [batch[key][row][keep].tolist() for key in ("input_ids", "labels")]


def trained(processor, batch, row = 0):
    return [processor.tokenizer.decode([t]) for t in valid(batch, row)[1] if t != -100]


def test_last_answer_of_a_long_chat_starts_where_generation_starts():
    processor = _FakeProcessor()
    out = make_answer_collator(processor)([chat("Zuh", "Hi")])
    messages = chat("Zuh", "Hi")["messages"]
    prompt = processor.apply_chat_template(messages[:-1], add_generation_prompt = True)
    assert valid(out, 0)[0] == processor.tokenizer.encode(prompt) + processor.tokenizer.encode("Hi</s>")
    # The earlier answer is part of the history, which generation also reads as one text.
    assert trained(processor, out) == [" Zuh", "</s>", "Hi", "</s>"]


@pytest.mark.parametrize("padding_side", ["right", "left"])
@pytest.mark.parametrize("neighbour", [
    chat("Hello", "Again"),
    {"messages": chat("Hello", "Again")["messages"][:-1]},  # ends with a question
])
def test_a_row_does_not_depend_on_its_neighbours(neighbour, padding_side):
    processor = _FakeProcessor()
    collator = make_answer_collator(processor, padding_side)
    row = chat("Zuh tee")
    alone = valid(collator([row]), 0)
    for batch in ([row, neighbour], [neighbour, row]):
        out = collator(batch)
        assert valid(out, batch.index(row)) == alone
        assert trained(processor, out, batch.index(row)) == ["Zuh", " tee", "</s>"]
        assert trained(processor, out, batch.index(neighbour)) == trained(processor, collator([neighbour]))


def test_chats_that_end_with_a_question_keep_the_full_text_path():
    processor = _FakeProcessor()
    messages = chat("Hello", "Again")["messages"][:-1]
    out = make_answer_collator(processor)([{"messages": messages}])
    assert out["input_ids"][0].tolist() == processor.tokenizer.encode(processor.apply_chat_template(messages))
    assert trained(processor, out) == [" Hello", "</s>"]


def test_a_long_chat_may_end_in_an_empty_answer():
    processor = _FakeProcessor()
    messages = chat("Hello", "Again")["messages"][:-1] + [{"role": "assistant", "content": []}]
    assert trained(processor, make_answer_collator(processor)([{"messages": messages}])) == [" Hello", "</s>", "</s>"]


@pytest.mark.parametrize("turns", [4, 3])
def test_an_unreadable_picture_stops_a_long_chat(turns):
    messages = chat("Hello", "Again")["messages"][:turns]
    messages[0]["content"].insert(0, {"type": "image", "image": "/no/such/picture.png"})
    with pytest.raises(FileNotFoundError):
        make_answer_collator(_FakeProcessor())([{"messages": messages}, chat("Zuh")])


def test_left_truncation_keeps_the_end_of_a_long_chat():
    processor = _FakeProcessor()
    collator = make_answer_collator(processor)
    processor.tokenizer.truncation_side = "left"
    collator.max_seq_length, collator.truncation = 6, True
    out = collator([chat("Hello", "Again")])
    assert trained(processor, out)[-2:] == [" Again", "</s>"]


def test_full_sequence_training_keeps_full_text_path():
    processor = _FakeProcessor()
    collator = make_collator(processor, True)
    collator.train_on_responses_only = None
    out = collator([chat("Zuh")])
    text = processor.apply_chat_template(chat("Zuh")["messages"])
    assert out["input_ids"][0].tolist() == processor.tokenizer.encode(text)
