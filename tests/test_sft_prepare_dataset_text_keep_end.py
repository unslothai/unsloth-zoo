# SPDX-License-Identifier: AGPL-3.0-only
"""Raw text rows honor truncation_mode = "keep_end", like prompt/completion and messages rows."""

import pytest
from datasets import Dataset

from unsloth_zoo.dataset_utils import sft_prepare_dataset

WORDS = "w1 w2 w3 w4 w5 w6 w7 w8"
FULL = list(range(1, 9))


class Tokenizer:
    pad_token_id = 0
    bos_token = None
    eos_token = None
    chat_template = None

    def __call__(self, texts, truncation = False, max_length = None, **kwargs):
        def encode(text):
            ids = [int(word[1:]) for word in text.split()]
            return ids[:max_length] if truncation else ids

        ids = encode(texts) if isinstance(texts, str) else [encode(text) for text in texts]
        mask = [1] * len(ids) if isinstance(texts, str) else [[1] * len(row) for row in ids]
        return {"input_ids": ids, "attention_mask": mask}


class Args:
    dataset_text_field = "text"
    dataset_num_proc = None
    packing = False

    def __init__(self, max_length, **overrides):
        self.max_length = max_length
        self.__dict__.update(overrides)


class Trainer:
    model = None
    data_collator = None


def prepare(max_length, formatting_func = None, **overrides):
    column = "text" if formatting_func is None else "raw"
    dataset = sft_prepare_dataset(
        Trainer(), Dataset.from_list([{column: WORDS}] * 2), Tokenizer(), Args(max_length, **overrides),
        False, formatting_func, "train",
    )
    row = dataset[0]
    assert len(row["attention_mask"]) == len(row["input_ids"])
    return list(row["input_ids"])


@pytest.mark.parametrize("formatting_func", [None, lambda batch: batch["raw"] if isinstance(batch["raw"], list) else [batch["raw"]]])
def test_keep_end_keeps_the_tail(formatting_func):
    ids = prepare(5, formatting_func, truncation_mode = "keep_end")
    assert ids == FULL[-5:]


@pytest.mark.parametrize("overrides", [{}, {"truncation_mode": "keep_start"}])
def test_keep_start_keeps_the_head(overrides):
    assert prepare(5, **overrides) == FULL[:5]


def test_short_rows_are_untouched():
    assert prepare(20, truncation_mode = "keep_end") == FULL
