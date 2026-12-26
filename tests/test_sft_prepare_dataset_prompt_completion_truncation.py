# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
from datasets import Dataset

from unsloth_zoo.dataset_utils import sft_prepare_dataset

PROMPT = "p1 p2 p3 p4 p5 p6"
COMPLETION = "c1 c2 c3 c4"
IDS = {word: i + 1 for i, word in enumerate((PROMPT + " " + COMPLETION).split())}
FULL = [IDS[word] for word in (PROMPT + " " + COMPLETION).split()]
COMPLETION_IDS = FULL[-4:]


class Tokenizer:
    pad_token_id = 0
    bos_token = None
    eos_token = None
    chat_template = None

    def __call__(self, texts, add_special_tokens = True, **kwargs):
        if isinstance(texts, str):
            return {"input_ids": [IDS[word] for word in texts.split()]}
        return {"input_ids": [[IDS[word] for word in text.split()] for text in texts]}


class Args:
    dataset_text_field = "text"
    dataset_num_proc = None
    completion_only_loss = True
    packing = False

    def __init__(self, max_length, **overrides):
        self.max_length = max_length
        self.__dict__.update(overrides)


class Trainer:
    model = None
    data_collator = None
    completion_only_loss = True


def run(rows, max_length, **overrides):
    trainer = Trainer()
    trainer.completion_only_loss = overrides.get("completion_only_loss", True)
    return sft_prepare_dataset(
        trainer, rows, Tokenizer(), Args(max_length, **overrides), False, None, "train",
    )


def prepare(max_length, **overrides):
    row = run(Dataset.from_list([{"prompt": PROMPT + " ", "completion": COMPLETION}] * 2), max_length, **overrides)[0]
    # TRL >= 1.7 folds completion_mask into labels; older TRL keeps the column.
    keep = row["labels"] if "labels" in row else row["completion_mask"]
    trained = [t for t, k in zip(row["input_ids"], keep) if k not in (0, -100)]
    return list(row["input_ids"]), trained


def test_keep_end_keeps_the_tail():
    ids, trained = prepare(7, truncation_mode = "keep_end")
    assert ids == FULL[-7:]
    assert trained == COMPLETION_IDS


def test_keep_start_is_the_default():
    ids, trained = prepare(7)
    assert ids == FULL[:7]
    assert trained == FULL[6:7]
    assert prepare(7, truncation_mode = "keep_start")[0] == FULL[:7]


def test_no_max_length_keeps_the_whole_row():
    ids, trained = prepare(None)
    assert ids == FULL
    assert trained == COMPLETION_IDS


MIXED = [
    {"prompt": "p1 p2 ", "completion": "c1 c2"},
    {"prompt": PROMPT + " p1 ", "completion": COMPLETION},
]


@pytest.mark.parametrize("streaming", [False, True])
def test_rows_without_a_completion_token_are_dropped(streaming):
    rows = Dataset.from_list(MIXED)
    out = list(run(rows.to_iterable_dataset() if streaming else rows, 7))
    assert [len(row["input_ids"]) for row in out] == [4]


def test_full_sequence_loss_keeps_prompt_only_rows():
    out = run(Dataset.from_list(MIXED), 7, completion_only_loss = False)
    assert [len(row["input_ids"]) for row in out] == [4, 7]


def test_split_with_no_row_left_is_empty():
    assert len(run(Dataset.from_list(MIXED[1:]), 7)) == 0


def test_unsloth_truncation_guard_anchor_is_kept():
    # unsloth's SFTTrainer patch _require_replace()s this line.
    import inspect
    assert inspect.getsource(sft_prepare_dataset).count("if do_truncation and max_seq_length > 0:") == 1
