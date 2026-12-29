# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""train_on_responses_only on one vision trainer leaves the collator of another trainer alone."""

import os
import pickle
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_vision_collator_pickle import ASSISTANT, ROW, USER, _Model, _Processor

from unsloth_zoo.dataset_utils import train_on_responses_only
from unsloth_zoo.vision_utils import UnslothVisionDataCollator


class _Collator(UnslothVisionDataCollator):
    """Everything after the tokenizer is the real collator."""

    __slots__ = ("tag",)

    def _collate(self, examples):
        ids = torch.tensor([ROW] * len(examples))
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}

    def __copy__(self):
        raise TypeError("not copyable")


def _trainer(collator):
    return SimpleNamespace(
        data_collator = collator, processing_class = collator.processor, train_dataset = [{}], eval_dataset = None
    )


def _labels(trainer):
    return trainer.data_collator([{}])["labels"][0].tolist()


def test_only_the_trainer_that_was_asked_masks_its_prompts():
    collator = _Collator(_Model(), _Processor())
    full, replies = _trainer(collator), _trainer(collator)
    assert train_on_responses_only(replies, USER, ASSISTANT) is replies
    masked = [-100, -100, -100, -100, 20, 21]
    assert _labels(replies) == masked and _labels(full) == ROW
    assert full.data_collator is collator and collator.train_on_responses_only is None
    # Asking twice keeps the first answer, also after a trip to a worker process.
    train_on_responses_only(replies, USER, ASSISTANT)
    replies.data_collator = pickle.loads(pickle.dumps(replies.data_collator))
    assert _labels(replies) == masked


@pytest.mark.parametrize("on_the_copy", [False, True])
def test_settings_changed_after_the_call_still_count(on_the_copy):
    collator = _Collator(_Model(), _Processor())
    trainer = _trainer(collator)
    train_on_responses_only(trainer, USER, ASSISTANT)
    (trainer.data_collator if on_the_copy else collator).ignore_index = -7
    collator.tag = "new"
    assert _labels(trainer) == [-7, -7, -7, -7, 20, 21]
    assert _labels(trainer) == [-7, -7, -7, -7, 20, 21] and trainer.data_collator.tag == "new"


def test_a_setting_of_the_trainers_own_copy_reaches_spawn_workers():
    collator = _Collator(_Model(), _Processor(), max_seq_length = 2048)
    trainer = _trainer(collator)
    train_on_responses_only(trainer, USER, ASSISTANT)
    trainer.data_collator.ignore_index, trainer.data_collator.max_seq_length = -7, 4096
    collator.pad_to_multiple_of = 512
    trainer.data_collator = pickle.loads(pickle.dumps(trainer.data_collator))
    assert _labels(trainer) == [-7, -7, -7, -7, 20, 21]
    assert trainer.data_collator.max_seq_length == 4096 and trainer.data_collator.pad_to_multiple_of == 512
