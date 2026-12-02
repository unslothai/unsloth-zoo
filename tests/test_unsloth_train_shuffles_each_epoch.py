# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved.

"""unsloth_train must shuffle the data every epoch, as transformers.Trainer does; it read the rows in stored order on
every epoch, so a dataset sorted by source or length always trained in that order."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("accelerate")  # TrainingArguments needs it; absent on MLX-only installs
import torch
from transformers import TrainingArguments

import unsloth_zoo.training_utils as training_utils

_ROWS = 16
_BATCH = 4


class _TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(torch_dtype = torch.float32, dtype = torch.float32)
        self.embed = torch.nn.Embedding(_ROWS + 4, 8)
        self.head = torch.nn.Linear(8, _ROWS + 4)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, labels, n_items = None):
        logits = self.head(self.embed(input_ids)).float()
        return SimpleNamespace(loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1)))


def _epoch_orders(tmp_path, seed, epochs = 2, data_seed = None):
    seen = []

    def collate(rows):
        seen.append([row["row"] for row in rows])
        ids = torch.tensor([[row["row"], 1, 2] for row in rows])
        return {"input_ids": ids, "labels": ids.clone()}

    trainer = SimpleNamespace(
        args = TrainingArguments(
            output_dir = str(tmp_path), report_to = "none", use_cpu = True, dataloader_pin_memory = False,
            per_device_train_batch_size = _BATCH, num_train_epochs = epochs, seed = seed, data_seed = data_seed,
        ),
        model = _TinyLM(),
        train_dataset = [{"row": row} for row in range(_ROWS)],
        data_collator = collate,
    )
    training_utils.unsloth_train(trainer)
    per_epoch = _ROWS // _BATCH
    return [
        [row for batch in seen[epoch * per_epoch:(epoch + 1) * per_epoch] for row in batch] for epoch in range(epochs)
    ]


def test_each_epoch_sees_every_row_once_in_a_new_order(tmp_path):
    first, second = _epoch_orders(tmp_path, seed = 3407)
    assert sorted(first) == sorted(second) == list(range(_ROWS))
    assert first != list(range(_ROWS)) and second != list(range(_ROWS))
    assert first != second


def test_the_shuffle_follows_the_seed(tmp_path):
    assert _epoch_orders(tmp_path, seed = 11) == _epoch_orders(tmp_path, seed = 11)
    assert _epoch_orders(tmp_path, seed = 11) != _epoch_orders(tmp_path, seed = 12)


def test_data_seed_wins_over_seed(tmp_path):
    assert _epoch_orders(tmp_path, seed = 11, data_seed = 1) == _epoch_orders(tmp_path, seed = 12, data_seed = 1)
    assert _epoch_orders(tmp_path, seed = 11, data_seed = 1) != _epoch_orders(tmp_path, seed = 11, data_seed = 2)
