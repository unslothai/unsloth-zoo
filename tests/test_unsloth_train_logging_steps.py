# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import contextlib
import io
import types

import pytest
import torch
from transformers import TrainingArguments

from unsloth_zoo.training_utils import unsloth_train

MAX_STEPS = 10


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.config = types.SimpleNamespace(dtype = torch.bfloat16, torch_dtype = torch.bfloat16)

    def forward(self, input_ids = None, labels = None, n_items = None):
        return types.SimpleNamespace(loss = (self.w * 0 + 1.0).sum())


def _collate(features):
    return {
        "input_ids": torch.stack([f["input_ids"] for f in features]),
        "labels": torch.stack([f["labels"] for f in features]),
    }


def _logged_steps(tmp_path, logging_steps):
    args = TrainingArguments(
        output_dir = str(tmp_path),
        max_steps = MAX_STEPS,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 1,
        logging_steps = logging_steps,
        logging_strategy = "steps" if logging_steps else "no",
        report_to = [],
        use_cpu = True,
    )
    data = [{"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([1, 2, 3])}] * MAX_STEPS
    trainer = types.SimpleNamespace(
        args = args, model = _TinyModel(), train_dataset = data, data_collator = _collate, tokenizer = None
    )
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        unsloth_train(trainer)
    steps = []
    for line in out.getvalue().splitlines():
        head, _, tail = line.partition(", ")
        if head.isdigit() and tail.replace(".", "", 1).isdigit():
            steps.append(int(head))
    return steps


def test_integer_logging_steps(tmp_path):
    assert _logged_steps(tmp_path, 5) == [0, 5]


def test_fractional_logging_steps_is_a_ratio_of_total_steps(tmp_path):
    assert _logged_steps(tmp_path, 0.5) == [0, 5]


def test_zero_logging_steps_never_logs(tmp_path):
    assert _logged_steps(tmp_path, 0) == []
