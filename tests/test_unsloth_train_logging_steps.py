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


"""unsloth_train reads logging_steps like Trainer: below 1 it is a ratio of the total steps, and 0 never logs."""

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
    # 0.5 of 10 steps is every 5th step, not every step.
    assert _logged_steps(tmp_path, 0.5) == [0, 5]


def test_zero_logging_steps_never_logs(tmp_path):
    # logging_steps = 0 is valid with logging_strategy = "no"; it used to raise ZeroDivisionError.
    assert _logged_steps(tmp_path, 0) == []
