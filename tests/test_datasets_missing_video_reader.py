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
"""datasets before 4.8.4 beside torchvision 0.26+ (no torchvision.io.VideoReader): formatted rows stay readable."""
import importlib.metadata
import subprocess
import sys
from pathlib import Path

import pytest
import torch

datasets = pytest.importorskip("datasets")
from unsloth_zoo import dataset_utils  # noqa: F401  (clears the flag at import)
from unsloth_zoo.datasets_video_reader import patch_datasets_missing_video_reader


@pytest.mark.parametrize("fmt", ["numpy", "torch"])
def test_formatted_rows_are_readable_with_torchvision_loaded(fmt):
    pytest.importorskip("torchvision")
    rows = datasets.Dataset.from_dict({"input_ids": [[1, 2, 3], [4, 5, 6]]}).with_format(fmt)
    assert [int(x) for x in rows[0]["input_ids"]] == [1, 2, 3]
    assert torch.as_tensor(next(iter(rows.iter(batch_size = 2)))["input_ids"]).tolist() == [[1, 2, 3], [4, 5, 6]]


@pytest.mark.parametrize("datasets_version, torchvision_version, cleared", [
    ("4.3.0", "0.26.0+cu130", True), ("3.6.0", "0.29.2", True), ("4.8.3", "0.30.0", True),
    ("4.8.4", "0.29.2", False), ("5.2.0", "0.29.2", False), ("4.3.0", "0.25.0+cu128", False), ("4.3.0", None, False),
])
def test_only_the_pair_that_fails_is_touched(monkeypatch, datasets_version, torchvision_version, cleared):
    def version(name):
        found = {"datasets": datasets_version, "torchvision": torchvision_version}[name]
        if found is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return found
    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(datasets.config, "TORCHVISION_AVAILABLE", True)
    assert patch_datasets_missing_video_reader() is cleared
    assert datasets.config.TORCHVISION_AVAILABLE is not cleared


def test_the_cpu_backend_clears_it_too(monkeypatch):
    pytest.importorskip("trl")
    from unsloth_zoo.cpu import trainer
    called = []
    monkeypatch.setattr("unsloth_zoo.datasets_video_reader.patch_datasets_missing_video_reader", lambda: called.append(1))
    trainer.install_cpu_training_defaults()
    assert called == [1]


MLX_SCRIPT = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/tests"]
from mlx_simulation import simulate_mlx_on_torch
simulate_mlx_on_torch()
import datasets, torchvision
import unsloth_zoo.mlx.trainer as mlx_trainer
import mlx.nn as nn
rows = datasets.Dataset.from_dict({"input_ids": [[1, 2, 3], [4, 5, 6]]}).with_format("torch")
if sys.argv[2] == "MLXTrainer":
    class Tokenizer: eos_token_id = pad_token_id = 0; bos_token_id = None
    trainer = mlx_trainer.MLXTrainer(nn.Linear(2, 2), Tokenizer(), rows)
else:
    trainer = mlx_trainer.MLXDecisionTrainer(nn.Linear(2, 2), train_dataset = rows)
assert "unsloth_zoo.dataset_utils" not in sys.modules
assert [int(x) for x in trainer.train_dataset[0]["input_ids"]] == [1, 2, 3]
"""


@pytest.mark.parametrize("trainer", ["MLXTrainer", "MLXDecisionTrainer"])
def test_the_mlx_trainers_read_formatted_rows(trainer):
    pytest.importorskip("torchvision")
    root = str(Path(__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", MLX_SCRIPT, root, trainer], capture_output = True, text = True, timeout = 300)
    assert out.returncode == 0, out.stderr[-2000:]
