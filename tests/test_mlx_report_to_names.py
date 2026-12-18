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


"""report_to wandb and tensorboard on the MLX trainer use run_name and logging_dir."""

from __future__ import annotations

import sys
import types

import pytest
import torch


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    """No teardown: later files hold references to the mlx modules."""
    from mlx_simulation import simulate_mlx_on_torch

    simulate_mlx_on_torch()


@pytest.fixture
def fake_loggers(monkeypatch):
    seen = {}

    class _Run:
        def log(self, *a, **k):
            pass

    wandb = types.ModuleType("wandb")
    wandb.init = lambda **kwargs: seen.update(wandb=kwargs) or _Run()
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    class _Writer:
        def __init__(self, log_dir=None, **kwargs):
            seen["tensorboard"] = log_dir

    tb = types.ModuleType("torch.utils.tensorboard")
    tb.SummaryWriter = _Writer
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", tb)
    monkeypatch.setattr(torch.utils, "tensorboard", tb, raising=False)
    return seen


def _setup(output_dir, **config_kwargs):
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.eval_dataset = None
    trainer.args = MLXTrainingConfig(
        output_dir=output_dir, report_to=["wandb", "tensorboard"], **config_kwargs
    )
    trainer._ensure_callback_args_compat()
    trainer._step_callbacks = []
    trainer._eval_callbacks = []
    trainer.add_step_callback = trainer._step_callbacks.append
    trainer.add_eval_callback = trainer._eval_callbacks.append
    trainer._setup_report_to_callbacks()


def test_run_name_and_logging_dir_are_used(fake_loggers, tmp_path):
    _setup(str(tmp_path), run_name="my-run", logging_dir=str(tmp_path / "tb"))
    assert fake_loggers["wandb"]["name"] == "my-run"
    assert fake_loggers["tensorboard"] == str(tmp_path / "tb")


def test_defaults_are_unchanged(fake_loggers, tmp_path):
    _setup(str(tmp_path))
    assert fake_loggers["wandb"]["name"] is None
    assert fake_loggers["tensorboard"] == str(tmp_path / "runs")
