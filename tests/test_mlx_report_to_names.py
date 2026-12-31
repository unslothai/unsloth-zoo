# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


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


def test_grpo_reports_only_public_reward_settings(fake_loggers, tmp_path):
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig, MLXTrainer

    trainer = MLXTrainer.__new__(MLXTrainer)
    options = dict(token="private-option", use_auth_token="private-option", dtype="float32")
    args = trainer.args = MLXGRPOConfig(
        output_dir=str(tmp_path), report_to="wandb", model_init_kwargs=options,
    )
    trainer.add_step_callback = trainer.add_eval_callback = lambda callback: None
    trainer._setup_report_to_callbacks()
    for config in (fake_loggers["wandb"]["config"], args.to_dict()):
        assert config["model_init_kwargs"] == {"dtype": "float32"}
    for text in (repr(args), args.to_json_string(), str(args.to_sanitized_dict())):
        assert "private-option" not in text
    assert args.model_init_kwargs["token"] == args.model_init_kwargs["use_auth_token"] == "private-option"


def test_wandb_config_names_servers_without_their_login(fake_loggers, tmp_path):
    from unsloth_zoo.mlx.trainer import MLXAsyncDistillationConfig, _without_url_logins

    args = MLXAsyncDistillationConfig(output_dir="o", teacher_server_urls={"a": "https://user:pass@host"})
    assert "pass@" not in repr(args) + args.to_json_string() + str(args.to_sanitized_dict())
    assert args.teacher_server_urls["a"] == "https://user:pass@host"
    assert _without_url_logins(['{"x":1}', args.teacher_server_urls]) == ['{"x":1}', {"a": "https://host"}]
    held = {"m": "https://me:p@s s@host:80/v1", "q": "http://h?to=a@b", "json": r'{"a": "http:\/\/me:pw\u0040a", "b": "http://b/x@y"}', "n": 3}
    assert _without_url_logins(held) == {"m": "https://host:80/v1", "q": "http://h?to=a@b", "json": '{"a": "http://a", "b": "http://b/x@y"}', "n": 3}
    _setup(str(tmp_path), run_name="http://me:pw@host")
    assert fake_loggers["wandb"]["config"]["run_name"] == fake_loggers["wandb"]["name"] == "http://host"
