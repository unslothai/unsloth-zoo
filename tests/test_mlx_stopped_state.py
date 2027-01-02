# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

if "mlx_simulation" in (getattr(mx, "__file__", "") or ""):
    pytest.skip("mlx.core is the tests/mlx_simulation stub, not real MLX", allow_module_level = True)

from transformers import TrainerCallback  # noqa: E402

from unsloth_zoo.mlx.grpo import AdaptiveEntropy  # noqa: E402
from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig  # noqa: E402
from unsloth_zoo.mlx.utils import (  # noqa: E402
    FiniteTextBatchPlan, _FiniteTextRow, save_optimizer_state, save_trainable_adapters, save_trainer_state,
)


class _DropoutLM(nn.Module):

    def __init__(self):
        super().__init__()
        self._config = {"tie_word_embeddings": False}
        mx.random.seed(1)
        self.embed, self.proj = nn.Embedding(64, 32), nn.Linear(32, 64)
        self.dropout = nn.Dropout(0.5)

    def __call__(self, input_ids):
        return self.proj(self.dropout(self.embed(input_ids)))


class _Stop(TrainerCallback):

    def __init__(self, inside_the_window, best_step = None):
        self.inside_the_window, self.best_step = inside_the_window, best_step

    def on_step_end(self, args, state, control, **kwargs):
        mx.random.uniform()
        if state.global_step == 1 and self.best_step:
            save_trainable_adapters(self.trainer.model, f"{args.output_dir}/best")
            self.trainer._best_step, self.trainer._best_metric = self.best_step, 0.5
            args.load_best_model_at_end = True
        if state.global_step == 2 and self.inside_the_window is False:
            self.trainer.stop_requested = True

    def on_substep_end(self, args, state, control, **kwargs):
        if state.global_step == 2 and self.inside_the_window:
            self.trainer.stop_requested = True


def _run(output, stop = None, resume = None, compile = False):
    mx.random.seed(5)
    stop, scheduled = stop or _Stop(None), stop is None
    trainer = MLXTrainer(
        _DropoutLM(),
        SimpleNamespace(pad_token_id = 99, eos_token_id = 2),
        [],
        args = MLXTrainingConfig(
            max_steps = 4,
            save_steps = 2 if scheduled else 0,
            gradient_accumulation_steps = 2,
            learning_rate = 1e-2,
            compile = compile,
            use_cce = False,
            gradient_checkpointing = False,
            cast_norm_output_to_input_dtype = False,
            disable_memory_limits = True,
            logging_steps = 1,
            output_dir = str(output),
        ),
        callbacks = [stop],
    )
    stop.trainer = trainer
    trainer.args.include_num_input_tokens_seen = True
    rows = tuple(_FiniteTextRow(tuple(range(1, 11)), offset = 1, labels = None) for _ in range(8))
    trainer._batches = FiniteTextBatchPlan(
        rows, tuple((index,) for index in range(8)), max_seq_length = 64, pad_id = 99
    )
    trainer.save_model = lambda *_args, **_kwargs: None
    assert trainer.train(resume_from_checkpoint = resume)["compile_scope"] == ("full_step" if compile else "none")
    return trainer


@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("inside_the_window", [False, True])
def test_a_stopped_run_goes_on_like_one_that_did_not_stop(
    tmp_path, monkeypatch, inside_the_window, compile
):
    optimizers = []
    build = MLXTrainer._build_optimizer
    monkeypatch.setattr(
        MLXTrainer,
        "_build_optimizer",
        lambda self, *args, **kwargs: optimizers.append(build(self, *args, **kwargs)) or optimizers[-1],
    )
    whole = _run(tmp_path / "whole", compile = compile)
    assert whole.stopped_state is None

    stopped = _run(tmp_path / "stopped", stop = _Stop(inside_the_window), compile = compile)
    state = stopped.stopped_state
    scheduled = json.loads((tmp_path / "whole" / "checkpoint-2" / "trainer_state.json").read_text())
    assert state["global_step"] == 2 and state.keys() == scheduled.keys()
    for name in scheduled.keys() - {"log_history"}:
        assert json.loads(json.dumps(state[name])) == scheduled[name], name

    checkpoint = tmp_path / "stopped" / "checkpoint-2"
    checkpoint.mkdir(parents = True)
    save_trainable_adapters(stopped.model, str(checkpoint))
    save_optimizer_state(optimizers[-1], str(checkpoint))
    save_trainer_state(state, str(checkpoint))
    resumed = _run(tmp_path / "resumed", resume = str(checkpoint), compile = compile)
    assert resumed._train_loss_history == pytest.approx(whole._train_loss_history, abs = 1e-6)


def test_resume_true_goes_on_from_the_highest_checkpoint(tmp_path):
    whole = _run(tmp_path)
    (tmp_path / "checkpoint-4").rename(tmp_path / "checkpoint-4.old")
    (tmp_path / "checkpoint-9").touch()
    resumed = _run(tmp_path, resume = True)
    assert resumed._resume_from_checkpoint == str(tmp_path / "checkpoint-2")
    assert resumed._train_loss_history == pytest.approx(whole._train_loss_history, abs = 1e-6)


def test_resume_true_needs_a_complete_last_checkpoint(tmp_path):
    with pytest.raises(ValueError, match = "no checkpoint in"):
        _run(tmp_path, resume = True)
    _run(tmp_path)
    (tmp_path / "checkpoint-10").mkdir()
    with pytest.raises(RuntimeError, match = "checkpoint-10.*missing resume state"):
        _run(tmp_path, resume = True)


def test_the_state_of_a_stopped_run_has_the_best_step(tmp_path):
    trainer = _run(tmp_path / "run", stop = _Stop(False))
    trainer._best_step, trainer._best_metric, trainer._es_patience_counter = 1, 0.5, 3
    state = trainer._resume_state([(1, 2)], 4.0, 8)
    assert (state["best_step"], state["best_metric"], state["es_patience_counter"]) == (1, 0.5, 3)
    assert state["mlx_rng_keys"] == [(1, 2)] and state["train_loss_token_total"] == 8


@pytest.mark.parametrize("best_step", [1, 2])
def test_no_state_when_the_adapter_went_back_to_an_earlier_best_step(tmp_path, best_step):
    state = _run(tmp_path / "run", stop = _Stop(False, best_step)).stopped_state
    assert state is None if best_step == 1 else state["best_step"] == 2


def test_the_state_of_a_grpo_run_has_its_entropy_and_resampling_in_the_file_order(tmp_path):
    trainer = _run(tmp_path / "run")
    state = trainer._resume_state([(1, 2)], 4.0, 8, {"epoch": 1}, AdaptiveEntropy(0.1, 0.2))
    assert state["no_positive_resampling"] == {"epoch": 1}
    assert state["grpo_entropy"] == {"coefficient": 0.1, "last_entropy": 0.2}
    names = list(state)
    assert names.index("no_positive_resampling") == names.index("num_input_tokens_seen") - 1
    assert names[-3:] == ["mlx_rng_keys", "grpo_entropy", "preference_reference"]
