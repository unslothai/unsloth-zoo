# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="needs real MLX")
llama = pytest.importorskip("mlx_lm.models.llama", reason="needs mlx-lm")

from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402
from mlx_lm.tuner.utils import linear_to_lora_layers  # noqa: E402

from unsloth_zoo.mlx.distill import adapter_off_teacher  # noqa: E402
from unsloth_zoo.mlx.grpo import (  # noqa: E402
    GRPOSampling, completion_logps, create_grpo_batch_plan, grpo_distillation_teacher, grpo_terminal_logps,
)
from unsloth_zoo.mlx.trainer import MLXGRPOConfig, MLXGRPOTrainer  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Apple Silicon Metal")


def _lora_llama(dropout=0.0):
    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                                        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=64))
    model.freeze()
    linear_to_lora_layers(model, 2, {"rank": 4, "scale": 2.0, "dropout": dropout, "keys": ["self_attn.q_proj"]})
    return model


def _perturb(model, seed=1):
    mx.random.seed(seed)
    return model.update(tree_unflatten([(k, 0.05 * mx.random.normal(v.shape)) for k, v in
                                        tree_flatten(model.trainable_parameters()) if k.endswith("lora_b")]))


_TOKENIZER = SimpleNamespace(eos_token_id=2, pad_token_id=0, encode=lambda text, **_: [3 + ord(c) % 61 for c in text],
                             decode=lambda ids, **_: "".join(chr(97 + int(i) % 26) for i in ids),
                             save_pretrained=lambda *_: None)


def _grpo_plan(model, distillation, temperature=1.0, rewards=(), suppressed=(), **options):
    plan = create_grpo_batch_plan(
        [{"prompt": "abc", **({} if rewards else {"answer": 1})}, {"prompt": "hello"}], _TOKENIZER, num_generations=2, batch_size=2, steps_per_generation=2,
        num_iterations=1, grad_accum=2, sampling=GRPOSampling(max_tokens=6, temperature=temperature, suppressed=suppressed), max_seq_length=32,
        shuffle=False, num_batches=2, token_advantages=True, **options)
    plan.bind(model, list(rewards), trainer_state=SimpleNamespace(num_input_tokens_seen=0), distillation=distillation)
    return plan


def test_grpo_distillation_advantages_are_the_teacher_gap():
    model = _lora_llama(dropout=0.5)
    distillation = (0.5, grpo_distillation_teacher(teacher_policy=(policy := adapter_off_teacher(model, who="GRPO"))), None)
    # A fresh adapter samples from the teacher itself: every term is zero, whatever the plan's own scorer (CCE).
    plan = _grpo_plan(model, distillation, sample_weighting=(True, False), suppressed=(4, 5))
    plan._logps = lambda *args, own=plan._logps: own(*args) + 1.0
    batch, _, _, advantages, *_, weights = plan.materialize(0)
    assert (weights > 0).all().item()
    plan = _grpo_plan(model, distillation, sample_weighting=(True, False), rewards=[lambda completions, **_: [0, None] * (len(completions) // 2)])
    assert not plan.materialize(0)[-1].any().item()
    assert advantages.shape == (2, batch.shape[1] - 1) and mx.all(advantages == 0).item() and model.training
    plan = _grpo_plan(_perturb(model), distillation, temperature=0.7, skip_zero_advantage=True)
    for index in (0, 1):
        batch, lengths, _, advantages, *_ = plan.materialize(index)
        assert plan.skipped_stats(index) is None
        q = completion_logps(model.eval(), batch, 0.7)
        with policy.activate(model) as teacher:
            gap = np.array(q - completion_logps(teacher, batch, 1.0))
        steps = np.arange(gap.shape[1])
        expected = -0.5 * gap * [(steps >= prompt - 1) & (steps < end - 1) for prompt, end in np.array(lengths)]
        assert np.abs(np.array(advantages) - expected).max() < 1e-5 and np.abs(expected[1]).max() > 1e-4
    assert plan.pop_metrics()["distillation/teacher_kl"] > 0


@pytest.mark.parametrize("option", ["sampler_logprobs", "rollout_logprobs_as_old"])
def test_grpo_distillation_reads_the_rollouts_own_log_probs(option):
    model = _lora_llama()
    distillation = (0.5, grpo_distillation_teacher(teacher_policy=adapter_off_teacher(model, who="GRPO")), None)
    plan = _grpo_plan(model, distillation, temperature=0.7, **{option: True})
    plan._rollout_logps = lambda *args, own=plan._rollout_logps: [row + 1.0 for row in own(*args)]
    _, lengths, _, shifted, *_ = plan.materialize(1)
    generation = plan._current
    rescored = plan._distillation_advantages(generation.visit, generation.sequences, generation.prompt_lengths)
    for row, (prompt, end) in enumerate(np.array(lengths)):
        assert np.abs(np.array(shifted)[row, prompt - 1:end - 1] - rescored[2 + row][prompt - 1:] + 0.5).max() < 1e-4


@pytest.mark.parametrize("teacher", ["base", "separate"])
def test_grpo_trains_and_evaluates_on_a_teacher_alone(tmp_path, teacher):
    rows = [{"prompt": "abc"}, {"prompt": "hello"}]
    trainer = MLXGRPOTrainer(
        _perturb(_lora_llama()), _TOKENIZER, rows, eval_dataset=rows, teacher_model=None if teacher == "base" else _perturb(_lora_llama(), seed=2),
        args=MLXGRPOConfig(output_dir=str(tmp_path), unsloth_distillation_coef=1.0, rollout_logprobs_as_old=True, num_generations=2,
                           per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=2, logging_steps=1, eval_steps=1,
                           max_completion_length=6, max_seq_length=32, learning_rate=1e-2, weight_decay=0.0, save_steps=0))
    before = {name: mx.array(value) for name, value in tree_flatten(trainer.model.trainable_parameters())}
    trainer.train()
    logs = {name for entry in trainer.state.log_history for name in entry}
    assert "distillation/teacher_kl" in logs and any(name.startswith("eval") and name.endswith("teacher_kl") for name in logs)
    assert not any("reward" in name for name in logs)
    assert any(not mx.array_equal(before[name], value).item() for name, value in tree_flatten(trainer.model.trainable_parameters()))


def test_grpo_terminal_scores_keep_media(monkeypatch):
    from unsloth_zoo.mlx import utils

    model = _lora_llama()
    tokens = mx.array([[1, 2, 3], [1, 2, 3]])
    pixels = mx.array([1., -1.])[:, None, None]
    monkeypatch.setattr(utils, "_vlm_hidden_states", lambda model, batch:
                        batch["pixel_values"] * utils._forward_text_hidden_states(model, batch["input_ids"]))
    scored = grpo_terminal_logps(model, {"input_ids": tokens, "pixel_values": pixels}, 1.)
    assert scored.shape == (2, 2)
    assert mx.abs(scored[0] - scored[1]).max().item() > 1e-4
    filtered = grpo_terminal_logps(model, {"input_ids": tokens, "pixel_values": pixels}, 1., suppressed=(4, 5))
    assert (filtered > scored).all().item()


def test_grpo_terminal_set_and_separate_teacher():
    model, teacher = _perturb(_lora_llama()), _perturb(_lora_llama(), seed=2)
    tokens = mx.array([[1, 5, 2, 7, 9, 2], [1, 9, 9, 3, 2, 4]])
    probs = np.array(mx.softmax(model(tokens[:, :-1]) / 0.7, axis=-1))
    got = np.array(grpo_terminal_logps(model, tokens, 0.7, (2, 9)))
    for (row, step), target in np.ndenumerate(np.array(tokens)[:, 1:]):
        assert abs(got[row, step] - np.log(probs[row, step, [2, 9] if target in (2, 9) else [target]].sum())) < 1e-5
    with pytest.raises(ValueError, match="past the model's 64 logits"):
        grpo_terminal_logps(model, tokens, 0.7, (2, 64))
    stops = tuple(range(2, 34))
    plan = _grpo_plan(model, (1.0, grpo_distillation_teacher(teacher_policy=adapter_off_teacher(model)), stops))
    plan.materialize(0)
    rows = (plan._current.visit, plan._current.sequences, plan._current.prompt_lengths)
    score = lambda t: plan._score(lambda b, *_: grpo_terminal_logps(model, b, 1.0, t), *rows, None)  # noqa: E731
    # Rollout log-probs of the tokens themselves get the student's terminal gap added: the rescored term.
    tokens_only = score(None)
    assert any(np.abs(a - b).max() > 1e-4 for a, b in zip(tokens_only, score(stops)))
    for a, b in zip(plan._distillation_advantages(*rows), plan._distillation_advantages(*rows, tokens_only)):
        assert np.abs(a - b).max() < 1e-5
    assert not MLXGRPOTrainer(model, _TOKENIZER, [{"prompt": "a"}], args=MLXGRPOConfig(output_dir="o", unsloth_distillation_coef=1.0)).reward_funcs
    validate = lambda t: MLXGRPOTrainer._grpo_distillation_teacher(SimpleNamespace(  # noqa: E731
        _is_vlm=False, tokenizer=_TOKENIZER, model=model), SimpleNamespace(unsloth_distillation_coef=1.0), t)
    assert validate(teacher) is teacher and not teacher.training and validate("base") is None
    with pytest.raises(ValueError, match="being trained"):
        validate(model)
    separate = np.array(grpo_distillation_teacher(teacher_model=teacher)(model, tokens))
    assert np.abs(separate - np.array(grpo_terminal_logps(teacher, tokens, 1.0))).max() < 1e-5
    assert np.abs(separate - np.array(grpo_terminal_logps(model, tokens, 1.0))).max() > 1e-4


@pytest.mark.parametrize("kind", ["sft", "gkd", "seq_kd", "distillation"])
def test_sampled_distillation_trains_on_its_own_completions(tmp_path, monkeypatch, kind):
    from unsloth_zoo.mlx import generate
    from unsloth_zoo.mlx.trainer import (
        MLXDistillationConfig, MLXDistillationTrainer, MLXGKDConfig, MLXGKDTrainer, MLXTrainer, MLXTrainingConfig,
    )
    student, teacher, writers = _perturb(_lora_llama()), _perturb(_lora_llama(), seed=2), []
    sample = generate.generate_batch
    monkeypatch.setattr(generate, "generate_batch", lambda model, *args, **kwargs: writers.append(model) or sample(model, *args, **kwargs))
    common = dict(output_dir=str(tmp_path), per_device_train_batch_size=2, gradient_accumulation_steps=2, max_steps=2, logging_steps=1,
                  max_seq_length=32, learning_rate=1e-2, weight_decay=0.0, save_steps=0, report_to="none")
    rows = [{"input_ids": [5, 6, 7, 8, 9, 2], "labels": [-100, -100, -100, 8, 9, 2]}] * 4
    if kind == "sft":
        trainer = MLXTrainer(student, _TOKENIZER, rows, args=MLXTrainingConfig(
            gkd_lmbda=1.0, gkd_max_new_tokens=6, teacher_model_name_or_path="base", **common))
    elif kind == "distillation":
        prompts = [{"prompt": "abc"}, {"prompt": "hello"}]
        trainer = MLXDistillationTrainer(student, _TOKENIZER, prompts * 2, [{"prompt": "eval"}] * 2, teacher_model=teacher,
                                         args=MLXDistillationConfig(max_completion_length=6, eval_steps=1, log_completions=True, **common))
    else:
        trainer = MLXGKDTrainer(student, _TOKENIZER, rows, teacher_model=teacher, args=MLXGKDConfig(
            max_new_tokens=6, lmbda=float(kind == "gkd"), seq_kd=kind == "seq_kd", **common))
    before = {name: mx.array(value) for name, value in tree_flatten(student.trainable_parameters())}
    trainer.train()
    assert len(writers) == (6 if kind == "distillation" else 4) and all(model is (teacher if kind == "seq_kd" else student) for model in writers)
    if kind == "distillation":
        import pandas as pd

        folder = tmp_path / "completions"
        for step in (1, 2):
            train = pd.read_parquet(folder / f"completions_{step:05d}.parquet")
            held = pd.read_parquet(folder / f"eval_completions_{step:05d}.parquet")
            assert len(train) == 4 and len(held) == 2
            assert set(train.prompt).isdisjoint(held.prompt)
    assert any(not mx.array_equal(before[name], value).item() for name, value in tree_flatten(student.trainable_parameters()))
    logs = {name for entry in trainer.state.log_history for name in entry}
    assert (kind == "distillation") == ({"entropy", "eval_entropy", "completions/mean_length", "eval_completions/mean_length"} <= logs)
