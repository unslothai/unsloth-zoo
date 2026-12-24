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

"""On real MLX: the reward model, its TRL preprocessing and pairwise loss, and the reward trainer."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip("needs real MLX", allow_module_level = True)

import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import gpt2, gpt_neox, qwen3  # noqa: E402

from unsloth_zoo.mlx.loader import linear_to_lora_layers  # noqa: E402
from unsloth_zoo.mlx.utils import mlx_training_patches_active  # noqa: E402
from unsloth_zoo.mlx.reward import (  # noqa: E402
    MLXRewardConfig, MLXRewardModel, MLXRewardTrainer, _sequence_ends, load_reward_model, prepare_reward_dataset, reward_loss,
)

PAD, EOS, VOCAB = 0, 1, 64


def _decoder(seed = 0, lora = True):
    mx.random.seed(seed)
    model = qwen3.Model(qwen3.ModelArgs(model_type = "qwen3", hidden_size = 32, num_hidden_layers = 2, intermediate_size = 64,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16, rms_norm_eps = 1e-6, vocab_size = VOCAB,
        max_position_embeddings = 128, rope_theta = 10000.0, tie_word_embeddings = True))
    mx.eval(model.parameters())
    if lora:
        model.freeze()
        linear_to_lora_layers(model, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "mlp.up_proj"]})
    return model


def _Tokenizer(pad = True):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"<pad>": PAD, "<eos>": EOS, **{f"t{i}": i for i in range(2, VOCAB)}}, unk_token = "t2"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object = backend, eos_token = "<eos>", **({"pad_token": "<pad>"} if pad else {}))


def _hf_last_token(ids, pad):
    return (torch.arange(ids.shape[-1]) * (torch.tensor(np.array(ids)) != pad).to(torch.int32)).argmax(-1).numpy()


def test_reward_reads_the_token_transformers_reads():
    # Row 1 ends with a pad-equal token and holds one inside; row 2 is padding alone.
    ids = mx.array([[5, 6, 7, PAD], [5, PAD, 7, PAD], [PAD, PAD, PAD, PAD], [9, 9, 9, 9]])
    assert _sequence_ends(ids, PAD).tolist() == _hf_last_token(ids, PAD).tolist()
    model = MLXRewardModel(_decoder(), pad_token_id = PAD)
    hidden = model.hidden_states(ids).astype(mx.float32)
    expected = hidden[mx.arange(4), mx.array(_hf_last_token(ids, PAD))] @ model.score.weight.T
    assert np.allclose(np.array(model(ids)), np.array(expected), atol = 1e-5)
    gpt = gpt2.Model(gpt2.ModelArgs("gpt2", n_ctx = 16, n_embd = VOCAB, n_head = 2, n_layer = 1, n_positions = 16, layer_norm_epsilon = 1e-5, vocab_size = VOCAB))
    assert MLXRewardModel(gpt, pad_token_id = PAD)(ids).shape == (4, 1), "GPT-2 names its width n_embd, here equal to its vocabulary"
    neox = gpt_neox.Model(gpt_neox.ModelArgs("gpt_neox", 16, 8, 2, 1, 1e-5, VOCAB, 10000.0, 1.0))
    linear_to_lora_layers(neox, 1, {"rank": 2, "scale": 1.0, "dropout": 0.5, "keys": ["mlp.dense_h_to_4h", "attention.query_key_value"]})
    [setattr(m, "lora_b", mx.ones_like(m.lora_b)) for _, m in neox.named_modules() if hasattr(m, "lora_b")]  # dropout now bites
    (frozen := next(m for _, m in neox.named_modules() if isinstance(m, nn.Dropout))).eval()
    with pytest.raises(ValueError, match = "hidden states"):  # its hidden-state path ends at the logits
        MLXRewardModel(neox)
    assert neox.training and not frozen.training, "each module's mode is restored"


@pytest.mark.parametrize("margin, center", [(None, None), ([0.5, -1.0, 2.0], 0.01)])
def test_pairwise_loss_is_trls(margin, center):
    chosen, rejected = [0.3, -1.2, 2.0], [0.1, 0.5, -0.7]
    c, r = torch.tensor(chosen), torch.tensor(rejected)
    expected = -torch.nn.functional.logsigmoid(c - r - (0 if margin is None else torch.tensor(margin))).mean()
    expected = expected + (0 if center is None else center * torch.mean((c + r) ** 2))
    got = reward_loss(mx.array(chosen), mx.array(rejected), None if margin is None else mx.array(margin), center)
    assert got.item() == pytest.approx(expected.item(), rel = 1e-6)


def test_dataset_accepts_every_trl_tokenized_column_layout_and_drops_long_pairs():
    rows = [{"chosen_ids": [2, 3], "rejected_ids": [4]}, {"chosen_input_ids": [2, 3, 5], "rejected_input_ids": [4], "margin": 0.5},
            {"input_ids_chosen": [2], "input_ids_rejected": [4, 4, 4, 4]}]
    assert prepare_reward_dataset(rows, _Tokenizer(), max_length = 3) == [
        {"chosen_ids": [2, 3], "rejected_ids": [4]}, {"chosen_ids": [2, 3, 5], "rejected_ids": [4], "margin": 0.5}]
    # An eos_token override reaches chat templates that render eos_token.
    tokenizer = _Tokenizer()
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{{ eos_token }}"
    chat = [{"chosen": [{"role": "user", "content": "t5"}], "rejected": [{"role": "user", "content": "t6"}],
             "tools": "[]", "chat_template_kwargs": {"tools": None}}]
    assert prepare_reward_dataset(chat, tokenizer, eos_token = "t9") == [{"chosen_ids": [5, 9], "rejected_ids": [6, 9]}]
    chat[0]["chat_template_kwargs"] = {"truncation": True, "max_length": 1}
    assert prepare_reward_dataset(chat, tokenizer, max_length = 1) == [{"chosen_ids": [5], "rejected_ids": [6]}]


def _pairs(count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        prefix = rng.integers(2, VOCAB, rng.integers(2, 6)).tolist()
        rows.append({"chosen_ids": prefix + [7, EOS], "rejected_ids": prefix + rng.integers(2, VOCAB, 2).tolist() + [8, EOS]})
    return rows


def _trainer(tmp_path, **overrides):
    config = MLXRewardConfig(**{
        "output_dir": str(tmp_path), "max_steps": 8, "per_device_train_batch_size": 4, "gradient_accumulation_steps": 1,
        "learning_rate": 3e-3, "warmup_steps": 0, "logging_steps": 2, "eval_steps": 4, "save_steps": 4,
        "weight_decay": 0.0, "seed": 3, "max_length": 32, **overrides,
    })
    return MLXRewardTrainer(_decoder(), args = config, train_dataset = _pairs(24, 0), eval_dataset = _pairs(8, 1),
                            processing_class = _Tokenizer())


def test_trainer_logs_trl_metrics_saves_and_resumes_to_the_same_weights(tmp_path, monkeypatch):
    from transformers import TrainerCallback

    seen, active, forward = [], [], MLXRewardModel.hidden_states
    monkeypatch.setattr(MLXRewardModel, "hidden_states", lambda self, ids: active.append(mlx_training_patches_active()) or forward(self, ids))

    class Record(TrainerCallback):
        on_log = lambda self, args, state, control, logs = None, **kwargs: seen.append(dict(logs))

    trainer = _trainer(tmp_path / "full")
    reseeded = _trainer(tmp_path / "reseeded", seed = 4)
    orders = [sum(run._epoch_batches(epoch), []) for run, epoch in ((trainer, 0), (trainer, 0), (trainer, 1), (reseeded, 0))]
    assert orders[0] == orders[1] and orders[0] not in (*orders[2:4], sorted(orders[0])) and sorted(orders[2]) == list(range(24)), "each epoch shuffles by the seed"
    trainer.callback_handler.add_callback(Record())
    before = {k: np.array(v) for k, v in tree_flatten(trainer.model.trainable_parameters())}
    trainer.train()
    after = dict(tree_flatten(trainer.model.trainable_parameters()))
    assert any(np.abs(np.array(after[k]) - v).max() > 0 for k, v in before.items() if k.endswith("lora_b"))
    assert np.abs(np.array(after["score.weight"]) - before["score.weight"]).max() > 0
    train_logs, eval_logs = ([log for log in seen if key in log] for key in ("learning_rate", "eval_loss"))
    assert len(train_logs) == 4 and {"accuracy", "margin", "mean_reward", "num_tokens"} <= set(train_logs[0])
    assert len(eval_logs) == 2 and {"eval_accuracy", "eval_margin"} <= set(eval_logs[-1])
    score = lambda key: np.array([trainer.model(mx.array([row[key]])).item() for row in _pairs(8, 1)])
    assert (score("chosen_ids") > score("rejected_ids")).mean() > 0.5
    assert (tmp_path / "full" / "checkpoint-4" / "trainable.safetensors").is_file() and True in active and not mlx_training_patches_active()

    resumed = _trainer(tmp_path / "full")
    resumed.train(resume_from_checkpoint = str(tmp_path / "full" / "checkpoint-4"))
    again = dict(tree_flatten(resumed.model.trainable_parameters()))
    assert all(np.allclose(np.array(again[name]), np.array(value), atol = 1e-6) for name, value in after.items())
    still = _trainer(tmp_path / "still", max_steps = 1, save_steps = 0)
    still.args.learning_rate, head = 0.0, np.array(still.model.score.weight)
    still.train()
    assert np.array_equal(np.array(still.model.score.weight), head), "the head trains at args.learning_rate as set before train()"


def test_evaluate_tokenizes_raw_rows_and_reads_rewards_before_the_metrics_hook(tmp_path):
    decoder = _decoder()
    decoder._tokenizer = _Tokenizer()
    rows = [{"chosen": "t5 t7", "rejected": "t5 t8"}, {"prompt": "t3 ", "chosen": "t9", "rejected": "t4 t4"},
            {"chosen": "t6", "rejected": "t11 t12 t13"}, {"chosen": "t20 t21", "rejected": "t22"}]
    trainer = MLXRewardTrainer(decoder, args = MLXRewardConfig(output_dir = str(tmp_path), max_length = 32, per_device_eval_batch_size = 4),
        eval_dataset = {"held": rows}, compute_metrics = lambda prediction: {"picked": float((prediction.predictions == 0).mean())},
        preprocess_logits_for_metrics = lambda logits, labels: logits.argmax(axis = 1))
    metrics = trainer.evaluate(eval_dataset = rows, ignore_keys = ["past_key_values"])
    assert metrics["eval_accuracy"] == metrics["eval_picked"] and metrics["eval_num_tokens"] == 0
    held = trainer.evaluate()
    assert held["eval_held_picked"] == held["eval_accuracy"] == trainer.evaluate("held")["eval_accuracy"] == metrics["eval_accuracy"]
    trainer.compute_metrics = lambda prediction: {"accuracy": -1.0}
    # As TRL 1.x: built-ins log as eval_* whatever the prefix, replacing a same-named custom metric only there.
    split = trainer.evaluate()
    assert split["eval_held_accuracy"] == -1.0 and split["eval_accuracy"] == metrics["eval_accuracy"]
    other = trainer.evaluate(eval_dataset = rows, metric_key_prefix = "heldout")
    assert other["heldout_accuracy"] == -1.0 and other["eval_accuracy"] == metrics["eval_accuracy"]
    trainer._update_callback_best_metric = (best := []).append
    trainer.evaluate(eval_dataset = {"a": rows, "b": rows[:2]})
    assert len(best) == 1 and {"eval_a_loss", "eval_b_loss"} <= set(best[0])
    trainer.compute_metrics = lambda prediction: (  # a metrics hook that itself predicts
        setattr(trainer, "compute_metrics", None) or {"accuracy": -1.0, "inner": trainer.predict(rows[:2]).metrics["test_accuracy"]})
    assert trainer.evaluate(eval_dataset = rows)["eval_accuracy"] == metrics["eval_accuracy"]
    trainer.compute_metrics = trainer.preprocess_logits_for_metrics = None
    trainer.args.per_device_eval_batch_size = 3
    output = trainer.predict(rows)
    batches = output.predictions[:3], output.predictions[3:]
    for key, stat in (("accuracy", lambda b: (b[:, 0] > b[:, 1]).mean()), ("max_reward", np.max), ("min_reward", np.min)):
        assert output.metrics[f"test_{key}"] == pytest.approx(np.mean([stat(b) for b in batches]), rel = 1e-5), "TRL averages per batch"
    trainer.args.max_length = 1
    with pytest.raises(ValueError, match = "max_length=1"):
        trainer.evaluate(eval_dataset = rows)
    # As TRL: the eos_token override lands on the tokenizer before padding falls back to EOS.
    tokenizer = _Tokenizer(pad = False)
    no_pad = MLXRewardTrainer(_decoder(), args = MLXRewardConfig(output_dir = str(tmp_path), eos_token = "t9"),
                              processing_class = tokenizer)
    assert no_pad.pad_token_id == 9 and (tokenizer.eos_token, tokenizer.pad_token) == ("t9", "t9")


def test_head_saves_and_refuses_a_model_of_another_width(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import loader

    model = MLXRewardModel(_decoder(), pad_token_id = PAD, seed = 1)
    model.save_head(tmp_path)
    calls = []
    monkeypatch.setattr(loader.FastMLXModel, "from_pretrained", lambda path, **kwargs: calls.append(kwargs) or (_decoder(2, False), None))
    fresh, _ = load_reward_model(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}")
    load_reward_model(tmp_path)
    assert calls == [{"dtype": "float32", "text_only": True, "load_in_4bit": False}, {"dtype": "float32", "text_only": True}], "reloads as saved"
    assert np.array_equal(np.array(fresh.score.weight), np.array(model.score.weight))
    other = MLXRewardModel(_decoder(), pad_token_id = PAD)
    other.score = nn.Linear(16, 1, bias = False)
    with pytest.raises(ValueError, match = "hidden_size"):
        other.load_head(tmp_path)
