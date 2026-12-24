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

"""Reward models on MLX: a scalar head over a language model, trained on TRL RewardTrainer's pairwise objective."""

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .trainer import MLXTrainingConfig, _MLXStepTrainer

__all__ = [
    "MLXRewardConfig",
    "MLXRewardModel",
    "MLXRewardTrainer",
    "load_reward_model",
    "prepare_reward_dataset",
]

_HEAD_WEIGHTS = "reward_head.safetensors"
_HEAD_CONFIG = "reward_head.json"


def _hf_tokenizer(tokenizer):
    # mlx-lm's TokenizerWrapper holds the transformers tokenizer; a transformers fast tokenizer's _tokenizer is the Rust one.
    inner = getattr(tokenizer, "_tokenizer", None)
    return inner if hasattr(inner, "convert_tokens_to_ids") else tokenizer


def _save_language_model(model, folder, tokenizer=None):
    from .utils import collect_mlx_lora_adapter_tensors, save_lora_adapters, save_merged_model, save_trainable_adapters

    folder = str(folder)
    lora = collect_mlx_lora_adapter_tensors(model)
    if not lora and 0 < len(tree_flatten(model.trainable_parameters())) < len(tree_flatten(model.parameters())):
        save = getattr(model, "save_lora_adapters", None)
        save(folder) if save is not None else save_trainable_adapters(model, folder)
    elif not lora:
        from .generate import _restore_training_flags, _snapshot_training_flags

        tokenizer = tokenizer or getattr(model, "_tokenizer", None)
        if tokenizer is None:
            raise ValueError("Unsloth MLX: saving full weights needs the model's tokenizer.")
        # Weights as they are: the bound save_pretrained writes 16-bit by dequantizing the live model.
        modes = _snapshot_training_flags([module for _, module in model.named_modules()])
        try:
            save_merged_model(model, tokenizer, folder)
        finally:
            _restore_training_flags(modes)
        return
    else:
        save = getattr(model, "save_lora_adapters", None)
        save(folder) if save is not None else save_lora_adapters(model, folder)
    if tokenizer is not None and hasattr(_hf_tokenizer(tokenizer), "save_pretrained"):
        _hf_tokenizer(tokenizer).save_pretrained(folder)


def _model_config(model):
    from .utils import _get_text_model

    for owner in (model, _get_text_model(model)):
        for name in ("config", "args"):
            value = getattr(owner, name, None)
            if value is not None:
                return value
    return None


def _config_value(config, name, default=None):
    from .utils import _config_get

    value = _config_get(config, name, None)
    if value is None:
        value = _config_get(_config_get(config, "text_config", None), name, None)
    return default if value is None else value


def _sequence_ends(input_ids, pad_token_id):
    positions = mx.arange(input_ids.shape[1], dtype=mx.int32)[None, :]
    if pad_token_id is None:
        return mx.full((input_ids.shape[0],), input_ids.shape[1] - 1, dtype=mx.int32)
    return mx.where(input_ids != pad_token_id, positions, 0).max(axis=1)


class MLXRewardModel(nn.Module):
    """A language model with a linear score head on a token's final hidden state, as ...ForSequenceClassification."""

    def __init__(self, model, num_labels=1, pad_token_id=None, seed=3407):
        super().__init__()
        from .generate import _restore_training_flags, _snapshot_training_flags
        from .loader import _text_hidden_size
        from .utils import _forward_text_hidden_states, _is_vlm_model

        if _is_vlm_model(model) and not getattr(model, "_unsloth_text_only_vlm", False):
            raise NotImplementedError(
                "Unsloth MLX: reward models read text only; load the model with text_only=True."
            )
        hidden_size = _text_hidden_size(model)
        if not hidden_size:
            # Read the width off a hidden state (GPT-2's is n_embd), unless that path ends at the logits (GPT-NeoX).
            probe, modes = mx.array([[0]]), _snapshot_training_flags([module for _, module in model.named_modules()])
            model.eval()
            try:
                hidden, logits = _forward_text_hidden_states(model, probe), model(probe)
            finally:
                _restore_training_flags(modes)
            hidden_size = hidden.shape[-1]
            if hidden.shape == logits.shape and mx.allclose(hidden, logits).item():
                raise ValueError("Unsloth MLX: cannot read this model's hidden states for a reward head.")
        self.model = model
        self.num_labels = int(num_labels)
        self.pad_token_id = pad_token_id
        std = float(_config_value(_model_config(model), "initializer_range", 0.02))
        self.score = nn.Linear(hidden_size, self.num_labels, bias=False)
        self.score.weight = std * mx.random.normal((self.num_labels, hidden_size), key=mx.random.key(seed))

    @property
    def hidden_size(self):
        return self.score.weight.shape[1]

    def hidden_states(self, input_ids):
        from .utils import _forward_text_hidden_states

        return _forward_text_hidden_states(self.model, input_ids)

    def __call__(self, input_ids, indices=None):
        """Scores [rows, num_labels] in float32 at `indices`, by default each row's last non-padding token."""
        if indices is None:
            indices = _sequence_ends(input_ids, self.pad_token_id)
        hidden = self.hidden_states(input_ids)
        rows = hidden[mx.arange(hidden.shape[0]), indices]
        return self.score(rows.astype(mx.float32))

    def token_scores(self, input_ids):
        return self.score(self.hidden_states(input_ids).astype(mx.float32))

    def training_run(self):
        from .utils import decoder_training

        return decoder_training(self.model, getattr(self, "gradient_checkpointing", True))

    def _head_config(self):
        config = _model_config(self.model)
        # A float16 model trains its embeddings as float32 masters; it reloads in float16.
        masters = [m._unsloth_full_module_dtype for _, m in self.model.named_modules() if getattr(m, "_unsloth_full_module_dtype", None)]
        floating = (value.dtype for _, value in tree_flatten(self.model.parameters()) if mx.issubdtype(value.dtype, mx.floating))
        return {
            "dtype": str(next(iter(masters), None) or next(floating, mx.bfloat16)).rsplit(".", 1)[-1],
            "num_labels": self.num_labels,
            "hidden_size": self.hidden_size,
            "pad_token_id": self.pad_token_id,
            "pooling": "last_non_pad_token",
            "model_type": _config_value(config, "model_type"),
        }

    def save_head(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(folder / _HEAD_WEIGHTS), {"score.weight": self.score.weight})
        (folder / _HEAD_CONFIG).write_text(json.dumps(self._head_config(), indent=2), encoding="utf-8")

    def load_head(self, folder):
        folder = Path(folder)
        config = json.loads((folder / _HEAD_CONFIG).read_text(encoding="utf-8"))
        mine = self._head_config()
        for key in ("num_labels", "hidden_size", "model_type"):
            if config.get(key) != mine[key]:
                raise ValueError(
                    f"Unsloth MLX: the reward head in {folder} has {key}={config.get(key)!r}, "
                    f"but this model's is {mine[key]!r}."
                )
        weight = mx.load(str(folder / _HEAD_WEIGHTS))["score.weight"]
        self.score.weight = weight.astype(mx.float32)
        self.pad_token_id = config.get("pad_token_id", self.pad_token_id)
        mx.eval(self.score.weight)

    def save_pretrained(self, folder, tokenizer=None):
        """The language model's LoRA adapters (its merged weights when it has none) and the head beside them."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        _save_language_model(self.model, folder, tokenizer)
        self.save_head(folder)

    def save_checkpoint(self, folder):
        from .utils import save_trainable

        save_trainable(self, folder)
        (Path(folder) / _HEAD_CONFIG).write_text(json.dumps(self._head_config(), indent=2), encoding="utf-8")

    def load_checkpoint(self, folder):
        from .utils import load_trainable

        load_trainable(self, folder)


def load_reward_model(path, num_labels=1, **kwargs):
    """A reward model `MLXRewardModel.save_pretrained` wrote: its base with adapters, or its weights, and the head."""
    from .loader import FastMLXModel

    folder = Path(path)
    if not (folder / _HEAD_CONFIG).is_file():
        raise FileNotFoundError(f"Unsloth MLX: {path} holds no reward head ({_HEAD_CONFIG}).")
    # Reload as saved: the backbone's dtype, as text (a VLM's text tower, whichever loader trained it), and full
    # weights unquantized (adapters restore their base's quantization).
    kwargs.setdefault("dtype", json.loads((folder / _HEAD_CONFIG).read_text(encoding="utf-8")).get("dtype"))
    kwargs.setdefault("text_only", True)
    if not (folder / "adapter_config.json").is_file():
        kwargs.setdefault("load_in_4bit", False)
    model, tokenizer = FastMLXModel.from_pretrained(str(path), **kwargs)
    reward_model = MLXRewardModel(model, num_labels=num_labels)
    reward_model.load_head(folder)
    reward_model.eval()
    return reward_model, tokenizer


@dataclass(init=False)
class MLXRewardConfig(MLXTrainingConfig):
    """TRL RewardConfig's fields; ``max_length`` drops pairs either side of which is longer, as TRL filters them."""

    disable_dropout: bool = field(default=True, kw_only=True)
    per_device_eval_batch_size: int | None = field(default=8, kw_only=True)
    max_length: int | None = field(default=1024, kw_only=True)
    eos_token: str | None = field(default=None, kw_only=True)
    pad_token: str | None = field(default=None, kw_only=True)
    center_rewards_coefficient: float | None = field(default=None, kw_only=True)
    dataset_num_proc: int | None = field(default=None, kw_only=True)


# Pre-tokenized columns across TRL releases: >=0.29, 0.24-0.28, <=0.23.
_TOKENIZED_COLUMNS = (
    ("chosen_ids", "rejected_ids"),
    ("chosen_input_ids", "rejected_input_ids"),
    ("input_ids_chosen", "input_ids_rejected"),
)


def _is_messages(value):
    return isinstance(value, list) and (not value or isinstance(value[0], dict))


def _encode(tokenizer, value, row, eos_token=None):
    hf = _hf_tokenizer(tokenizer)
    if _is_messages(value):
        tools = row.get("tools")
        tools = json.loads(tools) if isinstance(tools, str) else tools
        kwargs = {"tools": tools, **({"eos_token": eos_token} if eos_token else {}), **(row.get("chat_template_kwargs") or {})}
        ids = hf.apply_chat_template(value, tokenize=True, **kwargs)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    return list(hf(text=value)["input_ids"])


def prepare_reward_dataset(dataset, tokenizer, *, max_length=1024, eos_token=None):
    """TRL RewardTrainer's preprocessing: rows of ``chosen_ids``, ``rejected_ids`` and ``margin`` when given."""
    eos = eos_token or _hf_tokenizer(tokenizer).eos_token
    rows = []
    for row in dataset:
        row = dict(row)
        columns = next(((c, r) for c, r in _TOKENIZED_COLUMNS if c in row and r in row), None)
        if columns is not None:
            chosen, rejected = (list(map(int, row[name])) for name in columns)
        else:
            if "chosen" not in row or "rejected" not in row:
                raise ValueError(
                    "Unsloth MLX RewardTrainer: each row needs chosen and rejected (with an optional prompt), "
                    "or tokenized chosen_ids and rejected_ids."
                )
            pair = [row["chosen"], row["rejected"]]
            if not _is_messages(pair[0]):
                # TRL appends EOS to text completions, so the reward reads the end of the answer.
                pair = [text if text.endswith(eos) else text + eos for text in pair]
            if "prompt" in row and row["prompt"] is not None:
                pair = [row["prompt"] + part for part in pair]
            chosen, rejected = (_encode(tokenizer, part, row, eos_token) for part in pair)
        if max_length is not None and max(len(chosen), len(rejected)) > max_length:
            continue
        item = {"chosen_ids": chosen, "rejected_ids": rejected}
        if row.get("margin") is not None:
            item["margin"] = float(row["margin"])
        rows.append(item)
    if not rows:
        raise ValueError(
            f"Unsloth MLX RewardTrainer: no pair fits max_length={max_length}; raise it or shorten the rows."
        )
    return rows


def _pair_rewards(rewards):
    half = rewards.shape[0] // 2
    return rewards[:half, 0], rewards[half:, 0]


def reward_loss(chosen, rejected, margin=None, center_rewards_coefficient=None):
    """-logsigmoid(chosen - rejected - margin), plus TRL's centering term."""
    difference = chosen - rejected
    if margin is not None:
        difference = difference - margin
    loss = -nn.log_sigmoid(difference).mean()
    if center_rewards_coefficient is not None:
        loss = loss + center_rewards_coefficient * ((chosen + rejected) ** 2).mean()
    return loss


class _RewardStep:

    def __init__(self, model, pad_token_id, center_rewards_coefficient, metrics=None, rewards=None):
        self.model = model
        self.pad_token_id = pad_token_id
        self.center = center_rewards_coefficient
        self.metrics = metrics
        self.rewards = rewards
        self._value_and_grad = nn.value_and_grad(model, self._loss)

    def collate(self, items):
        sequences = [item["chosen_ids"] for item in items] + [item["rejected_ids"] for item in items]
        width = max(map(len, sequences))
        pad = 0 if self.pad_token_id is None else self.pad_token_id
        ids = mx.array([sequence + [pad] * (width - len(sequence)) for sequence in sequences], dtype=mx.int32)
        margins = [item.get("margin") for item in items]
        if any(value is not None for value in margins) and None in margins:
            raise ValueError("Unsloth MLX RewardTrainer: margin must be given for every pair or for none.")
        margin = None if margins[0] is None else mx.array(margins, dtype=mx.float32)
        return {"input_ids": ids, "margin": margin, "tokens": sum(map(len, sequences))}

    def _loss(self, model, batch):
        chosen, rejected = _pair_rewards(model(batch["input_ids"]))
        return reward_loss(chosen, rejected, batch["margin"], self.center), (chosen, rejected)

    def __call__(self, batch):
        (loss, (chosen, rejected)), grads = self._value_and_grad(self.model, batch)
        if self.metrics is not None:
            self._record(self.metrics, chosen, rejected, batch)
        return loss, grads

    @staticmethod
    def _record(metrics, chosen, rejected, batch):
        rewards = mx.concatenate([chosen, rejected])
        metrics["min_reward"].append(rewards.min().item())
        metrics["mean_reward"].append(rewards.mean().item())
        metrics["max_reward"].append(rewards.max().item())
        metrics["accuracy"].append((chosen > rejected).astype(mx.float32).mean().item())
        metrics["margin"].append((chosen - rejected).mean().item())
        metrics["num_tokens"].append(batch["tokens"])

    def losses(self, batch, outputs=False):
        loss, (chosen, rejected) = self._loss(self.model, batch)
        count = chosen.shape[0]
        pairs = mx.stack([chosen, rejected], axis=1)
        if self.rewards is not None:
            self.rewards.append(np.array(pairs.astype(mx.float32)))
        if not outputs:
            return loss * count, count
        return loss * count, count, pairs, mx.zeros((count,), mx.int32)


class MLXRewardTrainer(_MLXStepTrainer):
    """TRL's RewardTrainer on MLX: pairs of chosen and rejected completions train a scalar head, and the model's
    LoRA adapters or weights, on ``-logsigmoid(r_chosen - r_rejected - margin)``.

    `model` is a language model, which gets a fresh head, or an `MLXRewardModel`. Logs and evaluation report TRL's
    accuracy, margin and min/mean/max reward; `compute_metrics` receives each pair's (chosen, rejected) rewards with
    label 0. `save_model` writes the adapters (or merged weights) and the head, which `load_reward_model` reads back.
    """

    def __init__(
        self,
        model,
        args=None,
        train_dataset=None,
        eval_dataset=None,
        processing_class=None,
        callbacks=None,
        compute_metrics=None,
        preprocess_logits_for_metrics=None,
    ):
        args = args if args is not None else MLXRewardConfig()
        for owner in (model, getattr(model, "model", None)):
            if processing_class is None:
                processing_class = getattr(owner, "_tokenizer", None)
        if processing_class is None:
            raise ValueError("Unsloth MLX RewardTrainer: pass the tokenizer as processing_class.")
        hf = _hf_tokenizer(processing_class)
        eos_token = getattr(args, "eos_token", None)
        if eos_token is not None and eos_token not in hf.get_vocab():
            raise ValueError(f"Unsloth MLX RewardTrainer: eos_token {eos_token!r} is not in the tokenizer's vocabulary.")
        pad_token = getattr(args, "pad_token", None) or hf.pad_token or eos_token or hf.eos_token
        if pad_token not in hf.get_vocab():
            raise ValueError(f"Unsloth MLX RewardTrainer: pad token {pad_token!r} is not in the tokenizer's vocabulary.")
        if eos_token is not None:
            hf.eos_token = eos_token
        hf.pad_token = pad_token
        pad_token_id = hf.convert_tokens_to_ids(pad_token)
        if not isinstance(model, MLXRewardModel):
            model = MLXRewardModel(model, pad_token_id=pad_token_id, seed=args.seed)
        else:
            model.pad_token_id = pad_token_id
        if model.num_labels != 1:
            raise ValueError(
                f"Unsloth MLX RewardTrainer: the reward model has num_labels={model.num_labels}; a reward is one scalar."
            )
        self.args = args
        prepare = lambda rows: rows if rows is None else prepare_reward_dataset(
            rows, processing_class, max_length=self.args.max_length, eos_token=eos_token,
        )
        self._prepare = lambda rows: (
            {name: prepare(split) for name, split in rows.items()} if isinstance(rows, dict) else prepare(rows)
        )
        super().__init__(
            model,
            args=args,
            train_dataset=self._prepare(train_dataset),
            eval_dataset=self._prepare(eval_dataset),
            pad_token_id=pad_token_id,
            callbacks=callbacks,
            processing_class=processing_class,
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        )
        self.processing_class = processing_class
        self._train_metrics = defaultdict(list)
        self._eval_rewards = None

    def _step(self, compiled=False):
        return _RewardStep(
            self.model, self.pad_token_id, getattr(self.args, "center_rewards_coefficient", None),
            metrics=self._train_metrics, rewards=self._eval_rewards,
        )

    def _log(self, logs):
        if "learning_rate" in logs and self._train_metrics:
            tokens = self._train_metrics.pop("num_tokens", [])
            logs = {**logs, **{name: sum(values) / len(values) for name, values in self._train_metrics.items()}}
            self._num_tokens = getattr(self, "_num_tokens", 0) + sum(tokens)
            logs["num_tokens"] = self._num_tokens
            self._train_metrics.clear()
        super()._log(logs)

    def _evaluation(self, items, prefix, keep=False, builtin_prefix=None):
        # Read the rewards themselves: preprocess_logits_for_metrics reshapes only what compute_metrics sees.
        outer, self._eval_rewards = self._eval_rewards, []
        try:
            metrics, predictions, labels = super()._evaluation(items, prefix, keep)
            batches = [rewards.astype("float64") for rewards in self._eval_rewards]
        finally:
            self._eval_rewards = outer
        mean = lambda value: float(np.mean([value(rewards) for rewards in batches]))
        values = {
            "accuracy": mean(lambda rewards: (rewards[:, 0] > rewards[:, 1]).mean()),
            "margin": mean(lambda rewards: (rewards[:, 0] - rewards[:, 1]).mean()),
            "min_reward": mean(np.min),
            "mean_reward": mean(np.mean),
            "max_reward": mean(np.max),
            "num_tokens": getattr(self, "_num_tokens", 0) + sum(self._train_metrics.get("num_tokens", [])),
        }
        builtin = {f"{builtin_prefix or prefix}_{name}": value for name, value in values.items()}
        return {**metrics, **builtin}, predictions, labels

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if eval_dataset is None or isinstance(eval_dataset, str):
            items = self.eval_dataset if eval_dataset is None else self.eval_dataset[eval_dataset]
        else:
            items = self._prepare(eval_dataset)
        metrics = {}
        for name, rows in (items if isinstance(items, dict) else {None: items}).items():
            prefix = metric_key_prefix if name is None else f"{metric_key_prefix}_{name}"
            # As TRL 1.x logs them: built-ins as eval_* whatever the prefix, over same-named compute_metrics keys.
            split_metrics = {**self._evaluation(rows, prefix, builtin_prefix="eval")[0], "epoch": self.state.epoch}
            self._log(split_metrics)
            self._event("on_evaluate", metrics=split_metrics)
            metrics.update(split_metrics)
        self._update_callback_best_metric(metrics)
        return metrics

    def predict(self, test_dataset, ignore_keys=None, metric_key_prefix="test"):
        return super().predict(self._prepare(test_dataset), metric_key_prefix)

    def train(self, resume_from_checkpoint=None):
        from .preference import PreferenceRunContext

        context = PreferenceRunContext(self.model, enabled=bool(getattr(self.args, "disable_dropout", True)))
        self._num_tokens = 0
        self.model.gradient_checkpointing = bool(getattr(self.args, "gradient_checkpointing", True))
        try:
            return super().train(resume_from_checkpoint)
        finally:
            context.restore()

    def save_model(self, output_dir=None):
        self.model.save_pretrained(output_dir or self.args.output_dir, tokenizer=self.processing_class)
