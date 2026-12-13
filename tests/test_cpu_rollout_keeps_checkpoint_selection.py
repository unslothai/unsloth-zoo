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

"""CPU GRPO / RLOO on TRL's older generation interface: unwrap_model_for_generation turns checkpointing off for the
rollout and back on with a bare gradient_checkpointing_enable(), which checkpointed every layer again (dropping a
per-layer selection and the checkpoint kwargs) and added an input-embedding hook per rollout."""

import dataclasses
import inspect
import os
import sys

import pytest
import torch
from transformers import TrainerCallback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


def _reward(completions, **kwargs):
    return [float(i % 2) for i in range(len(completions))]


def _layers(model):
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    return inner.model.layers


class _Watch(TrainerCallback):
    """Applies a per-layer selection once the Trainer enabled checkpointing, then records it before every update."""

    def __init__(self, model, keep):
        self.model, self.keep, self.seen = model, keep, []

    def _state(self):
        layers = _layers(self.model)
        return ("".join("1" if layer.gradient_checkpointing else "0" for layer in layers),
                tuple(id(vars(layer).get("_gradient_checkpointing_func")) for layer in layers),
                len(self.model.get_input_embeddings()._forward_hooks))

    def on_train_begin(self, *args, **kwargs):
        for layer, on in zip(_layers(self.model), self.keep):
            layer.gradient_checkpointing = on
        self.first = self._state()

    def on_pre_optimizer_step(self, *args, **kwargs):
        self.seen.append(self._state())


def _run(tmp_path, kind):
    try:
        import trl
        trainer_cls, config_cls = getattr(trl, kind + "Trainer"), getattr(trl, kind + "Config")
        from trl.models import unwrap_model_for_generation
    except Exception as error:  # noqa: BLE001 - an incompatible optional vLLM breaks the import
        pytest.skip(reason = f"trl.{kind}Trainer unavailable: {error}")
    if "gradient_checkpointing_kwargs" in inspect.signature(unwrap_model_for_generation).parameters:
        pytest.skip(reason = "this TRL passes gradient_checkpointing_kwargs to unwrap_model_for_generation and restores the options itself")
    if not hasattr(trainer_cls, "_generate_single_turn"):
        pytest.skip(reason = "TRL 0.22 / 0.23 generate inline in _generate_and_score_completions; the fix wraps _generate_single_turn only")
    from datasets import Dataset
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    install_cpu_training_defaults()
    model, tokenizer = loader.FastCPUModel.from_pretrained(tiny_snapshot(), dtype = torch.float32, load_in_4bit = False)
    model = loader.FastCPUModel.get_peft_model(model, r = 8, target_modules = ["q_proj", "v_proj"])
    keep = [i % 2 == 0 for i in range(len(_layers(model)))]
    assert len(keep) >= 2
    values = dict(output_dir = str(tmp_path), per_device_train_batch_size = 4, num_generations = 2, max_completion_length = 6,
                  report_to = "none", use_cpu = True, bf16 = False, max_steps = 2, optim = "sgd", learning_rate = 1e-3,
                  gradient_checkpointing = True, gradient_checkpointing_kwargs = {"use_reentrant": False}, beta = 0.04,
                  save_strategy = "no", disable_tqdm = True)
    fields = {f.name for f in dataclasses.fields(config_cls)}
    args = config_cls(**{k: v for k, v in values.items() if k in fields})
    rows = [{"prompt": "the cat sat on the mat " * (1 + i)} for i in range(8)]
    watch = _Watch(model, keep)
    trainer = trainer_cls(model = model, reward_funcs = [_reward], args = args, train_dataset = Dataset.from_list(rows),
                          processing_class = tokenizer, callbacks = [watch])
    trainer.train()
    return watch, model, trainer


@pytest.mark.parametrize("kind", ["GRPO", "RLOO"])
def test_rollout_keeps_checkpoint_selection_and_hooks(tmp_path, kind):
    watch, model, trainer = _run(tmp_path, kind)
    assert watch.first[0] == "".join("1" if i % 2 == 0 else "0" for i in range(len(watch.first[0])))
    assert len(watch.seen) == 2
    for state in watch.seen:
        # Same selected layers, the same checkpoint functions (kwargs), no extra input-embedding hook per rollout.
        assert state == watch.first, (state, watch.first)
    assert getattr(trainer._generate_single_turn, "_unsloth_cpu_restore_gc", False)
    # An explicit reset by the user still checkpoints every layer.
    model.get_base_model().gradient_checkpointing_enable()
    assert all(layer.gradient_checkpointing for layer in _layers(model))
