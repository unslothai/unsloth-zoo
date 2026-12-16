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

"""CPU from_pretrained(num_labels = 1) loads a sequence classifier, as the GPU route does, so RewardTrainer gets one
scalar per sequence and LoRA trains and saves the score head. Before, the CPU route loaded the causal LM: the
"reward" was a [batch, seq, vocab] logit tensor and the pairwise loss averaged over every position and token."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


def _batch(vocab):
    torch.manual_seed(0)
    return {"input_ids": torch.randint(1, vocab, (4, 9)), "attention_mask": torch.ones(4, 9, dtype = torch.long)}


@pytest.mark.parametrize("lora", [False, True], ids = ["full", "lora"])
def test_num_labels_loads_a_scalar_reward_head(lora, tmp_path):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model, _ = FastCPUModel.from_pretrained(
        tiny_snapshot(), load_in_4bit = False, dtype = torch.float32, num_labels = 1,
        full_finetuning = not lora,
    )
    assert type(model).__name__.endswith("ForSequenceClassification"), f"loaded {type(model).__name__}"
    model.config.pad_token_id = 0
    if lora:
        model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
        task_type = str(model.peft_config["default"].task_type)
        assert task_type.endswith("SEQ_CLS"), f"LoRA task_type {task_type}, PEFT would not train the score head"
    batch = _batch(model.config.vocab_size)
    rewards = model(**batch).logits
    assert tuple(rewards.shape) == (4, 1), f"reward shape {tuple(rewards.shape)}, expected one scalar per sequence"
    # RewardTrainer's objective on two chosen / rejected pairs.
    loss = -torch.nn.functional.logsigmoid(rewards[:2] - rewards[2:]).mean()
    loss.backward()
    score = [p for n, p in model.named_parameters() if "score" in n and p.requires_grad]
    assert score, "no trainable score parameter"
    grad = sum(float(p.grad.abs().sum()) for p in score if p.grad is not None)
    assert grad > 0 and torch.isfinite(torch.tensor(grad)), f"score head gradient {grad}"
    if lora:
        model.save_pretrained(str(tmp_path))
        from safetensors.torch import load_file
        keys = load_file(str(tmp_path / "adapter_model.safetensors")).keys()
        assert any("score" in key for key in keys), f"score head missing from the saved adapter: {sorted(keys)}"


def test_without_num_labels_stays_causal_lm():
    from unsloth_zoo.cpu.loader import FastCPUModel
    model, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = False, dtype = torch.float32)
    assert type(model).__name__.endswith("ForCausalLM"), f"loaded {type(model).__name__}"
    model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
    task_type = str(model.peft_config["default"].task_type)
    assert task_type.endswith("CAUSAL_LM"), f"causal LoRA task_type {task_type}"


def test_label_kwargs_beside_an_explicit_config():
    from transformers import AutoConfig
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = AutoConfig.from_pretrained(tiny_snapshot())
    labels = {0: "neg", 1: "neu", 2: "pos"}
    model, _ = FastCPUModel.from_pretrained(
        tiny_snapshot(), load_in_4bit = False, dtype = torch.float32, config = config, num_labels = 3,
        id2label = labels, label2id = {v: k for k, v in labels.items()},
    )
    assert type(model).__name__.endswith("ForSequenceClassification"), f"loaded {type(model).__name__}"
    assert model.config.num_labels == 3 and model.config.id2label[2] == "pos", model.config.id2label
    assert model.score.out_features == 3
    assert config.num_labels != 3, "the caller's config was modified"
