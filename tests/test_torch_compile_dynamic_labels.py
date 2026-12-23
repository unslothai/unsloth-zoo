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

"""torch_compile = True with Trainer: a batch tensor of input_ids' length left static raises ConstraintViolationError.
Fresh interpreter: the test patches transformers' Trainer process-wide."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("transformers")

_CODE = r"""
import json, sys, torch
from unsloth_zoo.loss_utils import _unsloth_get_batch_samples
from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2VLConfig, Qwen2VLForConditionalGeneration, Trainer,
                          TrainingArguments)
Trainer.get_batch_samples = _unsloth_get_batch_samples  # as unsloth installs it
extra = sys.argv[2]
text = dict(vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
            num_key_value_heads = 2, use_cache = False)

def make_model():
    torch.manual_seed(0)
    if extra != "mrope_position_ids":
        return LlamaForCausalLM(LlamaConfig(**text))
    rope = {"type": "mrope", "rope_type": "default", "mrope_section": [1, 1, 2]}
    return Qwen2VLForConditionalGeneration(Qwen2VLConfig(
        text_config = dict(text, rope_scaling = rope), vision_config = dict(depth = 1, embed_dim = 16, hidden_size = 16, num_heads = 2),
        image_token_id = 60, video_token_id = 61, vision_start_token_id = 62, vision_end_token_id = 63,
    ))

def collate(rows):
    ids = torch.stack([row["ids"] for row in rows])
    batch = {"input_ids": ids, "labels": ids.clone()}
    if extra == "attention_mask":
        return {**batch, "attention_mask": torch.ones_like(ids)}
    # Two documents per row, as a packing collator gives them.
    positions = torch.cat([torch.arange(4), torch.arange(ids.shape[1] - 4)])
    axes = (3,) if extra == "mrope_position_ids" else ()
    return {**batch, "position_ids": positions.expand(*axes, *ids.shape).clone()}

def losses(compile):
    args = TrainingArguments(
        output_dir = sys.argv[1], use_cpu = True, report_to = [], per_device_train_batch_size = 2, max_steps = 3,
        logging_steps = 1, save_strategy = "no", learning_rate = 1e-2, remove_unused_columns = False,
        **({"torch_compile": True, "torch_compile_backend": "eager"} if compile else {}),
    )
    class Sequential(Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)
    torch.manual_seed(1)
    rows = [{"ids": torch.randint(1, 60, (width,))} for width in (9, 9, 12, 12, 7, 7)]
    trainer = Sequential(model = make_model(), args = args, train_dataset = rows, data_collator = collate)
    trainer.train()
    return [h["loss"] for h in trainer.state.log_history if "loss" in h]

print("RESULT", json.dumps([losses(False), losses(True)]))
"""


@pytest.mark.parametrize("extra", ["attention_mask", "position_ids", "mrope_position_ids"])
def test_compiled_trainer_takes_batches_of_several_lengths(extra, tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_IS_PRESENT = "1")
    env.pop("UNSLOTH_ALLOW_CPU", None)  # conftest's CUDA spoof hides the attention_mask crash
    done = subprocess.run([sys.executable, "-c", _CODE, str(tmp_path), extra], env = env, capture_output = True,
                          text = True, timeout = 600)
    assert done.returncode == 0, done.stderr[-3000:]
    eager, compiled = json.loads(done.stdout.split("RESULT", 1)[1])
    assert len(eager) == 3 and compiled == pytest.approx(eager, abs = 1e-4)
