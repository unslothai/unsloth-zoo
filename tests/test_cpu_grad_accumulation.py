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

"""CPU backend: a gradient accumulation step gives the gradient of one big batch (sum of token losses over every
label in the window / label count), as on the GPU route. transformers 5.2 to 5.5.3 also has accelerate divide by
gradient_accumulation_steps. Fresh interpreter: install_cpu_training_defaults patches transformers' Trainer."""

import json
import os
import subprocess
import sys
import tempfile

import pytest

pytest.importorskip("transformers")

_CODE = r"""
import json, sys, torch
from torch.optim.optimizer import register_optimizer_step_pre_hook
from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
install_cpu_training_defaults()
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(
    vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 1,
))

def row(n, width = 9):
    ids = torch.randint(1, 64, (width,))
    labels = ids.clone()
    mask = torch.zeros_like(ids)
    labels[n:] = -100  # right padding
    mask[:n] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}

rows = [row(n) for n in (9, 3, 6, 4)]  # unequal label counts per micro-batch
batch = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
params = [p for p in model.parameters() if p.requires_grad]
logits = model(input_ids = batch["input_ids"], attention_mask = batch["attention_mask"]).logits
labels = batch["labels"][:, 1:]
loss = torch.nn.functional.cross_entropy(
    logits[:, :-1].reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index = -100, reduction = "sum",
) / (labels != -100).sum()
reference = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])

seen = {}
def capture(optimizer, args, kwargs):
    seen["grad"] = torch.cat([p.grad.flatten().clone() for p in params])
register_optimizer_step_pre_hook(capture)

args = TrainingArguments(
    output_dir = sys.argv[1], use_cpu = True, report_to = [], per_device_train_batch_size = 2,
    gradient_accumulation_steps = 2, max_steps = 1, max_grad_norm = 0.0, learning_rate = 1e-3, save_strategy = "no",
)
trainer = Trainer(model = model, args = args, train_dataset = rows)
trainer.train()
grad = seen["grad"]
print("RESULT " + json.dumps({
    "ratio": float(grad.norm() / reference.norm()),
    "cosine": float(torch.nn.functional.cosine_similarity(grad, reference, dim = 0)),
    "accelerator_ga": int(trainer.accelerator.gradient_accumulation_steps),
}), flush = True)
"""


def _run():
    # The CPU route itself: UNSLOTH_ALLOW_CPU (the test suite's GPU-stack-on-CPU mode) installs zoo's GPU forwards.
    env = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")}
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", OMP_NUM_THREADS = "2", TOKENIZERS_PARALLELISM = "false")
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run(
            [sys.executable, "-c", _CODE, tmp], capture_output = True, text = True, env = env, timeout = 600, cwd = tmp,
        )
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    pytest.fail(f"no RESULT line\nstdout:\n{out.stdout[-3000:]}\nstderr:\n{out.stderr[-5000:]}")


def test_cpu_accumulation_step_matches_one_big_batch():
    res = _run()
    assert res["accelerator_ga"] == 1, res
    assert res["cosine"] > 0.99999, res
    assert abs(res["ratio"] - 1.0) < 1e-4, res  # 0.5 when accelerate divides by gradient_accumulation_steps again
