# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Fresh interpreters: install_cpu_training_defaults patches Trainer process-wide."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("transformers")

_CODE = r"""
import json, os, sys, torch, transformers
from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
install_cpu_training_defaults()
from datasets import Dataset
from transformers import Gemma3Config, Gemma3ForConditionalGeneration, LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

torch.set_num_threads(1)
folder, kind, size, steps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
small = dict(vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
             num_key_value_heads = 1, max_position_embeddings = 64)

class OwnMeanForCausalLM(LlamaForCausalLM):
    accepts_loss_kwargs = False
    def forward(self, input_ids = None, attention_mask = None, labels = None, **kwargs):
        out = super().forward(input_ids = input_ids, attention_mask = attention_mask)
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss()
            out["loss"] = loss_fct(out.logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten())
            if kind == "no labels":
                out["loss"] = out["loss"] + out.logits.float().square().mean()  # like a router loss
        return out

class NotShiftedForMaskedLM(OwnMeanForCausalLM):
    pass

torch.manual_seed(0)
if kind == "gemma3":
    vision = dict(hidden_size = 16, intermediate_size = 16, num_hidden_layers = 1, num_attention_heads = 2, image_size = 28, patch_size = 14)
    model = Gemma3ForConditionalGeneration(Gemma3Config(text_config = dict(small, head_dim = 8), vision_config = vision, mm_tokens_per_image = 1,
                                                        image_token_index = 63, boi_token_index = 62, eoi_token_index = 61))
elif kind == "llama":
    model = LlamaForCausalLM(LlamaConfig(**small))
else:
    model = (NotShiftedForMaskedLM if kind == "masked" else OwnMeanForCausalLM)(LlamaConfig(**small))
rows = [{"input_ids": torch.randint(4, 60, (n,)).tolist()} for n in (4, 30, 9, 17)]

no_labels = {"row without labels": (30,), "no labels": (4, 30, 9, 17)}.get(kind, ())

def collate(rows):
    width = max(len(r["input_ids"]) for r in rows)
    pad = lambda x, value: x + [value] * (width - len(x))
    ids = [r["input_ids"] for r in rows]
    extra = {"token_type_ids": torch.zeros(len(rows), width, dtype = torch.long)} if kind == "gemma3" else {}
    return {**extra, "input_ids": torch.tensor([pad(i, 0) for i in ids]), "attention_mask": torch.tensor([pad([1] * len(i), 0) for i in ids]),
            "labels": torch.tensor([pad([-100] * len(i) if len(i) in no_labels else [-100] + i[1:], -100) for i in ids])}

grads = []
class Grads(transformers.TrainerCallback):
    def on_pre_optimizer_step(self, *args, **kwargs):
        grads.append(torch.cat([p.grad.flatten().double() for p in model.parameters() if p.grad is not None]))
args = TrainingArguments(output_dir = folder, use_cpu = True, report_to = [], per_device_train_batch_size = size, gradient_accumulation_steps = steps,
                         max_steps = 1, learning_rate = 0.0, max_grad_norm = 0.0, logging_steps = 1, save_strategy = "no", disable_tqdm = True)
trainer = Trainer(model = model, args = args, train_dataset = Dataset.from_list(rows), data_collator = collate, callbacks = [Grads()])
trainer._get_train_sampler = lambda *a, **k: torch.utils.data.SequentialSampler(trainer.train_dataset)
trainer.train()
if int(os.environ.get("RANK", 0)) == 0:
    loss = next(x["loss"] for x in trainer.state.log_history if "loss" in x)
    print("RESULT " + json.dumps({"loss": float(loss), "grads": grads[0].tolist()}), flush = True)
"""


def _run(tmp_path, kind, size, steps, world = 1, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")}
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", OMP_NUM_THREADS = "1", TOKENIZERS_PARALLELISM = "false", **extra)
    if world > 1:
        from _rendezvous_port import free_port
        env.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(free_port()), WORLD_SIZE = str(world), LOCAL_WORLD_SIZE = str(world))
    script = tmp_path / "train.py"  # a file, as the source of the forward is read
    script.write_text(_CODE, encoding = "utf-8")
    ranks = [subprocess.Popen(
        [sys.executable, str(script), str(tmp_path / "out"), kind, str(size), str(steps)], stdout = subprocess.PIPE, stderr = subprocess.PIPE,
        text = True, cwd = tmp_path, env = {**env, "RANK": str(r), "LOCAL_RANK": str(r)} if world > 1 else env,
    ) for r in range(world)]
    outs = [rank.communicate(timeout = 600) for rank in ranks]
    lines = [line for line in outs[0][0].splitlines() if line.startswith("RESULT ")]
    assert lines, "\n".join(err[-3000:] for _, err in outs)
    return json.loads(lines[0][7:])


def _same(a, b):
    scale = max(map(abs, a["grads"]))
    return max(abs(x - y) for x, y in zip(a["grads"], b["grads"])) < 1e-5 * scale and abs(a["loss"] - b["loss"]) < 2e-3


@pytest.mark.parametrize("kind", ["gemma3", "own mean", "row without labels", "llama"])
def test_micro_batches_give_the_gradients_of_one_batch(tmp_path, kind):
    whole = _run(tmp_path, kind, 4, 1)
    assert _same(_run(tmp_path, kind, 1, 4), whole)
    assert _same(_run(tmp_path, kind, 2, 2), whole)


def test_a_step_without_labels_gives_no_nan_gradients(tmp_path):
    step = _run(tmp_path, "no labels", 1, 4)
    assert step["loss"] == 0 and not any(step["grads"])


@pytest.mark.skipif(sys.platform == "win32", reason = "gloo over torchrun variables")
def test_two_processes_give_the_gradients_of_one_batch(tmp_path):
    assert _same(_run(tmp_path, "own mean", 1, 2, world = 2), _run(tmp_path, "own mean", 4, 1))


def test_other_heads_and_the_switch_keep_transformers_average(tmp_path):
    whole = _run(tmp_path, "own mean", 4, 1)
    assert not _same(_run(tmp_path, "masked", 1, 4), whole)
    assert not _same(_run(tmp_path, "own mean", 1, 4, UNSLOTH_CPU_NUM_ITEMS = "0"), whole)
