# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Fresh interpreter: install_cpu_training_defaults patches Trainer process-wide."""

import json
import os
import subprocess
import sys
import tempfile

import pytest

pytest.importorskip("transformers")

_CODE = r"""
import json, sys, torch
from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
install_cpu_training_defaults()
from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(
    vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 1,
))
args = TrainingArguments(output_dir = sys.argv[1], use_cpu = True, report_to = [], per_device_train_batch_size = 2)
trainer = Trainer(model = model, args = args)

def batch(lengths, width):
    ids = torch.randint(1, 64, (len(lengths), width))
    labels = ids.clone()
    mask = torch.zeros_like(ids)
    for row, n in enumerate(lengths):
        labels[row, n:] = -100  # right padding
        mask[row, :n] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}

# Every token supervised, so position 0 of each row is a label the shifted loss never predicts.
batches = [batch([5, 9], 9), batch([3, 7], 7)]
_, count = trainer.get_batch_samples(iter(batches), 2, torch.device("cpu"))
# A classification head keeps transformers' count (its labels are not shifted targets); a custom
# compute_loss_func is what makes stock Trainer count at all.
from transformers import LlamaForSequenceClassification
cls_model = LlamaForSequenceClassification(LlamaConfig(
    vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 1, num_labels = 2, pad_token_id = 0,
))
cls_trainer = Trainer(model = cls_model, args = args, compute_loss_func = lambda outputs, labels, num_items_in_batch = None: outputs.logits.sum())
cls_batches = [{"input_ids": torch.randint(1, 64, (2, 5)), "labels": torch.tensor([0, 1])} for _ in range(2)]
_, cls_count = cls_trainer.get_batch_samples(iter(cls_batches), 2, torch.device("cpu"))
# A masked LM (token-aligned labels, no shift, not in any head list) keeps transformers' count too.
from transformers import BertConfig, BertForMaskedLM
mlm_model = BertForMaskedLM(BertConfig(
    vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
))
mlm_trainer = Trainer(model = mlm_model, args = args, compute_loss_func = lambda outputs, labels, num_items_in_batch = None: outputs.logits.sum())
mlm_batches = [{"input_ids": torch.randint(1, 64, (2, 5)), "labels": torch.randint(1, 64, (2, 5))} for _ in range(2)]
_, mlm_count = mlm_trainer.get_batch_samples(iter(mlm_batches), 2, torch.device("cpu"))
def evaluated(trainer, data, mean):
    return [float(trainer.prediction_step(trainer.model, dict(b), prediction_loss_only = True)[0]) for b in data], \
        [float(mean(trainer.model(**{k: v for k, v in b.items() if k != "labels"}).logits, b["labels"])) for b in data]

ce = torch.nn.functional.cross_entropy
def next_token(logits, labels):
    return ce(logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten())
answers = [{**b, "labels": b["labels"].masked_fill(torch.arange(b["labels"].shape[1]) < 2, -100)} for b in batches]
nothing = {**batches[0], "labels": torch.full_like(batches[0]["labels"], -100)}
nothing["labels"][:, 0] = 5  # only labels that nothing predicts
for m in (model, cls_model, mlm_model): m.eval()
print("RESULT " + json.dumps({
    "evals": {
        "all tokens": evaluated(trainer, batches, next_token),
        "answers": evaluated(trainer, answers, next_token),
        "shift_labels": evaluated(trainer, [{**b, "shift_labels": torch.nn.functional.pad(b["labels"], (0, 1), value = -100)[:, 1:].contiguous()}
                                            for b in batches], next_token),
        "classification": evaluated(Trainer(model = cls_model, args = args), cls_batches, ce),
        "masked LM": evaluated(Trainer(model = mlm_model, args = args), mlm_batches,
                               lambda logits, labels: ce(logits.flatten(0, 1), labels.flatten())),
    },
    "eval_patched": hasattr(Trainer._get_num_items_in_batch, "__wrapped__"),
    "nothing": float(trainer.prediction_step(model, nothing, prediction_loss_only = True)[0]),
    "rows": trainer._get_num_items_in_batch([[{"prompt": "a"}]], torch.device("cpu")),  # GRPO batches are lists
    "mlm_count": None if mlm_count is None else int(mlm_count),
    "cls_count": None if cls_count is None else int(cls_count),
    "count": None if count is None else int(count),
    "shifted": int(sum((b["labels"][:, 1:] != -100).sum() for b in batches)),
    "unshifted": int(sum((b["labels"] != -100).sum() for b in batches)),
    "patched": bool(getattr(Trainer.get_batch_samples, "_unsloth_cpu", False)),
}), flush = True)
"""


def _run(extra = None):
    # UNSLOTH_ALLOW_CPU would install zoo's GPU forwards.
    env = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")}
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", OMP_NUM_THREADS = "2", TOKENIZERS_PARALLELISM = "false")
    env.update(extra or {})
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run(
            [sys.executable, "-c", _CODE, tmp], capture_output = True, text = True, env = env, timeout = 600, cwd = tmp,
        )
    for line in out.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    pytest.fail(f"no RESULT line\nstdout:\n{out.stdout[-3000:]}\nstderr:\n{out.stderr[-5000:]}")


def test_cpu_route_counts_shifted_causal_targets():
    res = _run()
    assert res["patched"], res
    assert res["shifted"] == res["unshifted"] - 4, res  # 4 rows, each supervised from position 0
    assert res["count"] == res["shifted"], res
    assert res["cls_count"] == 4, res
    assert res["mlm_count"] == 20, res
    assert res["rows"] is None, res
    for name, (losses, by_hand) in res["evals"].items():
        assert losses == pytest.approx(by_hand, rel = 1e-5), name
    if res["eval_patched"]:  # newer transformers count right themselves, and log nan here
        assert res["nothing"] == 0, res


def test_kill_switch_keeps_transformers_count():
    res = _run({"UNSLOTH_CPU_NUM_ITEMS": "0"})
    assert not res["patched"], res
    assert res["count"] in (res["shifted"], res["unshifted"]), res  # transformers 4.x counts unshifted labels.
