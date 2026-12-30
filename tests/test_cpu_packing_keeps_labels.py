# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Fresh interpreter: install_cpu_training_defaults patches TRL process-wide."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("transformers")
pytest.importorskip("trl")

_CODE = r"""
import json, sys
from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
install_cpu_training_defaults()
import datasets, torch, trl
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

model = LlamaForCausalLM(LlamaConfig(
    vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 1,
))
tokenizer = PreTrainedTokenizerFast(tokenizer_object = Tokenizer(models.WordLevel({f"w{i}": i for i in range(64)}, unk_token = "w0")),
                                    pad_token = "w1", eos_token = "w2")
rows = [{"input_ids": list(range(a, a + n)), "labels": [-100] * 3 + list(range(a + 3, a + n))} for a, n in ((3, 9), (20, 5), (30, 12), (50, 7))]
out = {}
for kind in ("labels", "no labels", "stream"):
    data = [r if kind != "no labels" else {"input_ids": r["input_ids"]} for r in rows]
    data = datasets.Dataset.from_list(data)
    if kind == "stream": data = data.to_iterable_dataset()
    args = trl.SFTConfig(output_dir = sys.argv[1], use_cpu = True, report_to = [], packing = True, max_length = 16, bf16 = False,
                         max_steps = 1, per_device_train_batch_size = 4)
    trainer = trl.SFTTrainer(model = model, args = args, train_dataset = data, processing_class = tokenizer)
    packed = list(trainer.train_dataset)
    batch = trainer.data_collator([dict(r) for r in packed])
    scored = batch["labels"][batch["labels"] != -100].tolist()
    out[kind] = {"rows": len(packed), "scored": sorted(scored)}
print("RESULT " + json.dumps(out), flush = True)
"""


def test_packed_rows_keep_their_labels(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")}
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", OMP_NUM_THREADS = "2", TOKENIZERS_PARALLELISM = "false")
    out = subprocess.run(
        [sys.executable, "-c", _CODE, str(tmp_path)], capture_output = True, text = True, env = env, timeout = 600, cwd = tmp_path,
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, out.stdout[-3000:] + out.stderr[-5000:]
    res = json.loads(lines[0][7:])
    rows = ((3, 9), (20, 5), (30, 12), (50, 7))
    answers = sorted(t for a, n in rows for t in range(a + 3, a + n))
    everything = sorted(t for a, n in rows for t in range(a + 1, a + n))
    for kind in ("labels", "stream"):
        assert res[kind]["scored"] == answers, kind
        assert res[kind]["rows"] < 4, "nothing was packed"
    # Without labels every token but the first of an example is scored.
    assert set(everything) <= set(res["no labels"]["scored"])
    assert res["no labels"]["rows"] == res["labels"]["rows"]
