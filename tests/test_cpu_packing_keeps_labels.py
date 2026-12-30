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
def pack(data, stream = False, **kwargs):
    data = datasets.Dataset.from_list(data)
    if stream: data = data.to_iterable_dataset()
    args = trl.SFTConfig(output_dir = sys.argv[1], use_cpu = True, report_to = [], packing = True, max_length = 16, bf16 = False,
                         max_steps = 1, per_device_train_batch_size = 4, **kwargs)
    trainer = trl.SFTTrainer(model = model, args = args, train_dataset = data, processing_class = tokenizer)
    return trainer, list(trainer.train_dataset)

out = {}
ids_only = [{"input_ids": r["input_ids"]} for r in rows]
for kind in ("labels", "no labels", "stream"):
    trainer, packed = pack(ids_only if kind == "no labels" else rows, kind == "stream")
    batch = trainer.data_collator([dict(r) for r in packed])
    scored = batch["labels"][batch["labels"] != -100].tolist()
    out[kind] = {"rows": len(packed), "scored": sorted(scored)}
for kind, change in (("short", lambda x: x[:-2]), ("long", lambda x: x + x[-2:])):
    for stream in (False, True):
        bad = [dict(r, labels = change(r["labels"])) if i == 2 else r for i, r in enumerate(rows)]
        try: pack(bad, stream); out[f"{kind} {stream}"] = "no error"
        except Exception as e: out[f"{kind} {stream}"] = str(e)
if "shuffle_dataset" in trl.SFTConfig.__dataclass_fields__:
    many = [{"input_ids": [3 + i] * (4 + i % 5)} for i in range(40)]
    order = lambda data, on: [r["input_ids"] for r in pack(data, shuffle_dataset = on)[1]]
    labelled = [dict(r, labels = r["input_ids"]) for r in many]
    out["shuffle"] = [order(labelled, True) == order(many, True), order(many, True) != order(many, False)]
out["restored"] = "labels" not in datasets.Dataset.from_list(rows).select_columns(["input_ids"]).column_names
print("RESULT " + json.dumps(out), flush = True)
"""


@pytest.fixture(scope = "module")
def res(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("packing")
    env = {k: v for k, v in os.environ.items() if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")}
    env.update(CUDA_VISIBLE_DEVICES = "", UNSLOTH_FORCE_CPU = "1", OMP_NUM_THREADS = "2", TOKENIZERS_PARALLELISM = "false")
    out = subprocess.run(
        [sys.executable, "-c", _CODE, str(tmp_path)], capture_output = True, text = True, env = env, timeout = 600, cwd = tmp_path,
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, out.stdout[-3000:] + out.stderr[-5000:]
    return json.loads(lines[0][7:])


def _needs_packing():
    from unsloth_zoo.cpu.trainer import cpu_packing_supported
    if not cpu_packing_supported():
        pytest.skip("packing is off on the CPU with these versions")


def test_packed_rows_keep_their_labels(res):
    _needs_packing()
    rows = ((3, 9), (20, 5), (30, 12), (50, 7))
    answers = sorted(t for a, n in rows for t in range(a + 3, a + n))
    everything = sorted(t for a, n in rows for t in range(a + 1, a + n))
    for kind in ("labels", "stream"):
        assert res[kind]["scored"] == answers, kind
        assert res[kind]["rows"] < 4, "nothing was packed"
    # Without labels every token but the first of an example is scored.
    assert set(everything) <= set(res["no labels"]["scored"])
    assert res["no labels"]["rows"] == res["labels"]["rows"]
    assert res["restored"]


def test_labels_of_another_length_are_refused(res):
    _needs_packing()
    for kind, count in (("short", 10), ("long", 14)):
        assert f"row 2 has 12 ids and {count} labels" in res[f"{kind} False"]
        assert f"a row has 12 ids and {count} labels" in res[f"{kind} True"]


def test_trls_shuffle_before_packing_is_kept(res):
    if "shuffle" not in res:
        pytest.skip("this TRL does not shuffle before it packs")
    assert res["shuffle"] == [True, True]
