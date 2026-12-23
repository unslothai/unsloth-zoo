# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU SFTTrainer without an SFTConfig (no args, or a plain TrainingArguments) trains on rows up to the load's
max_seq_length, as with an SFTConfig and as on GPU. TRL built the SFTConfig itself after Unsloth's defaults had run,
so rows were cut to TRL's 1024 tokens with no message."""

import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("datasets")

_SCRIPT = r'''
import json, sys
import torch
from datasets import Dataset
from transformers import TrainingArguments
from unsloth_zoo.cpu import FastCPUModel, install_cpu_training_defaults
install_cpu_training_defaults()
from trl import SFTConfig, SFTTrainer
common = dict(per_device_train_batch_size = 1, max_steps = 1, report_to = "none", use_cpu = True)
rows = Dataset.from_dict({"text": ["a b " * 750] * 2})
out = {}
for name, config in dict(
    none = lambda: None, plain = lambda: TrainingArguments("out", **common), sft = lambda: SFTConfig("out", **common),
    short = lambda: SFTConfig("out", max_length = 64, **common),
).items():
    for positional in (False, True):
        model, tokenizer = FastCPUModel.from_pretrained(sys.argv[1], max_seq_length = 2048, load_in_4bit = False,
                                                        dtype = torch.float32)
        model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
        args = config()
        data = dict(processing_class = tokenizer, train_dataset = rows)
        if positional:
            trainer = SFTTrainer(model, args, **data)
        else:
            trainer = SFTTrainer(model = model, **data, **({} if args is None else {"args": args}))
        width = next(iter(trainer.get_train_dataloader()))["input_ids"].shape[1]
        out[f"{name}-{positional}"] = [width, trainer.args.max_length, trainer.args.output_dir]
print("RESULT" + json.dumps(out))
'''


def test_rows_keep_the_loads_max_seq_length(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    backend = Tokenizer(models.WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2, "a": 3, "b": 4}, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    path = str(tmp_path / "tiny-llama")
    PreTrainedTokenizerFast(tokenizer_object = backend, pad_token = "<pad>", eos_token = "</s>",
                            unk_token = "<unk>").save_pretrained(path)
    LlamaForCausalLM(LlamaConfig(
        vocab_size = 8, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 1, max_position_embeddings = 4096, pad_token_id = 0, eos_token_id = 1, bos_token_id = None,
    )).save_pretrained(path)
    tree = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "2", HF_HUB_OFFLINE = "1",
               PYTHONPATH = os.pathsep.join(filter(None, [tree, os.environ.get("PYTHONPATH")])))
    done = subprocess.run([sys.executable, "-c", _SCRIPT, path], capture_output = True, text = True, timeout = 600,
                          env = env, cwd = str(tmp_path))
    line = next((x for x in done.stdout.splitlines() if x.startswith("RESULT")), None)
    assert line, (done.stdout[-2000:], done.stderr[-4000:])
    out = json.loads(line[len("RESULT"):])
    widths = {k: v[0] for k, v in out.items()}
    # TRL appends one eos.
    assert widths == {f"{k}-{p}": 64 if k == "short" else 1501
                      for k in ("none", "plain", "sft", "short") for p in (False, True)}, out
    assert all(os.path.basename(out[f"none-{p}"][2]) == "tiny-llama-SFT" for p in (False, True)), out


def test_default_output_dir_matches_trl():
    from types import SimpleNamespace as NS
    from unsloth_zoo.cpu.trainer import _default_sft_output_dir
    assert _default_sft_output_dir("org/name") == "name-SFT"
    assert _default_sft_output_dir(NS(config = NS(_name_or_path = "/models/name/"))) == "name-SFT"
    # Vision configs may keep the name on text_config only.
    assert _default_sft_output_dir(NS(config = NS(_name_or_path = "", text_config = NS(_name_or_path = "org/vlm")))) == "vlm-SFT"
    assert _default_sft_output_dir(NS(config = NS(_name_or_path = ""))) == "outputs"
