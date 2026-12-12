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

"""Two gloo ranks of CPU full finetuning through the CPU SFTTrainer: DDP keeps gradients as views of its
reduction buckets (one copy instead of two), the trained weights are bitwise those of the copying path,
and LoRA, gradient accumulation and UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW=0 keep torch's default."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("trl")
pytest.importorskip("accelerate")
if importlib.util.find_spec("unsloth") is None:
    pytest.skip(reason = "needs unsloth: its CPU backend installs the zoo CPU SFTTrainer under test", allow_module_level = True)

_ROOT = Path(__file__).resolve().parents[1]

_WORKER = r"""
import hashlib, json, os, sys
import unsloth
from unsloth import FastLanguageModel
import torch, trl
from datasets import Dataset
from transformers import TrainerCallback
mode, ga, out_dir, model_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
torch.manual_seed(0)
model, tok = FastLanguageModel.from_pretrained(model_dir, max_seq_length = 32, dtype = torch.float32,
                                               load_in_4bit = False, full_finetuning = mode == "full")
if mode == "lora":
    model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, lora_dropout = 0, random_state = 0,
                                             target_modules = ["q_proj", "v_proj"], use_gradient_checkpointing = False)
gen = torch.Generator().manual_seed(0)
ds = Dataset.from_list([{"input_ids": torch.randint(4, 128, (32,), generator = gen).tolist()} for _ in range(16)])
cfg = trl.SFTConfig(output_dir = out_dir, max_steps = 2, per_device_train_batch_size = 2,
                    gradient_accumulation_steps = ga, learning_rate = 1e-3, optim = "adamw_torch",
                    report_to = [], save_strategy = "no", use_cpu = True, bf16 = False, seed = 0,
                    dataset_num_proc = 1, max_length = 32, ddp_find_unused_parameters = False,
                    gradient_checkpointing = False, disable_tqdm = True)
params = [p for p in model.parameters() if p.requires_grad]
grads = []
class Grads(TrainerCallback):
    def on_pre_optimizer_step(self, *args, **kwargs):
        h = hashlib.sha256()
        for p in params:
            h.update(p.grad.detach().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
        grads.append(h.hexdigest())
trainer = trl.SFTTrainer(model = model, args = cfg, train_dataset = ds, processing_class = tok, callbacks = [Grads()])
trainer.train()
ddp = trainer.model_wrapped
h = hashlib.sha256()
for p in params:
    h.update(p.detach().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
print("RESULT " + json.dumps({
    "ddp": isinstance(ddp, torch.nn.parallel.DistributedDataParallel),
    "view": bool(getattr(ddp, "gradient_as_bucket_view", False)),
    "grads": grads, "weights": h.hexdigest(),
}), flush = True)
"""


def _tiny_llama(path):
    import tokenizers
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    if (path / "config.json").exists():
        return path
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64,
                         bos_token_id = 3, eos_token_id = 2, pad_token_id = 1, tie_word_embeddings = False)
    LlamaForCausalLM(config).save_pretrained(path)
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "t0", pad_token = "t1", eos_token = "t2").save_pretrained(path)
    return path


def _run(tmp_path, mode, ga, extra = None):
    from tests._rendezvous_port import free_port

    port = free_port()
    model_dir = _tiny_llama(tmp_path.parent / "tiny_llama")
    # Markers the zoo import in this process exported would make the child skip its own CPU backend setup.
    drop = ("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", "UNSLOTH_PATCHED", "UNSLOTH_ZOO_IS_PRESENT", "UNSLOTH_ALLOW_CPU",
            "UNSLOTH_DISABLE_CPU_FALLBACK")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1", TOKENIZERS_PARALLELISM = "false",
               MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), WORLD_SIZE = "2", LOCAL_WORLD_SIZE = "2",
               ACCELERATE_USE_CPU = "true", UNSLOTH_FORCE_CPU = "1", **(extra or {}))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, mode, str(ga), str(tmp_path / f"out_{mode}_{ga}"), str(model_dir)],
            stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True,
            env = {**env, "RANK": str(r), "LOCAL_RANK": str(r)}, cwd = str(tmp_path),
        )
        for r in range(2)
    ]
    results = []
    for p in procs:
        try:
            stdout, stderr = p.communicate(timeout = 600)
        except subprocess.TimeoutExpired:
            for q in procs:
                q.kill()
            raise
        assert p.returncode == 0, stderr[-6000:]
        line = [x for x in stdout.splitlines() if x.startswith("RESULT ")]
        assert line, stdout[-3000:] + stderr[-3000:]
        results.append(json.loads(line[-1][7:]))
    assert all(r["ddp"] for r in results), results
    # Replicas agree.
    assert results[0]["grads"] == results[1]["grads"] and results[0]["weights"] == results[1]["weights"]
    return results[0]


def test_full_finetuning_gradients_are_bucket_views(tmp_path):
    views = _run(tmp_path, "full", 1)
    copies = _run(tmp_path, "full", 1, {"UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW": "0"})
    assert views["view"] is True
    assert copies["view"] is False
    # The same reduced gradients and trained weights, bit for bit.
    assert views["grads"] == copies["grads"] and views["weights"] == copies["weights"]


@pytest.mark.parametrize("mode, ga", [("lora", 1), ("full", 2)])
def test_lora_and_accumulation_keep_torch_default(tmp_path, mode, ga):
    assert _run(tmp_path, mode, ga)["view"] is False
