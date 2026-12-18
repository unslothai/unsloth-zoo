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

"""CPU GKD / Online DPO with gradient checkpointing sample their rollouts with the KV cache, as the GPU route does
(TRL sets use_cache = not gradient_checkpointing, yet turns checkpointing off while generating): after the
prefill each decode step feeds one token, not the whole sequence again. The config is restored afterwards."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("trl")

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import torch
import unsloth
from unsloth import FastLanguageModel
import tokenizers, transformers
from transformers import PreTrainedTokenizerFast
from datasets import Dataset
import trl

path, out, kind = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    import trl.experimental.gkd as gkd, trl.experimental.online_dpo as odpo
except ImportError:
    gkd = odpo = trl
torch.manual_seed(0)
cfg = transformers.LlamaConfig(vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                               num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128,
                               bos_token_id = 3, eos_token_id = 2, pad_token_id = 1)
transformers.LlamaForCausalLM(cfg).save_pretrained(path)
vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2, **{f"t{i}": i for i in range(3, 128)}}
tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
tok = PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>",
                              model_input_names = ["input_ids", "attention_mask"])
tok.chat_template = "{% for message in messages %}{{ message['content'] + ' ' }}{% endfor %}"
tok.save_pretrained(path)

model, tok = FastLanguageModel.from_pretrained(path, max_seq_length = 128, dtype = torch.float32,
                                               load_in_4bit = False, local_files_only = True)
model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"],
                                         use_gradient_checkpointing = True, random_state = 0)
teacher = transformers.AutoModelForCausalLM.from_pretrained(path, local_files_only = True)
rows = [[{"role": "user", "content": " ".join(f"t{(5 * i + j) % 120 + 4}" for j in range(20))},
         {"role": "assistant", "content": "t25 t77 t12"}] for i in range(4)]
common = dict(output_dir = out, use_cpu = True, max_steps = 1, per_device_train_batch_size = 2, max_length = 96,
              max_new_tokens = 6, temperature = 0.9, report_to = "none", save_strategy = "no",
              gradient_checkpointing = True, disable_tqdm = True,
              gradient_checkpointing_kwargs = {"use_reentrant": False})
if kind == "gkd":
    args = gkd.GKDConfig(lmbda = 1.0, **common)
    trainer = gkd.GKDTrainer(model = model, teacher_model = teacher, processing_class = tok, args = args,
                             train_dataset = Dataset.from_dict({"messages": rows}))
else:
    args = odpo.OnlineDPOConfig(**common)
    trainer = odpo.OnlineDPOTrainer(model = model, reward_funcs = lambda completions, **k: [float(len(str(c))) for c in completions],
                                    processing_class = tok, args = args,
                                    train_dataset = Dataset.from_dict({"prompt": [r[:1] for r in rows]}))
config, settings = trainer.generation_config, getattr(trainer, "generation_kwargs", None)
before = [config.use_cache, (settings or {}).get("use_cache")]
widths, generating = [], [False]
original = model.generate

def generate(*a, **k):
    generating[0] = True
    try:
        return original(*a, **k)
    finally:
        generating[0] = False

model.generate = generate
q_proj = model.get_base_model().model.layers[0].self_attn.q_proj
hook = q_proj.register_forward_pre_hook(lambda m, i: widths.append(i[0].shape[1]) if generating[0] else None)
trainer.train()
hook.remove()
print("PROBE " + json.dumps({
    "device_type": unsloth.DEVICE_TYPE,
    "trl": trl.__version__,
    "widths": widths,
    "before": before,
    "after": [config.use_cache, (settings or {}).get("use_cache")],
    "has_settings": settings is not None,
    "restored": trainer.generation_config is config and getattr(trainer, "generation_kwargs", None) is settings,
}))
"""


@pytest.mark.parametrize("kind", ["gkd", "online_dpo"])
def test_cpu_rollout_reuses_kv_cache_under_checkpointing(tmp_path, kind):
    env = {k: v for k, v in os.environ.items()
           if k not in ("UNSLOTH_ALLOW_CPU", "UNSLOTH_FORCE_CPU", "UNSLOTH_DISABLE_CPU_FALLBACK")}
    env.update(CUDA_VISIBLE_DEVICES = "", HF_HUB_OFFLINE = "1", UNSLOTH_RL_EXPERIMENTAL_FAST_GENERATE = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_ROOT), env.get("PYTHONPATH")]))
    proc = subprocess.run([sys.executable, "-c", _PROBE, str(tmp_path / "m"), str(tmp_path / "out"), kind],
                          capture_output = True, text = True, env = env, timeout = 900)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
    if not lines:
        pytest.fail(proc.stdout[-2000:] + proc.stderr[-4000:])
    res = json.loads(lines[-1][6:])
    if res["device_type"] != "cpu":
        pytest.skip(reason = f"the CPU route is under test; this host selects {res['device_type']}")
    widths = res["widths"]
    settings = False if res["has_settings"] else None  # TRL 0.x has no generation_kwargs
    assert res["before"] == [False, settings], res  # TRL's choice under gradient checkpointing
    assert widths and widths[0] > 1 and set(widths[1:]) == {1}, res  # one prefill, then one token per step
    assert res["restored"] and res["after"] == [False, settings], res
