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

import importlib.util
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402

_SCRIPT = r"""
import os, sys, torch
os.environ["UNSLOTH_CPU_BF16"] = "1"
os.environ["UNSLOTH_CPU_COMPILE"] = "0"
os.environ.pop("UNSLOTH_BF16_STOCHASTIC_ROUNDING", None)
import unsloth
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer
from datasets import Dataset
model, tok = FastLanguageModel.from_pretrained(sys.argv[2], load_in_4bit = False, dtype = torch.bfloat16)
model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = torch.bfloat16)
before = {n: p.detach().float().clone() for n, p in model.named_parameters() if ".lora_B." in n}
ids = torch.randint(3, 1000, (8, 16), generator = torch.Generator().manual_seed(0))
args = SFTConfig(output_dir = sys.argv[3], max_steps = 3, per_device_train_batch_size = 4, learning_rate = 1e-3,
                 report_to = [], use_cpu = True, bf16 = True, optim = sys.argv[1], save_strategy = "no", seed = 0,
                 dataset_num_proc = 1)
trainer = SFTTrainer(model = model, args = args, train_dataset = Dataset.from_list([{"input_ids": r.tolist()} for r in ids]),
                     processing_class = tok)
trainer.train()
dtypes = sorted({str(p.dtype) for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n})
moved = sum(int((p.detach().float() != before[n]).sum()) for n, p in model.named_parameters() if n in before)
print("RESULT", dtypes, moved)
"""


@pytest.mark.parametrize("optim", ["muon", "adamw_4bit_unsloth"])
def test_own_rounding_optimizers_keep_bfloat16_adapters(optim, tmp_path):
    if importlib.util.find_spec("unsloth") is None:
        pytest.skip(reason = "needs Unsloth for its Muon / AdamW4bit optimizers")
    tests = os.path.dirname(os.path.abspath(__file__))
    # The child loads this snapshot, not the repo id: conftest points HF_HOME at an empty per-test dir that the child
    # inherits, and an HF_HUB_OFFLINE=1 set earlier in this worker would leave it nothing to load.
    model_dir = tiny_snapshot()
    # The test session's UNSLOTH_ALLOW_CPU makes Unsloth take its GPU path: run the plain CPU backend.
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_ALLOW_CPU" and not k.startswith("ACCELERATE_")}
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(tests), os.environ.get("PYTHONPATH", "")])
    run = subprocess.run([sys.executable, "-c", _SCRIPT, optim, model_dir, str(tmp_path)], capture_output = True,
                         text = True, timeout = 600, env = env)
    out = run.stdout + run.stderr
    if "illegal instruction" in out.lower():
        pytest.skip(reason = "bfloat16 matmul crashes on this CPU")
    assert run.returncode == 0, out[-4000:]
    result = [line for line in run.stdout.splitlines() if line.startswith("RESULT")]
    assert result and result[0].startswith("RESULT ['torch.bfloat16'] ") and int(result[0].split()[-1]) > 0, \
        out[-4000:]
    assert "train in float32" not in out
