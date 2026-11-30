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

"""CPU full finetuning of bfloat16 weights through transformers' Trainer: an update below half a weight's bfloat16
spacing still moves it on average (stochastic rounding), where torch's fused AdamW rounds it away. Norm weights at
1.0 under lr 2e-5 are the extreme case: round to nearest never moves one."""

import subprocess
import sys

import pytest
import torch

pytest.importorskip("transformers")
if not hasattr(torch, "_fused_adamw_"):
    pytest.skip("torch without fused AdamW", allow_module_level = True)


def _bf16_matmul_runs():
    """bfloat16 matmuls die with an illegal instruction on some CPUs (Windows x64 torch on AVX2 AMD): probe in a
    child, as the CPU loader does before it picks bfloat16."""
    code = "import torch; a = torch.ones(16, 16, dtype = torch.bfloat16); print(float((a @ a).sum()))"
    try:
        return subprocess.run([sys.executable, "-c", code], capture_output = True, timeout = 300).returncode == 0
    except Exception:
        return False


if not _bf16_matmul_runs():
    pytest.skip("bfloat16 matmul does not run on this CPU", allow_module_level = True)


def _train(tmp_path, monkeypatch, steps = 20):
    """Full finetuning of a tiny bfloat16 Llama with the CPU trainer defaults at lr 2e-5; returns (norm weights
    moved, norm weights, the torch optimizer)."""
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    monkeypatch.setenv("UNSLOTH_CPU_SDPA_GQA", "0")
    install_cpu_training_defaults()
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64)
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    norms = {n: p.detach().clone() for n, p in model.named_parameters() if "norm" in n}
    assert norms and all(bool((p == 1).all()) for p in norms.values())
    ids = torch.randint(0, 128, (16, 32), generator = torch.Generator().manual_seed(0))
    data = [{"input_ids": row, "labels": row} for row in ids]
    args = TrainingArguments(output_dir = str(tmp_path), max_steps = steps, per_device_train_batch_size = 4,
                             learning_rate = 2e-5, lr_scheduler_type = "constant", logging_steps = 100,
                             save_strategy = "no", report_to = [], use_cpu = True, bf16 = False,
                             optim = "adamw_torch_fused", seed = 0, dataloader_num_workers = 0)
    trainer = Trainer(model = model, args = args, train_dataset = data)
    trainer.train()
    moved = sum(int((p.detach() != norms[n]).sum()) for n, p in model.named_parameters() if n in norms)
    total = sum(p.numel() for p in norms.values())
    return moved, total, getattr(trainer.optimizer, "optimizer", trainer.optimizer)


def test_trainer_full_finetuning_moves_bfloat16_norm_weights(tmp_path, monkeypatch):
    """At lr 2e-5 every norm-weight update is below half the bfloat16 spacing of 1.0: round to nearest leaves all
    of them at exactly 1.0. About 20 x 2e-5 / 2**-7 = 5% move with stochastic rounding."""
    moved, total, optimizer = _train(tmp_path, monkeypatch)
    assert moved > 0.01 * total
    assert getattr(optimizer, "_unsloth_cpu_sr_steps", 0) == 20


def test_kill_switch_keeps_round_to_nearest(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    moved, _, _ = _train(tmp_path, monkeypatch)
    assert moved == 0
