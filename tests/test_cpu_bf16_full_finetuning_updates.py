# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import subprocess
import sys

import pytest
import torch

pytest.importorskip("transformers")
if not hasattr(torch, "_fused_adamw_"):
    pytest.skip("torch without fused AdamW", allow_module_level = True)


def _bf16_matmul_runs():
    """Some CPUs crash on bfloat16 matmul, so probe in a child process."""
    code = "import torch; a = torch.ones(16, 16, dtype = torch.bfloat16); print(float((a @ a).sum()))"
    try:
        return subprocess.run([sys.executable, "-c", code], capture_output = True, timeout = 300).returncode == 0
    except Exception:
        return False


if not _bf16_matmul_runs():
    pytest.skip("bfloat16 matmul does not run on this CPU", allow_module_level = True)


def _train(tmp_path, monkeypatch, steps = 20):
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
    """Round to nearest moves no norm weights."""
    moved, total, optimizer = _train(tmp_path, monkeypatch)
    assert moved > 0.01 * total
    assert getattr(optimizer, "_unsloth_cpu_sr_steps", 0) == 20


def test_kill_switch_keeps_round_to_nearest(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    moved, _, _ = _train(tmp_path, monkeypatch)
    assert moved == 0
