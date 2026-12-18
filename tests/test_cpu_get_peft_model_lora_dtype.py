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

"""CPU get_peft_model(lora_dtype = ...): the GPU keyword never reaches LoraConfig (a TypeError there)."""

import functools
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


@pytest.fixture(autouse = True)
def _native_bf16_cpu(monkeypatch):
    # Since #3667, CPUs without AMX/AVX512-BF16 load bf16 as float32, so pin native bf16 for host-independent tests.
    from unsloth_zoo.cpu import runtime

    monkeypatch.setenv("UNSLOTH_CPU_BF16", "1")
    runtime.cpu_bf16_supported.cache_clear()
    yield
    runtime.cpu_bf16_supported.cache_clear()


def _load():
    from unsloth_zoo.cpu.loader import FastCPUModel
    model, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = False, dtype = torch.float32)
    return FastCPUModel, model


@pytest.mark.parametrize("lora_dtype", [None, torch.float32, "float32", "fp32", "torch.float32"])
def test_float32_or_unset_trains_float32_adapters(lora_dtype):
    FastCPUModel, model = _load()
    peft_model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = lora_dtype)
    adapters = [p for n, p in peft_model.named_parameters() if p.requires_grad and ".lora_" in n]
    assert adapters and all(p.dtype == torch.float32 for p in adapters)


@functools.cache
def _bf16_matmul_runs():
    """bfloat16 matmuls die with an illegal instruction on some CPUs (Windows x64 torch on AVX2 AMD)."""
    import subprocess
    code = "import torch; a = torch.ones(16, 16, dtype = torch.bfloat16); print(float((a @ a).sum()))"
    try:
        return subprocess.run([sys.executable, "-c", code], capture_output = True, timeout = 300).returncode == 0
    except Exception:
        return False


def _load_bf16():
    if not _bf16_matmul_runs():
        pytest.skip(reason = "bfloat16 matmul crashes on this CPU (illegal instruction), so bf16 adapters cannot run")
    from unsloth_zoo.cpu.loader import FastCPUModel
    model, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = False, dtype = torch.bfloat16)
    return FastCPUModel, model


def _adapters(model):
    return [p for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n]


@pytest.mark.parametrize("lora_dtype", [torch.bfloat16, "bf16", "bfloat16"])
def test_bfloat16_adapters_on_a_bfloat16_model(lora_dtype, monkeypatch):
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    FastCPUModel, model = _load_bf16()
    peft_model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = lora_dtype)
    adapters = _adapters(peft_model)
    assert adapters and all(p.dtype == torch.bfloat16 for p in adapters)


def test_reopened_adapter_honors_explicit_bfloat16_without_reinitializing(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    FastCPUModel, base = _load_bf16()
    original = FastCPUModel.get_peft_model(base, r = 4, lora_alpha = 4, lora_dtype = "bf16", random_state = 7)
    expected = [p.detach().clone() for p in _adapters(original)]
    original.save_pretrained(tmp_path)
    reopened, _ = FastCPUModel.from_pretrained(
        str(tmp_path), tokenizer_name = tiny_snapshot(), load_in_4bit = False, dtype = torch.bfloat16,
    )
    before = _adapters(reopened)
    assert before and len(before) == len(expected)
    assert FastCPUModel.get_peft_model(reopened) is reopened
    assert all(p.dtype == torch.float32 for p in before), "PEFT reopens the adapters in float32"
    assert FastCPUModel.get_peft_model(reopened, lora_dtype = "bf16") is reopened
    after = _adapters(reopened)
    assert len(after) == len(before)
    dtypes = sorted({str(p.dtype) for p in after})
    assert dtypes == ["torch.bfloat16"], f"{len(after)} reopened adapters have dtypes {dtypes} after lora_dtype = bf16"
    assert getattr(reopened, "_unsloth_cpu_lora_dtype", None) == torch.bfloat16, "no stochastic rounding marker"
    for old, new, saved in zip(before, after, expected):
        assert new is old, "the adapter Parameter was replaced"
        assert torch.equal(new, saved), f"saved adapter changed by {float((new.float() - saved.float()).abs().max())}"


@pytest.mark.parametrize("value", ["0", "false"])
def test_bfloat16_is_refused_before_peft_without_stochastic_rounding(value, monkeypatch):
    from peft import PeftModel
    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", value)
    FastCPUModel, model = _load()
    with pytest.raises(ValueError, match = "UNSLOTH_BF16_STOCHASTIC_ROUNDING=0"):
        FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = torch.bfloat16)
    assert not isinstance(model, PeftModel)
    assert not any(".lora_" in n for n, _ in model.named_parameters())


def test_bfloat16_adapters_need_a_bfloat16_model(monkeypatch, capsys):
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    FastCPUModel, model = _load()  # float32 weights
    peft_model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = torch.bfloat16)
    assert all(p.dtype == torch.float32 for p in _adapters(peft_model))
    assert "keeping float32 adapters" in capsys.readouterr().out


def test_bfloat16_adapters_on_a_bfloat16_model_with_an_fp8_table_first(monkeypatch):
    # An FP8 embedding is the first floating parameter: the model is still bfloat16.
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None:
        pytest.skip(reason = "torch without float8_e4m3fn")
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    FastCPUModel, model = _load_bf16()
    embed = model.get_input_embeddings()
    embed.weight = torch.nn.Parameter(embed.weight.detach().to(fp8), requires_grad = False)
    assert next(p for p in model.parameters() if p.is_floating_point()).dtype == fp8
    peft_model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = torch.bfloat16)
    adapters = _adapters(peft_model)
    assert adapters and all(p.dtype == torch.bfloat16 for p in adapters)


def _train_lora(tmp_path, monkeypatch, optim, steps = 6):
    from transformers import Trainer, TrainingArguments
    from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    monkeypatch.setenv("UNSLOTH_CPU_COMPILE", "0")
    install_cpu_training_defaults()
    FastCPUModel, model = _load_bf16()
    peft_model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = torch.bfloat16)
    before = {n: p.detach().float().clone() for n, p in peft_model.named_parameters() if ".lora_B." in n}
    ids = torch.randint(3, 1000, (8, 16), generator = torch.Generator().manual_seed(0))
    data = [{"input_ids": row, "labels": row} for row in ids]
    args = TrainingArguments(output_dir = str(tmp_path), max_steps = steps, per_device_train_batch_size = 4,
                             learning_rate = 1e-3, lr_scheduler_type = "constant", logging_steps = 100,
                             save_strategy = "no", report_to = [], use_cpu = True, bf16 = True, optim = optim,
                             seed = 0, dataloader_num_workers = 0)
    trainer = Trainer(model = peft_model, args = args, train_dataset = data)
    trainer.train()
    moved = sum(int((p.detach().float() != before[n]).sum()) for n, p in peft_model.named_parameters() if n in before)
    return peft_model, getattr(trainer.optimizer, "optimizer", trainer.optimizer), moved


def test_trainer_rounds_bfloat16_adapters_stochastically(tmp_path, monkeypatch):
    peft_model, optimizer, moved = _train_lora(tmp_path, monkeypatch, "adamw_torch_fused")
    assert all(p.dtype == torch.bfloat16 for p in _adapters(peft_model))
    assert getattr(optimizer, "_unsloth_cpu_sr_steps", 0) == 6
    assert moved > 0


def test_trainer_without_stochastic_rounding_trains_float32_adapters(tmp_path, monkeypatch, capsys):
    peft_model, optimizer, moved = _train_lora(tmp_path, monkeypatch, "sgd")
    assert type(optimizer).__name__ == "SGD"
    assert all(p.dtype == torch.float32 for p in _adapters(peft_model))
    assert moved > 0
    assert "LoRA weights train in float32" in capsys.readouterr().out


@pytest.mark.parametrize("lora_dtype", [torch.float16, "int8", 3])
def test_bad_value_raises_value_error(lora_dtype):
    FastCPUModel, model = _load()
    with pytest.raises(ValueError, match = "lora_dtype must be"):
        FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = lora_dtype)
