# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


_TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def _tiny_model():
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(_TINY, dtype = torch.float32, attn_implementation = "sdpa")
    except Exception as error:
        pytest.skip(f"{_TINY} unavailable: {error}")


class _GcArgs:
    def __init__(self, gc = True, length = 128, batch = 2):
        self.gradient_checkpointing = gc
        self.max_length = length
        self.per_device_train_batch_size = batch


def test_use_gradient_checkpointing_false_beats_trl_default(monkeypatch):
    from unsloth_zoo.cpu import trainer
    # "unsloth" may drop checkpointing when RAM is plentiful, so pin free RAM to none.
    monkeypatch.setattr(trainer, "available_ram", lambda: 0, raising = False)
    model = _tiny_model()
    model._unsloth_cpu_gradient_checkpointing = False
    args = _GcArgs()
    assert trainer._auto_cpu_gradient_checkpointing(model, args) is True
    assert args.gradient_checkpointing is False
    model._unsloth_cpu_gradient_checkpointing = "unsloth"
    args = _GcArgs()
    assert not trainer._auto_cpu_gradient_checkpointing(model, args) and args.gradient_checkpointing is True


def test_get_peft_model_records_the_choice():
    from unsloth_zoo.cpu import loader
    model = _tiny_model()
    lora = loader.FastCPUModel.get_peft_model(model, r = 4, use_gradient_checkpointing = False)
    assert getattr(lora, "_unsloth_cpu_gradient_checkpointing") is False
    loader.FastCPUModel.for_training(lora, use_gradient_checkpointing = True)
    assert getattr(lora, "_unsloth_cpu_gradient_checkpointing") is True


def test_use_gradient_checkpointing_false_also_clears_activation_checkpointing(monkeypatch, tmp_path):
    """transformers >= 5.24 reads activation_checkpointing."""
    from transformers import TrainingArguments
    from unsloth_zoo.cpu import trainer
    monkeypatch.setattr(trainer, "available_ram", lambda: 0, raising = False)
    model = torch.nn.Linear(2, 2)
    model._unsloth_cpu_gradient_checkpointing = False
    args = _GcArgs()
    args.activation_checkpointing = True
    assert trainer._auto_cpu_gradient_checkpointing(model, args) is True
    assert args.gradient_checkpointing is False and args.activation_checkpointing is False
    args = _GcArgs(gc = False)
    args.activation_checkpointing = True
    assert trainer._auto_cpu_gradient_checkpointing(model, args) is True
    assert args.activation_checkpointing is False
    real = TrainingArguments(output_dir = str(tmp_path), gradient_checkpointing = True, report_to = "none")
    assert trainer._auto_cpu_gradient_checkpointing(model, real) is True
    assert not real.gradient_checkpointing and not getattr(real, "activation_checkpointing", False)


def test_auto_checkpointing_off_also_clears_activation_checkpointing(monkeypatch):
    from unsloth_zoo.cpu import trainer
    monkeypatch.setattr(trainer, "available_ram", lambda: 1 << 40, raising = False)
    monkeypatch.delenv("UNSLOTH_CPU_AUTO_GC", raising = False)
    model = _tiny_model()
    model._unsloth_cpu_gradient_checkpointing = "unsloth"
    args = _GcArgs()
    args.activation_checkpointing = True
    assert trainer._auto_cpu_gradient_checkpointing(model, args) is True
    assert args.gradient_checkpointing is False and args.activation_checkpointing is False
