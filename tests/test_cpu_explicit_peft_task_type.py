# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""CPU get_peft_model(task_type = ...) used to raise TypeError (task_type passed twice to LoraConfig)."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


def _wrapper(num_labels, task_type, monkeypatch, load_in_4bit = False):
    from unsloth_zoo.cpu import runtime
    from unsloth_zoo.cpu.loader import FastCPUModel

    if load_in_4bit:
        monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")
        runtime.cpu_bnb_4bit_supported.cache_clear()
        if not runtime.cpu_bnb_4bit_supported():
            pytest.skip("bitsandbytes NF4 does not run on this CPU")
    extra = {"num_labels": num_labels} if num_labels else {}
    model, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = load_in_4bit, dtype = torch.float32, **extra)
    try:
        peft_model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"],
                                                 task_type = task_type)
    except TypeError as error:
        pytest.fail(f"get_peft_model(task_type = {task_type!r}) raised TypeError: {error}")
    return peft_model


@pytest.mark.parametrize("load_in_4bit", [False, True], ids = ["16bit", "nf4"])
@pytest.mark.parametrize("enum", [False, True], ids = ["string", "enum"])
@pytest.mark.parametrize("num_labels, task, wrapper", [
    (None, "CAUSAL_LM", "PeftModelForCausalLM"),
    (2, "SEQ_CLS", "PeftModelForSequenceClassification"),
])
def test_explicit_task_type(num_labels, task, wrapper, enum, load_in_4bit, monkeypatch):
    from peft import TaskType

    task_type = getattr(TaskType, task) if enum else task
    peft_model = _wrapper(num_labels, task_type, monkeypatch, load_in_4bit)
    assert type(peft_model).__name__ == wrapper, f"task_type = {task_type!r} gave {type(peft_model).__name__}"
    saved = str(peft_model.peft_config["default"].task_type)
    assert saved.endswith(task), f"saved task_type {saved}, expected {task}"


@pytest.mark.parametrize("num_labels, wrapper", [
    (None, "PeftModelForCausalLM"), (2, "PeftModelForSequenceClassification"),
])
def test_omitted_task_type_is_inferred(num_labels, wrapper, monkeypatch):
    peft_model = _wrapper(num_labels, None, monkeypatch)
    assert type(peft_model).__name__ == wrapper, f"task_type = None gave {type(peft_model).__name__}"
