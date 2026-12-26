# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


def _recipe():
    pytest.importorskip("torchao")
    from transformers import TorchAoConfig
    try:
        from torchao.quantization import Int8WeightOnlyConfig
        return TorchAoConfig(quant_type = Int8WeightOnlyConfig())
    except Exception as error:
        pytest.skip(reason = f"this torchao / transformers pair has no config-object recipes: {error}")


def _int8_layers(model):
    from unsloth_zoo.cpu.loader import _torchao_int_data

    seen = set()  # a LoRA wrapper's .weight is its base layer's, so count tensors once
    for module in model.modules():
        data = _torchao_int_data(getattr(module, "weight", None))
        if getattr(data, "dtype", None) == torch.int8:
            seen.add(id(data))
    return len(seen)


@pytest.mark.parametrize("load_in_4bit", [False, True], ids = ["load_in_4bit_false", "load_in_4bit_true"])
def test_explicit_torchao_int8_recipe_is_honoured(load_in_4bit, monkeypatch):
    from unsloth_zoo.cpu import runtime
    from unsloth_zoo.cpu.loader import FastCPUModel

    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")  # without the fix the 4-bit request stays NF4
    runtime.cpu_bnb_4bit_supported.cache_clear()
    model, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = load_in_4bit, dtype = torch.float32,
                                            quantization_config = _recipe())
    linears = sum(isinstance(m, torch.nn.Linear) and "lm_head" not in n for n, m in model.named_modules())
    int8 = _int8_layers(model)
    assert int8 > 0, f"0 of {linears} projections are INT8 ({model._unsloth_cpu_load_mode})"
    assert model._unsloth_cpu_load_mode == "torchao"
    model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
    ids = torch.randint(1, 100, (2, 8))
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), "LoRA gradients missing"
    assert _int8_layers(model) == int8, "the INT8 base changed after get_peft_model"


def test_no_recipe_stays_dense():
    from unsloth_zoo.cpu.loader import FastCPUModel

    model, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = False, dtype = torch.float32)
    assert _int8_layers(model) == 0
