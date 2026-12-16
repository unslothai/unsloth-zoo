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

"""An explicit quantization_config = TorchAoConfig(Int8WeightOnlyConfig()) on CPU: the GPU FastModel route hands it to
transformers. The CPU loader dropped it, so the model trained dense (load_in_4bit = False) or NF4 (load_in_4bit = True)
with not one INT8 projection."""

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
    except Exception as error:  # torchao / transformers pair without config-object recipes
        pytest.skip(f"TorchAoConfig(Int8WeightOnlyConfig()) unavailable: {error}")


def _int8_layers(model):
    seen = set()  # a LoRA wrapper's .weight is its base layer's: count each INT8 tensor once
    for module in model.modules():
        weight = getattr(module, "weight", None)
        data = getattr(weight, "qdata", None)
        if data is None:
            data = getattr(getattr(weight, "tensor_impl", None), "int_data", None)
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
