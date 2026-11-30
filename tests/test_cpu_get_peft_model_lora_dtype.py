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

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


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


@pytest.mark.parametrize("lora_dtype", [torch.bfloat16, "bf16", "bfloat16"])
def test_bfloat16_is_refused_before_peft(lora_dtype):
    from peft import PeftModel
    FastCPUModel, model = _load()
    with pytest.raises(ValueError, match = "not supported on the CPU backend"):
        FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = lora_dtype)
    assert not isinstance(model, PeftModel)
    assert not any(".lora_" in n for n, _ in model.named_parameters())


@pytest.mark.parametrize("lora_dtype", [torch.float16, "int8", 3])
def test_bad_value_raises_value_error(lora_dtype):
    FastCPUModel, model = _load()
    with pytest.raises(ValueError, match = "lora_dtype must be"):
        FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, lora_dtype = lora_dtype)
