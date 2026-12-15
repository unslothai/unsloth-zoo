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

"""lora_bias=True merged export after merge_adapter(): PEFT already added lora_B.bias to the live base bias,
so the export must add it once, and a merged adapter that is not exported must not leak into the bias."""

from __future__ import annotations

import pytest
import torch

import _merge_e2e_helpers as H

TARGETS = ["q_proj", "v_proj"]


def _build(tmp_path):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    if not H.family_available("llama"):
        pytest.skip(reason = "the installed transformers has no llama config, so no tiny llama can be built")
    base = str(tmp_path / "base")
    spec = H.make_spec("llama")
    spec.config.attention_bias = True
    torch.manual_seed(H.SEED)
    model = AutoModelForCausalLM.from_config(spec.config).to(torch.float32)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".bias"):
                p.copy_(torch.randn_like(p))
    model.save_pretrained(base, safe_serialization = True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype = torch.float32)
    model.config._name_or_path = base
    peft_model = get_peft_model(model, LoraConfig(
        r = 4, lora_alpha = 8, lora_dropout = 0.0, target_modules = TARGETS, lora_bias = True))
    H.seed_lora(peft_model)
    return base, peft_model


def _expected_biases(peft_model, adapter = "default"):
    expected = {}
    for name, module in peft_model.named_modules():
        if hasattr(module, "lora_B") and adapter in module.lora_B and module.lora_B[adapter].bias is not None:
            key = H._strip_peft_prefix(name) + ".bias"
            delta = module.scaling[adapter] * module.lora_B[adapter].bias.detach().float()
            expected[key] = module.base_layer.bias.detach().float().cpu() + delta.cpu()
    assert expected
    return expected


def _set_lora_bias(peft_model, adapter, value):
    with torch.no_grad():
        for name, p in peft_model.named_parameters():
            if f".lora_B.{adapter}." in name and name.endswith(".bias"):
                p.fill_(value)


@pytest.mark.parametrize("merged", [False, True])
def test_lora_bias_added_once_after_merge_adapter(tmp_path, merged):
    base, peft_model = _build(tmp_path)
    _set_lora_bias(peft_model, "default", 0.25)
    expected = _expected_biases(peft_model)
    if merged:
        peft_model.merge_adapter()
    H.run_merge(peft_model, base, str(tmp_path / "out"), save_dtype = torch.float32)
    saved = H.read_safetensors_dir(str(tmp_path / "out"))
    for key, value in expected.items():
        torch.testing.assert_close(saved[key].float(), value, rtol = 0, atol = 1e-6, msg = key)


def test_other_merged_adapter_bias_does_not_leak(tmp_path):
    from peft import LoraConfig

    base, peft_model = _build(tmp_path)
    _set_lora_bias(peft_model, "default", 0.25)
    expected = _expected_biases(peft_model)
    peft_model.add_adapter("other", LoraConfig(
        r = 4, lora_alpha = 8, lora_dropout = 0.0, target_modules = TARGETS, lora_bias = True))
    _set_lora_bias(peft_model, "other", 0.5)
    peft_model.base_model.merge_adapter(adapter_names = ["default", "other"])
    assert peft_model.active_adapter == "default"
    H.run_merge(peft_model, base, str(tmp_path / "out"), save_dtype = torch.float32)
    saved = H.read_safetensors_dir(str(tmp_path / "out"))
    for key, value in expected.items():
        torch.testing.assert_close(saved[key].float(), value, rtol = 0, atol = 1e-6, msg = key)
