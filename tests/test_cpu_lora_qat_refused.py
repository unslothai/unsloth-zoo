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


"""CPU get_peft_model: an enabled qat_scheme is refused, never silently trained as plain LoRA."""

import pytest


def _qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    config = Qwen3Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
                         max_position_embeddings = 32, pad_token_id = 0)
    return Qwen3ForCausalLM(config)


@pytest.mark.parametrize("scheme", ["int4", "int8-int4", "fp8-int4"])
def test_cpu_lora_refuses_qat_scheme(scheme):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = _qwen3()
    with pytest.raises(NotImplementedError, match = "qat_scheme"):
        FastCPUModel.get_peft_model(model, r = 4, qat_scheme = scheme, use_gradient_checkpointing = False)
    # Refused before PEFT touched the model.
    assert not any("lora_" in name for name, _ in model.named_parameters())
    assert all(p.requires_grad for p in model.parameters())


def test_cpu_lora_refuses_qat_scheme_on_a_reloaded_adapter():
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = get_peft_model(_qwen3(), LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "CAUSAL_LM"))
    with pytest.raises(NotImplementedError, match = "qat_scheme"):
        FastCPUModel.get_peft_model(model, r = 4, qat_scheme = "int4")
    assert FastCPUModel.get_peft_model(model, r = 4) is model


@pytest.mark.parametrize("off", [None, False, 0])
def test_cpu_lora_accepts_qat_scheme_off(off):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, qat_scheme = off, use_gradient_checkpointing = False)
    assert any("lora_A" in name for name, _ in peft_model.named_parameters())
