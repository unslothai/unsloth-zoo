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

"""Qwen2-MoE / Qwen3-Next shared_expert_gate is Linear(H, 1): auto LoRA gave it an adapter far larger than the layer and
4-bit loads NF4-quantized it, unlike the router beside it."""
import re

import pytest
import torch
import torch.nn as nn

from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES, get_peft_regex


def _qwen2_moe():
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
    cfg = Qwen2MoeConfig(
        hidden_size = 64, intermediate_size = 64, moe_intermediate_size = 32, shared_expert_intermediate_size = 64,
        num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, num_experts = 4,
        num_experts_per_tok = 2, vocab_size = 128,
    )
    with torch.device("meta"):
        return Qwen2MoeForCausalLM(cfg)


def _qwen3_next():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3NextConfig"):
        pytest.skip("transformers without Qwen3-Next")
    cfg = transformers.Qwen3NextConfig(
        hidden_size = 64, intermediate_size = 64, moe_intermediate_size = 32, shared_expert_intermediate_size = 64,
        num_hidden_layers = 4, num_attention_heads = 4, num_key_value_heads = 2, num_experts = 4,
        num_experts_per_tok = 2, vocab_size = 128, head_dim = 16, linear_num_value_heads = 4,
        linear_num_key_heads = 2, linear_key_head_dim = 16, linear_value_head_dim = 16,
    )
    with torch.device("meta"):
        return transformers.Qwen3NextForCausalLM(cfg)


def _targets(model, **kwargs):
    regex = get_peft_regex(model, finetune_vision_layers = False, **kwargs)
    return [
        name for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and re.fullmatch(regex, name)
    ]


@pytest.mark.parametrize("build", [_qwen2_moe, _qwen3_next])
def test_shared_expert_gate_is_not_an_auto_lora_target(build):
    model = build()
    gates = [n for n, m in model.named_modules() if n.endswith(".shared_expert_gate")]
    assert gates and all(model.get_submodule(n).out_features == 1 for n in gates)
    targets = _targets(model)
    assert not [t for t in targets if t.endswith("shared_expert_gate")], targets
    assert not [t for t in targets if t.endswith("mlp.gate")], targets
    assert any(t.endswith("shared_expert.up_proj") for t in targets), targets


def test_explicit_target_modules_still_trains_the_shared_expert_gate():
    targets = _targets(_qwen2_moe(), target_modules = ["q_proj", "shared_expert_gate"])
    assert sum(t.endswith("shared_expert_gate") for t in targets) == 2, targets


def test_shared_expert_gate_stays_out_of_4bit():
    import unsloth_zoo.patching_utils  # noqa: F401  installs the skip-list matching patch
    names = ["model.layers.0.mlp.shared_expert_gate", "model.language_model.layers.3.mlp.shared_expert_gate"]
    converts = ["model.layers.0.mlp.shared_expert.up_proj", "model.layers.0.mlp.shared_expert.gate_proj"]
    quantizers_utils = pytest.importorskip("transformers.quantizers.quantizers_utils")
    should_convert_module = getattr(quantizers_utils, "should_convert_module", None)
    if should_convert_module is not None:
        for name in names:
            assert not should_convert_module(name, SKIP_QUANTIZATION_MODULES), name
        for name in converts:
            assert should_convert_module(name, SKIP_QUANTIZATION_MODULES), name
        return
    bnb = pytest.importorskip("transformers.integrations.bitsandbytes")
    from transformers import BitsAndBytesConfig
    model = _qwen2_moe()
    config = BitsAndBytesConfig(load_in_4bit = True, llm_int8_skip_modules = SKIP_QUANTIZATION_MODULES)
    model = bnb.replace_with_bnb_linear(
        model, modules_to_not_convert = SKIP_QUANTIZATION_MODULES, quantization_config = config,
    )
    kinds = {n: type(m).__name__ for n, m in model.named_modules()}
    assert kinds["model.layers.0.mlp.shared_expert_gate"] == "Linear", kinds
    assert kinds["model.layers.0.mlp.shared_expert.up_proj"] == "Linear4bit", kinds
