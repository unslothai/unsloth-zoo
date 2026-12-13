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


import pytest

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTENTION = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP = {"gate_proj", "up_proj", "down_proj"}


def _qwen3(layers = 2):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    config = Qwen3Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = layers,
                         num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
                         max_position_embeddings = 32, pad_token_id = 0)
    return Qwen3ForCausalLM(config)


def _lora_modules(peft_model):
    return {name.split(".lora_A")[0].removeprefix("base_model.model.")
            for name, _ in peft_model.named_parameters() if ".lora_A" in name}


def _trainable_leaves(peft_model):
    return {name.split(".lora_")[0].rsplit(".", 1)[-1]
            for name, p in peft_model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("targets", [None, ALL])
@pytest.mark.parametrize("flag, expected", [("finetune_mlp_modules", ATTENTION), ("finetune_attention_modules", MLP)])
def test_disabled_family_gets_no_adapter(targets, flag, expected):
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = targets, use_gradient_checkpointing = False,
                                             **{flag: False})
    assert _trainable_leaves(peft_model) == expected
    assert len(_lora_modules(peft_model)) == 2 * len(expected)


def test_family_scope_keeps_layers_to_transform():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, target_modules = ALL, layers_to_transform = [1],
                                             finetune_mlp_modules = False, use_gradient_checkpointing = False)
    assert _lora_modules(peft_model) == {f"model.layers.1.self_attn.{m}" for m in ATTENTION}


def test_fused_projections_follow_the_family_scope():
    from transformers import Phi3Config, Phi3ForCausalLM
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = Phi3Config(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                        num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 32,
                        pad_token_id = 0)
    peft_model = FastCPUModel.get_peft_model(Phi3ForCausalLM(config), r = 4, finetune_attention_modules = False,
                                             use_gradient_checkpointing = False)
    assert _trainable_leaves(peft_model) == {"gate_up_proj", "down_proj"}


def test_both_families_enabled_is_unchanged():
    from unsloth_zoo.cpu.loader import FastCPUModel
    peft_model = FastCPUModel.get_peft_model(_qwen3(), r = 4, use_gradient_checkpointing = False)
    assert _trainable_leaves(peft_model) == ATTENTION | MLP
    assert isinstance(peft_model.peft_config["default"].target_modules, set)  # leaf names, not resolved paths


def test_both_families_disabled_is_an_error():
    from unsloth_zoo.cpu.loader import FastCPUModel
    with pytest.raises(Exception):
        FastCPUModel.get_peft_model(_qwen3(), r = 4, finetune_attention_modules = False, finetune_mlp_modules = False,
                                    use_gradient_checkpointing = False)


@pytest.mark.parametrize("flag, expected", [("finetune_mlp_modules", {"attn.c_attn", "attn.c_proj"}),
                                            ("finetune_attention_modules", {"mlp.c_fc", "mlp.c_proj"})])
def test_conv1d_projections_follow_the_family_scope(flag, expected):
    from transformers import GPT2Config, GPT2LMHeadModel
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = GPT2Config(vocab_size = 64, n_embd = 32, n_layer = 2, n_head = 4, n_positions = 32)
    peft_model = FastCPUModel.get_peft_model(GPT2LMHeadModel(config), r = 4, target_modules = ["c_attn", "c_proj", "c_fc"],
                                             use_gradient_checkpointing = False, **{flag: False})
    assert {m.split(".", 3)[-1] for m in _lora_modules(peft_model)} == expected
