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
import torch


def _mla_model():
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
    torch.manual_seed(0)
    cfg = DeepseekV3Config(vocab_size = 64, hidden_size = 32, intermediate_size = 48, moe_intermediate_size = 16,
                           num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 2,
                           q_lora_rank = 16, kv_lora_rank = 8, qk_rope_head_dim = 4, qk_nope_head_dim = 8,
                           v_head_dim = 8, n_routed_experts = 4, num_experts_per_tok = 2, n_group = 1,
                           topk_group = 1, first_k_dense_replace = 1, max_position_embeddings = 64)
    return DeepseekV3ForCausalLM(cfg).float()


def _lora_leaves(model):
    return {n.split(".lora_A")[0].rsplit(".", 1)[-1] for n, _ in model.named_parameters() if ".lora_A." in n}


def test_default_targets_cover_mla_attention_and_mlp():
    from unsloth_zoo.cpu.loader import FastCPUModel, _peft_maps_expert_targets
    base = _mla_model()
    stacked = not any(".experts.0." in n for n, _ in base.named_modules())
    peft_remaps_mlp = stacked and _peft_maps_expert_targets(base)
    model = FastCPUModel.get_peft_model(base, r = 4, use_gradient_checkpointing = False)
    lora = _lora_leaves(model)
    for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
        assert name in lora, (name, sorted(lora))
    # PEFT's transformers 5 MoE conversion moves every gate/up/down_proj target onto the expert stacks.
    if not peft_remaps_mlp:
        for name in ("gate_proj", "up_proj", "down_proj"):
            assert name in lora, (name, sorted(lora))
    assert "gate" not in lora
    if stacked:
        assert any(".experts." in n for n, p in model.named_parameters() if p.requires_grad)
    ids = torch.tensor([[1, 5, 9, 13, 2, 7]])
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n and "q_b_proj" in n]
    assert grads and all(g is not None for g in grads)


def test_default_targets_honour_family_and_layer_scope():
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(_mla_model(), r = 4, use_gradient_checkpointing = False,
                                        finetune_mlp_modules = False)
    lora = _lora_leaves(model)
    assert {"q_a_proj", "kv_b_proj", "o_proj"} <= lora and not lora & {"gate_proj", "up_proj", "down_proj"}, lora
    model = FastCPUModel.get_peft_model(_mla_model(), r = 4, use_gradient_checkpointing = False,
                                        layers_to_transform = [1])
    layers = {n.split("layers.")[1].split(".")[0] for n, _ in model.named_parameters()
              if ".lora_A." in n and "self_attn" in n}
    assert layers == {"1"}, layers


def test_default_targets_with_blockers_and_layer_filters():
    from unsloth_zoo.cpu.loader import FastCPUModel
    for kwargs in (dict(lora_dropout = 0.05), dict(use_dora = True), dict(lora_dropout = 0.05, layers_to_transform = 1),
                   dict(layers_to_transform = 0)):
        model = FastCPUModel.get_peft_model(_mla_model(), r = 4, use_gradient_checkpointing = False, **kwargs)
        lora = _lora_leaves(model)
        assert {"q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"} <= lora, (kwargs, lora)
        assert "experts" not in lora and "base_layer" not in lora, (kwargs, lora)
        if "layers_to_transform" in kwargs:
            assert {n.split("layers.")[1].split(".")[0] for n, _ in model.named_parameters() if ".lora_A." in n} \
                == {str(kwargs["layers_to_transform"])}, kwargs


def test_default_targets_keep_dense_mlp_with_unsloths_peft_patch():
    from unsloth_zoo.cpu.loader import FastCPUModel
    conversion = pytest.importorskip("peft.utils.transformers_weight_conversion")  # PEFT 0.18.0 has none
    convert = getattr(conversion, "convert_peft_config_for_transformers", None)
    if not getattr(convert, "_unsloth_keeps_linear_targets", False):
        pytest.skip("needs unsloth's PEFT MoE patch")
    for kwargs in (dict(lora_dropout = 0.05), dict(use_dora = True), dict(layers_to_transform = 0)):
        model = FastCPUModel.get_peft_model(_mla_model(), r = 4, use_gradient_checkpointing = False, **kwargs)
        dense = {n.split(".lora_A")[0].rsplit(".", 1)[-1] for n, _ in model.named_parameters()
                 if ".lora_A." in n and "layers.0.mlp." in n}
        assert dense == {"gate_proj", "up_proj", "down_proj"}, (kwargs, dense)


def test_default_targets_reach_replicated_layers():
    from unsloth_zoo.cpu.loader import FastCPUModel
    for kwargs in (dict(), dict(layers_to_transform = [2])):
        model = FastCPUModel.get_peft_model(_mla_model(), r = 4, use_gradient_checkpointing = False,
                                            layer_replication = [(0, 2), (1, 2)], **kwargs)
        layers = {n.split("layers.")[1].split(".")[0] for n, _ in model.named_parameters()
                  if ".lora_A." in n and "q_b_proj" in n}
        assert layers == ({"0", "1", "2"} if not kwargs else {"2"}), (kwargs, layers)
