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

"""CPU get_peft_model with the default target_modules on an MLA model (DeepSeek-V3 layout: q_a_proj, q_b_proj,
kv_a_proj_with_mqa, kv_b_proj, o_proj; no q/k/v_proj): every attention and MLP Linear gets LoRA, as the GPU
FastModel.get_peft_model default regex does, instead of PEFT's "No `target_modules` passed" error."""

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


def test_default_targets_cover_mla_attention_and_mlp():
    # main: dense layers -> PEFT NoMatchingPeftModuleError; routed experts -> LoRA on the expert stacks only
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(_mla_model(), r = 4, use_gradient_checkpointing = False)
    lora = {n.split(".lora_A")[0].rsplit(".", 1)[-1] for n, _ in model.named_parameters() if ".lora_A." in n}
    for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "gate_proj", "up_proj",
                 "down_proj"):
        assert name in lora, (name, sorted(lora))
    assert "gate" not in lora  # the router stays frozen, as on GPU
    assert any(".experts." in n for n, p in model.named_parameters() if p.requires_grad)  # stacked experts still trained
    ids = torch.tensor([[1, 5, 9, 13, 2, 7]])
    loss = model(input_ids = ids, labels = ids).loss
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n and "q_b_proj" in n]
    assert grads and all(g is not None for g in grads)
