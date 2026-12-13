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

"""CPU frozen bf16 storage with a PEFT model: an eval-mode generate (GRPO / RLOO evaluation between optimizer steps,
for_inference) upcasts only the frozen stored projections to fp32. A trainable one (modules_to_save) keeps its bf16
dtype, so its AdamW moments still match and bf16 stochastic rounding keeps applying."""

import pytest
import torch


def _model():
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.ops import store_frozen_linears_in_bf16
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64)
    model = LlamaForCausalLM(config).bfloat16()
    assert store_frozen_linears_in_bf16(model) > 0
    model._unsloth_cpu_frozen_bf16 = "training"
    for param in model.parameters():
        param.requires_grad_(False)
    loader.FastCPUModel._attach(model)
    lora = loader.FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4, target_modules = ["q_proj", "v_proj"],
                                              modules_to_save = ["o_proj"], use_gradient_checkpointing = False)
    return lora


def _stored(model, trainable):
    from unsloth_zoo.cpu.ops import Bf16StoredLinear
    return [m.weight for m in model.modules() if isinstance(m, Bf16StoredLinear) and m.weight.requires_grad == trainable]


_IDS = torch.tensor([[1, 5, 9, 3, 7, 2]])


@pytest.mark.parametrize("switch", ["eval_generate", "for_inference"])
def test_eval_generate_keeps_trainable_stored_weights_bf16(switch):
    from unsloth_zoo.cpu import loader
    lora = _model()
    saved, frozen = _stored(lora, True), _stored(lora, False)
    assert saved and frozen and {w.dtype for w in saved + frozen} == {torch.bfloat16}
    optimizer = torch.optim.AdamW([p for p in lora.parameters() if p.requires_grad], lr = 1e-3, foreach = False)

    def step():
        optimizer.zero_grad()
        lora(input_ids = _IDS, labels = _IDS).loss.backward()
        optimizer.step()

    lora.train()
    step()  # bf16 AdamW moments for the saved projections
    if switch == "eval_generate":
        lora.eval()  # what transformers' evaluation loop does before TRL's eval rollout
        lora.generate(input_ids = _IDS[:, :3], max_new_tokens = 4, do_sample = False, pad_token_id = 0)
    else:
        loader.FastCPUModel.for_inference(lora)
    assert {w.dtype for w in frozen} == {torch.float32}  # frozen projections still decode through fp32
    assert {w.dtype for w in saved} == {torch.bfloat16}
    if switch == "eval_generate":
        lora.train()
    else:
        loader.FastCPUModel.for_training(lora)
    step()  # bf16 parameter, gradient and moments: no Float / BFloat16 mismatch
    assert {w.dtype for w in saved} == {torch.bfloat16}
