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

"""Eval-mode generate / for_inference on a PEFT model upcasts only frozen bf16-stored projections; modules_to_save stay bf16."""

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
    step()
    if switch == "eval_generate":
        lora.eval()
        lora.generate(input_ids = _IDS[:, :3], max_new_tokens = 4, do_sample = False, pad_token_id = 0)
    else:
        loader.FastCPUModel.for_inference(lora)
    assert {w.dtype for w in frozen} == {torch.float32}
    assert {w.dtype for w in saved} == {torch.bfloat16}
    if switch == "eval_generate":
        lora.train()
    else:
        loader.FastCPUModel.for_training(lora)
    step()  # bf16 weight vs fp32 would hit AdamW's Float / BFloat16 mismatch
    assert {w.dtype for w in saved} == {torch.bfloat16}


def test_disable_adapter_generate_keeps_trainable_bf16():
    """generate() inside model.disable_adapter() (scoring against the base model): the modules_to_save copies are
    inactive there, so requires_grad reads False and frozen-only upcasting moved them to float32 too; the next AdamW
    step then failed on bf16 optimizer state against float32 weights. The GPU route stores nothing upcast."""
    lora = _model()
    saved = _stored(lora, True)
    optimizer = torch.optim.AdamW([p for p in lora.parameters() if p.requires_grad], lr = 1e-3, foreach = False)

    def step():
        optimizer.zero_grad()
        lora(input_ids = _IDS, labels = _IDS).loss.backward()
        optimizer.step()

    lora.train()
    step()
    lora.eval()
    with lora.disable_adapter():
        lora.generate(input_ids = _IDS[:, :3], max_new_tokens = 4, do_sample = False, pad_token_id = 0)
    lora.train()
    dtypes = sorted({str(w.dtype) for w in saved})
    assert dtypes == ["torch.bfloat16"], f"{len(saved)} trained modules_to_save weights are {dtypes} after the eval"
    step()
