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

import inspect

import pytest
import torch

peft = pytest.importorskip("peft")
if "ensure_weight_tying" not in inspect.signature(peft.LoraConfig).parameters:
    pytest.skip(reason = "this PEFT has no LoraConfig.ensure_weight_tying, so the CPU route leaves both tables as given",
                allow_module_level = True)


def _model(tied):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64,
                                        num_hidden_layers = 1, num_attention_heads = 4, num_key_value_heads = 4,
                                        tie_word_embeddings = tied))


def _train(model, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    model = FastCPUModel.get_peft_model(model, r = 4, use_gradient_checkpointing = False, **kwargs)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 1.0)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]])
    for _ in range(2):
        model(input_ids = ids, labels = ids).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    inputs, outputs = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    return model, (inputs - outputs).abs().max().item()


@pytest.mark.parametrize("kwargs", [
    {"target_modules": ["q_proj", "v_proj"], "modules_to_save": ["embed_tokens", "lm_head"]},
    {"target_modules": ["q_proj", "v_proj"], "modules_to_save": ["model.embed_tokens", "lm_head"]},
    {"target_modules": ["q_proj", "v_proj", "embed_tokens", "lm_head"]},
    {"target_modules": ["q_proj", "v_proj", "lm_head"], "modules_to_save": ["embed_tokens"]},
])
def test_tied_pair_trains_one_table(kwargs):
    model, gap = _train(_model(True), **kwargs)
    assert gap == 0, f"tied input and output tables drifted apart by {gap}"
    full = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    assert len(full) == 1 and "embed_tokens" in full[0], full


def test_explicit_opt_out_and_untied_models_keep_two_tables():
    model, gap = _train(_model(True), target_modules = ["q_proj"], modules_to_save = ["embed_tokens", "lm_head"],
                        ensure_weight_tying = False)
    assert gap > 0 and len(model.peft_config["default"].modules_to_save) == 2
    model, gap = _train(_model(False), target_modules = ["q_proj"], modules_to_save = ["embed_tokens", "lm_head"])
    assert gap > 0 and sorted(model.peft_config["default"].modules_to_save) == ["embed_tokens", "lm_head"]


@pytest.mark.parametrize("side", ["embed_tokens", "lm_head"])
def test_merged_copy_preserves_independently_trained_table(tmp_path, side):
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu.loader import _save_merged

    model, gap = _train(_model(True), target_modules = ["q_proj"], modules_to_save = [side])
    assert gap > 0 and model.config.tie_word_embeddings
    _save_merged(model, str(tmp_path), "merged_float32")
    dense = AutoModelForCausalLM.from_pretrained(str(tmp_path), local_files_only = True)
    assert model.config.tie_word_embeddings and not dense.config.tie_word_embeddings
    assert torch.equal(dense.get_input_embeddings().weight, model.get_input_embeddings().weight)
    assert torch.equal(dense.get_output_embeddings().weight, model.get_output_embeddings().weight)
