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

"""A packed GGUF linear (Unsloth's gguf_packed loading) keeps its frozen weight as uint8 `weight_packed` blocks.
A LoRA on one with a bias (Qwen2 / Qwen2.5 q, k, v) made the merged export fail its key check, as the bias was
dropped. The merge reads the dense base checkpoint, so it must come out as merge_and_unload's."""

import copy

import torch

from _merge_e2e_helpers import read_safetensors_dir, run_merge, set_offline_cpu_env


def _packed_peft(base_dir):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, tie_word_embeddings = False, attention_bias = True,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).float()
    model.save_pretrained(base_dir, safe_serialization = True)  # the dense base the merge reads
    model.config._name_or_path = base_dir
    peft_model = get_peft_model(
        model, LoraConfig(r = 4, lora_alpha = 8, lora_dropout = 0.0, target_modules = ["q_proj", "v_proj", "o_proj"])
    )
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in peft_model.named_parameters():
            if ".lora_" in n:
                p.copy_(torch.randn(p.shape, generator = g) * 0.1)
    reference = copy.deepcopy(peft_model).merge_and_unload().state_dict()
    # Swap each wrapped weight, and the untargeted lm_head's, for uint8 blocks, as a packed GGUF linear holds it.
    lm_head = peft_model.get_output_embeddings()
    for module in [getattr(m, "base_layer", None) for m in peft_model.modules()] + [lm_head]:
        if isinstance(module, torch.nn.Linear) and "weight" in module._parameters:
            rows = module._parameters.pop("weight").shape[0]
            module.weight_packed = torch.nn.Parameter(torch.zeros(rows, 18, dtype = torch.uint8), requires_grad = False)
    return peft_model, reference


def test_packed_lora_merge_keeps_biases(tmp_path):
    set_offline_cpu_env()
    base_dir, out_dir = str(tmp_path / "base"), str(tmp_path / "merged")
    peft_model, reference = _packed_peft(base_dir)
    run_merge(peft_model, base_dir, out_dir, save_dtype = torch.float32)
    saved = read_safetensors_dir(out_dir)
    assert saved.keys() == reference.keys()
    for key in saved:
        torch.testing.assert_close(saved[key], reference[key], rtol = 0, atol = 1e-5, msg = key)
    assert "model.layers.0.self_attn.q_proj.bias" in saved


def test_packed_lora_statistics_without_the_dense_base(tmp_path):
    # merge_into_original = False (the push-to-Hub preflight): the untargeted packed lm_head keeps its key.
    from unsloth_zoo.saving_utils import create_lora_statistics

    peft_model, reference = _packed_peft(str(tmp_path / "base"))
    _, state_dict = create_lora_statistics(peft_model, merge_into_original = False)
    assert {"lm_head.weight", "model.layers.0.self_attn.q_proj.bias"} <= state_dict.keys()
