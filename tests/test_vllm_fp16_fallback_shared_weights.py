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

"""fast_inference on a GPU without bf16 (T4, V100) for a FORCE_FLOAT32 family (glm4_moe here): the loader asks
for bf16, load_vllm runs fp16, and the rebuilt training model must keep vLLM's fp16 tensors (experts included)
instead of a bf16 copy that the forced float32 pass casts back to fp16 as a second, unshared copy."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

pytest.importorskip("bitsandbytes")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")


def _tiny_glm4_moe():
    if getattr(transformers, "Glm4MoeConfig", None) is None:
        pytest.skip(reason = "transformers has no Glm4Moe (added in 4.54)")
    config = transformers.Glm4MoeConfig(
        vocab_size = 64, hidden_size = 32, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        num_hidden_layers = 2, intermediate_size = 48, moe_intermediate_size = 8, n_routed_experts = 4,
        n_shared_experts = 1, num_experts_per_tok = 2, n_group = 1, topk_group = 1, first_k_dense_replace = 1,
        use_qk_norm = True, tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    hf = transformers.Glm4MoeForCausalLM(config).to(torch.float16)
    # What get_vllm_state_dict hands over: vLLM's own fp16 tensors.
    quant_state_dict = {k: v.detach().clone() for k, v in hf.state_dict().items() if "rotary_emb" not in k}
    return config, quant_state_dict


def test_bf16_request_over_vllm_fp16_keeps_every_weight_shared(monkeypatch):
    from unsloth_zoo import vllm_utils
    from unsloth_zoo.patching_utils import patch_model_and_tokenizer

    monkeypatch.setattr(vllm_utils, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu")
    config, quant_state_dict = _tiny_glm4_moe()
    # FastModel: FORCE_FLOAT32 turned the fp16 request into a bf16 load (load_vllm then fell back to fp16).
    model = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.bfloat16)
    model, _ = patch_model_and_tokenizer(
        model, None, downcast_rope = False, fix_embeddings = False,
        do_forced_float32 = True, correct_dtype = torch.float16,
    )
    experts = model.model.layers[1].mlp.experts
    stacked = hasattr(experts, "gate_up_proj")
    if stacked:
        for name in ("gate_up_proj", "down_proj"):
            shared = quant_state_dict[f"model.layers.1.mlp.experts.{name}"]
            assert getattr(experts, name).data_ptr() == shared.data_ptr(), name
    # transformers 4.x keeps per-expert Linears; vLLM never hands those keys over, so they are not checked.
    copied = [
        name for name, param in model.named_parameters()
        if name in quant_state_dict and param.data_ptr() != quant_state_dict[name].data_ptr()
        and (stacked or ".mlp.experts." not in name)
    ]
    assert copied == []
    assert model._unsloth_vllm_dtype == torch.float16
