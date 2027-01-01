# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

transformers = pytest.importorskip("transformers")


def _stack_experts(sd):
    """vLLM hands the experts over stacked; transformers 4 state dicts hold one Linear per expert."""
    blocks = {k.split(".experts.")[0] for k in sd if ".experts.0." in k}
    for p in blocks:
        n = sum(k.startswith(f"{p}.experts.") and k.endswith(".down_proj.weight") for k in sd)
        gate, up, down = (
            [sd.pop(f"{p}.experts.{e}.{x}_proj.weight") for e in range(n)] for x in ("gate", "up", "down")
        )
        sd[f"{p}.experts.gate_up_proj"] = torch.stack([torch.cat(pair) for pair in zip(gate, up)])
        sd[f"{p}.experts.down_proj"] = torch.stack(down)
    return sd


def _tiny_qwen3_next():
    if getattr(transformers, "Qwen3NextConfig", None) is None:
        pytest.skip("transformers has no Qwen3Next")
    config = transformers.Qwen3NextConfig(
        vocab_size = 64, hidden_size = 64, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 32,
        num_hidden_layers = 2, intermediate_size = 64, moe_intermediate_size = 16, shared_expert_intermediate_size = 32,
        num_experts = 4, num_experts_per_tok = 2, linear_key_head_dim = 16, linear_value_head_dim = 16,
        linear_num_key_heads = 2, linear_num_value_heads = 4, layer_types = ["linear_attention", "full_attention"],
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    hf = transformers.Qwen3NextForCausalLM(config).to(torch.bfloat16)
    quant_state_dict = _stack_experts({k: v.detach().clone() for k, v in hf.state_dict().items() if "rotary_emb" not in k})
    # vLLM's GDN holds A_log in float32, the rest in the model dtype.
    key = "model.layers.0.linear_attn.A_log"
    quant_state_dict[key] = quant_state_dict[key].float()
    return config, quant_state_dict


def test_rebuilt_model_has_no_inference_tensors_and_keeps_sharing(monkeypatch):
    from unsloth_zoo import vllm_utils

    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu")
    config, quant_state_dict = _tiny_qwen3_next()
    model = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.bfloat16)

    a_log = model.model.layers[0].linear_attn.A_log
    assert a_log.dtype == torch.bfloat16
    x = torch.randn(a_log.shape, dtype = torch.bfloat16, requires_grad = True)
    (a_log * x).sum().backward()
    assert torch.equal(x.grad, a_log.detach())

    assert [n for n, p in model.named_parameters() if p.is_inference()] == []
    assert [n for n, b in model.named_buffers() if b.is_inference()] == []
    for name in ("model.layers.0.linear_attn.dt_bias", "model.layers.0.linear_attn.out_proj.weight", "model.embed_tokens.weight"):
        assert model.get_parameter(name).data_ptr() == quant_state_dict[name].data_ptr(), name


def test_a_tensor_the_extraction_built_is_cloned_too(monkeypatch):
    # get_vllm_state_dict runs under inference_mode, so it can build inference tensors.
    from unsloth_zoo import vllm_utils

    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu")
    config, quant_state_dict = _tiny_qwen3_next()
    key = "model.layers.0.linear_attn.in_proj_qkvz.weight"
    with torch.inference_mode():
        half = quant_state_dict[key].shape[0] // 2
        quant_state_dict[key] = torch.cat([quant_state_dict[key][:half], quant_state_dict[key][half:]])
    model = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.bfloat16)

    assert [n for n, p in model.named_parameters() if p.is_inference()] == []
    weight = model.get_parameter(key)
    x = torch.randn(3, weight.shape[1], dtype = torch.bfloat16, requires_grad = True)
    torch.nn.functional.linear(x, weight).sum().backward()


def test_clone_keeps_ties_and_parameter_attributes():
    from unsloth_zoo.vllm_utils import _normal_tensors_after_rebuild

    with torch.inference_mode():
        a, b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
        b.weight = a.weight
        a.weight.input_scale_ub = 7
    model = torch.nn.Sequential(a, b)
    _normal_tensors_after_rebuild(model, {})
    assert not a.weight.is_inference() and a.weight is b.weight
    assert a.weight.input_scale_ub == 7
