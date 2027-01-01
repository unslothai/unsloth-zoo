# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Phi-3 and GLM-4 keep q / k / v or gate / up in one linear; since vLLM 0.35 its model no longer says so."""

import types

import pytest
import torch


def _linear(weight, output_sizes = None):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight.clone(), requires_grad = False)
    module.bias = None
    if output_sizes is not None:
        module.output_sizes = list(output_sizes)
    return module


def _vllm_from_hf(hf, split):
    """split: vLLM's fused layers carry the sizes of their parts (a native class or a fuser), else one plain linear."""
    sd = hf.state_dict()
    used = {"lm_head.weight", "model.norm.weight", "model.embed_tokens.weight"}
    root = torch.nn.Module()
    root.model = model = torch.nn.Module()
    model.embed_tokens = _linear(sd["model.embed_tokens.weight"])
    model.norm = _linear(sd["model.norm.weight"])
    root.lm_head = _linear(sd["lm_head.weight"])
    model.layers = torch.nn.ModuleList()
    for kk in range(hf.config.num_hidden_layers):
        layer = torch.nn.Module()
        layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
        prefix = f"model.layers.{kk}."
        own = {name[len(prefix) :]: value for name, value in sd.items() if name.startswith(prefix)}
        used |= {prefix + name for name in own}
        if "self_attn.qkv_proj.weight" in own:
            qkv, sizes = own.pop("self_attn.qkv_proj.weight"), [16, 8, 8]
        else:
            parts = [own.pop(f"self_attn.{x}_proj.weight") for x in "qkv"]
            qkv, sizes = torch.cat(parts), [part.shape[0] for part in parts]
            split = True
        layer.self_attn.qkv_proj = _linear(qkv, sizes if split else None)
        layer.mlp.gate_up_proj = _linear(own.pop("mlp.gate_up_proj.weight"), [24, 24] if split else None)
        for name, value in own.items():
            parent = layer.get_submodule(name.rsplit(".", 2)[0]) if name.count(".") > 1 else layer
            setattr(parent, name.split(".")[-2], _linear(value))
        model.layers.append(layer)
    assert used == set(sd)
    root.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]} \
        if split else {}
    engine = types.SimpleNamespace(model_executor = types.SimpleNamespace(
        driver_worker = types.SimpleNamespace(model_runner = types.SimpleNamespace(model = root))))
    return types.SimpleNamespace(llm_engine = engine), root


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("kind", ["Phi3", "Glm", "Glm4"])
def test_fused_projections_reach_training_whole(monkeypatch, kind, split):
    transformers = pytest.importorskip("transformers")
    from unsloth_zoo import vllm_utils
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    config = getattr(transformers, kind + "Config")(
        vocab_size = 64, hidden_size = 16, intermediate_size = 24, num_hidden_layers = 2, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 4, max_position_embeddings = 64, tie_word_embeddings = False,
        attention_bias = False, pad_token_id = 0, bos_token_id = 1, eos_token_id = 2,
    )
    config.architectures = [kind + "ForCausalLM"]
    torch.manual_seed(0)
    hf = getattr(transformers, kind + "ForCausalLM")(config).float().eval()
    llm, root = _vllm_from_hf(hf, split)
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.float32)
    storages = {t.untyped_storage().data_ptr() for t in root.parameters()}
    expected = dict(hf.named_parameters())
    for name, param in rebuilt.named_parameters():
        assert torch.equal(param, expected[name]), name
        assert param.untyped_storage().data_ptr() in storages, name
    ids = torch.randint(3, config.vocab_size, (1, 12), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(input_ids = ids).logits, hf(input_ids = ids).logits, rtol = 1e-5, atol = 1e-5)
