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

"""Per-row (per-channel) FP8 layers that are not merged keep all their rows in _get_vllm_state_dict.

vLLM stores a per-channel FP8 weight transposed, [in_features, out_features], with a [out_features, 1] scale.
An o_proj whose out_features (hidden_size) exceed its in_features (heads * head_dim), as in Gemma 3 1B / 4B / 27B,
must come back as [out_features, in_features] with its full bias.
"""
import os
import sys
import types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

pytestmark = pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason = "no float8 dtype")


def _plain(weight, bias = None, output_sizes = None):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight.clone(), requires_grad = False)
    module.bias = None if bias is None else torch.nn.Parameter(bias.clone(), requires_grad = False)
    if output_sizes is not None:
        module.output_sizes = list(output_sizes)
    return module


def _fp8_per_row(weight, bias = None, output_sizes = None):
    """vLLM after process_fp8_weight_channel_strategy: weight [K, N] float8 (a transposed view), scale [N, 1]."""
    scale = weight.abs().amax(dim = 1, keepdim = True).clamp(min = 1e-6) / 448.0
    q = (weight / scale).to(torch.float8_e4m3fn)
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(q.t(), requires_grad = False)
    module.weight_scale = torch.nn.Parameter(scale.float(), requires_grad = False)
    module.logical_widths = list(output_sizes) if output_sizes is not None else [weight.shape[0]]
    module.bias = None if bias is None else torch.nn.Parameter(bias.clone(), requires_grad = False)
    if output_sizes is not None:
        module.output_sizes = list(output_sizes)
    return module, q, scale


def _tiny(monkeypatch, head_dim):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = head_dim, max_position_embeddings = 64,
        tie_word_embeddings = False, attention_bias = True,
    )
    config.architectures = ["LlamaForCausalLM"]
    torch.manual_seed(0)
    hf = transformers.LlamaForCausalLM(config).float().eval()
    with torch.no_grad():
        for param in hf.parameters():
            param.normal_(0, 0.3)
    return hf, config


def _vllm_llama_fp8(hf):
    sd = hf.state_dict()
    config = hf.config
    root, model = torch.nn.Module(), torch.nn.Module()
    model.embed_tokens = _plain(sd["model.embed_tokens.weight"])
    layers, expected = torch.nn.ModuleList(), {}
    for kk in range(config.num_hidden_layers):
        p = f"model.layers.{kk}"
        layer, attn, mlp = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
        q, k, v = (sd[f"{p}.self_attn.{x}_proj.weight"] for x in "qkv")
        qb, kb, vb = (sd[f"{p}.self_attn.{x}_proj.bias"] for x in "qkv")
        sizes = [q.shape[0], k.shape[0], v.shape[0]]
        attn.qkv_proj, qkv8, qkv_scale = _fp8_per_row(torch.cat([q, k, v]), torch.cat([qb, kb, vb]), sizes)
        rows = [0, sizes[0], sizes[0] + sizes[1], sum(sizes)]
        for i, x in enumerate("qkv"):
            expected[f"{p}.self_attn.{x}_proj"] = (qkv8[rows[i]:rows[i + 1]], qkv_scale[rows[i]:rows[i + 1]],
                                                   torch.cat([qb, kb, vb])[rows[i]:rows[i + 1]])
        attn.o_proj, o8, o_scale = _fp8_per_row(sd[f"{p}.self_attn.o_proj.weight"], sd[f"{p}.self_attn.o_proj.bias"])
        expected[f"{p}.self_attn.o_proj"] = (o8, o_scale, sd[f"{p}.self_attn.o_proj.bias"])
        layer.self_attn = attn
        g, u = sd[f"{p}.mlp.gate_proj.weight"], sd[f"{p}.mlp.up_proj.weight"]
        mlp.gate_up_proj, gu8, gu_scale = _fp8_per_row(torch.cat([g, u]), None, [g.shape[0], u.shape[0]])
        expected[f"{p}.mlp.gate_proj"] = (gu8[:g.shape[0]], gu_scale[:g.shape[0]], None)
        expected[f"{p}.mlp.up_proj"] = (gu8[g.shape[0]:], gu_scale[g.shape[0]:], None)
        mlp.down_proj, d8, d_scale = _fp8_per_row(sd[f"{p}.mlp.down_proj.weight"])
        expected[f"{p}.mlp.down_proj"] = (d8, d_scale, None)
        layer.mlp = mlp
        layer.input_layernorm = _plain(sd[f"{p}.input_layernorm.weight"])
        layer.post_attention_layernorm = _plain(sd[f"{p}.post_attention_layernorm.weight"])
        layers.append(layer)
    model.layers = layers
    model.norm = _plain(sd["model.norm.weight"])
    root.model = model
    root.lm_head = _plain(sd["lm_head.weight"])
    root.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}
    engine = types.SimpleNamespace(model_executor = types.SimpleNamespace(
        driver_worker = types.SimpleNamespace(model_runner = types.SimpleNamespace(model = root))))
    return types.SimpleNamespace(llm_engine = engine), expected


def _check(monkeypatch, head_dim):
    from unsloth_zoo import vllm_utils
    assert vllm_utils.__file__.startswith(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    hf, config = _tiny(monkeypatch, head_dim)
    llm, expected = _vllm_llama_fp8(hf)
    state_dict, _ = vllm_utils._get_vllm_state_dict(llm, return_state_dict = True, config = config)
    for prefix, (weight, scale, bias) in expected.items():
        got = state_dict[prefix + ".weight"]
        assert got.dtype == torch.float8_e4m3fn, prefix
        assert tuple(got.shape) == tuple(weight.shape), (prefix, tuple(got.shape), tuple(weight.shape))
        assert torch.equal(got.view(torch.uint8), weight.view(torch.uint8)), prefix
        assert torch.equal(state_dict[prefix + ".weight_scale"], scale), prefix
        if bias is None:
            assert prefix + ".bias" not in state_dict, prefix
        else:
            assert torch.equal(state_dict[prefix + ".bias"], bias), prefix


def test_fp8_per_row_o_proj_wider_than_attention_keeps_all_rows(monkeypatch):
    # heads * head_dim = 16 < hidden_size = 32: o_proj is [32, 16], stored by vLLM as [16, 32].
    _check(monkeypatch, head_dim = 4)


def test_fp8_per_row_square_and_narrow_projections_unchanged(monkeypatch):
    # heads * head_dim = 32 = hidden_size (square o_proj) and 64 > hidden_size (o_proj [32, 64]).
    _check(monkeypatch, head_dim = 8)
    _check(monkeypatch, head_dim = 16)


def _convert(monkeypatch, strategy):
    from unsloth_zoo import vllm_utils
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: torch.device("cpu"))
    hf, config = _tiny(monkeypatch, head_dim = 4)
    llm, _ = _vllm_llama_fp8(hf)
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, return_state_dict = True, config = config)
    config.quantization_config = {
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"weights": {"strategy": strategy, "num_bits": 8, "type": "float"}}},
    }
    return vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.float32)


def test_compressed_tensors_per_channel_fp8_builds_row_layers(monkeypatch):
    # A per-channel checkpoint's [N, 1] scale is per row, not a 128 x 128 block grid.
    pytest.importorskip("transformers.integrations.fbgemm_fp8")
    model = _convert(monkeypatch, "channel")
    for name in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
        layer = model.get_submodule(f"model.layers.0.{name}")
        assert type(layer).__name__ == "FbgemmFp8Linear", (name, type(layer).__name__)
        assert tuple(layer.weight_scale.shape) == (layer.weight.shape[0], 1), name


def test_compressed_tensors_other_strategy_keeps_block_layers(monkeypatch):
    pytest.importorskip("transformers.integrations.finegrained_fp8")
    model = _convert(monkeypatch, "tensor")
    assert type(model.get_submodule("model.layers.0.self_attn.o_proj")).__name__ == "FP8Linear"
