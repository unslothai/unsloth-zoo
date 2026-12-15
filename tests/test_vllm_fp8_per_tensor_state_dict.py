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

"""fast_inference over per-tensor FP8 (quant_method fp8 without weight_block_size, compressed-tensors
strategy tensor), fbgemm_fp8, and compressed-tensors block FP8 with a non 128 x 128 block_structure."""
import os
import sys
import types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

pytestmark = pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason = "no float8 dtype")


def _plain(weight):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight.clone(), requires_grad = False)
    module.bias = None
    return module


def _fp8_per_tensor(weight, bias, output_sizes):
    """vLLM after process_fp8_weight_tensor_strategy: weight [K, N] (a transposed view), one 0-D max scale."""
    scale = (weight.abs().amax() / 448.0).float()
    q = (weight / scale).to(torch.float8_e4m3fn)
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(q.t(), requires_grad = False)
    module.weight_scale = torch.nn.Parameter(scale.reshape(()), requires_grad = False)
    module.weight_block_size = None
    return module, q, scale


def _fp8_per_row(weight, bias, output_sizes):
    """fbgemm_fp8 after process_weights_after_loading: weight [K, N] (a transposed view), scale [N, 1]."""
    scale = weight.abs().amax(dim = 1, keepdim = True).clamp(min = 1e-6) / 448.0
    q = (weight / scale).to(torch.float8_e4m3fn)
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(q.t(), requires_grad = False)
    module.weight_scale = torch.nn.Parameter(scale.float(), requires_grad = False)
    return module, q, scale


class CompressedTensorsLinearMethod:
    pass


def _fp8_block(weight, bias, output_sizes, block = (64, 128)):
    """compressed-tensors block FP8: weight [N, K], scale grid [ceil(N / b0), ceil(K / b1)] untransposed."""
    n, k = weight.shape
    b0, b1 = block
    pad = torch.zeros(-(-n // b0) * b0, -(-k // b1) * b1)
    pad[:n, :k] = weight
    blocks = pad.view(pad.shape[0] // b0, b0, pad.shape[1] // b1, b1)
    scale = blocks.abs().amax(dim = (1, 3)).clamp(min = 1e-6) / 448.0
    q = (blocks / scale[:, None, :, None]).view_as(pad)[:n, :k].to(torch.float8_e4m3fn)
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(q, requires_grad = False)
    module.weight_scale = torch.nn.Parameter(scale, requires_grad = False)
    module.weight_block_size = list(block)
    module.quant_method = CompressedTensorsLinearMethod()
    return module, q, scale


def _tiny(monkeypatch, hidden = 32, heads = 4, kv_heads = 2, head_dim = 8, intermediate = 64):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
    config = transformers.LlamaConfig(
        vocab_size = 64, hidden_size = hidden, intermediate_size = intermediate, num_hidden_layers = 2,
        num_attention_heads = heads, num_key_value_heads = kv_heads, head_dim = head_dim,
        max_position_embeddings = 64, tie_word_embeddings = False, attention_bias = True,
    )
    config.architectures = ["LlamaForCausalLM"]
    torch.manual_seed(0)
    hf = transformers.LlamaForCausalLM(config).float().eval()
    with torch.no_grad():
        for param in hf.parameters():
            param.normal_(0, 0.3)
    return hf, config


def _vllm_llama_fp8(hf, make):
    """A vLLM-shaped Llama whose fused qkv / gate_up and o / down projections are built by `make`."""
    sd = hf.state_dict()
    config = hf.config
    root, model = torch.nn.Module(), torch.nn.Module()
    model.embed_tokens = _plain(sd["model.embed_tokens.weight"])
    layers = torch.nn.ModuleList()
    for kk in range(config.num_hidden_layers):
        p = f"model.layers.{kk}"
        layer, attn, mlp = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
        q, k, v = (sd[f"{p}.self_attn.{x}_proj.weight"] for x in "qkv")
        qb, kb, vb = (sd[f"{p}.self_attn.{x}_proj.bias"] for x in "qkv")
        fused = [
            ("self_attn", "qkv_proj", torch.cat([q, k, v]), torch.cat([qb, kb, vb]), [q.shape[0], k.shape[0], v.shape[0]]),
            ("self_attn", "o_proj", sd[f"{p}.self_attn.o_proj.weight"], sd[f"{p}.self_attn.o_proj.bias"], None),
            ("mlp", "gate_up_proj", torch.cat([sd[f"{p}.mlp.gate_proj.weight"], sd[f"{p}.mlp.up_proj.weight"]]), None,
             [sd[f"{p}.mlp.gate_proj.weight"].shape[0], sd[f"{p}.mlp.up_proj.weight"].shape[0]]),
            ("mlp", "down_proj", sd[f"{p}.mlp.down_proj.weight"], None, None),
        ]
        for parent, name, weight, bias, sizes in fused:
            module = make(weight, bias, sizes)[0]
            module.logical_widths = list(sizes) if sizes is not None else [weight.shape[0]]
            module.bias = None if bias is None else torch.nn.Parameter(bias.clone(), requires_grad = False)
            if sizes is not None:
                module.output_sizes = list(sizes)
            setattr(attn if parent == "self_attn" else mlp, name, module)
        layer.self_attn, layer.mlp = attn, mlp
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
    return types.SimpleNamespace(llm_engine = engine)


_PROJ = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def _convert(monkeypatch, make, quantization_config, **tiny):
    from unsloth_zoo import vllm_utils
    assert vllm_utils.__file__.startswith(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: torch.device("cpu"))
    hf, config = _tiny(monkeypatch, **tiny)
    llm = _vllm_llama_fp8(hf, make)
    state_dict, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, return_state_dict = True, config = config)
    config.quantization_config = quantization_config
    model = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.float32)
    return hf, state_dict, model


def _check_row_layers(hf, state_dict, model, rtol):
    """Every projection is a row FP8 layer whose dequantized weight and output match the fp32 reference."""
    x = torch.randn(3, hf.config.hidden_size, generator = torch.Generator().manual_seed(1))
    for kk in range(hf.config.num_hidden_layers):
        for name in _PROJ:
            prefix = f"model.layers.{kk}.{name}"
            ref = hf.get_submodule(prefix)
            assert tuple(state_dict[prefix + ".weight"].shape) == tuple(ref.weight.shape), prefix
            layer = model.get_submodule(prefix)
            assert type(layer).__name__ == "FbgemmFp8Linear", (prefix, type(layer).__name__)
            assert tuple(layer.weight.shape) == tuple(ref.weight.shape), prefix
            assert tuple(layer.weight_scale.shape) == (ref.weight.shape[0], 1), prefix
            W = layer.weight.float() * layer.weight_scale.float()
            assert torch.allclose(W, ref.weight, rtol = rtol, atol = rtol * float(ref.weight.abs().max())), prefix
            xin = x if ref.weight.shape[1] == x.shape[1] else torch.randn(3, ref.weight.shape[1])
            got = torch.nn.functional.linear(xin, W, layer.bias)
            want = ref(xin)
            err = (got - want).norm() / want.norm()
            assert err < rtol, (prefix, float(err))


def test_fp8_per_tensor_without_weight_block_size_rebuilds_row_layers(monkeypatch):
    pytest.importorskip("transformers.integrations.fbgemm_fp8")
    hf, sd, model = _convert(monkeypatch, _fp8_per_tensor, {"quant_method": "fp8", "activation_scheme": "dynamic"})
    _check_row_layers(hf, sd, model, rtol = 0.1)


def test_fp8_per_tensor_null_weight_block_size_rebuilds_row_layers(monkeypatch):
    pytest.importorskip("transformers.integrations.fbgemm_fp8")
    hf, sd, model = _convert(monkeypatch, _fp8_per_tensor, {
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": None,
    })
    _check_row_layers(hf, sd, model, rtol = 0.1)


def test_compressed_tensors_per_tensor_fp8_rebuilds_row_layers(monkeypatch):
    pytest.importorskip("transformers.integrations.fbgemm_fp8")
    hf, sd, model = _convert(monkeypatch, _fp8_per_tensor, {
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"weights": {"strategy": "tensor", "num_bits": 8, "type": "float"}}},
    })
    _check_row_layers(hf, sd, model, rtol = 0.1)


def test_fbgemm_fp8_rebuilds_row_layers(monkeypatch):
    pytest.importorskip("transformers.integrations.fbgemm_fp8")
    hf, sd, model = _convert(monkeypatch, _fp8_per_row, {"quant_method": "fbgemm_fp8", "activation_scale_ub": 1200.0})
    _check_row_layers(hf, sd, model, rtol = 0.1)


def test_compressed_tensors_block_structure_sets_block_size(monkeypatch):
    pytest.importorskip("transformers.integrations.finegrained_fp8")
    hf, sd, model = _convert(
        monkeypatch, _fp8_block,
        {
            "quant_method": "compressed-tensors",
            "config_groups": {"group_0": {"weights": {
                "strategy": "block", "block_structure": [64, 128], "num_bits": 8, "type": "float",
            }}},
        },
        hidden = 256, heads = 4, kv_heads = 2, head_dim = 64, intermediate = 512,
    )
    for name in _PROJ:
        prefix = f"model.layers.0.{name}"
        layer = model.get_submodule(prefix)
        ref = hf.get_submodule(prefix).weight
        assert type(layer).__name__ == "FP8Linear", (prefix, type(layer).__name__)
        assert list(layer.block_size) == [64, 128], (prefix, layer.block_size)
        scale = layer.weight_scale_inv if hasattr(layer, "weight_scale_inv") else layer.weight_scale
        W = (layer.weight.float().view(-1, 64, ref.shape[1] // 128, 128) * scale.float()[:, None, :, None]).view_as(ref)
        assert torch.allclose(W, ref, rtol = 0.1, atol = 0.1 * float(ref.abs().max())), prefix
