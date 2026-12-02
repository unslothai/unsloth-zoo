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

"""fast_inference on Mixtral: vLLM keeps the experts under layer.block_sparse_moe (no layer.mlp), so the
training model must still get the router and the experts from there, aliasing vLLM's storage."""

import sys, os, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch


def _linear(weight, output_sizes = None):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(weight.clone(), requires_grad = False)
    module.bias = None
    if output_sizes is not None:
        module.output_sizes = list(output_sizes)
    return module


def _hf_experts(sd, m, n_experts):
    """HF experts as stacked [E, 2I, H] / [E, H, I] whether transformers fused them (5.x) or not (4.x w1 / w3 / w2)."""
    if f"{m}.experts.gate_up_proj" in sd:
        return sd[f"{m}.experts.gate_up_proj"], sd[f"{m}.experts.down_proj"]
    w13 = torch.stack([torch.cat([sd[f"{m}.experts.{e}.w1.weight"], sd[f"{m}.experts.{e}.w3.weight"]]) for e in range(n_experts)])
    w2 = torch.stack([sd[f"{m}.experts.{e}.w2.weight"] for e in range(n_experts)])
    return w13, w2


def _vllm_mixtral_from_hf(hf):
    """Mirrors vllm/model_executor/models/mixtral.py at TP = 1: MixtralDecoderLayer.block_sparse_moe holds
    gate + experts (a MoERunner on vLLM >= 0.24) and there is no layer.mlp."""
    sd = hf.state_dict()
    config = hf.config
    hf_moe = "mlp" if any(".mlp." in k for k in sd) else "block_sparse_moe"
    root = torch.nn.Module()
    model = torch.nn.Module()
    model.embed_tokens = _linear(sd["model.embed_tokens.weight"])
    layers = torch.nn.ModuleList()
    for kk in range(config.num_hidden_layers):
        p = f"model.layers.{kk}"
        layer = torch.nn.Module()
        attn = torch.nn.Module()
        q, k, v = (sd[f"{p}.self_attn.{x}_proj.weight"] for x in "qkv")
        attn.qkv_proj = _linear(torch.cat([q, k, v]), [q.shape[0], k.shape[0], v.shape[0]])
        attn.o_proj = _linear(sd[f"{p}.self_attn.o_proj.weight"])
        layer.self_attn = attn
        moe = torch.nn.Module()
        moe.gate = _linear(sd[f"{p}.{hf_moe}.gate.weight"])
        w13, w2 = _hf_experts(sd, f"{p}.{hf_moe}", config.num_local_experts)
        routed = torch.nn.Module()
        routed.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad = False)
        routed.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad = False)
        routed.quant_method = types.SimpleNamespace(unquantized_backend = types.SimpleNamespace(name = "TRITON"))
        moe.experts = torch.nn.Module()
        moe.experts.routed_experts = routed
        layer.block_sparse_moe = moe
        layer.input_layernorm = _linear(sd[f"{p}.input_layernorm.weight"])
        layer.post_attention_layernorm = _linear(sd[f"{p}.post_attention_layernorm.weight"])
        layers.append(layer)
    model.layers = layers
    model.norm = _linear(sd["model.norm.weight"])
    root.model = model
    root.lm_head = _linear(sd["lm_head.weight"])
    root.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    engine = types.SimpleNamespace(model_executor = types.SimpleNamespace(
        driver_worker = types.SimpleNamespace(model_runner = types.SimpleNamespace(model = root))))
    return types.SimpleNamespace(llm_engine = engine), root


def _tiny(monkeypatch):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
    config = transformers.MixtralConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 8, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 4, num_local_experts = 4,
        num_experts_per_tok = 2, max_position_embeddings = 64, tie_word_embeddings = False,
    )
    config.architectures = ["MixtralForCausalLM"]
    torch.manual_seed(0)
    hf = transformers.MixtralForCausalLM(config).float().eval()
    with torch.no_grad():
        for param in hf.parameters():
            param.normal_(0, 0.3)
    return hf, config


def test_mixtral_block_sparse_moe_is_extracted(monkeypatch):
    from unsloth_zoo import vllm_utils
    assert vllm_utils.__file__.startswith(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    hf, config = _tiny(monkeypatch)
    llm, root = _vllm_mixtral_from_hf(hf)
    state_dict, _ = vllm_utils._get_vllm_state_dict(llm, return_state_dict = True, config = config)
    moe = root.model.layers[1].block_sparse_moe
    hf_moe = "mlp" if any(".mlp." in k for k in hf.state_dict()) else "block_sparse_moe"
    p = f"model.layers.1.{hf_moe}"
    assert state_dict[f"{p}.gate.weight"].data_ptr() == moe.gate.weight.data_ptr()
    assert state_dict[f"{p}.experts.gate_up_proj"].data_ptr() == moe.experts.routed_experts.w13_weight.data_ptr()
    assert state_dict[f"{p}.experts.down_proj"].data_ptr() == moe.experts.routed_experts.w2_weight.data_ptr()


def test_mixtral_rebuilt_model_shares_experts_and_matches_reference(monkeypatch):
    from unsloth_zoo import vllm_utils
    hf, config = _tiny(monkeypatch)
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: "cpu", raising = False)
    llm, root = _vllm_mixtral_from_hf(hf)
    _, quant_state_dict = vllm_utils._get_vllm_state_dict(llm, config = config)
    rebuilt = vllm_utils.convert_vllm_to_huggingface(quant_state_dict, config, dtype = torch.float32)
    # Every expert and router tensor is vLLM's storage, not a copy or a 1-wide placeholder.
    storages = {t.untyped_storage().data_ptr() for t in root.parameters()}
    names = [n for n, _ in rebuilt.named_parameters() if ".experts." in n or ".gate." in n]
    assert names
    for name, param in rebuilt.named_parameters():
        assert param.untyped_storage().data_ptr() in storages, name
    ids = torch.randint(1, config.vocab_size, (1, 12), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = hf(input_ids = ids).logits
        got = rebuilt(input_ids = ids).logits
    torch.testing.assert_close(got, ref, rtol = 1e-5, atol = 1e-5)


def test_per_expert_w1_w2_w3_modules_alias_stacked_rows():
    # transformers < 5 Mixtral: experts is a ModuleList of MixtralBlockSparseTop2MLP (w1 gate, w3 up, w2 down)
    from unsloth_zoo import vllm_utils
    E, I, H = 3, 4, 5
    experts = torch.nn.ModuleList()
    for _ in range(E):
        expert = torch.nn.Module()
        expert.w1, expert.w2, expert.w3 = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
        experts.append(expert)
    w13, w2 = torch.randn(E, 2 * I, H), torch.randn(E, H, I)
    vllm_utils._set_per_expert_linears(experts, "gate_up_proj", w13, "layer 0")
    vllm_utils._set_per_expert_linears(experts, "down_proj", w2, "layer 0")
    for e, expert in enumerate(experts):
        assert expert.w1.weight.data_ptr() == w13[e, :I].data_ptr()
        assert expert.w3.weight.data_ptr() == w13[e, I:].data_ptr()
        assert expert.w2.weight.data_ptr() == w2[e].data_ptr()


def test_other_block_sparse_moe_models_are_left_alone(monkeypatch):
    # PhiMoE / MiniMax-M2 / GraniteMoE share vLLM's block_sparse_moe name but not Mixtral's HF names
    from unsloth_zoo import vllm_utils
    hf, config = _tiny(monkeypatch)
    llm, _ = _vllm_mixtral_from_hf(hf)
    config.model_type = "phimoe"
    state_dict, _ = vllm_utils._get_vllm_state_dict(llm, return_state_dict = True, config = config)
    assert not [k for k in state_dict if ".experts." in k or ".gate." in k]
