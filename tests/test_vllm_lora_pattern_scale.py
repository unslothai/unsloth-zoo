# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import sys
import types

import pytest
import torch

import unsloth_zoo.vllm_utils as vu
from unsloth_zoo.vllm_lora_worker_manager import _tensors_vllm_may_scale

PREFIX = "base_model.model.model.layers.0."
MODULES = {"q_proj": "self_attn.q_proj", "v_proj": "self_attn.v_proj", "down_proj": "mlp.down_proj"}


def _peft_model(**lora_kwargs):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2,
    )
    torch.manual_seed(0)
    model = get_peft_model(
        LlamaForCausalLM(config), LoraConfig(target_modules = list(MODULES), init_lora_weights = False, **lora_kwargs),
    )
    return model


def _install_vllm(monkeypatch, per_module_scaling):
    class LoRARequest:
        def __init__(self, name, lora_int_id, lora_path = None, lora_tensors = None, lora_config = None):
            self.lora_path, self.lora_tensors, self.lora_config = lora_path, lora_tensors, lora_config

    class PEFTHelper: pass
    if per_module_scaling: PEFTHelper.get_rank_and_scaling = lambda self, name: None
    for mod, attrs in (
        ("vllm", {}), ("vllm.lora", {}),
        ("vllm.lora.request", {"LoRARequest": LoRARequest}),
        ("vllm.lora.peft_helper", {"PEFTHelper": PEFTHelper}),
    ):
        monkeypatch.setitem(sys.modules, mod, types.SimpleNamespace(__name__ = mod, **attrs))
    monkeypatch.setattr(vu, "LORA_REQUEST_ID", 1, raising = False)
    monkeypatch.setattr(vu, "_check_lora_is_servable", lambda *args: None)
    vu._LIVE_LORA_CONFIGS.clear()


def _served_deltas(request):
    # vLLM <= 0.31 reads only r / lora_alpha / use_rslora and scales every lora_B by that one number.
    config = request.lora_config
    s = config["lora_alpha"] / (config["r"] ** 0.5 if config.get("use_rslora") else config["r"])
    t = _tensors_vllm_may_scale(request.lora_tensors, torch.float32, config.get(vu._LORA_B_FACTORS))
    return {
        name: s * t[f"{PREFIX}{path}.lora_B.weight"].float() @ t[f"{PREFIX}{path}.lora_A.weight"].float()
        for name, path in MODULES.items()
    }


def _trained_deltas(model):
    layer = model.base_model.model.model.layers[0]
    out = {}
    for name, path in MODULES.items():
        module = layer.get_submodule(path)
        out[name] = module.scaling["default"] * module.lora_B["default"].weight.float() @ module.lora_A["default"].weight.float()
    return out


CONFIGS = {
    "alpha_pattern": dict(r = 16, lora_alpha = 32, alpha_pattern = {"q_proj": 16}),
    "rank_pattern": dict(r = 16, lora_alpha = 16, rank_pattern = {"down_proj": 8}),
}
OVERLAP = dict(r = 16, lora_alpha = 32, alpha_pattern = {"self_attn.q_proj": 8, "q_proj": 16})


@pytest.mark.parametrize("load_tensors", [True, False], ids = ["tensors", "path"])
@pytest.mark.parametrize("config", list(CONFIGS))
def test_old_vllm_serves_each_module_at_its_peft_scale(monkeypatch, tmp_path, config, load_tensors):
    _install_vllm(monkeypatch, per_module_scaling = False)
    model = _peft_model(**CONFIGS[config])
    if not load_tensors: model.save_pretrained(str(tmp_path))
    with torch.inference_mode():
        request = vu._build_lora_request(model, str(tmp_path), load_tensors, 1)
    assert request.lora_tensors is not None, "path request: vLLM <= 0.31 would read the folder at one scale"
    trained = _trained_deltas(model)
    for name, served in _served_deltas(request).items():
        torch.testing.assert_close(served, trained[name], msg = lambda m: f"{name}: {m}")


def test_overlapping_patterns_keep_their_live_order(monkeypatch, tmp_path):
    _install_vllm(monkeypatch, per_module_scaling = False)
    model = _peft_model(**OVERLAP)
    reordered = dict(reversed(OVERLAP["alpha_pattern"].items()))
    monkeypatch.setattr(vu, "_live_lora_config", lambda m, d: {**OVERLAP, "alpha_pattern": reordered})
    with torch.inference_mode():
        request = vu._build_lora_request(model, str(tmp_path), True, 1)
    torch.testing.assert_close(_served_deltas(request)["q_proj"], _trained_deltas(model)["q_proj"])


def test_rescale_leaves_training_tensors_alone(monkeypatch, tmp_path):
    _install_vllm(monkeypatch, per_module_scaling = False)
    model = _peft_model(**CONFIGS["alpha_pattern"])
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    before = q.lora_B["default"].weight.detach().clone()
    with torch.inference_mode():
        _served_deltas(vu._build_lora_request(model, str(tmp_path), True, 1))
    assert torch.equal(q.lora_B["default"].weight, before)


def test_request_follows_an_update_made_before_vllm_loads_it(monkeypatch, tmp_path):
    _install_vllm(monkeypatch, per_module_scaling = False)
    model = _peft_model(**CONFIGS["alpha_pattern"])
    with torch.inference_mode():
        request = vu._build_lora_request(model, str(tmp_path), True, 1)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".lora_" in name: param.mul_(-1.5 if ".lora_B." in name else 2.0)
    trained = _trained_deltas(model)
    for name, served in _served_deltas(request).items():
        torch.testing.assert_close(served, trained[name], msg = lambda m: f"{name}: {m}")


def test_factors_follow_the_expert_rename_and_padding(monkeypatch):
    monkeypatch.setattr(vu, "_vllm_lora_scales_per_module", lambda: False)
    monkeypatch.setattr(vu, "_check_lora_is_servable", lambda *args: None)
    A, B, old = torch.ones(2, 3), torch.ones(3, 2), "base_model.model.model.layers.0.mlp.experts"
    new = old.replace(".experts", ".moe.experts")
    monkeypatch.setattr(vu, "_remap_moe_expert_lora_keys", lambda m, sd: {k.replace(old, new): v for k, v in sd.items()})
    monkeypatch.setattr(vu, "_pad_lone_moe_expert_lora", lambda m, sd: {
        f"{new}.base_layer.lora_A.weight": A, f"{new}.base_layer.lora_B.weight": B,
        f"{new}.lora_A.weight": torch.zeros(2, 3), f"{new}.lora_B.weight": torch.zeros(3, 2),
    })
    config = {"r": 2, "lora_alpha": 4, "target_modules": ["q_proj"], "target_parameters": ["gate_up_proj"],
              "alpha_pattern": {"gate_up_proj": 12}}
    tensors, sent = vu._vllm_lora_payload(None, {f"{old}.lora_A.weight": A, f"{old}.lora_B.weight": B}, config, "test")
    assert sent[vu._LORA_B_FACTORS] == {f"{new}.base_layer.lora_B.weight": 3.0}
    assert tensors[f"{new}.base_layer.lora_B.weight"] is B and vu._LORA_B_FACTORS not in config


def test_embedding_lora_is_scaled(monkeypatch):
    monkeypatch.setattr(vu, "_vllm_lora_scales_per_module", lambda: False)
    monkeypatch.setattr(vu, "_check_lora_is_servable", lambda *args: None)
    embed = "base_model.model.model.embed_tokens"
    keys = {f"{embed}.lora_embedding_A": torch.ones(2, 8), f"{embed}.lora_embedding_B": torch.ones(4, 2)}
    config = {"r": 2, "lora_alpha": 4, "target_modules": ["embed_tokens"], "alpha_pattern": {"embed_tokens": 2}}
    _, sent = vu._vllm_lora_payload(None, keys, config, "test")
    assert sent[vu._LORA_B_FACTORS] == {f"{embed}.lora_embedding_B": 0.5}


def test_vllm_with_per_module_scaling_gets_tensors_unchanged(monkeypatch, tmp_path):
    _install_vllm(monkeypatch, per_module_scaling = True)
    model = _peft_model(**CONFIGS["alpha_pattern"])
    with torch.inference_mode():
        request = vu._build_lora_request(model, str(tmp_path), True, 1)
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    assert request.lora_tensors[f"{PREFIX}self_attn.q_proj.lora_B.weight"].data_ptr() == q.lora_B["default"].weight.data_ptr()
    assert vu._LORA_B_FACTORS not in request.lora_config


@pytest.mark.parametrize("pattern", [
    {"alpha_pattern": {"experts.gate_up_proj": 32}},
    {"alpha_pattern": {"experts.down_proj": 32}},
    {"rank_pattern": {"experts.gate_up_proj": 2}},
    {"alpha_pattern": {"down_proj": 4, "q_proj": 32}},
])
# Bare names are what PEFT itself writes when it converts an expert target_modules list on Transformers 5.
@pytest.mark.parametrize("prefix", ["mlp.experts.", ""])
def test_target_parameters_experts_match_patterns_by_parameter(monkeypatch, pattern, prefix):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    monkeypatch.setattr(vu, "_vllm_lora_scales_per_module", lambda: False)
    config = Qwen3MoeConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, moe_intermediate_size = 8, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, num_experts = 4, num_experts_per_tok = 2, head_dim = 8,
    )
    torch.manual_seed(0)
    base = Qwen3MoeForCausalLM(config)
    if not hasattr(base.model.layers[0].mlp.experts, "gate_up_proj"):
        pytest.skip(reason = "Transformers before 5 has no packed MoE expert parameters")
    peft_config = LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["q_proj", "o_proj"], init_lora_weights = False,
        target_parameters = [f"{prefix}gate_up_proj", f"{prefix}down_proj"], **pattern,
    )
    model = get_peft_model(base, peft_config)
    keys = [k.replace(".default", "") for k in model.state_dict() if ".lora_" in k]
    factors = vu._lora_pattern_rescales(model.peft_config["default"], keys)
    expected = {}
    for name, module in model.named_modules():
        if isinstance(getattr(module, "scaling", None), dict) and "default" in module.scaling:
            factor = module.scaling["default"] / 2.0
            if factor != 1.0: expected[name] = factor
    assert expected and factors == pytest.approx(expected)


def test_zero_lora_alpha_needs_no_division(monkeypatch):
    monkeypatch.setattr(vu, "_vllm_lora_scales_per_module", lambda: False)
    keys = [f"{PREFIX}self_attn.q_proj.lora_A.weight", f"{PREFIX}self_attn.q_proj.lora_B.weight"]
    config = {"r": 8, "lora_alpha": 0, "alpha_pattern": {"v_proj": 0}}
    assert vu._lora_pattern_rescales(config, keys) == {}
    config["alpha_pattern"] = {"q_proj": 16}
    with pytest.raises(ValueError, match = r"q_proj.*0\.32"):
        vu._lora_pattern_rescales(config, keys)
