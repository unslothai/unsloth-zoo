# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import sys
import types

import pytest
import torch

import unsloth_zoo.vllm_utils as vu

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
    t = request.lora_tensors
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


def test_rescale_leaves_training_tensors_alone(monkeypatch, tmp_path):
    _install_vllm(monkeypatch, per_module_scaling = False)
    model = _peft_model(**CONFIGS["alpha_pattern"])
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    before = q.lora_B["default"].weight.detach().clone()
    with torch.inference_mode():
        vu._build_lora_request(model, str(tmp_path), True, 1)
    assert torch.equal(q.lora_B["default"].weight, before)


def test_vllm_with_per_module_scaling_gets_tensors_unchanged(monkeypatch, tmp_path):
    _install_vllm(monkeypatch, per_module_scaling = True)
    model = _peft_model(**CONFIGS["alpha_pattern"])
    with torch.inference_mode():
        request = vu._build_lora_request(model, str(tmp_path), True, 1)
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    assert torch.equal(request.lora_tensors[f"{PREFIX}self_attn.q_proj.lora_B.weight"], q.lora_B["default"].weight)


@pytest.mark.parametrize("pattern", [
    {"alpha_pattern": {"experts.gate_up_proj": 32}},
    {"alpha_pattern": {"experts.down_proj": 32}},
    {"rank_pattern": {"experts.gate_up_proj": 2}},
])
def test_target_parameters_experts_match_patterns_by_parameter(monkeypatch, pattern):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    monkeypatch.setattr(vu, "_vllm_lora_scales_per_module", lambda: False)
    config = Qwen3MoeConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, moe_intermediate_size = 8, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, num_experts = 4, num_experts_per_tok = 2, head_dim = 8,
    )
    torch.manual_seed(0)
    base = Qwen3MoeForCausalLM(config)
    # Before Transformers 5, Qwen3-MoE experts are one Linear per expert, with no packed parameter to target.
    if not hasattr(base.model.layers[0].mlp.experts, "gate_up_proj"):
        pytest.skip("this Transformers has no packed MoE expert parameters")
    peft_config = LoraConfig(
        r = 4, lora_alpha = 8, target_modules = [], init_lora_weights = False,
        target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"], **pattern,
    )
    model = get_peft_model(base, peft_config)
    keys = [k.replace(".default", "") for k in model.state_dict() if ".lora_" in k]
    factors = vu._lora_pattern_rescales(model.peft_config["default"], keys)
    expected = {}
    for name, module in model.named_modules():
        if type(module).__name__ == "ParamWrapper":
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
