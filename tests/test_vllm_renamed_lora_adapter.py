# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import json
import os
import sys
import types

import pytest
import torch

import unsloth_zoo.vllm_utils as vu


def _peft_model(*names):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2,
    )
    torch.manual_seed(0)
    model = get_peft_model(
        LlamaForCausalLM(config), LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"]), adapter_name = names[0]
    )
    for i, name in enumerate(names[1:]):
        model.add_adapter(name, LoraConfig(r = 2 + 2 * (i + 2), lora_alpha = 8, target_modules = ["q_proj"]))
    return model


@pytest.fixture
def lora_request(monkeypatch):
    class LoRARequest:
        def __init__(self, name, lora_int_id, lora_tensors = None, lora_config = None, lora_path = None):
            self.lora_tensors, self.lora_config = lora_tensors, lora_config

    for mod, attrs in (("vllm", {}), ("vllm.lora", {}), ("vllm.lora.request", {"LoRARequest": LoRARequest})):
        monkeypatch.setitem(sys.modules, mod, types.SimpleNamespace(__name__ = mod, **attrs))
    monkeypatch.setattr(vu, "LORA_REQUEST_ID", 1, raising = False)
    seen = {}
    monkeypatch.setattr(vu, "_check_lora_is_servable", lambda m, keys, src, cfg: seen.setdefault("keys", list(keys)))
    vu._LIVE_LORA_CONFIGS.clear()
    yield seen
    vu._LIVE_LORA_CONFIGS.clear()


@pytest.mark.parametrize("names", [("default",), ("a1",), ("a1", "other")], ids = ["default", "renamed", "two_adapters"])
def test_load_tensors_serves_the_active_adapter(lora_request, tmp_path, names):
    model = _peft_model(*names)
    request = vu._build_lora_request(model, str(tmp_path), True, 1)
    with open(tmp_path / "adapter_config.json") as f:
        assert json.load(f)["r"] == 4
    assert request.lora_config["r"] == 4
    keys = sorted(request.lora_tensors)
    assert keys == [
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
    ], keys
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    assert torch.equal(request.lora_tensors[keys[0]], q.lora_A[names[0]].weight)
    assert torch.equal(request.lora_tensors[keys[1]], q.lora_B[names[0]].weight)


def test_default_adapter_drops_other_adapters(lora_request, tmp_path):
    # DPO adds a frozen "ref" adapter; only the trained "default" one may reach vLLM.
    model = _peft_model("default", "ref")
    model.set_adapter("default")
    request = vu._build_lora_request(model, str(tmp_path), True, 1)
    keys = sorted(request.lora_tensors)
    assert keys == [
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
    ], keys
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    assert torch.equal(request.lora_tensors[keys[0]], q.lora_A["default"].weight)
    assert torch.equal(request.lora_tensors[keys[1]], q.lora_B["default"].weight)


@pytest.mark.parametrize("name", ["default", "a1"])
def test_strip_keeps_module_names_that_contain_the_adapter_name(name):
    sd = {
        f"m.layers.0.{name}_mlp.up.lora_A.{name}.weight": 1,
        f"m.layers.0.{name}_mlp.up.lora_B.{name}.weight": 2,
        f"m.layers.0.q_proj.lora_A.{name}x.weight": 3,
        "m.layers.0.q_proj.lora_A.ref.weight": 4,
    }
    assert vu._strip_lora_adapter_name(sd, name) == {
        f"m.layers.0.{name}_mlp.up.lora_A.weight": 1,
        f"m.layers.0.{name}_mlp.up.lora_B.weight": 2,
    }


def test_live_request_follows_base_model_set_adapter(lora_request, tmp_path):
    model = _peft_model("default", "other")
    model.base_model.set_adapter(["other"])
    request = vu._build_lora_request(model, str(tmp_path), True, 1)
    assert request.lora_config["r"] == model.peft_config["other"].r
    q = model.base_model.model.model.layers[0].self_attn.q_proj
    a = request.lora_tensors["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    assert torch.equal(a, q.lora_A["other"].weight)


def test_live_request_holds_every_active_adapter(lora_request, tmp_path):
    from peft import LoraConfig

    model = _peft_model("default", "inactive")
    model.add_adapter("other", LoraConfig(r = 4, lora_alpha = 8, target_modules = ["v_proj"]))
    model.base_model.set_adapter(["default", "other"])
    request = vu._build_lora_request(model, str(tmp_path), True, 1)
    assert request.lora_config["target_modules"] == ["q_proj", "v_proj"]
    attn = model.base_model.model.model.layers[0].self_attn
    assert len(request.lora_tensors) == 4
    for proj, name in (("q_proj", "default"), ("v_proj", "other")):
        for side in ("lora_A", "lora_B"):
            key = f"base_model.model.model.layers.0.self_attn.{proj}.{side}.weight"
            assert torch.equal(request.lora_tensors[key], getattr(getattr(attn, proj), side)[name].weight)
    model.set_adapter("default")
    request = vu._build_lora_request(model, str(tmp_path), True, 2)
    assert request.lora_config["target_modules"] == ["q_proj"]
    assert len(request.lora_tensors) == 2


@pytest.mark.parametrize("target,alpha", [("q_proj", 8), ("v_proj", 4)], ids = ["same_layer", "other_scale"])
def test_live_request_refuses_adapters_vllm_cannot_join(lora_request, tmp_path, target, alpha):
    from peft import LoraConfig

    model = _peft_model("default")
    model.add_adapter("other", LoraConfig(r = 4, lora_alpha = alpha, target_modules = [target]))
    model.base_model.set_adapter(["default", "other"])
    with pytest.raises(NotImplementedError, match = "fast_inference = False"):
        vu._build_lora_request(model, str(tmp_path), True, 1)


def test_joined_request_uses_the_config_of_the_active_adapters(lora_request, tmp_path):
    from peft import LoraConfig

    model = _peft_model("default")
    model.add_adapter("a", LoraConfig(r = 8, lora_alpha = 64, target_modules = ["k_proj"]))
    model.add_adapter("b", LoraConfig(r = 8, lora_alpha = 64, target_modules = ["v_proj"], modules_to_save = []))
    model.base_model.set_adapter(["a", "b"])
    request = vu._build_lora_request(model, str(tmp_path), True, 1)
    assert (request.lora_config["r"], request.lora_config["lora_alpha"]) == (8, 64)
    assert request.lora_config["target_modules"] == ["k_proj", "v_proj"]


def test_joined_request_leaves_out_folded_layers(lora_request, tmp_path):
    from peft import LoraConfig

    model = _peft_model("default")
    model.add_adapter("other", LoraConfig(r = 4, lora_alpha = 8, target_modules = ["v_proj"]))
    model.base_model.set_adapter(["default", "other"])
    attn = "base_model.model.model.layers.0.self_attn"
    request = vu._build_lora_request(model, str(tmp_path), True, 1, exclude = {f"{attn}.q_proj"})
    assert sorted(request.lora_tensors) == [f"{attn}.v_proj.lora_A.weight", f"{attn}.v_proj.lora_B.weight"]
    assert vu._build_lora_request(model, str(tmp_path), True, 2, exclude = {f"{attn}.q_proj", f"{attn}.v_proj"}) is None


@pytest.mark.parametrize("target", ["q_proj", "v_proj"])
def test_added_but_inactive_adapter_changes_nothing(lora_request, tmp_path, target):
    from peft import LoraConfig

    model = _peft_model("default")
    before = vu._build_lora_request(model, str(tmp_path), True, 1)
    model.add_adapter("ref", LoraConfig(r = 2, lora_alpha = 2, target_modules = [target]))
    after = vu._build_lora_request(model, str(tmp_path), True, 2)
    assert after.lora_config == before.lora_config
    assert list(after.lora_tensors) == list(before.lora_tensors)
    assert all(torch.equal(after.lora_tensors[k], v) for k, v in before.lora_tensors.items())
