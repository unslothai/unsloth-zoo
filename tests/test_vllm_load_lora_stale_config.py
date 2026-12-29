# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""`load_lora` must describe the live adapter to vLLM, not a config left on disk (unsloth#2097)."""

import json
import sys
import types

import pytest

pytest.importorskip("peft")
from peft import LoraConfig

import unsloth_zoo.vllm_utils as vu


class _Request:
    def __init__(self, name, int_id, path = None, lora_tensors = None, lora_config = None):
        self.lora_path = path
        self.lora_tensors = lora_tensors
        self.lora_config = lora_config


class _Model:
    def __init__(self, r = 16, lora_alpha = 32, max_lora_rank = 16):
        self.peft_config = {"default": LoraConfig(r = r, lora_alpha = lora_alpha, target_modules = ["q_proj"])}
        lora_config = types.SimpleNamespace(max_lora_rank = max_lora_rank)
        engine = types.SimpleNamespace(vllm_config = types.SimpleNamespace(lora_config = lora_config))
        self.vllm_engine = types.SimpleNamespace(llm_engine = engine)

    def state_dict(self):
        return {}


@pytest.fixture
def load_lora(monkeypatch):
    request_mod = types.ModuleType("vllm.lora.request")
    request_mod.LoRARequest = _Request
    monkeypatch.setitem(sys.modules, "vllm.lora.request", request_mod)
    monkeypatch.setattr(vu, "_remap_moe_expert_lora_keys", lambda model, sd: sd)
    monkeypatch.setattr(vu, "_check_lora_is_servable", lambda *a, **k: None)
    monkeypatch.setattr(vu, "_LIVE_LORA_CONFIGS", {}, raising = False)
    # Not the first request of the process: an earlier generate already loaded a LoRA.
    monkeypatch.setattr(vu, "LORA_REQUEST_ID", 5, raising = False)
    return vu.load_lora


def _write_stale(directory, **overrides):
    directory.mkdir()
    config = LoraConfig(r = 16, lora_alpha = 32, target_modules = ["q_proj"]).to_dict()
    config["target_modules"] = sorted(config["target_modules"])
    config["peft_type"] = "LORA"
    config.update(overrides)
    (directory / "adapter_config.json").write_text(json.dumps(config))


@pytest.mark.parametrize("stale", [{"r": 32}, {"lora_alpha": 16}])
def test_load_tensors_ignores_a_stale_config_from_an_earlier_run(tmp_path, load_lora, stale):
    directory = tmp_path / "grpo_trainer_lora_model"
    _write_stale(directory, **stale)
    request = load_lora(_Model(), str(directory), load_tensors = True)
    assert request.lora_config["r"] == 16
    assert request.lora_config["lora_alpha"] == 32
    on_disk = json.loads((directory / "adapter_config.json").read_text())
    assert (on_disk["r"], on_disk["lora_alpha"]) == (16, 32)


def test_load_tensors_writes_the_config_once_per_process(tmp_path, load_lora):
    directory = tmp_path / "trainer"
    model = _Model()
    first = load_lora(model, str(directory), load_tensors = True)
    (directory / "adapter_config.json").write_text("{}")
    second = load_lora(model, str(directory), load_tensors = True)
    assert second.lora_config == first.lora_config
    assert second.lora_config["r"] == 16


def test_config_reads_after_a_resave_see_the_new_file(tmp_path, load_lora):
    directory = tmp_path / "trainer"
    _write_stale(directory, r = 32)
    assert vu.get_peft_config(str(directory))["r"] == 32
    request = load_lora(_Model(), str(directory), load_tensors = True)
    assert request.lora_config["r"] == 16
    assert vu.get_peft_config(str(directory))["r"] == 16


def test_rank_check_reads_a_resaved_adapter_fresh(tmp_path, load_lora):
    directory = tmp_path / "adapter"
    _write_stale(directory, r = 32)
    with pytest.raises(ValueError):
        load_lora(_Model(max_lora_rank = 16), str(directory))
    config = json.loads((directory / "adapter_config.json").read_text())
    config["r"] = 16
    (directory / "adapter_config.json").write_text(json.dumps(config))
    assert load_lora(_Model(max_lora_rank = 16), str(directory)).lora_path == str(directory)


def test_path_load_above_max_lora_rank_is_refused_before_vllm(tmp_path, load_lora):
    directory = tmp_path / "old_adapter"
    _write_stale(directory, r = 32)
    with pytest.raises(ValueError, match = r"r = 32 .* max_lora_rank = 16"):
        load_lora(_Model(max_lora_rank = 16), str(directory))


def test_rank_check_mirrors_vllm_and_ignores_rank_pattern(tmp_path, load_lora):
    directory = tmp_path / "patterned"
    _write_stale(directory, r = 16, rank_pattern = {"removed_module": 32})
    assert load_lora(_Model(max_lora_rank = 16), str(directory)).lora_path == str(directory)


def test_path_load_within_max_lora_rank_is_passed_through(tmp_path, load_lora):
    directory = tmp_path / "adapter"
    _write_stale(directory, r = 16)
    request = load_lora(_Model(max_lora_rank = 16), str(directory))
    assert request.lora_path == str(directory)


def test_rank_check_fails_open_when_the_engine_is_unreachable(tmp_path, load_lora):
    directory = tmp_path / "adapter"
    _write_stale(directory, r = 32)
    model = _Model()
    model.vllm_engine = object()
    assert load_lora(model, str(directory)).lora_path == str(directory)


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("settings, supported, refuse", [
    ({"alpha_pattern": {"q_proj": 16}}, False, True),
    ({"rank_pattern": {r"^layers\.0\.q_proj": 8}}, False, True),
    ({"rank_pattern": {"q_proj": 8}, "alpha_pattern": {"q_proj": 16}}, False, False),
    ({"alpha_pattern": {"removed_module": 16}}, False, False),
    ({"use_rslora": True, "rank_pattern": {"q_proj": 4}, "alpha_pattern": {"q_proj": 16}}, False, False),
    ({"alpha_pattern": {"q_proj": 16}}, True, False),
    ({"target_parameters": ["mlp.experts.gate_up_proj"], "alpha_pattern": {"gate_up_proj": 16}}, False, True),
    ({"target_parameters": ["mlp.experts.down_proj"], "alpha_pattern": {"gate_up_proj": 16}}, False, False),
    ({"target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
      "alpha_pattern": {"gate_up_proj": 16}}, False, True),
])
def test_load_lora_checks_per_module_scaling(tmp_path, load_lora, monkeypatch, live, settings, supported, refuse):
    import torch
    from peft import get_peft_model

    helper = types.ModuleType("vllm.lora.peft_helper")
    helper.PEFTHelper = type("PEFTHelper", (), {})
    if supported:
        helper.PEFTHelper.get_rank_and_scaling = lambda self, name: (16, 1.0)
    monkeypatch.setitem(sys.modules, "vllm.lora.peft_helper", helper)

    nn = torch.nn
    base = nn.Module()
    base.layers = nn.ModuleList([nn.Module()])
    base.layers[0].q_proj = nn.Linear(32, 32)
    if "target_parameters" in settings:
        base.mlp = nn.Module()
        base.mlp.experts = nn.Module()
        base.mlp.experts.gate_up_proj = nn.Parameter(torch.ones(2, 64, 32))
        base.mlp.experts.down_proj = nn.Parameter(torch.ones(2, 32, 32))
    config = LoraConfig(r = 16, lora_alpha = 32, target_modules = ["q_proj"], **settings)
    model = get_peft_model(base, config)
    directory = str(tmp_path / "adapter")
    if not live:
        model.save_pretrained(directory)
    if refuse:
        with pytest.raises(ValueError, match = r"proj.*0\.32"):
            load_lora(model, directory, load_tensors = live)
    else:
        request = load_lora(model, directory, load_tensors = live)
        assert request.lora_tensors or request.lora_path == directory
