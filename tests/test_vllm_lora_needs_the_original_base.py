# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""vLLM keeps the original base weights, so it cannot sample from a LoRA whose init changed them."""

import copy
import sys
import types

import pytest
import torch

peft = pytest.importorskip("peft")

import unsloth_zoo.vllm_utils as vu


class _Request:
    def __init__(self, name, int_id, path = None, lora_tensors = None, lora_config = None):
        self.lora_path, self.lora_tensors = path, lora_tensors


def _trained(init, names = ("default",)):
    """A real PEFT model, and whether its base weights are still the ones vLLM holds."""
    torch.manual_seed(0)
    base = torch.nn.Sequential(*[torch.nn.Linear(16, 16, bias = False) for _ in range(2)])
    original = copy.deepcopy(base.state_dict())
    inits = init if isinstance(init, tuple) else (init,)
    configs = [
        peft.LoraConfig(r = 4, lora_alpha = 4, target_modules = [str(i)], init_lora_weights = x) for i, x in enumerate(inits)
    ]
    model = peft.PeftModel(base, configs[0], adapter_name = names[0])
    for name, config in zip(names[1:], configs[1:]): model.add_adapter(name, config)
    if len(names) > 1: model.base_model.set_adapter(list(names))
    layers = model.base_model.model
    same = all(torch.equal(layers[i].get_base_layer().weight if hasattr(layers[i], "get_base_layer") else layers[i].weight,
                           original[f"{i}.weight"]) for i in range(2))
    lora_config = types.SimpleNamespace(max_lora_rank = 16)
    engine = types.SimpleNamespace(vllm_config = types.SimpleNamespace(lora_config = lora_config))
    model.vllm_engine = types.SimpleNamespace(llm_engine = engine)
    return model, same


@pytest.fixture(autouse = True)
def _no_engine(monkeypatch):
    module = types.ModuleType("vllm.lora.request")
    module.LoRARequest = _Request
    monkeypatch.setitem(sys.modules, "vllm.lora.request", module)
    monkeypatch.setattr(vu, "_check_lora_is_servable", lambda *a, **k: None)  # needs vLLM's own model
    monkeypatch.setattr(vu, "_LIVE_LORA_CONFIGS", {}, raising = False)
    monkeypatch.setattr(vu, "LORA_REQUEST_ID", 5, raising = False)


def _load(model, directory, live):
    if not live: model.save_pretrained(directory)
    return vu.load_lora(model, str(directory), load_tensors = live)


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("init", ["pissa", "pissa_niter_2", "olora", "OLoRA"])
def test_a_changed_base_is_refused_with_the_way_out(tmp_path, init, live):
    model, same = _trained(init)
    assert not same
    with pytest.raises(NotImplementedError, match = f"{init}.*(?s:.)*fast_inference=False.*init_lora_weights=True"):
        _load(model, tmp_path / "lora", live)


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("init", [True, False, "gaussian", "orthogonal"])
def test_lora_on_the_original_base_is_sent(tmp_path, init, live):
    model, same = _trained(init)
    assert same
    request = _load(model, tmp_path / "lora", live)
    assert len(request.lora_tensors) == 2 if live else request.lora_path == str(tmp_path / "lora")


def test_the_second_of_two_joined_loras_counts_too(tmp_path):
    model, same = _trained((True, "pissa"), ("default", "other"))
    assert not same
    with pytest.raises(NotImplementedError, match = "pissa"):
        _load(model, tmp_path / "lora", True)
    model, same = _trained((True, "gaussian"), ("default", "other"))
    assert same and len(_load(model, tmp_path / "lora", True).lora_tensors) == 4
