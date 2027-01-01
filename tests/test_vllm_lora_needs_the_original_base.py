# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""vLLM keeps the original base weights. A LoRA whose init changed them is sent relative to the original ones, or not."""

import sys
import types

import pytest
import torch

peft = pytest.importorskip("peft")

import unsloth_zoo.vllm_utils as vu

STOP = r"(?s)init_lora_weights='{}'.*fast_inference=False.*init_lora_weights=True"


class _Request:
    def __init__(self, name, int_id, path = None, lora_tensors = None, lora_config = None):
        self.id, self.path, self.tensors, self.config = int_id, path, lora_tensors, lora_config


@pytest.fixture(autouse = True)
def _no_engine(monkeypatch):
    module = types.ModuleType("vllm.lora.request")
    module.LoRARequest = _Request
    monkeypatch.setitem(sys.modules, "vllm.lora.request", module)
    monkeypatch.setattr(vu, "_check_lora_is_servable", lambda *a, **k: None)  # needs vLLM's own model
    monkeypatch.setattr(vu, "_vllm_lora_scales_per_module", lambda: True)
    monkeypatch.setattr(vu, "_LIVE_LORA_CONFIGS", {}, raising = False)
    monkeypatch.setattr(vu, "LORA_REQUEST_ID", 5, raising = False)


def _trained(init, second = None, known = True, most = 16, **settings):
    """A real PEFT model after one change of its LoRA. known: Unsloth kept the first adapter, as get_peft_model does."""
    torch.manual_seed(0)
    base = torch.nn.Sequential(*[torch.nn.Linear(16, 16, bias = False) for _ in range(2)])
    original = [layer.weight.detach().clone() for layer in base]
    config = lambda x, **kw: peft.LoraConfig(**{**dict(r = 4, lora_alpha = 4, init_lora_weights = x), **settings, **kw})
    model = peft.PeftModel(base, config(init, target_modules = ["0", "1"] if second is None else ["0"]))
    if second is not None:
        model.add_adapter("other", config(second, target_modules = ["1"]))
        model.base_model.set_adapter(["default", "other"])
    if known:
        utils = pytest.importorskip("unsloth.models._utils")
        if not hasattr(utils, "lora_on_original_base"): pytest.skip("this unsloth cannot convert a live LoRA")
        utils.snapshot_residual_lora_init(model, init)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name: p.add_(0.1 * torch.randn_like(p))
    lora_config = types.SimpleNamespace(max_lora_rank = most)
    engine = types.SimpleNamespace(vllm_config = types.SimpleNamespace(lora_config = lora_config))
    model.vllm_engine = types.SimpleNamespace(llm_engine = engine)
    return model, original


def _vllm_computes(request, original):
    """Each layer as vLLM has it: the original weight and what the request says about the LoRA."""
    c, out = request.config, []
    for i, W in enumerate(original):
        A, B = (request.tensors[f"base_model.model.{i}.lora_{x}.weight"] for x in "AB")
        r, alpha = c["rank_pattern"].get(str(i), c["r"]), c["alpha_pattern"].get(str(i), c["lora_alpha"])
        assert A.shape[0] == B.shape[1] == r
        out.append(W + alpha / (r ** 0.5 if c["use_rslora"] else r) * B @ A)
    return out


def _training_computes(model):
    return [layer.get_base_layer().weight + layer.get_delta_weight(next(iter(layer.lora_A)))
            for layer in model.base_model.model]


def _same_model(request, model, original):
    for ours, theirs in zip(_training_computes(model), _vllm_computes(request, original)):
        torch.testing.assert_close(ours, theirs, atol = 1e-5, rtol = 0)


@pytest.mark.parametrize("init", ["pissa", "pissa_niter_2", "olora"])
@pytest.mark.parametrize("settings", [
    {}, {"lora_alpha": 16}, {"use_rslora": True}, {"rank_pattern": {"0": 2}, "alpha_pattern": {"1": 8}},
])
def test_vllm_gets_the_model_in_training(tmp_path, init, settings):
    model, original = _trained(init, **settings)
    assert not torch.equal(model.base_model.model[0].get_base_layer().weight, original[0])
    request = vu.load_lora(model, str(tmp_path / "live"), load_tensors = True)
    assert request.config["init_lora_weights"] is True and request.config["r"] == 8
    _same_model(request, model, original)
    assert vu.get_peft_config(str(tmp_path / "live"))["r"] == 4  # the training config is not changed
    model.base_model.model[1].scaling["default"] *= 0.5
    _same_model(vu.load_lora(model, str(tmp_path / "live"), load_tensors = True), model, original)


def test_a_saved_lora_is_converted_only_while_it_is_the_one_in_training(tmp_path):
    model, original = _trained("pissa")
    model.save_pretrained(tmp_path / "saved")
    request = vu.load_lora(model, str(tmp_path / "saved"), lora_request_id = 9)
    assert request.path is None and request.id == 9
    _same_model(request, model, original)
    with torch.no_grad(): model.base_model.model[0].lora_A["default"].weight.add_(1)
    with pytest.raises(NotImplementedError, match = STOP.format("pissa")):
        vu.load_lora(model, str(tmp_path / "saved"))


def test_two_joined_loras(tmp_path):
    model, original = _trained("pissa", "pissa")
    request = vu.load_lora(model, str(tmp_path / "live"), load_tensors = True)
    assert len(request.tensors) == 4 and request.config["r"] == 8
    _same_model(request, model, original)
    model.save_pretrained(tmp_path / "saved")  # the folder itself holds only the first one
    with pytest.raises(NotImplementedError, match = STOP.format("pissa")):
        vu.load_lora(model, str(tmp_path / "saved"))


@pytest.mark.parametrize("settings", [{}, {"rank_pattern": {"0": 2, "1": 2}}])  # vLLM checks r, not the tensors
def test_the_rank_vllm_needs_is_named(tmp_path, settings):
    model, _ = _trained("olora", most = 7, **settings)
    with pytest.raises(NotImplementedError, match = r"(?s)olora.*max_lora_rank=8 .*fast_inference=False.*init_lora_weights=True"):
        vu.load_lora(model, str(tmp_path / "live"), load_tensors = True)


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("init", ["pissa", "pissa_niter_2", "olora", "OLoRA"])
def test_stops_when_the_first_adapter_is_not_known(tmp_path, init, live):
    model, _ = _trained(init, known = False)
    model.save_pretrained(tmp_path / "lora")
    with pytest.raises(NotImplementedError, match = STOP.format(init)):
        vu.load_lora(model, str(tmp_path / "lora"), load_tensors = live)


@pytest.mark.parametrize("init", ["corda", "astra", "loftq", "lora_ga"])
def test_stops_for_every_init_that_changes_the_base(tmp_path, init):
    model, _ = _trained(True, known = False)
    model.peft_config["default"].init_lora_weights = init  # the real ones need scipy or sample data
    model.save_pretrained(tmp_path / "lora")
    for live in (True, False):
        with pytest.raises(NotImplementedError, match = STOP.format(init)):
            vu.load_lora(model, str(tmp_path / "lora"), load_tensors = live)


def test_stops_when_another_lora_changed_the_base(tmp_path):
    model, _ = _trained(True, "pissa", known = False)
    with pytest.raises(NotImplementedError, match = STOP.format("pissa")):
        vu.load_lora(model, str(tmp_path / "both"), load_tensors = True)
    model.set_adapter("default")
    with pytest.raises(NotImplementedError, match = STOP.format("pissa")):
        vu.load_lora(model, str(tmp_path / "one"), load_tensors = True)


@pytest.mark.parametrize("init", [True, False, "gaussian", "orthogonal"])
def test_a_normal_lora_is_sent_as_it_is(tmp_path, monkeypatch, init):
    model, original = _trained(init, known = False)
    request = vu.load_lora(model, str(tmp_path / "live"), load_tensors = True)
    for i, layer in enumerate(model.base_model.model):
        for x in "AB":
            live = getattr(layer, f"lora_{x}")["default"].weight
            assert request.tensors[f"base_model.model.{i}.lora_{x}.weight"].data_ptr() == live.data_ptr()
    assert request.config["r"] == 4
    _same_model(request, model, original)
    model.save_pretrained(tmp_path / "saved")
    assert vu.load_lora(model, str(tmp_path / "saved")).path == str(tmp_path / "saved")
