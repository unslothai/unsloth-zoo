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

"""CPU tests: load_lora(load_tensors = True) hands the live adapter tensors to vLLM, whose tensor load keeps a
same-dtype tensor's storage (`tensor.to(device = None, dtype = dtype)`) and then folds alpha / r into lora_B in
place (`LoRALayerWeights.optimize`). With 16-bit adapters and alpha != r that rescaled the training lora_B on
every generate. The worker must hand vLLM a copy exactly when its cast would not."""

import types

import pytest
import torch

import unsloth_zoo.vllm_lora_worker_manager as wm

R, ALPHA, HIDDEN = 4, 16, 8
PREFIX = "base_model.model.model.layers.0.self_attn"


def _live_adapter(dtype):
    torch.manual_seed(0)
    return {
        f"{PREFIX}.{proj}.lora_{ab}.weight": torch.randn(
            (R, HIDDEN) if ab == "A" else (HIDDEN, R), dtype = dtype,
        )
        for proj in ("q_proj", "o_proj") for ab in ("A", "B")
    }


def _manager(lora_dtype, lora_model_cls, peft_helper_cls = None):
    mgr = object.__new__(wm.WorkerLoRAManager)
    model = types.SimpleNamespace(supported_lora_modules = [], packed_modules_mapping = {}, hf_to_vllm_mapper = None)
    mgr._adapter_manager = types.SimpleNamespace(model = model)
    mgr.max_position_embeddings = 2048
    mgr.lora_config = types.SimpleNamespace(lora_dtype = lora_dtype, lora_extra_vocab_size = 0, max_lora_rank = 64)
    mgr.vocab_size = 32000
    mgr.embedding_modules = {}
    mgr.embedding_padding_modules = []
    mgr._lora_model_cls = lora_model_cls
    return mgr


def _request(tensors):
    config = {"r": R, "lora_alpha": ALPHA, "target_modules": ["q_proj", "o_proj"], "bias": "none"}
    return types.SimpleNamespace(
        lora_path = None, lora_config = config, config = config, lora_tensors = tensors, lora_int_id = 1,
    )


@pytest.mark.parametrize("adapter_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_real_vllm_load_and_optimize_leave_live_lora_b_alone(adapter_dtype):
    """The installed vLLM's own from_lora_tensors + optimize(), as model_manager.add_adapter runs them."""
    pytest.importorskip("vllm")  # also skipped where unsloth disables an installed vLLM it cannot run
    try:
        from vllm.lora.lora_model import LoRAModel
    except ImportError:
        from vllm.lora.models import LoRAModel
    if getattr(wm, "PEFTHelper", None) is None:
        pytest.skip(reason = "unsloth_zoo.vllm_lora_worker_manager could not import vLLM's PEFTHelper, so _load_adapter cannot run")

    live = _live_adapter(adapter_dtype)
    before = {k: v.clone() for k, v in live.items()}
    mgr = _manager(adapter_dtype, LoRAModel)
    for step in range(3):  # three generate calls
        lora = mgr._load_adapter(_request(dict(live)))
        for layer in lora.loras.values():
            layer.optimize()
        for proj in ("q_proj", "o_proj"):
            served = [v for k, v in lora.loras.items() if k.endswith(proj)][0].lora_b
            # vLLM serves alpha / r * B, computed from the untouched live B every time.
            torch.testing.assert_close(served, before[f"{PREFIX}.{proj}.lora_B.weight"] * (ALPHA / R))
    for k in live:
        assert torch.equal(live[k], before[k]), f"{k} was rescaled in place by vLLM"


class _AliasingLoRAModel:
    """vLLM's load contract: tensor.to(device = None, dtype = dtype), then lora_b *= scaling."""

    @staticmethod
    def from_lora_tensors(lora_model_id, peft_helper, dtype, weights_mapper, tensors = None, device = None,
                          model_vocab_size = None):
        if isinstance(dtype, str): dtype = getattr(torch, dtype)
        out = {k: v.to(device = device, dtype = dtype) for k, v in tensors.items()}
        for k, v in out.items():
            if ".lora_B." in k:
                v *= ALPHA / R
        return types.SimpleNamespace(extra_vocab_size = 0, tensors = out, received = tensors)


class _FakePEFTHelper:
    @staticmethod
    def from_dict(config):
        return _FakePEFTHelper()

    def validate_legal(self, lora_config):
        return None


@pytest.fixture
def fake_vllm(monkeypatch):
    monkeypatch.setattr(wm, "PEFTHelper", _FakePEFTHelper, raising = False)
    monkeypatch.setattr(wm, "LoRAModel", types.SimpleNamespace, raising = False)


@pytest.mark.parametrize("lora_dtype", [torch.bfloat16, None, "bfloat16"])
def test_same_dtype_tensors_are_copied(fake_vllm, lora_dtype):
    live = _live_adapter(torch.bfloat16)
    before = {k: v.clone() for k, v in live.items()}
    out = _manager(lora_dtype, _AliasingLoRAModel)._load_adapter(_request(dict(live)))
    for k in live:
        assert torch.equal(live[k], before[k])
        if ".lora_B." in k:
            assert out.received[k].data_ptr() != live[k].data_ptr()
        else:
            assert out.received[k] is live[k]  # vLLM only reads lora_A


def test_cast_tensors_are_not_copied_twice(fake_vllm):
    """fp32 adapters into a bf16 engine: vLLM's cast already copies, so the worker passes them through."""
    live = _live_adapter(torch.float32)
    out = _manager(torch.bfloat16, _AliasingLoRAModel)._load_adapter(_request(dict(live)))
    for k in live:
        assert out.received[k] is live[k]


def test_kill_switch_restores_the_old_handoff(fake_vllm, monkeypatch):
    monkeypatch.setenv("UNSLOTH_VLLM_LORA_TENSORS_COPY", "0")
    live = _live_adapter(torch.bfloat16)
    out = _manager(torch.bfloat16, _AliasingLoRAModel)._load_adapter(_request(dict(live)))
    for k in live:
        assert out.received[k] is live[k]
