# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest

pytest.importorskip("msgspec")

import unsloth_zoo.vllm_lora_worker_manager as wm
from unsloth_zoo.vllm_lora_request import LoRARequest


class _Manager:
    capacity = 2
    lora_slots = 2

    def __init__(self):
        self.adapters = {}
        self.active = set()

    def __len__(self): return len(self.adapters)
    def list_adapters(self): return dict(self.adapters)
    def get_adapter(self, i): return self.adapters.get(i)

    def add_adapter(self, lora):
        if lora.id in self.adapters: return False
        self.adapters[lora.id] = lora
        return True

    def activate_adapter(self, i):
        if i in self.active: return False
        self.active.add(i)
        return True

    def remove_adapter(self, i):
        self.active.discard(i)
        return self.adapters.pop(i, None) is not None

    def remove_oldest_adapter(self): self.remove_adapter(next(iter(self.adapters)))


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(wm, "LRUCacheLoRAModelManager", _Manager)
    monkeypatch.setattr(wm, "list_adapters_worker", None, raising = False)
    mgr = object.__new__(wm.LRUCacheWorkerLoRAManager)
    mgr._adapter_manager = _Manager()
    mgr.loads = []

    def load(request):
        if request.lora_path == "broken": raise ValueError("broken adapter")
        mgr.loads.append(request.lora_path)
        return types.SimpleNamespace(id = request.lora_int_id, path = request.lora_path, loras = {})

    mgr._load_adapter = load
    return mgr


def test_load_inplace_replaces_only_the_named_adapter(worker):
    worker.add_adapter(LoRARequest("other", 2, "other"))
    worker.add_adapter(LoRARequest("policy", 1, "v1"))
    assert worker.add_adapter(LoRARequest("policy", 1, "v2", load_inplace = True))
    assert {i: a.path for i, a in worker._adapter_manager.adapters.items()} == {1: "v2", 2: "other"}
    assert worker._adapter_manager.active == {1, 2}


def test_without_load_inplace_a_loaded_adapter_is_not_read_again(worker):
    for request in (LoRARequest("policy", 1, "v1"), LoRARequest("policy", 1, "v2"), types.SimpleNamespace(lora_int_id = 1)):
        assert worker.add_adapter(request)
    assert worker.loads == ["v1"]


def test_a_failed_reload_keeps_the_old_adapter(worker):
    worker.add_adapter(LoRARequest("policy", 1, "v1"))
    with pytest.raises(ValueError, match = "broken adapter"):
        worker.add_adapter(LoRARequest("policy", 1, "broken", load_inplace = True))
    assert worker._adapter_manager.adapters[1].path == "v1" and worker._adapter_manager.active == {1}


@pytest.mark.parametrize("is_3d", [False, True])
def test_the_3d_moe_layout_reaches_the_loaded_adapter(monkeypatch, is_3d):
    class Model:
        @staticmethod
        def from_lora_tensors(lora_model_id, tensors, device, peft_helper, dtype, weights_mapper, model_vocab_size):
            return types.SimpleNamespace(id = lora_model_id, is_3d_lora_weight = False)

    helper = types.SimpleNamespace(from_dict = lambda config: types.SimpleNamespace(validate_legal = lambda c: None))
    monkeypatch.setattr(wm, "PEFTHelper", helper, raising = False)
    mgr = object.__new__(wm.LRUCacheWorkerLoRAManager)
    mgr._adapter_manager = types.SimpleNamespace(
        model = types.SimpleNamespace(supported_lora_modules = [], packed_modules_mapping = {}))
    mgr.max_position_embeddings, mgr.vocab_size, mgr._lora_model_cls = 64, 32, Model
    mgr.lora_config = types.SimpleNamespace(lora_dtype = None)
    request = LoRARequest("policy", 1, lora_tensors = {}, lora_config = {}, is_3d_lora_weight = is_3d)
    assert mgr._load_adapter(request).is_3d_lora_weight is is_3d
