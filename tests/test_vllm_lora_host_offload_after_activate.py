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

"""In-memory LoRA tensors move to host memory once vLLM has activated them; the device check is patched for CPU."""

import types

import torch

import unsloth_zoo.vllm_lora_worker_manager as wm


def _adapter(lora_id):
    layer = types.SimpleNamespace(lora_a = torch.ones(4, 8), lora_b = torch.ones(8, 4))
    packed = types.SimpleNamespace(lora_a = [torch.ones(4, 8), None], lora_b = [torch.ones(8, 4), None])
    return types.SimpleNamespace(id = lora_id, loras = {"q_proj": layer, "qkv_proj": packed})


class _Manager:
    def __init__(self):
        self._registered_adapters = {}
        self.activated = []
        self.served = {}

    def add_adapter(self, lora):
        self._registered_adapters[lora.id] = lora
        return True

    def activate_adapter(self, lora_id):
        lora = self._registered_adapters[lora_id]
        self.served[lora_id] = {k: (l.lora_a, l.lora_b) for k, l in lora.loras.items()}
        self.activated.append(lora_id)
        return True


def _worker(monkeypatch, env):
    if env is None:
        monkeypatch.delenv("UNSLOTH_VLLM_LORA_HOST_OFFLOAD", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_VLLM_LORA_HOST_OFFLOAD", env)
    monkeypatch.setattr(wm, "_on_accelerator", lambda t: True, raising = False)  # pretend: on the GPU
    mgr = object.__new__(wm.WorkerLoRAManager)
    mgr._adapter_manager = _Manager()
    mgr.list_adapters = lambda: set(mgr._adapter_manager._registered_adapters)
    adapters = {}

    def load(request):
        adapters[request.adapter_id] = _adapter(request.adapter_id)
        return adapters[request.adapter_id]

    mgr._load_adapter = load
    return mgr, adapters


def _tensors(lora):
    out = []
    for layer in lora.loras.values():
        for value in (layer.lora_a, layer.lora_b):
            out.extend(value if isinstance(value, list) else [value])
    return [t for t in out if t is not None]


def test_activated_in_memory_adapter_moves_to_host(monkeypatch):
    mgr, adapters = _worker(monkeypatch, None)
    request = types.SimpleNamespace(adapter_id = 7, lora_int_id = 7)
    before = [id(t) for t in _tensors(_adapter(7))]
    mgr.add_adapter(request)
    lora = adapters[7]
    assert mgr._adapter_manager.activated == [7]
    served = mgr._adapter_manager.served[7]
    assert all(lora.loras[k].lora_a is not a for k, (a, b) in served.items() if not isinstance(a, list))
    assert lora.loras["qkv_proj"].lora_a[1] is None and lora.loras["qkv_proj"].lora_b[1] is None
    assert wm.LORA_HOST_OFFLOAD_STATS["bytes"] >= 4 * 4 * 8 * 4
    assert len(before) == len(_tensors(lora)) == 4


def test_kill_switch_keeps_the_adapter_on_its_device(monkeypatch):
    mgr, adapters = _worker(monkeypatch, "0")
    mgr.add_adapter(types.SimpleNamespace(adapter_id = 3, lora_int_id = 3))
    lora = adapters[3]
    served = mgr._adapter_manager.served[3]
    assert all(lora.loras[k].lora_a is a for k, (a, b) in served.items())


def test_already_active_adapter_is_not_walked_again(monkeypatch):
    # vLLM's LRU worker re-activates every requested adapter each scheduler step; activate_adapter returns False then.
    calls = []
    monkeypatch.setattr(wm, "_host_offload_lora_model", lambda lora_model: calls.append(lora_model) or 0)
    manager = types.SimpleNamespace(_registered_adapters = {5: _adapter(5)}, activate_adapter = lambda i: False)
    assert wm._activate_and_offload(manager, 5) is False
    assert calls == []
    manager.activate_adapter = lambda i: True
    assert wm._activate_and_offload(manager, 5) is True
    assert len(calls) == 1
