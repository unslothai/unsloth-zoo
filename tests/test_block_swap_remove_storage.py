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

"""BlockSwap.remove() on CPU: a block still resident in a pool slot gets its weights back on their own storage,
so torch.save and safetensors can write the restored model (merged_4bit save after remove_block_swaps)."""

import contextlib
import importlib.util
import io
import os

import pytest
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_remove_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

N, D = 5, 8


class _Fence:
    def wait_stream(self, stream): pass
    def wait_event(self, event): pass
    def record(self, stream = None): pass
    def query(self): return True
    def synchronize(self): pass


@pytest.fixture(autouse = True)
def _cpu_streams(monkeypatch):
    monkeypatch.setattr(_mod, "_TIMING", False)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _Fence())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Fence())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)


class _Layer(nn.Module):
    def __init__(self, k):
        super().__init__()
        g = torch.Generator().manual_seed(k)
        self.w = nn.Linear(D, D, bias = False).requires_grad_(False)
        self.w.weight.copy_(torch.randn(D, D, generator = g) / D ** 0.5 + torch.eye(D))
        # A second frozen weight of another dtype: the slot is one uint8 arena viewed as several dtypes.
        self.n = nn.Parameter(torch.ones(D, dtype = torch.bfloat16), requires_grad = False)
        self.a = nn.Parameter(torch.randn(D, D, generator = g) * 0.1)

    def forward(self, x):
        return self.w(x) * self.n.float() + x @ self.a


def _layers():
    return nn.ModuleList([_Layer(k) for k in range(N)])


def _swap(layers, slots = 2):
    cpu = torch.device("cpu")
    sw = _mod.BlockSwap.__new__(_mod.BlockSwap)
    sw.blocks, sw.indices = [], list(range(len(layers)))
    sw.pos = {i: i for i in sw.indices}
    sw.depth, sw._grew = 1, False
    sw._input_hooked, sw._forward_task = [False] * len(layers), [-1] * len(layers)
    sw.handles, sw.streams = [], {}
    for i, layer in enumerate(layers):
        block = _mod._Block(layer, {cpu: _Fence()}, cpu)
        block.pack({cpu: torch.empty(block.sizes[cpu], dtype = torch.uint8)})
        sw.blocks.append(block)
        sw.handles.append(layer.register_forward_pre_hook(sw._pre(i), with_kwargs = True))
        sw.handles.append(layer.register_forward_hook(sw._post(i)))
    key = sw.blocks[0].sig
    sw.free = {key: [sw._new_slot(key) for _ in range(slots)]}
    for block in sw.blocks:
        sw._release(block)
    sw._arm(forward = True)
    return sw


def _run(layers, x):
    for layer in layers:
        x = layer(x)
    return x


def test_remove_gives_resident_weights_their_own_storage():
    torch.manual_seed(0)
    layers = _layers().train()
    ref = {k: v.clone() for k, v in layers.state_dict().items()}
    sw = _swap(layers)
    x = torch.randn(3, D, requires_grad = True)
    _run(layers, x).sum().backward()
    assert sw.blocks[0].resident and sw.blocks[0].slot is not None
    sw.remove()
    for layer in layers:
        # Each weight on its own storage, not a view into the pool's uint8 arena.
        assert layer.w.weight.untyped_storage().nbytes() == layer.w.weight.nbytes
        assert layer.n.untyped_storage().nbytes() == layer.n.nbytes
    state = layers.state_dict()
    assert all(torch.equal(state[k], v) for k, v in ref.items())
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    loaded = torch.load(buf)
    assert all(torch.equal(loaded[k], v) for k, v in ref.items())
    st = pytest.importorskip("safetensors.torch")
    assert all(torch.equal(st.load(st.save(state))[k], v) for k, v in ref.items())


def test_remove_keeps_slot_views_when_the_copy_does_not_fit(monkeypatch):
    layers = _layers().train()
    ref = {k: v.clone() for k, v in layers.state_dict().items()}
    sw = _swap(layers)
    _run(layers, torch.randn(3, D, requires_grad = True)).sum().backward()
    block = sw.blocks[0]
    assert block.resident and block.slot is not None
    before = [p.data.data_ptr() for p in block.params]

    def oom(self, *a, **k):
        raise torch.cuda.OutOfMemoryError("no room")

    monkeypatch.setattr(torch.Tensor, "clone", oom)
    sw.remove()
    monkeypatch.undo()
    assert [p.data.data_ptr() for p in block.params] == before
    assert all(torch.equal(layers.state_dict()[k], v) for k, v in ref.items())
