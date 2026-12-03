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

"""BlockSwap lifecycle on CPU: each grad-on forward keeps its own use of a block's weights, a second backward
through one graph is refused, and a non-reentrant checkpoint with a frozen input still ends the step."""

import contextlib
import importlib.util
import os

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_graph_uses_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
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


def _run(layers, x, checkpoint = None):
    for layer in layers:
        x = layer(x) if checkpoint is None else ckpt.checkpoint(layer, x, use_reentrant = checkpoint == "reentrant")
    return x


def _no_grad_pass(layers, x):
    # Fetches every block again (another slot user) between a forward and its backward.
    with torch.no_grad():
        _run(layers, x.detach())


def _grads(layers, x):
    return [x.grad] + [layer.a.grad for layer in layers]


def _two_graphs(swap):
    torch.manual_seed(0)
    layers = _layers().eval()
    sw = _swap(layers) if swap else None
    x, y = torch.randn(3, D, requires_grad = True), torch.randn(3, D, requires_grad = True)
    first = _run(layers, x).square().sum()
    _run(layers, y).square().sum().backward()
    for layer in layers:
        layer.a.grad = None
    _no_grad_pass(layers, x)
    first.backward()
    return _grads(layers, x), sw


def test_backward_of_one_graph_keeps_the_weights_another_live_graph_reads():
    ref, _ = _two_graphs(False)
    got, sw = _two_graphs(True)
    assert all(torch.equal(a, b) for a, b in zip(ref, got)), [float((a - b).abs().max()) for a, b in zip(ref, got)]
    assert not any(b.pending for b in sw.blocks)


def test_partial_backward_through_an_activation_keeps_the_weights():
    def run(swap):
        torch.manual_seed(0)
        layers = _layers().eval()
        if swap:
            _swap(layers)
        x = torch.randn(3, D, requires_grad = True)
        h = x
        for i, layer in enumerate(layers):
            h = layer(h)
            if i == 1:
                mid = h
        # The grad of layer 2's input: its input-grad hook fires, but no backward went through layer 2.
        torch.autograd.grad(mid.square().sum(), mid)
        _no_grad_pass(layers, x)
        h.square().sum().backward()
        return _grads(layers, x)

    assert all(torch.equal(a, b) for a, b in zip(run(False), run(True)))


def test_second_backward_through_one_graph_is_refused_not_wrong():
    torch.manual_seed(0)
    layers = _layers().eval()
    _swap(layers)
    x = torch.randn(3, D, requires_grad = True)
    loss = _run(layers, x).square().sum()
    loss.backward(retain_graph = True)
    _no_grad_pass(layers, x)
    with pytest.raises(RuntimeError, match = "retain_graph"):
        loss.backward()


def test_layer_called_twice_in_one_forward_stays_until_both_backwards():
    def run(swap):
        torch.manual_seed(0)
        layers = _layers().eval()
        sw = _swap(layers, slots = 3) if swap else None
        x = torch.randn(3, D, requires_grad = True)
        h = layers[0](x)
        h = layers[1](h)
        h = layers[0](h)   # weight shared across depth
        h.square().sum().backward()
        return _grads(layers[:2], x), sw

    ref, _ = run(False)
    got, sw = run(True)
    assert all(torch.equal(a, b) for a, b in zip(ref, got))
    assert not any(b.pending for b in sw.blocks)


# A reentrant checkpoint of an input that needs no grad gets no grad at all (no swap either): not covered.
@pytest.mark.parametrize("checkpoint, frozen_input", [
    ("non_reentrant", True), ("non_reentrant", False), ("reentrant", False),
], ids = ["non_reentrant-frozen_input", "non_reentrant-grad_input", "reentrant-grad_input"])
def test_checkpointed_steps_end_once_and_match_no_swap(checkpoint, frozen_input):
    def run(swap):
        torch.manual_seed(0)
        layers = _layers().train()
        sw = _swap(layers) if swap else None
        ends = []
        if sw is not None:
            end = sw._end_step
            sw._end_step = lambda: (ends.append(1), end())
        for _ in range(2):
            x = torch.randn(3, D, requires_grad = not frozen_input)
            _run(layers, x, checkpoint).square().sum().backward()
        return [layer.a.grad for layer in layers], sw, ends

    ref, _, _ = run(False)
    got, sw, ends = run(True)
    assert all(torch.equal(a, b) for a, b in zip(ref, got))
    # One step end per backward (it arms the next forward), and only block 0 (depth 1) stays resident.
    assert len(ends) == 2
    assert [b.resident for b in sw.blocks] == [True] + [False] * (N - 1)
    assert not any(b.pending for b in sw.blocks)


def test_frozen_input_checkpoint_backward_keeps_another_graphs_use():
    def run(swap):
        torch.manual_seed(0)
        layers = _layers().train()
        sw = _swap(layers) if swap else None
        x = torch.randn(3, D, requires_grad = True)
        first = _run(layers, x).square().sum()   # plain grad-on forward, its graph kept
        h = layers[0](torch.randn(3, D))
        for layer in layers[1:]:
            h = ckpt.checkpoint(layer, h.detach(), use_reentrant = False)
        h.square().sum().backward()
        for layer in layers:
            layer.a.grad = None
        first.backward()
        return _grads(layers, x), sw

    ref, _ = run(False)
    got, sw = run(True)
    assert all(torch.equal(a, b) for a, b in zip(ref, got))
    assert not any(b.pending for b in sw.blocks)
