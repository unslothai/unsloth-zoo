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

"""A pass between a grad-on forward and its backward (no-grad reference scoring, generate, fast decode) must not hand
a pending block's slot to another layer. Real _Block packing, slots and hooks on CPU with synchronous stream stand-ins."""

import contextlib
import gc
import importlib.util
import os

import pytest
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_pending_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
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


class _Layer(nn.Module):
    """Frozen swapped weight plus a small trainable adapter, like a LoRA'd projection."""

    def __init__(self, k):
        super().__init__()
        g = torch.Generator().manual_seed(k)
        self.w = nn.Linear(D, D, bias = False).requires_grad_(False)
        self.w.weight.copy_(torch.randn(D, D, generator = g) / D ** 0.5 + torch.eye(D))
        self.a = nn.Parameter(torch.randn(D, D, generator = g) * 0.1)
        self.use_adapter = True

    def forward(self, x):
        y = self.w(x)
        return y + x @ self.a if self.use_adapter else y


def _layers():
    return nn.ModuleList([_Layer(k) for k in range(N)])


def _swap(layers, slots = 2):
    """Every layer swapped, `slots` slots in the pool (the grad-on forward grows it as it needs)."""
    cpu = torch.device("cpu")
    sw = _mod.BlockSwap.__new__(_mod.BlockSwap)
    sw.blocks, sw.indices = [], list(range(len(layers)))
    sw.pos = {i: i for i in sw.indices}
    sw.depth, sw._grew = 1, False
    sw._input_hooked, sw._forward_task = [False] * len(layers), [-1] * len(layers)
    sw.handles = []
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


def _run(layers, x, adapter = True):
    for layer in layers:
        layer.use_adapter = adapter
    for layer in layers:
        x = layer(x)
    return x


def _grads(swap, between):
    torch.manual_seed(0)
    layers = _layers().eval()
    sw = _swap(layers) if swap else None
    x = torch.randn(3, D, requires_grad = True)
    loss = _run(layers, x).square().sum()
    between(layers, sw, x)
    loss.backward()
    out = [x.grad.clone()] + [layer.a.grad.clone() for layer in layers]
    return out, sw


def _reference_pass(layers, sw, x):
    # TRL DPO's reference log-probs: the same model, adapters disabled, no grad, before the policy's backward.
    with torch.no_grad():
        _run(layers, x.detach(), adapter = False)


def _decode_pass(layers, sw, x):
    # Fast decode walks the layers through enter / leave, bypassing the forward hooks.
    with torch.no_grad():
        for _ in range(2):
            for i in range(N):
                if sw is not None:
                    sw.enter(i)
                layers[i].w(x.detach()[:1])
                if sw is not None:
                    sw.leave(i)


@pytest.mark.parametrize("between", [_reference_pass, _decode_pass], ids = ["no_grad_reference", "fast_decode"])
def test_pass_before_backward_keeps_the_weights_backward_reads(between):
    ref, _ = _grads(False, between)
    got, sw = _grads(True, between)
    assert all(torch.equal(a, b) for a, b in zip(ref, got)), [float((a - b).abs().max()) for a, b in zip(ref, got)]
    # Backward released every block it owned; only the next forward's first block is fetched again.
    assert not any(b.pending for b in sw.blocks)
    assert [b.resident for b in sw.blocks] == [True] + [False] * (N - 1)


def test_uninterrupted_swap_matches_no_swap():
    nothing = lambda layers, sw, x: None
    ref, _ = _grads(False, nothing)
    got, sw = _grads(True, nothing)
    assert all(torch.equal(a, b) for a, b in zip(ref, got))
    assert not any(b.pending for b in sw.blocks) and not sw.__dict__.get("_uses")


def test_dropped_graph_frees_its_blocks_on_the_next_no_grad_pass():
    layers = _layers().eval()
    sw = _swap(layers)
    x = torch.randn(3, D, requires_grad = True)
    loss = _run(layers, x).square().sum()
    assert all(b.pending and b.resident for b in sw.blocks)
    slots = sum(len(v) for v in sw.free.values()) + sum(b.slot is not None for b in sw.blocks)
    # Still referenced: a later backward may come, so a borrowing pass keeps the blocks.
    _reference_pass(layers, sw, x)
    assert all(b.pending and b.resident for b in sw.blocks)
    del loss
    gc.collect()
    _reference_pass(layers, sw, x)
    assert not any(b.pending for b in sw.blocks)
    assert [b.resident for b in sw.blocks] == [True] + [False] * (N - 1)
    # Every slot went back to the pool: none leaks to the dropped graph, and the next step needs no new slot.
    assert len(sw.free[sw.blocks[0].sig]) + 1 == slots
    x2 = torch.randn(3, D, requires_grad = True)
    _run(layers, x2).square().sum().backward()
    assert sum(len(v) for v in sw.free.values()) + sum(b.slot is not None for b in sw.blocks) == slots


def test_reset_releases_pending_blocks():
    layers = _layers().eval()
    sw = _swap(layers)
    x = torch.randn(3, D, requires_grad = True)
    loss = _run(layers, x).square().sum()
    sw.reset()
    assert not any(b.pending for b in sw.blocks)
    assert [b.resident for b in sw.blocks] == [True] + [False] * (N - 1)
    del loss
