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

"""state_dict / load_state_dict of packed expert stacks (NVFP4 / MXFP8 / MXFP4 style: codes + scales on the
Parameter) that BlockSwap keeps in host memory, on CPU: the scales travel with the bytes both ways."""

import contextlib
import importlib.util
import io
import os

import pytest
import torch
import torch.nn as nn

pe = pytest.importorskip("unsloth_zoo.packed_experts")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_packed_state_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

E, R, K, D = 2, 8, 8, 8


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


class _ToyStack(pe._PackedExpertParam):
    packed_format = "toy_state_io"

    def packed_dims(self):
        return tuple(self.data.shape)

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts, out = None):
        return (codes.view(torch.int8).to(torch.float32) * scales[..., None]).to(dtype)


def _stack(seed, rows = R):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(-127, 128, (E, rows, K), dtype = torch.int8, generator = g).view(torch.uint8)
    return _ToyStack(codes, packed_scales = torch.rand((E, rows), generator = g) * 0.01 + 0.001)


class _Layer(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.experts = nn.Module()
        self.experts.w = _stack(seed)
        self.norm = nn.Parameter(torch.ones(D) + seed, requires_grad = False)

    def forward(self, x):
        dense = self.experts.w.dequantize_experts(0, E, torch.float32)
        return (x @ dense[0].T + x @ dense[1].T) * self.norm


def _model(seed):
    return nn.ModuleList([_Layer(seed + k) for k in range(3)])


def _swap(layers):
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
        sw._hook_state(i, layer)
    key = sw.blocks[0].sig
    sw.free = {key: [sw._new_slot(key) for _ in range(2)]}
    for block in sw.blocks:
        sw._release(block)
    sw._arm(forward = True)
    return sw


def _out(layers, x):
    with torch.no_grad():
        for layer in layers:
            x = layer(x)
    return x


def test_state_dict_of_a_swapped_stack_keeps_its_scales():
    ref = _model(0)
    layers = _model(0)
    _swap(layers)
    state = layers.state_dict()
    for k, v in ref.state_dict().items():
        assert torch.equal(state[k], v)
        if isinstance(v, _ToyStack):
            assert type(state[k]) is _ToyStack
            assert torch.equal(state[k].packed_scales, v.packed_scales)
    # Round trip through torch.save keeps the stack type and its scales.
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    back = torch.load(buf, weights_only = False)
    assert torch.equal(back["0.experts.w"].packed_scales, ref[0].experts.w.packed_scales)


def test_load_into_a_swapped_stack_takes_the_source_scales():
    src, layers = _model(10), _model(0)
    _swap(layers)
    x = torch.randn(3, D)
    assert not torch.equal(_out(layers, x), _out(src, x))
    layers.load_state_dict(src.state_dict())
    assert torch.equal(_out(layers, x), _out(src, x))
    for a, b in zip(layers, src):
        assert torch.equal(a.experts.w.packed_scales, b.experts.w.packed_scales)


def test_load_of_bare_bytes_into_a_swapped_stack_is_refused_and_leaves_the_stacks_alone():
    src, layers = _model(10), _model(0)
    sw = _swap(layers)
    stacks = lambda: [b.host[b.index[id(l.experts.w)]].clone() for b, l in zip(sw.blocks, layers)]
    host = stacks()
    scales = [l.experts.w.packed_scales.clone() for l in layers]
    state = {k: (v.detach().clone().as_subclass(torch.Tensor) if isinstance(v, _ToyStack) else v)
             for k, v in src.state_dict().items()}
    with pytest.raises(RuntimeError, match = "scales would be left stale"):
        layers.load_state_dict(state)
    assert all(torch.equal(a, b) for a, b in zip(host, stacks()))
    # The norms (plain weights) did load; the stacks kept their bytes and their scales.
    assert all(torch.equal(l.experts.w.packed_scales, s) for l, s in zip(layers, scales))


@pytest.mark.parametrize("layout", [{"packed_transposed": True}, {"packed_global_mode": "multiply"}],
                         ids = ["transposed", "global_mode"])
def test_load_of_another_scale_layout_is_refused_and_leaves_that_stack_alone(layout):
    layers = _model(0)
    sw = _swap(layers)
    k = sw.blocks[0].index[id(layers[0].experts.w)]
    bytes0, scales0 = sw.blocks[0].host[k].clone(), layers[0].experts.w.packed_scales.clone()
    bad = _model(10)
    w = bad[0].experts.w
    bad[0].experts.w = _ToyStack(w.data.clone(), packed_scales = w.packed_scales.clone(), **layout)
    with pytest.raises(RuntimeError, match = "different layouts"):
        layers.load_state_dict(bad.state_dict())
    assert torch.equal(sw.blocks[0].host[k], bytes0)
    assert torch.equal(layers[0].experts.w.packed_scales, scales0)


def test_rejected_load_into_a_resident_stack_leaves_it_alone():
    # The stack's own copy_ ignores scale dtype: torch's default copy must not run after the hook refuses.
    layers = _model(0)
    sw = _swap(layers)
    sw.enter(0)
    w = layers[0].experts.w
    assert w.data.dim() == 3
    bytes0, scales0 = w.data.clone(), w.packed_scales.clone()
    bad = _model(10)
    b = bad[0].experts.w
    bad[0].experts.w = _ToyStack(b.data.clone(), packed_scales = b.packed_scales.double())
    with pytest.raises(RuntimeError, match = "different layouts"):
        layers.load_state_dict(bad.state_dict())
    assert torch.equal(w.data, bytes0)
    assert w.packed_scales.dtype == torch.float32 and torch.equal(w.packed_scales, scales0)
