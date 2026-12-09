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

"""A swapped layer whose child renames a weight in its own state_dict hook (DeepSeek-V4.1's MXFP4 experts save
gate_up_proj as gate_up_blocks + gate_up_scales): the renamed key still gets the host copy, not the evicted
placeholder or a reused slot view, and the saved dict loads back. CPU only."""

import contextlib
import importlib.util
import io
import os

import pytest
import torch
import torch.nn as nn

mx = pytest.importorskip("unsloth_zoo.mxfp4_dequant")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_HERE, "unsloth_zoo", "block_swap.py")
_spec = importlib.util.spec_from_file_location("block_swap_renamed_state_under_test", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

E, I, H = 2, 32, 64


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


# Same as unsloth/models/deepseek_v41/packed_experts.py.
def _save_hook(module, state_dict, prefix, local_metadata):
    for name in ("gate_up", "down"):
        param = module._parameters.get(f"{name}_proj")
        if getattr(param, "mxfp4_scales", None) is None:
            continue
        state_dict.pop(prefix + f"{name}_proj", None)
        state_dict[prefix + f"{name}_blocks"] = param.data
        state_dict[prefix + f"{name}_scales"] = param.mxfp4_scales
    return state_dict


def _load_pre_hook(module, state_dict, prefix, *args):
    for name in ("gate_up", "down"):
        param = module._parameters.get(f"{name}_proj")
        blocks, scales = prefix + f"{name}_blocks", prefix + f"{name}_scales"
        if getattr(param, "mxfp4_scales", None) is None or blocks not in state_dict or scales not in state_dict:
            continue
        state_dict[prefix + f"{name}_proj"] = mx.Mxfp4ExpertParam(
            state_dict.pop(blocks), mxfp4_scales = state_dict.pop(scales), mxfp4_transposed = False,
            mxfp4_dtype = param.mxfp4_dtype)


def _stack(g, n, k):
    return mx.Mxfp4ExpertParam(
        torch.randint(0, 255, (E, n, k // 32, 16), dtype = torch.uint8, generator = g),
        mxfp4_scales = torch.randint(100, 140, (E, n, k // 32), dtype = torch.uint8, generator = g),
        mxfp4_transposed = False)


class _Experts(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.gate_up_proj = _stack(g, 2 * I, H)
        self.down_proj = _stack(g, H, I)
        self._register_state_dict_hook(_save_hook)
        self._register_load_state_dict_pre_hook(_load_pre_hook, with_module = True)


class _Layer(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.experts = _Experts(seed)
        self.norm = nn.Parameter(torch.ones(H) + seed, requires_grad = False)

    def forward(self, x):
        return x * self.norm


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


def _run(layers):
    with torch.no_grad():
        x = torch.randn(3, H)
        for layer in layers:
            x = layer(x)


def test_renamed_key_of_a_swapped_weight_saves_the_host_copy_and_loads_back():
    print("block_swap under test:", _mod.__file__)
    ref, layers = _model(0), _model(0)
    _swap(layers)
    assert layers[1].experts.gate_up_proj.numel() == 0
    state = layers.state_dict()
    # Cycling the layers reuses the slots: a saved slot view would change under the caller.
    _run(layers)
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    back = torch.load(buf, weights_only = False)
    want = ref.state_dict()
    assert set(back) == set(want)
    bad = [k for k, v in want.items() if back[k].shape != v.shape or not torch.equal(back[k], v)]
    assert not bad, bad

    other = _model(10)
    _swap(other)
    other.load_state_dict(back, strict = True)
    got = other.state_dict()
    bad = [k for k, v in want.items() if not torch.equal(got[k], v)]
    assert not bad, bad
