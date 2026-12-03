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

"""offload_layers state_dict / load_state_dict / export reads against the host copy, on CPU: real _Block.pack into one
shared host arena and the real hooks, with the CUDA-only parts (streams, events, slots) left out."""

import importlib.util
import io
import os
import sys

import pytest
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, "unsloth_zoo", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.modules.setdefault("unsloth_zoo.block_swap_disk", _load("unsloth_zoo.block_swap_disk", "block_swap_disk.py"))
sys.modules.setdefault("unsloth_zoo.block_swap_codec", _load("unsloth_zoo.block_swap_codec", "block_swap_codec.py"))
_bs = _load("block_swap_state_io_under_test", "block_swap.py")
_CPU = torch.device("cpu")


class _Proj(nn.Module):
    def __init__(self):
        super().__init__()
        # A packed weight (NF4 / packed GGUF bytes) beside a floating bias.
        self.weight = nn.Parameter(torch.randint(0, 255, (64,), dtype = torch.uint8), requires_grad = False)
        self.bias = nn.Parameter(torch.randn(8, dtype = torch.bfloat16), requires_grad = False)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = _Proj()
        self.norm = nn.Parameter(torch.randn(4, dtype = torch.bfloat16), requires_grad = False)


def _block(layer, arena, used):
    b = _bs._Block.__new__(_bs._Block)
    b.params = [p for _, p in _bs._swappable(layer)]
    b.index = {id(p): k for k, p in enumerate(b.params)}
    b.devices = [_CPU] * len(b.params)
    b.layout, b.sizes = _bs._slot_layout(b.params, b.devices, {k for k, p in enumerate(b.params) if _bs._stays_in_ram(p)})
    b.sig = tuple((tuple(p.shape), p.dtype, d, off) for p, d, off in zip(b.params, b.devices, b.layout))
    b.host, b.codec, b.disk, b.disk_state, b.slot, b.pending, b.events = [], {}, None, 0, None, False, {}
    b.empties = [torch.empty(0, dtype = p.dtype) for p in b.params]
    b.pack({_CPU: arena[used:used + b.sizes[_CPU]]})
    b.resident = True
    return b, used + b.sizes[_CPU]


def _swapped(n = 2, seed = 0):
    """n layers packed back to back into one host arena (as _pack_registered does), hooks installed as BlockSwap does."""
    torch.manual_seed(seed)
    layers = nn.ModuleList([_Layer() for _ in range(n)])
    ref = {k: v.clone() for k, v in layers.state_dict().items()}
    sw = _bs.BlockSwap.__new__(_bs.BlockSwap)
    sw.blocks, sw.handles = [], []
    arena, used = torch.zeros(1 << 16, dtype = torch.uint8), 0
    for i, layer in enumerate(layers):
        b, used = _block(layer, arena, used)
        sw.blocks.append(b)
        sw._hook_state(i, layer)
    return layers, sw, ref


def _evict(b):
    for p, e in zip(b.params, b.empties):
        p.data = e
    b.resident = False


def _refetch(b):
    # What a fetch does: the host copy into a fresh slot, the weights rebound to it.
    for p, h in zip(b.params, b.host):
        p.data = h.clone()
    b.resident = True


def _perturbed(ref):
    return {k: (v + 1 if v.is_floating_point() else v ^ 1) for k, v in ref.items()}


def test_torch_save_round_trips_blocks_mixing_dtypes_in_one_arena():
    layers, sw, ref = _swapped()
    for b in sw.blocks:
        _evict(b)
    sd = layers.state_dict()
    buf = io.BytesIO()
    torch.save(sd, buf)
    buf.seek(0)
    back = torch.load(buf)
    assert set(back) == set(ref)
    for k, v in ref.items():
        assert back[k].dtype == v.dtype and torch.equal(back[k], v), k
    # No copy: the exported tensors still read the host arena.
    for i, b in enumerate(sw.blocks):
        assert sd[f"{i}.proj.weight"].data_ptr() == b.host[b.index[id(layers[i].proj.weight)]].data_ptr()


def test_torch_save_of_one_swapped_weight_writes_only_its_bytes():
    layers, sw, _ = _swapped()
    for b in sw.blocks:
        _evict(b)
    buf = io.BytesIO()
    torch.save({"norm": layers.state_dict()["1.norm"]}, buf)
    # Not the whole 64 KiB arena the view lives in.
    assert buf.getbuffer().nbytes < 4096


def test_state_dict_keeps_aliases_of_one_weight_identical():
    layers, sw, _ = _swapped(1)
    layers[0].alias = layers[0].proj
    sd = layers.state_dict(keep_vars = True)
    assert sd["0.alias.weight"] is sd["0.proj.weight"]


def test_safetensors_save_of_the_state_dict_round_trips():
    from safetensors.torch import load, save
    layers, sw, ref = _swapped()
    for b in sw.blocks:
        _evict(b)
    back = load(save(dict(layers.state_dict())))
    for k, v in ref.items():
        assert torch.equal(back[k], v), k


def test_partial_load_into_a_resident_block_reaches_the_host_copy():
    layers, sw, ref = _swapped()
    b = sw.blocks[0]
    new = torch.full((4,), 19.0, dtype = torch.bfloat16)
    layers.load_state_dict({"0.norm": new}, strict = False)
    assert torch.equal(layers[0].norm, new)
    assert torch.equal(layers.state_dict()["0.norm"], new)
    _evict(b)
    _refetch(b)
    assert torch.equal(layers[0].norm, new)


def test_full_load_into_evicted_blocks_updates_every_weight():
    layers, sw, ref = _swapped()
    for b in sw.blocks:
        _evict(b)
    params = [id(p) for p in layers.parameters()]
    new = _perturbed(ref)
    layers.load_state_dict(new)
    # Still the swapped parameters, still evicted.
    assert [id(p) for p in layers.parameters()] == params
    assert all(p.numel() == 0 for p in layers.parameters())
    sd = layers.state_dict()
    for k, v in new.items():
        assert torch.equal(sd[k], v), k
    for b in sw.blocks:
        _refetch(b)
    for k, v in new.items():
        assert torch.equal(layers.get_parameter(k), v), k


def test_loading_one_wrapped_submodule_directly_updates_the_host_copy():
    layers, sw, ref = _swapped()
    _evict(sw.blocks[1])
    new = torch.full((8,), 3.0, dtype = torch.bfloat16)
    layers[1].proj.load_state_dict({"weight": ref["1.proj.weight"], "bias": new})
    assert torch.equal(layers.state_dict()["1.proj.bias"], new)


def test_assign_load_keeps_the_swapped_parameter():
    layers, sw, ref = _swapped()
    _evict(sw.blocks[0])
    before = layers[0].norm
    new = _perturbed(ref)
    layers.load_state_dict(new, assign = True)
    assert layers[0].norm is before
    assert torch.equal(layers.state_dict()["0.norm"], new["0.norm"])


def test_wrong_shape_is_reported_against_the_real_shape():
    layers, sw, _ = _swapped()
    for b in sw.blocks:
        _evict(b)
    with pytest.raises(RuntimeError, match = r"0\.norm.*torch\.Size\(\[5\]\).*torch\.Size\(\[4\]\)"):
        layers.load_state_dict({"0.norm": torch.zeros(5, dtype = torch.bfloat16)}, strict = False)


class _Stored:
    """A block kept compressed (or on disk): no raw host copy, weights read back through host_views."""

    def __init__(self, b, disk):
        self.__dict__.update({k: getattr(b, k) for k in ("params", "index", "sig", "empties", "resident")})
        self.saved = [h.clone() for h in b.host]
        self.host, self.disk, self.events = [], (object() if disk else None), {}

    def compressed(self):
        return self.disk is None

    def host_views(self):
        return [t.clone() for t in self.saved]


@pytest.mark.parametrize("disk", [False, True])
def test_load_into_a_compressed_or_disk_block_refuses_a_change_but_takes_the_same_weights(disk):
    layers, sw, ref = _swapped()
    _evict(sw.blocks[0])
    sw.blocks[0] = _Stored(sw.blocks[0], disk)
    layers.load_state_dict(ref)
    with pytest.raises(RuntimeError, match = "offload_layers keeps 0.norm " + ("on disk" if disk else "compressed")):
        layers.load_state_dict(_perturbed(ref))


class _Fetchable:
    def __init__(self, params, resident):
        self.params, self.resident, self.fetched, self.released = params, resident, 0, 0

    def wait(self):
        pass


def _controller(blocks):
    sw = _bs.BlockSwap.__new__(_bs.BlockSwap)
    sw.blocks = blocks

    def fetch(b, steal = False):
        b.fetched += not b.resident
        b.resident = True

    def release(b):
        b.released += 1
        b.resident = False
    sw._fetch, sw._release = fetch, release
    _bs._LIVE_SWAPS.add(sw)
    return sw


def test_export_reads_fetch_only_the_block_holding_the_module_then_release_it():
    lin, other = nn.Linear(4, 4), nn.Linear(4, 4)
    mine, theirs = _Fetchable([lin.weight], False), _Fetchable([other.weight], False)
    sw = _controller([theirs, mine])
    try:
        with _bs.swapped_weights_resident(lin):
            assert mine.resident and not theirs.resident
        assert (mine.fetched, mine.released, mine.resident) == (1, 1, False)
        assert theirs.fetched == 0 and theirs.released == 0
        # A block already resident (the running layer) is left resident.
        mine.resident = True
        with _bs.swapped_weights_resident(lin):
            pass
        assert mine.resident and mine.released == 1
    finally:
        _bs._LIVE_SWAPS.discard(sw)


def test_remove_block_swaps_removes_only_controllers_holding_the_model():
    model, unrelated = nn.Sequential(nn.Linear(4, 4)), nn.Linear(4, 4)
    a, b = _controller([_Fetchable([model[0].weight], False)]), _controller([_Fetchable([unrelated.weight], False)])
    removed = []
    a.remove, b.remove = (lambda: removed.append("a")), (lambda: removed.append("b"))
    try:
        assert _bs.remove_block_swaps(model) == 1
        assert removed == ["a"]
    finally:
        _bs._LIVE_SWAPS.discard(a)
        _bs._LIVE_SWAPS.discard(b)
