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

"""deferred_swapped_state_dict: state_dict() hands out meta stand-ins for disk-backed / compressed blocks instead of
reading each block to the host; resolve() reads the weight from the resident block, renamed child keys and tied
aliases included. Outside the scope state_dict() is unchanged."""

import importlib.util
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
_bs = _load("block_swap_deferred_state_dict_under_test", "block_swap.py")


class _Child(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d, d), requires_grad = False)

        def rename(module, state_dict, prefix, local_metadata):
            state_dict[prefix + "w_blocks"] = state_dict.pop(prefix + "w").data

        self._register_state_dict_hook(rename)


class _Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, d, bias = True)
        self.alias = self.w
        self.child = _Child(d)


class _Net(nn.Module):
    def __init__(self, n = 3, d = 8):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(d) for _ in range(n)])
        self.head = nn.Linear(d, d)


class _DiskBlock:
    def __init__(self, layer, compressed = False):
        self.params = list(dict.fromkeys(layer.parameters()))
        self.index = {id(p): k for k, p in enumerate(self.params)}
        self.saved = [p.detach().clone() for p in self.params]
        self.sig = tuple((tuple(p.shape), p.dtype, "cpu", 0) for p in self.params)
        self.empties = [torch.empty(0, dtype = p.dtype) for p in self.params]
        self.host, self.disk, self.reads = None, (None if compressed else object()), 0
        self._compressed = compressed
        self.slot = [torch.empty_like(t) for t in self.saved]
        self.evict()

    def compressed(self):
        return self._compressed

    def host_views(self, target = "cpu"):
        self.reads += 1
        return [t.clone() for t in self.saved]

    def fetch(self):
        self.reads += 1
        for p, s, t in zip(self.params, self.slot, self.saved):
            s.copy_(t)
            p.data = s
        self.resident = True

    def evict(self):
        for p, e in zip(self.params, self.empties):
            p.data = e
        self.resident = False


def _swap(net, compressed = False):
    sw = _bs.BlockSwap.__new__(_bs.BlockSwap)
    sw.blocks = [_DiskBlock(layer, compressed) for layer in net.layers]
    handles = [layer._register_state_dict_hook(sw._state_dict(i)) for i, layer in enumerate(net.layers)]
    return sw, handles


@pytest.mark.parametrize("compressed", [False, True])
def test_deferred_state_dict_reads_nothing_and_resolves_from_the_resident_block(compressed):
    torch.manual_seed(0)
    net = _Net()
    want = {k: v.clone() for k, v in net.state_dict().items()}
    assert {"layers.0.alias.weight", "layers.0.child.w_blocks"} <= set(want)
    sw, _ = _swap(net, compressed)
    with _bs.deferred_swapped_state_dict() as resolve:
        sd = net.state_dict(keep_vars = True)
    assert getattr(_bs._ADAPTER_SAVE, "deferred", None) is None
    assert list(sd) == list(want)
    assert sum(b.reads for b in sw.blocks) == 0
    for key, value in sd.items():
        if key.startswith("head."):
            assert resolve(value) is None and torch.equal(value, want[key])
            continue
        assert value.is_meta and value.shape == want[key].shape and value.dtype == want[key].dtype, key
        with pytest.raises(RuntimeError, match = "resident"):
            resolve(value)
    for i, b in enumerate(sw.blocks):
        b.fetch()
        for key, value in sd.items():
            if key.startswith(f"layers.{i}."):
                got = resolve(value)
                assert type(got) is torch.Tensor and torch.equal(got, want[key]), key
        b.evict()
    assert sum(b.reads for b in sw.blocks) == len(sw.blocks)


def test_plain_state_dict_still_reads_the_host_copy():
    torch.manual_seed(0)
    net = _Net()
    want = {k: v.clone() for k, v in net.state_dict().items()}
    sw, _ = _swap(net)
    sd = net.state_dict()
    assert all(not v.is_meta and torch.equal(v, want[k]) for k, v in sd.items())
    assert all(b.reads >= 1 for b in sw.blocks)


def test_scope_is_restored_after_an_exception():
    net = _Net()
    _swap(net)
    with pytest.raises(ValueError):
        with _bs.deferred_swapped_state_dict():
            raise ValueError("boom")
    assert getattr(_bs._ADAPTER_SAVE, "deferred", None) is None
    assert all(not v.is_meta for v in net.state_dict().values())


def test_adapter_save_placeholders_win_inside_the_scope():
    net = _Net()
    sw, _ = _swap(net)
    left = set()
    _bs._ADAPTER_SAVE.left = left
    try:
        with _bs.deferred_swapped_state_dict():
            sd = net.state_dict(keep_vars = True)
    finally:
        _bs._ADAPTER_SAVE.left = None
    assert left and all(not v.is_meta for v in sd.values())


_cuda = pytest.mark.skipif(not torch.cuda.is_available() or not sys.platform.startswith("linux"),
                           reason = "needs a CUDA / ROCm GPU on Linux")


@pytest.fixture
def _restore_peft():
    # BlockSwap() wraps peft's get_peft_model_state_dict with this module copy's flag: undo it for later tests.
    saved = [(m, m.get_peft_model_state_dict) for n, m in list(sys.modules.items())
             if (n == "peft" or n.startswith("peft.")) and hasattr(m, "get_peft_model_state_dict")]
    yield
    for m, f in saved:
        m.get_peft_model_state_dict = f


@_cuda
@pytest.mark.parametrize("tier", ["disk", "compress"])
def test_real_tiers_deferred_state_dict(monkeypatch, tmp_path, tier, _restore_peft):
    bs = _bs
    disk = bs._disk()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_BLOCK_SWAP_COMPRESS", "1" if tier == "compress" else "auto")
    disk._SPILL[:] = []
    torch.manual_seed(0)
    net = _Net(6, 512).to(torch.bfloat16).cuda()
    for p in net.parameters():
        p.requires_grad_(False)
    want = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    layers = net.layers
    if tier == "disk":
        per = bs._Block(layers[1], {}, torch.device("cuda", torch.cuda.current_device())).nbytes()
        monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", str(2 * disk.staging_slot_bytes(per) + 2 * per + 1024))
    counts = {"disk_views": 0, "_region_on": 0}
    for meth in counts:
        orig = getattr(bs._Block, meth)

        def wrap(self, *a, _o = orig, _m = meth, **k):
            counts[_m] += 1
            return _o(self, *a, **k)
        monkeypatch.setattr(bs._Block, meth, wrap)
    sw = bs.BlockSwap(layers, [1, 2, 3, 4, 5], prefetch_depth = 1, device = "cuda")
    try:
        if tier == "disk":
            assert sw.stats()["disk_layers"] >= 3
        elif not sw.compression_stats().get("layers"):
            pytest.skip(reason = "compressed host tier requires a usable codec and pinned host memory")
        torch.cuda.synchronize()
        counts = dict.fromkeys(counts, 0)
        with bs.deferred_swapped_state_dict() as resolve:
            sd = net.state_dict(keep_vars = True)
        assert counts["disk_views"] + counts["_region_on"] == 0, counts
        assert list(sd) == list(want)
        stand_ins = [k for k, v in sd.items() if v.is_meta]
        assert stand_ins
        for i, layer in enumerate(layers):
            with bs.swapped_weights_resident(layer):
                for key, value in sd.items():
                    if key.startswith(f"layers.{i}."):
                        got = resolve(value)
                        got = value if got is None else got
                        assert torch.equal(got.detach().cpu(), want[key]), key
        # A plain state_dict() still hands out host copies.
        plain = net.state_dict()
        assert all(torch.equal(plain[k].detach().cpu(), want[k]) for k in want)
    finally:
        sw.remove()
        disk._SPILL[:] = []
