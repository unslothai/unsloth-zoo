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
"""BlockSwap.extend: swap more layers in place, the swapped ones staying in host RAM. Runs on the CPU with a stand-in for
torch.cuda's streams and events, and on the card when there is one."""

import contextlib
import importlib.util
import os
import types

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_extend_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
BlockSwap = _mod.BlockSwap
DIM, LAYERS = 32, 8


class _Anything:
    def __init__(self, *args, **kwargs):
        pass

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0

    def __getattr__(self, name):
        return lambda *a, **k: None


@pytest.fixture
def device(monkeypatch):
    # A busy runner can have less free RAM than the reserve, which refuses any offload.
    monkeypatch.setattr(_mod, "_host_memory", lambda: (64 << 30, 32 << 30))
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
    for name in ("Stream", "Event", "current_stream", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, _Anything)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 0)
    return torch.device("cpu")


class _Layer(nn.Module):
    def __init__(self, dim, wide = 1):
        super().__init__()
        self.base = nn.Linear(dim, dim * wide, bias = False).requires_grad_(False)
        self.down = nn.Linear(dim * wide, dim, bias = False).requires_grad_(False)
        self.lora = nn.Linear(dim, dim, bias = False)

    def forward(self, x):
        return x + torch.tanh(self.down(self.base(x))) + self.lora(x)


def _layers(device, wide = (1,)):
    torch.manual_seed(0)
    return nn.ModuleList([_Layer(DIM, wide[i % len(wide)]) for i in range(LAYERS)]).to(device)


def _step(layers, device):
    torch.manual_seed(1)
    x = torch.randn(4, DIM, device = device, requires_grad = True)
    for layer in layers:
        layer.lora.weight.grad = None
    h = x
    for layer in layers:
        h = cp.checkpoint(layer, h, use_reentrant = False)
    h.square().sum().backward()
    return [h.detach().clone(), x.grad.clone()] + [layer.lora.weight.grad.clone() for layer in layers]


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("depth", [1, 2, "auto"])
@pytest.mark.parametrize("wide", [(1,), (1, 2)])
def test_a_grown_swap_trains_like_one_built_that_size(device, depth, wide):
    layers = _layers(device, wide)
    want = _step(layers, device)
    state = {k: v.clone() for k, v in layers.state_dict().items()}
    swap = BlockSwap(layers, [3, 7], prefetch_depth = depth, device = device)
    assert _same(want, _step(layers, device))
    host = [b.host_buf[device].data_ptr() for b in swap.blocks]
    assert swap.extend(layers, [5, 1, 3, 0]) == [0, 1, 5]
    assert swap.indices == [0, 1, 3, 5, 7] and swap.start == 0
    assert [b.host_buf[device].data_ptr() for li, b in zip(swap.indices, swap.blocks) if li in (3, 7)] == host
    for _ in range(2):
        assert _same(want, _step(layers, device))
    # A swapped layer's entries come from its host copy, so on a card they are CPU tensors.
    assert _same([v.cpu() for v in state.values()], [v.cpu() for v in layers.state_dict().values()])
    fresh_layers = _layers(device, wide)
    fresh = BlockSwap(fresh_layers, [0, 1, 3, 5, 7], prefetch_depth = depth, device = device)
    # "auto" adds GPU slots once it has timed real steps, which only `swap` has run: compare the size per slot.
    assert swap.pool_bytes() * (fresh.depth + 1) == fresh.pool_bytes() * (swap.depth + 1)
    assert swap.ram_bytes() == fresh.ram_bytes()
    assert len(swap.handles) == len(fresh.handles)
    fresh.remove()
    swap.remove()
    assert _same(want, _step(layers, device))
    assert not any(layer._forward_pre_hooks or layer._forward_hooks for layer in layers)


def test_nothing_happens_without_a_new_layer(device):
    layers = _layers(device)
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    before, handles = list(swap.blocks), list(swap.handles)
    assert swap.extend(layers, [3]) == [] and swap.blocks == before and swap.handles == handles
    swap._disk_tier = object()
    assert swap.extend(layers, [1]) == [] and swap.more_layers(layers, 1 << 40, {device: 0}) == ([], {device: 0})
    swap._disk_tier = None
    swap.remove()
    assert not swap.can_extend()


def test_a_grown_swap_stays_under_the_host_limit(device, monkeypatch):
    layers = _layers(device)
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    layer = swap.blocks[0].nbytes()
    monkeypatch.setattr(_mod._disk(), "host_limit_bytes", lambda: 3 * layer)
    with pytest.raises(ValueError, match = "UNSLOTH_OFFLOAD_HOST_LIMIT"):
        swap.extend(layers, [1, 5])
    assert swap.extend(layers, [1]) == [1] and swap.ram_bytes() == 3 * layer
    swap.remove()


@pytest.mark.parametrize("where", ["check", "pack", "pool"])
def test_a_failed_growth_leaves_the_old_swap_working(device, monkeypatch, where):
    layers = _layers(device)
    want = _step(layers, device)
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    ptrs, handles, pool = [layers[i].base.weight.data_ptr() for i in (1, 5)], list(swap.handles), swap.pool_bytes()
    if where == "pool":
        make, made = BlockSwap._new_slot, []

        def new_slot(self, sig):
            made.append(sig)
            if len(made) == 2:
                raise ValueError("no host RAM")
            return make(self, sig)
        monkeypatch.setattr(BlockSwap, "_new_slot", new_slot)
    elif where == "check":
        def refuse(*args, **kwargs):
            raise ValueError("no host RAM")
        monkeypatch.setattr(_mod, "_check_host_fit", refuse)
    else:
        real, seen = _mod._Block.pack, []

        def pack(self, regions):
            seen.append(self)
            if len(seen) == 2:
                raise ValueError("no host RAM")
            return real(self, regions)
        monkeypatch.setattr(_mod._Block, "pack", pack)
    with pytest.raises(ValueError, match = "no host RAM"):
        swap.extend(layers, [1, 5])
    assert swap.indices == [3, 7] and swap.pinned_bytes <= swap.ram_bytes()
    assert swap.handles == handles and swap.pool_bytes() == pool
    if where == "check":
        assert ptrs == [layers[i].base.weight.data_ptr() for i in (1, 5)]
    assert _same(want, _step(layers, device))
    swap.remove()
    assert _same(want, _step(layers, device))


def _plan(swapped, free, reserve, n = 12, depth = 1, cards = None):
    """more_layers on fake layers of 100 bytes; `cards`: the card of each layer."""
    def layer(i):
        p = types.SimpleNamespace(device = torch.device("cuda", (cards or [0] * n)[i]), nbytes = 100, shape = (100,),
                                  dtype = torch.uint8, requires_grad = False)
        return types.SimpleNamespace(modules = lambda: [], named_parameters = lambda recurse = True: [("w", p)])
    swap = BlockSwap.__new__(BlockSwap)
    swap.depth, swap.indices, swap.pos = depth, swapped, {li: k for k, li in enumerate(swapped)}
    swap._compress, swap._disk_tier = False, None
    swap.blocks = [
        types.SimpleNamespace(home = torch.device("cuda", (cards or [0] * n)[i]), nbytes = lambda: 100, disk = None,
                              sig = (((100,), torch.uint8, None, 0),), compressed = lambda: False, in_vram = lambda: False)
        for i in swapped
    ]
    return swap.more_layers([layer(i) for i in range(n)], reserve, free)


def test_more_layers_takes_only_the_shortfall():
    card = torch.device("cuda", 0)
    assert _plan([3, 7, 11], {card: 500}, 500) == ([], {card: 500})
    picks, room = _plan([3, 7, 11], {card: 500}, 700)
    assert len(picks) == 2 and room == {card: 700} and not set(picks) & {3, 7, 11}
    # One swapped layer has one slot: the next one adds a second, so it frees nothing.
    picks, room = _plan([11], {card: 500}, 600)
    assert len(picks) == 2 and room == {card: 600}
    picks, room = _plan([3, 7, 11], {card: 0}, 10_000)
    assert len(picks) == 8 and room == {card: 800}


def test_more_layers_plans_each_card_alone():
    a, b = torch.device("cuda", 0), torch.device("cuda", 1)
    picks, room = _plan([1, 3, 7, 9], {a: 900, b: 100}, 300, cards = [0] * 6 + [1] * 6)
    assert len(picks) == 2 and all(i >= 6 for i in picks) and room == {a: 900, b: 300}
