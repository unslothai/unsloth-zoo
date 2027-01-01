# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import importlib.util
import os
import sys
import types
import weakref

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
    # "auto" adds GPU slots only after timed `swap` steps, so compare the size per slot.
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


def test_a_failed_growth_on_a_full_card_leaves_no_weight_empty(device, monkeypatch):
    layers = _layers(device)
    want = _step(layers, device)
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    before = {i: layers[i].base.weight.detach().cpu().clone() for i in (1, 2, 5)}
    pack, seen, to, copies = _mod._Block.pack, [], torch.Tensor.to, []

    def stop(self, regions):
        seen.append(self)
        if len(seen) == 3:
            raise ValueError("no host RAM")
        return pack(self, regions)

    def full(self, *args, **kwargs):
        if kwargs.get("copy"):
            copies.append(self)
            if len(copies) > 2:
                raise torch.OutOfMemoryError("CUDA out of memory")
        return to(self, *args, **kwargs)
    monkeypatch.setattr(_mod._Block, "pack", stop)
    monkeypatch.setattr(torch.Tensor, "to", full)
    with pytest.raises(ValueError, match = "no host RAM"):
        swap.extend(layers, [1, 2, 5])
    monkeypatch.setattr(torch.Tensor, "to", to)
    assert len(copies) == 4 and swap.indices == [3, 7]
    assert all(torch.equal(layers[i].base.weight.cpu(), w) for i, w in before.items())
    assert layers[1].base.weight.device == device and layers[2].base.weight.device.type == "cpu"
    layers[2].to(device)
    assert _same(want, _step(layers, device))
    swap.remove()


def test_a_failed_growth_without_room_for_the_old_pool_keeps_the_old_swap(device, monkeypatch):
    layers = _layers(device)
    want = _step(layers, device)
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    chunks = len(swap._chunks)

    def full(self, sig):
        raise torch.OutOfMemoryError("CUDA out of memory")
    with monkeypatch.context() as m:
        m.setattr(BlockSwap, "_new_slot", full)
        with pytest.raises(torch.OutOfMemoryError):
            swap.extend(layers, [1, 5])
    assert swap.indices == [3, 7] and len(swap._chunks) == chunks
    for _ in range(2):
        assert _same(want, _step(layers, device))
    swap.remove()


def test_a_failed_growth_leaves_weights_from_host_ram_there():
    """The caller kept them there because the card had no room for them."""
    weight, host = nn.Parameter(torch.empty(0), requires_grad = False), torch.arange(3.0)
    b = types.SimpleNamespace(params = [weight], host = [host], devices = [torch.device("meta")], resident = False)
    _mod._undo_pack(b, [torch.device("cpu")])
    assert b.resident and torch.equal(weight, host) and weight.data_ptr() != host.data_ptr()


@pytest.mark.parametrize("depth", [1, 2, "auto"])
@pytest.mark.parametrize("wide", [(1,), (1, 2)])
def test_a_swap_that_shrinks_again_is_the_one_before_it_grew(device, depth, wide):
    layers = _layers(device, wide)
    want = _step(layers, device)
    state = {k: v.clone() for k, v in layers.state_dict().items()}
    swap = BlockSwap(layers, [3, 7], prefetch_depth = depth, device = device)

    def look():
        # Host copies as well: the RAM of the layers that leave is free again.
        return (swap.indices, swap.start, swap.pool_bytes(), swap.ram_bytes(), swap.pinned_bytes, len(swap.handles),
                len(swap._chunks), [b.host_buf[device].data_ptr() for b in swap.blocks])
    before = look()
    assert swap.extend(layers, [0, 1, 5]) == [0, 1, 5]
    assert _same(want, _step(layers, device))
    assert swap.shrink(layers, [5, 1, 0, 2]) == [0, 1, 5]
    assert look() == before
    for _ in range(2):
        assert _same(want, _step(layers, device))
    assert _same([v.cpu() for v in state.values()], [v.cpu() for v in layers.state_dict().values()])
    # One layer of the first plan may leave too: its host copy shares an arena with the other.
    assert swap.shrink(layers, [3]) == [3] and swap.extend(layers, [1]) == [1] and swap.indices == [1, 7]
    assert _same(want, _step(layers, device))
    swap.remove()
    assert _same(want, _step(layers, device))
    assert not any(layer._forward_pre_hooks or layer._forward_hooks for layer in layers)


def test_a_swap_does_not_shrink_to_nothing_or_without_memory(device, monkeypatch):
    layers = _layers(device)
    want = _step(layers, device)
    swap = BlockSwap(layers, [1, 3, 7], prefetch_depth = 1, device = device)
    blocks, handles, pool = list(swap.blocks), list(swap.handles), swap.pool_bytes()
    assert swap.shrink(layers, [1, 3, 7]) == [] == swap.shrink(layers, [2])
    real, seen = _mod._restore_raw_weights, []

    def restore(b):
        seen.append(b)
        if len(seen) == 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(b)
    monkeypatch.setattr(_mod, "_restore_raw_weights", restore)
    with pytest.raises(torch.OutOfMemoryError):
        swap.shrink(layers, [1, 3])
    assert swap.blocks == blocks and swap.handles == handles and swap.pool_bytes() == pool
    assert _same(want, _step(layers, device))
    monkeypatch.setattr(_mod, "_restore_raw_weights", real)
    swap.remove()
    assert _same(want, _step(layers, device))



@pytest.mark.parametrize("error", [torch.OutOfMemoryError, KeyboardInterrupt])
@pytest.mark.parametrize("where", ["rebind", "pool", "hooks"])
def test_a_stopped_shrink_keeps_every_layer_in_the_swap(device, monkeypatch, where, error):
    layers = _layers(device, (1, 2))
    want = _step(layers, device)
    swap = BlockSwap(layers, [1, 3, 6, 7], prefetch_depth = 1, device = device)
    pool, hooks = swap.pool_bytes(), len(swap.handles)
    target, name = {"rebind": (_mod, "_restore_raw_weights"), "pool": (BlockSwap, "_new_slot"),
                    "hooks": (BlockSwap, "_install_hooks")}[where]
    real, calls = getattr(target, name), []

    def stop(*args):
        calls.append(args)
        if len(calls) == 1:
            if where == "rebind":   # the first weight is back, the second is not
                b = args[0]
                b.params[0].data = b.host[0].clone()
            raise error("stop")
        return real(*args)
    monkeypatch.setattr(target, name, stop)
    with pytest.raises(error):
        swap.shrink(layers, [1, 6])
    assert calls and swap.indices == [1, 3, 6, 7] and swap.pos == {1: 0, 3: 1, 6: 2, 7: 3}
    assert swap.pool_bytes() == pool and len(swap.handles) == hooks
    assert all(b.slot is not None or not any(p.numel() for p in b.params) for b in swap.blocks)
    for _ in range(2):
        assert _same(want, _step(layers, device))
    assert swap.shrink(layers, [1, 6]) == [1, 6]
    assert _same(want, _step(layers, device))
    swap.remove()
    assert _same(want, _step(layers, device))


@pytest.mark.parametrize("state", [
    {"_lifted": True}, {"_experts": object()}, {"_compress": True}, {"_disk_tier": object()}, {"_held": {1: False}},
    {"_vram": {0}}])
def test_a_swap_in_another_state_is_left_alone(device, state):
    layers = _layers(device)
    swap = BlockSwap(layers, [1, 3, 7], prefetch_depth = 1, device = device)
    slots, handles = [b.slot for b in swap.blocks], list(swap.handles)
    swap.__dict__.update(state)
    assert swap.shrink(layers, [1]) == []
    assert all(swap.__dict__[k] is v for k, v in state.items())
    assert all(a is b for a, b in zip(slots, [b.slot for b in swap.blocks])) and swap.handles == handles
    for k in state:
        del swap.__dict__[k]
    swap._disk_tier = None
    swap.remove()


def _registers(monkeypatch, piece = None):
    """Page-locking without a card: what is locked now, by address."""
    locked = {}

    class cudart:
        @staticmethod
        def cudaHostRegister(ptr, nbytes, flag):
            if piece is not None and nbytes > piece:
                return 1
            locked[ptr] = nbytes
            return 0

        @staticmethod
        def cudaHostUnregister(ptr):
            del locked[ptr]
            return 0
    monkeypatch.setattr(_mod, "_can_register", lambda: True)
    monkeypatch.setattr(_mod, "_consume_cuda_error", lambda: None)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    return locked


@pytest.mark.parametrize("budget", ["all", "one", "pieces"])
def test_locked_ram_of_the_layers_that_leave_is_unlocked(device, monkeypatch, budget):
    if device.type == "cuda":
        pytest.skip("counts fake registrations")
    layers = _layers(device)
    want = _step(layers, device)
    one = _mod._Block(layers[0], {}, device).nbytes()
    locked = _registers(monkeypatch, one if budget == "pieces" else None)
    monkeypatch.setattr(_mod, "_registration_budget", lambda *a: one if budget == "one" else 1 << 40)
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    before = dict(locked)
    assert sum(locked.values()) == swap.pinned_bytes == (one if budget == "one" else 2 * one)
    assert swap.extend(layers, [1, 5]) == [1, 5] and sum(locked.values()) == swap.pinned_bytes
    grown = swap.pinned_bytes
    assert swap.shrink(layers, [1, 5]) == [1, 5]
    assert locked == before and swap.pinned_bytes == sum(before.values()) < grown
    # The first plan's arena goes as a whole, in pieces or only partly locked.
    assert swap.extend(layers, [1]) == [1] and swap.shrink(layers, [3, 7]) == [3, 7]
    assert sum(locked.values()) == swap.pinned_bytes == one
    assert _same(want, _step(layers, device))
    swap.remove()
    assert not locked


def test_ram_pinned_by_the_allocator_leaves_its_cache(device, monkeypatch):
    if device.type == "cuda":
        pytest.skip("pins nothing for real")
    layers, pinned, alive, emptied = _layers(device), set(), [], []

    def chunk(nbytes, budget):
        buf = torch.empty(nbytes, dtype = torch.uint8)
        pinned.add(buf.data_ptr())
        alive.append(weakref.ref(buf.untyped_storage()))
        return buf, nbytes
    monkeypatch.setattr(_mod, "_host_chunk", chunk)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t: t.data_ptr() in pinned)
    monkeypatch.setattr(_mod, "_empty_pinned_cache", lambda: emptied.append([r() is None for r in alive]), raising = False)
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    before = swap.pinned_bytes
    assert swap.extend(layers, [1, 5]) == [1, 5] and swap.pinned_bytes > before
    assert swap.shrink(layers, [1, 5]) == [1, 5] and swap.pinned_bytes == before
    assert len(emptied) == 1 and emptied[0][-2:] == [True, True] and not any(emptied[0][:-2])
    swap.remove()


def test_what_is_trained_stays_where_it_is(device):
    layers = _layers(device)
    for layer in layers:
        layer.norm = nn.LayerNorm(DIM, device = device)   # trained, in a layer that moves
    optimizer = torch.optim.AdamW([p for p in layers.parameters() if p.requires_grad])
    _step(layers, device)
    for layer in layers:
        layer.norm(torch.ones(1, DIM, device = device)).square().sum().backward()
    optimizer.step()
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)

    def look():
        trained = [p for p in layers.parameters() if p.requires_grad]
        held = trained + [p.grad for p in trained] + [t for p in trained for t in optimizer.state[p].values()]
        return [(id(t), t.data_ptr(), t._version, t.device) for t in held]
    before = look()
    assert swap.extend(layers, [1, 5]) == [1, 5] and look() == before
    assert swap.shrink(layers, [1, 5]) == [1, 5] and look() == before
    swap.remove()


def test_layers_that_leave_get_their_expert_tables_and_tied_weights_stay(device, monkeypatch):
    layers = _layers(device)
    layers[5].down.weight = layers[2].down.weight   # one weight in a layer that moves and one that does not
    want, tied = _step(layers, device), layers[2].down.weight
    for layer in layers:
        layer.base.__dict__["_unsloth_routed_moe"] = None
    built = []

    def prepare(module):
        assert module.weight.numel() == DIM * DIM
        built.append(module)
        module.__dict__["_unsloth_routed_moe"] = {"w": module.weight.data}
    monkeypatch.setitem(sys.modules, "unsloth_zoo.temporary_patches.moe_routed",
                        types.SimpleNamespace(prepare_stacked_nf4 = prepare))
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    at = tied.data_ptr()
    assert swap.extend(layers, [1, 5]) == [1, 5] and swap.shrink(layers, [1, 5]) == [1, 5]
    assert built == [layers[1].base, layers[5].base]
    assert all(layers[i].base.__dict__["_unsloth_routed_moe"]["w"].data_ptr() == layers[i].base.weight.data_ptr()
               for i in (1, 5))
    assert layers[5].down.weight is layers[2].down.weight is tied and tied.data_ptr() == at
    assert _same(want, _step(layers, device))
    swap.remove()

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
