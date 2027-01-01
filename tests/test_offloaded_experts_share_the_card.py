# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Rollouts: the expert stacks of layers on the card join the cache, and experts are read where they lie (CPU)."""

import ctypes
import os
import sys
import types
import weakref

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_offloaded_experts import _CARD, _EXPERTS, _FFN, _HIDDEN, Experts, Layer, _Event, card  # noqa: E402,F401

from unsloth_zoo import block_swap as mod, gradient_checkpointing, offloaded_experts as oe  # noqa: E402
from unsloth_zoo.temporary_patches import moe_routed  # noqa: E402

_ROWS = {"up": (_FFN, _HIDDEN, torch.float32), "down": (_HIDDEN, _FFN, torch.float16)}


def _at(address, name):
    n, k, dtype = _ROWS[name]
    raw = ctypes.string_at(int(address), n * k * dtype.itemsize)
    return torch.frombuffer(bytearray(raw), dtype = dtype).view(n, k)


def _no_memory(p):
    return p.untyped_storage().nbytes() <= p.element_size()


class Placed(Experts):
    def __init__(self, seed):
        super().__init__(seed)
        self.up.quant_state = self.down.quant_state = 1

    """Reads each expert at its address when the reader placed them, else from the whole stack."""

    def forward(self, hidden_states, ids, weights):
        placed = self.__dict__.get(moe_routed.PLACED_EXPERTS)
        if placed is None:
            return super().forward(hidden_states, ids, weights)
        self.read = getattr(self, "read", 0) + 1
        assert _no_memory(self.up) and self.up.shape == (_EXPERTS, _FFN, _HIDDEN) and _no_memory(self.down)
        out = torch.zeros_like(hidden_states)
        for t in range(len(hidden_states)):
            for e, w in zip(ids[t].tolist(), weights[t]):
                up, down = _at(placed["gate_up"]["w"][e], "up"), _at(placed["down"]["w"][e], "down")
                out[t] += w * (down.float() @ (up @ hidden_states[t]).tanh())
        return out


Placed.forward.__signature__ = __import__("inspect").signature(Experts.forward)


_RAM_IS_SHORT = mod._ram_is_short


@pytest.fixture
def nf4(monkeypatch):
    def prepare(m, hidden_dim = None):
        return {"gate_up": {"w": m.up.data}, "down": {"w": m.down.data}, "own_gate": False}
    monkeypatch.setattr(moe_routed, "prepare_stacked_nf4", prepare)
    monkeypatch.setattr(moe_routed, "placed_nf4", lambda state, table: {"gate_up": {"w": table[0]}, "down": {"w": table[1]}})
    monkeypatch.setattr(moe_routed, "place_nf4", lambda tb, expert, address: address)
    monkeypatch.setattr(moe_routed, "nf4_slot_limit", lambda n: 10 * n)
    monkeypatch.setattr(oe, "_IN_PLACE_ROUTES", 5)
    monkeypatch.setattr(mod, "_spare_ram", lambda: 1 << 30)
    monkeypatch.setattr(oe, "shares_the_card", lambda device: True)
    monkeypatch.setattr(mod, "_pin_budget", lambda: 0)
    monkeypatch.setattr(mod, "_ram_is_short", lambda: False)
    monkeypatch.setattr(mod, "_swap_used", lambda: 0)


def _model(kind, offloaded, n = 5):
    layers = torch.nn.ModuleList(Layer(s, kind) for s in range(n)).eval()
    sw = mod.BlockSwap.__new__(mod.BlockSwap)
    sw.depth, sw.free, sw.handles, sw.device = 1, {}, [], _CARD
    sw.streams, sw.blocks, sw.indices = {_CARD: _Event()}, [], list(offloaded)
    sw.pos = {li: i for i, li in enumerate(sw.indices)}
    sw._owner, sw._auto = None, False
    sw._pre = sw._post = lambda i: lambda *args: None
    sw._hook_state = lambda i, layer: None
    sw._install_hooks(list(layers))   # some callers pass a plain list
    for li in sw.indices:
        b = mod._Block(layers[li], sw.streams, _CARD)
        b.pack({_CARD: torch.empty(b.nbytes(), dtype = torch.uint8)})
        b.evict()
        sw.blocks.append(b)
    sw._harvest = sw._refill_pool = lambda: None
    return layers, sw


def _run(sw, layers, x):
    for li, layer in enumerate(layers):
        i = sw.pos.get(li)
        if i is None:
            x = layer(x)
        else:
            sw._enter(i, (x,), {})
            x = sw._leave(i, layer, layer(x))
    return x


@pytest.fixture
def home(monkeypatch):
    """The emulated card is host memory: the layers on it say so."""
    monkeypatch.setattr(mod, "_device_of", lambda p: _CARD)


@pytest.mark.parametrize("offloaded", [(1, 3, 4), (0, 1, 2), (2,)])
@pytest.mark.parametrize("slots", [0, 2, _EXPERTS])
def test_answers_are_those_of_whole_layers(card, nf4, home, offloaded, slots, kind = Placed):
    layers, sw = _model(kind, offloaded)
    whole = torch.nn.ModuleList(Layer(s) for s in range(5))
    kept = {n: p.clone() for n, p in whole.named_parameters()}
    resident = [i for i in range(5) if i not in offloaded]
    # A prompt, tokens of 4 rows, a longer forward in between, more tokens.
    xs = [torch.randn(n, _HIDDEN, generator = torch.Generator().manual_seed(s)) for s, n in enumerate((40, 4, 4, 4, 4, 6, 4, 40, 4, 4))]
    with torch.no_grad():
        want = []
        for x in xs:
            for layer in whole:
                x = layer(x)
            want.append(x)
        for rollout in range(3):
            assert sw.lift_experts({_CARD: 1 << 20}, lend = True) == len(offloaded)
            ex = sw._experts
            ex.spare = lambda d: slots * ex.per_slot[d] + (ex.per_slot[d] * 4 if ex.borrowed and slots else 0)
            for step, (x, y) in enumerate(zip(xs, want)):
                assert torch.equal(_run(sw, layers, x), y), (rollout, step)
                if step == 1:
                    assert ex.borrowed and ex.slots[_CARD] >= slots
                    assert len(ex.layers) == 5 and all(e.slot.max() < max(1, len(e.owner)) for (e,) in ex.layers)
                    assert all(_no_memory(p) for i in range(5) for p in (layers[i].experts.up, layers[i].experts.down))
            assert ex.report()["in_place"] > 0
            if rollout == 1:   # a second generate under the same lift
                ex.rest()
                assert not ex.borrowed
                for x, y in zip(xs, want):
                    assert torch.equal(_run(sw, layers, x), y)
            ex.rest()
            for i in resident:
                assert all(torch.equal(p, kept[f"{i}.{n}"]) for n, p in layers[i].named_parameters())
            assert sw.unlift() == len(offloaded)
            assert not any(moe_routed.PLACED_EXPERTS in l.experts.__dict__ or l.experts._forward_pre_hooks for l in layers)
            assert not any(hasattr(p, "_unsloth_routed_rows_only") for l in layers for p in l.parameters())
    assert all(l.experts.read for l in layers)


@pytest.mark.parametrize("merged", [(0, 4), (4,), (0, 3, 4)])
def test_a_merge_between_rollouts_stays_when_no_ram_is_left_for_new_copies(card, nf4, home, monkeypatch, merged):
    layers, sw = _model(Placed, (1, 2))
    x = torch.randn(4, _HIDDEN, generator = torch.Generator().manual_seed(0))

    def rollout():
        assert sw.lift_experts({_CARD: 1 << 20}, lend = True)
        ex = sw._experts
        ex.spare = lambda d: 6 * ex.per_slot[d]
        _run(sw, layers, x)
        out = _run(sw, layers, x)
        ex.rest()
        sw.unlift()
        return out

    with torch.no_grad():
        rollout()
        assert sorted(sw._lent) == [0, 3, 4]
        for i in merged:   # as merge_and_unload writes 4-bit experts: new bytes for the same parameter
            layers[i].experts.up.data = layers[i].experts.up.data + 1
        kept = {n: p.clone() for i in (0, 3, 4) for n, p in layers[i].named_parameters(prefix = str(i))}
        monkeypatch.setattr(mod, "_spare_ram", lambda: 0)
        first = rollout()
        for i in (0, 3, 4):
            for n, p in layers[i].named_parameters(prefix = str(i)):
                assert torch.equal(p, kept[n]), n
        assert torch.equal(rollout(), first)
    assert not set(sw._lent) & set(merged)


def test_the_ram_of_old_copies_is_used_for_the_new_ones(card, nf4, home, monkeypatch):
    layers, sw = _model(Placed, (1, 2))
    x, freed = torch.randn(4, _HIDDEN), []

    def rollout():
        sw.lift_experts({_CARD: 1 << 20}, lend = True)
        ex = sw._experts
        ex.spare = lambda d: 6 * ex.per_slot[d]
        out = [_run(sw, layers, x) for _ in range(3)][-1]
        in_place = ex.report()["in_place"]
        ex.rest()
        sw.unlift()
        return in_place, out

    with torch.no_grad():
        before = rollout()[0]
        copies = [weakref.ref(t) for b in sw._lent.values() for t in b.host_buf.values()]
        # A PC whose RAM the copies filled: torch keeps dropped ones page-locked until its cache is emptied.
        monkeypatch.setattr(gradient_checkpointing, "_empty_host_cache", lambda: freed.append(all(r() is None for r in copies)))
        monkeypatch.setattr(mod, "_spare_ram", lambda: (1 << 30) * len(freed))
        assert rollout()[0] == before and not freed
        for i in (0, 3, 4):
            layers[i].experts.up.data = layers[i].experts.up.data + 1
        want, merged = x, [Layer(s) for s in range(5)]
        for i, layer in enumerate(merged):
            if i in (0, 3, 4):
                layer.experts.up.add_(1)
            want = layer(want)
        for _ in range(2):
            in_place, out = rollout()
            assert in_place == before and torch.equal(out, want)
            assert sorted(sw._lent) == [0, 3, 4] and freed == [True]


def test_an_interrupted_generate_gives_the_lent_layers_back(card, nf4, home):
    layers, sw = _model(Placed, (1, 2))
    kept = {n: p.clone() for n, p in layers[0].named_parameters()}
    x = torch.randn(4, _HIDDEN)
    with torch.no_grad():
        sw.lift_experts({_CARD: 1 << 20}, lend = True)
        sw._experts.spare = lambda d: 3 * sw._experts.per_slot[d]
        _run(sw, layers, x), _run(sw, layers, x)
        assert _no_memory(layers[0].experts.up)
        sw.unlift()
    assert all(torch.equal(p, kept[n]) for n, p in layers[0].named_parameters())


def test_a_generate_stopped_anywhere_leaves_no_wrong_expert(card, nf4, home):
    C, B = oe.OffloadedExperts, mod._Block
    codes = {f.__code__ for f in (C.make_cache, C._borrow, C._choose, C._place, C._hold, C._read, C.rest, C.drop_cache, C._give_back, B.evict, B.come_back)}
    xs = [torch.randn(4, _HIDDEN, generator = torch.Generator().manual_seed(s)) for s in range(5)]
    left = [0]

    def stop(frame, event, arg):
        if frame.f_code not in codes:
            return None
        if event == "line":
            left[0] -= 1
            if left[0] < 0:
                raise KeyboardInterrupt
        return stop

    def run(sw, layers):
        out = [_run(sw, layers, x) for x in xs]
        sw._experts.rest()
        return out

    with torch.no_grad():
        whole, want = [Layer(s) for s in range(3)], []
        for x in xs:
            for layer in whole:
                x = layer(x)
            want.append(x)
        at, stops, wrong, tracing = 0, 0, [], sys.gettrace()
        while True:
            layers, sw = _model(Placed, (0, 2), n = 3)
            sw.lift_experts({_CARD: 1 << 20}, lend = True)
            ex = sw._experts
            ex.spare = lambda d: 6 * ex.per_slot[d]
            left[0] = at
            sys.settrace(stop)
            try:
                run(sw, layers)
            except KeyboardInterrupt:
                stops, at = stops + 1, at + 1 + at // 40
            else:
                break
            finally:
                sys.settrace(tracing)
            same = all(map(torch.equal, run(sw, layers), want))
            sw.unlift()
            if not same or not all(map(torch.equal, layers[1].state_dict().values(), whole[1].state_dict().values())):
                wrong.append(at)
    assert stops > 60 and not wrong, (stops, wrong)


def test_a_lent_layer_whose_weights_changed_is_copied_again(card, nf4, home):
    layers, sw = _model(Placed, (1, 2))
    stacks = [oe.expert_stacks(b) for b in sw.blocks]
    first = sw._lend_experts(stacks)
    assert sorted(first) == [0, 3, 4] and sw._lend_experts(stacks) == first
    with torch.no_grad():
        layers[3].experts.up.add_(1.0)
    again = sw._lend_experts(stacks)
    assert again[0] is first[0] and again[3] is not first[3]


def test_who_does_not_lend(card, nf4, home, monkeypatch):
    layers, sw = _model(Placed, (1, 2))
    x = torch.randn(4, _HIDDEN)
    with torch.no_grad():
        sw.lift_experts({_CARD: 1 << 20})   # an unsloth that does not ask
        ex = sw._experts
        ex.spare = lambda d: 3 * ex.per_slot[d]
        _run(sw, layers, x), _run(sw, layers, x)
        assert ex.cached and not ex.borrowed and len(ex.layers) == 2
        sw.unlift()
        stacks = [oe.expert_stacks(b) for b in sw.blocks]
        monkeypatch.setattr(mod, "_spare_ram", lambda: 0)
        assert sw._lend_experts(stacks) == {}   # no RAM for the copies
        monkeypatch.setattr(mod, "_spare_ram", lambda: 1 << 30)
        assert len(sw._lend_experts(stacks)) == 3
        monkeypatch.delattr(layers[1].experts.up, "quant_state")   # GGUF, FP8, 16-bit: the old way
        assert sw._lend_experts(stacks) == {}
        monkeypatch.setattr(layers[1].experts.up, "quant_state", 1, raising = False)
        monkeypatch.setattr(oe, "shares_the_card", lambda device: False)
        assert sw._lend_experts(stacks) == {}


@pytest.mark.parametrize("setting, system, timed, other", [
    (None, True, True, False), (None, False, False, False), ("0", True, False, False), ("1", False, True, True)])
def test_only_timed_cards_share_by_default(monkeypatch, setting, system, timed, other):
    monkeypatch.setattr(oe, "_timed_cards", lambda: {(8, 6), (12, 0)} if system else ())
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: d)
    monkeypatch.setattr(oe, "IN_PLACE_REFUSED", [False])
    if setting is None:
        monkeypatch.delenv("UNSLOTH_DECODE_EXPERTS_SHARE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_DECODE_EXPERTS_SHARE", setting)
    assert [oe.shares_the_card(d) for d in ((8, 6), (12, 0), (7, 5), (8, 9))] == [timed, timed, other, other]


def test_the_ram_budget_is_the_one_all_copies_share(monkeypatch):
    from unsloth_zoo import kept_outputs, memory_budget
    monkeypatch.setattr(memory_budget, "host_memory_bytes", lambda: (64 << 30, 40 << 30))
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    monkeypatch.setattr(kept_outputs._STATE, "want", {})
    assert mod._spare_ram() == 16 << 30   # a quarter stays free, an eighth is for a training step's own copies
    kept_outputs._STATE.want = {"nf4_wide": 1, ("nf4_wide", "locked"): 9 << 30, ("nf4_narrow", "locked"): 3 << 30}
    monkeypatch.setattr("unsloth_zoo.saved_attention.host_pool_bytes", lambda *_: 2 << 30)
    assert mod._spare_ram() == 14 << 30 and not mod._ram_is_short()
    monkeypatch.setattr(memory_budget, "host_memory_bytes", lambda: (64 << 30, 15 << 30))
    assert mod._spare_ram() == 0 and mod._ram_is_short()
    monkeypatch.setattr(memory_budget, "host_memory_bytes", lambda: (None, 40 << 30))
    assert mod._spare_ram() == 0


@pytest.mark.parametrize("system, locked, lends", [
    ("win32", 0, 3), ("win32", 4, 2), ("win32", 6, 0), ("win32", 7, 0), ("linux", 7, 3)])
def test_windows_copies_leave_page_locked_ram_to_training(card, nf4, home, monkeypatch, system, locked, lends):
    layers, sw = _model(Placed, (1, 2))
    stacks = [oe.expert_stacks(b) for b in sw.blocks]
    size = mod._pow2_ceil(sw._lend_experts(stacks)[0].nbytes())
    sw._lent.clear()
    monkeypatch.setattr(mod, "sys", types.SimpleNamespace(platform = system))
    monkeypatch.setattr(mod, "_host_memory", lambda: (16 * size, 16 * size))   # 6 copies: 3/8 of the RAM
    sw.pinned_bytes = locked * size
    assert len(sw._lend_experts(stacks)) == lends
    assert len(sw._lend_experts(stacks)) == lends   # the next rollout counts those it has
    sw.lift_experts({_CARD: 1 << 20}, lend = True)
    sw._experts.spare = lambda d: 6 * sw._experts.per_slot[d]
    x = torch.randn(4, _HIDDEN)
    want = x
    with torch.no_grad():
        for s in range(5):
            want = Layer(s)(want)
        for _ in range(3):
            assert torch.equal(_run(sw, layers, x), want)
    assert sw._experts.borrowed and sw._experts.report()["in_place"] > 0


@pytest.mark.parametrize("at", ["rollout", "between"])
@pytest.mark.parametrize("why", ["ram", "swap"])
def test_the_ram_goes_back_when_other_programs_need_it(card, nf4, home, monkeypatch, why, at):
    layers, sw = _model(Placed, (1, 2))
    kept = {n: p.clone() for n, p in layers.named_parameters() if n.startswith(("0.", "3.", "4."))}
    x = torch.randn(4, _HIDDEN)

    def rollout():
        sw.lift_experts({_CARD: 1 << 20}, lend = True)
        lent = len(sw._experts.lent)
        sw._experts.spare = lambda d: 3 * sw._experts.per_slot[d]
        out = [_run(sw, layers, x) for _ in range(3)]
        sw._experts.rest()
        sw.unlift()
        return lent, out

    with torch.no_grad():
        first = rollout()
        assert first[0] == 3 and not sw.lent_ram_is_needed()
        copies = [weakref.ref(t) for b in sw._lent.values() for t in b.host_buf.values()]
        freed = []
        monkeypatch.setattr(gradient_checkpointing, "_empty_host_cache", lambda: freed.append(all(r() is None for r in copies)))
        if at == "rollout":
            sw.lift_experts({_CARD: 1 << 20}, lend = True)
        monkeypatch.setattr(mod, "_ram_is_short", lambda: why == "ram")
        monkeypatch.setattr(mod, "_swap_used", lambda: (1 << 30) * (why == "swap"))
        monkeypatch.setattr(mod, "_spare_ram", lambda: (1 << 30) * (why == "swap"))
        if at == "rollout":
            assert sw.lent_ram_is_needed()
            sw.unlift()   # the training step after a rollout
            assert not sw.__dict__.get("_lent")
        second = rollout()
        assert second[0] == 0 and freed == [True]   # no copy is alive when torch gives its blocks back to the system
        third = rollout()
        assert third[0] == 0
        monkeypatch.setattr(mod, "_spare_ram", lambda: 1 << 30)
        monkeypatch.setattr(mod, "_ram_is_short", lambda: False)
        assert rollout()[0] == (3 if why == "ram" else 0)   # RAM that went to swap once: no more copies
    for got in (second, third):
        assert all(map(torch.equal, got[1], first[1]))
    now = dict(layers.named_parameters())
    assert all(torch.equal(now[n], p) for n, p in kept.items())


@pytest.mark.parametrize("total, free, pinned, needed", [
    (64, 17, 2, False), (64, 15, 2, False), (64, 15, 0.5, True), (64, 13, 2, True), (64, 13, 4, False),
    (64, 7, 40, True), (64, 15, None, True), (16, 3.5, 2, False), (16, 2.5, 4, True)])
def test_buffers_of_our_own_training_do_not_take_the_copies_back(
        card, nf4, home, monkeypatch, total, free, pinned, needed):
    from unsloth_zoo import memory_budget
    layers, sw = _model(Placed, (1, 2))
    held, gb = [None if pinned is None else 1 << 30], lambda n: int(n * (1 << 30))
    monkeypatch.setattr(mod, "_pinned_ram", lambda: held[0])
    assert len(sw._lend_experts([oe.expert_stacks(b) for b in sw.blocks])) == 3
    if pinned is not None:
        held[0] += gb(pinned)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    monkeypatch.setattr(memory_budget, "host_memory_bytes", lambda: (gb(total), gb(free)))
    monkeypatch.setattr(mod, "_ram_is_short", _RAM_IS_SHORT)
    monkeypatch.setattr(mod, "sys", types.SimpleNamespace(platform = "linux"))
    assert sw.lent_ram_is_needed() is needed


class _Machine:
    def __init__(self, monkeypatch, sw, total, others):
        from unsloth_zoo import memory_budget
        self.sw, self.total, self.others, self.buffers, self.copies, self.clock = sw, total, others, 0, 1.5, 0.0
        monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
        gb = lambda n: int(n * (1 << 30))
        monkeypatch.setattr(memory_budget, "host_memory_bytes", lambda: (gb(total), gb(self.free())))
        monkeypatch.setattr(mod, "_pinned_ram", lambda: gb(self.buffers + self.lent()))
        monkeypatch.setattr(mod, "_ram_is_short", _RAM_IS_SHORT)
        monkeypatch.setattr(mod, "sys", types.SimpleNamespace(platform = "linux"))
        monkeypatch.setattr(mod, "time", types.SimpleNamespace(monotonic = lambda: self.clock))

    def lent(self):
        return self.copies * len(self.sw.__dict__.get("_lent") or ())

    def free(self):
        return self.total - self.others - self.buffers - self.lent()


def _train(sw, layers, x, each = lambda: None):
    sw.unlift()
    sw._fetch = lambda *a, **k: None
    sw._input_hooked, sw._forward_task = {}, {}
    for i, b in enumerate(sw.blocks):
        b.marks = None
        each()
        sw._enter(i, (x,), {})


@pytest.mark.parametrize("total, others", [(16, 5), (32, 14), (64, 36)])
def test_a_program_that_grows_during_a_training_step_gets_the_ram(card, nf4, home, monkeypatch, total, others):
    layers, sw = _model(Placed, (1, 2))
    pc, x = _Machine(monkeypatch, sw, total, others), torch.randn(4, _HIDDEN)
    floor = max(total / 8, 3)
    freed = []
    monkeypatch.setattr(gradient_checkpointing, "_empty_host_cache", lambda: freed.append(1))

    def rollout():
        sw.lift_experts({_CARD: 1 << 20}, lend = True)
        sw._experts.spare = lambda d: 6 * sw._experts.per_slot[d]
        for _ in range(3):
            _run(sw, layers, x)
        borrowed = sw._experts.borrowed and len(sw._experts.lent) == 3 and sw._experts.report()["in_place"] > 0
        sw._experts.rest()
        return borrowed

    with torch.no_grad():
        assert rollout()
        pc.buffers = pc.free() - floor - 0.5
        for _ in range(3):
            _train(sw, layers, x)
            pc.clock += 60
            assert pc.free() > floor and rollout()

        def grow():
            pc.others += 0.4
            pc.clock += 2
        kept = {n: p.clone() for n, p in layers.named_parameters() if n.startswith(("0.", "3.", "4."))}
        _train(sw, layers, x, grow)
        assert not sw.__dict__.get("_lent") and freed == [1] and pc.free() > floor
        now = dict(layers.named_parameters())
        assert all(torch.equal(now[n], p) for n, p in kept.items())


def test_the_ram_is_read_once_a_second_and_only_while_copies_are_held(card, nf4, home, monkeypatch):
    layers, sw = _model(Placed, (1, 2))
    pc, x, reads = _Machine(monkeypatch, sw, 32, 8), torch.randn(4, _HIDDEN), []
    monkeypatch.setattr(mod, "_ram_is_low", lambda: reads.append(1) or False)
    with torch.no_grad():
        _train(sw, layers, x)
        assert not reads
        sw._lend_experts([oe.expert_stacks(b) for b in sw.blocks])
        for _ in range(3):
            _train(sw, layers, x)
        assert len(reads) == 1
        pc.clock += 1
        _train(sw, layers, x)
        assert len(reads) == 2


@pytest.mark.parametrize("system, layers_locked, needed", [("linux", 30, False), ("win32", 20, False), ("win32", 30, True)])
def test_windows_takes_the_copies_back_once_half_of_the_ram_is_page_locked(monkeypatch, system, layers_locked, needed):
    from unsloth_zoo import memory_budget
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    monkeypatch.setattr(memory_budget, "host_memory_bytes", lambda: (64 << 30, 15 << 30))
    monkeypatch.setattr(mod, "_host_memory", lambda: (64 << 30, 15 << 30))
    monkeypatch.setattr(mod, "_pinned_ram", lambda: 5 << 30)
    monkeypatch.setattr(mod, "sys", types.SimpleNamespace(platform = system))
    assert mod._training_took(2 << 30, layers_locked << 30) is not needed


def test_a_container_counts_its_own_limit(monkeypatch):
    from unsloth_zoo import memory_budget
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    monkeypatch.setattr("psutil.virtual_memory", lambda: types.SimpleNamespace(total = 256 << 30, available = 200 << 30))
    monkeypatch.setattr(memory_budget, "_windows_commit_headroom", lambda: None)
    monkeypatch.setattr(mod, "_pinned_ram", lambda: 5 << 30)
    for free, taken in ((7, True), (3.5, False), (2.9, False)):
        monkeypatch.setattr(memory_budget, "_cgroup_memory_bounds", lambda: (32 << 30, int(free * (1 << 30))))
        assert mod._ram_is_short() and mod._training_took(2 << 30, 0) is taken


@pytest.mark.parametrize("system, release, timed", [
    ("linux", "6.8.0-generic", {(8, 6), (12, 0)}), ("linux", "5.15.167.4-microsoft-standard-WSL2", set()),
    ("win32", "11", {(12, 0)}), ("darwin", "25.0", set())])
def test_the_timed_cards_of_a_system(monkeypatch, system, release, timed):
    monkeypatch.setattr(oe, "sys", types.SimpleNamespace(platform = system))
    monkeypatch.setattr(oe, "platform", types.SimpleNamespace(release = lambda: release))
    assert set(oe._timed_cards()) == timed


@pytest.mark.parametrize("nested", [False, True])
def test_a_placed_expert_is_found_from_its_table(nested):
    E, N, K = 4, 8, 256
    stack = torch.zeros(E * N * K // 2, dtype = torch.uint8)
    tb = dict(w = stack, a = torch.zeros(4), N = N, K = K, E = E, blocksize = 64, blocksize2 = 256, nested = nested, stacked = True)
    table = torch.zeros(2, E, dtype = torch.int64)
    placed = moe_routed.placed_nf4({"gate_up": tb, "down": tb, "E": E}, table)
    other = torch.zeros(5 * N * K // 2, dtype = torch.uint8)
    row = N * K // 2
    for i, name in enumerate(("gate_up", "down")):
        got = placed[name]
        assert got["stacked"] == 2 and got["a"] is tb["a"] and got["spots"].data_ptr() == table[i].data_ptr()
        for e, address in ((0, other.data_ptr() + 3 * row), (3, other.data_ptr()), (1, stack.data_ptr() + row)):
            table[i, e] = moe_routed.place_nf4(got, e, address)
            # What the kernels compute: the place in a stack at `w`, moved by 16 times the entry.
            assert got["w"].data_ptr() + 16 * int(table[i, e]) + e * row == address
    assert moe_routed.placed_nf4({"gate_up": dict(tb, N = 3, K = 8), "down": tb}, table) is None


def test_an_older_unsloth_does_not_read_placed_experts(monkeypatch):
    old = types.SimpleNamespace(takes = lambda *a: True)
    monkeypatch.setattr(moe_routed, "_NATIVE", old)
    assert moe_routed._native({"stacked": True}, 32, None) is old and moe_routed._native({"stacked": 2}, 32, None) is None
    old.READS_SPOTS = True
    assert moe_routed._native({"stacked": 2}, 32, None) is old


def test_a_refused_step_asks_for_whole_layers_and_ends_reading_in_place(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as bnb4bit
    monkeypatch.setattr(oe, "IN_PLACE_REFUSED", [False])
    monkeypatch.setattr(moe_routed, "routed_moe_forward", lambda *a: None)
    monkeypatch.setattr(bnb4bit, "_tag_expert_cache_default", lambda m: None)
    experts = types.SimpleNamespace(**{moe_routed.PLACED_EXPERTS: {}})
    monkeypatch.setenv("UNSLOTH_DECODE_EXPERTS_SHARE", "1")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    assert oe.shares_the_card(0)
    with pytest.raises(RuntimeError, match = "UNSLOTH_DECODE_EXPERTS_SHARE") as error:
        bnb4bit.forward_moe_backend_bnb4bit(experts, torch.zeros(1, 2), None, None)
    assert error.value._unsloth_needs_whole_layers and not oe.shares_the_card(0)


def _borrowed(offloaded = (1, 2), kind = Placed):
    layers, sw = _model(kind, offloaded)
    whole = {n: p.clone() for n, p in layers.named_parameters() if int(n[0]) not in offloaded}
    x = torch.randn(4, _HIDDEN, generator = torch.Generator().manual_seed(9))
    with torch.no_grad():
        sw.lift_experts({_CARD: 1 << 20}, lend = True)
        sw._experts.spare = lambda d: 6 * sw._experts.per_slot[d]
        _run(sw, layers, x), _run(sw, layers, x)
    assert sw._experts.borrowed
    return layers, sw, whole, x


def _is_whole(layers, whole):
    now = dict(layers.named_parameters())
    return all(torch.equal(now[n], p) for n, p in whole.items()) and not any(
        moe_routed.PLACED_EXPERTS in l.experts.__dict__ for l in layers)


@pytest.mark.parametrize("error", [KeyboardInterrupt, torch.OutOfMemoryError])
def test_training_gets_whole_layers_after_a_stop_while_they_come_back(card, nf4, home, error):
    C = oe.OffloadedExperts
    codes = {f.__code__ for f in (C.rest, C.drop_cache, C._give_back, mod._Block.come_back)}
    at, stops, tracing = 0, 0, sys.gettrace()
    while True:
        layers, sw, whole, _ = _borrowed()
        left = [at]

        def stop(frame, event, arg):
            if frame.f_code not in codes:
                return None
            if event == "line":
                left[0] -= 1
                if left[0] < 0:
                    raise error("stopped")
            return stop

        sys.settrace(stop)
        try:
            sw.unlift()
        except error:
            stops, at = stops + 1, at + 1
        else:
            break
        finally:
            sys.settrace(tracing)
        sw.unlift()   # what the training step after it does
        assert _is_whole(layers, whole), at
    assert stops > 30


@pytest.mark.parametrize("grad", [False, True])
def test_a_training_forward_gets_whole_layers(card, nf4, home, monkeypatch, grad):
    monkeypatch.setattr(oe, "IN_PLACE_REFUSED", [False])
    layers, sw, whole, x = _borrowed()
    ex = sw._experts
    layers.train(not grad)   # a checkpointed forward runs without gradients first
    with torch.set_grad_enabled(grad):
        layers[0](x)
    assert not ex.borrowed and not ex.may_borrow and _is_whole(layers, whole)


@pytest.mark.parametrize("why", ["disk", "cards"])
def test_disk_layers_and_several_cards_keep_the_old_way(card, nf4, home, monkeypatch, why):
    layers, sw = _model(Placed, (1, 2))
    asked = []
    monkeypatch.setattr(oe.OffloadedExperts, "lending", lambda self, on: asked.append(on) or setattr(self, "may_borrow", on))
    monkeypatch.setattr(oe, "_source", lambda *a: None)
    monkeypatch.setattr(oe, "_whole", lambda b, k: b.host[k].clone())
    if why == "disk":
        for b in sw.blocks:
            b.disk = {}
    else:
        other = torch.device("cuda", 1)
        sw.blocks[1].home, sw.streams[other] = other, _Event()
    assert sw.lift_experts({_CARD: 1 << 20, torch.device("cuda", 1): 1 << 20}, lend = True) == 2
    assert not any(asked) and not sw._experts.lent


@pytest.mark.parametrize("how", ["same place", "new parameter", "new layer"])
def test_replaced_weights_are_copied_again(card, nf4, home, how):
    layers, sw = _model(Placed, (1, 2))
    stacks = [oe.expert_stacks(b) for b in sw.blocks]
    first = sw._lend_experts(stacks)
    up = layers[3].experts.up
    if how == "same place":   # a merge, then a second one in the memory the first gave back
        mark = [(p.data_ptr(), p._version) for p in first[3].params]
        raw = (ctypes.c_char * up.nbytes).from_address(up.data_ptr())
        keep = up.data
        up.data = torch.frombuffer(raw, dtype = up.dtype).view(up.shape)
        assert mark == [(p.data_ptr(), p._version) for p in first[3].params]
    elif how == "new parameter":
        layers[3].experts.up = torch.nn.Parameter(up + 1, requires_grad = False)
        layers[3].experts.up.quant_state = 1
    else:
        new = Layer(33, Placed)
        layers[3] = new
        sw._install_hooks(list(layers))
    again = sw._lend_experts(stacks)
    assert again[0] is first[0] and again[3] is not first[3]
    assert any(p is layers[3].experts.up for p in again[3].params)


def test_every_layer_of_a_chain_reads_in_place(card, nf4, home):
    layers, sw, _, x = _borrowed((1, 3, 4))
    ex, before = sw._experts, [l.experts.read for l in layers]
    start = ex.report()["in_place"]
    with torch.no_grad():
        for _ in range(20):
            _run(sw, layers, x)
    assert ex.borrowed and ex.report()["in_place"] - start == 20 * 5
    assert [l.experts.read - b for l, b in zip(layers, before)] == [20] * 5
    copies = dict(sw._lent)
    sw.unlift()
    assert sw._lend_experts([oe.expert_stacks(b) for b in sw.blocks]) == copies   # RAM is written once, not per rollout
