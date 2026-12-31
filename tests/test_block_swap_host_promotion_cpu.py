# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from _card_errors import driver_error
from unsloth_zoo import block_swap as mod

_CARD = torch.device("cuda:0")


class _Event:
    def synchronize(self):
        pass


def _card_on_cpu():
    empty = torch.empty

    def emulated(*args, **kwargs):
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    return patch.object(torch, "empty", emulated)


def _swap(inference_install):
    layer = torch.nn.Linear(2, 2, bias = False).requires_grad_(False)
    with torch.no_grad():
        layer.weight.fill_(1)
    with torch.inference_mode(inference_install), torch.no_grad():
        sw = mod.BlockSwap.__new__(mod.BlockSwap)
        sw.depth = 1
        sw.streams, sw.handles = {_CARD: object()}, []
        with patch.object(torch.cuda, "Event", return_value = _Event()), _card_on_cpu():
            b = mod._Block(layer, sw.streams, _CARD)
        sw.blocks, sw.indices = [b], [0]
        b.pack({_CARD: torch.empty(b.nbytes(), dtype = torch.uint8)})
        b.evict()
        sw._hook_state(0, layer)
    return layer, sw, b


def _promote(sw):
    with torch.inference_mode(), _card_on_cpu(), patch.object(torch.cuda, "synchronize"):
        assert sw.promote_host_to_vram({"cuda:0": 1 << 20})[0] == 1


def _demote(sw):
    with patch.object(torch.cuda, "synchronize"):
        return sw.demote_host_promotions()


def _load(layer, value):
    layer.load_state_dict({"weight": torch.full((2, 2), value)})
    assert torch.equal(layer.state_dict()["weight"], torch.full((2, 2), value))


@pytest.mark.parametrize("promote", [False, True])
def test_swap_installed_under_inference_mode_takes_every_load(promote):
    layer, sw, b = _swap(True)
    assert b.host[0].is_inference()
    if promote:
        _promote(sw)
        _load(layer, 2.0)
        assert _demote(sw)[0] == 1
    # After demotion the inference-mode host copy serves again, and a later load must still write it.
    _load(layer, 3.0)
    assert torch.equal(b.host[0], torch.full((2, 2), 3.0))


def test_failed_drain_keeps_the_promotions():
    _, sw, b = _swap(False)
    _promote(sw)
    with patch.object(torch.cuda, "synchronize", side_effect = RuntimeError("drain failed")):
        with pytest.raises(RuntimeError, match = "drain failed"):
            sw.demote_host_promotions()
    assert b.ram_copy is not None and b.host is not b.ram_copy[1]
    assert _demote(sw)[0] == 1 and b.ram_copy is None
    assert _demote(sw) == (0, 0)


@pytest.mark.parametrize("promote", [False, True])
def test_swap_installed_under_inference_mode_takes_a_rebound_weight(promote):
    layer, sw, b = _swap(True)
    if promote:
        _promote(sw)
        assert _demote(sw)[0] == 1
    layer._parameters["weight"] = torch.nn.Parameter(torch.full((2, 2), 7.0), requires_grad = False)
    sw._rekey(b)
    assert torch.equal(b.host[0], torch.full((2, 2), 7.0))
    _load(layer, 4.0)


@pytest.mark.parametrize("inference_install", [False, True])
def test_load_from_keep_vars_keeps_no_autograd_link(inference_install):
    # A grad-requiring source must be copied, not linked into the host copy's graph.
    layer, sw, b = _swap(inference_install)
    for value in (2.0, 3.0):
        source = torch.nn.Linear(2, 2, bias = False)
        with torch.no_grad():
            source.weight.fill_(value)
        alive = weakref.ref(source.weight)
        layer.load_state_dict(source.state_dict(keep_vars = True))
        del source
        gc.collect()
        assert alive() is None
        assert not b.host[0].requires_grad and b.host[0].grad_fn is None
        assert torch.equal(b.host[0], torch.full((2, 2), value))


def test_concurrent_demotions_one_moves_the_other_is_a_no_op():
    _, sw, b = _swap(False)
    _promote(sw)
    results, entered = [], []

    def nested_demote(_dev):
        if not entered:
            entered.append(True)
            results.append(sw.demote_host_promotions())

    with patch.object(torch.cuda, "synchronize", side_effect = nested_demote):
        results.append(sw.demote_host_promotions())
    assert sorted(results) == [(0, 0), (1, 512)] and b.ram_copy is None


def _promote_for_generate(sw):
    with torch.inference_mode(), _card_on_cpu(), patch.object(torch.cuda, "synchronize"):
        return sw.promote_host_to_vram({"cuda:0": 1 << 20}, reversible = True)


def test_a_generates_copies_are_given_back_apart_from_the_training_steps(capsys):
    layer, sw, b = _swap(False)
    ram = b.host_buf
    assert _promote_for_generate(sw) == (1, 512) and b.ram_copy is not None
    assert capsys.readouterr().out == ""   # every rollout copies again: the caller prints once
    with patch.object(torch.cuda, "synchronize"):
        assert sw.demote_host_promotions(reversible = True) == (1, 512)
        assert b.ram_copy is None and b.host_buf is ram
        assert sw.demote_host_promotions(reversible = True) == (0, 0)


def test_giving_a_generates_copies_back_keeps_the_training_steps():
    _, sw, b = _swap(False)
    _promote(sw)
    with patch.object(torch.cuda, "synchronize"):
        assert sw.demote_host_promotions(reversible = True) == (0, 0)
    assert b.ram_copy is not None
    assert _demote(sw)[0] == 1


def test_evaluation_gives_both_kinds_back():
    _, sw, b = _swap(False)
    assert _promote_for_generate(sw)[0] == 1
    assert _demote(sw)[0] == 1 and b.ram_copy is None and _demote(sw) == (0, 0)


def _lift(sw, budget, oom = False):
    def full(*args, **kwargs):
        raise driver_error("out of memory")

    with torch.inference_mode(), _card_on_cpu(), patch.object(torch.cuda, "synchronize"), \
            patch.object(torch.cuda, "empty_cache"), patch.object(mod.BlockSwap, "_arm"):
        if not sw.__dict__.get("free"):
            sw.free, sw._slab_views, sw.pos = {}, {}, {0: 0}
            sw._new_pools()
        if oom:
            with patch.object(torch, "empty", full):
                return sw.lift({"cuda:0": budget})
        return sw.lift({"cuda:0": budget})


def _unlift(sw):
    with _card_on_cpu(), patch.object(torch.cuda, "synchronize"), patch.object(mod.BlockSwap, "_arm"):
        return sw.unlift()


def test_lift_keeps_every_layer_on_the_card_until_unlift():
    layer, sw, b = _swap(False)
    ram = b.host[0]
    # The slot pool's 512 bytes are the room: nothing beside it is free.
    assert _lift(sw, 0) == (1, 512) and sw.lifted and sw.pool_bytes() == 0
    assert _lift(sw, 0) == (0, 0)
    card = layer.weight.data
    assert torch.equal(card, torch.ones(2, 2)) and card.data_ptr() != ram.data_ptr()
    for _ in range(2):   # The decode loop's calls and the forward hooks leave the weights alone.
        sw.enter(0)
        assert sw._enter(0, (), {}) is None and sw._leave(0, layer, "out") == "out"
        sw.leave(0)
        assert layer.weight.data.data_ptr() == card.data_ptr()
    assert _unlift(sw) == 1 and not sw.lifted
    assert layer.weight.numel() == 0 and sw.pool_bytes() == 512 and b.host[0] is ram
    assert _unlift(sw) == 0
    assert torch.equal(layer.state_dict()["weight"], torch.ones(2, 2))


def test_a_weight_loaded_while_lifted_survives_unlift():
    layer, sw, b = _swap(False)
    assert _lift(sw, 1 << 20) == (1, 512)
    _load(layer, 5.0)
    assert torch.equal(layer.weight.data, torch.full((2, 2), 5.0))
    _unlift(sw)
    assert torch.equal(b.host[0], torch.full((2, 2), 5.0))


@pytest.mark.parametrize("case", ["no_room", "oom", "disk", "switch"])
def test_lift_is_all_or_nothing(monkeypatch, case):
    layer, sw, b = _swap(False)
    if case == "disk":
        sw._disk_tier = object()
    if case == "switch":
        monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_TO_VRAM", "0")
    assert _lift(sw, -1 if case == "no_room" else 1 << 20, oom = case == "oom") == (0, 0)
    assert not sw.lifted and not b.resident and layer.weight.numel() == 0


def _two_layers(monkeypatch):
    """A real two-layer swap whose card is emulated: (layers, swap)."""
    parts = [_swap(False) for _ in range(2)]
    sw = parts[0][1]
    sw.blocks, sw.indices, sw.pos = [p[2] for p in parts], [0, 1], {0: 0, 1: 1}
    sw._slab_views = {}
    for name in ("synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *args: None)
    monkeypatch.setattr(mod.BlockSwap, "_arm", lambda self, forward: None)
    with _card_on_cpu():
        sw._refill_pool()
    return [p[0] for p in parts], sw


@pytest.mark.parametrize("error", [torch.cuda.OutOfMemoryError, KeyboardInterrupt])
def test_a_lift_that_stops_half_way_changes_nothing(monkeypatch, error):
    layers, sw = _two_layers(monkeypatch)
    ram, pool = [(b.host_buf, b.host) for b in sw.blocks], sw.pool_bytes()
    slots = [weakref.ref(slot[0][_CARD]) for slots in sw.free.values() for slot in slots]
    empty, copies = torch.empty, []

    def second_copy_fails(*args, **kwargs):
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            kwargs["device"] = "cpu"
            if len(copies) == 1:
                # The slots are the room the copies were promised.
                assert [ref() for ref in slots] == [None, None]
                copies.append(None)
                raise error("half way")
            if not copies:
                copies.append(weakref.ref(out := empty(*args, **kwargs)))
                return out
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", second_copy_fails)
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            sw.lift({"cuda:0": 1 << 20})
    else:
        assert sw.lift({"cuda:0": 1 << 20}) == (0, 0)
    assert len(copies) == 2 and copies[0]() is None
    assert not sw.lifted and sw.pool_bytes() == pool == 1024
    for layer, b, (buf, host) in zip(layers, sw.blocks, ram):
        assert b.host_buf is buf and b.host is host and not b.resident and layer.weight.numel() == 0
        assert torch.equal(layer.state_dict()["weight"], torch.ones(2, 2))


def test_unlift_without_room_for_the_whole_pool_still_streams(monkeypatch):
    _, sw = _two_layers(monkeypatch)
    with _card_on_cpu():
        assert sw.lift({"cuda:0": 1 << 20}) == (2, 1024)
    new_slot, made = mod.BlockSwap._new_slot, []

    def one_fits(self, key):
        if made:
            raise torch.cuda.OutOfMemoryError("card full")
        made.append(key)
        return new_slot(self, key)

    monkeypatch.setattr(mod.BlockSwap, "_new_slot", one_fits)
    with _card_on_cpu():
        assert sw.unlift() == 2
    assert not sw.lifted and sw.pool_bytes() == 512


def test_a_lifted_layer_still_moves_inputs_to_its_card():
    _, sw, b = _swap(False)
    assert _lift(sw, 1 << 20) == (1, 512)
    b.home = torch.device("meta")
    args, kwargs = sw._enter(0, (torch.ones(1, 2),), {"mask": torch.ones(1)})
    assert args[0].device.type == kwargs["mask"].device.type == "meta"


def _encode(sw):
    def encode_region(raw, device, out):
        return raw // 2, SimpleNamespace(nbytes = raw.numel() // 2)

    codec = SimpleNamespace(
        CHUNK = 8, max_aux_nbytes = lambda n: n, self_check = lambda d: (True, True, None), encode_region = encode_region,
        DeviceDecoder = lambda *a, **k: None, write_parts = lambda out, parts: out.copy_(parts[:out.numel()]))
    with patch.object(mod, "_codec", lambda: codec), patch.object(mod, "_host_free", lambda: (1 << 40, 1 << 40)), \
            patch.object(mod._Block, "compressible", lambda self: True), \
            patch.object(mod.BlockSwap, "_auto_codec_fits", lambda *a: True), \
            patch.object(mod.BlockSwap, "_sync_copies", lambda self: None), \
            patch.object(mod.BlockSwap, "_build_decoders", lambda self: None):
        assert sw._encode_host_blocks() == 1


@pytest.mark.parametrize("change", [_promote, _encode])
def test_a_layer_whose_host_copy_moves_gets_its_lent_weight_back_first(change):
    layer, sw, b = _swap(False)
    sw.pos = {0: 0}
    with _card_on_cpu():
        b.slot = sw._new_slot(b.sig)
    card, host = b.slot[1][0], b.host[0]
    card.copy_(host)
    layer.weight.data, b.resident = card, True
    left = []

    class Follower:
        def arrived(self):
            assert sw.host_copy(0, layer.weight) is host
            card.fill_(7)
            layer.weight.data = host

        def left(self):
            left.append(b.host[0] is host and torch.equal(host, torch.ones(2, 2)))

    sw.follow(0, Follower())
    mod._follower_arrives(b)
    change(sw)
    assert left == [True] and not b.lent
    assert layer.weight.data_ptr() == card.data_ptr() and torch.equal(layer.weight, torch.ones(2, 2))
