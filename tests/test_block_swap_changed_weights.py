# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import gc
import importlib.util
import os

import weakref

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_changed_weights_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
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
    """Frozen `w.weight` is re-created as a new Parameter whenever `version` moves (as merged QAT-LoRA does)."""

    def __init__(self, k):
        super().__init__()
        g = torch.Generator().manual_seed(k)
        self.w = nn.Linear(D, D, bias = False).requires_grad_(False)
        self.w.weight.copy_(torch.randn(D, D, generator = g) / D ** 0.5 + torch.eye(D))
        self.register_buffer("master", self.w.weight.detach().clone(), persistent = False)
        self.a = nn.Parameter(torch.randn(D, D, generator = g) * 0.1)
        self.version, self.seen = 0, 0
        self.w.register_forward_pre_hook(self._refresh)

    def _refresh(self, module, args):
        if self.seen != self.version:
            value = self.master * (1 + 0.25 * self.version)
            module._parameters["weight"] = nn.Parameter(value.to(module.weight.dtype), requires_grad = False)
            self.seen = self.version

    def forward(self, x):
        return self.w(x) + x @ self.a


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


def _steps(swap, n = 3):
    torch.manual_seed(0)
    layers = _layers().train()
    sw = _swap(layers) if swap else None
    out = []
    for step in range(n):
        for layer in layers:
            layer.version = step + 1
        x = torch.randn(3, D, requires_grad = True)
        for _ in range(2):   # the second micro-batch reads the adopted host copy
            for layer in layers:
                layer.a.grad = None
            h = x
            for layer in layers:
                h = layer(h)
            h.square().sum().backward()
            out.append([h.detach().clone(), x.grad.clone()] + [layer.a.grad.clone() for layer in layers])
            x.grad = None
    return out, layers, sw


def test_weight_rebound_to_a_new_parameter_is_adopted_by_the_swap():
    ref, _, _ = _steps(False)
    got, layers, sw = _steps(True)
    for r, g in zip(ref, got):
        assert all(torch.equal(a, b) for a, b in zip(r, g))
    for layer, b in zip(layers, sw.blocks):
        w = layer.w.weight
        assert id(w) in b.index and b.params[b.index[id(w)]] is w
        assert torch.equal(b.host[b.index[id(w)]], layer.master * (1 + 0.25 * layer.version))
        assert w.numel() == 0 if not b.resident else w.untyped_storage().data_ptr() == b.slot[0][torch.device("cpu")].untyped_storage().data_ptr()


def test_weight_rebound_with_another_shape_is_refused():
    torch.manual_seed(0)
    layers = _layers().eval()
    _swap(layers)
    layers[2].w._parameters["weight"] = nn.Parameter(torch.zeros(D, D + 1), requires_grad = False)
    with pytest.raises(ValueError, match = "Replace swapped weights only in place"):
        with torch.no_grad():
            h = torch.randn(3, D)
            for layer in layers:
                h = layer(h)


def test_unfrozen_swapped_weight_is_refused_before_its_updates_are_lost():
    torch.manual_seed(0)
    layers = _layers().train()
    _swap(layers)
    layers[0].w.weight.requires_grad_(True)
    x = torch.randn(3, D, requires_grad = True)
    with pytest.raises(ValueError, match = "unfrozen after offload_layers"):
        layers[0](x)
    with torch.no_grad():
        layers[0](x)


def _peft_model(swap, monkeypatch):
    peft = pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft.tuners.tuners_utils import BaseTuner
    torch.manual_seed(13)
    cfg = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 4,
                      num_attention_heads = 4, num_key_value_heads = 2, use_cache = False)
    cfg._attn_implementation = "eager"
    base = LlamaForCausalLM(cfg)
    model = peft.get_peft_model(base, peft.LoraConfig(r = 4, lora_alpha = 4, lora_dropout = 0,
                                                      target_modules = ["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std = 0.08)
    model.eval()
    if swap:
        # This module's patch, not one an imported unsloth_zoo already installed.
        for name in ("merge_adapter", "_unload_and_optionally_merge"):
            fn = BaseTuner.__dict__[name]
            while getattr(fn, "_unsloth_block_swap", False) and hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__
            monkeypatch.setattr(BaseTuner, name, fn)
        monkeypatch.setattr(_mod, "_LIVE_SWAPS", weakref.WeakSet())
        getattr(_mod, "_patch_peft_merge", lambda: None)()
        sw = _swap(base.model.layers)
        _mod._LIVE_SWAPS.add(sw)
    return model


def test_merge_adapter_is_refused_before_any_layer_merges(monkeypatch):
    model = _peft_model(True, monkeypatch)
    ids = torch.arange(16).reshape(2, 8)
    with torch.no_grad():
        model(input_ids = ids)   # fetches every block: merging into a slot would be lost on the next fetch
        before = model(input_ids = ids).logits
    with pytest.raises(RuntimeError, match = "merge_adapter"):
        model.merge_adapter()
    assert not any(getattr(m, "merged", False) for m in model.modules() if hasattr(m, "merged_adapters"))
    with torch.no_grad():
        assert torch.equal(model(input_ids = ids).logits, before)


def test_merge_and_unload_moves_the_layers_back_then_merges(monkeypatch):
    ids = torch.arange(16).reshape(2, 8)
    with torch.no_grad():
        ref = _peft_model(False, monkeypatch).merge_and_unload()(input_ids = ids).logits
    model = _peft_model(True, monkeypatch)
    merged = model.merge_and_unload()
    assert not _mod._swapped_blocks_of(merged.parameters())
    with torch.no_grad():
        assert torch.equal(merged(input_ids = ids).logits, ref)


def test_a_follower_sees_the_weights_of_its_layer_at_every_visit():
    seen, on_card = [], set()

    class Follower:
        def __init__(self, k, layer, want):
            self.k, self.layer, self.want = k, layer, want

        def arrived(self):
            seen.append(self.k)
            assert torch.equal(self.layer.w.weight, self.want)
            on_card.add(self.k)

        def left(self):
            assert self.layer.w.weight.numel() == D * D
            on_card.discard(self.k)

    layers = _layers().train()
    wants = [layer.w.weight.detach().clone() for layer in layers]
    sw = _swap(layers)
    followers = [Follower(k, layer, want) for k, (layer, want) in enumerate(zip(layers, wants))]
    for k, f in enumerate(followers):
        assert sw.follow(k, f) == torch.device("cpu")
    assert sw.follow(N, followers[0]) is None
    h = torch.randn(3, D, requires_grad = True)
    for layer in layers:
        h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant = False)
    h.sum().backward()
    assert seen == [*range(N), *reversed(range(N))]
    assert all(layer.w.weight.numel() == D * D for k, layer in enumerate(layers) if k in on_card)
    sw.follow(0, None)
    sw.enter(0)
    sw.enter(1)
    assert seen[-1] == 1 and seen.count(0) == 2


@pytest.mark.parametrize("puts_back", [False, True])
def test_a_follower_may_use_up_the_copy_on_the_card(puts_back):
    lent = [0] * N

    class Follower:
        def __init__(self, k, layer):
            self.k, self.p, self.card = k, layer.w.weight, None

        def arrived(self):
            host = sw.host_copy(self.k, self.p)
            assert torch.equal(self.p, host)
            lent[self.k] += 1
            if self.p.data_ptr() != host.data_ptr():
                self.card = self.p.data
                self.card.fill_(7)
                self.p.data = host

        def left(self):
            if puts_back:
                self.p.data = self.card

    def on_card(layer):
        b = sw.blocks[list(layers).index(layer)]
        return layer.w.weight.data_ptr() != b.host[0].data_ptr()

    layers = _layers().train()
    wants = [layer.w.weight.detach().clone() for layer in layers]
    sw = _swap(layers)
    _mod._LIVE_SWAPS.add(sw)
    for k, layer in enumerate(layers):
        sw.follow(k, Follower(k, layer))
    assert sw.host_copy(N, layers[0].w.weight) is None
    assert sw.host_copy(0, layers[1].w.weight) is None
    h = torch.randn(3, D)
    for layer in layers:
        h = torch.utils.checkpoint.checkpoint(layer, h.requires_grad_(), use_reentrant = False)
    h.sum().backward()
    assert lent == [2] * N
    for layer, want in zip(layers, wants):
        with _mod.swapped_weights_resident(layer):
            assert torch.equal(layer.w.weight, want) and on_card(layer)
    sw.enter(1)
    for k, layer in enumerate(layers):
        layer.w._register_load_state_dict_pre_hook(sw._load_state_dict(k), with_module = True)
        layer.w.load_state_dict({"weight": wants[k] * 3}, strict = False)
    assert torch.equal(layers[1].w.weight, wants[1] * 3) and torch.equal(sw.blocks[1].host[0], wants[1] * 3)
    assert on_card(layers[1])
    sw.enter(1)
    assert sw.follow(1, None) is not None
    assert torch.equal(layers[1].w.weight, wants[1] * 3)
    sw.leave(1)
    layers[0](torch.randn(3, D))
    sw.remove()
    assert all(torch.equal(layer.w.weight, want * 3) for layer, want in zip(layers, wants))


class _Codes:
    def __init__(self, layer):
        self.layer, self.codes, self.visits, self.fail = layer, None, 0, None

    def arrived(self):
        self.visits += 1
        if self.codes is None:
            self.codes = self.layer.w.weight.detach() * 2
        assert torch.equal(self.codes, self.layer.w.weight * 2)
        if self.fail == "arrived":
            self.fail = None
            raise ValueError("arrived")

    def left(self):
        assert self.layer.w.weight.numel() == D * D
        if self.fail == "left":
            raise ValueError("left")
        self.codes = None


class _LateDisk:
    def pump(self): pass
    def drain(self): pass
    def close(self): pass
    def submit(self, block): pass

    def complete(self, block):
        for p, h in zip(block.params, block.host):
            p.data.copy_(h)
        block.disk_state = 0

    def cancel(self, block):
        block.disk_state = 0


def _followed(depth = 1, slots = 2, disk = False):
    layers = _layers().train()
    wants = [layer.w.weight.detach() * 2 for layer in layers]
    sw = _swap(layers, slots = slots)
    sw.reset()
    sw.depth = depth
    if disk:
        for b in sw.blocks:
            b.evict()
            b.disk, b.tier = object(), _LateDisk()
        sw._disk_tier = _LateDisk()
        sw.free = {k: [sw._new_slot(k) for _ in range(slots)] for k in sw.free}
    codes = [_Codes(layer) for layer in layers]
    for k, f in enumerate(codes):
        assert sw.follow(k, f) is not None
    return layers, wants, sw, codes


@pytest.fixture
def _late_copies(monkeypatch):
    prefetch, wait, landing = _mod._Block.prefetch, _mod._Block.wait, {}

    def late(self, slot):
        fresh = not self.resident
        prefetch(self, slot)
        if fresh:
            if not self.disk_state:
                landing[id(self)] = [p.data.clone() for p in self.params]
            for p in self.params:
                p.data.fill_(float("nan"))

    def landed(self):
        for p, t in zip(self.params, landing.pop(id(self), ())):
            p.data.copy_(t)
        wait(self)
    monkeypatch.setattr(_mod._Block, "prefetch", late)
    monkeypatch.setattr(_mod._Block, "wait", landed)


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_a_follower_runs_after_the_copy(_late_copies, depth, disk):
    layers, wants, sw, codes = _followed(depth, depth + 1, disk)

    for _ in range(2):
        h = torch.randn(3, D, requires_grad = True)
        for k, layer in enumerate(layers):
            h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant = False)
            assert all(f.codes is None or b.resident for f, b in zip(codes, sw.blocks))
        h.sum().backward()
    assert [f.visits for f in codes] == [4] * N

    sw.hold(1)
    for _ in range(3):
        sw.enter(1)
        sw.leave(1)
        assert torch.equal(codes[1].codes, wants[1])
    for k in (3, 4, 0, 2):
        sw.enter(k)
        assert torch.equal(codes[k].codes, wants[k]) and torch.equal(codes[1].codes, wants[1])
        assert all(f.codes is None or b.resident for f, b in zip(codes, sw.blocks))
    sw.unhold(1)
    assert codes[1].codes is None and not sw.blocks[1].resident
    sw.reset()
    assert all(f.codes is None for f in codes)


def _rebind(sw, layer):
    layer.w._parameters["weight"] = nn.Parameter(layer.w.weight.detach() * 3, requires_grad = False)


def _load(sw, layer):
    sw._hook_state(0, layer)
    layer.load_state_dict({"w.weight": layer.master * 3}, strict = False)


@pytest.mark.parametrize("change", [_rebind, _load])
def test_a_follower_never_keeps_tensors_of_replaced_weights(change):
    layers, wants, sw, codes = _followed()
    sw.enter(0)
    assert torch.equal(codes[0].codes, wants[0]) and sw.blocks[0].resident
    change(sw, layers[0])
    with torch.no_grad():
        layers[0].eval()(torch.randn(3, D))
    sw.enter(0)
    assert torch.equal(codes[0].codes, wants[0] * 3)


def test_a_load_retried_after_a_follower_raised_still_drops_its_tensors():
    layers, wants, sw, codes = _followed()
    sw.enter(0)
    codes[0].fail = "left"
    for _ in range(2):
        with pytest.raises(ValueError, match = "left"):
            _load(sw, layers[0])
        assert torch.equal(layers[0].w.weight * 2, wants[0])
    codes[0].fail = None
    _load(sw, layers[0])
    sw.enter(0)
    assert torch.equal(codes[0].codes, wants[0] * 3)


def test_a_follower_that_always_raises_can_be_removed():
    layers, wants, sw, codes = _followed()
    sw.enter(0)
    codes[0].fail = "left"
    for end in (sw.remove, lambda: sw.follow(0, None)):
        with pytest.raises(ValueError, match = "left"):
            end()
    sw.remove()
    assert all(torch.equal(layer.w.weight * 2, want) for layer, want in zip(layers, wants))


def _slots(sw):
    return sum(map(len, sw.free.values())) + sum(b.slot is not None for b in sw.blocks)


def _pause(sw):
    sw._compress = sw._auto_switched = sw._vram = sw._to_spill = False
    sw._disk_tier = None
    assert sw.pause()


@pytest.mark.parametrize("end", [
    lambda sw: sw.remove(), lambda sw: sw.discard(), lambda sw: sw.reset(), _pause,
    lambda sw: [sw.follow(k, None) for k in range(N)],
    lambda sw: _mod._evict_for_decode_switch(sw.blocks),
], ids = ["remove", "discard", "reset", "pause", "unfollow", "decode_switch"])
@pytest.mark.parametrize("fail", [False, True])
def test_a_follower_hears_of_every_end(end, fail):
    layers, wants, sw, codes = _followed()
    sw._sync_copies = lambda: None
    sw.enter(0)
    sw.enter(1)
    assert codes[0].codes is not None and codes[1].codes is not None
    slots = _slots(sw)
    if fail:
        codes[1].fail = "left"
        with pytest.raises(ValueError, match = "left"):
            end(sw)
        assert len(sw.blocks) == N and layers[1].w.weight.numel() == D * D and _slots(sw) == slots
        codes[1].fail = None
    end(sw)
    assert codes[0].codes is None
    assert codes[1].codes is None or sw.blocks[1].follower is None
    if not sw.blocks and layers[0].w.weight.numel():
        assert all(torch.equal(layer.w.weight * 2, want) for layer, want in zip(layers, wants))


def test_merge_and_unload_tells_the_followers(monkeypatch):
    model = _peft_model(True, monkeypatch)
    sw, = _mod._LIVE_SWAPS
    seen = []

    class Follower:
        def __init__(self, k): self.k = k
        def arrived(self): seen.append(self.k)
        def left(self): seen.remove(self.k)

    for k in range(len(sw.blocks)):
        sw.follow(k, Follower(k))
    with torch.no_grad():
        model(input_ids = torch.arange(16).reshape(2, 8))
    sw.enter(2)
    assert seen
    model.merge_and_unload()
    assert not seen


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("where", ["arrived", "left"])
def test_a_follower_that_raises_leaves_a_working_swap(_late_copies, where, disk):
    def step(layers):
        h = x = torch.linspace(-1, 1, 3 * D).reshape(3, D).requires_grad_()
        for layer in layers:
            layer.a.grad = None
            h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant = False)
        h.square().sum().backward()
        return [h.detach(), x.grad, *(layer.a.grad for layer in layers)]

    ref = step(_layers().train())
    layers, wants, sw, codes = _followed(2, 3, disk)
    slots = _slots(sw)
    for k in range(N):
        codes[k].fail = where
        with pytest.raises(ValueError, match = where):
            step(layers)
            step(layers)
        codes[k].fail = None
        sw.reset()
        assert all(torch.equal(a, b) for a, b in zip(step(layers), ref))
    assert _slots(sw) == slots and not sw._grew
    sw.reset()
    assert all(f.codes is None for f in codes)


def test_a_dropped_model_takes_its_followers_with_it():
    layers, _, sw, codes = _followed()
    sw.enter(0)
    gone = [weakref.ref(o) for o in (sw, layers, codes[0])]
    del layers, sw, codes
    gc.collect()
    assert not any(r() is not None for r in gone)
