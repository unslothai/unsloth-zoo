# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""CPU tests of lift_experts; host tensors emulate the card."""

import copy
import inspect
import sys
import types
from unittest.mock import patch

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from unsloth_zoo import block_swap as mod, offloaded_experts as oe
from unsloth_zoo.temporary_patches.moe_grouped_modulelist import FILL_EXPERTS

_CARD = torch.device("cuda:0")
_EXPERTS, _HIDDEN, _FFN = 12, 8, 16


class _Event:
    def synchronize(self):
        pass

    wait_stream = wait_event = lambda self, other: None
    record_event = lambda self: self

    def __enter__(self):
        return self

    __exit__ = lambda self, *a: None


class Experts(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.num_experts = _EXPERTS
        self.up = torch.nn.Parameter(torch.randn(_EXPERTS, _FFN, _HIDDEN, generator = g), requires_grad = False)
        self.down = torch.nn.Parameter(torch.randn(_EXPERTS, _HIDDEN, _FFN, generator = g).half(), requires_grad = False)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for t in range(len(hidden_states)):
            for e, w in zip(top_k_index[t].tolist(), top_k_weights[t]):
                out[t] += w * (self.down[e].float() @ (self.up[e] @ hidden_states[t]).tanh())
        return out


class _Loop(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.base_layer = torch.nn.Linear(*weight.shape[::-1], bias = False).requires_grad_(False)
        self.base_layer.weight = torch.nn.Parameter(weight.clone(), requires_grad = False)
        self.base_layer.weight.quant_state = types.SimpleNamespace()

    def forward(self, x):
        return self.base_layer.weight.float() @ x


class ListedExperts(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        whole = Experts(seed)
        self.num_experts = _EXPERTS
        self.gate_up_projs = torch.nn.ModuleList(map(_Loop, whole.up))
        self.down_projs = torch.nn.ModuleList(map(_Loop, whole.down))

    def forward(self, hidden_states, router_indices, routing_weights):
        out = torch.zeros_like(hidden_states)
        for t in range(len(hidden_states)):
            for e, w in zip(router_indices[t].tolist(), routing_weights[t]):
                out[t] += w * self.down_projs[e](self.gate_up_projs[e](hidden_states[t]).tanh())
        return out


class BlockExperts(ListedExperts):
    def __init__(self, seed):
        super().__init__(seed)
        self.experts = torch.nn.ModuleList(torch.nn.ModuleDict({"up": u, "down": d})
                                           for u, d in zip(self.gate_up_projs, self.down_projs))
        for x in self.experts:
            x.up, x.down = x["up"], x["down"]
        del self.gate_up_projs, self.down_projs
        self._unsloth_moe_spec = ("up", "down")

    def forward(self, x, ids, weights):
        if FILL_EXPERTS in self.__dict__:
            self.__dict__[FILL_EXPERTS](ids)
        self.__dict__.update(gate_up_projs = [e.up for e in self.experts], down_projs = [e.down for e in self.experts])
        return super().forward(x, ids, weights)


class Layer(torch.nn.Module):
    def __init__(self, seed, experts = Experts):
        super().__init__()
        self.norm = torch.nn.Parameter(torch.full((_HIDDEN,), 1.0 + seed), requires_grad = False)
        self.gate = torch.nn.Linear(_HIDDEN, _EXPERTS, bias = False).requires_grad_(False)
        with torch.no_grad():
            self.gate.weight.copy_(torch.randn(_EXPERTS, _HIDDEN, generator = torch.Generator().manual_seed(100 + seed)))
        self.experts = experts(seed)

    def forward(self, x):
        w, i = torch.topk(self.gate(x).softmax(-1), 2, dim = -1)
        return x + self.experts(x * self.norm, i, w)


@pytest.fixture
def card(monkeypatch):
    empty, to = torch.empty, torch.Tensor.to

    def emulated(*args, **kwargs):
        if torch.device(kwargs.get("device") or "cpu").type == "cuda":
            kwargs["device"] = "cpu"
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    def stay(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device):
            args = args[1:]
            return self.clone() if not args and kwargs.pop("copy", False) else (to(self, *args) if args else self)
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch, "empty", emulated)
    monkeypatch.setattr(torch.Tensor, "to", stay)
    for name in ("synchronize", "empty_cache", "current_stream", "stream"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: _Event())
    monkeypatch.setattr(torch.cuda, "Event", lambda **k: _Event())
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)  # raises for a card that is not there
    monkeypatch.setattr(oe, "_MIN_STACK_BYTES", 256)
    monkeypatch.setattr(oe.OffloadedExperts, "_stage", lambda self, n: emulated(n, dtype = torch.uint8))


def _swap(layers):
    sw = mod.BlockSwap.__new__(mod.BlockSwap)
    sw.depth, sw.free, sw.handles = 1, {}, []
    sw.streams = {_CARD: _Event()}
    sw.blocks, sw.indices = [], list(range(len(layers)))
    sw.pos = {i: i for i in sw.indices}
    for layer in layers:
        b = mod._Block(layer, sw.streams, _CARD)
        b.pack({_CARD: torch.empty(b.nbytes(), dtype = torch.uint8)})
        b.evict()
        sw.blocks.append(b)
    sw._harvest = sw._refill_pool = lambda: None
    return sw


def _run(sw, layers, x):
    for i, layer in enumerate(layers):
        sw._enter(i, (x,), {})
        x = sw._leave(i, layer, layer(x))
    return x


def _room(sw, slots):
    stacks = [oe.expert_stacks(b) for b in sw.blocks]
    nbytes = lambda b, k: oe._spec(b, k)[2]
    taken = [[k for ks in s.values() for k in ks] for s in stacks]
    rest = sum(nbytes(b, k) + 512 for b, s in zip(sw.blocks, stacks) for k in range(len(b.params)) if k not in oe._weights_of(s))
    whole = max(sum(-(-nbytes(b, k) // 256) * 256 for k in t) for b, t in zip(sw.blocks, taken))
    return rest + 2 * whole + slots * sum(nbytes(b, k) for b, t in zip(sw.blocks, taken) for k in t) // _EXPERTS


def _room_one(sw, slots):
    """_room with one scratch stack; `slots` / _EXPERTS of a second one more."""
    stack = max(sum(-(-oe._spec(b, k)[2] // 256) * 256 for ks in oe.expert_stacks(b).values() for k in ks)
                for b in sw.blocks)
    return _room(sw, 0) - stack + slots * stack // _EXPERTS


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("slots", [0, 1, 3, _EXPERTS])
@pytest.mark.parametrize("prompt", [4, 40])
@pytest.mark.parametrize("experts", [Experts, ListedExperts, BlockExperts])
def test_routed_experts_give_the_results_of_whole_layers(card, experts, prompt, slots, pinned):
    layers = [Layer(s, experts) for s in range(3)]
    # 40 tokens take whole stacks, 4 the routed experts.
    xs = [torch.randn(4 if s % 4 else prompt, _HIDDEN, generator = torch.Generator().manual_seed(s)) for s in range(8)]
    with torch.no_grad():
        want = []
        for x in xs:
            for layer in layers:
                x = layer(x)
            want.append(x)
        sw = _swap(layers)
        with patch.object(torch.Tensor, "is_pinned", lambda self: pinned):
            assert sw.lift_experts({_CARD: _room(sw, slots)}) == 3
        ex = sw._experts
        for x, y in zip(xs, want):
            assert torch.equal(_run(sw, layers, x), y)
        for (e,) in ex.layers:
            kept = [int(s) for s in e.owner if s >= 0]
            assert len(kept) == len(set(kept)) and all(e.slot[x] == s for s, x in enumerate(e.owner) if x >= 0)
            assert sum(e.slot >= 0) == len(kept)
        report = ex.report()
        # The first layer of the first forward does not know yet how many experts a token takes.
        whole = 5 if prompt == 40 else 0
        assert report["slots"] == slots and (report["hits"] > 0) == (slots > 0) and (report["whole"], report["forwards"]) == (whole, 24 - whole)
        if slots == _EXPERTS and not whole:
            # Nothing is read twice, but for the first forward: it runs before the cache is there (4 tokens, 2 each).
            assert report["misses"] <= sum(int((e.owner >= 0).sum()) for (e,) in ex.layers) + 3 * 8
        # A long prompt gets the cache's memory, a short one keeps the cache.
        ex.prepare(4)
        assert ex.cached and ex.slots[_CARD] == slots
        ex.prepare(40)
        assert not ex.cached and not any(e.cache or len(e.owner) or (e.slot >= 0).any() for (e,) in ex.layers)
        for x, y in zip(xs, want):
            assert torch.equal(_run(sw, layers, x), y)
        assert sw.unlift() == 3 and sw._experts is None
        assert not any(l.experts._forward_pre_hooks or FILL_EXPERTS in l.experts.__dict__ for l in layers)
        assert not any(hasattr(p, "_unsloth_routed_rows_only") for l in layers for p in l.parameters())
        assert all(p.numel() == 0 for b in sw.blocks for p in b.params)


def _sft_copies(monkeypatch, sw, layers, reversible = False):
    """What SFT does with free card memory: whole layers are copied there, their RAM copy stays."""
    monkeypatch.setattr(mod._Block, "in_vram", lambda b: b.ram_copy is not None)
    sw._to_spill = set()
    size = sw.blocks[0].nbytes()
    assert sw.promote_host_to_vram({_CARD: layers * size}, reversible = reversible) == (layers, layers * size)
    return [i for i, b in enumerate(sw.blocks) if b.in_vram()]


@pytest.mark.parametrize("copies", [1, 3])
@pytest.mark.parametrize("experts", [Experts, ListedExperts, BlockExperts])
def test_layers_sft_copied_to_the_card_stay_there_and_the_others_read_routed_experts(card, monkeypatch, experts, copies):
    layers = [Layer(s, experts) for s in range(6)]
    xs = [torch.randn(n, _HIDDEN, generator = torch.Generator().manual_seed(n)) for n in (40, 1, 2, 40, 1)]
    with torch.no_grad():
        want = [torch.nn.Sequential(*layers)(x) for x in xs]
        sw = _swap(layers)
        copied = _sft_copies(monkeypatch, sw, copies)
        # No byte is asked for the copies: they already count as used.
        room = _room_one(types.SimpleNamespace(blocks = [b for b in sw.blocks if not b.in_vram()]), 0)
        assert sw.lift({_CARD: room}) == (0, 0) and sw.lift_experts({_CARD: room - 1}) == 0
        for _ in range(2):
            assert sw.lift_experts({_CARD: room}) == 6 - copies
            for i, b in enumerate(sw.blocks):
                assert bool(sw._experts.layers[i]) == (i not in copied)
                if i in copied:
                    assert all(p.data_ptr() == t.data_ptr() for p, t in zip(b.params, b.host))
            for x, y in zip(xs, want):
                assert torch.equal(_run(sw, layers, x), y)
            assert sw._experts.report()["forwards"] > 0
            assert sw.unlift() and [i for i, b in enumerate(sw.blocks) if b.in_vram()] == copied
        assert sw.demote_host_promotions()[0] == copies
        _sft_copies(monkeypatch, sw, 1, reversible = True)   # a generate's own copies go back before a reader is made
        assert sw.lift_experts({_CARD: 1 << 20}) == 0


@pytest.mark.parametrize("why", ["another reason", "cards", "disk"])
def test_sft_copies_beside_other_card_layers_several_cards_or_disk_keep_whole_layers(card, monkeypatch, why):
    sw, other = _swap([Layer(s) for s in range(4)]), torch.device("cuda", 1)
    copied, = _sft_copies(monkeypatch, sw, 1)
    b = sw.blocks[copied - 1]
    if why == "cards":
        b.home, b.streams, sw.streams[other] = other, {other: _Event()}, _Event()
    elif why == "disk":
        sw._disk_tier = types.SimpleNamespace(drain = lambda: None)
    else:
        monkeypatch.setattr(mod._Block, "in_vram", lambda x: x is b or x.ram_copy is not None)
    assert sw.lift_experts({_CARD: 1 << 20, other: 1 << 20}) == 0 and sw._experts is None


def test_sft_generate_sft_generate_in_one_session(card, monkeypatch):
    layers, x = [Layer(s) for s in range(6)], torch.randn(4, _HIDDEN, generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        want = torch.nn.Sequential(*layers)(x)
        sw = _swap(layers)

        def generate(read):
            assert sw.lift_experts({_CARD: 1 << 20}) == read
            for _ in range(3):
                assert torch.equal(_run(sw, layers, x), want)
            assert sw._experts.report()["hits"] > 0

        _sft_copies(monkeypatch, sw, 2)
        generate(4)
        # Training may copy more layers, or take all copies back, before the reader is gone.
        assert sw.promote_host_to_vram({_CARD: sw.blocks[0].nbytes()})[0] == 1
        assert torch.equal(_run(sw, layers, x), want)
        assert sw.unlift()
        generate(3)
        assert sw.demote_host_promotions()[0] == 3
        assert torch.equal(_run(sw, layers, x), want)
        assert sw.unlift() and not any(b.in_vram() or b.resident or b.ram_copy for b in sw.blocks)
        assert all(p.numel() == 0 for b in sw.blocks for p in b.params)
        generate(6)


@pytest.mark.parametrize("slots", [-_EXPERTS, -1])
def test_one_scratch_stack_where_two_do_not_fit(card, slots):
    layers = [Layer(s) for s in range(3)]
    xs = [torch.randn(n, _HIDDEN, generator = torch.Generator().manual_seed(n)) for n in (40, 4, 3, 41, 2)]
    with torch.no_grad():
        want = []
        for x in xs:
            for layer in layers:
                x = layer(x)
            want.append(x)
        sw = _swap(layers)
        assert sw.lift_experts({_CARD: _room_one(sw, slots + _EXPERTS)}) == 3
        ex = sw._experts
        assert ex.scratch_stacks == {_CARD: 1} and not ex.following
        for x, y in zip(xs, want):
            assert torch.equal(_run(sw, layers, x), y)
        report = ex.report()
        assert report["whole"] == 5 and report["slots"] <= slots + _EXPERTS and sw.unlift() == 3


def test_no_room_or_no_stacks_keeps_whole_layers(card):
    layers = [Layer(0), Layer(1)]
    sw = _swap(layers)
    kept = sw.free = {"key": []}
    assert sw.lift_experts({_CARD: _room_one(sw, 0) - 1}) == 0
    assert sw._experts is None and not any(b.resident for b in sw.blocks)
    assert sw.free is kept   # the slots the layers stream through were not given up
    with patch.object(oe, "_ID_ARGS", ("other",)):
        assert sw.lift_experts({_CARD: 1 << 30}) == 0


def test_a_forward_that_skips_the_experts_module_is_refused(card):
    layers = [Layer(0)]
    sw = _swap(layers)
    sw.lift_experts({_CARD: 1 << 30})
    with torch.no_grad():
        sw._enter(0, (torch.ones(1, _HIDDEN),), {})
        with pytest.raises(RuntimeError, match = "UNSLOTH_DECODE_EXPERT_CACHE") as error:
            sw._leave(0, layers[0], torch.ones(1, _HIDDEN))
    assert error.value._unsloth_needs_whole_layers
    sw.unlift()
    assert sw.lift_experts({_CARD: 1 << 30}) == 0


def test_a_decode_loop_of_its_own_gets_whole_layers(card):
    layers = [Layer(0), Layer(1)]
    sw = _swap(layers)
    sw.lift_experts({_CARD: 1 << 30})
    fetched = []
    sw._fetch = lambda b, steal = False: fetched.append(b)
    for b in sw.blocks:
        b.streams = {}
    with patch.object(mod._Block, "wait"):
        sw.enter(0)
    assert sw._experts is None and fetched == sw.blocks
    assert sw.lift_experts({_CARD: 1 << 30}) == 0


def test_unquantized_gpt_oss_experts_keep_whole_layers(card):
    layers = [Layer(0, ListedExperts)]
    del layers[0].experts.down_projs[3].base_layer.weight.quant_state
    sw = _swap(layers)
    assert oe.expert_stacks(sw.blocks[0]) == {} and sw.lift_experts({_CARD: 1 << 30}) == 0


def test_a_decode_loop_that_runs_the_experts_module_keeps_the_cache(card):
    layers = [Layer(s, ListedExperts) for s in range(4)]
    x = torch.randn(2, _HIDDEN, generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = x
        for layer in layers:
            want = layer(want)
        sw = _swap(layers[:3])
        assert sw.lift_experts({_CARD: _room(sw, 3)}) == 3
        for _ in range(3):
            got = x
            for i, layer in enumerate(layers):
                sw.enter(i, got)
                got = layer(got)
                sw.leave(i)
            assert torch.equal(got, want) and sw._experts is not None
        assert sw._experts.report()["hits"] > 0
        sw.enter(0, x)
        with pytest.raises(RuntimeError, match = "without asking"):
            sw.leave(0)


def _after_a_generate(monkeypatch, layers, x):
    """`layers` as a generate leaves them, their weights routed rows only; then they stream from their host copies."""
    for name in ("record", "query"):
        monkeypatch.setattr(_Event, name, lambda *a: False, raising = False)
    sw = _swap(layers)
    monkeypatch.setattr(mod, "_LIVE_SWAPS", {sw})
    assert sw.lift_experts({_CARD: _room(sw, 3)}) == len(layers)
    sw._refill_pool, sw._input_hooked = sw._new_pools, {}
    for _ in range(3):
        _run(sw, layers, x)
    assert sw._experts.report()["hits"] > 0
    return sw


@pytest.mark.parametrize("experts", [Experts, ListedExperts, BlockExperts])
def test_saving_after_a_generate_reads_whole_layers(card, monkeypatch, experts):
    layers = [Layer(s, experts) for s in range(3)]
    want = [{n: p.detach().clone() for n, p in layer.named_parameters()} for layer in layers]
    with torch.no_grad():
        _after_a_generate(monkeypatch, layers, torch.randn(2, _HIDDEN, generator = torch.Generator().manual_seed(1)))
        for layer, weights in zip(layers, want):
            with mod.swapped_weights_resident(layer):
                assert not [n for n, p in layer.named_parameters() if not torch.equal(p, weights[n])]


@pytest.mark.parametrize("experts", [Experts, ListedExperts, BlockExperts])
def test_weights_loaded_after_a_generate_replace_cached_experts(card, monkeypatch, experts):
    layers, other = [Layer(s, experts) for s in range(3)], Layer(9, experts)
    x = torch.randn(2, _HIDDEN, generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        other.gate.weight.copy_(layers[0].gate.weight)
        want = other(x)
        sw = _after_a_generate(monkeypatch, layers, x)
        state = {k: v.clone() for k, v in other.state_dict().items()}
        for name, m in layers[0].named_modules():
            sw._load_state_dict(0)(m, state, name + "." if name else "", {}, True, [], [], [])
        for _ in range(2):
            sw._enter(0, (x,), {})
            assert torch.equal(sw._leave(0, layers[0], layers[0](x)), want)


@pytest.mark.parametrize("experts", [Experts, ListedExperts, BlockExperts])
def test_a_layer_can_be_copied_after_a_generate(card, monkeypatch, experts):
    layers = [Layer(0, experts)]
    with torch.no_grad():
        _after_a_generate(monkeypatch, layers, torch.randn(2, _HIDDEN))
        assert copy.deepcopy(layers[0]).state_dict().keys() == layers[0].state_dict().keys()


def test_a_compiled_grouped_forward_starts_to_ask_for_experts():
    from unsloth_zoo.temporary_patches import moe_grouped_modulelist as grouped
    source = inspect.getsource(grouped.grouped_moe_forward)
    lines = source[source.index("    fill = getattr"):source.index("    rw = rw.to(dtype)")]
    scope = {"FILL_EXPERTS": FILL_EXPERTS}
    exec("def forward(self, sel):\n" + lines + "    return sel + 1", scope)
    block, filled = torch.nn.Module(), []
    block.forward = types.MethodType(scope["forward"], block)
    compiled = torch.compile(block, backend = "eager")
    compiled(torch.ones(2))
    block.__dict__[FILL_EXPERTS] = lambda ids: filled.append(ids.tolist())
    compiled(torch.ones(2))
    assert filled == [[1.0, 1.0]]


class _IndexWithoutCuda(torch.overrides.TorchFunctionMode):
    """rows[ids] of a fake CUDA tensor asks for the CUDA runtime, which a CPU build of torch lacks; index_select does not."""

    def __torch_function__(self, func, types, args = (), kwargs = None):
        if func is torch.Tensor.__getitem__ and isinstance(args[1], torch.Tensor):
            return args[0].index_select(0, args[1])
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("offloaded", [False, True])
def test_grouped_forward_keeps_no_stack_of_offloaded_experts(monkeypatch, offloaded):
    """UNSLOTH_MOE_GROUPED_CACHE=1 keeps the dense stacks of the first forward."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from unsloth_zoo.temporary_patches import moe_grouped_modulelist as grouped, moe_utils
    block, built, filled = torch.nn.Module(), [], []
    block.experts = torch.nn.ModuleList(torch.nn.Module() for _ in range(4))
    block.num_experts, block.top_k, block._moe_cache = 4, 2, True
    block._unsloth_moe_spec = ("gate", "up", "down", lambda self, logits, k: logits.topk(k))
    if offloaded:
        block.__dict__[FILL_EXPERTS] = filled.append

    def stack(width):
        built.append(width)
        return torch.empty(4, 8, width, dtype = torch.bfloat16, device = "cuda:0")

    def product(x, stacks, offsets):
        return torch.empty(len(x), stacks.shape[-1], dtype = x.dtype, device = x.device)
    monkeypatch.setattr(grouped, "_build_gate_up_stack", lambda *a: stack(16))
    monkeypatch.setattr(grouped, "_build_down_stack", lambda *a: stack(8))
    monkeypatch.setattr(moe_utils, "_grouped_mm_supported_on", lambda device: True)
    monkeypatch.setattr(moe_utils, "moe_routing_sort", lambda ids, n: (None, torch.arange(6, device = ids.device), None))
    monkeypatch.setattr(grouped, "_grouped_state", lambda *a: dict.fromkeys(("gate", "up", "down")))
    monkeypatch.setattr(grouped, "_block_projs", lambda *a: None)
    monkeypatch.setattr(grouped, "_grouped_mm_fix", product)
    monkeypatch.setattr(grouped, "_grouped_expert_gemm", lambda x, offs, build, recompute: product(x, build(), offs))
    with FakeTensorMode(), _IndexWithoutCuda(), torch.no_grad():
        block.gate = lambda x: torch.empty(len(x), 4, dtype = x.dtype, device = x.device)
        for _ in range(2):
            grouped.grouped_moe_forward(block, torch.empty(1, 3, 8, dtype = torch.bfloat16, device = "cuda:0"))
    assert (len(built), len(filled), hasattr(block, "_cached_gate_up")) == ((4, 2, False) if offloaded else (2, 0, True))


def test_a_forward_with_gradients_takes_whole_layers_again(card):
    layers = [Layer(0)]
    sw = _swap(layers)
    sw.lift_experts({_CARD: 1 << 30})
    fetched = []
    sw._fetch = lambda b, steal = False: fetched.append(b)
    try:
        sw._enter(0, (torch.ones(1, _HIDDEN),), {})
    except Exception:
        pass   # the emulated card has no slot pool
    assert sw._experts is None and fetched == [sw.blocks[0]]


def test_a_stack_asked_for_by_an_interrupted_prompt_is_read_again(card):
    layers = [Layer(s) for s in range(4)]
    sw = _swap(layers)
    sw.lift_experts({_CARD: _room(sw, 0)})
    long, short = torch.ones(40, _HIDDEN).cumsum(0) / 40, torch.ones(2, _HIDDEN)
    with torch.no_grad():
        want = _run(sw, layers, long)
        sw._enter(0, (long,), {})   # asks for layer 1's stack, then stops
        _run(sw, layers, short)
        sw._enter(0, (long,), {})
        for row in _run(sw, layers, long), _run(sw, layers, long):
            assert torch.equal(row, want)


@pytest.mark.parametrize("experts", [Experts, ListedExperts, BlockExperts])
def test_a_generate_stopped_at_any_copy_leaves_no_wrong_expert_in_the_cache(card, monkeypatch, experts):
    layers = [Layer(s, experts) for s in range(3)]
    xs = [torch.randn(4, _HIDDEN, generator = torch.Generator().manual_seed(s)) for s in range(12)]
    copy, left = torch.Tensor.index_copy_, [None]

    def index_copy_(self, *args):
        if left[0] is not None:
            left[0] -= 1
            if left[0] < 0:
                left[0] = None
                raise KeyboardInterrupt
        return copy(self, *args)

    with torch.no_grad():
        want = []
        for x in xs:
            for layer in layers:
                x = layer(x)
            want.append(x)
        monkeypatch.setattr(torch.Tensor, "index_copy_", index_copy_)
        stops = wrong = 0
        while True:
            layers = [Layer(s, experts) for s in range(3)]
            sw = _swap(layers)
            sw.lift_experts({_CARD: _room(sw, 3)})
            _run(sw, layers, xs[0])
            left[0] = stops
            try:
                for x in xs[1:4]:
                    _run(sw, layers, x)
            except KeyboardInterrupt:
                stops += 1
            else:
                break   # ran through: every copy of these steps was stopped once
            finally:
                left[0] = None
            wrong += any(not torch.equal(_run(sw, layers, x), y) for x, y in zip(xs, want))
    assert stops > 12 and wrong == 0, (stops, wrong)


@pytest.mark.parametrize("experts", [Experts, ListedExperts, BlockExperts])
def test_a_prompt_stopped_while_it_drops_the_cache_leaves_no_wrong_expert(card, experts):
    layers = [Layer(s, experts) for s in range(3)]
    xs = [torch.randn(4, _HIDDEN, generator = torch.Generator().manual_seed(s)) for s in range(8)]
    code, left = oe.OffloadedExperts.drop_cache.__code__, [0]

    def stop(frame, event, arg):
        if frame.f_code is code and event == "line":
            left[0] -= 1
            if left[0] < 0:
                raise KeyboardInterrupt
        return stop if frame.f_code is code else None

    with torch.no_grad():
        want = []
        for x in xs:
            for layer in layers:
                x = layer(x)
            want.append(x)
        stops = wrong = 0
        while True:
            layers = [Layer(s, experts) for s in range(3)]
            sw = _swap(layers)
            sw.lift_experts({_CARD: _room(sw, 3)})
            for x in xs[:3]:
                _run(sw, layers, x)
            left[0], tracing = stops, sys.gettrace()
            sys.settrace(stop)
            try:
                sw._experts.prepare(40)
            except KeyboardInterrupt:
                stops += 1
            else:
                break
            finally:
                sys.settrace(tracing)
            wrong += any(not torch.equal(_run(sw, layers, x), y) for x, y in zip(xs, want))
    assert stops > 9 and wrong == 0, (stops, wrong)


def test_an_interrupted_prompts_copy_is_waited_for(card, monkeypatch):
    layers = [Layer(s) for s in range(3)]
    sw = _swap(layers)
    sw.lift_experts({_CARD: _room(sw, 0)})
    with torch.no_grad():
        _run(sw, layers, torch.ones(2, _HIDDEN))
        sw._enter(0, (torch.ones(40, _HIDDEN),), {})
        asked = [e.whole for (e,) in sw._experts.layers if e.whole is not None]
        waited = []
        monkeypatch.setattr(_Event, "wait_event", lambda self, other: waited.append(other))
        sw._enter(0, (torch.ones(2, _HIDDEN),), {})
    assert len(asked) == 2 and waited == asked
    assert all(e.whole is None for (e,) in sw._experts.layers)


def test_reusing_the_staging_buffer_waits_for_every_card(monkeypatch):
    done = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def synchronize(self):
            done.append(self.name)

    ex = oe.OffloadedExperts.__new__(oe.OffloadedExperts)
    cards = [torch.device("cuda", i) for i in range(2)]
    ex.streams = {d: Stream(("copy", d)) for d in cards}
    ex.staging, ex.staged = (None, torch.zeros(1 << 16, dtype = torch.uint8)), 1 << 16
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d: Stream(("run", d)))
    assert ex._stage(100).numel() == 100
    assert set(done) == {(kind, d) for kind in ("copy", "run") for d in cards}


class Dense(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.up = torch.nn.Linear(_HIDDEN, _HIDDEN).requires_grad_(False)
        with torch.no_grad():
            self.up.weight.copy_(torch.randn(_HIDDEN, _HIDDEN, generator = torch.Generator().manual_seed(seed)))

    def forward(self, x):
        return x + self.up(x).tanh()


def test_a_card_with_only_dense_layers_gets_no_cache(card):
    other = torch.device("cuda:1")
    layers = [Dense(0), Layer(1)]
    sw = _swap(layers)
    sw.blocks[0].home, sw.blocks[0].streams = other, {other: _Event()}
    with torch.no_grad():
        stacks = [oe.expert_stacks(b) for b in sw.blocks]
        ex = oe.OffloadedExperts(sw.blocks, {_CARD: 1 << 20, other: 1 << 20}, stacks)
        ex.make_cache()
    assert ex.slots[other] == 0 and ex.slots[_CARD] > 0
    ex.close()


def test_reader_threads_can_write_the_staging_buffer_of_an_inference_mode_generate(monkeypatch):
    ex = oe.OffloadedExperts.__new__(oe.OffloadedExperts)
    ex.streams, ex.staging, ex.staged, ex.readers = {}, None, 0, None
    aligned = oe._disk()._aligned_empty
    monkeypatch.setattr(oe._disk(), "_aligned_empty", lambda n, pin: aligned(n, False))
    with torch.inference_mode():
        buf = ex._stage(64)
        ex._pool().submit(buf.zero_).result()
    ex.readers.shutdown()
    assert not buf.any()


@pytest.mark.parametrize("dense", [(0,), (1, 2), (0, 2, 4)])
def test_layers_without_experts_move_whole(card, dense):
    layers = [Dense(s) if s in dense else Layer(s) for s in range(5)]
    xs = [torch.randn(n, _HIDDEN, generator = torch.Generator().manual_seed(n)) for n in (40, 3, 41, 2)]
    with torch.no_grad():
        want = []
        for x in xs:
            for layer in layers:
                x = layer(x)
            want.append(x)
        sw = _swap(layers)
        assert sw.lift_experts({_CARD: 1 << 20}) == 5
        for x, y in zip(xs, want):
            assert torch.equal(_run(sw, layers, x), y)
        assert sw._experts.report()["whole"] > 0 and sw.unlift() == 5


def test_only_dense_layers_keep_streaming(card):
    assert _swap([Dense(0), Dense(1)]).lift_experts({_CARD: 1 << 30}) == 0


def test_a_captured_step_hands_its_copies_to_the_caller(card, monkeypatch):
    layers = [Layer(s) for s in range(3)]
    x = torch.randn(4, _HIDDEN, generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        want = x
        for layer in layers:
            want = layer(want)
        ups = [layer.experts.up.clone().view(_EXPERTS, -1).view(torch.uint8) for layer in layers]
        sw = _swap(layers)
        assert sw.lift_experts({_CARD: _room(sw, 3)}) == 3
        ex, fills, capturing = sw._experts, [], [False]
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])

        def cut(fill):
            capturing[0] = False
            fill()
            fills.append(fill)
            capturing[0] = True

        ex.cut = cut
        assert torch.equal(_run(sw, layers, x), want) and not fills   # not captured: copied in place
        capturing[0] = True
        assert torch.equal(_run(sw, layers, x), want) and len(fills) == 3
        ex.cut, capturing[0] = None, False
        # A replay copies the captured step's experts again.
        for (e,), fill, up in zip(ex.layers, fills, ups):
            scratch = e.scratch[0].view(torch.uint8)
            scratch.zero_()
            fill()
            used = (scratch != 0).any(1)
            assert used.any() and torch.equal(scratch[used], up[used])


def test_a_closed_reader_frees_its_buffers_and_the_next_has_another_serial(card):
    sw = _swap([Layer(0), Layer(1)])
    sw.lift_experts({_CARD: _room(sw, 3)})
    first = sw._experts
    kept = [e for (e,) in first.layers]
    first.make_cache()
    assert all(e.cache and e.scratch and e.source for e in kept)
    sw.unlift()
    assert not any(e.cache or e.scratch or e.source for e in kept)
    sw.lift_experts({_CARD: _room(sw, 3)})
    assert sw._experts.serial != first.serial
    sw.unlift()


def test_cache_copy_skips_intermediate_rows(monkeypatch):
    import numpy as np

    pytest.importorskip("triton", minversion = "3.3")
    from triton.runtime.interpreter import InterpretedFunction

    kernel = getattr(oe, "_expert_cache_copy_kernel", None)
    if kernel is not None and not isinstance(kernel, InterpretedFunction):
        monkeypatch.setattr(oe, "_expert_cache_copy_kernel", InterpretedFunction(kernel.fn))
    monkeypatch.setattr(oe, "_expert_copy_enabled", lambda pair: True, raising = False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    reader = oe.OffloadedExperts.__new__(oe.OffloadedExperts)
    reader.np, reader.stats = np, {}
    src = torch.arange(23 * 1031, dtype = torch.int64).reshape(23, -1) - (1 << 60)
    dst = torch.full_like(src, -1)
    to, at = np.arange(19, dtype = np.int64), np.arange(18, -1, -1, dtype = np.int64)
    expected = dst.clone()
    expected[:19] = src[:19].flip(0)
    with patch.object(torch.Tensor, "index_select", side_effect = AssertionError("temporary row gather")):
        reader._copy([dst], to, [src], at)
    assert torch.equal(dst, expected)
    assert reader.stats.get("direct_copies", 0) == 1


def _graphs(monkeypatch):
    graphs = types.ModuleType("unsloth.models._decode_graphs")
    graphs.epoch = 0
    graphs.weights_changed = lambda: setattr(graphs, "epoch", graphs.epoch + 1)
    monkeypatch.setitem(sys.modules, graphs.__name__, graphs)
    return graphs


def _streamed(layer):
    sw = _swap([layer])
    block = sw.blocks[0]
    sw._new_pools()
    with patch.object(_Event, "record", _Event.wait_stream, create = True):
        block.prefetch(sw.free[block.sig].pop())
    return sw


@pytest.mark.parametrize("cache", [
    "_unsloth_fp8_block_views", "_unsloth_fp4_mxfp4_views", "_unsloth_nf4_stack_tables", "_unsloth_routed_nf4"])
@pytest.mark.parametrize("whole", [False, True])
def test_decode_switch_releases_slots_aliased_by_stack_views(card, monkeypatch, whole, cache):
    layer = Layer(0)
    experts = layer.experts
    experts.gate_up_proj = torch.nn.Parameter(experts.up.to(torch.float8_e4m3fn), requires_grad = False)
    del experts.up
    graphs, sw = _graphs(monkeypatch), _streamed(layer)

    def remember():
        view = experts.gate_up_proj.detach().view(torch.uint8)
        experts.__dict__[cache] = {("gate_up_proj", view.data_ptr()): view}
        return StorageWeakRef(view.untyped_storage())

    training = remember()
    if whole:
        assert sw.lift({_CARD: 1 << 20})[0] == 1
    else:
        assert sw.lift_experts({_CARD: _room(sw, 0)}) == 1
    assert training.expired() and graphs.epoch == 1
    decode = remember()
    assert sw.unlift() == 1
    assert decode.expired() and graphs.epoch == 2


def test_decode_switch_releases_slots_aliased_by_mxfp4_operands(card, monkeypatch):
    from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam
    from unsloth_zoo.temporary_patches.gpt_oss import _mxfp4_static_operands

    layer = Layer(0)
    experts = layer.experts
    experts.hidden_size = 64
    blocks = torch.randint(0, 256, (_EXPERTS, 32, 2, 16), dtype = torch.uint8)
    experts.gate_up_proj = Mxfp4ExpertParam(
        blocks.clone(), mxfp4_scales = torch.full((_EXPERTS, 32, 2), 127, dtype = torch.uint8), mxfp4_transposed = False)
    graphs, sw = _graphs(monkeypatch), _streamed(layer)

    def remember():
        held = _mxfp4_static_operands(experts.gate_up_proj, experts, "gate_up")[0]
        assert torch.equal(held, blocks)
        return StorageWeakRef(held.untyped_storage())

    training = remember()
    assert sw.lift({_CARD: 1 << 20})[0] == 1
    assert training.expired() and graphs.epoch == 1
    decode = remember()
    assert sw.unlift() == 1
    assert decode.expired() and graphs.epoch == 2


def test_decode_switch_keeps_decode_graphs_without_stack_views(card, monkeypatch):
    graphs, sw = _graphs(monkeypatch), _streamed(Layer(0))
    assert sw.lift({_CARD: 1 << 20})[0] == 1 and sw.unlift() == 1
    assert graphs.epoch == 0


def test_decode_switch_builds_the_nf4_tables_again(card, monkeypatch):
    """Compiled decode steps only read these tables: without them they take the slower path."""
    from unsloth_zoo.temporary_patches import moe_routed

    layer = Layer(0)
    experts = layer.experts
    graphs, sw = _graphs(monkeypatch), _streamed(layer)

    def prepare(module, hidden_dim = None):
        assert module is experts
        module.__dict__["_unsloth_routed_moe"] = {"w": module.up.data.view(torch.uint8)}

    monkeypatch.setattr(moe_routed, "prepare_stacked_nf4", prepare)
    held = lambda: StorageWeakRef(experts._unsloth_routed_moe["w"].untyped_storage())  # noqa: E731
    assert sw.lift({_CARD: 1 << 20})[0] == 1 and "_unsloth_routed_moe" not in experts.__dict__
    prepare(experts)
    decode = held()
    assert sw.unlift() == 1
    assert decode.expired() and experts._unsloth_routed_moe is None and graphs.epoch == 1
    assert sw.lift({_CARD: 1 << 20})[0] == 1
    assert experts._unsloth_routed_moe["w"].data_ptr() == experts.up.data_ptr()


def test_decode_switch_releases_slots_aliased_by_mxfp4_triton_views(card, monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss

    layer = Layer(0)
    up = layer.experts.up
    graphs, sw = _graphs(monkeypatch), _streamed(layer)
    gpt_oss._ogs_track(up, up.data, up.data)
    gpt_oss._OGS_WEIGHTS[up._unsloth_ogs_key] = (up.data.view(torch.uint8), None)
    training = StorageWeakRef(up.data.untyped_storage())
    assert sw.lift({_CARD: 1 << 20})[0] == 1
    assert training.expired() and not gpt_oss._OGS_WEIGHTS and graphs.epoch == 1


@pytest.mark.parametrize("then", ["lift", "lift_experts", "stream", "fast_decode", "remove"])
def test_every_layer_has_its_nf4_table_whatever_follows_a_decode_switch(card, monkeypatch, then):
    from unsloth_zoo.temporary_patches import moe_routed

    layers = [Layer(s).eval() for s in range(3)]
    sw = _swap(layers)
    _graphs(monkeypatch)

    def prepare(module, hidden_dim = None):
        assert not torch.is_grad_enabled() and module.up.numel()
        module.__dict__["_unsloth_routed_moe"] = {"w": module.up.data.view(torch.uint8)}

    monkeypatch.setattr(moe_routed, "prepare_stacked_nf4", prepare)
    current = lambda e: isinstance(e.__dict__.get("_unsloth_routed_moe"), dict) and (  # noqa: E731
        e._unsloth_routed_moe["w"].data_ptr() == e.up.data_ptr())
    assert sw.lift({_CARD: 1 << 20})[0] == 3
    with torch.no_grad():
        for layer in layers:
            prepare(layer.experts)
    assert sw.unlift() == 3 and all(layer.experts._unsloth_routed_moe is None for layer in layers)

    sw._auto, sw._rekey = False, lambda b: None
    sw._input_hooked = [False] * 3
    sw._fetch = lambda b, steal = False: mod._restore_raw_weights(b)
    monkeypatch.setattr(mod._Block, "wait", lambda self: None)
    for b in sw.blocks:
        b.marks = None
    x = (torch.zeros(1, _HIDDEN),)
    if then == "lift":
        assert sw.lift({_CARD: 1 << 20})[0] == 3
    elif then == "lift_experts":
        assert sw.lift_experts({_CARD: _room(sw, 3)}) == 3
    elif then == "stream":
        layers[0].train()
        with torch.no_grad():
            sw._enter(0, x, {})   # a checkpointed training forward
        assert layers[0].experts._unsloth_routed_moe is None
        layers[0].eval()
        with torch.no_grad():
            for i in range(3):
                sw._enter(i, x, {})
                assert current(layers[i].experts)
    elif then == "fast_decode":
        for i in range(3):
            sw.enter(i)
            assert current(layers[i].experts)
    else:
        monkeypatch.setattr(mod.BlockSwap, "_remove_hooks", lambda self: None)
        sw.remove()
    if then in ("lift", "lift_experts", "remove"):
        assert all(current(layer.experts) for layer in layers)


def test_a_layer_offloaded_again_rebuilds_its_dropped_nf4_table(card):
    layer = Layer(0)
    assert not _swap([layer]).blocks[0].unbuilt
    layer.experts.__dict__["_unsloth_routed_moe"] = None
    assert _swap([Layer(1), layer]).blocks[1].unbuilt


@pytest.mark.parametrize("listed", [False, True])
def test_disk_experts_read_only_misses_in_batches(tmp_path, monkeypatch, listed):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    disk = oe._disk()
    count, width, start = 64, 1536, 512
    data = torch.arange(count * width, dtype = torch.int32).remainder(251).byte().view(count, width)
    path = tmp_path / "experts.bin"
    path.write_bytes(data.numpy().tobytes())
    f = disk._CkptFile(str(path))
    region = disk.CheckpointRegion(types.SimpleNamespace(directory = str(tmp_path)), start + data.numel())
    region.map(start, data.numel(), f, 0)
    def rows(i):
        return oe._DiskRows(types.SimpleNamespace(store = region, offset = start + width * i), width)
    src = [rows(i) for i in range(count)] if listed else rows(0)
    dst = torch.full_like(data, 255)
    missed = np.arange(1, count, 2)
    reader = oe.OffloadedExperts.__new__(oe.OffloadedExperts)
    reader.np = np
    reader._stage = lambda n: torch.empty(n, dtype = torch.uint8)
    calls, submitted = [], []
    read = disk._CkptFile._pread_full
    def trace(self, fd, off, mv, need):
        calls.append((off, need))
        return read(self, fd, off, mv, need)
    monkeypatch.setattr(disk._CkptFile, "_pread_full", trace)
    monkeypatch.setattr(oe, "_BATCH_DISK_READS", True, raising = False)
    try:
        with ThreadPoolExecutor(max_workers = oe._READERS) as pool:
            reader.readers = pool
            submit = pool.submit
            def track(*args):
                submitted.append(1)
                return submit(*args)
            monkeypatch.setattr(pool, "submit", track)
            reader._read(types.SimpleNamespace(source = [src], scratch = [dst]), missed)
    finally:
        f.close()
    assert torch.equal(dst[1::2], data[1::2]) and (dst[::2] == 255).all()
    assert len(submitted) <= oe._READERS
    assert sorted(calls) == [(i * width, width) for i in missed]


def _disk_reader(monkeypatch):
    import numpy as np

    disk = oe._disk()
    aligned = disk._aligned_empty
    monkeypatch.setattr(disk, "_aligned_empty", lambda n, pin: aligned(n, False))
    reader = oe.OffloadedExperts.__new__(oe.OffloadedExperts)
    reader.np, reader.streams, reader.staging, reader.staged, reader.readers = np, {}, None, 0, None
    return disk, reader


@pytest.mark.parametrize("batched", [False, True])
def test_disk_experts_of_every_layout_have_their_bytes(tmp_path, monkeypatch, batched):
    disk, reader = _disk_reader(monkeypatch)
    if disk.disk_tier_reason() is not None:
        pytest.skip(disk.disk_tier_reason())
    count, half = 40, 1027
    row, total = 2 * half, 2 * half * count
    monkeypatch.setattr(oe, "_BATCH_DISK_READS", batched)
    monkeypatch.setattr(oe, "_STAGING_BYTES", 128 << 10)   # several batches, and the buffer wraps
    data = torch.randint(0, 256, (total + 13,), dtype = torch.uint8, generator = torch.Generator().manual_seed(0))
    path = tmp_path / "experts.bin"
    path.write_bytes(data.numpy().tobytes())
    f = disk._CkptFile(str(path))
    spill = disk.SpillFile(1 << 20, str(tmp_path))
    monkeypatch.setattr(disk, "_shared_spill", lambda n: spill)
    index = types.SimpleNamespace(directory = str(tmp_path))
    try:
        halves = disk.CheckpointRegion(index, total + 512)
        for i in range(2 * count):   # both parts of an expert, from two places in the file
            halves.map(512 + i * half, half, f, 13 + (i // 2 + i % 2 * count) * half)
        parts = data[13:].view(2, count, half).transpose(0, 1).reshape(count, row)
        pieces = disk.CheckpointRegion(index, total)
        mixed = torch.zeros(total, dtype = torch.uint8)
        for n, lo in enumerate(range(0, total, 3000)):   # file, spill and unmapped bytes across the rows
            hi = min(lo + 3000, total)
            if n % 3 == 0:
                pieces.map(lo, hi - lo, f, lo + 5)
                mixed[lo:hi] = data[lo + 5:hi + 5]
            elif n % 3 == 1:
                mixed[lo:hi] = data[lo:hi].flip(0)
                pieces.write_region([(mixed[lo:hi].clone(), 0)], hi - lo, at = lo)
        at = spill.write_region([(data[:total].clone(), 512)], total + 512)
        def rows(store, offset):
            return oe._DiskRows(types.SimpleNamespace(store = store, offset = offset), row)
        source = [rows(halves, 512), rows(spill, at + 512), [rows(pieces, i * row) for i in range(count)]]
        want = [parts, data[:total].view(count, row), mixed.view(count, row)]
        for order in (source, source[::-1]):
            got = [torch.full((count, row), 255, dtype = torch.uint8) for _ in source]
            miss = reader.np.arange(1, count)
            reader._read(types.SimpleNamespace(source = order, scratch = got), miss)
            for g, w in zip(got, want if order is source else want[::-1]):
                assert torch.equal(g[1:], w[1:]) and (g[0] == 255).all()
    finally:
        reader.readers.shutdown()
        spill.close()
        f.close()


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("batched", [False, True])
def test_a_failed_disk_read_leaves_no_reader_on_the_staging_buffer(tmp_path, monkeypatch, batched, error):
    import time

    disk, reader = _disk_reader(monkeypatch)
    count, row = 64, 4096
    monkeypatch.setattr(oe, "_BATCH_DISK_READS", batched)
    path = tmp_path / "experts.bin"
    path.write_bytes(bytes(count * row))
    f = disk._CkptFile(str(path))
    region = disk.CheckpointRegion(types.SimpleNamespace(directory = str(tmp_path)), count * row)
    region.map(0, count * row, f, 0)
    pread, running = disk._pread, set()

    def slow(fd, mv, offset):
        if offset // row == count - 1:   # read first
            time.sleep(0.02)
            raise error("read")
        running.add(offset)
        time.sleep(0.05)
        got = pread(fd, mv, offset)
        running.discard(offset)
        return got

    monkeypatch.setattr(disk, "_pread", slow)
    source = oe._DiskRows(types.SimpleNamespace(store = region, offset = 0), row)
    e = types.SimpleNamespace(source = [source], scratch = [torch.zeros(count, row, dtype = torch.uint8)])
    try:
        with pytest.raises(error, match = "read"):
            reader._read(e, reader.np.arange(count))
        assert not running
    finally:
        reader.readers.shutdown()
        f.close()


@pytest.mark.parametrize("experts", [Experts, ListedExperts, BlockExperts])
def test_every_layer_of_a_chain_reads_the_checkpoint_in_groups(card, tmp_path, monkeypatch, experts):
    disk = oe._disk()
    layers = [Layer(s, experts) for s in range(5)]
    xs = [torch.randn(8, _HIDDEN, generator = torch.Generator().manual_seed(s)) for s in range(3)]
    with torch.no_grad():
        want = []
        for x in xs:
            for layer in layers:
                x = layer(x)
            want.append(x)
    sw, files, groups = _swap(layers), [], []
    for i, b in enumerate(sw.blocks):
        path = tmp_path / f"{i}.bin"
        host = [h.detach().reshape(-1).view(torch.uint8) for h in b.host]
        path.write_bytes(b"".join(h.numpy().tobytes() for h in host))
        files.append(disk._CkptFile(str(path)))
        region, at, refs = disk.CheckpointRegion(types.SimpleNamespace(directory = str(tmp_path)), 1 << 16), 0, []
        for h in host:
            region.map(at, len(h), files[-1], at)
            refs.append(types.SimpleNamespace(store = region, offset = at, nbytes = len(h)))
            at += len(h)
        b.disk = {"refs": refs}
    run = oe._read_jobs
    monkeypatch.setattr(oe, "_read_jobs", lambda jobs: (groups.append(jobs), run(jobs))[1])
    monkeypatch.setattr(oe, "_WHOLE_ROUTES", 1 << 20)
    try:
        assert sw.lift_experts({_CARD: _room(sw, 0)}) == len(layers)
        with torch.no_grad():
            for x, y in zip(xs, want):
                assert torch.equal(_run(sw, layers, x), y)
        assert all(view is not None for jobs in groups for _, _, _, view in jobs)
        for b in sw.blocks:
            store = b.disk["refs"][0].store
            sizes = [len(jobs) for jobs in groups if jobs[0][0].store is store]
            assert max(sizes) > 1 and len(sizes) < sum(sizes)
    finally:
        sw.unlift()
        for f in files:
            f.close()
