# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""CPU only: a toy packed stack and a device seam of CPU copies."""

import collections
import os
import subprocess
import sys
import random
import threading
import types
import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from unsloth_zoo import kept_outputs as KO
from unsloth_zoo import packed_experts as pe
from unsloth_zoo.gradient_checkpointing import moe_checkpoint_routing
from unsloth_zoo.temporary_patches import moe_frozen_experts as FE
from unsloth_zoo.temporary_patches import moe_utils as mu

if FE._OP is None or not hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"):
    pytest.skip("needs custom ops and a saved-tensor hook getter", allow_module_level = True)

E, H, I, K = 8, 32, 16, 2


class _Stack(pe._PackedExpertParam):
    packed_format = "toy_frozen_experts"
    runs = 0

    def packed_dims(self):
        return tuple(self.data.shape)

    def _decode(self, codes, scales, glob, dtype, transpose, token_counts, out = None):
        dense = (codes.view(torch.int8).to(torch.float32) * scales[..., None]).to(dtype)
        return dense.transpose(-2, -1).contiguous() if transpose else dense

    def packed_grouped_mm(self, x, counts, transpose_b):
        type(self).runs += 1
        w, out, at = self._decode(self.data, self.packed_scales, None, torch.float32, False, None), [], 0
        for e, n in enumerate(counts.tolist()):
            out.append(x[at:at + n].float() @ (w[e].t() if transpose_b else w[e]))
            at += n
        return torch.cat(out).to(x.dtype)


def _stack(n, k, seed):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(-127, 128, (E, n, k), dtype = torch.int8, generator = g).view(torch.uint8)
    return _Stack(codes, packed_scales = torch.rand((E, n), generator = g) * 0.004)


class _Layer(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.router = torch.nn.Linear(H, E, bias = False)
        self.router.requires_grad_(False)
        self.a, self.b = torch.nn.Parameter(torch.randn(H, 4) * 0.1), torch.nn.Parameter(torch.randn(4, H) * 0.1)
        self.gate_up_proj, self.down_proj = _stack(2 * I, H, seed), _stack(H, I, seed + 100)
        self.num_experts, self.hidden_dim, self.act_fn = E, H, F.silu

    def forward(self, x):
        h = x + x @ self.a @ self.b
        p = F.softmax(self.router(h), -1, dtype = torch.float32)
        w, i = torch.topk(p, K, dim = -1)
        i, w = moe_checkpoint_routing(self, i, (w / w.sum(-1, keepdim = True)).to(h.dtype))
        return x + mu.forward_native_grouped_mm(self, h, i, w)


class _Host:
    ram = vram = 1 << 40
    quarter = None
    pool = 0
    new = False      # whether take() had to page-lock a block
    taken = given = 0

    def usable(self, t):
        return True

    def capturing(self):
        return False

    def take(self, t):
        self.taken += 1
        return torch.empty(t.numel() * t.element_size(), dtype = torch.uint8), None if self.new else "free", 0

    def give(self, *a):
        self.given += 1

    def to_host(self, t, host, ready):
        host.copy_(t)
        return "out"

    def to_card(self, host, device, after):
        return host.clone(), "in"

    def wait(self, device, event):
        pass

    def free_vram(self, device):
        return self.vram

    def peak_over_now(self, device):
        return 0

    def free_ram(self):
        return self.ram

    def spare_ram(self):
        return self.ram if self.quarter is None else self.quarter

    def block_bytes(self, nbytes):
        return nbytes * 9 // 8

    def idle_pool(self):
        return self.pool


@pytest.fixture
def host(monkeypatch):
    h = _Host()
    monkeypatch.setattr(KO, "_DEVICE", h)
    monkeypatch.setattr(KO, "_free_pool", lambda: None)
    monkeypatch.setattr(KO, "_swap_used", lambda: 0, raising = False)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    monkeypatch.setenv("UNSLOTH_MOE_FROZEN_EXPERTS_OP", "1")
    monkeypatch.setattr(KO, "measured_platform", lambda: True)
    KO.reset_kept_outputs()
    FE.FROZEN_EXPERTS_STATS.clear()
    yield h
    KO.reset_kept_outputs()


def _model(n = 4, dtype = torch.float32):
    torch.manual_seed(0)
    return [_Layer(s).to(dtype) for s in range(n)], torch.randn(24, H, dtype = dtype)


def _run(layers, x, ckpt = True):
    for m in layers:
        m.a.grad = m.b.grad = None
    x = h = x.clone().requires_grad_()
    for m in layers:
        h = checkpoint(m, h, use_reentrant = False) if ckpt else m(h)
    h.square().mean().backward()
    return h.detach(), [x.grad] + [g for m in layers for g in (m.a.grad, m.b.grad)]


def _close(a, b, tol = 1e-5):
    return len(a) == len(b) and all(torch.allclose(x, y, rtol = tol, atol = tol * float(y.abs().max())) for x, y in zip(a, b))


@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.bfloat16, 0.06)])
def test_gradients_equal_the_separate_ops(host, monkeypatch, dtype, tol):
    layers, x = _model(dtype = dtype)
    monkeypatch.setenv("UNSLOTH_MOE_FROZEN_EXPERTS_OP", "0")
    y, want = _run(layers, x)
    assert not FE.FROZEN_EXPERTS_STATS
    monkeypatch.setenv("UNSLOTH_MOE_FROZEN_EXPERTS_OP", "1")
    _Stack.runs = 0
    y2, got = _run(layers, x)
    assert _close([y2], [y], tol) and _close(got, want, tol)
    assert FE.FROZEN_EXPERTS_STATS["ran"] == 8 and FE.FROZEN_EXPERTS_STATS["gate_up_reused"] == 4
    assert _Stack.runs == 24     # first pass 2, replay 2, backward 2 a layer: as the separate ops


@pytest.mark.parametrize("dtype, weight_dtype", [(torch.float32, torch.float32), (torch.bfloat16, torch.float16)])
def test_frozen_backward_bounds_routed_temporaries(host, monkeypatch, dtype, weight_dtype):
    from torch.utils._python_dispatch import TorchDispatchMode

    layers, x = _model(1, dtype)
    # An odd number of tokens, ties in the expert counts, a zero weight and an uneven split.
    x = x[:11]
    index = torch.arange(len(x) * K).view(-1, K) % E
    weights = torch.linspace(-0.5, 0.5, index.numel(), dtype = weight_dtype).view_as(index)
    weights[0, 0] = 0
    args = (x.flip(0), x, index, weights, layers[0].gate_up_proj, layers[0].down_proj, (True, True))
    with torch.no_grad():
        expected = FE._backward(*args)

    dots, scaled, combined = [], [], []

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, fn, types, args = (), kwargs = None):
            if fn in (torch.ops.aten.mul.Tensor, torch.ops.aten.mul_.Tensor):
                a, b = args[:2]
                if a.ndim == 2 and a.shape[1] == I and a.dtype == torch.float32 and a.shape == b.shape:
                    dots.append(a.shape[0])
                if a.ndim == 2 and a.shape[1] == H and b.shape == (a.shape[0], 1):
                    scaled.append(a.shape[0])
            if fn is torch.ops.aten.index_select.default and args[0].shape == (index.numel(), H):
                combined.append(args[2].numel())
            return fn(*args, **(kwargs or {}))

    monkeypatch.setattr(FE, "_CHUNK_ELEMENTS", 5 * I, raising = False)
    with torch.no_grad(), Trace():
        actual = FE._backward(*args)
    # BF16 activation products stay BF16, so only the router dots match the trace.
    if dtype == torch.bfloat16:
        assert sum(dots) == index.numel() and max(dots) <= 5 and max(dots) - min(dots) <= 1
    assert sum(scaled) == index.numel() and max(scaled) * H <= 5 * I
    assert sum(combined) == index.numel() and all(r == K for r in combined)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol = 0, rtol = 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_dot_activation_is_built_in_chunks(host, monkeypatch, dtype):
    layers, x = _model(1, dtype)
    x = x[:11]
    index = torch.arange(len(x) * K).view(-1, K) % E
    weights = torch.linspace(-0.5, 0.5, index.numel()).view_as(index)
    args = (x.flip(0), x, index, weights, layers[0].gate_up_proj, layers[0].down_proj, (True, True))
    with torch.no_grad():
        expected = FE._backward(*args)

    swiglu, rows = FE._swiglu, []
    def traced(gate_up, grad = None):
        if grad is None:
            rows.append(gate_up.shape[0])
        return swiglu(gate_up, grad)

    monkeypatch.setattr(FE, "_swiglu", traced)
    monkeypatch.setattr(FE, "_CHUNK_ELEMENTS", 5 * I, raising = False)
    with torch.no_grad():
        actual = FE._backward(*args)
    assert sum(rows) == index.numel() and max(rows) * I <= 5 * I
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol = 0, rtol = 0)


def test_a_replay_takes_the_kept_output(host):
    layers, x = _model()
    KO.step_begin(1)
    y, want = _run(layers, x)            # nothing kept: learns the sizes
    KO._STATE.phase = "on"
    _Stack.runs = 0
    KO.step_begin(1)
    y2, got = _run(layers, x)
    assert torch.equal(y, y2) and all(torch.equal(a, b) for a, b in zip(got, want))
    assert _Stack.runs == 16             # no expert ran in the replay
    s = KO.KEPT_OUTPUT_STATS
    assert s["taken_experts"] == s["taken_expert_gate_up"] == 4 and host.taken == host.given == 8


def test_with_little_ram_only_the_small_output_is_kept(host):
    layers, x = _model()
    KO.step_begin(1)
    _, want = _run(layers, x)
    KO._STATE.phase = "on"
    host.ram = int(KO._STATE.used["experts"] * 1.5)
    KO.step_begin(1)
    _, got = _run(layers, x)
    assert _close(got, want) and KO.KEPT_OUTPUT_STATS["taken_experts"] == 4
    assert not KO.KEPT_OUTPUT_STATS["taken_expert_gate_up"] and FE.FROZEN_EXPERTS_STATS["gate_up_recomputed"] == 4
    host.ram = 0
    KO.step_begin(1)
    _, got = _run(layers, x)
    assert _close(got, want) and KO.KEPT_OUTPUT_STATS["taken_experts"] == 4


def test_a_second_backward_and_an_unused_graph(host):
    layers, x = _model(2)
    KO.step_begin(1)
    _run(layers, x)
    KO._STATE.phase = "on"
    KO.step_begin(1)
    leaf = h = x.clone().requires_grad_()
    for m in layers:
        h = checkpoint(m, h, use_reentrant = False)
    loss = h.square().mean()
    one, = torch.autograd.grad(loss, leaf, retain_graph = True)
    two, = torch.autograd.grad(loss, leaf)
    assert torch.equal(one, two)
    checkpoint(layers[0], x.clone().requires_grad_(), use_reentrant = False)
    del loss, h
    assert host.taken == host.given


@pytest.mark.parametrize("both_ms, one_ms, kinds", [
    (5, 7, ("experts", "expert_gate_up")), (8, 6, ("experts",)), (10, 12, None), (12, 10, None)])
def test_it_keeps_the_set_that_makes_steps_fastest(host, monkeypatch, both_ms, one_ms, kinds):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    layers, x = _model(2)
    now, sets = [0.0], []
    for _ in range(17):
        KO.step_begin(1000, clock = lambda: now[0])
        before = dict(KO.KEPT_OUTPUT_STATS)
        _run(layers, x)
        sets.append(tuple(k for k in KO._KINDS if KO.KEPT_OUTPUT_STATS["taken_" + k] > before.get("taken_" + k, 0)))
        now[0] += {0: 10, 1: one_ms, 2: both_ms}[len(sets[-1])] / 1000
    assert sets[:9] == [()] * 5 + [("experts", "expert_gate_up")] * 4
    assert sets[9:13] == [("experts",)] * 4
    assert KO._STATE.phase == ("on" if kinds else "off") and set(sets[14:]) == {kinds or ()}


@pytest.mark.parametrize("short", range(5, 14))
def test_the_trial_ends_at_any_step_when_the_ram_is_gone(host, monkeypatch, short):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    layers, x = _model(2)
    now = [0.0]
    for step in range(short + 2):
        if step == short:
            host.ram = 0
        KO.step_begin(1000, clock = lambda: now[0])
        _run(layers, x)
        now[0] += 0.005
    assert KO._STATE.phase == "off"


@pytest.mark.parametrize("gain, phase", [(0.0, "off"), (0.3, "on")])
def test_steps_that_vary_by_themselves_must_gain_more_than_that(host, monkeypatch, gain, phase):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    layers, x = _model(2)
    # Two quick steps right after two slow ones looked like a gain of 23%.
    times = [370, 340, 370, 350, 360, 270, 275, 365, 340, 350, 330] + [370, 270, 275, 370, 340, 360, 350, 330, 345] * 3
    now = [0.0]
    for ms in times:
        KO.step_begin(1000, clock = lambda: now[0])
        taken = KO.KEPT_OUTPUT_STATS["taken_experts"]
        _run(layers, x)
        now[0] += ms * (1 - gain * (KO.KEPT_OUTPUT_STATS["taken_experts"] > taken)) / 1000
    assert KO._STATE.phase == phase


@pytest.mark.parametrize("gain, phase", [(-0.05, "off"), (0.0, "off"), (0.08, "on")])
def test_the_optimizer_in_the_last_micro_batch_does_not_hide_a_gain(host, monkeypatch, gain, phase):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(KO, "MICRO_BATCHES", [4], raising = False)
    layers, x = _model(2)
    # Milliseconds of the 4 micro-batches of an update: Qwen4-35B-A3B GGUF on an RTX 3090, the last one runs the optimizer.
    now = [0.0]
    for step in range(64):
        KO.step_begin(1000, clock = lambda: now[0])
        taken = KO.KEPT_OUTPUT_STATS["taken_experts"]
        _run(layers, x)
        ms = (187, 223, 222, 275)[step % 4] * (1 + 0.004 * (step % 3)) + 400 * (step == 3)
        now[0] += ms * (1 - gain * (KO.KEPT_OUTPUT_STATS["taken_experts"] > taken)) / 1000
    assert KO._STATE.phase == phase


def _seconds(tokens):
    """RTX 3060, Qwen4-35B-A3B with 28 of 40 layers offloaded: below 512 tokens the weights' copies set the time."""
    return 1.55 + 0.32e-3 * tokens + 0.24e-6 * tokens ** 2


@pytest.mark.parametrize("micro_batches", [1, 2])
@pytest.mark.parametrize("gain, phase", [(-0.05, "off"), (0.0, "off"), (0.05, "on")])
def test_batches_of_mixed_lengths_are_compared_at_equal_length(host, monkeypatch, gain, phase, micro_batches):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(KO, "MICRO_BATCHES", [micro_batches])
    layers, x = _model(2)
    draw, now = random.Random(3), [0.0]
    for step in range(32 * micro_batches):
        tokens = 2048 if step == 0 else draw.randint(150, 2048)
        KO.step_begin(tokens, clock = lambda: now[0])
        taken = KO.KEPT_OUTPUT_STATS["taken_experts"]
        _run(layers, x)
        kept = KO.KEPT_OUTPUT_STATS["taken_experts"] > taken
        pause = 4 if step == 7 * micro_batches else 0
        now[0] += _seconds(tokens) * (1 - gain * kept) * (1 + 0.004 * draw.random()) + pause
    assert KO._STATE.phase == phase


def test_lengths_one_side_never_ran_decide_nothing():
    before = [(_seconds(n), n, n * n) for n in (400, 401, 402, 403)]
    after = [(_seconds(n) / 2, n, n * n) for n in (2000, 2001, 2002, 2003)]
    gain, chance = KO._gain(before, after)
    assert gain <= chance


def test_the_curve_of_the_length_is_not_mistaken_for_a_gain():
    lengths = [round(4000 * 1.045 ** i) for i in range(16)]   # each within 5% of the next
    timed = [(_seconds(n), n, n * n) for n in lengths]
    gain, chance = KO._gain(timed[:4] + timed[-4:], timed[4:12])
    assert abs(gain) < 1e-6 and chance < 1e-6


@pytest.mark.parametrize("gain", [-0.05, 0.05])
def test_after_a_trial_with_close_lengths_every_layer_takes_its_outputs_or_none_does(host, monkeypatch, gain):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(KO, "MICRO_BATCHES", [1])
    layers, x = _model(6)
    draw, now = random.Random(3), [0.0]
    for step in range(40):
        tokens = 2048 if step == 0 else draw.randint(1500, 2048)
        KO.step_begin(tokens, clock = lambda: now[0])
        before = collections.Counter(KO.KEPT_OUTPUT_STATS)
        _run(layers, x)
        taken = [KO.KEPT_OUTPUT_STATS[k] - before[k] for k in ("taken_experts", "taken_expert_gate_up")]
        now[0] += _seconds(tokens) * (1 - gain * (taken[0] > 0)) * (1 + 0.004 * draw.random())
    assert KO._STATE.phase == ("on" if gain > 0 else "off")
    assert taken == ([6, 6] if gain > 0 else [0, 0])


def test_a_long_step_after_a_short_one_keeps_all_its_outputs(host):
    layers, x = _model(2)
    KO.step_begin(24)
    _run(layers, x)
    for rows in (6, 24, 6, 24):
        KO.step_begin(rows)
        before = KO.KEPT_OUTPUT_STATS["taken_expert_gate_up"]
        _run(layers, x[:rows])
        assert KO.KEPT_OUTPUT_STATS["taken_expert_gate_up"] == before + 2


def test_a_step_that_page_locks_blocks_is_not_timed(host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    layers, x = _model(2)
    now = [0.0]
    for step in range(30):
        KO.step_begin(1000, clock = lambda: now[0])
        host.new = step in (6, 7, 8)
        taken = KO.KEPT_OUTPUT_STATS["taken_experts"]
        _run(layers, x)
        kept = KO.KEPT_OUTPUT_STATS["taken_experts"] > taken
        now[0] += 9 if kept and host.new else 0.8 if kept else 1
    assert KO._STATE.phase == "on" and KO._STATE.kinds == ("experts", "expert_gate_up")


def test_little_vram_turns_it_off(host):
    layers, x = _model(2)
    KO.step_begin(1)
    _run(layers, x)
    host.vram = 0
    for _ in range(3):
        KO.step_begin(1)
        _run(layers, x)
    assert KO._STATE.phase == "off" and not KO.KEPT_OUTPUT_STATS["taken_experts"]


def test_other_layers_and_no_checkpoint_keep_the_separate_ops(host):
    layers, x = _model(1)
    _run(layers, x, ckpt = False)
    layers[0].act_fn = F.gelu
    _run(layers, x)
    layers[0].act_fn = F.silu
    layers[0].eval()
    _run(layers, x)
    assert not FE.FROZEN_EXPERTS_STATS


def test_compiled_layers(host):
    layers, x = _model(2)
    _, want = _run(layers, x)
    FE.FROZEN_EXPERTS_STATS.clear()
    for m in layers:
        m.forward = torch.compile(m.forward, backend = "aot_eager")
    KO.step_begin(1)
    _run(layers, x)
    KO._STATE.phase = "on"
    KO.step_begin(1)
    _, got = _run(layers, x)
    assert _close(got, want) and KO.KEPT_OUTPUT_STATS["taken_experts"] == 2, dict(KO.KEPT_OUTPUT_STATS)


def test_the_card_drops_the_least_useful_outputs_first(host):
    layers, x = _model(2)
    KO.step_begin(24)
    _run(layers, x)
    state = KO._STATE
    host.vram = KO._VRAM_MARGIN + 2 * state.layer["experts"] + 1
    for _ in range(2):
        KO.step_begin(24)
        _run(layers, x)
    assert state.kinds == ("experts",) and KO.KEPT_OUTPUT_STATS["taken_experts"] >= 2
    assert not KO.KEPT_OUTPUT_STATS["taken_expert_gate_up"]


def test_a_longer_step_first_runs_without_kept_outputs(host):
    layers, x = _model(2)
    taken = []
    for tokens in (24, 24, 24, 48, 48, 24):
        KO.step_begin(tokens)
        before = KO.KEPT_OUTPUT_STATS["taken_experts"]
        _run(layers, x)
        taken.append(KO.KEPT_OUTPUT_STATS["taken_experts"] - before)
    assert taken == [0, 2, 2, 0, 2, 2]


def test_an_op_that_kept_nothing_does_not_drop_what_others_kept(host):
    layers, x = _model(2)
    first = _Layer.forward

    def asks_first(self, x):
        KO.take("linear_attention", [(1, 2)], torch.float32)   # attention runs before the experts and kept nothing
        return first(self, x)

    for m in layers:
        m.forward = asks_first.__get__(m)
    for _ in range(3):
        KO.step_begin(24)
        _run(layers, x)
    assert KO.KEPT_OUTPUT_STATS["taken_experts"] == 4 and not KO.KEPT_OUTPUT_STATS["mismatch"]


def test_offloading_layers_turns_the_linears_on(monkeypatch):
    from unsloth_zoo.block_swap import BlockSwap
    monkeypatch.setattr(KO, "LINEARS", [False])
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    layers, _ = _model(2)
    try:
        BlockSwap(torch.nn.ModuleList(layers), 1).remove()
    except Exception:
        pass   # no card here
    assert KO.LINEARS == [True]


def test_a_caller_that_writes_into_the_output_does_not_change_what_is_kept(host, monkeypatch):
    # A side stream copies some time later: here as late as the waits allow.
    late = []

    def to_host(t, buffer, ready):
        late.append((buffer, t))
        return "out"

    def finish(*_):
        while late:
            buffer, t = late.pop()
            buffer.copy_(t)

    real_to_card = host.to_card
    monkeypatch.setattr(host, "to_host", to_host)
    monkeypatch.setattr(host, "wait", finish)
    monkeypatch.setattr(host, "to_card", lambda *a: (finish(), real_to_card(*a))[1])
    layers, x = _model(3)
    first = mu.forward_native_grouped_mm

    def adds_in_place(self, h, i, w):
        y = first(self, h, i, w)
        with torch.no_grad():
            y.data.add_(h.detach(), alpha = 0.5)   # as a compiled layer's in-place addmm
        return torch.tanh(y)   # so the replay's values reach the gradients

    monkeypatch.setattr(mu, "forward_native_grouped_mm", adds_in_place)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "0")
    want = _run(layers, x)
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    for _ in range(3):
        KO.step_begin(24)
        got = _run(layers, x)
    assert KO.KEPT_OUTPUT_STATS["taken_experts"] == 6
    assert torch.equal(got[0], want[0]) and _close(got[1], want[1])


def test_ram_that_runs_short_is_given_back(host, monkeypatch):
    freed = []
    monkeypatch.setattr(KO, "_free_pool", lambda: freed.append(host.pool))
    layers, x = _model(2)
    for _ in range(3):
        KO.step_begin(24)
        _run(layers, x)
    state = KO._STATE
    host.pool, host.ram = sum(state.used.values()), int(state.used["experts"] * 1.5)   # another program took the rest
    before = KO.KEPT_OUTPUT_STATS["taken_expert_gate_up"]
    KO.step_begin(24)
    _run(layers, x)
    assert freed == [host.pool] and KO.KEPT_OUTPUT_STATS["taken_expert_gate_up"] == before
    host.pool = host.ram = 0
    KO.step_begin(24)
    _run(layers, x)
    assert len(freed) == 2
    KO.step_begin(24)
    _run(layers, x)
    assert state.phase == "off"


def test_memory_pushed_to_swap_is_not_free_ram(host, monkeypatch):
    freed, swapped = [], [100]
    monkeypatch.setattr(KO, "_free_pool", lambda: freed.append(1))
    monkeypatch.setattr(KO, "_swap_used", lambda: swapped[0])
    layers, x = _model(2)
    want = _run(layers, x)
    for _ in range(3):
        KO.step_begin(24)
        _run(layers, x)
    state = KO._STATE
    need = sum(state.used.values())
    assert sum(state.limit.values()) >= need and not freed
    host.ram, host.pool = 2 * need, need
    KO.step_begin(24)
    _run(layers, x)
    assert sum(state.limit.values()) >= need and not freed
    swapped[0] += 2 * need
    KO.step_begin(24)
    got = _run(layers, x)
    assert not any(state.limit.values()) and freed == [1]
    assert torch.equal(got[0], want[0]) and _close(got[1], want[1])


def test_without_room_nothing_is_timed(host, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    host.ram = 0
    layers, x = _model(2)
    now = [0.0]
    for _ in range(7):
        KO.step_begin(1000, clock = lambda: now[0])
        _run(layers, x)
        now[0] += 1
    assert KO._STATE.phase == "off" and not KO._STATE.kept_s and not host.taken


def test_a_longer_step_after_a_failed_early_load(host, monkeypatch):
    layers, x = _model(2)
    for _ in range(2):
        KO.step_begin(24)
        _run(layers, x)

    def no_room(*_):
        raise torch.cuda.OutOfMemoryError("early load")

    kept = KO._Kept(None)
    kept.entries["experts"] = [(None, [KO._Saved(x, host.take(x))])]
    with monkeypatch.context() as patch:
        patch.setattr(host, "to_card", no_room)
        kept.load()
    assert KO._STATE.load_oom
    for tokens in (48, 48):
        KO.step_begin(tokens)
        _run(layers, x)
    assert KO._STATE.kinds == ("experts",) and not KO._STATE.load_oom


def test_an_output_freed_while_the_pool_is_locked():
    from unsloth_zoo import saved_attention as SA
    done = threading.Event()

    def give():
        KO._Cuda().give(torch.device("cuda", 0), torch.empty(16, dtype = torch.uint8), None, -1)
        done.set()

    with SA._HOST_POOL_LOCK:
        threading.Thread(target = give, daemon = True).start()
        returned = done.wait(10)
    assert returned and SA._HOST_RETURNS
    SA.host_pool_bytes()
    assert not SA._HOST_RETURNS


@pytest.mark.parametrize("where", ["linux", "windows", "wsl", "rocm", "two ranks", "two cards", "no card"])
def test_only_measured_platforms_use_it_without_a_switch(monkeypatch, where):
    from unsloth_zoo import rocm_build
    monkeypatch.setattr(KO.sys, "platform", "win32" if where == "windows" else "linux")
    monkeypatch.setattr(KO.platform, "release", lambda: "6.6.87-microsoft-standard-WSL2" if where == "wsl" else "6.8.0-generic")
    monkeypatch.setattr(rocm_build, "is_rocm_torch", lambda *_: where == "rocm")
    monkeypatch.setenv("WORLD_SIZE", "2" if where == "two ranks" else "1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: {"two cards": 2, "no card": 0}.get(where, 1))
    for name in ("UNSLOTH_GC_KEEP_OUTPUTS", "UNSLOTH_MOE_FROZEN_EXPERTS_OP"):
        monkeypatch.delenv(name, raising = False)
    KO.measured_platform.cache_clear()
    try:
        assert (KO._setting() == "auto") == FE._enabled() == (where == "linux")
        monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
        monkeypatch.setenv("UNSLOTH_MOE_FROZEN_EXPERTS_OP", "1")
        assert KO._setting() == "on" and FE._enabled()
    finally:
        KO.measured_platform.cache_clear()


@pytest.mark.parametrize("switch, ran", [(None, 0), ("1", 4)])
def test_a_layer_compiled_before_any_eager_call_follows_the_platform(switch, ran):
    code = """if True:
        import platform
        platform.release = lambda: "6.6.87-microsoft-standard-WSL2"
        import torch, test_moe_frozen_experts as T
        layers, x = T._model(2)
        for m in layers:
            m.forward = torch.compile(m.forward, backend = "aot_eager")
        T._run(layers, x)
        print("ran", T.FE.FROZEN_EXPERTS_STATS["ran"])
    """
    here = os.path.dirname(os.path.abspath(__file__))
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_MOE_FROZEN_EXPERTS_OP"}
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(here), here, env.get("PYTHONPATH", "")])
    if switch is not None:
        env["UNSLOTH_MOE_FROZEN_EXPERTS_OP"] = switch
    done = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 300)
    assert done.stdout.strip().endswith(f"ran {ran}"), done.stdout + done.stderr[-2000:]


def test_freed_blocks_go_back_to_the_system(monkeypatch):
    from unsloth_zoo import gradient_checkpointing as gc, saved_attention
    calls = []
    monkeypatch.setattr(saved_attention, "release_saved_attention_host_pool", lambda: calls.append("pool"))
    monkeypatch.setattr(gc, "_empty_host_cache", lambda: calls.append("torch's cache"))
    KO._free_pool()
    assert calls == ["pool", "torch's cache"]


# Products: 384 bytes narrow, 768 wide; a kind is kept whole, a quarter larger, in blocks an eighth larger.
@pytest.mark.parametrize("ram, quarter, hits, compiled, setting, offloaded", [
    (0, 1 << 20, 0, False, "1", True), (1 << 20, 0, 0, False, "1", True), (1 << 20, 500, 0, False, "1", True),
    (1 << 20, 600, 1, False, "1", True), (1 << 20, 1 << 20, 2, False, "1", True),
    (1 << 20, 1 << 20, 2, True, "1", True), (1 << 20, 1 << 20, 2, False, "1", False),
    (1 << 20, 1 << 20, 2, False, "auto", True), (1 << 20, 1 << 20, 0, False, "auto", False),
    (1 << 20, 1 << 20, 0, False, "0", True),
])
def test_offloaded_layers_reuse_the_nf4_products_that_fit(host, monkeypatch, ram, quarter, hits, compiled, setting, offloaded):
    from unsloth_zoo.temporary_patches import moe_nf4_grouped as nf
    if nf._OP is None:
        pytest.skip("needs NF4 ops")
    host.ram, host.quarter = ram, quarter
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", setting)
    monkeypatch.setattr(KO, "LINEARS", [offloaded])
    g = torch.Generator().manual_seed(1)
    ends = torch.tensor([5, 5, 12], dtype = torch.int32)
    x = torch.randn(12, 32, generator = g, dtype = torch.bfloat16, requires_grad = True)
    calls = []

    def stack(k, n):
        packed = torch.randint(256, (3 * k * n // 2,), dtype = torch.uint8, generator = g)
        scale = torch.rand(3 * k * n // 64, generator = g) * 0.1
        code = torch.linspace(-1, 1, 16)
        return packed, scale, code, scale, code, scale, ends, k, n, False, 64, 1, False, 1

    def launch(*args):
        calls.append(args[8:10])
        return nf._launch_eager(*args)

    monkeypatch.setattr(nf, "_launch", launch)
    first, second = stack(32, 16), stack(16, 32)

    def layer(t):
        return nf._OP(F.silu(nf._OP(t, *first)), *second).tanh()

    if compiled:
        layer = torch.compile(layer, backend = "aot_eager", fullgraph = True)

    def step():
        calls.clear()
        KO.step_begin(len(x))
        y = checkpoint(layer, x, use_reentrant = False)
        return y, torch.autograd.grad(y.sum(), x)[0]

    y, dx = step()
    assert len(calls) == 6
    if setting == "auto":
        KO._STATE.phase = "on"
    got, grad = step()
    assert torch.equal(got, y) and torch.equal(grad, dx)
    assert len(calls) == 6 - hits
    assert KO.KEPT_OUTPUT_STATS["taken_nf4_narrow"] == (hits >= 1)
    assert KO.KEPT_OUTPUT_STATS["taken_nf4_wide"] == (hits == 2)


@pytest.mark.parametrize("kind, longer, freed", [("nf4_narrow", 48, 1), ("nf4_narrow", 25, 0), ("experts", 48, 0)])
def test_a_longer_batch_first_gives_back_the_blocks_of_the_shorter_products(host, monkeypatch, kind, longer, freed):
    calls, x = [], torch.zeros(4, 8)
    monkeypatch.setattr(KO, "_free_pool", lambda: calls.append(1))
    monkeypatch.setattr(KO, "_frame", lambda: (types.SimpleNamespace(outputs = None), False))
    for tokens in (24, 24, 24, longer, 24):
        KO.step_begin(tokens)
        KO.keep(kind, [x])
    assert len(calls) == freed


@pytest.mark.parametrize("share, tried", [(0.05, True), (0.4, False)])
def test_no_nf4_product_is_tried_where_the_link_is_full(host, monkeypatch, share, tried):
    from unsloth_zoo import block_swap_layer_major as lm

    class Swap:
        pass

    now, x, swap = [0.0], torch.zeros(4, 8), Swap()
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    monkeypatch.setattr(KO, "_SWAPS", weakref.WeakSet())
    monkeypatch.setattr(lm, "swap_totals", lambda s: {"stall_ms": share * 1e3 * now[0]} if s is swap else None)
    KO.layers_offloaded(swap)
    for _ in range(9):
        monkeypatch.setattr(KO, "_frame", lambda frame = types.SimpleNamespace(outputs = None): (frame, False))
        KO.step_begin(1000, clock = lambda: now[0])
        KO.keep("linear_attention", [x])
        KO.keep("nf4_wide", [x])
        now[0] += 2
    assert KO.KEPT_OUTPUT_STATS["kept_linear_attention"]
    assert bool(KO.KEPT_OUTPUT_STATS["kept_nf4_wide"]) == tried and KO.KEPT_OUTPUT_STATS["link_full"] == (not tried)


def test_the_shared_ram_budget_leaves_a_quarter_free(monkeypatch):
    from unsloth_zoo import memory_budget as mb
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising = False)
    monkeypatch.setattr(mb, "host_memory_bytes", lambda: (64 << 30, 40 << 30))
    assert mb.spare_host_ram_bytes() == 24 << 30 and mb.spare_host_ram_bytes(0.5) == 8 << 30
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert mb.spare_host_ram_bytes() == 12 << 30
    monkeypatch.setattr(mb, "host_memory_bytes", lambda: (64 << 30, 10 << 30))
    assert mb.spare_host_ram_bytes() == mb.spare_host_ram_bytes(held = 1 << 30) == 0
    monkeypatch.setattr("unsloth_zoo.saved_attention.host_pool_bytes", lambda *_: 8 << 30)
    assert KO._Cuda().spare_ram() == 5 << 30


def _nf4_layer(ends, seed = 1, between = lambda: None):
    from unsloth_zoo.temporary_patches import moe_nf4_grouped as nf
    if nf._OP is None:
        pytest.skip("needs NF4 ops")
    g = torch.Generator().manual_seed(seed)

    def stack(k, n):
        scale = torch.rand(3 * k * n // 64, generator = g) * 0.1
        code = torch.linspace(-1, 1, 16)
        packed = torch.randint(256, (3 * k * n // 2,), dtype = torch.uint8, generator = g)
        return packed, scale, code, scale, code, scale, torch.tensor(ends, dtype = torch.int32), k, n, False, 64, 1, False, 1

    one, two, down = stack(32, 16), stack(32, 16), stack(16, 32)

    def layer(x):
        rows = x.reshape(-1, 32)
        gate = nf._OP(rows, *one)
        between()
        return x + nf._OP(F.silu(gate) * nf._OP(rows, *two), *down).tanh().view(x.shape)
    return layer


def _reentrant(kind):
    from unsloth_zoo import gradient_checkpointing as gc
    if kind == "unsloth":
        return gc.unsloth_gradient_checkpoint
    function = gc._routing_checkpoint_function(torch.utils.checkpoint.CheckpointFunction)
    return lambda layer, x: function.apply(layer, True, x)


@pytest.mark.parametrize("ckpt", ["unsloth", "torch"])
@pytest.mark.parametrize("experts, tiles", [("nf4", 1), ("nf4", 3), ("packed", 3)])
def test_a_chain_of_tiled_layers_takes_each_tiles_own_products(host, monkeypatch, ckpt, experts, tiles):
    from unsloth_zoo.sequence_tiling import tiled_call
    monkeypatch.setattr(KO, "LINEARS", [True])
    run, g = _reentrant(ckpt), torch.Generator().manual_seed(0)
    if experts == "nf4":
        layers = [_nf4_layer([1, 2, 12 // tiles], seed) for seed in range(4)]
        x0 = torch.randn(1, 12, 32, generator = g).to(torch.bfloat16)
    else:
        layers = [lambda x, m = m: m(x.reshape(-1, H)).view(x.shape) for m in _model(4)[0]]
        x0 = torch.randn(1, 24, H, generator = g)

    def step():
        KO.step_begin(24)
        h = x = x0.clone().requires_grad_()
        for layer in layers:
            h = run(lambda t, layer = layer: tiled_call(layer, t, n_tiles = tiles), h)
        h.float().square().sum().backward()
        return h.detach(), x.grad

    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "0")
    want = step()
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    for _ in range(3):
        got = step()
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    first = "taken_nf4_wide" if experts == "nf4" else "taken_experts"
    # Two steps take; a tile is computed again in the layer's backward.
    assert KO.KEPT_OUTPUT_STATS[first] == 2 * 4 * tiles * (1 if tiles == 1 else 2)


def test_a_replay_that_failed_does_not_shift_the_next_one(host, monkeypatch):
    monkeypatch.setattr(KO, "LINEARS", [True])
    broken, x0 = [False], torch.randn(12, 32).to(torch.bfloat16)

    def between():
        if broken[0]:
            raise RuntimeError("stop")

    layer = _nf4_layer([1, 2, 12], between = between)

    def step(fail):
        KO.step_begin(24)
        x = x0.clone().requires_grad_()
        loss = _reentrant("unsloth")(layer, x).float().sum()
        if fail:
            broken[0] = True
            with pytest.raises(RuntimeError, match = "stop"):
                loss.backward(retain_graph = True)
            broken[0] = False
        loss.backward()
        return x.grad

    want = step(False)
    step(False)
    assert torch.equal(step(True), want) and KO.KEPT_OUTPUT_STATS["taken_nf4_narrow"] == 2 + 1 + 2


class _TanhMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, down, leave_out):
        def product(kind, x, w):
            saved = KO.take(kind, [(x.shape[0], w.shape[1])], x.dtype)
            if saved is not None:
                return saved[0].read()
            y = x @ w
            KO.keep(kind, [y])
            return y
        h = torch.tanh(product("linear_wide", x, up))
        ctx.save_for_backward(h, up, down)
        return x.new_full(x.shape, float("nan")) if leave_out else product("linear", h, down)

    @staticmethod
    def backward(ctx, dy):
        h, up, down = ctx.saved_tensors
        return (dy @ down.t() * (1 - h * h)) @ up.t(), None, None, None


class _OffloadedLayer(torch.nn.Module):
    def __init__(self, seed):
        from unsloth_zoo import block_swap as bs
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.up, self.down = torch.randn(16, 32, generator = g), torch.randn(32, 16, generator = g)
        swap = bs.BlockSwap.__new__(bs.BlockSwap)
        swap._leave = lambda i, module, output: output
        self.register_forward_hook(swap._post(0))

    def forward(self, x):
        from unsloth_zoo.gradient_checkpointing import gradient_checkpoint_replay_module
        return x + _TanhMLP.apply(x, self.up, self.down, gradient_checkpoint_replay_module() is self)


def test_an_mlp_output_the_replay_leaves_out_is_not_kept(host, monkeypatch):
    layers, x0 = [_OffloadedLayer(seed) for seed in range(4)], torch.randn(12, 16)

    def step():
        KO.step_begin(12)
        KO.KEPT_OUTPUT_STATS.clear()
        h = x = x0.clone().requires_grad_()
        for layer in layers:
            h = _reentrant("unsloth")(layer.__call__, h)
        h.square().sum().backward()
        s = KO.KEPT_OUTPUT_STATS
        assert torch.equal(h, want[0]) and torch.equal(x.grad, want[1])
        return [s[k] for k in ("kept_linear_wide", "taken_linear_wide", "kept_linear", "taken_linear")]

    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "0")
    h = x = x0.clone().requires_grad_()
    for layer in layers:
        h = layer(h)
    h.square().sum().backward()
    want = h.detach(), x.grad
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "1")
    assert [step() for _ in range(4)][1:] == [[4, 4, 0, 0]] * 3
    assert not KO._STATE.used["linear"] and not KO._STATE.layer["linear"]
    seen = []
    observer = layers[2].register_forward_hook(lambda module, args, output: seen.append(output))
    assert [step() for _ in range(4)][2:] == [[4, 4, 1, 1]] * 2
    assert len(seen) == 8 and all(torch.isfinite(output).all() for output in seen)
    observer.remove()
    assert [step() for _ in range(3)][1:] == [[4, 4, 0, 0]] * 2


def _trial(monkeypatch, gains, steps = 40, tokens = lambda step: 1000):
    monkeypatch.setenv("UNSLOTH_GC_KEEP_OUTPUTS", "auto")
    now, x, got = [0.0], torch.zeros(4, 8), ()
    for step in range(steps):
        monkeypatch.setattr(KO, "_frame", lambda frame = types.SimpleNamespace(outputs = None): (frame, False))
        KO.step_begin(tokens(step), clock = lambda: now[0])
        before = dict(KO.KEPT_OUTPUT_STATS)
        for kind in gains:
            KO.keep(kind, [x])
        got = tuple(k for k in gains if KO.KEPT_OUTPUT_STATS["kept_" + k] > before.get("kept_" + k, 0))
        now[0] += (1 - sum(gains[k] for k in got)) * tokens(step) / 1000
    return got


@pytest.mark.parametrize("narrow, wide, ends", [
    (-0.04, 0.0, ("linear_attention",)), (-0.03, -0.004, ("linear_attention",)), (0.0, 0.0, ("linear_attention",)),
    (0.06, -0.03, ("linear_attention", "nf4_narrow")), (0.06, 0.06, ("linear_attention", "nf4_narrow", "nf4_wide")),
    (-0.02, 0.05, ("linear_attention", "nf4_narrow", "nf4_wide"))])
@pytest.mark.parametrize("longer", [None, 11])
def test_nf4_products_never_leave_training_slower_than_without_them(host, monkeypatch, narrow, wide, ends, longer):
    gains = {"linear_attention": 0.1, "nf4_narrow": narrow, "nf4_wide": wide}
    tokens = (lambda step: 1000) if longer is None else (lambda step: 1000 if step < longer else 1200)
    assert _trial(monkeypatch, gains, tokens = tokens) == ends


@pytest.mark.parametrize("rounded, kept", [(False, True), (True, False)])
def test_the_ram_rule_counts_what_torch_page_locks(host, monkeypatch, rounded, kept):
    monkeypatch.setattr(KO, "LINEARS", [True])
    host.quarter = 1500
    if rounded:
        monkeypatch.setattr(host, "block_bytes", lambda n: 1 << (n - 1).bit_length())
    x = torch.zeros(1, 1040, dtype = torch.uint8)
    for _ in range(3):
        monkeypatch.setattr(KO, "_frame", lambda frame = types.SimpleNamespace(outputs = None): (frame, False))
        KO.step_begin(24)
        KO.keep("nf4_wide", [x])
    assert bool(KO.KEPT_OUTPUT_STATS["kept_nf4_wide"]) == kept


@pytest.mark.parametrize("exact", [False, True])
def test_block_bytes_follow_torchs_allocator(monkeypatch, exact):
    from unsloth_zoo import gradient_checkpointing as gc
    monkeypatch.setattr(gc, "_host_alloc_policy", lambda: (4 << 20 if exact else float("inf"), float("inf")))
    assert KO._Cuda().block_bytes(17 << 20) == (18 << 20 if exact else 32 << 20)


def test_the_end_of_training_gives_the_ram_back_and_stops_keeping(host, monkeypatch):
    from unsloth_zoo.gradient_checkpointing import reset_unsloth_gradient_checkpointing_buffers
    freed = []
    monkeypatch.setattr(KO, "_free_pool", lambda: freed.append(1))
    layers, x = _model(2)
    for _ in range(2):
        KO.step_begin(24)
        _run(layers, x)
    taken = host.taken
    assert taken
    reset_unsloth_gradient_checkpointing_buffers()
    _run(layers, x)
    assert freed == [1] and host.taken == taken
    reset_unsloth_gradient_checkpointing_buffers()
    assert freed == [1]
