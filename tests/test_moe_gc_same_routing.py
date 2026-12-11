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

"""Replay must match the no-grad pass's experts; compile rounding can flip top-k in grad mode."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import unsloth_zoo.gradient_checkpointing as gcm
from unsloth_zoo.gradient_checkpointing import (
    MOE_GC_ROUTING_STATS,
    Unsloth_Gradient_Checkpointer,
    Unsloth_Offloaded_Gradient_Checkpointer,
    moe_checkpoint_routing,
)

T, H, E, K = 24, 8, 6, 2


class ToyMoE(torch.nn.Module):
    def __init__(self, seed = 0, flip_in_grad_mode = True):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.router = torch.nn.Parameter(torch.randn(H, E, generator = g))
        self.experts = torch.nn.Parameter(torch.randn(E, H, H, generator = g) * 0.3)
        # Added to the logits only in grad mode: a large swing, so many tokens change experts in the replay.
        self.register_buffer("swing", torch.randn(E, generator = g) * 3.0)
        self.flip_in_grad_mode = flip_in_grad_mode

    def forward(self, x):
        logits = x @ self.router
        if self.flip_in_grad_mode and torch.is_grad_enabled():
            logits = logits + self.swing
        probs = torch.softmax(logits.float(), dim = -1)
        weights, index = torch.topk(probs, K, dim = -1)
        weights = (weights / weights.sum(-1, keepdim = True)).to(x.dtype)
        index, weights = moe_checkpoint_routing(self, index, weights)
        per_expert = torch.einsum("th,ehd->ted", x, self.experts)                 # [T, E, H]
        picked = per_expert.gather(1, index.unsqueeze(-1).expand(-1, -1, H))     # [T, K, H]
        return x + (picked * weights.unsqueeze(-1)).sum(1)


def _no_grad_routing(layer, x):
    with torch.no_grad():
        logits = x @ layer.router
        return torch.topk(torch.softmax(logits.float(), -1), K, -1).indices


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING", raising = False)
    MOE_GC_ROUTING_STATS.clear()
    yield
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None


def _run(layer, x, checkpointer, fn = None):
    fn = fn or layer
    x = x.detach().clone().requires_grad_(True)
    layer.zero_grad(set_to_none = True)
    out = checkpointer.apply(fn, x) if checkpointer is not None else fn(x)
    loss = (out.float() ** 2).sum()
    loss.backward()
    return loss.detach(), layer.experts.grad.clone(), x.grad.clone()


def _reference(seed, x):
    """No checkpoint, the first pass's routing (no swing) differentiated directly."""
    ref = ToyMoE(seed, flip_in_grad_mode = False)
    return _run(ref, x, None)


@pytest.mark.parametrize("checkpointer", [Unsloth_Gradient_Checkpointer, Unsloth_Offloaded_Gradient_Checkpointer])
def test_replay_reuses_first_pass_routing_eager(checkpointer):
    torch.manual_seed(0)
    x = torch.randn(T, H)
    layer = ToyMoE(0)
    flipped = int((_no_grad_routing(layer, x).sort(-1).values
                   != torch.topk(torch.softmax((x @ layer.router + layer.swing).float(), -1), K, -1).indices.sort(-1).values)
                  .any(-1).sum())
    assert flipped > 0   # the toy really routes differently in grad mode
    loss, g_exp, g_x = _run(layer, x, checkpointer)
    ref_loss, ref_exp, ref_x = _reference(0, x)
    assert torch.equal(loss, ref_loss)
    torch.testing.assert_close(g_exp, ref_exp)        # expert grads: the routing the loss used
    assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1


def test_kill_switch_keeps_replay_routing(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GC_SAME_ROUTING", "0")
    torch.manual_seed(0)
    x = torch.randn(T, H)
    _, g_exp, _ = _run(ToyMoE(0), x, Unsloth_Gradient_Checkpointer)
    _, ref_exp, _ = _reference(0, x)
    assert not torch.allclose(g_exp, ref_exp)
    assert MOE_GC_ROUTING_STATS["reused"] == 0


def test_unchanged_routing_is_bitwise_identical():
    """No flip: checkpointed grads equal the plain (no-checkpoint) grads bit for bit."""
    torch.manual_seed(1)
    x = torch.randn(T, H)
    a = _run(ToyMoE(1, flip_in_grad_mode = False), x, Unsloth_Gradient_Checkpointer)
    b = _reference(1, x)
    for u, v in zip(a, b):
        assert torch.equal(u, v)
    assert MOE_GC_ROUTING_STATS["reused"] == 1


def test_no_frame_returns_same_objects():
    layer = ToyMoE(0)
    idx, w = torch.zeros(T, K, dtype = torch.long), torch.ones(T, K)
    with torch.no_grad():
        a, b = moe_checkpoint_routing(layer, idx, w)
    assert a is idx and b is w
    layer.eval()
    with gcm._checkpoint_routing_scope(gcm.CheckpointRoutingFrame(), False):
        a, b = moe_checkpoint_routing(layer, idx, w)
    assert a is idx and b is w and MOE_GC_ROUTING_STATS["stored"] == 0


def test_grad_mode_trial_in_first_pass_does_not_store():
    """Block compile runs a grad-mode trial inside the checkpoint's no-grad first pass: not the loss's forward."""
    torch.manual_seed(0)
    x = torch.randn(T, H)
    layer = ToyMoE(0)

    def with_trial(h):
        if not torch.is_grad_enabled():
            with torch.enable_grad():
                layer(h.detach().requires_grad_())
        return layer(h)
    _, g_exp, _ = _run(layer, x, Unsloth_Gradient_Checkpointer, with_trial)
    _, ref_exp, _ = _reference(0, x)
    torch.testing.assert_close(g_exp, ref_exp)
    assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1


def test_mismatched_entry_falls_back():
    layer = ToyMoE(0)
    frame = gcm.CheckpointRoutingFrame()
    frame.entries.append((torch.zeros(3, K, dtype = torch.long), torch.ones(3, K)))
    frame.replaying = True
    idx, w = torch.zeros(T, K, dtype = torch.long), torch.ones(T, K)
    with gcm._checkpoint_routing_scope(frame, True):
        a, b = moe_checkpoint_routing(layer, idx, w)
    assert a is idx and b is w and MOE_GC_ROUTING_STATS["mismatch"] == 1


def test_dense_weights_straight_through():
    """Dense [T, E] scores take first-pass values; gradient flows only for same-set tokens."""
    idx0 = torch.tensor([[0, 1], [2, 3]])
    w0 = torch.tensor([[0.6, 0.4, 0.0, 0.0], [0.0, 0.0, 0.7, 0.3]])
    idx1 = torch.tensor([[0, 2], [3, 2]])  # token 0 changed set, token 1 same set in another order
    w1 = torch.tensor([[0.5, 0.0, 0.5, 0.0], [0.0, 0.0, 0.6, 0.4]], requires_grad = True)
    out = gcm._blend_checkpoint_routing(idx1, w1, idx0, w0)
    assert torch.equal(out.detach(), w0)
    out.sum().backward()
    assert torch.equal(w1.grad, torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]))


def test_aligned_weights_slot_matching():
    idx0 = torch.tensor([[3, 1], [3, 1]])
    w0 = torch.tensor([[0.7, 0.3], [0.7, 0.3]])
    # Token 0: same set, slots swapped. Token 1: expert 3 dropped, expert 5 replay-only.
    idx1 = torch.tensor([[1, 3], [1, 5]])
    w1 = torch.tensor([[0.4, 0.6], [0.4, 0.6]], requires_grad = True)
    out = gcm._blend_checkpoint_routing(idx1, w1, idx0, w0)
    assert torch.equal(out.detach(), w0)
    (out * torch.tensor([[10.0, 1.0], [10.0, 1.0]])).sum().backward()
    # Token 0: expert 3 (stored slot 0, x10) is replay slot 1, expert 1 (x1) is replay slot 0. Token 1: no gradient.
    assert torch.equal(w1.grad, torch.tensor([[1.0, 10.0], [0.0, 0.0]]))


def test_aligned_repeated_masked_ids_need_the_same_set_both_ways():
    """E = 8 masks a slot with id 8. First pass [0, 8, 8], replay [0, 1, 8]: every replay id is in the
    stored row and every stored id is in the replay row, but expert 1 is new, so no router gradient."""
    idx0 = torch.tensor([[0, 8, 8], [0, 8, 8]])
    w0 = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    idx1 = torch.tensor([[0, 1, 8], [8, 0, 8]])   # token 0 gained expert 1, token 1 same multiset reordered
    w1 = torch.tensor([[0.6, 0.4, 0.0], [0.0, 1.0, 0.0]], requires_grad = True)
    out = gcm._blend_checkpoint_routing(idx1, w1, idx0, w0)
    assert torch.equal(out.detach(), w0)
    (out * torch.tensor([[10.0, 2.0, 3.0], [10.0, 2.0, 3.0]])).sum().backward()
    # Token 1: expert 0 (stored slot 0, x10) is replay slot 1. Masked slots route nowhere, so only token 0 matters.
    assert w1.grad[0].tolist() == [0.0, 0.0, 0.0]
    assert w1.grad[1, 1].item() == 10.0


def test_aligned_nonfinite_slot_stays_in_its_slot():
    """A nonfinite value in one slot (masked or overflowed) must not turn another slot's value or gradient NaN."""
    idx0 = torch.tensor([[0, 8]])
    w0 = torch.tensor([[1.0, 0.0]])
    w1 = torch.tensor([[1.0, float("inf")]], requires_grad = True)
    out = gcm._blend_checkpoint_routing(torch.tensor([[0, 8]]), w1, idx0, w0)
    assert torch.isfinite(out[0, 0])
    out[0, 0].backward()
    assert w1.grad.tolist() == [[1.0, 0.0]]
    # Overflowed upstream gradient on one slot of a reordered row: the other slot keeps its finite gradient.
    w1 = torch.tensor([[0.4, 0.6]], dtype = torch.float16, requires_grad = True)
    out = gcm._blend_checkpoint_routing(torch.tensor([[1, 0]]), w1, torch.tensor([[0, 1]]), w1.detach().flip(-1))
    out.backward(torch.tensor([[float("inf"), 1.0]], dtype = torch.float16))
    assert w1.grad[0, 0].item() == 1.0 and w1.grad[0, 1].item() == float("inf")


def _softmax_topk_renorm(logits, k, index = None):
    """Qwen3-MoE routing: softmax over experts, top-k (or the given ids), renormalized over the chosen set."""
    probs = torch.softmax(logits, dim = -1)
    if index is None:
        _, index = torch.topk(probs, k, dim = -1)
    picked = probs.gather(-1, index)
    return index, picked / picked.sum(-1, keepdim = True)


def test_same_set_gradient_matches_the_fixed_expert_oracle_fp64():
    """Same set, other slot order: router grad matches oracle renormalized over first-pass ids."""
    torch.manual_seed(0)
    logits = torch.randn(5, 6, dtype = torch.float64)
    idx0, w0 = _softmax_topk_renorm(logits, 3)
    out_w = torch.randn(5, 3, dtype = torch.float64)
    replay = logits.clone().requires_grad_(True)
    idx1, w1 = _softmax_topk_renorm(replay, 3)
    idx1, w1 = idx1.flip(-1), w1.flip(-1)                     # same set, other slot order
    (gcm._blend_checkpoint_routing(idx1, w1, idx0, w0) * out_w).sum().backward()
    oracle = logits.clone().requires_grad_(True)
    (_softmax_topk_renorm(oracle, 3, idx0)[1] * out_w).sum().backward()
    torch.testing.assert_close(replay.grad, oracle.grad, rtol = 0, atol = 1e-12)


def test_changed_set_sends_no_gradient_to_a_replay_only_expert_fp64():
    """A 2e-7 nudge makes replay pick expert 2, unused by the loss: no router gradient from it."""
    logits = torch.tensor([[1.0, 0.5, 0.5 - 1e-7]], dtype = torch.float64)
    idx0, w0 = _softmax_topk_renorm(logits, 2)
    assert idx0.tolist() == [[0, 1]]
    replay = (logits + torch.tensor([[0.0, 0.0, 2e-7]], dtype = torch.float64)).requires_grad_(True)
    idx1, w1 = _softmax_topk_renorm(replay, 2)
    assert idx1.tolist() == [[0, 2]]
    out = gcm._blend_checkpoint_routing(idx1, w1, idx0, w0)
    assert torch.equal(out.detach(), w0)
    (out * torch.tensor([[2.0, 5.0]], dtype = torch.float64)).sum().backward()
    assert torch.equal(replay.grad, torch.zeros_like(replay.grad))


def test_constant_expert_outputs_give_zero_input_gradient_fp64():
    """All experts output 1: routing gradient must be 0 whatever the replay picks."""
    torch.manual_seed(0)
    x = torch.randn(64, H, dtype = torch.float64)
    router = torch.randn(H, E, dtype = torch.float64)
    swing = torch.randn(E, dtype = torch.float64) * 3.0
    idx0, w0 = _softmax_topk_renorm(x @ router, K)
    xr = x.clone().requires_grad_(True)
    idx1, w1 = _softmax_topk_renorm(xr @ router + swing, K)
    assert not torch.equal(idx0.sort(-1).values, idx1.sort(-1).values)   # some tokens changed set
    out = gcm._blend_checkpoint_routing(idx1, w1, idx0, w0)
    out.sum().backward()
    assert xr.grad.abs().max().item() < 1e-12


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_replay_reuses_first_pass_routing(backend):
    """The routing read sits in an opaque op: fullgraph, one graph per grad mode, no recompile per call."""
    import torch._dynamo
    torch._dynamo.reset()
    from torch._dynamo.utils import counters
    counters.clear()
    torch.manual_seed(0)
    x = torch.randn(T, H)
    layer = ToyMoE(0)
    compiled = torch.compile(layer.forward, backend = backend, fullgraph = True, dynamic = False)
    for _ in range(3):
        MOE_GC_ROUTING_STATS.clear()
        loss, g_exp, _ = _run(layer, x, Unsloth_Gradient_Checkpointer, compiled)
        ref_loss, ref_exp, _ = _reference(0, x)
        torch.testing.assert_close(loss, ref_loss)
        torch.testing.assert_close(g_exp, ref_exp)
        assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1
    assert sum(counters["graph_break"].values()) == 0
    assert counters["stats"]["unique_graphs"] == 2      # no-grad first pass + grad replay, nothing more
    # No frame (no checkpoint): the compiled grad-mode graph is reused and routes as the replay would.
    MOE_GC_ROUTING_STATS.clear()
    layer.flip_in_grad_mode = True
    _run(layer, x, None, compiled)
    assert counters["stats"]["unique_graphs"] == 2 and MOE_GC_ROUTING_STATS["reused"] == 0


def test_probe_forward_inside_trial_does_not_store():
    """A suspended frame keeps the no_grad LoRA probe run inside the grad trial out of replay."""
    torch.manual_seed(0)
    x = torch.randn(T, H)
    layer = ToyMoE(0)

    def with_trial_and_probe(h):
        if not torch.is_grad_enabled():
            with torch.enable_grad():
                with gcm.suspended_checkpoint_routing(), torch.no_grad():
                    layer.flip_in_grad_mode, keep = False, layer.flip_in_grad_mode
                    layer(h + layer.swing[:1])   # some other routing, as a probe of another graph would see
                    layer.flip_in_grad_mode = keep
                layer(h.detach().requires_grad_())
        return layer(h)
    _, g_exp, _ = _run(layer, x, Unsloth_Gradient_Checkpointer, with_trial_and_probe)
    _, ref_exp, _ = _reference(0, x)
    torch.testing.assert_close(g_exp, ref_exp)
    assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1
    assert MOE_GC_ROUTING_STATS["unmatched"] == 0


def _frames_alive():
    import gc as _gc
    _gc.collect()
    return [o for o in _gc.get_objects() if type(o) is gcm.CheckpointRoutingFrame]


@pytest.mark.parametrize("checkpointer", [Unsloth_Gradient_Checkpointer, Unsloth_Offloaded_Gradient_Checkpointer])
def test_no_backward_leaves_no_frame(checkpointer):
    """Eval, no_grad generate, a forward never backpropagated, or one that raised: nothing stays active or alive."""
    torch.manual_seed(0)
    x = torch.randn(T, H, requires_grad = True)
    layer = ToyMoE(0)
    before = len(_frames_alive())
    with torch.no_grad():                          # no_grad generate / reference pass
        checkpointer.apply(layer, x)
    layer.eval()
    checkpointer.apply(layer, x)                   # eval: nothing stored
    layer.train()
    out = checkpointer.apply(layer, x)             # trained forward, never backpropagated
    del out

    def boom(h):
        layer(h)
        raise ValueError("boom")
    with pytest.raises(ValueError):
        checkpointer.apply(boom, x)
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None
    assert len(_frames_alive()) == before
    # The next real step routes and replays as usual: no stale entry was applied.
    MOE_GC_ROUTING_STATS.clear()
    _, g_exp, _ = _run(layer, x, checkpointer)
    _, ref_exp, _ = _reference(0, x)
    torch.testing.assert_close(g_exp, ref_exp)
    assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1
    assert MOE_GC_ROUTING_STATS["mismatch"] == 0 and MOE_GC_ROUTING_STATS["unmatched"] == 0


def test_first_pass_never_reads():
    """Calls in a first pass (no grad, or a grad-mode trial) only store; only the replay reads."""
    layer = ToyMoE(0)
    frame = gcm.CheckpointRoutingFrame()
    frame.entries.append((torch.zeros(T, K, dtype = torch.long), torch.ones(T, K)))
    idx, w = torch.ones(T, K, dtype = torch.long), torch.full((T, K), 0.5)
    with gcm._checkpoint_routing_scope(frame, False):
        for grad in (False, True):
            with torch.set_grad_enabled(grad):
                a, b = moe_checkpoint_routing(layer, idx, w)
            assert a is idx and b is w
    assert MOE_GC_ROUTING_STATS["reused"] == 0 and len(frame.entries) == 2


@pytest.mark.parametrize("checkpointer", [Unsloth_Gradient_Checkpointer, Unsloth_Offloaded_Gradient_Checkpointer])
def test_second_backward_with_retained_graph_replays_the_same_routing(checkpointer):
    torch.manual_seed(0)
    x = torch.randn(T, H)
    layer = ToyMoE(0)
    xin = x.detach().clone().requires_grad_(True)
    loss = (checkpointer.apply(layer, xin).float() ** 2).sum()
    loss.backward(retain_graph = True)
    first = layer.experts.grad.clone()
    layer.zero_grad(set_to_none = True)
    loss.backward()
    second = layer.experts.grad.clone()
    _, ref_experts, _ = _reference(0, x)
    torch.testing.assert_close(first, ref_experts)
    torch.testing.assert_close(second, ref_experts)
    assert MOE_GC_ROUTING_STATS["reused"] == 2


def test_active_gpt_oss_bnb4bit_forward_applies_the_replay_routing():
    # GptOssExpertsBnb4bit.forward is rebound to the module-level torch_native_forward: the hook must live there.
    import ast
    import inspect
    import textwrap

    from unsloth_zoo.temporary_patches import gpt_oss

    tree = ast.parse(textwrap.dedent(inspect.getsource(gpt_oss.torch_native_forward)))
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_checkpoint_routing"
    ]
    assert len(calls) == 1


@pytest.mark.parametrize("backend", ["grouped_mm", "native_torch"])
def test_gpt_oss_v5_lora_forward_applies_the_replay_routing_once(monkeypatch, backend):
    """Non-4-bit GPT-OSS LoRA on transformers v5 assigns a native backend straight onto GptOssExperts.forward; that
    forward must route through the checkpoint hook exactly once per experts call."""
    import importlib
    import sys
    import types

    from unsloth_zoo.temporary_patches import gpt_oss

    class GptOssExperts(torch.nn.Module):
        def forward(self, hidden_states, router_indices = None, routing_weights = None):
            raise AssertionError("not patched")

    fake = types.ModuleType("transformers.models.gpt_oss.modeling_gpt_oss")
    fake.GptOssExperts = GptOssExperts
    monkeypatch.setitem(sys.modules, "transformers.models.gpt_oss.modeling_gpt_oss", fake)
    # Import the parent package rather than relying on an earlier test to have done it (order-dependent under xdist).
    parent = importlib.import_module("transformers.models.gpt_oss")
    monkeypatch.setattr(parent, "modeling_gpt_oss", fake, raising = False)
    monkeypatch.setattr(gpt_oss, "_normalized_unsloth_model_name", lambda: "gpt_oss")
    monkeypatch.setattr(gpt_oss, "_is_gpt_oss_4bit_load", lambda: False)
    monkeypatch.setattr(gpt_oss, "_should_use_gpt_oss_bnb4bit", lambda: False)
    monkeypatch.setattr(gpt_oss, "_is_transformers_v5", lambda: True)
    monkeypatch.setattr(gpt_oss, "patch_param_wrapper_for_moe", lambda: None)
    monkeypatch.setattr(gpt_oss, "select_moe_backend_for_interleaved_gate_up", lambda: backend)
    seen = []
    monkeypatch.setattr(gpt_oss, "forward_native_grouped_mm", lambda self, h, i, w: ("grouped_mm", i, w))
    monkeypatch.setattr(gpt_oss, "forward_native_moe_loop", lambda self, h, i, w: ("native_torch", i, w))
    monkeypatch.setattr(gpt_oss, "_checkpoint_routing", lambda m, i, w: (seen.append(1), (i + 1, w * 2))[1])
    gpt_oss.patch_gpt_oss_moe_for_lora()
    which, i, w = GptOssExperts().forward(torch.zeros(2, 4), torch.tensor([[0, 1]]), torch.tensor([[0.5, 0.5]]))
    assert which == backend and len(seen) == 1
    assert torch.equal(i, torch.tensor([[1, 2]])) and torch.equal(w, torch.tensor([[1.0, 1.0]]))


def test_compiled_replay_leaves_the_stored_routing_intact():
    op = gcm._moe_checkpoint_route_op
    T, k = 64, 4
    idx0 = torch.randint(0, 8, (T, k))
    w0 = torch.rand(T, k)

    def g(i, w):
        idx, wt = op(i, w.detach(), True)
        return idx * 2 + 1, wt * 3.0

    from torch import _dynamo

    _dynamo.reset()
    try:
        frame = gcm.CheckpointRoutingFrame()
        frame.entries.append((idx0.clone(), w0.clone()))
        frame.replaying = True
        f = torch.compile(g, backend = "inductor", fullgraph = True)
        with gcm._checkpoint_routing_scope(frame, True):
            a, s = f(idx0, w0)
        assert torch.equal(a, idx0 * 2 + 1) and torch.equal(s, w0 * 3.0)
        assert torch.equal(frame.entries[0][0], idx0) and torch.equal(frame.entries[0][1], w0)
    finally:
        _dynamo.reset()
