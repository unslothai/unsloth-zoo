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


import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import unsloth_zoo.routing_replay as rr

HIDDEN, EXPERTS, TOP_K, TOKENS = 8, 8, 2, 5
# Above the default recompile limit (8): a graph per layer runs the last layers eagerly.
LAYERS = 10


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    rr.reset_routing_replay()
    rr._SIGNATURE_PROJECTIONS.clear()
    torch._dynamo.reset()
    yield rr
    torch._dynamo.reset()
    rr.reset_routing_replay()


class Qwen3MoeTopKRouter(torch.nn.Module):
    norm_topk_prob = True

    def __init__(self, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(torch.randn(EXPERTS, HIDDEN, generator = generator))

    def forward(self, x):
        logits = F.linear(x, self.weight)
        weights, ids = logits.softmax(-1).topk(TOP_K, -1)
        return logits, weights / weights.sum(-1, keepdim = True), ids


def _moe_forward(self, x):
    _, weights, ids = self.router(x)
    picked = self.experts[ids]
    return x + (weights.unsqueeze(-1) * picked * x.unsqueeze(1).sin()).sum(1), ids


class _Moe(torch.nn.Module):
    forward_fn = staticmethod(_moe_forward)

    def __init__(self, seed):
        super().__init__()
        self.router = Qwen3MoeTopKRouter(seed)
        generator = torch.Generator().manual_seed(1000 + seed)
        self.experts = torch.nn.Parameter(torch.randn(EXPERTS, HIDDEN, generator = generator))

    def forward(self, x):
        return _Moe.forward_fn(self, x)


class _Layer(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.mlp = _Moe(seed)

    def forward(self, x):
        return self.mlp(x)


class _Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(16, HIDDEN)
        self.layers = torch.nn.ModuleList([_Layer(i) for i in range(LAYERS)])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Decoder()


def _forced(step, passes):
    rows = [[(r + step) % EXPERTS, (r + step + 3) % EXPERTS] for r in range(LAYERS * passes)]
    return torch.tensor(rows).unsqueeze(0).expand(TOKENS, -1, -1).contiguous()


def _run(replay, compiled, use_reentrant, passes, backend = "aot_eager", steps = 2):
    replay.reset_routing_replay()
    torch._dynamo.reset()
    model = _Model()
    assert replay.install_routing_replay(model) == LAYERS
    for layer in model.model.layers:
        layer.mlp.router._unsloth_replay_formula = "softmax_renorm"
    replay._STATE.passes, replay._STATE.num_layers = passes, LAYERS
    _Moe.forward_fn = staticmethod(torch.compile(_moe_forward, backend = backend) if compiled else _moe_forward)
    results = []
    try:
        for step in range(steps):
            forced = _forced(step, passes)
            replay._STATE.in_forward = True
            replay._STATE.visits = {}
            replay._STATE.current = forced
            if replay._STATE.recomputed:
                replay._STATE.pending.clear()
                replay._STATE.recomputed = False
            replay._STATE.record = {}
            replay._STATE.pending.append(replay._STATE.record)
            replay._STATE.has_pending = True
            x = torch.linspace(-1, 1, TOKENS * HIDDEN).reshape(TOKENS, HIDDEN).requires_grad_()
            h, routed = x, []
            for visit in range(passes):
                for layer in model.model.layers:
                    h, ids = checkpoint(layer, h, use_reentrant = use_reentrant)
                    routed.append(ids)
            replay._STATE.in_forward = False
            replay._STATE.record = None
            replay._STATE.current = None
            (h * torch.arange(1.0, HIDDEN + 1)).sum().backward()
            grads = [x.grad] + [p.grad.clone() for p in model.parameters() if p.grad is not None]
            model.zero_grad()
            results.append((torch.stack(routed, 1), forced, grads))
        graphs = torch._C._dynamo.eval_frame._debug_get_cache_entry_list(_moe_forward.__code__)
        return results, len(graphs)
    finally:
        _Moe.forward_fn = staticmethod(_moe_forward)


@pytest.mark.parametrize("passes", [1, 2])
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_one_graph_for_every_layer_visit_and_recompute(replay, passes, use_reentrant):
    reference, _ = _run(replay, compiled = False, use_reentrant = True, passes = passes)
    results, graphs = _run(replay, compiled = True, use_reentrant = use_reentrant, passes = passes)
    # Reentrant: the no-grad forward is its own graph; the recompute is the training graph.
    assert graphs == (2 if use_reentrant else 1), graphs
    for (routed, forced, grads), (_, _, want) in zip(results, reference):
        assert torch.equal(routed.sort(-1).values, forced.sort(-1).values)
        assert len(grads) == len(want)
        for got, ref in zip(grads, want):
            torch.testing.assert_close(got, ref, rtol = 0, atol = 0)


def test_one_graph_under_inductor(replay):
    reference, _ = _run(replay, compiled = False, use_reentrant = True, passes = 1)
    results, graphs = _run(replay, compiled = True, use_reentrant = False, passes = 1, backend = "inductor")
    assert graphs == 1, graphs
    for (routed, forced, grads), (_, _, want) in zip(results, reference):
        assert torch.equal(routed.sort(-1).values, forced.sort(-1).values)
        for got, ref in zip(grads, want):
            torch.testing.assert_close(got, ref)


@pytest.mark.parametrize("default_device", ["meta", "cpu"])
def test_install_under_a_default_device_keeps_the_layer_tensor_on_the_cpu(replay, default_device):
    # A meta (or GPU) default device at install time must not move the hook's layer tensor: on meta the compiled
    # forward would run the fake route op (uninitialised ids), on a GPU it would sync once per router call.
    model = _Model()
    with torch.device(default_device):
        assert replay.install_routing_replay(model) == LAYERS
    router = model.model.layers[3].mlp.router
    router._unsloth_replay_formula = "softmax_renorm"
    hook = next(iter(router._forward_hooks.values()))
    cells = [c.cell_contents for c in hook.__closure__ or () if torch.is_tensor(c.cell_contents)]
    assert [t.device.type for t in cells] == ["cpu"]
    fn = torch.compile(lambda x: model.model.layers[3](x), backend = "aot_eager", fullgraph = True)
    forced = _forced(0, 1)
    replay._STATE.in_forward = True
    replay._STATE.current = forced
    _, ids = fn(torch.linspace(-1, 1, TOKENS * HIDDEN).reshape(TOKENS, HIDDEN))
    replay._STATE.in_forward = False
    assert torch.equal(ids.sort(-1).values, forced[:, 3].sort(-1).values)
