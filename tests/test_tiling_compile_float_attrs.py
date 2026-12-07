# SPDX-License-Identifier: AGPL-3.0-only
"""Float module attributes (Mixtral's jitter_noise, a router scale) must not break dynamic fullgraph compiles of a
tiled block. With dynamic shapes they become SymFloats; read first inside a checkpointed tile, Dynamo used to fail
with "lift_tracked_freevar_to_input should not be called on root SubgraphTracer"."""
import copy

import pytest
import torch
from unsloth_zoo import tiling_registry as R


class Scaled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 16)
        self.scale = 0.5

    def forward(self, x):
        return self.lin(x) * self.scale


class JitterMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = Scaled()
        self.down = torch.nn.Linear(16, 8)
        self.jitter_noise = 0.0

    def forward(self, x):
        if self.training and self.jitter_noise > 0:
            x = x * torch.empty_like(x).uniform_(1.0 - self.jitter_noise, 1.0 + self.jitter_noise)
        return self.down(torch.nn.functional.gelu(self.up(x)))


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("mode", ["unroll", None])
def test_float_attrs_tiled_fullgraph_dynamic(monkeypatch, backend, mode):
    if mode is None:
        monkeypatch.delenv("UNSLOTH_TILED_COMPILE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_TILED_COMPILE", mode)
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = JitterMLP().train()
    ref = copy.deepcopy(model)
    R.install_module(model, "rows:4")
    model.compile(backend = backend, fullgraph = True, dynamic = True)
    torch._dynamo.utils.counters.clear()
    for _ in range(2):
        model.zero_grad(set_to_none = True)
        ref.zero_grad(set_to_none = True)
        x = torch.randn(1, 16, 8, requires_grad = True)
        xr = x.detach().clone().requires_grad_()
        actual, expected = model(x), ref(xr)
        actual.square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(actual, expected, rtol = 1e-5, atol = 1e-6)
        torch.testing.assert_close(x.grad, xr.grad, rtol = 1e-5, atol = 1e-6)
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol = 1e-5, atol = 1e-6)
    counters = torch._dynamo.utils.counters
    assert sum(counters["graph_break"].values()) == 0
    assert counters["stats"]["unique_graphs"] == 1  # no recompile on the second step


def test_float_attrs_collected_at_install():
    model = JitterMLP()
    R.install_module(model, "rows:4")
    state = model.__dict__["_unsloth_tiling"]
    assert set(state.float_attrs) == {("", "jitter_noise"), ("up", "scale")}
