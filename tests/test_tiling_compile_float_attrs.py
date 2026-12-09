# SPDX-License-Identifier: AGPL-3.0-only
"""Float module attributes (Mixtral's jitter_noise, a router scale) must not break dynamic fullgraph compiles of a
tiled block. With dynamic shapes they become SymFloats; read first inside a checkpointed tile, Dynamo used to fail
with "lift_tracked_freevar_to_input should not be called on root SubgraphTracer"."""
import copy
import importlib
import re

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
    assert set(state.float_attrs) == {("", "jitter_noise", None), ("up", "scale", None)}


class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = JitterMLP()

    def forward(self, x):
        return self.mlp(x)


def test_lora_scaling_tiled_fullgraph_dynamic(monkeypatch):
    # LoRA's scaling dict holds floats read inside the tile; revalidate (trainer init) collects them.
    peft = pytest.importorskip("peft")
    monkeypatch.setenv("UNSLOTH_TILED_COMPILE", "unroll")
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = Wrapper()
    R.install(model, "rows:4", modules = ["mlp"], verbose = False)
    model = peft.get_peft_model(model, peft.LoraConfig(target_modules = ["lin", "down"], r = 4, lora_alpha = 8))
    R.revalidate(model, verbose = False)
    mlp = model.base_model.model.mlp
    assert ("down", "scaling", "default") in mlp.__dict__["_unsloth_tiling"].float_attrs
    for name, p in mlp.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p)
    ref = copy.deepcopy(mlp)
    R.uninstall(ref)
    mlp.train().compile(backend = "aot_eager", fullgraph = True, dynamic = True)
    for _ in range(2):
        x = torch.randn(1, 16, 8)
        torch.testing.assert_close(mlp(x), ref(x), rtol = 1e-5, atol = 1e-6)


def test_stale_float_attr_paths_are_skipped():
    model = JitterMLP()
    R.install_module(model, "rows:4")
    state = model.__dict__["_unsloth_tiling"]
    state.float_attrs += (("gone", "scale", None), ("up", "missing", "default"), ("", "jitter_noise", "k"))
    R._realize_float_attrs(model, state)


class UnusedFloatMLP(JitterMLP):
    def __init__(self):
        super().__init__()
        self.metric = 0.0  # written every step, never read by forward


_TORCH_VERSION = tuple(int(v) for v in re.findall(r"\d+", torch.__version__)[:2])


def _count_unused_float_graphs(monkeypatch, dynamic, grad, steps = 4):
    monkeypatch.setenv("UNSLOTH_TILED_COMPILE", "unroll")
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = UnusedFloatMLP().train()
    R.install_module(model, "rows:4")
    assert ("", "metric", None) in model.__dict__["_unsloth_tiling"].float_attrs
    model.compile(backend = "aot_eager", fullgraph = True, dynamic = dynamic)
    torch._dynamo.utils.counters.clear()
    x = torch.randn(1, 16, 8)
    with torch.set_grad_enabled(grad):
        for step in range(steps):
            model.metric = float(step)
            model(x)
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


@pytest.mark.parametrize("dynamic", [False, None, True])
@pytest.mark.parametrize("grad", [True, False])
def test_unused_float_attr_adds_no_recompile(monkeypatch, dynamic, grad):
    # Floats only become SymFloats when the compile can make them dynamic; elsewhere realizing every collected
    # float would guard on values forward never reads (dynamic=False then recompiles on each change).
    if grad and _TORCH_VERSION < (2, 7):
        pytest.skip("torch 2.6 specializes a realized float no tensor op reads, so each change recompiles")
    graphs = _count_unused_float_graphs(monkeypatch, dynamic, grad)
    if not grad or (_TORCH_VERSION >= (2, 8) and dynamic is not None):
        assert graphs == 1
    else:
        # The first change makes the float dynamic, then it stays one graph (before torch 2.8 also for dynamic=False).
        assert graphs <= 2


@pytest.mark.parametrize("dynamic", [None, True])
def test_specialized_floats_skip_realization(monkeypatch, dynamic):
    # With specialize_float, or Inductor cudagraphs on, Dynamo never makes floats SymFloats: reading an unused
    # float would only add a value guard and recompile on every change.
    with torch._dynamo.config.patch(specialize_float = True):
        assert _count_unused_float_graphs(monkeypatch, dynamic, True) == 1
    inductor_config = importlib.import_module("torch._inductor.config")
    with inductor_config.patch({"triton.cudagraphs": True}):
        assert _count_unused_float_graphs(monkeypatch, dynamic, True) == 1


@pytest.mark.parametrize("dynamic", [None, True, False])
def test_changing_used_float_attr_tiled_fullgraph(monkeypatch, dynamic):
    # A float forward reads that changes between steps becomes a SymFloat on its second compile (before torch 2.8
    # whatever `dynamic` is), so it must be realized outside the checkpointed tiles on every torch version.
    monkeypatch.setenv("UNSLOTH_TILED_COMPILE", "unroll")
    torch._dynamo.reset()
    torch.manual_seed(0)
    model = JitterMLP().train()
    ref = copy.deepcopy(model)
    R.install_module(model, "rows:4")
    model.compile(backend = "aot_eager", fullgraph = True, dynamic = dynamic)
    for step in range(3):
        model.up.scale = ref.up.scale = 0.5 + 0.25 * step
        model.zero_grad(set_to_none = True)
        ref.zero_grad(set_to_none = True)
        x = torch.randn(1, 16, 8, requires_grad = True)
        xr = x.detach().clone().requires_grad_()
        actual, expected = model(x), ref(xr)
        actual.square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(actual, expected, rtol = 1e-5, atol = 1e-6)
        torch.testing.assert_close(x.grad, xr.grad, rtol = 1e-5, atol = 1e-6)
