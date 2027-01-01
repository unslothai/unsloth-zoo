# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import functools
import importlib.util
import os
import sys
import types

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo import compiler  # noqa: E402

hub_kernels = pytest.importorskip("transformers.integrations.hub_kernels")
if not hasattr(hub_kernels, "use_kernel_func_from_hub_with_fallback"):
    pytest.skip(reason = "transformers < 5.15 has no hub fallback decorator", allow_module_level = True)


def _original_decorator():
    fn = hub_kernels.use_kernel_func_from_hub_with_fallback
    return getattr(fn, "__wrapped__", fn)


def _torch_reference(x, dt, A, B, C, chunk_size, **kwargs):
    return x * 2


@pytest.fixture
def fake_mamba_ssm(monkeypatch):
    """The package root exports the kernel, as in the kernels-community layout."""
    traced = []

    def mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size, **kwargs):
        traced.append(torch.compiler.is_compiling())
        return x * 2

    pkg = types.ModuleType("mamba_ssm")
    pkg.mamba_chunk_scan_combined = mamba_chunk_scan_combined
    monkeypatch.setitem(sys.modules, "mamba_ssm", pkg)
    devices = getattr(hub_kernels, "_PACKAGE_SUPPORTED_DEVICES", None)
    if devices is not None:
        monkeypatch.setitem(devices, "mamba_ssm", ("cpu", "cuda"))
    return traced


def _modeling_module(decorated):
    module = types.ModuleType("transformers.models.unsloth_fake.modeling_unsloth_fake")
    module.mamba2_chunk_scan = decorated
    return module


def _compiled_caller(module):
    def block(x):
        y = x + 1
        return module.mamba2_chunk_scan(y, None, None, None, None, 4) + 1

    return torch.compile(block, backend = "eager")


def test_package_root_kernel_is_not_traced(fake_mamba_ssm):
    decorated = _original_decorator()("mamba_chunk_scan_combined", "mamba_ssm")(_torch_reference)
    module = _modeling_module(decorated)
    assert compiler.disable_hub_mamba_ssm_kernels(module) == 1
    assert compiler.disable_hub_mamba_ssm_kernels(module) == 0  # idempotent
    torch._dynamo.reset()
    x = torch.randn(4)
    torch.testing.assert_close(_compiled_caller(module)(x), (x + 1) * 2 + 1)
    assert fake_mamba_ssm and not any(fake_mamba_ssm), "the mamba_ssm kernel was traced by Dynamo"


def test_unpatched_kernel_is_traced_control(fake_mamba_ssm):
    decorated = _original_decorator()("mamba_chunk_scan_combined", "mamba_ssm")(_torch_reference)
    module = _modeling_module(decorated)
    torch._dynamo.reset()
    x = torch.randn(4)
    torch.testing.assert_close(_compiled_caller(module)(x), (x + 1) * 2 + 1)
    assert any(fake_mamba_ssm)


def test_torch_reference_stays_compiled(monkeypatch):
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    decorated = _original_decorator()("mamba_chunk_scan_combined", "mamba_ssm")(_torch_reference)
    module = _modeling_module(decorated)
    if isinstance(decorated, torch.nn.Module):
        pytest.skip(reason = "kernels installed: the Func layer is routed at call time instead")
    assert compiler.disable_hub_mamba_ssm_kernels(module) == 0
    assert module.mamba2_chunk_scan is decorated


def _selective_scan_module(monkeypatch, version, pointwise_on = ("cpu",)):
    monkeypatch.setattr(compiler, "_POINTWISE_SCAN_DEVICES", pointwise_on)
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    traced = []

    def mamba_selective_scan(x, *args, scale = 1, **kwargs):
        traced.append(torch.compiler.is_compiling())
        return x * scale

    module = _modeling_module(_original_decorator()("selective_scan_fn", "mamba_ssm")(mamba_selective_scan))
    with monkeypatch.context() as m:
        m.setattr(torch, "__version__", version)
        compiler.disable_hub_mamba_ssm_kernels(module)
    torch._dynamo.reset()
    return module, traced


def _compiled_scan(module, **flags):
    return torch.compile(lambda x: module.mamba2_chunk_scan(x + 1, scale = 2, **flags) + 1, backend = "eager")


@pytest.mark.parametrize("version, flags, inside", [
    ("2.11.0+cpu", dict(use_associative_scan = True), True),
    ("2.12.0", dict(use_associative_scan = True), False),
    ("2.14.1+cu130", dict(use_associative_scan = True, use_mambapy = False), False),
    ("2.14.1", dict(use_associative_scan = False), True),
    ("2.14.1", dict(), True),
    ("2.15.0", dict(use_associative_scan = True), False),
    ("2.16.0", dict(use_associative_scan = True), True),
])
def test_selective_scan_leaves_the_graph_only_where_torch_cannot_train_it(monkeypatch, version, flags, inside):
    module, traced = _selective_scan_module(monkeypatch, version)
    f = _compiled_scan(module, **flags)
    for _ in range(2):  # training and evaluation alternate on one compiled function
        x = torch.randn(4, requires_grad = True)
        traced.clear()
        torch.testing.assert_close(f(x), (x + 1) * 2 + 1)
        assert inside or traced == [False]
        f(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.full((4,), 2.0))
        assert all(t == inside for t in traced)
        traced.clear()
        with torch.no_grad():
            f(x)
        assert all(traced), "generation keeps the scan in the graph"


def test_selective_scan_on_a_cpu_stays_in_the_graph(monkeypatch):
    module, traced = _selective_scan_module(monkeypatch, "2.14.1", pointwise_on = ("cuda", "xpu"))
    x = torch.randn(4, requires_grad = True)
    _compiled_scan(module, use_associative_scan = True)(x).sum().backward()
    assert traced and all(traced)


@pytest.mark.parametrize("installed", [False, True])
def test_selective_scan_with_mambapy_stays_in_the_graph(monkeypatch, installed):
    find_spec = compiler.importlib.util.find_spec
    monkeypatch.setattr(compiler.importlib.util, "find_spec",
                        lambda name, *a: (object() if installed else None) if name == "mambapy" else find_spec(name, *a))
    module, traced = _selective_scan_module(monkeypatch, "2.14.1")
    x = torch.randn(4, requires_grad = True)
    _compiled_scan(module, use_associative_scan = True, use_mambapy = True)(x).sum().backward()
    assert traced and set(traced) == {installed}


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_selective_scan_trains_under_checkpointing(monkeypatch, use_reentrant):
    module, _ = _selective_scan_module(monkeypatch, "2.14.1")
    x = torch.randn(4, requires_grad = True)
    f = _compiled_scan(module, use_associative_scan = True)
    torch.utils.checkpoint.checkpoint(f, x, use_reentrant = use_reentrant).sum().backward()
    torch.testing.assert_close(x.grad, torch.full((4,), 2.0))


@pytest.mark.parametrize("model_type", ["jamba", "mamba", "falcon_mamba", "zamba"])
@pytest.mark.parametrize("dynamic", [None, True])
def test_scan_gradients_match_the_plain_loop(monkeypatch, model_type, dynamic):
    """Pointwise is forced on a CPU too: torch 2.12 to 2.15 can return a wrong gradient for A without an error."""
    modeling = pytest.importorskip(f"transformers.models.{model_type}.modeling_{model_type}")
    if not hasattr(modeling, "mamba_selective_scan"):
        pytest.skip(reason = "no hub scan in this transformers")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    if device == "cpu":
        if importlib.util.find_spec("torch._higher_order_ops.associative_scan"):
            scan_module = importlib.import_module("torch._higher_order_ops.associative_scan")
            scan = scan_module.associative_scan
            monkeypatch.setattr(scan_module, "associative_scan",
                                lambda *a, **k: scan(*a, **{**k, "combine_mode": "pointwise"}))
        monkeypatch.setattr(compiler, "_POINTWISE_SCAN_DEVICES", ("cpu",))
        # Inductor has no pointwise scan on a CPU from torch 2.14.
        monkeypatch.setattr(torch, "compile", functools.partial(torch.compile, backend = "aot_eager"))
    plain = getattr(modeling.mamba_selective_scan, "_unsloth_undisabled", modeling.mamba_selective_scan)
    module = types.ModuleType(modeling.__name__)
    module.scan = plain
    compiler.disable_hub_mamba_ssm_kernels(module)
    torch._dynamo.reset()
    step = torch.compile(lambda *a: module.scan(*a, use_associative_scan = True), dynamic = dynamic, backend = "aot_eager")
    for length in (8, 11):
        g = torch.Generator().manual_seed(length)
        draw = lambda *shape: torch.rand(*shape, generator = g).to(device).requires_grad_(True)
        inputs = (draw(2, 8, length), draw(2, 8, length), draw(8, 4), draw(2, 4, length), draw(2, 4, length), draw(8))
        h, dt, A, *rest = inputs
        got, want = step(h, dt, -A, *rest), plain(h, dt, -A, *rest, use_associative_scan = False)
        torch.testing.assert_close(got, want, rtol = 1e-3, atol = 1e-3)
        for a, b in zip(*(torch.autograd.grad(y.square().sum(), inputs) for y in (got, want))):
            torch.testing.assert_close(a, b, rtol = 1e-3, atol = 1e-2)


def test_scan_chunks_skip_the_patched_checkpoint(monkeypatch):
    checkpoint, calls = torch.utils.checkpoint.checkpoint, []
    original = getattr(torch.utils.checkpoint, "_unsloth_pristine_checkpoint", checkpoint)

    def unsloth_offloaded_gradient_checkpoint(function, *args, **kwargs):
        calls.append(1)
        return original(function, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "_unsloth_pristine_checkpoint", original, raising = False)
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", unsloth_offloaded_gradient_checkpoint)
    monkeypatch.setattr(compiler, "_SCAN_CHUNK_ELEMENTS", 3 * 2 * 16 * 4)
    draw = lambda *shape: torch.rand(*shape).requires_grad_(True)
    inputs = (draw(2, 8, 16), draw(2, 8, 16), draw(8, 4), draw(2, 4, 16), draw(2, 4, 16))
    compiler._selective_scan(inputs[0], inputs[1], -inputs[2], *inputs[3:]).sum().backward()
    assert all(t.grad is not None for t in inputs) and not calls


class _CountOps(torch.utils._python_dispatch.TorchDispatchMode):
    count = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        self.count += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("model_type", ["jamba", "mamba", "falcon_mamba", "zamba"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length", [2, 3, 64, 257])
@pytest.mark.parametrize("version", ["2.11.0", "2.15.0", "2.16.0"])
@pytest.mark.parametrize("channels", [8, 3], ids = ["whole", "chunks"])
def test_scan_does_not_loop_over_the_tokens(monkeypatch, model_type, dtype, length, version, channels):
    modeling = pytest.importorskip(f"transformers.models.{model_type}.modeling_{model_type}")
    if not hasattr(modeling, "mamba_selective_scan"):
        pytest.skip(reason = "no hub scan in this transformers")
    monkeypatch.setattr(compiler, "_SCAN_CHUNK_ELEMENTS", channels * 2 * length * 4)
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    plain = getattr(modeling.mamba_selective_scan, "_unsloth_undisabled", modeling.mamba_selective_scan)
    module = types.ModuleType(modeling.__name__)
    module.scan = plain
    with monkeypatch.context() as m:
        m.setattr(torch, "__version__", version)
        compiler.disable_hub_mamba_ssm_kernels(module)
    g = torch.Generator().manual_seed(length)
    draw = lambda *shape: torch.randn(*shape, generator = g).to(dtype).requires_grad_(True)
    inputs = (draw(2, 8, length), draw(2, 8, length), draw(8, 4), draw(2, 4, length), draw(2, 4, length), draw(8),
              draw(2, 8, length), draw(8))
    flags = dict(delta_softplus = True, return_last_state = True)
    run = lambda scan, **k: scan(inputs[0], inputs[1], -inputs[2].float().exp(), *inputs[3:], **flags, **k)
    want = run(plain)
    with _CountOps() as ops:
        got = run(module.scan, use_associative_scan = True)
        grads = torch.autograd.grad(sum(y.float().square().sum() for y in got), inputs)
    assert ops.count < 4000
    tolerance = dict(rtol = 1e-4, atol = 1e-4) if dtype == torch.float32 else dict(rtol = 0.05, atol = 0.05)
    assert [y.dtype for y in got] == [y.dtype for y in want]
    torch.testing.assert_close(got, want, **tolerance)
    if dtype == torch.float32:
        torch.testing.assert_close(grads, torch.autograd.grad(sum(y.float().square().sum() for y in want), inputs), rtol = 1e-3, atol = 1e-3)


@pytest.mark.skipif(not compiler._pointwise_scan_cannot_train(), reason = "this torch traces every length into one graph")
def test_scan_lengths_share_a_graph():
    graphs = []

    def count(graph, _inputs):
        graphs.append(graph)
        return graph

    scan = torch.compile(compiler._selective_scan, dynamic = True, backend = count)

    def run(function, length):
        g = torch.Generator().manual_seed(length)
        x = torch.randn(2, 4, length, generator = g).requires_grad_()
        dt, A = torch.rand(2, 4, length, generator = g), -torch.rand(4, 3, generator = g)
        B, C = torch.randn(2, 2, 3, length, generator = g)
        output, last = function(x, dt, A, B, C, torch.ones(4), return_last_state = True)
        output.square().sum().backward()
        return output.detach(), last.detach(), x.grad

    seen = {}
    for length in (300, 383, 257, 310, 700, 513, 640):
        for got, want in zip(run(scan, length), run(compiler._selective_scan, length)):
            torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-4)
        seen[length] = len(graphs)
    assert seen[310] == seen[300] and seen[640] == seen[700], seen


def test_kernels_layer_only_disabled_when_kernelized(monkeypatch):
    kernels_layer = pytest.importorskip("kernels._internals.layer.layer")
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    decorated = _original_decorator()("mamba_chunk_scan_combined", "mamba_ssm")(_torch_reference)
    if not isinstance(decorated, torch.nn.Module):
        pytest.skip(reason = "kernels not enabled in transformers")
    module = _modeling_module(decorated)
    assert compiler.disable_hub_mamba_ssm_kernels(module) == 1
    assert not compiler._kernelized_now(decorated)

    class HubKernel(torch.nn.Module):
        def forward(self, x, *args, **kwargs):
            return x * 2

    private = type(decorated)()
    private.forward = types.MethodType(HubKernel.forward, private)
    token = kernels_layer._ACTIVE_KERNEL_FUNCS.set({id(decorated): (private, HubKernel.forward)})
    try:
        assert compiler._kernelized_now(decorated)
    finally:
        kernels_layer._ACTIVE_KERNEL_FUNCS.reset(token)


_REGEN_SCRIPT = r"""
import os, sys, types, torch
os.environ["UNSLOTH_IS_PRESENT"] = "1"
pkg = types.ModuleType("mamba_ssm")
for name in ("mamba_chunk_scan_combined", "selective_state_update", "mamba_split_conv1d_scan_combined"):
    kernel = lambda *args, **kwargs: args[0]
    kernel.__name__ = name
    setattr(pkg, name, kernel)
sys.modules["mamba_ssm"] = pkg
from transformers.integrations import hub_kernels
devices = getattr(hub_kernels, "_PACKAGE_SUPPORTED_DEVICES", None)
if devices is not None:
    devices["mamba_ssm"] = ("cpu", "cuda")
from unsloth_zoo import compiler
compiler.unsloth_compile_transformers("bamba")
names = ("mamba2_chunk_scan", "mamba2_selective_state_update", "mamba2_split_conv1d_scan_combined")
modules = [m for n, m in sys.modules.items() if n.endswith("modeling_bamba") or n.startswith("unsloth_compiled_module_bamba")]
found = [(m.__name__, n, getattr(getattr(m, n), "_unsloth_mamba_ssm_disabled", False)) for m in modules for n in names if hasattr(m, n)]
print("FOUND", found)
print("REGEN_DISABLED", bool(found) and all(flag for _, _, flag in found))
"""


def test_disable_survives_source_regeneration(tmp_path):
    # The compiled module re-emits hub-decorated functions; they must stay disabled.
    pytest.importorskip("transformers.models.bamba.modeling_bamba")
    import subprocess

    env = dict(os.environ, UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"), USE_HUB_KERNELS = "0")
    result = subprocess.run(
        [sys.executable, "-c", _REGEN_SCRIPT], env = env, capture_output = True, text = True, timeout = 600,
    )
    assert "REGEN_DISABLED True" in result.stdout, result.stdout[-2000:] + result.stderr[-4000:]
