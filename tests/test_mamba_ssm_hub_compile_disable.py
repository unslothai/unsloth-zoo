# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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


@pytest.mark.parametrize("trains", [False, True])
def test_selective_scan_leaves_the_graph_only_to_train_on_older_torch(monkeypatch, trains):
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    monkeypatch.setattr(compiler, "_associative_scan_trains", lambda: trains)
    traced = []

    def mamba_selective_scan(x, *args, **kwargs):
        traced.append(torch.compiler.is_compiling())
        return x * 2

    module = _modeling_module(_original_decorator()("selective_scan_fn", "mamba_ssm")(mamba_selective_scan))
    compiler.disable_hub_mamba_ssm_kernels(module)
    x = torch.randn(4, requires_grad = True)
    torch._dynamo.reset()
    _compiled_caller(module)(x).sum().backward()
    assert traced and set(traced) == {trains}
    torch.testing.assert_close(x.grad, torch.full((4,), 2.0))
    traced.clear()
    torch._dynamo.reset()
    with torch.no_grad():
        _compiled_caller(module)(x)
    assert traced and all(traced), "generation keeps the scan in the graph"


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "only a card uses the scan that older torch cannot train")
def test_jamba_scan_trains_with_a_dynamic_length():
    from transformers.models.jamba import modeling_jamba
    module = types.ModuleType("transformers.models.jamba.modeling_jamba")
    module.scan = modeling_jamba.mamba_selective_scan
    compiler.disable_hub_mamba_ssm_kernels(module)
    torch._dynamo.reset()
    step = torch.compile(lambda *a: module.scan(*a, use_associative_scan = True)[0], dynamic = True)
    for length in (16, 24):
        g = torch.Generator().manual_seed(length)
        draw = lambda *shape: torch.rand(*shape, generator = g).cuda().requires_grad_(True)
        h, dt, A, B, C, D = draw(2, 8, length), draw(2, 8, length), draw(8, 4), draw(2, 4, length), draw(2, 4, length), draw(8)
        got = step(h, dt, -A, B, C, D)
        want = modeling_jamba.mamba_selective_scan(h, dt, -A, B, C, D, use_associative_scan = False)[0]
        torch.testing.assert_close(got, want, rtol = 1e-3, atol = 1e-3)
        grads = [torch.autograd.grad(y.square().sum(), (h, dt, B)) for y in (got, want)]
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, rtol = 1e-3, atol = 1e-2)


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
    setattr(pkg, name, lambda *args, **kwargs: args[0])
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
