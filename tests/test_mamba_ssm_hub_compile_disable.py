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

"""transformers 5.x mamba_ssm kernels (package root or kernels hub) stay out of compiled graphs."""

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
    # Unsloth's causal-conv patch wraps the decorator; the mamba_ssm path is the same underneath.
    return getattr(fn, "__wrapped__", fn)


def _torch_reference(x, dt, A, B, C, chunk_size, **kwargs):
    return x * 2


@pytest.fixture
def fake_mamba_ssm(monkeypatch):
    """A mamba_ssm whose package root exports the kernel (the kernels-community layout)."""
    traced = []

    def mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size, **kwargs):
        traced.append(torch.compiler.is_compiling())
        return x * 2

    pkg = types.ModuleType("mamba_ssm")
    pkg.mamba_chunk_scan_combined = mamba_chunk_scan_combined
    monkeypatch.setitem(sys.modules, "mamba_ssm", pkg)
    devices = getattr(hub_kernels, "_PACKAGE_SUPPORTED_DEVICES", None)
    if devices is not None:
        # The real package is CUDA only; let the CPU inputs here reach the fake kernel.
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
    # Control: without the patch Dynamo walks into the kernel, which is what the patch prevents.
    decorated = _original_decorator()("mamba_chunk_scan_combined", "mamba_ssm")(_torch_reference)
    module = _modeling_module(decorated)
    torch._dynamo.reset()
    x = torch.randn(4)
    torch.testing.assert_close(_compiled_caller(module)(x), (x + 1) * 2 + 1)
    assert any(fake_mamba_ssm)


def test_torch_reference_stays_compiled(monkeypatch):
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)  # not installed
    decorated = _original_decorator()("mamba_chunk_scan_combined", "mamba_ssm")(_torch_reference)
    module = _modeling_module(decorated)
    if isinstance(decorated, torch.nn.Module):
        pytest.skip(reason = "kernels installed: the Func layer is routed at call time instead")
    assert compiler.disable_hub_mamba_ssm_kernels(module) == 0
    assert module.mamba2_chunk_scan is decorated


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
import inspect
fn = sys.modules["transformers.models.bamba.modeling_bamba"].mamba2_scan_forward
if isinstance(fn, torch.nn.Module):  # kernels' Func layer closes over the function
    fn = inspect.getclosurevars(vars(type(fn))["forward"]).nonlocals["func"]
while True:
    fn = getattr(fn, "_torchdynamo_orig_callable", fn)
    if not hasattr(fn, "__wrapped__"):
        break
    fn = fn.__wrapped__
callee = fn.__globals__["mamba2_chunk_scan"]
print("REGEN_DISABLED", getattr(callee, "_unsloth_mamba_ssm_disabled", False))
"""


def test_disable_survives_source_regeneration(tmp_path):
    # unsloth_compile_transformers re-emits the hub-decorated functions into the compiled module;
    # its callers must still reach the disabled wrapper, not a fresh undisabled copy.
    pytest.importorskip("transformers.models.bamba.modeling_bamba")
    import subprocess

    env = dict(os.environ, UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"), USE_HUB_KERNELS = "0")
    result = subprocess.run(
        [sys.executable, "-c", _REGEN_SCRIPT], env = env, capture_output = True, text = True, timeout = 600,
    )
    assert "REGEN_DISABLED True" in result.stdout, result.stdout[-2000:] + result.stderr[-4000:]
