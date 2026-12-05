"""CPU regression tests for registration, native fallback and optional operator dispatch."""

import sys
from functools import wraps
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers.models.qwen3 import modeling_qwen3

from unsloth_zoo import device_type
from unsloth_zoo.temporary_patches.ascend_pto_rmsnorm import patch_qwen3_pto_rmsnorm
from unsloth_zoo.temporary_patches import common


@pytest.fixture
def configured(monkeypatch):
    # Give each case its own target class; executing the real CPU forward still uses Transformers.
    class IsolatedNorm(modeling_qwen3.Qwen3RMSNorm):
        pass

    monkeypatch.setattr(modeling_qwen3, "Qwen3RMSNorm", IsolatedNorm)
    monkeypatch.setenv("UNSLOTH_PTO_RMSNORM", "1")
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")
    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE", True)
    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE_PARTIAL", False)
    monkeypatch.setattr(device_type, "DEVICE_TYPE", "npu")
    native = Mock(side_effect = AssertionError("unexpected native call"))
    monkeypatch.setitem(sys.modules, "unsloth_pto_rmsnorm", SimpleNamespace(rms_norm = native))
    return IsolatedNorm, native


def test_registry_and_phase(configured):
    norm, _ = configured
    original = norm.forward
    assert patch_qwen3_pto_rmsnorm in common.TEMPORARY_PATCHES
    patch_qwen3_pto_rmsnorm(phase = "pre_compile")
    assert norm.forward is original
    patch_qwen3_pto_rmsnorm(phase = "post_compile")
    installed = norm.forward
    assert installed is not original
    patch_qwen3_pto_rmsnorm(phase = "post_compile")
    assert norm.forward is installed


@pytest.mark.parametrize("flag,disabled,partial", [
    ("0", False, False), ("0", True, False), ("1", False, False),
    ("partial", True, True), ("1", True, True),
])
def test_compiled_and_partial_modes_preserve_class(configured, monkeypatch, flag, disabled, partial):
    norm, _ = configured
    original = norm.forward
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", flag)
    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE", disabled)
    monkeypatch.setattr(common, "UNSLOTH_COMPILE_DISABLE_PARTIAL", partial)
    patch_qwen3_pto_rmsnorm()
    assert norm.forward is original


@pytest.mark.parametrize("device", ["cuda", "hip", "mlx", "cpu", "xpu"])
def test_other_backend_preserves_class(configured, monkeypatch, device):
    norm, _ = configured
    before = dict(vars(norm))
    monkeypatch.setattr(device_type, "DEVICE_TYPE", device)
    patch_qwen3_pto_rmsnorm()
    assert dict(vars(norm)) == before


def test_opt_in_and_availability(configured, monkeypatch):
    norm, _ = configured
    original = norm.forward
    monkeypatch.delenv("UNSLOTH_PTO_RMSNORM")
    patch_qwen3_pto_rmsnorm()
    assert norm.forward is original
    monkeypatch.setenv("UNSLOTH_PTO_RMSNORM", "1")
    monkeypatch.setitem(sys.modules, "unsloth_pto_rmsnorm", None)
    patch_qwen3_pto_rmsnorm()
    assert norm.forward is original


@pytest.mark.parametrize("decorated", [False, True])
def test_preserves_custom_override(configured, monkeypatch, decorated):
    norm, _ = configured
    def user_forward(self, hidden_states):
        return hidden_states
    if decorated:
        user_forward = wraps(norm.forward)(user_forward)
    monkeypatch.setattr(norm, "forward", user_forward)
    patch_qwen3_pto_rmsnorm()
    assert norm.forward is user_forward


def test_cpu_output_and_gradient(configured):
    norm, native = configured
    m = norm(32).eval()
    x = torch.randn(2, 32, requires_grad = True)
    expected = m(hidden_states = x)
    dx, dw = torch.autograd.grad(expected.sum(), (x, m.weight))
    patch_qwen3_pto_rmsnorm()
    actual = m(hidden_states = x)
    assert torch.equal(actual, expected)
    ax, aw = torch.autograd.grad(actual.sum(), (x, m.weight))
    assert torch.equal(ax, dx) and torch.equal(aw, dw)
    m.requires_grad_(False)
    with torch.inference_mode():
        assert torch.equal(m(x), expected)
    native.assert_not_called()


def test_simulated_npu_dispatch(configured, monkeypatch):
    norm, native = configured
    m = norm(2048).to(torch.bfloat16).eval().requires_grad_(False)
    narrow = norm(128).to(torch.bfloat16).eval().requires_grad_(False)
    x = torch.ones(1, 2048, dtype = torch.bfloat16)
    qk = x[:, :128]
    single_precision = x.float()
    expected = m(x)
    qk_expected = narrow(qk)
    float_expected = m(single_precision)
    patch_qwen3_pto_rmsnorm()
    # Only the device label is simulated. Shapes, dtypes and grad state are real.
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type = "npu")))
    assert torch.equal(m(x), expected)  # grad enabled
    with torch.inference_mode():
        m.train()
        assert torch.equal(m(x), expected)
        m.eval().requires_grad_(True)
        assert torch.equal(m(x), expected)
        m.requires_grad_(False)
        assert torch.equal(m(single_precision), float_expected)
        assert torch.equal(narrow(qk), qk_expected)
        with monkeypatch.context() as tracing:
            tracing.setattr(torch.compiler, "is_compiling", lambda: True)
            assert torch.equal(m(x), expected)
        native.assert_not_called()
        native.side_effect = None
        native.return_value = None
        assert torch.equal(m(x), expected)  # native declines before launch
        native.assert_called_once_with(x, m.weight, m.variance_epsilon)
        native.return_value = object()
        assert m(x) is native.return_value
        native.side_effect = RuntimeError("submitted")
        with pytest.raises(RuntimeError, match = "submitted"):
            m(x)


def test_external_compile_uses_original_forward(configured):
    norm, native = configured
    m = norm(2048).to(torch.bfloat16).eval().requires_grad_(False)
    x = torch.ones(2, 2048, dtype = torch.bfloat16)
    with torch.inference_mode():
        expected = m(x)
        patch_qwen3_pto_rmsnorm()
        compiled = torch.compile(m, backend = "eager", fullgraph = True)
        assert torch.equal(compiled(x), expected)
    native.assert_not_called()
