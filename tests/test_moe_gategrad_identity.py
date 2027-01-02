# SPDX-License-Identifier: AGPL-3.0-only

import pytest
import torch

from unsloth_zoo.temporary_patches.moe_utils import (
    _MoEGateGradIdentity,
    _moe_gategrad_enabled,
)


def _reference(inter, gate, W2, dOut):
    inter = inter.detach().requires_grad_(True)
    gate = gate.detach().requires_grad_(True)
    out = (inter @ W2) * gate.unsqueeze(-1)
    out.backward(dOut)
    return inter.grad, gate.grad


def _identity_path(inter, gate, W2, dOut):
    inter = inter.detach().requires_grad_(True)
    gate = gate.detach().requires_grad_(True)
    inter_id = _MoEGateGradIdentity.apply(inter, gate)
    out = (inter_id @ W2) * gate.detach().unsqueeze(-1)
    out.backward(dOut)
    return inter.grad, gate.grad


@pytest.mark.parametrize("n_tokens,d_inter,d_out", [(7, 16, 12), (64, 128, 96)])
def test_matches_autograd_fp32(n_tokens, d_inter, d_out):
    torch.manual_seed(0)
    inter = torch.randn(n_tokens, d_inter)
    gate = torch.rand(n_tokens) * 0.9 + 0.05
    W2 = torch.randn(d_inter, d_out)
    dOut = torch.randn(n_tokens, d_out)

    g_inter_ref, g_gate_ref = _reference(inter, gate, W2, dOut)
    g_inter, g_gate = _identity_path(inter, gate, W2, dOut)

    torch.testing.assert_close(g_inter, g_inter_ref, rtol=1e-6, atol=1e-6)
    # Reduction order differs from autograd's, giving fp32 noise in dGate.
    torch.testing.assert_close(g_gate, g_gate_ref, rtol=5e-4, atol=5e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gate_dot_bounds_fp32_scratch(dtype):
    from torch.utils._python_dispatch import TorchDispatchMode

    class CountTiles(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.tiles = set()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.shape == inter.shape and out.dtype == torch.float32:
                self.tiles.add(out.data_ptr())
            return out

    torch.manual_seed(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inter = torch.randn(7, 513, dtype=dtype, device=device, requires_grad=True)
    gate = torch.tensor([1e-8, -0.125, 0.5, -0.02, 0.7, -1e-12, 0.25], device=device, requires_grad=True)
    upstream = torch.randn_like(inter)
    original, saved = inter.detach().clone(), upstream.clone()
    out = _MoEGateGradIdentity.apply(inter, gate)
    with CountTiles() as trace:
        dx, dg = torch.autograd.grad(out, (inter, gate), upstream)
    assert torch.equal(inter, original) and torch.equal(upstream, saved)
    assert torch.equal(dx, saved)
    expected = (original.float() * saved.float()).sum(-1) / gate.detach()
    torch.testing.assert_close(dg, expected, rtol=0, atol=0)
    assert len(trace.tiles) == 1


def test_gate_dot_keeps_fp32_upstream_with_bf16_saved_activation():
    # A saved tensor hook can change the dtype of the activation seen in backward.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.linspace(-2, 2, 16, device=device, dtype=torch.bfloat16).float().reshape(2, 8).requires_grad_()
    w = torch.tensor([0.5, -0.25], device=device, requires_grad=True)
    upstream = torch.full_like(x, 0.25)
    original = upstream.clone()
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.bfloat16() if t.ndim == 2 else t, lambda t: t):
        out = _MoEGateGradIdentity.apply(x, w)
    dx, dw = torch.autograd.grad(out, (x, w), upstream)
    assert torch.equal(upstream, original) and torch.equal(dx, original)
    torch.testing.assert_close(dw, (original * x.detach()).sum(-1) / w.detach(), rtol=0, atol=0)


def test_gate_dot_batched_vjp():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(7, 513, dtype=torch.bfloat16, device=device, requires_grad=True)
    w = torch.rand(7, device=device, requires_grad=True).clamp_min(0.01)
    upstream = torch.randn(3, 7, 513, device=device, dtype=x.dtype)
    out = _MoEGateGradIdentity.apply(x, w)
    dx, dw = torch.autograd.grad(out, (x, w), upstream, is_grads_batched=True)
    assert torch.equal(dx, upstream)
    expected = (x.detach().float() * upstream.float()).sum(-1) / w.detach()
    torch.testing.assert_close(dw, expected, rtol=0, atol=0)


def test_exact_with_lora_down_projection():
    torch.manual_seed(1)
    n, d, r, h = 32, 64, 8, 48
    inter = torch.randn(n, d)
    gate = torch.rand(n) * 0.9 + 0.05
    W2 = torch.randn(d, h)
    A, B = torch.randn(d, r), torch.randn(r, h)
    W2_eff = W2 + (A @ B) * 0.5
    dOut = torch.randn(n, h)

    _, g_gate_ref = _reference(inter, gate, W2_eff, dOut)
    _, g_gate = _identity_path(inter, gate, W2_eff, dOut)
    torch.testing.assert_close(g_gate, g_gate_ref, rtol=5e-4, atol=5e-5)


def test_matches_autograd_with_negative_gate():
    # Gemma4 weights can be negative: divide by the gate, never clamp.
    torch.manual_seed(2)
    inter = torch.randn(16, 24)
    gate = torch.randn(16) * 0.5
    gate = torch.where(gate.abs() < 0.05, torch.full_like(gate, 0.1), gate)
    W2 = torch.randn(24, 20)
    dOut = torch.randn(16, 20)

    _, g_gate_ref = _reference(inter, gate, W2, dOut)
    _, g_gate = _identity_path(inter, gate, W2, dOut)
    torch.testing.assert_close(g_gate, g_gate_ref, rtol=5e-4, atol=5e-5)


def test_gate_gradient_skipped_when_router_frozen():
    inter = torch.randn(6, 8, requires_grad=True)
    gate = torch.rand(6)
    W2 = torch.randn(8, 5)

    inter_id = _MoEGateGradIdentity.apply(inter, gate)
    out = (inter_id @ W2) * gate.detach().unsqueeze(-1)
    out.backward(torch.randn(6, 5))

    assert inter.grad is not None
    assert gate.grad is None


def test_matches_autograd_with_zero_gate():
    torch.manual_seed(3)
    inter0 = torch.randn(12, 16)
    gate0 = torch.randn(12) * 0.5
    gate0[0] = 0.0
    gate0[1] = 1e-30
    gate0[2] = -1e-30
    W2 = torch.randn(16, 10)
    dOut = torch.randn(12, 10)

    _, g_gate_ref = _reference(inter0, gate0, W2, dOut)

    inter = inter0.detach().requires_grad_(True)
    gate = gate0.detach().requires_grad_(True)
    eps = max(1e-12, float(torch.finfo(gate.dtype).tiny))
    floored = torch.where(gate >= 0, gate.clamp(min=eps), gate.clamp(max=-eps))
    safe = gate + (floored - gate).detach()
    inter_id = _MoEGateGradIdentity.apply(inter, safe)
    out = (inter_id @ W2) * safe.detach().unsqueeze(-1)
    out.backward(dOut)

    torch.testing.assert_close(gate.grad, g_gate_ref, rtol=5e-4, atol=5e-5)


def test_fp16_gate_floors_in_fp32_without_output_leak():
    # An fp32 floor (1e-12); fp16's ~6e-5 would leak eps*|Y| into masked routes.
    torch.manual_seed(5)
    gate16 = torch.rand(8, dtype=torch.float16) * 0.5
    gate16[0] = 0.0
    inter = torch.randn(8, 16)
    W2 = torch.randn(16, 10)

    gate = gate16.detach().requires_grad_(True)
    raw = gate.to(torch.float32)
    eps = 1e-12
    floored = torch.where(raw >= 0, raw.clamp(min=eps), raw.clamp(max=-eps))
    safe = raw + (floored - raw).detach()
    inter_id = _MoEGateGradIdentity.apply(inter, safe)
    out = (inter_id @ W2) * safe.detach().unsqueeze(-1)

    leak = out[0].abs().max().item()
    assert leak < 1e-10, leak

    dOut = torch.randn(8, 10)
    out.backward(dOut)
    ref = ((inter[0] @ W2) * dOut[0]).sum()
    torch.testing.assert_close(gate.grad[0], ref.to(gate.dtype), rtol=5e-3, atol=5e-3)


def test_fp16_inter_zero_route_router_gradient_matches_reference():
    # fp16 inter underflows at near-zero gates, so the forward keeps the plain multiply.
    torch.manual_seed(7)
    inter16 = torch.randn(4, 16, dtype=torch.float16)
    W2 = torch.randn(16, 10, dtype=torch.float16) * 0.1
    dOut = torch.randn(4, 10, dtype=torch.float16)
    gate0 = torch.zeros(4, dtype=torch.float16)
    gate0[0] = 0.6

    ref = ((inter16.float() @ W2.float()) * dOut.float()).sum(-1)

    gate = gate0.detach().float().requires_grad_(True)
    floored = torch.where(gate >= 0, gate.clamp(min=1e-12), gate.clamp(max=-1e-12))
    safe = gate + (floored - gate).detach()
    inter_id = _MoEGateGradIdentity.apply(inter16.clone().requires_grad_(True), safe)
    ((inter_id @ W2) * safe.detach().unsqueeze(-1)).backward(dOut)
    assert (gate.grad[1:] == 0).any()

    gate_s = gate0.detach().requires_grad_(True)
    ((inter16 @ W2) * gate_s.unsqueeze(-1)).backward(dOut)
    assert (gate_s.grad[1:] != 0).all()
    torch.testing.assert_close(gate_s.grad.float(), ref, rtol=5e-2, atol=5e-2)


def test_double_backward_raises():
    inter = torch.randn(4, 6, requires_grad=True)
    gate = torch.rand(4, requires_grad=True) + 0.1
    W2 = torch.randn(6, 3)

    inter_id = _MoEGateGradIdentity.apply(inter, gate)
    out = (inter_id @ W2) * gate.detach().unsqueeze(-1)
    (g_gate,) = torch.autograd.grad(out.sum(), gate, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(g_gate.sum(), gate)


def test_forward_is_identity_and_env_gated(monkeypatch):
    x = torch.randn(5, 3, requires_grad=True)
    g = torch.rand(5)
    assert torch.equal(_MoEGateGradIdentity.apply(x, g), x)

    monkeypatch.delenv("UNSLOTH_MOE_GATEGRAD", raising=False)
    _moe_gategrad_enabled.cache_clear()
    assert _moe_gategrad_enabled()
    monkeypatch.setenv("UNSLOTH_MOE_GATEGRAD", "0")
    _moe_gategrad_enabled.cache_clear()
    assert not _moe_gategrad_enabled()
    monkeypatch.setenv("UNSLOTH_MOE_GATEGRAD", "1")
    _moe_gategrad_enabled.cache_clear()
    assert _moe_gategrad_enabled()
    _moe_gategrad_enabled.cache_clear()
