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

"""CPU RMSNorm that saves the half-precision input plus a per-row rstd: same forward bits, grads, smaller saved set."""

import copy

import pytest
import torch

from unsloth_zoo.cpu import ops


class LlamaLikeRMSNorm(torch.nn.Module):
    def __init__(self, hidden, eps = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim = True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class GemmaLikeRMSNorm(torch.nn.Module):
    def __init__(self, hidden, eps = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(hidden))
        self.eps = eps

    def forward(self, x):
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim = True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class Block(torch.nn.Module):
    def __init__(self, hidden, norm_cls):
        super().__init__()
        self.norm = norm_cls(hidden)
        self.q_norm = norm_cls(hidden // 4)
        self.proj = torch.nn.Linear(hidden, hidden, bias = False)

    def forward(self, x):
        h = self.proj(self.norm(x))
        h = self.q_norm(h.view(*h.shape[:-1], 4, -1)).flatten(-2)
        return (h.float() ** 2).mean()


def _pair(norm_cls, dtype, train_weight):
    torch.manual_seed(0)
    eager = Block(64, norm_cls).to(dtype)
    with torch.no_grad():
        for module in (eager.norm, eager.q_norm):
            module.weight.add_(torch.randn_like(module.weight) * 0.1)
    for module in (eager.norm, eager.q_norm):
        module.weight.requires_grad_(train_weight)
    patched = copy.deepcopy(eager)
    return eager, patched, ops.patch_cpu_rms_norm(patched)


def _saved_bytes(model, x):
    total = [0]
    params = {p.data_ptr() for p in model.parameters()}

    def pack(t):
        if t.data_ptr() not in params:
            total[0] += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = model(x)
    return loss, total[0]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("train_weight", [False, True])
def test_rowstats_matches_eager(dtype, train_weight):
    eager, patched, count = _pair(LlamaLikeRMSNorm, dtype, train_weight)
    assert count == 2
    x = (torch.randn(2, 7, 64) * 2).to(dtype)
    xa, xb = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    calls = ops._RMS_NORM_ROWSTATS_CALLS[0]
    la, saved_a = _saved_bytes(eager, xa)
    lb, saved_b = _saved_bytes(patched, xb)
    assert ops._RMS_NORM_ROWSTATS_CALLS[0] - calls == 2
    assert torch.equal(la, lb)  # identical forward bits
    assert saved_b < saved_a
    la.backward()
    lb.backward()
    tol = dict(rtol = 2e-2, atol = 1e-3)
    torch.testing.assert_close(xb.grad.float(), xa.grad.float(), **tol)
    for a, b in zip(eager.parameters(), patched.parameters()):
        if a.grad is not None:
            torch.testing.assert_close(b.grad.float(), a.grad.float(), **tol)


def test_rowstats_backward_matches_fp32_reference():
    torch.manual_seed(1)
    x = (torch.randn(5, 3, 96) * 4).to(torch.bfloat16).requires_grad_(True)
    grad = torch.randn(5, 3, 96).to(torch.bfloat16)
    out = ops._RMSNormRowStats.apply(x, 1e-6)
    (gx,) = torch.autograd.grad(out, x, grad)
    x64 = x.detach().double().requires_grad_(True)
    ref = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim = True) + 1e-6)
    (gref,) = torch.autograd.grad(ref, x64, grad.double())
    torch.testing.assert_close(gx.double(), gref, rtol = 1e-2, atol = 1e-2)


def test_gemma_style_and_fp32_left_alone(monkeypatch):
    assert _pair(GemmaLikeRMSNorm, torch.bfloat16, False)[2] == 0
    assert _pair(LlamaLikeRMSNorm, torch.float32, False)[2] == 0
    monkeypatch.setenv("UNSLOTH_CPU_RMSNORM_ROWSTATS", "0")
    assert _pair(LlamaLikeRMSNorm, torch.bfloat16, False)[2] == 0


def test_no_grad_and_patch_once():
    _, patched, count = _pair(LlamaLikeRMSNorm, torch.bfloat16, False)
    assert count == 2 and ops.patch_cpu_rms_norm(patched) == 0
    calls = ops._RMS_NORM_ROWSTATS_CALLS[0]
    with torch.no_grad():
        patched(torch.randn(2, 3, 64).to(torch.bfloat16))
    assert ops._RMS_NORM_ROWSTATS_CALLS[0] == calls


def test_compiled_traces_eager_forward():
    eager, patched, _ = _pair(LlamaLikeRMSNorm, torch.bfloat16, False)
    x = torch.randn(2, 3, 64).to(torch.bfloat16)
    try:
        compiled = torch.compile(patched, backend = "eager")
        out = compiled(x.clone().requires_grad_(True))
    except Exception as error:  # no dynamo on this build
        pytest.skip(f"torch.compile unavailable: {error}")
    assert torch.equal(out, eager(x.clone().requires_grad_(True)))
