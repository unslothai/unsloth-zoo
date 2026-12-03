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

"""GKD fused_linear_jsd with a -inf head bias (masked vocabulary rows) on the student, the teacher or both. A column
whose weighting probability is 0 adds 0 to the loss and gets 0 gradient (the 0 log 0 = 0 convention), instead of
0 * -inf = NaN. Covers the eager chunk (CPU), the fused body, and on CUDA the Triton kernels (a whole 4096 column
block of -inf logits included), the Inductor body and the eager fallback."""

import math

import pytest
import torch

import unsloth_zoo.fused_losses.fused_linear as fl

NEG = float("-inf")
N, H, HT = 6, 16, 12
V = 2 * fl._JSD_BLOCK + 37  # three Triton vocab blocks; the middle one is wholly masked below
TOP = 7  # a column every student row prefers


def _biases(case, peaked):
    g = torch.Generator().manual_seed(3)
    sb = torch.randn(V, generator = g) * 0.1
    tb = torch.randn(V, generator = g) * 0.1
    sb[TOP] += 30.0 if peaked else 4.0
    mask = torch.zeros(V, dtype = torch.bool)
    mask[fl._JSD_BLOCK:2 * fl._JSD_BLOCK] = True  # a whole Triton block of -inf logits
    mask[torch.arange(11, V, 97)] = True  # scattered masked rows
    mask[-3:] = True  # padded vocabulary rows
    if case in ("both", "student"):
        sb[mask] = NEG
    if case in ("both", "teacher"):
        tb[mask] = NEG
    if case == "teacher":
        tb[TOP] = NEG  # the teacher masks the student's top token
    return sb, tb


def _inputs(case, peaked, device):
    g = torch.Generator().manual_seed(5)
    h = torch.randn(N, H, generator = g)
    w = torch.randn(V, H, generator = g) / 3
    ht = torch.randn(N, HT, generator = g)
    wt = torch.randn(V, HT, generator = g) / 3
    sb, tb = _biases(case, peaked)
    return [x.to(device) for x in (h, w, ht, wt, sb, tb)]


def _oracle_rows(zs, zt, beta, temperature):
    """fp64 per-row generalized JSD; a -inf logit as -1e4 has probability exactly 0 in fp64, so 0 log 0 = 0."""
    zs = torch.where(torch.isneginf(zs), -1e4, zs) / temperature
    zt = torch.where(torch.isneginf(zt), -1e4, zt) / temperature
    ls, lt = torch.log_softmax(zs, -1), torch.log_softmax(zt, -1)
    if beta == 0.0:
        return (lt.exp() * (lt - ls)).sum(-1)
    if beta == 1.0:
        return (ls.exp() * (ls - lt)).sum(-1)
    m = torch.logsumexp(torch.stack([ls + math.log(1 - beta), lt + math.log(beta)]), 0)
    return beta * (lt.exp() * (lt - m)).sum(-1) + (1 - beta) * (ls.exp() * (ls - m)).sum(-1)


def _oracle(h, w, ht, wt, sb, tb, beta, temperature):
    hd = h.detach().cpu().double().requires_grad_(True)
    zs = hd @ w.cpu().double().t() + sb.cpu().double()
    zt = ht.cpu().double() @ wt.cpu().double().t() + tb.cpu().double()
    loss = _oracle_rows(zs, zt, beta, temperature).mean()
    loss.backward()
    return loss.detach(), hd.grad


def _route(path, monkeypatch):
    if path == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if path != "eager" and not fl._HAS_TRITON:
        pytest.skip("no Triton installed")
    if path == "triton":
        assert fl._use_triton(torch.device("cuda")), "Triton JSD path unavailable"
    else:
        monkeypatch.setattr(fl, "_use_triton", lambda device: False)
    if path == "inductor":
        assert fl._jsd_compiled(torch.device("cuda")) is not None, "compiled JSD body unavailable"
    elif path == "eager":
        monkeypatch.setattr(fl, "_jsd_compiled", lambda device: None)
    return "cuda"


# (case, beta) where the weighting distribution has mass on a masked column: the divergence is genuinely infinite.
_INFINITE = {("teacher", 1.0), ("student", 0.0)}


@pytest.mark.parametrize("path", ["cpu", "triton", "inductor", "eager"])
@pytest.mark.parametrize("peaked", [False, True])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 0.1, 0.995])
@pytest.mark.parametrize("case", ["both", "teacher", "student"])
def test_masked_vocab_rows_add_zero(case, beta, peaked, path, monkeypatch):
    device = _route(path, monkeypatch)
    h, w, ht, wt, sb, tb = _inputs(case, peaked, device)
    h.requires_grad_(True)
    temperature = 0.9
    before = fl.CALLS.get("jsd", 0) if hasattr(fl, "CALLS") else None
    loss = fl.fused_linear_jsd(h, w, ht, wt, beta = beta, temperature = temperature, student_bias = sb,
                               teacher_bias = tb)
    loss.backward()
    assert not torch.isnan(loss), "NaN loss"
    if (case, beta) in _INFINITE:
        assert loss.item() > 1e30, loss
        return
    ref_loss, ref_grad = _oracle(h, w, ht, wt, sb, tb, beta, temperature)
    torch.testing.assert_close(loss.detach().cpu().double(), ref_loss, rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(h.grad.cpu().double(), ref_grad, rtol = 1e-4, atol = 1e-6)
    if before is not None:
        assert fl.CALLS["jsd"] > before


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 0.995])
def test_body_masked_columns_zero_gradient(beta, dtype):
    """The fused body (compiled on CUDA, eager fallback): masked columns get exactly 0 dz, rows match fp64."""
    h, w, ht, wt, sb, tb = _inputs("both", False, "cpu")
    s = (h @ w.t() + sb).to(dtype)
    t = (ht @ wt.t() + tb).to(dtype)
    row, dz = fl._jsd_body(s, t, torch.tensor(1.0, dtype = dtype), beta, 1 / 0.9, 1.0, 0.0, 1.0, 0.0, True, dtype)
    assert torch.isfinite(row).all() and torch.isfinite(dz).all()
    assert (dz[:, torch.isneginf(sb)] == 0).all()
    ref = _oracle_rows(s.double(), t.double(), beta, 0.9)
    torch.testing.assert_close(row.double(), ref, rtol = 1e-5, atol = 1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA")
@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0, 0.995])
def test_triton_masked_block_matches_body(beta):
    """_jsd_triton against the fp64 body on raw logits with a wholly masked vocab block, both heads."""
    if not fl._use_triton(torch.device("cuda")):
        pytest.skip("Triton unavailable")
    h, w, ht, wt, sb, tb = _inputs("both", True, "cpu")
    s, t = h @ w.t() + sb, ht @ wt.t() + tb
    f = torch.tensor(0.37)
    row, dz = fl._jsd_triton(s.cuda(), t.cuda(), f.cuda(), beta, 1 / 0.9, 1.0, 0.0, 1.0, 0.0, True, torch.float32)
    row2, dz2 = fl._jsd_body(s.double(), t.double(), f.double(), beta, 1 / 0.9, 1.0, 0.0, 1.0, 0.0, True,
                             torch.float64)
    assert (dz[:, torch.isneginf(sb).cuda()] == 0).all()
    torch.testing.assert_close(row.cpu().double(), row2, rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(dz.cpu().double(), dz2, rtol = 1e-4, atol = 1e-8)
