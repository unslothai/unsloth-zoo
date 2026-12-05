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

"""Triton fused-linear entropy with a -inf LM head bias (masked vocabulary rows): a masked token has p = 0, adds 0 to
the entropy and gets 0 gradient, instead of 0 * -inf = NaN. Covers the single-pass kernel, the vocab-split kernels
(including a split and a leading block that are all -inf) and the trainable-head recompute path."""

import pytest
import torch

import unsloth_zoo.fused_losses.fused_linear as fl
from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs

TRITON = pytest.mark.skipif(not (torch.cuda.is_available() and fl._HAS_TRITON), reason = "needs CUDA and Triton")
NEG = float("-inf")


@pytest.fixture(autouse = True)
def _triton_never_fell_back():
    yield
    broken = set(fl._TRITON_BROKEN)
    fl._TRITON_BROKEN.clear()
    assert not broken, f"Triton fell back to torch on {broken}"


def _dtypes():
    out = [torch.float32, torch.float16]
    if torch.cuda.get_device_capability()[0] >= 8:
        out.append(torch.bfloat16)
    return out


def _tol(dtype):
    return {torch.float32: 2e-4, torch.bfloat16: 3e-2, torch.float16: 1e-2}[dtype]


def _masked_bias(V, split_cols, dtype):
    b = torch.randn(V, generator = torch.Generator().manual_seed(1)) * 0.1
    b[10:1100] = NEG  # a leading block of only -inf logits
    b[torch.arange(1200, V, 7)] = NEG  # scattered masked tokens
    if split_cols:
        b[split_cols : 2 * split_cols] = NEG  # a whole vocab split of only -inf logits
    b[-5:] = NEG  # masked padded vocabulary rows
    return b.to("cuda", dtype)


def _oracle(h, w, b, t, T):
    z = h.double() @ w.double().t() + b.double()
    lp = (z / T).log_softmax(-1)
    keep = torch.isfinite(z)
    lp0 = torch.where(keep, lp, torch.zeros_like(lp))
    return lp.gather(-1, t[:, None])[:, 0], -(lp0.exp() * lp0).sum(-1), keep


def _close(a, b, tol, what):
    a, b = a.double(), b.double()
    scale = max(float(b.abs().max()), 1.0)
    err = float((a - b).abs().max())
    assert err <= tol * scale, f"{what}: max err {err:.3g} > {tol * scale:.3g}"


@TRITON
@pytest.mark.parametrize("split_cols", [0, 512])
@pytest.mark.parametrize("train_head", [False, True])
@pytest.mark.parametrize("T", [1.0, 0.7])
def test_entropy_and_grads_finite_with_neg_inf_bias(monkeypatch, split_cols, train_head, T):
    monkeypatch.setattr(fl, "_SPLIT_COLS", split_cols)
    if train_head:
        # Recompute in vocab tiles (several tiles, one that is all -inf past the first split).
        monkeypatch.setattr(fl, "_BWD_ROWS", 16)
        monkeypatch.setattr(fl, "_BWD_TILE_BYTES", 16 * 600 * 4)
    N, H, V = 37, 32, 4103
    g = torch.Generator().manual_seed(0)
    for dtype in _dtypes():
        h = torch.randn(N, H, generator = g).to("cuda", dtype).requires_grad_(True)
        w = (torch.randn(V, H, generator = g) * H**-0.5 * 2).to("cuda", dtype).requires_grad_(train_head)
        b = _masked_bias(V, split_cols, dtype)
        keep_cols = torch.isfinite(b).nonzero()[:, 0]
        t = keep_cols[torch.randint(0, keep_cols.numel(), (N,), generator = g).to("cuda")]
        before = fl.CALLS["torch"]
        logp, ent = fused_linear_logprobs(h, w, t, bias = b, temperature = T, return_entropy = True,
                                          rows_per_chunk = 8)
        assert fl.CALLS["torch"] == before, "the Triton kernels did not run"
        assert torch.isfinite(ent).all(), f"{dtype}: entropy {ent}"
        assert torch.isfinite(logp).all(), f"{dtype}: logp {logp}"
        ref_lp, ref_ent, keep = _oracle(h.detach(), w.detach(), b, t, T)
        _close(logp, ref_lp, _tol(dtype), f"logp {dtype}")
        _close(ent, ref_ent, _tol(dtype), f"entropy {dtype}")

        coef = torch.randn(N, generator = g).to("cuda")
        (logp.sum() + (ent * coef).sum()).backward()
        hd = h.detach().double().requires_grad_(True)
        wd = w.detach().double().requires_grad_(train_head)
        rl, re, _ = _oracle(hd, wd, b, t, T)
        (rl.sum() + (re * coef.double()).sum()).backward()
        assert torch.isfinite(h.grad).all(), f"{dtype}: hidden grad has NaN / inf"
        _close(h.grad, hd.grad, 4 * _tol(dtype), f"hidden grad {dtype}")
        if train_head:
            assert torch.isfinite(w.grad).all(), f"{dtype}: head grad has NaN / inf"
            assert (w.grad[~keep[0]] == 0).all(), f"{dtype}: masked head rows got a gradient"
            _close(w.grad, wd.grad, 4 * _tol(dtype), f"head grad {dtype}")
            w.grad = None
        h.grad = None


@TRITON
@pytest.mark.parametrize("split_cols", [0, 512])
def test_masked_bias_matches_dropping_the_masked_tokens(monkeypatch, split_cols):
    # fp32: entropy over the full vocabulary with -inf rows equals entropy over only the kept rows.
    monkeypatch.setattr(fl, "_SPLIT_COLS", split_cols)
    N, H, V = 29, 32, 4103
    g = torch.Generator().manual_seed(3)
    h = torch.randn(N, H, generator = g).cuda()
    w = (torch.randn(V, H, generator = g) * H**-0.5 * 2).cuda()
    b = _masked_bias(V, split_cols, torch.float32)
    keep = torch.isfinite(b)
    remap = torch.cumsum(keep.long(), 0) - 1
    kc = keep.nonzero()[:, 0]
    t = kc[torch.randint(0, kc.numel(), (N,), generator = g).cuda()]
    with torch.no_grad():
        logp, ent = fused_linear_logprobs(h, w, t, bias = b, return_entropy = True, rows_per_chunk = 8)
        logp_k, ent_k = fused_linear_logprobs(h, w[keep], remap[t], bias = b[keep], return_entropy = True,
                                              rows_per_chunk = 8)
    assert torch.isfinite(ent).all()
    torch.testing.assert_close(ent, ent_k, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(logp, logp_k, rtol = 1e-5, atol = 1e-5)


@TRITON
@pytest.mark.parametrize("split_cols", [0, 512])
def test_masked_target_gives_neg_inf_logp_and_finite_entropy(monkeypatch, split_cols):
    # A target on a masked row, including one inside an all -inf split: logp = -inf, entropy and grads stay finite.
    monkeypatch.setattr(fl, "_SPLIT_COLS", split_cols)
    N, H, V = 21, 32, 4103
    g = torch.Generator().manual_seed(5)
    h = torch.randn(N, H, generator = g).cuda().requires_grad_(True)
    w = (torch.randn(V, H, generator = g) * H**-0.5 * 2).cuda()
    b = _masked_bias(V, split_cols, torch.float32)
    kc = torch.isfinite(b).nonzero()[:, 0]
    t = kc[torch.randint(0, kc.numel(), (N,), generator = g).cuda()]
    t[0], t[1] = 20, V - 1
    if split_cols:
        t[2] = split_cols + 3
    logp, ent = fused_linear_logprobs(h, w, t, bias = b, return_entropy = True, rows_per_chunk = 8)
    masked = ~torch.isfinite(b[t])
    assert (logp[masked] == NEG).all() and torch.isfinite(logp[~masked]).all()
    _, ref_ent, _ = _oracle(h.detach(), w, b, t, 1.0)
    _close(ent, ref_ent, 2e-4, "entropy")
    (logp[~masked].sum() + ent.sum()).backward()
    assert torch.isfinite(h.grad).all()


@TRITON
@pytest.mark.parametrize("train_head", [False, True])
@pytest.mark.parametrize("T", [1.0, 0.7])
def test_single_pass_forward_with_all_neg_inf_first_block(monkeypatch, train_head, T):
    # Single-pass forward kernel (no vocab split): every column of its first 4096-column block is -inf, so the
    # running max is still -inf after that block. Only the last 7 vocabulary rows are kept.
    monkeypatch.setattr(fl, "_SPLIT_COLS", 0)
    N, H, V = 23, 32, 4103
    g = torch.Generator().manual_seed(7)
    for dtype in _dtypes():
        h = torch.randn(N, H, generator = g).to("cuda", dtype).requires_grad_(True)
        w = (torch.randn(V, H, generator = g) * H**-0.5 * 2).to("cuda", dtype).requires_grad_(train_head)
        b = torch.randn(V, generator = g) * 0.1
        b[: V - 7] = NEG
        b = b.to("cuda", dtype)
        t = torch.randint(V - 7, V, (N,), generator = g).to("cuda")
        coef = torch.randn(N, generator = g).to("cuda")
        before = fl.CALLS["torch"]
        logp, ent = fused_linear_logprobs(h, w, t, bias = b, temperature = T, return_entropy = True,
                                          rows_per_chunk = 8)
        assert fl.CALLS["torch"] == before, "the Triton kernels did not run"
        assert torch.isfinite(ent).all(), f"{dtype}: entropy {ent}"
        assert torch.isfinite(logp).all(), f"{dtype}: logp {logp}"
        ref_lp, ref_ent, keep = _oracle(h.detach(), w.detach(), b, t, T)
        _close(logp, ref_lp, _tol(dtype), f"logp {dtype}")
        _close(ent, ref_ent, _tol(dtype), f"entropy {dtype}")
        (logp.sum() + (ent * coef).sum()).backward()
        hd = h.detach().double().requires_grad_(True)
        wd = w.detach().double().requires_grad_(train_head)
        rl, re, _ = _oracle(hd, wd, b, t, T)
        (rl.sum() + (re * coef.double()).sum()).backward()
        assert torch.isfinite(h.grad).all(), f"{dtype}: hidden grad has NaN / inf"
        _close(h.grad, hd.grad, 4 * _tol(dtype), f"hidden grad {dtype}")
        if train_head:
            assert torch.isfinite(w.grad).all(), f"{dtype}: head grad has NaN / inf"
            assert (w.grad[~keep[0]] == 0).all(), f"{dtype}: masked head rows got a gradient"
            _close(w.grad, wd.grad, 4 * _tol(dtype), f"head grad {dtype}")
