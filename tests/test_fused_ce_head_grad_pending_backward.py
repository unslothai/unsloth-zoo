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

"""Head gradient written into .grad in the loss forward: another backward accumulating into the same .grad while
that forward is pending must not count the head gradient twice (CPU with the device gate lifted, CUDA if present)."""

import pytest
import torch
import torch.nn.functional as F

from unsloth_zoo.fused_losses import fused_linear as fl

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V, H, N = 512, 32, 64


def _run(monkeypatch, inplace, scenario):
    monkeypatch.setattr(fl, "_HEAD_INPLACE", inplace)
    monkeypatch.setattr(fl, "_HEAD_DEVICES", ("cuda", "cpu"))
    fl._HEAD_S["last"] = None
    g = torch.Generator().manual_seed(0)
    w = torch.nn.Parameter((torch.randn(V, H, generator = g) * 0.1).to(DEV))
    xa, xb = torch.randn(N, H, generator = g).to(DEV), torch.randn(N, H, generator = g).to(DEV)
    ta, tb = torch.randint(0, V, (N,), generator = g).to(DEV), torch.randint(0, V, (N,), generator = g).to(DEV)
    ids = torch.randint(0, V, (8,), generator = g).to(DEV)

    def f(x, t, tied):
        h = x + F.embedding(ids, w).mean(0) if tied else x
        return fl.fused_linear_cross_entropy(h, w, None, t, divisor = N)

    f(xa, ta, False).backward()  # learns the backward factor
    n0 = fl.CALLS["ce_head_inplace"]
    if scenario == "tied_two_pending":
        la, lb = f(xa, ta, True), f(xb, tb, True)
        la.backward()
        lb.backward()
    elif scenario == "aux_backward_between":
        lb = f(xb, tb, False)
        (w * 0.5).sum().backward()
        lb.backward()
    elif scenario == "zeroed_then_aux":
        lb = f(xb, tb, False)
        w.grad.zero_()
        (w * 0.5).sum().backward()
        lb.backward()
    return w.grad.clone(), fl.CALLS["ce_head_inplace"] - n0


@pytest.mark.parametrize("scenario", ["tied_two_pending", "aux_backward_between", "zeroed_then_aux"])
def test_other_backward_while_pending(monkeypatch, scenario):
    ref, n_ref = _run(monkeypatch, False, scenario)
    got, n_got = _run(monkeypatch, True, scenario)
    assert n_ref == 0 and n_got >= 1
    torch.testing.assert_close(got, ref, rtol = 1e-5, atol = 1e-6)


def test_hooks_removed_after_backward(monkeypatch):
    _run(monkeypatch, True, "aux_backward_between")
    monkeypatch.setattr(fl, "_HEAD_DEVICES", ("cuda", "cpu"))
    w = torch.nn.Parameter(torch.randn(V, H, device = DEV))
    x, t = torch.randn(N, H, device = DEV), torch.randint(0, V, (N,), device = DEV)
    loss = fl.fused_linear_cross_entropy(x, w, None, t, divisor = N)
    assert w._backward_hooks and w._post_accumulate_grad_hooks
    loss.backward()
    assert not w._backward_hooks and not w._post_accumulate_grad_hooks
    loss = fl.fused_linear_cross_entropy(x, w, None, t, divisor = N)
    del loss  # graph freed without backward: undo also drops the hooks
    assert not w._backward_hooks and not w._post_accumulate_grad_hooks


def test_overflow_under_old_factor_recovers_on_fresh_grad(monkeypatch):
    # fp16 GradScaler: the pre-applied write overflows under the old (larger) scale, backward sees the lowered one.
    monkeypatch.setattr(fl, "_HEAD_DEVICES", ("cuda", "cpu"))
    dt = torch.float16
    g = torch.Generator().manual_seed(0)
    w0 = (torch.randn(V, H, generator = g) * 0.1).to(DEV, dt)
    x, t = torch.randn(N, H, generator = g).to(DEV, dt), torch.randint(0, V, (N,), generator = g).to(DEV)
    out = {}
    for inplace in (False, True):
        monkeypatch.setattr(fl, "_HEAD_INPLACE", inplace)
        fl._HEAD_S["last"] = torch.tensor(4e6, dtype = torch.float64)
        w = torch.nn.Parameter(w0.clone())
        (fl.fused_linear_cross_entropy(x, w, None, t, divisor = 1) * 2.0).backward()
        out[inplace] = w.grad.clone()
    assert torch.isfinite(out[False]).all()
    torch.testing.assert_close(out[True], out[False], rtol = 0, atol = 0)


@pytest.mark.skipif(fl._TOP_SAVED_HOOKS is None, reason = "needs torch >= 2.8")
def test_non_reentrant_checkpoint_keeps_stock_path(monkeypatch):
    from torch.utils.checkpoint import checkpoint
    monkeypatch.setattr(fl, "_HEAD_DEVICES", ("cuda", "cpu"))
    g = torch.Generator().manual_seed(0)
    w0 = (torch.randn(V, H, generator = g) * 0.1).to(DEV)
    h0, t = torch.randn(N, H, generator = g).to(DEV), torch.randint(0, V, (N,), generator = g).to(DEV)
    out = {}
    for inplace in (False, True):
        monkeypatch.setattr(fl, "_HEAD_INPLACE", inplace)
        fl._HEAD_S["last"] = None
        w = torch.nn.Parameter(w0.clone())
        h = h0.clone().requires_grad_(True)
        lf = lambda x: fl.fused_linear_cross_entropy(x, w, None, t, divisor = N)  # noqa: E731
        lf(h).backward()
        for _ in range(2):
            checkpoint(lf, h, use_reentrant = False).backward()
        out[inplace] = (w.grad, h.grad)
    torch.testing.assert_close(out[True][0], out[False][0])
    torch.testing.assert_close(out[True][1], out[False][1])
