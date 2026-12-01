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

"""Fused CE writes the head gradient into lm_head.weight.grad during the loss forward (CUDA, eager).

Grads over 2 optimizer steps of GA 4 match the stock op (UNSLOTH_FUSED_CE_HEAD_GRAD_INPLACE=0), and the repair paths
(changed backward factor, .grad replaced or zeroed, forward without backward, retain_graph) keep them equal."""

import pytest
import torch
import torch.nn.functional as F

from unsloth_zoo.fused_losses import fused_linear as fl

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")

V, H, N, GA = 50257, 256, 1536, 4
DEV = "cuda"
TRACKED = ("ce_head_inplace", "ce_head_repair", "ce_head_undo")


def _run(monkeypatch, inplace, wdtype, scale_seq = None, tied = False, scaler = None, autocast = None, event = None,
         frozen = False, oracle = False):
    monkeypatch.setattr(fl, "_HEAD_INPLACE", inplace)
    fl._HEAD_S["last"] = None
    torch.manual_seed(0)
    w = (torch.randn(V, H, device = DEV) * 0.02).to(wdtype)
    x0 = torch.randn(GA, N, H, device = DEV).to(wdtype if autocast is None else torch.float32)
    if oracle:
        w, x0, autocast = w.float(), x0.float(), None
    w = torch.nn.Parameter(w, requires_grad = not frozen)
    t = torch.randint(0, V, (GA, N), device = DEV)
    t[:, ::7] = -100
    ids = torch.randint(0, V, (GA, 64), device = DEV)
    before = {k: fl.CALLS.get(k, 0) for k in TRACKED}
    grads = []
    for step in range(2):
        for k in range(GA):
            x = x0[k].clone().requires_grad_(True)
            with torch.autocast("cuda", autocast or torch.bfloat16, enabled = autocast is not None):
                hid = x
                if tied:
                    hid = hid + F.embedding(ids[k], w).mean(0, keepdim = True).to(hid.dtype)
                loss = fl.fused_linear_cross_entropy(hid, w, None, t[k], divisor = (t[k] != -100).sum(),
                                                     scaling = scaler)
            ev = event if (step, k) == (1, 2) else None
            if ev == "drop":
                del loss, hid
                continue
            if ev == "none":
                w.grad = None
            if ev == "zero":
                w.grad.zero_()
            out = loss * (1.0 / GA if scale_seq is None else scale_seq[k % len(scale_seq)])
            if scaler is not None:
                out = out * scaler
            out.backward(retain_graph = ev == "retain")
            if ev == "retain":
                out.backward()
            grads.append(x.grad.float())
        if step == 0:
            g0 = None if w.grad is None else w.grad.float().clone()
            w.grad = None
    eng = {k: fl.CALLS.get(k, 0) - before[k] for k in TRACKED}
    return (None if w.grad is None else w.grad.float()), g0, torch.stack(grads), eng


def _rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


CASES = {
    "fp32": dict(wdtype = torch.float32),
    "bf16": dict(wdtype = torch.bfloat16),
    "fp16_grad_scaler": dict(wdtype = torch.float16, scaler = 65536.0),
    "fp32_bf16_autocast": dict(wdtype = torch.float32, autocast = torch.bfloat16),
    "bf16_factor_1": dict(wdtype = torch.bfloat16, scale_seq = [1.0]),
    "tied_bf16": dict(wdtype = torch.bfloat16, tied = True),
    "factor_changes": dict(wdtype = torch.bfloat16, scale_seq = [0.25, 0.25, 1.0 / 3, 0.25]),
    "grad_set_to_none": dict(wdtype = torch.bfloat16, event = "none"),
    "grad_zeroed": dict(wdtype = torch.bfloat16, event = "zero"),
    "forward_without_backward": dict(wdtype = torch.bfloat16, event = "drop"),
    "forward_without_backward_fp32": dict(wdtype = torch.float32, event = "drop"),
    "retain_graph": dict(wdtype = torch.bfloat16, event = "retain"),
}
EXPECT = {"factor_changes": "ce_head_repair", "grad_set_to_none": "ce_head_repair", "grad_zeroed": "ce_head_repair",
          "retain_graph": "ce_head_repair", "forward_without_backward": "ce_head_undo",
          "forward_without_backward_fp32": "ce_head_undo"}


@pytest.mark.parametrize("name", list(CASES))
def test_matches_stock_op(monkeypatch, name):
    kw = dict(CASES[name])
    if kw.get("scaler") is not None:
        kw["scaler"] = torch.tensor(kw["scaler"], device = DEV)
    ref = _run(monkeypatch, False, **kw)
    got = _run(monkeypatch, True, **kw)
    assert ref[3]["ce_head_inplace"] == 0
    assert got[3]["ce_head_inplace"] >= 2 * GA - 1  # the first call learns the backward factor
    if name in EXPECT:
        assert got[3][EXPECT[name]] >= 1, got[3]
    else:
        assert got[3]["ce_head_repair"] == 0 and got[3]["ce_head_undo"] == 0, got[3]
    # hidden-state gradients do not change at all
    assert torch.equal(ref[2], got[2])
    half = kw["wdtype"] != torch.float32
    tol = 2e-2 if half else 1e-5
    assert _rel(got[0], ref[0]) < tol and _rel(got[1], ref[1]) < tol
    if half and "event" not in kw:
        # reordered half accumulation: no further from an fp32 oracle than the stock op
        orc = _run(monkeypatch, False, oracle = True, **kw)[0]
        assert _rel(got[0], orc) <= 1.5 * _rel(ref[0], orc) + 1e-6


def test_frozen_head_and_no_grad_untouched(monkeypatch):
    got = _run(monkeypatch, True, torch.bfloat16, frozen = True)
    assert got[0] is None and got[3]["ce_head_inplace"] == 0
    monkeypatch.setattr(fl, "_HEAD_INPLACE", True)
    w = torch.nn.Parameter(torch.randn(V, H, device = DEV, dtype = torch.bfloat16) * 0.02)
    x = torch.randn(N, H, device = DEV, dtype = torch.bfloat16, requires_grad = True)
    t = torch.randint(0, V, (N,), device = DEV)
    fl.fused_linear_cross_entropy(x, w, None, t, divisor = N).backward()
    g = w.grad.clone()
    n0 = fl.CALLS["ce_head_inplace"]
    with torch.no_grad():
        fl.fused_linear_cross_entropy(x, w, None, t, divisor = N)
    assert torch.equal(g, w.grad) and fl.CALLS["ce_head_inplace"] == n0


def test_hooked_head_keeps_stock_path(monkeypatch):
    monkeypatch.setattr(fl, "_HEAD_INPLACE", True)
    fl._HEAD_S["last"] = None
    w = torch.nn.Parameter(torch.randn(V, H, device = DEV, dtype = torch.bfloat16) * 0.02)
    x = torch.randn(N, H, device = DEV, dtype = torch.bfloat16)
    t = torch.randint(0, V, (N,), device = DEV)
    fired = []
    w.register_post_accumulate_grad_hook(lambda p: fired.append(1))
    n0 = fl.CALLS["ce_head_inplace"]
    for _ in range(3):
        fl.fused_linear_cross_entropy(x, w, None, t, divisor = N).backward()
    assert len(fired) == 3 and fl.CALLS["ce_head_inplace"] == n0


@pytest.mark.parametrize("mode", ["autograd_grad", "backward_inputs_hidden"])
@pytest.mark.parametrize("had_grad", [False, True])
def test_captured_backward_returns_grad_and_leaves_param_grad(monkeypatch, mode, had_grad):
    # torch.autograd.grad / backward(inputs=...) never run AccumulateGrad: the pre-applied part comes back out.
    x = torch.randn(N, H, device = DEV, dtype = torch.bfloat16)
    t = torch.randint(0, V, (N,), device = DEV)
    w0 = torch.randn(V, H, device = DEV, dtype = torch.bfloat16) * 0.02
    out = {}
    for inplace in (False, True):
        monkeypatch.setattr(fl, "_HEAD_INPLACE", inplace)
        fl._HEAD_S["last"] = None
        w = torch.nn.Parameter(w0.clone())
        h = x.clone().requires_grad_(True)
        fl.fused_linear_cross_entropy(h, w, None, t, divisor = N).backward()  # learns the factor
        if not had_grad:
            w.grad = None
        before = None if w.grad is None else w.grad.clone()
        n0 = fl.CALLS["ce_head_inplace"]
        h = x.clone().requires_grad_(True)
        loss = fl.fused_linear_cross_entropy(h, w, None, t, divisor = N)
        if mode == "autograd_grad":
            gh, gw = torch.autograd.grad(loss, (h, w))
        else:
            loss.backward(inputs = [h])
            gh, gw = h.grad, None
        out[inplace] = (gh, gw, before, w.grad, fl.CALLS["ce_head_inplace"] - n0)
    ref, got = out[False], out[True]
    assert got[4] == 1 and ref[4] == 0
    assert torch.equal(ref[0], got[0])
    if ref[1] is not None:
        assert torch.equal(ref[1], got[1])
    if ref[3] is None:
        assert got[3] is None  # .grad created by the forward is restored to None exactly
    else:
        # taken back out of an existing bf16 .grad: (G + x) - x, equal up to an ulp or two of G + x
        assert _rel(got[3].float(), ref[3].float()) < 2e-2
