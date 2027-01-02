# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import math

import pytest
import torch

from unsloth_zoo.fused_losses import fused_linear as fl

BETAS = [0.0, 0.3, 0.5, 1.0]


def _oracle(hs, ws, bs, ht, wt, bt, keep, beta, temperature, scale, cap, k, divisor):
    """Naive fp64 generalized JSD (TRL GKD) over the teacher's top-k ids."""
    def project(h, w, b):
        x = h.double() @ w.double().t()
        if b is not None:
            x = x + b.double()
        x = x * scale
        if cap:
            x = cap * torch.tanh(x / cap)
        return x / temperature

    s = project(hs, ws, bs)[keep]
    with torch.no_grad():
        t = project(ht, wt, bt)[keep]
    ids = t.topk(k, dim = -1).indices
    ls = torch.log_softmax(s.gather(1, ids), -1)
    lt = torch.log_softmax(t.gather(1, ids), -1)
    if beta == 0.0:
        row = (lt.exp() * (lt - ls)).sum(-1)
    elif beta == 1.0:
        row = (ls.exp() * (ls - lt)).sum(-1)
    else:
        m = torch.logsumexp(torch.stack([ls + math.log(1 - beta), lt + math.log(beta)]), 0)
        row = beta * (lt.exp() * (lt - m)).sum(-1) + (1 - beta) * (ls.exp() * (ls - m)).sum(-1)
    return row.sum() / divisor


def _inputs(N = 24, H = 16, V = 40, seed = 0, bias = True):
    g = torch.Generator().manual_seed(seed)
    hs = torch.randn(N, H, generator = g) * 0.7
    ws = torch.randn(V, H, generator = g) * 0.5
    ht = hs + 0.3 * torch.randn(N, H, generator = g)
    wt = ws + 0.2 * torch.randn(V, H, generator = g)
    bs = 0.1 * torch.randn(V, generator = g) if bias else None
    bt = 0.1 * torch.randn(V, generator = g) if bias else None
    labels = torch.randint(0, V, (N,), generator = g)
    labels[::5] = -100
    return hs, ws, bs, ht, wt, bt, labels


def _run(fn_kwargs, hs, ws, bs, ht, wt, bt, labels, dtype = torch.float32):
    hs = hs.detach().to(dtype).clone().requires_grad_(True)
    ws = ws.detach().to(dtype).clone().requires_grad_(True)
    bs = None if bs is None else bs.detach().to(dtype).clone().requires_grad_(True)
    loss = fl.fused_linear_jsd(hs, ws, ht.to(dtype), wt.to(dtype), labels = labels, student_bias = bs,
                               teacher_bias = None if bt is None else bt.to(dtype), **fn_kwargs)
    loss.backward()
    return loss.detach(), hs.grad, ws.grad, None if bs is None else bs.grad


def _oracle_grads(hs, ws, bs, ht, wt, bt, labels, beta, temperature, scale, cap, k):
    keep = labels != -100
    h, w = hs.detach().double().requires_grad_(True), ws.detach().double().requires_grad_(True)
    b = None if bs is None else bs.detach().double().requires_grad_(True)
    loss = _oracle(h, w, b, ht, wt, bt, keep, beta, temperature, scale, cap, k, keep.sum().double())
    loss.backward()
    return loss.detach(), h.grad, w.grad, None if b is None else b.grad


def _close(got, want, tol):
    for g, w in zip(got, want):
        if w is None:
            assert g is None
            continue
        assert torch.allclose(g.double(), w, rtol = tol, atol = tol), (g.double() - w).abs().max()


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("transform", [(1.0, 0.0, 1.0), (0.5, 3.0, 1.7)], ids = ["plain", "scale_cap_temp"])
def test_k_equals_vocab_is_the_full_jsd(beta, transform):
    scale, cap, temperature = transform
    hs, ws, bs, ht, wt, bt, labels = _inputs()
    V = ws.shape[0]
    kw = dict(beta = beta, temperature = temperature, student_logit_scale = scale, student_logit_softcapping = cap,
              teacher_logit_scale = scale, teacher_logit_softcapping = cap)
    before = fl.CALLS.get("jsd_candidates", 0)
    cand = _run(dict(kw, candidate_k = V), hs, ws, bs, ht, wt, bt, labels)
    assert fl.CALLS["jsd_candidates"] == before + 1
    full = _run(kw, hs, ws, bs, ht, wt, bt, labels)
    oracle = _oracle_grads(hs, ws, bs, ht, wt, bt, labels, beta, temperature, scale, cap, V)
    _close(cand, oracle, 1e-5)
    _close(full, oracle, 1e-5)
    _close(cand, [x.double() for x in full], 1e-5)


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("k", [1, 5, 17])
@pytest.mark.parametrize("transform", [(1.0, 0.0, 1.0), (0.5, 3.0, 1.7)], ids = ["plain", "scale_cap_temp"])
def test_candidate_set_matches_the_fp64_oracle(beta, k, transform):
    scale, cap, temperature = transform
    hs, ws, bs, ht, wt, bt, labels = _inputs(seed = 1)
    kw = dict(beta = beta, temperature = temperature, student_logit_scale = scale, student_logit_softcapping = cap,
              teacher_logit_scale = scale, teacher_logit_softcapping = cap, candidate_k = k)
    got = _run(kw, hs, ws, bs, ht, wt, bt, labels)
    want = _oracle_grads(hs, ws, bs, ht, wt, bt, labels, beta, temperature, scale, cap, k)
    _close(got, want, 1e-5)
    if k == 1:
        # One candidate: both renormalized distributions are a point mass, so loss and gradients are 0.
        assert got[0].abs() < 1e-6 and got[1].abs().max() < 1e-6


def test_small_chunks_and_gather_windows_match(monkeypatch):
    hs, ws, bs, ht, wt, bt, labels = _inputs(N = 37, seed = 2)
    kw = dict(beta = 0.5, candidate_k = 7)
    ref = _run(kw, hs, ws, bs, ht, wt, bt, labels)
    monkeypatch.setattr(fl, "_JSD_CAND_GATHER_BYTES", 7 * 16 * 4 * 3)  # 3 rows per gather window
    got = _run(dict(kw, rows_per_chunk = 5), hs, ws, bs, ht, wt, bt, labels)
    _close(got, [x.double() for x in ref], 1e-6)


def test_bf16_follows_the_fp64_oracle():
    hs, ws, bs, ht, wt, bt, labels = _inputs(N = 32, H = 32, V = 64, seed = 3, bias = False)
    got = _run(dict(beta = 0.0, candidate_k = 16), hs, ws, bs, ht, wt, bt, labels, dtype = torch.bfloat16)
    r = lambda x: x.to(torch.bfloat16).float()  # noqa: E731
    want = _oracle_grads(r(hs), r(ws), None, r(ht), r(wt), None, labels, 0.0, 1.0, 1.0, 0.0, 16)
    assert torch.allclose(got[0].double(), want[0], rtol = 1e-3, atol = 1e-4)
    assert torch.allclose(got[1].double(), want[1], rtol = 2e-2, atol = 2e-3)


def test_default_is_the_full_vocabulary_op():
    hs, ws, bs, ht, wt, bt, labels = _inputs()
    before = (fl.CALLS["jsd"], fl.CALLS.get("jsd_candidates", 0))
    _run(dict(beta = 0.5), hs, ws, bs, ht, wt, bt, labels)
    assert (fl.CALLS["jsd"], fl.CALLS.get("jsd_candidates", 0)) == (before[0] + 1, before[1])


@pytest.mark.parametrize("k", [0, 41, 2.5, True])
def test_bad_candidate_k_is_refused(k):
    hs, ws, bs, ht, wt, bt, labels = _inputs()
    with pytest.raises(ValueError, match = "candidate_k"):
        fl.fused_linear_jsd(hs, ws, ht, wt, labels = labels, candidate_k = k)


def test_compiles_without_graph_break():
    hs, ws, _, ht, wt, _, labels = _inputs(bias = False)

    def f(h, w):
        return fl.fused_linear_jsd(h, w, ht, wt, labels = labels, beta = 0.5, candidate_k = 9)

    eager = _run(dict(beta = 0.5, candidate_k = 9), hs, ws, None, ht, wt, None, labels)
    h, w = hs.clone().requires_grad_(True), ws.clone().requires_grad_(True)
    loss = torch.compile(f, fullgraph = True, backend = "aot_eager")(h, w)
    loss.backward()
    _close((loss.detach(), h.grad, w.grad), [x.double() for x in eager[:3]], 1e-6)


@pytest.mark.parametrize("beta", [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_identical_student_and_teacher_give_exactly_zero(beta, dtype):
    g = torch.Generator().manual_seed(7)
    h = torch.randn(3, 127, generator = g).to(dtype)
    w = (torch.randn(128, 127, generator = g) * 0.5).to(dtype)
    hs = h.clone().requires_grad_(True)
    loss = fl.fused_linear_jsd(hs, w, h, w, beta = beta, candidate_k = 64)
    loss.backward()
    assert loss.item() == 0.0, loss.item()
    assert torch.count_nonzero(hs.grad) == 0, hs.grad.abs().max().item()


@pytest.mark.parametrize("grad", [True, False], ids = ["grad", "no_grad"])
@pytest.mark.parametrize("cap", [0.0, 3.0], ids = ["plain", "softcap"])
def test_candidate_weight_gathers_are_freed_before_the_next_gather(monkeypatch, grad, cap):
    # No earlier [rows, K, H] head gather may be alive when the next one starts.
    import weakref

    monkeypatch.setattr(fl, "_JSD_CAND_GATHER_BYTES", 1)
    original = fl._cand_logprobs
    live = []
    seen = []

    def tracked(w, *args):
        seen.append(sum(ref() is not None for ref in live))
        out = original(w, *args)
        live.append(weakref.ref(out[2]))
        return out

    monkeypatch.setattr(fl, "_cand_logprobs", tracked)
    hs, ws, bs, ht, wt, bt, labels = _inputs(N = 12)
    kw = dict(beta = 0.5, candidate_k = 7, rows_per_chunk = 5, student_logit_softcapping = cap,
              teacher_logit_softcapping = cap)
    with torch.set_grad_enabled(grad):
        got = _run(kw, hs, ws, bs, ht, wt, bt, labels) if grad else (
            fl.fused_linear_jsd(hs, ws, ht, wt, labels = labels, student_bias = bs, teacher_bias = bt, **kw),)
    monkeypatch.setattr(fl, "_cand_logprobs", original)
    want = _run(kw, hs, ws, bs, ht, wt, bt, labels) if grad else (
        fl.fused_linear_jsd(hs, ws, ht, wt, labels = labels, student_bias = bs, teacher_bias = bt, **kw),)
    assert len(seen) == 2 * int((labels != -100).sum())
    assert seen == [0] * len(seen), seen
    for g, w in zip(got, want):
        assert (g is None and w is None) or torch.equal(g, w)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("teacher_dtype", [torch.bfloat16, torch.float32])
def test_candidate_weight_gradient_obeys_the_gather_budget(monkeypatch, teacher_dtype, device):
    import weakref

    hs, ws, _, ht, wt, _, labels = _inputs(N = 19, seed = 41, bias = False)
    k, H = 7, ws.shape[1]
    budget = 2 * k * H * 4  # Four bf16 rows but only two fp32 rows.
    hs, ws = (x.to(device, torch.bfloat16) for x in (hs, ws))
    ht, wt = (x.to(device, teacher_dtype) for x in (ht, wt))
    labels = labels.to(device)

    def run():
        h, w = hs.detach().requires_grad_(), ws.detach().requires_grad_()
        loss = fl.fused_linear_jsd(h, w, ht, wt, labels = labels, beta = 0.5, candidate_k = k, rows_per_chunk = 9)
        loss.backward()
        return loss.detach(), h.grad, w.grad

    expected = run()
    gathers, updates, refs = [], [], []
    original, add = fl._cand_logprobs, torch.Tensor.index_add_

    def track_gather(*args):
        result = original(*args)
        gathers.append(result[2].nbytes)
        refs.append(weakref.ref(result[2]))
        return result

    def track_add(dst, dim, index, src, *args, **kwargs):
        if dst.shape == ws.shape:
            updates.append((src.nbytes, refs[-1]() is not None))
        return add(dst, dim, index, src, *args, **kwargs)

    monkeypatch.setattr(fl, "_JSD_CAND_GATHER_BYTES", budget)
    monkeypatch.setattr(fl, "_cand_logprobs", track_gather)
    monkeypatch.setattr(torch.Tensor, "index_add_", track_add)
    actual = run()
    assert max(gathers) <= budget
    assert max(nbytes for nbytes, _ in updates) <= budget
    assert not any(live for _, live in updates)
    assert sum(nbytes for nbytes, _ in updates) == int((labels != -100).sum()) * k * H * 4
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol = 1e-2, atol = 1e-5)
