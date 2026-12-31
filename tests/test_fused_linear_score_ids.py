# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import math
import os

import pytest
import torch

from unsloth_zoo.fused_losses import fused_linear as fl

DEV = os.environ.get("UNSLOTH_TEST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
V, H, N = 211, 24, 37


def _case(seed, K, dtype, dup = True, pads = True, confident = False, bias = False):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(V, H, generator = g, dtype = torch.float64) * 0.4
    h = torch.randn(N, H, generator = g, dtype = torch.float64)
    if confident:
        w[7] = h[:5].mean(0) * 3.0
        h[:5] = h[:5] * 0.1 + w[7] * 2.0
    b = torch.randn(V, generator = g, dtype = torch.float64) * 0.3 if bias else None
    t = torch.randint(0, V, (N,), generator = g)
    t[::6] = -100
    ids = torch.randint(0, V, (N, K), generator = g)
    if confident:
        ids[:5, 0] = 7
    if dup and K > 1:
        ids[:, -1] = ids[:, 0]
        ids[1::3, 1 % K] = t[1::3].clamp_min(0)
    if pads:
        ids[::4, -1] = -1
        ids[2, :] = -1
        ids[3, 0] = V + 5
    gw = torch.randn(N, K, generator = g, dtype = torch.float64)
    gt = torch.randn(N, generator = g, dtype = torch.float64)
    mask = torch.ones(N, dtype = torch.bool)
    mask[10] = False
    cast = lambda x: None if x is None else x.to(DEV, dtype)  # noqa: E731
    return cast(h), cast(w), cast(b), t.to(DEV), ids.to(DEV), mask.to(DEV), gw.to(DEV), gt.to(DEV)


def _oracle(h, w, b, t, ids, mask, gw, gt, T, scale, cap):
    h = h.detach().double().requires_grad_()
    w = w.detach().double().requires_grad_()
    b = None if b is None else b.detach().double().requires_grad_()
    x = h @ w.t() + (b if b is not None else 0.0)
    x = x * scale
    if cap:
        x = cap * torch.tanh(x / cap)
    lp = torch.log_softmax(x / T, -1)
    ok = (ids >= 0) & (ids < V) & mask.unsqueeze(1)
    s = torch.where(ok, lp.gather(1, ids.clamp(0, V - 1)), 0.0)
    okt = (t >= 0) & (t < V) & mask
    m = torch.where(okt, lp.gather(1, t.clamp(0, V - 1).unsqueeze(1)).squeeze(1), 0.0)
    ((s * gw.double()).sum() + (m * gt.double()).sum()).backward()
    return m.detach(), s.detach(), h.grad, w.grad, None if b is None else b.grad


def _fused(h, w, b, t, ids, mask, gw, gt, T, scale, cap, rows = None):
    h = h.detach().clone().requires_grad_()
    w = w.detach().clone().requires_grad_()
    b = None if b is None else b.detach().clone().requires_grad_()
    m, s = fl.fused_linear_logprobs(h, w, t, bias = b, mask = mask, temperature = T,
                                    logit_scale_multiply = 0.0 if scale == 1.0 else scale, logit_softcapping = cap,
                                    rows_per_chunk = rows, score_ids = ids)
    ((s.double() * gw.double()).sum() + (m.double() * gt.double()).sum()).backward()
    return m.detach(), s.detach(), h.grad, w.grad, None if b is None else b.grad


def _kpass(h, w, b, t, ids, mask, gw, gt, T, scale, cap):
    h = h.detach().clone().requires_grad_()
    w = w.detach().clone().requires_grad_()
    b = None if b is None else b.detach().clone().requires_grad_()
    kw = dict(bias = b, mask = mask, temperature = T, logit_scale_multiply = 0.0 if scale == 1.0 else scale,
              logit_softcapping = cap)
    m = fl.fused_linear_logprobs(h, w, t, **kw)
    s = torch.stack([fl.fused_linear_logprobs(h, w, ids[:, k], **kw) for k in range(ids.shape[1])], 1)
    ((s.double() * gw.double()).sum() + (m.double() * gt.double()).sum()).backward()
    return m.detach(), s.detach(), h.grad, w.grad, None if b is None else b.grad


def _err(a, ref):
    return ((a.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


TRANSFORMS = {"plain": (1.0, 1.0, 0.0), "temp_scale_cap": (0.7, 0.5, 4.0)}


@pytest.mark.parametrize("K", [1, 8, 32])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tf", list(TRANSFORMS))
@pytest.mark.parametrize("bias", [False, True])
def test_matches_oracle_and_k_pass(K, dtype, tf, bias):
    if dtype == torch.bfloat16 and DEV == "cpu" and K == 32 and tf == "temp_scale_cap":
        pytest.skip(reason = "slow on CPU; bf16 K=32 runs on the plain transform and on GPU")
    T, scale, cap = TRANSFORMS[tf]
    args = _case(K * 7 + bias, K, dtype, bias = bias, confident = tf == "plain") + (T, scale, cap)
    orc = _oracle(*args)
    n0 = dict(fl.CALLS)
    got = _fused(*args, rows = 8)
    assert fl.CALLS["score_logprobs"] == n0["score_logprobs"] + 1
    assert fl.CALLS["logprobs"] == n0["logprobs"]
    ref = _kpass(*args)
    names = ("logps", "score", "grad_h", "grad_w", "grad_b")
    # Row stats are float32 for every dtype: float64 is only float32 accurate.
    tol_v = {torch.float64: 1e-6, torch.float32: 1e-5, torch.bfloat16: 3e-2}[dtype]
    tol_g = {torch.float64: 1e-5, torch.float32: 1e-5, torch.bfloat16: 3e-2}[dtype]
    for name, a, r, o in zip(names, got, ref, orc):
        if o is None:
            continue
        tol = tol_v if name in ("logps", "score") else tol_g
        ea, er = _err(a, o), _err(r, o)
        assert ea < tol, (name, ea, er)
        assert ea <= 2.0 * er + tol / 10, (name, ea, er)


def test_pads_masked_rows_and_out_of_range_are_zero_with_zero_grad():
    h, w, b, t, ids, mask, gw, gt = _case(3, 8, torch.float64)
    m, s, gh, gwt, _ = _fused(h, w, b, t, ids, mask, gw, gt, 1.0, 1.0, 0.0)
    ok = (ids >= 0) & (ids < V) & mask.unsqueeze(1)
    assert torch.all(s[~ok] == 0)
    assert torch.all(s[ok] < 0)
    assert torch.all(m[~mask] == 0)
    assert torch.all(gh[10] == 0)


def test_duplicates_count_each_occurrence():
    h, w, b, t, ids, mask, gw, gt = _case(4, 4, torch.float64, pads = False)
    ids[:, 1] = ids[:, 0]
    ids[:, 2] = ids[:, 0]
    one = ids[:, :2].clone()
    g1 = gw[:, :2].clone()
    g1[:, 0] = gw[:, 0] + gw[:, 1] + gw[:, 2]
    g1[:, 1] = gw[:, 3]
    one[:, 1] = ids[:, 3]
    a = _fused(h, w, b, t, ids, mask, gw, gt, 1.0, 1.0, 0.0)
    c = _fused(h, w, b, t, one, mask, g1, gt, 1.0, 1.0, 0.0)
    torch.testing.assert_close(a[2], c[2], rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(a[3], c[3], rtol = 1e-5, atol = 1e-6)


def test_frozen_head_and_no_grad():
    h, w, b, t, ids, mask, gw, gt = _case(5, 8, torch.float32)
    hh = h.clone().requires_grad_()
    m, s = fl.fused_linear_logprobs(hh, w, t, score_ids = ids, mask = mask)
    (s * gw.float()).sum().backward()
    orc = _oracle(h, w, b, t, ids, mask, gw, torch.zeros_like(gt), 1.0, 1.0, 0.0)
    assert _err(hh.grad, orc[2]) < 1e-5
    with torch.no_grad():
        m2, s2 = fl.fused_linear_logprobs(h, w, t, score_ids = ids, mask = mask)
    torch.testing.assert_close(s2, s.detach())


@pytest.mark.parametrize("tail", [False, True])
def test_detached_score_entropy(tail):
    h, w, b, t, ids, mask, _, _ = _case(91, 7, torch.float32, bias = True)
    h.requires_grad_()
    w.requires_grad_()
    t[2] = -1  # No valid score id or target in this row.
    kw = dict(score_ids = ids, return_score_tail = tail, bias = b, mask = mask, temperature = 0.8)
    before = fl.CALLS["score_logprobs"]
    joined = fl.fused_linear_logprobs(h, w, t, return_score_entropy = True, **kw)
    assert fl.CALLS["score_logprobs"] == before + 1
    assert not joined[-1].requires_grad
    lp = ((h.detach().double() @ w.detach().double().t() + b.double()) / 0.8).log_softmax(-1)
    active = mask & (((t >= 0) & (t < V)) | ((ids >= 0) & (ids < V)).any(-1))
    ref = torch.where(active, -(lp.exp() * lp).sum(-1), 0.0)
    torch.testing.assert_close(joined[-1].double(), ref, rtol = 2e-5, atol = 2e-5)
    old = fl.fused_linear_logprobs(h, w, t, **kw)
    torch.testing.assert_close(joined[:-1], old)
    def grads(values):
        return torch.autograd.grad(sum(x.sum() for x in values), (h, w))
    torch.testing.assert_close(grads(joined[:-1]), grads(old))


def test_rejects_extras_and_bad_shape():
    h, w, b, t, ids, mask, gw, gt = _case(6, 4, torch.float32)
    with pytest.raises(ValueError):
        fl.fused_linear_logprobs(h, w, t, score_ids = ids, return_entropy = True)
    with pytest.raises(ValueError):
        fl.fused_linear_logprobs(h, w, t, score_ids = ids[:-1])


def test_gradcheck_float64():
    g = torch.Generator().manual_seed(9)
    h = torch.randn(5, 6, generator = g, dtype = torch.float64).to(DEV).requires_grad_()
    w = (torch.randn(13, 6, generator = g, dtype = torch.float64) * 0.5).to(DEV).requires_grad_()
    b = (torch.randn(13, generator = g, dtype = torch.float64) * 0.5).to(DEV).requires_grad_()
    t = torch.tensor([1, 2, -100, 4, 5], device = DEV)
    ids = torch.tensor([[1, 1, 3], [0, -1, 12], [5, 6, 7], [4, 4, 4], [2, 9, -1]], device = DEV)

    def f(h, w, b):
        m, s = fl.fused_linear_logprobs(h, w, t, bias = b, score_ids = ids, temperature = 0.8,
                                        logit_softcapping = 3.0)
        return m, s

    # Float32 row stats: eps 1e-3 finite differences resolve gradients only to ~1e-4.
    assert torch.autograd.gradcheck(f, (h, w, b), eps = 1e-3, atol = 2e-3, rtol = 2e-3)
    assert not math.isnan(float(f(h, w, b)[1].sum()))


def test_fp16_large_summed_grad_stays_finite():
    # The fp16 single-target dz overflows at the reference column; overwrite it, don't subtract.
    g = torch.Generator().manual_seed(11)
    h = torch.zeros(2, 4, dtype = torch.float16, device = DEV, requires_grad = True)
    w = torch.randn(V, 4, generator = g).to(DEV, torch.float16).requires_grad_()
    b = torch.zeros(V, dtype = torch.float16, device = DEV, requires_grad = True)
    ids = torch.arange(33, device = DEV).unsqueeze(0).repeat(2, 1)
    _, s = fl.fused_linear_logprobs(h, w, torch.zeros(2, dtype = torch.long, device = DEV), bias = b, score_ids = ids)
    (s * 3000).sum().backward()
    for x in (h, w, b):
        assert torch.isfinite(x.grad.float()).all()


def test_single_row():
    h, w, b, t, ids, mask, gw, gt = _case(12, 4, torch.float32, pads = False)
    m, s = fl.fused_linear_logprobs(h[:1], w, t[:1].clamp_min(0), score_ids = ids[:1])
    lp = torch.log_softmax(h[:1].double() @ w.double().t(), -1)
    torch.testing.assert_close(s.double(), lp.gather(1, ids[:1]), rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("lead, K", [((0,), 4), ((2, 0), 2), ((3,), 0), ((0,), 0)])
def test_empty_rows_or_no_score_ids(lead, K):
    torch.manual_seed(0)
    w = (torch.randn(50, 16, device = DEV) * 0.3).requires_grad_()
    h = torch.randn(*lead, 16, device = DEV, requires_grad = True)
    t = torch.randint(0, 50, lead, device = DEV)
    m, s = fl.fused_linear_logprobs(h, w, t, score_ids = torch.randint(0, 50, (*lead, K), device = DEV))
    assert m.shape == lead and s.shape == (*lead, K)
    (m.sum() + s.sum()).backward()
    if h.numel() == 0:
        assert torch.count_nonzero(w.grad) == 0
    else:
        torch.testing.assert_close(m, fl.fused_linear_logprobs(h.detach(), w.detach(), t), rtol = 0, atol = 0)


def test_frozen_fp16_head_keeps_small_hidden_grad():
    w = torch.tensor([[18.0], [0.0]], dtype = torch.float16, device = DEV)
    zero = torch.zeros(2, dtype = torch.long, device = DEV)
    h = torch.ones(2, 1, dtype = torch.float16, device = DEV, requires_grad = True)
    fl.fused_linear_logprobs(h, w, zero, score_ids = zero.unsqueeze(1))[1].sum().backward()
    ref = torch.ones(2, 1, dtype = torch.float16, device = DEV, requires_grad = True)
    fl.fused_linear_logprobs(ref, w, zero).sum().backward()
    assert ref.grad.abs().max() > 0
    torch.testing.assert_close(h.grad, ref.grad, rtol = 1e-3, atol = 0.0)


def test_scores_share_the_vocabulary_pass_rounding():
    # bf16 logits 1001 and 1000 round to one value; scores must normalize with the same rounding.
    h = torch.ones(2, 2, dtype = torch.bfloat16, device = DEV)
    w = torch.tensor([[1000.0, 1.0], [1000.0, 0.0]], dtype = torch.bfloat16, device = DEV)
    ids = torch.tensor([[0, 1], [0, 1]], device = DEV)
    _, s = fl.fused_linear_logprobs(h, w, torch.zeros(2, dtype = torch.long, device = DEV), score_ids = ids)
    per = torch.stack([fl.fused_linear_logprobs(h, w, ids[:, k]) for k in range(2)], -1)
    torch.testing.assert_close(s, per, rtol = 0.0, atol = 1e-6)


@pytest.mark.parametrize("gscale", [1.0, 1e-4, 1e-7])
def test_frozen_fp16_head_single_pass_small_grads(gscale):
    V, H, N, K = 2048, 64, 6, 8
    gen = torch.Generator().manual_seed(0)
    h16 = torch.randn(N, H, generator = gen).half()
    w16 = (torch.randn(V, H, generator = gen) * 0.5).half()
    ids = torch.randint(0, V, (N, K), generator = gen)
    ids[0, -2:] = -1
    t = ids[:, 0].clamp_min(0)
    gt = torch.randn(N, generator = gen).double() * gscale
    gs = torch.randn(N, K, generator = gen).double() * gscale
    ho = h16.double().requires_grad_()
    lpo = torch.log_softmax(ho @ w16.double().t(), -1)
    so = torch.where(ids >= 0, lpo.gather(1, ids.clamp_min(0)), torch.zeros((), dtype = torch.float64))
    ((lpo.gather(1, t[:, None])[:, 0] * gt).sum() + (so * gs).sum()).backward()
    w, tt, ii = w16.to(DEV), t.to(DEV), ids.to(DEV)

    def err(single):
        h = h16.to(DEV).requires_grad_()
        if single:
            m, s = fl.fused_linear_logprobs(h, w, tt, score_ids = ii)
        else:
            m = fl.fused_linear_logprobs(h, w, tt)
            s = torch.stack([fl.fused_linear_logprobs(h, w, ii[:, k]) for k in range(K)], -1)
        ((m.double() * gt.to(DEV)).sum() + (s.double() * gs.to(DEV)).sum()).backward()
        return ((h.grad.double().cpu() - ho.grad).norm() / ho.grad.norm()).item()

    n0 = fl.CALLS["score_logprobs"]
    e_single = err(True)
    assert fl.CALLS["score_logprobs"] == n0 + 1
    floor = ((ho.grad.half().double() - ho.grad).norm() / ho.grad.norm()).item()
    assert e_single <= floor + 1e-3, (e_single, floor)
    assert e_single <= err(False) * 1.05


def test_score_tail_gradcheck_float64():
    g = torch.Generator().manual_seed(9)
    h = torch.randn(5, 6, generator = g, dtype = torch.float64).to(DEV).requires_grad_()
    w = (torch.randn(13, 6, generator = g, dtype = torch.float64) * 0.5).to(DEV).requires_grad_()
    b = (torch.randn(13, generator = g, dtype = torch.float64) * 0.5).to(DEV).requires_grad_()
    t = torch.tensor([1, 2, -100, 4, 5], device = DEV)
    ids = torch.tensor([[1, 1, 3], [0, -1, 12], [5, 6, 7], [4, 4, 4], [2, 9, -1]], device = DEV)

    def f(h, w, b):
        return fl.fused_linear_logprobs(h, w, t, bias = b, score_ids = ids, temperature = 0.8, logit_softcapping = 3.0,
                                        return_score_tail = True)

    assert torch.autograd.gradcheck(f, (h, w, b), eps = 1e-3, atol = 2e-3, rtol = 2e-3)
    m, s, tail = f(h, w, b)
    z = torch.tanh((h @ w.t() + b) / 3.0) * 3.0 / 0.8
    lp = torch.log_softmax(z, -1)
    for r in range(5):
        keep = sorted({int(i) for i in ids[r] if i >= 0})
        ref = torch.log1p(-lp[r, keep].exp().sum()) if keep else torch.zeros((), dtype = torch.float64)
        torch.testing.assert_close(tail[r].double(), ref.detach(), rtol = 1e-5, atol = 1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("boost", [6.0, 18.0, 30.0, 80.0])
def test_score_tail_matches_fp64_when_ids_hold_nearly_all_mass(dtype, boost):
    # On confident rows 1 - sum p of fp32 scores cancels, and a clamp there drops the gradient.
    V, H, N, K = 4096, 64, 6, 8
    gen = torch.Generator().manual_seed(0)
    h = torch.randn(N, H, generator = gen)
    w = torch.randn(V, H, generator = gen) * 0.3
    w[(h @ w.t()).argmax(-1)] += h * boost / h.norm(dim = -1, keepdim = True) ** 2
    h, w = h.to(dtype), w.to(dtype)
    ids = (h.double() @ w.double().t()).topk(K, -1).indices
    ids[0, -1] = -1
    pt = torch.full((N, K + 1), 0.95 / K, dtype = torch.float64)
    pt[:, -1] = 0.05
    ho = h.double().requires_grad_()
    lp = torch.log_softmax(ho @ w.double().t(), -1)
    tail_o = lp.masked_fill(torch.zeros_like(lp, dtype = torch.bool).scatter(-1, ids.clamp_min(0), ids >= 0), -math.inf
                            ).logsumexp(-1)
    sc_o = torch.where(ids >= 0, lp.gather(-1, ids.clamp_min(0)), torch.zeros((), dtype = torch.float64))
    (-(pt * torch.cat([sc_o, tail_o[:, None]], -1)).sum()).backward()
    hh = h.to(DEV).requires_grad_()
    _, s, tail = fl.fused_linear_logprobs(hh, w.to(DEV), ids[:, 0].to(DEV), score_ids = ids.to(DEV),
                                          return_score_tail = True)
    (-(pt.to(DEV) * torch.cat([s.double(), tail.double()[:, None]], -1)).sum()).backward()
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    assert ((tail.double().cpu() - tail_o.detach()).exp() - 1).abs().max() < tol
    err = (hh.grad.double().cpu() - ho.grad).norm() / ho.grad.norm()
    assert err < (1e-5 if dtype == torch.float32 else 3e-3), err


def test_score_tail_gradient_below_e_minus_69():
    hh = torch.tensor([[1.0]], device = DEV, requires_grad = True)
    ids = torch.tensor([[0]], device = DEV)
    _, _, tail = fl.fused_linear_logprobs(hh, torch.tensor([[70.0], [0.0]], device = DEV), ids[:, 0], score_ids = ids,
                                          return_score_tail = True)
    tail.sum().backward()
    torch.testing.assert_close(tail.cpu(), torch.tensor([-70.0]))
    torch.testing.assert_close(hh.grad.cpu(), torch.tensor([[-70.0]]))


def test_score_tail_needs_score_ids():
    h = torch.randn(2, 4, device = DEV)
    with pytest.raises(ValueError):
        fl.fused_linear_logprobs(h, torch.randn(8, 4, device = DEV), torch.zeros(2, dtype = torch.long, device = DEV),
                                 return_score_tail = True)


def _tail_oracle(h, w, ids, T = 1.0, cap = 0.0, gt = 1.0):
    ho = h.detach().double().cpu().requires_grad_()
    x = ho @ w.detach().double().cpu().t()
    z = (cap * torch.tanh(x / cap) if cap else x) / T
    lp = torch.log_softmax(z, -1)
    tail = lp.scatter(-1, ids.cpu(), -math.inf).logsumexp(-1)
    (tail * gt).sum().backward()
    return tail.detach(), ho.grad


@pytest.mark.parametrize("dtype, T, cap, gt, x", [
    (torch.float32, 0.1, 10.0, -5.0, ((200.0, 200.0), (200.0, 200.0), (1.5, 0.0), (0.0, 0.0))),
    (torch.float16, 0.7, 30.0, -0.05, ((200.0, 200.0), (200.0, 200.0), (-200.0, 0.0), (-200.0, -200.0))),
])
def test_score_tail_saturated_softcap_grad_is_finite(dtype, T, cap, gt, x):
    # Shifted tail: an inf dz times a saturated softcap's d = 0 is NaN; the id overwrite must replace it.
    h = torch.ones(1, 2, dtype = dtype)
    w = torch.tensor(x, dtype = dtype)
    ids = torch.tensor([[0, 1]])
    hh = h.to(DEV).requires_grad_()
    _, _, tail = fl.fused_linear_logprobs(hh, w.to(DEV), ids[:, 0].to(DEV), score_ids = ids.to(DEV), temperature = T,
                                          logit_softcapping = cap, return_score_tail = True)
    (tail * gt).sum().backward()
    tail_o, grad_o = _tail_oracle(h, w, ids, T, cap, gt)
    assert torch.isfinite(hh.grad).all(), hh.grad
    torch.testing.assert_close(hh.grad.double().cpu(), grad_o, rtol = 2e-2, atol = 1e-6)


@pytest.mark.parametrize("default_dtype", [torch.bfloat16])
def test_score_tail_clamped_rows_ignore_default_dtype(default_dtype):
    # The clamp test must not round the fp32 floor through the default dtype.
    hh = torch.tensor([[1.0]], device = DEV, requires_grad = True)
    ids = torch.tensor([[0, 1]], device = DEV)
    old = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        _, _, tail = fl.fused_linear_logprobs(hh, torch.tensor([[1.0], [0.0]], device = DEV), ids[:, 0],
                                              score_ids = ids, return_score_tail = True)
        tail.sum().backward()
    finally:
        torch.set_default_dtype(old)
    torch.testing.assert_close(hh.grad.cpu(), torch.zeros(1, 1))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_score_tail_grad_matches_fp64_with_half_logits(dtype):
    # bf16 rounds the id logit 80.24 to 80; the tail must share the pass's logit rounding.
    h = torch.ones(1, 2, dtype = dtype)
    w = torch.tensor([[80.0, 0.24], [0.0, 0.0], [0.0, -1.0]], dtype = dtype)
    ids = torch.tensor([[0]])
    hh = h.to(DEV).requires_grad_()
    _, _, tail = fl.fused_linear_logprobs(hh, w.to(DEV), ids[:, 0].to(DEV), score_ids = ids.to(DEV),
                                          return_score_tail = True)
    tail.sum().backward()
    _, grad_o = _tail_oracle(h, w, ids)
    torch.testing.assert_close(hh.grad.double().cpu(), grad_o, rtol = 1e-2, atol = 1e-3)


@pytest.mark.parametrize("x0", [19.81579, 19.76974])
def test_score_tail_small_id_mass_at_large_logits(x0):
    # z ~ 1000 with p_ids 1e-4 / 1e-5: logsumexp(others) - logsumexp(all) cancels in fp32.
    h = torch.tensor([[1.0, 0.0]])
    w = torch.tensor([[x0, 0.0], [20.0, 0.0]])
    ids = torch.tensor([[0]])
    hh = h.to(DEV).requires_grad_()
    _, _, tail = fl.fused_linear_logprobs(hh, w.to(DEV), ids[:, 0].to(DEV), score_ids = ids.to(DEV),
                                          temperature = 0.02, return_score_tail = True)
    tail.sum().backward()
    tail_o, grad_o = _tail_oracle(h, w, ids, 0.02)
    torch.testing.assert_close(tail.double().cpu(), tail_o, rtol = 1e-3, atol = 0)
    torch.testing.assert_close(hh.grad.double().cpu(), grad_o, rtol = 2e-2, atol = 0)


def test_score_tail_honours_rows_per_chunk(monkeypatch):
    rows_seen = []
    mm = fl._mm_fp32

    def spy(a, b, out = None):
        rows_seen.append(a.shape[0])
        return mm(a, b, out)

    monkeypatch.setattr(fl, "_mm_fp32", spy)
    g = torch.Generator().manual_seed(3)
    h = torch.randn(40, 8, generator = g).to(DEV)
    w = torch.randn(64, 8, generator = g).to(DEV)
    ids = torch.randint(0, 64, (40, 3), generator = g).to(DEV)
    fl.fused_linear_logprobs(h, w, ids[:, 0], score_ids = ids, return_score_tail = True, rows_per_chunk = 4)
    assert rows_seen and max(rows_seen) <= 4, rows_seen


@pytest.mark.parametrize("empty", [False, True])
def test_score_tail_only_projects_active_rows(empty):
    from unittest.mock import patch

    g = torch.Generator().manual_seed(13)
    h = torch.randn(17, 8, generator = g).to(DEV).requires_grad_()
    w = torch.randn(29, 8, generator = g).to(DEV)
    ids = torch.randint(0, 29, (17, 3), generator = g).to(DEV)
    ids[:, 2] = ids[:, 0]
    target = ids[:, 0].clone()
    target[2] = -100  # Valid score ids still require a tail.
    mask = torch.zeros(17, device = DEV, dtype = torch.bool)
    if not empty:
        mask[[2, 6, 9, 11, 15]] = True
    seen = []
    project, tail_impl = fl._mm_fp32, fl._score_tail

    def spy(x, *args, **kwargs):
        seen.append(len(x))
        return project(x, *args, **kwargs)

    def tracked_tail(*args, **kwargs):
        with patch.object(fl, "_mm_fp32", spy):
            return tail_impl(*args, **kwargs)

    with patch.object(fl, "_score_tail", tracked_tail):
        _, _, tail = fl.fused_linear_logprobs(h, w, target, mask = mask, score_ids = ids,
                                              return_score_tail = True, rows_per_chunk = 2)
    assert sum(seen) == int(mask.sum()) and max(seen, default = 0) <= 2
    tail.sum().backward()
    ref_h = h.detach().double().requires_grad_()
    lp = (ref_h @ w.double().t()).log_softmax(-1)
    excluded = torch.zeros_like(lp, dtype = torch.bool).scatter_(1, ids, True)
    ref = lp.masked_fill(excluded, -math.inf).logsumexp(-1)
    torch.testing.assert_close(tail.double(), torch.where(mask, ref, 0.0), atol = 2e-6, rtol = 1e-5)
    ref[mask].sum().backward()
    torch.testing.assert_close(h.grad.double(), ref_h.grad, atol = 3e-6, rtol = 2e-5)


@pytest.mark.parametrize("layout", ["contiguous", "transpose"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_score_tail_preserves_skipped_rows_near_dense(layout, bad):
    g = torch.Generator().manual_seed(13)
    h = torch.randn(9, 8, generator = g).to(DEV)
    w = torch.randn(29, 8, generator = g).to(DEV)
    ids = torch.randint(0, 29, (9, 3), generator = g).to(DEV)
    ids[:, -1] = ids[:, 0]
    mask = torch.arange(9, device = DEV) != 4

    def run(x):
        if layout == "transpose":
            x = x.t().contiguous().t()
        x = x.requires_grad_()
        tail = fl.fused_linear_logprobs(x, w, ids[:, 0], mask = mask, score_ids = ids,
                                         return_score_tail = True, rows_per_chunk = 3)[2]
        return tail, torch.autograd.grad(tail.sum(), x)[0]

    clean = run(h.clone())
    h[~mask] = bad
    tail, grad = run(h)
    torch.testing.assert_close(tail, clean[0], rtol = 0, atol = 0)
    torch.testing.assert_close(grad, clean[1], rtol = 0, atol = 0)
    assert tail[~mask].signbit().all() and not tail[~mask].count_nonzero()
    assert torch.isfinite(grad).all() and not grad[~mask].count_nonzero()


def _score_tail_reference(hidden, weight, bias, ids, inset, inv_t, scale, cap, compute_dtype, half_logits):
    x = fl._mm_fp32(hidden.to(compute_dtype), weight.to(compute_dtype).t())
    if half_logits:
        x = x.to(compute_dtype).to(fl._stat_dtype(compute_dtype))
    if bias is not None:
        x = x + bias.to(x.dtype)
    z = fl._torch_transform(x, scale, cap)[0] * inv_t
    lse_in = torch.where(inset, z.gather(1, ids), -math.inf).logsumexp(-1)
    z = z.scatter_reduce(1, ids, torch.where(inset, -math.inf, math.inf).to(z.dtype), "amin")
    out = -torch.nn.functional.softplus(lse_in - torch.logsumexp(z, -1))
    return out.clamp_min(math.log(torch.finfo(torch.float32).tiny))


@pytest.mark.parametrize("dtype, half_logits", [(torch.float32, False), (torch.float64, False),
                                                (torch.bfloat16, True), (torch.float16, True)])
@pytest.mark.parametrize("bias, scale, cap, T", [(False, 1.0, 0.0, 1.0), (True, 0.5, 30.0, 0.7),
                                                  (True, 1.0, 0.5, 1.0)])
@pytest.mark.parametrize("rows", [0, 3])
def test_score_tail_in_place_transform_matches_out_of_place(dtype, half_logits, bias, scale, cap, T, rows):
    g = torch.Generator().manual_seed(3)
    h = (torch.randn(9, H, generator = g) * 2).to(dtype)
    w = torch.randn(V, H, generator = g).to(dtype)
    b = torch.randn(V, generator = g).to(dtype) if bias else None
    ids = torch.randint(0, V, (9, 5), generator = g)
    inset = torch.rand(9, 5, generator = g) > 0.3
    got = fl._score_tail(h, w, b, ids, inset, 1.0 / T, scale, cap, dtype, half_logits, rows)
    step = rows or h.shape[0]
    ref = torch.cat([_score_tail_reference(h[a:a + step], w, b, ids[a:a + step], inset[a:a + step], 1.0 / T, scale,
                                           cap, dtype, half_logits) for a in range(0, h.shape[0], step)])
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_score_tail_reduces_in_place_with_full_and_empty_supports(dtype):
    # The tail reuses the masked tile: all-vocab ids give -inf, no ids give 0, exp must not overflow.
    g = torch.Generator().manual_seed(5)
    h = (torch.randn(4, H, generator = g) * 40).to(dtype)
    w = torch.randn(V, H, generator = g).to(dtype)
    ids = torch.randint(0, V, (4, V), generator = g)
    ids[0] = torch.arange(V)
    inset = torch.ones(4, V, dtype = torch.bool)
    inset[1] = False
    inset[2, V // 2:] = False
    inset[3, 1:] = False
    got = fl._score_tail(h, w, None, ids, inset, 1.0, 1.0, 0.0, dtype, False, 0)
    ref = _score_tail_reference(h, w, None, ids, inset, 1.0, 1.0, 0.0, dtype, False)
    assert torch.equal(got, ref)
    assert got[0] == math.log(torch.finfo(torch.float32).tiny)
    assert got[1] == 0
