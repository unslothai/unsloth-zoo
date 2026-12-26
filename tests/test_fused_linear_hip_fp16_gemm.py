# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest
import torch

import unsloth_zoo.fused_losses.fused_linear as fl


@pytest.fixture(params = [False, True], ids = ["eager", "capture"])
def capturing(request, monkeypatch):
    monkeypatch.setattr(fl, "_capturing", lambda x: request.param)
    return request.param


def _dz_like(R, V, peak, seed):
    # Row L1 <= 2 * peak.
    g = torch.Generator().manual_seed(seed)
    p = torch.softmax(torch.randn(R, V, generator = g) * 3, -1)
    t = torch.randint(0, V, (R,), generator = g)
    return (peak * (p - torch.nn.functional.one_hot(t, V))).half()


@pytest.mark.parametrize("w_max", [0.05, 1.0, 4.0, 40.0])
def test_bounded_half_mm_never_overflows_and_matches_fp64(w_max, capturing):
    a = _dz_like(64, 4001, 16384.0, 0)
    g = torch.Generator().manual_seed(1)
    b = (torch.randn(4001, 96, generator = g) * (w_max / 4)).clamp(-w_max, w_max).half()
    b[7, 3] = w_max
    ref = a.double() @ b.double()
    got = fl._half_mm_bounded(a, b)
    assert got.dtype == torch.float32 and torch.isfinite(got).all()
    err = ((got.double() - ref).abs().amax(-1) / ref.abs().amax(-1).clamp_min(1e-30)).max().item()
    assert err < 2e-3, err


def test_bounded_half_mm_rescues_an_overflowing_plain_half_gemm(capturing):
    a = _dz_like(32, 2048, 16384.0, 2)
    b = torch.full((2048, 16), 8.0).half()
    b[::2] = -8.0
    b[a[0].float().argmin().item()] = 8.0
    plain = (a @ b).float()
    got = fl._half_mm_bounded(a, b)
    ref = a.double() @ b.double()
    assert torch.isfinite(got).all()
    assert torch.allclose(got.double(), ref, rtol = 2e-3, atol = 1e-2 * ref.abs().max().item() * 2 ** -10)
    if ref.abs().max() > 65504:
        assert not torch.isfinite(plain).all()


def test_rows_under_the_bound_are_the_plain_half_gemm():
    g = torch.Generator().manual_seed(3)
    a = (torch.randn(16, 512, generator = g) * 0.01).half()
    b = (torch.randn(512, 32, generator = g) * 0.1).half()
    assert torch.equal(fl._half_mm_bounded(a, b), (a @ b).float())


def test_scale_below_fp16_subnormal_keeps_the_row(capturing):
    # One fp16 scale factor below 2^-24 rounds to 0 and drops the row.
    a = torch.full((1, 4096), 65504.0, dtype = torch.float16)
    b = torch.full((4096, 1), 4096.0, dtype = torch.float16)
    out = fl._half_mm_bounded(a, b)
    ref = a.double() @ b.double()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.double(), ref, rtol = 2e-3, atol = 0)


def test_logits_past_half_range_stay_finite(capturing):
    h = torch.zeros(2, 64, dtype = torch.float16)
    h[:, :16] = 100.0
    w = torch.full((8, 64), 100.0, dtype = torch.float16)
    w[1::2] = -100.0
    out = fl._half_mm_bounded(h, w.t())
    assert not torch.isfinite((h @ w.t()).float()).all()
    ref = h.double() @ w.double().t()
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.double(), ref, rtol = 2e-3, atol = 0)


def test_eager_keeps_small_entries_of_a_scaled_row(capturing):
    # Scaling would flush 1e-4, so eager uses fp32 GEMM; capture can't sync.
    a = torch.tensor([[-16384.0, 16384.0, 1e-4, 0, 0, 0, 0, 0]], dtype = torch.float16)
    b = torch.zeros(8, 1, dtype = torch.float16)
    b[2] = 65504.0
    out = fl._half_mm_bounded(a, b)
    ref = a.double() @ b.double()
    assert torch.isfinite(out).all()
    if not capturing:
        torch.testing.assert_close(out.double(), ref, rtol = 1e-6, atol = 0)


def test_capturing_queries_the_operand_device(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    state = {"device": 0}

    @contextlib.contextmanager
    def device(index):
        previous, state["device"] = state["device"], index
        try:
            yield
        finally:
            state["device"] = previous

    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["device"])
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state["device"] == 1)
    assert fl._capturing(SimpleNamespace(is_cuda = True, device = torch.device("cuda", 1)))
    assert not fl._capturing(SimpleNamespace(is_cuda = True, device = torch.device("cuda", 0)))
    assert not fl._capturing(torch.ones(1))
    assert state["device"] == 0
