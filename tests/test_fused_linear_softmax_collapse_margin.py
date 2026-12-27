# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""One row per call makes the head gradient's target row exactly (1 - p_t) h."""

import pytest
import torch

from unsloth_zoo.fused_losses.fused_linear import fused_linear_cross_entropy, fused_linear_logprobs

H = 64
MARGINS = (5.0, 10.0, 17.0, 20.0, 30.0, 50.0, 80.0)


def _devices():
    out = [("cpu", torch.float32)]
    if torch.cuda.is_available():
        out += [("cuda", torch.float32), ("cuda", torch.bfloat16)]
    return out


def _peaked(V, margin, device, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(V, H, generator = g, dtype = torch.float64) / H**0.5
    h = torch.randn(1, H, generator = g, dtype = torch.float64)
    h /= h.norm()
    t = torch.randint(0, V, (1,), generator = g)
    zo = (h @ w.t())[0]
    zo[t] = -float("inf")
    w[t] = (margin + float(torch.logsumexp(zo, 0))) * h[0]
    return h.to(device, dtype), w.to(device, dtype), t.to(device)


def _oracle(h, w, t):
    z = (h.double() @ w.double().t())
    zo = z.scatter(1, t[:, None], -float("inf"))
    lp = -torch.nn.functional.softplus(torch.logsumexp(zo, 1) - z.gather(1, t[:, None])[:, 0])
    return lp, -torch.expm1(lp)[:, None] * h.double()


def _rel(x, y):
    return float((x.double() - y).abs().max() / y.abs().max().clamp_min(1e-300))


def _sweep(V, device, dtype, entry):
    rows = []
    for i, margin in enumerate(MARGINS):
        h, w, t = _peaked(V, margin, device, dtype, seed = i)
        ww = w.clone().requires_grad_(True)
        if entry == "ce":
            val = -fused_linear_cross_entropy(h, ww, None, t, divisor = 1.0)
        else:
            val = fused_linear_logprobs(h, ww, t).sum()
        (gw,) = torch.autograd.grad(val, (ww,))
        lp, gt = _oracle(h, w, t)
        rows.append((margin, float(lp), _rel(val.detach().reshape(1), lp), _rel(gw[t], gt)))
    return rows


@pytest.mark.parametrize("entry", ["ce", "logprobs"])
@pytest.mark.parametrize("V", [32000, 152064])
@pytest.mark.parametrize("device,dtype", _devices())
def test_margin_sweep_matches_fp64_oracle(V, device, dtype, entry):
    tol = 1e-3 if dtype == torch.float32 else 2e-2
    rows = _sweep(V, device, dtype, entry)
    for margin, lp, lp_rel, g_rel in rows:
        print(f"{device} {dtype} V={V} {entry} margin={margin:4.0f} logp={lp:.3e} lp_rel={lp_rel:.2e} g_rel={g_rel:.2e}")
    for margin, lp, lp_rel, g_rel in rows:
        assert lp_rel < tol and g_rel < tol, (margin, lp, lp_rel, g_rel)
