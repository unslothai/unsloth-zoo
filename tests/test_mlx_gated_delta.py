# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True, scope="module")
def _install_shim():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


def test_gated_delta_ops_efficient_forward():
    from unsloth_zoo.gated_delta_vjp import gated_delta_ops_efficient

    torch.manual_seed(0)
    B, T, Hk, Dk, Hv, Dv = 1, 4, 2, 8, 2, 8
    q = torch.randn(B, T, Hk, Dk, dtype=torch.float32)
    k = torch.randn(B, T, Hk, Dk, dtype=torch.float32)
    v = torch.randn(B, T, Hv, Dv, dtype=torch.float32)
    g = torch.randn(B, T, Hv, dtype=torch.float32).sigmoid()  # (0, 1) decay
    beta = torch.randn(B, T, Hv, dtype=torch.float32).sigmoid()

    y, state = gated_delta_ops_efficient(q, k, v, g, beta)
    assert y.shape == (B, T, Hv, Dv), f"unexpected y shape {y.shape}"
    assert state.shape == (B, Hv, Dv, Dk), f"unexpected state shape {state.shape}"
    assert torch.isfinite(y).all(), "non-finite y"
    assert torch.isfinite(state).all(), "non-finite state"


def test_gated_delta_ops_efficient_backward():
    from unsloth_zoo.gated_delta_vjp import gated_delta_ops_efficient

    torch.manual_seed(0)
    B, T, Hk, Dk, Hv, Dv = 1, 4, 2, 8, 2, 8
    q = torch.randn(B, T, Hk, Dk, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, T, Hk, Dk, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, T, Hv, Dv, dtype=torch.float32, requires_grad=True)
    g = torch.randn(B, T, Hv, dtype=torch.float32).sigmoid().requires_grad_(True)
    beta = torch.randn(B, T, Hv, dtype=torch.float32).sigmoid().requires_grad_(True)

    y, _ = gated_delta_ops_efficient(q, k, v, g, beta)
    y.sum().backward()

    for name, t in [("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)]:
        assert t.grad is not None, f"no grad on {name}"
        assert torch.isfinite(t.grad).all(), f"non-finite grad on {name}"


def test_gated_delta_ops_efficient_with_mask():
    from unsloth_zoo.gated_delta_vjp import gated_delta_ops_efficient

    torch.manual_seed(0)
    B, T, Hk, Dk, Hv, Dv = 1, 4, 2, 8, 2, 8
    q = torch.randn(B, T, Hk, Dk)
    k = torch.randn(B, T, Hk, Dk)
    v = torch.randn(B, T, Hv, Dv)
    g = torch.randn(B, T, Hv).sigmoid()
    beta = torch.randn(B, T, Hv).sigmoid()
    mask = torch.tensor([[True, True, False, True]])  # (B, T) bool

    y, state = gated_delta_ops_efficient(q, k, v, g, beta, mask=mask)
    assert y.shape == (B, T, Hv, Dv)
    assert torch.isfinite(y).all()
    assert torch.isfinite(state).all()
