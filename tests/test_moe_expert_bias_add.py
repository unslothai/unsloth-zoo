# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""_add_expert_bias matches the out-of-place add bitwise, sums in place, never writes inputs."""

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils as mu


def _old(output, bias, ids):
    return output + mu._gather_expert_bias(bias, ids).to(output.device).to(output.dtype)


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("trainable", [False, True])
@pytest.mark.parametrize("rows", [0, 3, 37])
def test_add_expert_bias_matches_out_of_place_add(out_dtype, bias_dtype, trainable, rows, monkeypatch):
    torch.manual_seed(0)
    E, D = 8, 24
    ids = torch.randint(0, E, (rows,))
    out0 = torch.randn(rows, D, dtype = torch.float32).to(out_dtype)
    bias0 = torch.randn(E, D, dtype = torch.float32).to(bias_dtype)
    gy = torch.randn(rows, D, dtype = torch.float32).to(out_dtype)

    def arm(fn):
        out = out0.clone().requires_grad_()
        bias = bias0.clone().requires_grad_(trainable)
        y = fn(out, bias, ids)
        y.backward(gy)
        assert torch.equal(out.detach(), out0) and torch.equal(bias.detach(), bias0)
        return y.detach(), out.grad, bias.grad

    gathered = []
    real = mu._gather_expert_bias
    monkeypatch.setattr(mu, "_gather_expert_bias", lambda b, i: gathered.append(real(b, i)) or gathered[-1])
    new = arm(mu._add_expert_bias)
    monkeypatch.setattr(mu, "_gather_expert_bias", real)
    ref = arm(_old)
    for a, b in zip(new, ref):
        if b is None:
            assert a is None
        else:
            assert a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_add_expert_bias_sums_into_gathered_rows(monkeypatch):
    E, D, rows = 4, 16, 10
    ids = torch.randint(0, E, (rows,))
    out = torch.randn(rows, D, dtype = torch.bfloat16, requires_grad = True)
    bias = torch.randn(E, D, dtype = torch.bfloat16)
    gathered = []
    real = mu._gather_expert_bias
    monkeypatch.setattr(mu, "_gather_expert_bias", lambda b, i: gathered.append(real(b, i)) or gathered[-1])
    y = mu._add_expert_bias(out, bias, ids)
    assert len(gathered) == 1 and y.data_ptr() == gathered[0].data_ptr()
    assert torch.equal(y, out.detach() + bias[ids])


def test_add_expert_bias_broadcast_shape_falls_back():
    out = torch.randn(5, 6)
    bias = torch.randn(3, 1)
    ids = torch.tensor([0, 1, 2, 1, 0])
    torch.testing.assert_close(mu._add_expert_bias(out, bias, ids), out + bias[ids], rtol = 0, atol = 0)
