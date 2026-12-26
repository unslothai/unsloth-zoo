# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.tiled_mlp import patch_mlp


class _InplaceDXLinear(torch.autograd.Function):
    """Mimics fast_lora.LoRA_MLP's in-place dX."""

    @staticmethod
    def forward(ctx, X, W):
        ctx.save_for_backward(X, W)
        return X @ W.t()

    @staticmethod
    def backward(ctx, dY):
        X, W = ctx.saved_tensors
        dW = dY.reshape(-1, dY.shape[-1]).t() @ X.reshape(-1, X.shape[-1])
        dX = torch.matmul(dY, W, out = X)
        return dX, dW
pass


class _InplaceMLP(torch.nn.Module):

    def __init__(self, hidden):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(hidden, hidden) / hidden**0.5)

    def forward(self, x):
        return _InplaceDXLinear.apply(x, self.weight)
pass


def _run(tiled, bsz, qlen, hidden):
    torch.manual_seed(0)
    mlp = _InplaceMLP(hidden)
    if tiled:
        patch_mlp(mlp, target_arctic = True)
    leaf = torch.randn(bsz, qlen, hidden, requires_grad = True)
    x = leaf * 1.5
    assert x._base is None and x.grad_fn is not None
    out = mlp(x)
    (out.float() * torch.linspace(-1, 1, hidden)).sum().backward()
    return out.detach(), leaf.grad, mlp.weight.grad
pass


@pytest.mark.parametrize(("bsz", "qlen"), [(1, 32), (2, 24)])
def test_tiled_backward_with_inplace_dx_matches_untiled(bsz, qlen):
    hidden = 8  # chunk size = hd: several shards
    ref_out, ref_dx, ref_dw = _run(False, bsz, qlen, hidden)
    out, dx, dw = _run(True, bsz, qlen, hidden)
    torch.testing.assert_close(out, ref_out)
    torch.testing.assert_close(dx, ref_dx)
    torch.testing.assert_close(dw, ref_dw)
pass
