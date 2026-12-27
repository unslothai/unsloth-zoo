# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level = True)

from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss


def _loss_and_grad(fn, h0, W, labels):
    h = h0.clone().requires_grad_(True)
    loss = fn(h * 1.0, W, labels)  # an intermediate, as the final norm's output is
    loss.backward()
    return loss.detach(), h.grad


def _fused(x, W, labels):
    return unsloth_fused_ce_loss(None, x, W, None, labels)


def test_compiled_fused_ce_gradient_matches_eager():
    g = torch.Generator(device = "cuda").manual_seed(0)
    h0 = torch.randn(2, 64, 32, device = "cuda", generator = g)
    W = torch.randn(128, 32, device = "cuda", generator = g)
    labels = torch.randint(0, 128, (2, 64), device = "cuda", generator = g)
    loss_e, grad_e = _loss_and_grad(_fused, h0, W, labels)
    torch._dynamo.reset()
    loss_c, grad_c = _loss_and_grad(torch.compile(_fused), h0, W, labels)
    assert grad_e.norm() > 0
    torch.testing.assert_close(loss_c, loss_e)
    torch.testing.assert_close(grad_c, grad_e)
