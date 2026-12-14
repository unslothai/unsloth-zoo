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

"""GSPO (sequence level) with beta > 0 and the bias-corrected KL: a per-token log ratio past float32 exp range must
not turn the loss or its gradient into nan when the sequence-mean ratio is finite."""
import pytest
import torch

import unsloth_zoo.rl_replacements as rr


def _loss_and_grad(new, old, ref, beta = 0.04, loss_type = "grpo"):
    new = new.clone().requires_grad_(True)
    mask = torch.ones_like(new)
    adv = torch.ones(new.shape[0])
    loss = rr.grpo_compute_loss(
        ref, new, old, None, torch.zeros_like(mask, dtype = torch.long), mask, beta, adv,
        loss_type = loss_type, importance_sampling_level = "sequence", use_bias_correction_kl = True,
        max_completion_length = new.shape[1], num_items_in_batch = mask.sum(), steps_per_generation = 1,
        current_gradient_accumulation_steps = 1, num_processes = 1, epsilon_low = 0.2, epsilon_high = 0.2,
    )[0]
    loss.backward()
    return loss.detach(), new.grad


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo"])
@pytest.mark.parametrize("ref_shift", [0.0, -1.0])
def test_token_past_exp_range_stays_finite(loss_type, ref_shift):
    # Token 0: log ratio +90 (exp overflows float32); token 1: -90. The sequence mean is 0, so GSPO's ratio is 1.
    new = torch.tensor([[-1.0, -91.0]])
    old = torch.tensor([[-91.0, -1.0]])
    ref = new.clone()
    ref[0, 0] += ref_shift
    loss, grad = _loss_and_grad(new, old, ref, loss_type = loss_type)
    assert torch.isfinite(loss), loss
    assert torch.isfinite(grad).all(), grad


def test_ratio_inside_the_clamp_is_unchanged():
    # Below 20 nats the clamp is the identity: the KL term equals the unclamped bias-corrected k3 term.
    new = torch.tensor([[-1.0, -2.0, -3.0]])
    old = torch.tensor([[-1.5, -1.0, -3.2]])
    ref = torch.tensor([[-1.2, -2.5, -2.9]])
    beta = 0.5
    with_kl, _ = _loss_and_grad(new, old, ref, beta = beta)
    without_kl, _ = _loss_and_grad(new, old, ref, beta = 0.0)
    d = (ref - new).double()
    kl = (torch.expm1(d) - d) * torch.exp((new - old).double())
    expected = beta * kl.clamp(-10.0, 10.0).mean()
    torch.testing.assert_close((with_kl - without_kl).double(), expected, rtol = 1e-5, atol = 1e-6)
