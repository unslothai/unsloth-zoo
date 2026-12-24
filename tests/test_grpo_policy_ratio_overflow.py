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

"""A finite clipped policy loss must not send 0 * inf into the backward pass."""
import pytest
import torch

from unsloth_zoo import rl_replacements as rr
from unsloth_zoo.fused_losses import fused_grpo as fg


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "sapo"])
@pytest.mark.parametrize("level", ["token", "sequence"])
def test_clipped_ratio_has_finite_gradient(loss_type, level):
    # An already clipped row, a zero-advantage row, and a live row. No rollout
    # correction, padding or rejected tokens to mask out the overflow.
    def run(dtype):
        new = torch.full((3, 2), -1.0, dtype = dtype, requires_grad = True)
        old = torch.tensor([[-101.0, -101.0], [-101.0, -101.0], [-1.0, -1.0]], dtype = dtype)
        adv = torch.tensor([1.0, 0.0, -1.0], dtype = dtype)
        loss = rr.grpo_compute_loss(
            None, new, old, None, torch.zeros_like(new, dtype = torch.long),
            torch.ones_like(new), 0.0, adv, loss_type = loss_type,
            importance_sampling_level = level, num_items_in_batch = 6,
        )[0]
        return loss.detach().float(), torch.autograd.grad(loss, new)[0].float()

    torch.testing.assert_close(run(torch.float32), run(torch.float64))


@pytest.mark.parametrize("forward_grad", [True, False])
@pytest.mark.parametrize("bias_kl", [False, True])
def test_fused_overflow_matches_clipped_policy(monkeypatch, forward_grad, bias_kl):
    monkeypatch.setattr(fg, "GRPO_FWD_GRAD", forward_grad)
    # Identical logps and reference: the bias-corrected KL is exactly zero,
    # including on the token where the old policy put almost no mass.
    h = torch.eye(16)[:2].reshape(1, 2, 16).requires_grad_()
    w = torch.zeros(16, 16, requires_grad = True)
    ids = torch.zeros(1, 2, dtype = torch.long)
    kwargs = dict(mask = torch.ones_like(ids), advantages = torch.ones(1))
    with torch.no_grad():
        _, ref, _ = fg.fused_linear_grpo_loss(h, w, ids, old_logps = None, **kwargs)

    def run(gap):
        old = ref.clone()
        old[0, 0] -= gap
        loss = fg.fused_linear_grpo_loss(
            h, w, ids, old_logps = old, ref_logps = ref, beta = 0.04 if bias_kl else 0.0,
            use_bias_correction_kl = bias_kl, **kwargs,
        )[0]
        return loss.detach(), *torch.autograd.grad(loss, (h, w))

    expected = run(2.0)  # Both ratios are beyond the clip; only token 1 contributes.
    assert expected[2][:, 1].count_nonzero() > 0
    torch.testing.assert_close(run(100.0), expected)


def test_large_but_representable_ratio_is_not_clipped_for_negative_advantage():
    # A blanket +/-20 log-ratio cap changes the unclipped side of the objective.
    new = torch.tensor([[-1.0]], requires_grad = True)
    old = torch.tensor([[-89.5]])
    loss = rr.grpo_compute_loss(
        None, new, old, None, torch.zeros_like(new, dtype = torch.long),
        torch.ones_like(new), 0.0, torch.tensor([-1.0]),
    )[0]
    expected = torch.exp(new.detach() - old)
    assert torch.equal(loss, expected.squeeze())
    assert torch.equal(torch.autograd.grad(loss, new)[0], expected)


@pytest.mark.parametrize("forward_grad", [True, False])
def test_fused_ratio_boundary_matches_autograd(monkeypatch, forward_grad):
    # A negative advantage takes the *unclipped* branch. Compare the explicit
    # derivative to autograd on either side of the fp32 exponential limit.
    monkeypatch.setattr(fg, "GRPO_FWD_GRAD", forward_grad)
    h = torch.eye(16)[:2].reshape(1, 2, 16).requires_grad_()
    w = torch.zeros(16, 16, requires_grad = True)
    ids = torch.zeros(1, 2, dtype = torch.long)
    mask = torch.ones_like(ids)
    adv = torch.tensor([-0.125])
    lp = torch.log_softmax(h @ w.T, dim = -1)[:, :, 0]
    old = lp.detach() - torch.tensor([[88.5, 89.0]])
    expected = rr.grpo_compute_loss(None, lp, old, None, ids, mask, 0.0, adv)[0]
    actual = fg.fused_linear_grpo_loss(h, w, ids, mask = mask, advantages = adv, old_logps = old)[0]
    grad, = torch.autograd.grad(actual, w)
    assert torch.isfinite(actual) and grad[:, 0].count_nonzero() > 0 and grad[:, 1].count_nonzero() == 0
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, w)[0])


def test_sequence_ratio_reduces_before_bounding_exp():
    # Opposite token gaps cancel. Bounding before averaging would clip a live row.
    new = torch.tensor([[-1.0, -101.0]], requires_grad = True)
    old = torch.tensor([[-101.0, -1.0]])
    loss = rr.grpo_compute_loss(
        None, new, old, None, torch.zeros_like(new, dtype = torch.long),
        torch.ones_like(new), 0.0, torch.ones(1), importance_sampling_level = "sequence",
    )[0]
    assert loss.item() == -1.0
    torch.testing.assert_close(torch.autograd.grad(loss, new)[0], torch.full_like(new, -0.5))
