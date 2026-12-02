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

"""VESPO token_mask drops a rejected token, not its row; REINFORCE bypass sums log ratios before the bound."""
import math

import pytest
import torch

import unsloth_zoo.rl_replacements as rr


def _gamma(mask_is_ratio):
    """fp64 copy of TRL GRPOTrainer.get_gamma_weights: TRL >= 1.18 masks log IS ratios, TRL 1.0-1.17 sums them all."""
    @torch.no_grad()
    def gamma(advantages, log_ratio_per_token, mask, importance_sampling_ratio,
              k_pos = 2.0, lambda_pos = 3.0, k_neg = 3.0, lambda_neg = 2.0):
        lower = math.log(1e-8)
        s = torch.sum(torch.clamp(log_ratio_per_token, -20.0, 20.0) * mask, dim = -1, keepdim = True)
        if importance_sampling_ratio is not None:
            log_is = torch.clamp(torch.log(importance_sampling_ratio), lower, 20.0)
            s = s + torch.sum(log_is * mask if mask_is_ratio else log_is, dim = -1, keepdim = True)
        log_w = torch.clamp(s, lower, 20.0)
        pos = advantages >= 0
        k = torch.where(pos, k_pos, k_neg)
        lam = torch.where(pos, lambda_pos, lambda_neg).clamp(min = 1e-4)
        return torch.exp(lam + k * log_w - lam * torch.exp(log_w)).nan_to_num(nan = 0.0, posinf = 0.0, neginf = 0.0)
    return gamma


def _grad(fn, new):
    new = new.detach().clone().requires_grad_(True)
    loss = fn(new)
    loss.backward()
    return loss.detach(), new.grad


def test_imports_this_tree():
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(rr.__file__).startswith(root), (rr.__file__, root)


@pytest.mark.parametrize("trl_masks_is_ratio", [True, False])
@pytest.mark.parametrize("beta", [0.0, 0.04])
def test_vespo_token_mask_rejected_token_keeps_neighbor(trl_masks_is_ratio, beta):
    # IS ratios [1, 4], token_mask cap 3: token 2 is dropped. Token 1 alone has log w = 0, phi = 1, so its
    # gradient is -A / N = -0.5 (TRL >= 1.18 vespo_mask), not the whole row crushed by log(1e-8).
    new = torch.tensor([[-1.0, -1.0]], dtype = torch.float64)
    old = new.clone()
    sampling = old - torch.tensor([[0.0, math.log(4.0)]], dtype = torch.float64)
    mask = torch.ones(1, 2, dtype = torch.long)
    adv = torch.ones(1, dtype = torch.float64)
    ref = new.clone()

    def zoo(n):
        return rr.grpo_compute_loss(
            ref, n, old, sampling, torch.zeros_like(mask), mask, beta, adv,
            loss_type = "vespo", max_completion_length = 2, num_items_in_batch = mask.sum(),
            current_gradient_accumulation_steps = 1, steps_per_generation = 1, num_processes = 1,
            importance_sampling_level = "token", use_vllm = True, vllm_importance_sampling_correction = True,
            vllm_importance_sampling_mode = "token_mask", vllm_importance_sampling_clip_min = None,
            vllm_importance_sampling_clip_max = 3.0, get_gamma_weights = _gamma(trl_masks_is_ratio),
        )[0]

    loss, g = _grad(zoo, new)
    # fp64 oracle: loss = -(phi=1) * A * new[0] / 2 + beta * k3(ref - new) (= 0 at ref == new).
    torch.testing.assert_close(loss, torch.tensor(0.5, dtype = torch.float64), rtol = 1e-12, atol = 1e-12)
    torch.testing.assert_close(g, torch.tensor([[-0.5, 0.0]], dtype = torch.float64), rtol = 1e-12, atol = 1e-12)


def test_vespo_without_rejection_unchanged():
    # All ratios inside the cap: the narrower mask is the full mask, so phi and the loss are TRL's plain ones.
    g64 = torch.Generator().manual_seed(0)
    new = -torch.rand(3, 5, generator = g64, dtype = torch.float64) * 2
    old = new + torch.randn(3, 5, generator = g64, dtype = torch.float64) * 0.05
    sampling = old + torch.randn(3, 5, generator = g64, dtype = torch.float64) * 0.05
    mask = torch.ones(3, 5, dtype = torch.long)
    mask[2, 3:] = 0
    adv = torch.tensor([1.0, -0.5, 0.3], dtype = torch.float64)
    gamma = _gamma(True)

    def zoo(n):
        return rr.grpo_compute_loss(
            None, n, old, sampling, torch.zeros_like(mask), mask, 0.0, adv,
            loss_type = "vespo", max_completion_length = 5, num_items_in_batch = mask.sum(),
            current_gradient_accumulation_steps = 1, steps_per_generation = 1, num_processes = 1,
            importance_sampling_level = "token", use_vllm = True, vllm_importance_sampling_correction = True,
            vllm_importance_sampling_mode = "token_mask", vllm_importance_sampling_clip_min = None,
            vllm_importance_sampling_clip_max = 3.0, get_gamma_weights = gamma,
        )[0]

    def oracle(n):
        m = mask.double()
        is_ratio = torch.exp((old - sampling) * m)
        phi = gamma(adv.unsqueeze(1), n - old, m, is_ratio)
        return ((-phi * adv.unsqueeze(1) * n) * m).sum() / m.sum()

    lz, gz = _grad(zoo, new)
    lo, go = _grad(oracle, new)
    torch.testing.assert_close(lz, lo, rtol = 1e-12, atol = 1e-12)
    torch.testing.assert_close(gz * mask, go * mask, rtol = 1e-12, atol = 1e-12)


def _reinforce_bypass(new, rollout, mode, clip_max):
    mask = torch.ones_like(new, dtype = torch.long)
    old, sampling = rr.grpo_rollout_logps_as_old(rollout)
    old = old.to(new.dtype)
    adv = torch.ones(new.shape[0], dtype = new.dtype)
    return rr.grpo_compute_loss(
        None, new, old, sampling, torch.zeros_like(mask), mask, 0.0, adv,
        loss_type = "reinforce", max_completion_length = new.shape[1], num_items_in_batch = mask.sum(),
        current_gradient_accumulation_steps = 1, steps_per_generation = 1, num_processes = 1,
        importance_sampling_level = "token", use_vllm = True, vllm_importance_sampling_correction = True,
        vllm_importance_sampling_mode = mode, vllm_importance_sampling_clip_min = None,
        vllm_importance_sampling_clip_max = clip_max, rollout_logps_as_old = True,
    )[0]


def _verl_weight(log_ratio, mode, clip_max):
    """fp64 verl rollout_corr_helper: aggregate the masked log ratio, bound it to +-20, exp, then TIS / IcePop."""
    if mode.startswith("sequence"):
        lw = log_ratio.sum(-1, keepdim = True)
    elif mode.startswith("geometric"):
        lw = log_ratio.mean(-1, keepdim = True)
    else:
        lw = log_ratio
    w = torch.exp(lw.clamp(-20.0, 20.0))
    if mode.endswith("truncate"):
        return w.clamp(max = clip_max)
    return torch.where(w <= clip_max, w, 0.0)


@pytest.mark.parametrize("mode", ["sequence_mask", "sequence_truncate", "geometric_mask", "geometric_truncate",
                                  "token_mask", "token_truncate"])
def test_reinforce_bypass_bounds_after_aggregation(mode):
    # Log ratios +25 and -21 (each past the +-20 bound): sequence sum 4 -> w = e^4 = 54.6 > 3, so the row is
    # rejected (mask) or capped at 3 (truncate). Clamping each token first gives sum 0 -> w = 1.
    rollout = torch.tensor([[-26.0, -1.0]], dtype = torch.float64)
    new = torch.tensor([[-1.0, -22.0]], dtype = torch.float64)
    loss, g = _grad(lambda n: _reinforce_bypass(n, rollout, mode, 3.0), new)
    w = _verl_weight(new - rollout, mode, 3.0).expand_as(new)
    # REINFORCE: loss = -sum(w * A * log pi) / rows, gradient -w * A.
    torch.testing.assert_close(g, -w, rtol = 1e-12, atol = 1e-12)
    torch.testing.assert_close(loss, -(w * new).sum(), rtol = 1e-12, atol = 1e-12)
