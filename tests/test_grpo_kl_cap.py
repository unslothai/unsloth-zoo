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

"""grpo_compute_loss's reference KL under kl_cap (UNSLOTH_GRPO_KL_CAP) against a float64 k3 oracle:
clamp (default) caps k3 at 10 and passes no gradient past x = ref - new = 2.6109 or below x = -11; linear keeps
the value and gradient of k3 below 2.6109 (including x < -11, where k3 = e^x - 1 - x is already linear with a
gradient of at most 1) and its tangent line above it; none is plain k3 with x clamped to [-20, 20]."""

import math

import pytest
import torch

import unsloth_zoo.rl_replacements as rr

C = 2.6108686381498756  # expm1(C) - C = 10
XS = (-25.0, -15.0, -11.5, -8.0, -1.0, -1e-3, 0.0, 0.5, 2.0, 2.6, 2.62, 3.0, 4.0, 6.0, 9.0, 19.0, 25.0)


def _zoo_kl_grad(x, kl_cap, use_bias_correction_kl = False, old_shift = None):
    """Per-token KL values and d loss / d new for one row ref - new = x, beta = 1, zero advantages.
    old_shift: old = new - old_shift, so coef_1 = e^old_shift."""
    ref = torch.zeros(1, len(x), dtype = torch.float64)
    new = (ref - torch.tensor([x], dtype = torch.float64)).requires_grad_(True)
    old = None if old_shift is None else new.detach() - old_shift
    mask = torch.ones(1, len(x), dtype = torch.int64)
    kw = dict(
        loss_type = "bnpo", epsilon_low = 0.2, epsilon_high = 0.2, max_completion_length = len(x),
        num_items_in_batch = mask.sum(), current_gradient_accumulation_steps = 1, steps_per_generation = 1,
        num_processes = 1, importance_sampling_level = "token", use_bias_correction_kl = use_bias_correction_kl,
    )
    if kl_cap is not None:
        kw["kl_cap"] = kl_cap
    out = rr.grpo_compute_loss(ref, new, old, None, torch.zeros_like(mask), mask, 1.0,
                               torch.zeros(1, dtype = torch.float64), **kw)
    loss = out[0]
    (grad,) = torch.autograd.grad(loss, new)
    return loss.item() * len(x), grad[0] * len(x)  # bnpo divides by the token count


def _oracle(x, kl_cap):
    xc = max(min(x, 20.0), -20.0)
    k3, dk3 = math.expm1(xc) - xc, math.expm1(xc) if abs(x) <= 20.0 else 0.0
    if kl_cap == "clamp" and k3 > 10.0:
        return 10.0, 0.0
    if kl_cap == "linear" and xc > C:
        return math.expm1(C) - C + math.expm1(C) * (xc - C), (math.expm1(C) if x <= 20.0 else 0.0)
    return k3, dk3


@pytest.mark.parametrize("kl_cap", ["clamp", "linear", "none", None])
def test_kl_value_and_gradient_match_oracle(kl_cap):
    value, grad = _zoo_kl_grad(XS, kl_cap)
    want = [_oracle(x, kl_cap or "clamp") for x in XS]
    assert value == pytest.approx(sum(v for v, _ in want), rel = 1e-12)
    # d k3(ref - new) / d new = -k3'(x)
    assert grad.tolist() == pytest.approx([-g for _, g in want], rel = 1e-12, abs = 1e-12)


def _same(a, b):
    return a[0] == pytest.approx(b[0], rel = 1e-14) and torch.allclose(a[1], b[1], rtol = 1e-14, atol = 1e-15)


def test_default_is_clamp():
    assert _same(_zoo_kl_grad(XS, None), _zoo_kl_grad(XS, "clamp"))


def test_all_caps_agree_below_threshold():
    xs = [x for x in XS if -11.0 <= x <= 2.6]  # clamp's k3 <= 10 band
    ref = _zoo_kl_grad(xs, "clamp")
    for kl_cap in ("linear", "none"):
        value, grad = _zoo_kl_grad(xs, kl_cap)
        assert value == pytest.approx(ref[0], rel = 1e-14)
        assert torch.allclose(grad, ref[1], rtol = 1e-14, atol = 1e-15)


@pytest.mark.parametrize("x", [3.0, 4.0, 6.0, 9.0])
def test_suppressed_token_keeps_restoring_gradient(x):
    # ref / pi = e^x: the clamp passes no gradient, linear a constant -(e^C - 1), none the exact -(e^x - 1).
    assert _zoo_kl_grad([x], "clamp")[1].item() == 0.0
    assert _zoo_kl_grad([x], "linear")[1].item() == pytest.approx(-math.expm1(C), rel = 1e-12)
    assert _zoo_kl_grad([x], "none")[1].item() == pytest.approx(-math.expm1(x), rel = 1e-12)


def test_linear_is_continuous_at_threshold():
    lo, hi = _zoo_kl_grad([C - 1e-9], "linear"), _zoo_kl_grad([C + 1e-9], "linear")
    assert lo[0] == pytest.approx(10.0, abs = 1e-7) and hi[0] == pytest.approx(10.0, abs = 1e-7)
    assert lo[1].item() == pytest.approx(hi[1].item(), rel = 1e-7)


@pytest.mark.parametrize("old_shift", [None, 0.1, -0.1])
def test_linear_keeps_clamp_with_bias_correction(old_shift):
    # coef_1 != 1 too: the tangent line times coef_1 would differ from the clamp.
    linear, clamp = _zoo_kl_grad(XS, "linear", True, old_shift), _zoo_kl_grad(XS, "clamp", True, old_shift)
    assert linear[0] == clamp[0] and torch.equal(linear[1], clamp[1])


def test_fused_route_off_for_non_default_cap():
    base = dict(loss_type = "grpo", importance_sampling_level = "token")
    for kl_cap in ("linear", "none"):
        assert not rr.grpo_fused_route_ok(dict(base, kl_cap = kl_cap))


@pytest.mark.parametrize("x", [-11.5, -15.0])
def test_negative_side_cap_only_under_clamp(x):
    # ref / pi = e^x < e^-11: k3 = e^x - 1 - x > 10. clamp passes no gradient; linear and none keep k3 and its
    # bounded gradient d k3 / d new = 1 - e^x.
    value, grad = _zoo_kl_grad([x], "clamp")
    assert value == pytest.approx(10.0, rel = 1e-12) and grad.item() == 0.0
    for cap in ("linear", "none"):
        value, grad = _zoo_kl_grad([x], cap)
        assert value == pytest.approx(math.expm1(x) - x, rel = 1e-12) and value > 10.0
        assert grad.item() == pytest.approx(-math.expm1(x), rel = 1e-12)
