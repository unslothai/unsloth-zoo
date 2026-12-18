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

"""GRPO adaptive entropy control (TRL use_adaptive_entropy) against a port of TRL 1.20's controller:
the coefficient each accumulation window applies and its per-optimizer-step update."""

import types
from collections import defaultdict

import pytest
import torch

import unsloth_zoo.rl_replacements as rr


class _Accelerator:
    def __init__(self):
        self.sync_gradients = False

    def reduce(self, tensor, reduction = "sum"):
        return tensor


def _trainer(coef = 0.01, target = 1.0, delta = 0.005, lo = 0.0, hi = 0.02):
    args = types.SimpleNamespace(use_adaptive_entropy = True, entropy_coef = coef, entropy_target = target,
                                 entropy_coef_delta = delta, entropy_coef_min = lo, entropy_coef_max = hi)
    return types.SimpleNamespace(args = args, entropy_coef = coef, _last_world_entropy = float("inf"),
                                 _entropy_window_stats = None, accelerator = _Accelerator(),
                                 _metrics = {"train": defaultdict(list)})


class _TRLController:
    """TRL 1.20 GRPOTrainer._compute_loss, adaptive branch, verbatim logic."""

    def __init__(self, coef, target, delta, lo, hi):
        self.coef, self.target, self.delta, self.lo, self.hi = coef, target, delta, lo, hi
        self.last, self.window = float("inf"), None

    def apply_coef(self):
        return self.coef if self.last <= self.target else 0.0

    def step(self, entropies, mask, sync):
        stats = torch.stack([(entropies * mask).sum(), mask.sum()])
        self.window = stats if self.window is None else self.window + stats
        if sync:
            world = (self.window[0] / self.window[1].clamp(min = 1.0)).item()
            self.coef = min(self.coef + self.delta, self.hi) if world <= self.target else max(self.coef - self.delta, self.lo)
            self.last, self.window = world, None


def test_coefficient_and_updates_match_trl_over_a_run():
    torch.manual_seed(0)
    trainer = _trainer()
    ref = _TRLController(0.01, 1.0, 0.005, 0.0, 0.02)
    ga = 3
    for step in range(12):
        for micro in range(ga):
            # Entropy drifts down over the run, crossing the target.
            entropies = torch.rand(4, 7, dtype = torch.float64) * (2.2 - 0.15 * step)
            mask = (torch.rand(4, 7) > 0.2).to(torch.float64)
            assert rr.grpo_adaptive_entropy_coef(trainer) == ref.apply_coef()
            trainer.accelerator.sync_gradients = micro == ga - 1
            rr.grpo_adaptive_entropy_update(trainer, entropies, mask)
            ref.step(entropies, mask, micro == ga - 1)
            assert trainer.entropy_coef == pytest.approx(ref.coef, abs = 1e-15)
            # Entropy statistics are accumulated in float32, as the scored entropies are.
            assert trainer._last_world_entropy == pytest.approx(ref.last, rel = 1e-6) or ref.last == float("inf")
    logged = trainer._metrics["train"]["entropy_coef"]
    assert len(logged) == 12 and 0.0 <= min(logged) and max(logged) <= 0.02
    assert any(c > 0 for c in logged) and ref.apply_coef() > 0  # entropy fell below the target late in the run


def test_no_bonus_before_the_first_measurement():
    trainer = _trainer(coef = 0.3)
    assert rr.grpo_adaptive_entropy_coef(trainer) == 0.0


def test_window_is_token_weighted_and_reset_at_the_boundary():
    trainer = _trainer(target = 0.5)
    trainer.accelerator.sync_gradients = False
    rr.grpo_adaptive_entropy_update(trainer, torch.full((1, 4), 1.0), torch.ones(1, 4))
    trainer.accelerator.sync_gradients = True
    rr.grpo_adaptive_entropy_update(trainer, torch.zeros(1, 12), torch.ones(1, 12))
    assert trainer._last_world_entropy == pytest.approx(4 / 16)
    assert trainer._entropy_window_stats is None
    assert trainer.entropy_coef == pytest.approx(0.015)  # 0.25 <= 0.5: one delta up


def test_adaptive_entropy_is_no_longer_reported_unsupported(monkeypatch):
    seen = []
    monkeypatch.setattr(rr.logger, "warning", lambda message, *a, **k: seen.append(str(message)))
    args = types.SimpleNamespace(use_adaptive_entropy = True, entropy_coef = 0.01, entropy_target = 1.0,
                                 top_entropy_quantile = 1.0)
    trainer = types.SimpleNamespace(args = args, use_vllm = False, vllm_importance_sampling_correction = False)
    rr._warn_unsupported_grpo_options(trainer)
    assert not any("use_adaptive_entropy" in m for m in seen)


def test_coefficient_is_clamped_to_min_and_max():
    trainer = _trainer(coef = 0.004, target = 0.5, delta = 0.003, lo = 0.002, hi = 0.008)
    trainer.accelerator.sync_gradients = True
    for _ in range(3):  # entropy 1.0 > target 0.5: down, clamped at the floor
        rr.grpo_adaptive_entropy_update(trainer, torch.ones(1, 4), torch.ones(1, 4))
    assert trainer.entropy_coef == pytest.approx(0.002)
    for _ in range(4):  # entropy 0.0 <= target: up, clamped at the ceiling
        rr.grpo_adaptive_entropy_update(trainer, torch.zeros(1, 4), torch.ones(1, 4))
    assert trainer.entropy_coef == pytest.approx(0.008)
    assert trainer._metrics["train"]["entropy_coef"][:3] == pytest.approx([0.002, 0.002, 0.002])
