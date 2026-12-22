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


def test_excluded_rows_do_not_switch_off_the_next_entropy_bonus():
    trainer = _trainer(target = 1.0)
    mask = torch.tensor([[1, 1], [1, 0]])
    # An entirely excluded micro-batch must contribute neither entropy nor tokens.
    rr.grpo_adaptive_entropy_update(trainer, torch.full((2, 2), 4.0), mask, sample_weight = torch.zeros(2))
    trainer.accelerator.sync_gradients = True
    rr.grpo_adaptive_entropy_update(
        trainer, torch.tensor([[3.0, 3.0], [0.5, 4.0]]), mask, sample_weight = torch.tensor([0.0, 0.25]),
    )
    assert trainer._last_world_entropy == pytest.approx(0.5)
    assert rr.grpo_adaptive_entropy_coef(trainer) == pytest.approx(0.015)
    assert trainer._entropy_window_stats is None


def test_positive_sample_weights_do_not_reweight_controller_tokens():
    trainer = _trainer()
    trainer.accelerator.sync_gradients = True
    rr.grpo_adaptive_entropy_update(
        trainer, torch.tensor([[0.5, 0.5], [2.0, 2.0]]), torch.tensor([[1, 1], [1, 0]]),
        sample_weight = torch.tensor([0.1, 0.5]),
    )
    assert trainer._last_world_entropy == pytest.approx(1.0)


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


class _ParityAccelerator(_Accelerator):
    num_processes = 1
    scaler = None

    def pad_across_processes(self, tensor, dim = 0, pad_index = 0):
        return tensor

    def gather(self, tensor):
        return tensor

    def gather_for_metrics(self, tensor):
        return tensor


def _parity_trainer(quantile, loss_type, beta, ga, trl_grpo):
    trainer = _trainer()
    trainer.accelerator = _ParityAccelerator()
    trainer.args.update = None
    for name, value in dict(delta = None, use_bias_correction_kl = False, steps_per_generation = ga,
                            top_entropy_quantile = quantile).items():
        setattr(trainer.args, name, value)
    for name, value in dict(top_entropy_quantile = quantile, use_adaptive_entropy = True, _entropy_bonus_enabled = True,
                            loss_type = loss_type, beta = beta, epsilon_low = 0.2, epsilon_high = 0.28,
                            importance_sampling_level = "token", off_policy_mask_threshold = None, use_vllm = False,
                            vllm_importance_sampling_correction = False, aux_loss_enabled = False,
                            current_gradient_accumulation_steps = ga, model = types.SimpleNamespace(training = True)).items():
        setattr(trainer, name, value)
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    trainer.get_high_entropy_mask = trl_grpo.GRPOTrainer.get_high_entropy_mask.__get__(trainer)
    return trainer


@pytest.mark.parametrize("quantile, loss_type, beta, ga", [
    (1.0, "grpo", 0.0, 1), (1.0, "dapo", 0.04, 2), (0.2, "grpo", 0.04, 3), (1.0, "dr_grpo", 0.0, 2),
])
def test_losses_grads_and_coefficient_match_trl_compute_loss(quantile, loss_type, beta, ga):
    """Every micro-batch's loss and grads, and the coefficient after every step, against unmodified TRL."""
    import inspect
    trl_grpo = pytest.importorskip("trl.trainer.grpo_trainer")
    if "entropy_target" not in {f.name for f in __import__("dataclasses").fields(trl_grpo.GRPOConfig)}:
        pytest.skip("this TRL has no adaptive entropy control")
    trl_side = _parity_trainer(quantile, loss_type, beta, ga, trl_grpo)
    ours = _parity_trainer(quantile, loss_type, beta, ga, trl_grpo)
    with_aux = "aux_loss" in inspect.getsource(trl_grpo.GRPOTrainer._compute_loss)
    gen = torch.Generator().manual_seed(0)
    rows, cols = 5, 9
    applied = []
    for step in range(8):
        for micro in range(ga):
            trl_side.accelerator.sync_gradients = ours.accelerator.sync_gradients = micro == ga - 1
            logps = (-torch.rand(rows, cols, generator = gen, dtype = torch.float64) * 3).requires_grad_(True)
            old = logps.detach() + torch.randn(rows, cols, generator = gen, dtype = torch.float64) * 0.1
            ref = logps.detach() + torch.randn(rows, cols, generator = gen, dtype = torch.float64) * 0.1
            # Entropy drifts down over the run, crossing the 1.0 target.
            entropies = (torch.rand(rows, cols, generator = gen, dtype = torch.float64) * (2.4 - 0.3 * step)).requires_grad_(True)
            mask = (torch.rand(rows, cols, generator = gen) > 0.25).long()
            mask[0] = 0
            advantages = torch.randn(rows, generator = gen, dtype = torch.float64)

            returned = (logps, entropies, None) if with_aux else (logps, entropies)
            trl_side._get_per_token_logps_and_entropies = lambda *args, **kwargs: returned
            trl_side.max_completion_length = cols
            inputs = {
                "prompt_ids": torch.zeros(rows, 1, dtype = torch.long), "prompt_mask": torch.ones(rows, 1, dtype = torch.long),
                "completion_ids": torch.zeros(rows, cols, dtype = torch.long), "completion_mask": mask,
                "advantages": advantages, "old_per_token_logps": old, "ref_per_token_logps": ref,
                "num_items_in_batch": mask.sum(),
            }
            want = trl_grpo.GRPOTrainer._compute_loss(trl_side, None, inputs)
            want_grads = torch.autograd.grad(want, [logps, entropies], allow_unused = True)

            # grpo_accumulated_loss's adaptive flow: TRL's coefficient into the bonus weights, then the controller.
            kwargs = dict(loss_type = loss_type, epsilon_low = 0.2, epsilon_high = 0.28, max_completion_length = cols,
                          current_gradient_accumulation_steps = ga, num_items_in_batch = mask.sum(),
                          steps_per_generation = ga, num_processes = 1, importance_sampling_level = "token")
            entropy_mask = None
            if quantile < 1.0:
                entropy_mask = ours.get_high_entropy_mask(entropies.detach(), mask, 1 - quantile)
                kwargs["entropy_mask"] = entropy_mask
            coef = rr.grpo_adaptive_entropy_coef(ours)
            applied.append(coef)
            got, *_ = rr.grpo_compute_loss(ref, logps, old, None, torch.zeros_like(mask), mask, beta, advantages, **kwargs)
            weights = rr.grpo_entropy_bonus_weights(mask, entropy_mask, coef, kwargs).to(torch.float64)
            got = got + rr.UnslothGRPOEntropyBonus.apply(entropies, weights, 1.0, None)
            got_grads = torch.autograd.grad(got, [logps, entropies], allow_unused = True)
            rr.grpo_adaptive_entropy_update(ours, entropies, mask if entropy_mask is None else mask * entropy_mask)

            torch.testing.assert_close(got.to(torch.float64), want.to(torch.float64), rtol = 1e-6, atol = 1e-9)
            for g, w in zip(got_grads, want_grads):
                if w is None:
                    assert g is None or not g.any()
                else:
                    torch.testing.assert_close(g, w, rtol = 1e-6, atol = 1e-9)
            assert ours.entropy_coef == pytest.approx(trl_side.entropy_coef, abs = 1e-15)
            assert ours._last_world_entropy == pytest.approx(trl_side._last_world_entropy, rel = 1e-6)
    assert ours._metrics["train"]["entropy_coef"] == pytest.approx(trl_side._metrics["train"]["entropy_coef"])
    assert len(ours._metrics["train"]["entropy_coef"]) == 8
    assert applied[0] == 0.0 and max(applied) > 0.0  # off before the first measurement, on once entropy fell below target
