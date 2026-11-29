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

"""Whole-batch, GA and steps_per_generation gradients agree in float64 for global-normaliser losses; bnpo (micro-batch mean) does not."""

import inspect
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.rl_replacements import grpo_compute_loss
from unsloth_zoo.fused_losses.fused_grpo import grpo_loss_token_weights

N, T, H, V, MICRO = 8, 7, 5, 11, 4
ROWS = N // MICRO
LENGTHS = [7, 1, 5, 0, 6, 2, 7, 3]
L_MAX = T

g = torch.Generator().manual_seed(0)
X = torch.randn(N, T, H, generator = g, dtype = torch.float64)
IDS = torch.randint(0, V, (N, T), generator = g)
MASK = (torch.arange(T)[None] < torch.tensor(LENGTHS)[:, None]).double()
ADV = torch.randn(N, generator = g, dtype = torch.float64)
OLD = 0.3 * torch.randn(N, T, generator = g, dtype = torch.float64)
REF = 0.2 * torch.randn(N, T, generator = g, dtype = torch.float64)
W0 = 0.5 * torch.randn(V, H, generator = g, dtype = torch.float64)
# ScaleRL-style per-row sample weights: 1 / kept generation-batch tokens; row 2 excluded.
_KEPT = MASK.clone(); _KEPT[2] = 0
SAMPLE_WEIGHT = torch.where(torch.arange(N) == 2, 0.0, 1.0 / _KEPT.sum()).double()


def _gamma_weights(advantages, log_ratio_per_token, mask, importance_sampling_ratio, k_pos, lambda_pos, k_neg, lambda_neg):
    with torch.no_grad():
        seq = (log_ratio_per_token * mask).sum(-1, keepdim = True) / mask.sum(-1, keepdim = True).clamp(min = 1.0)
        k = torch.where(advantages > 0, k_pos, k_neg)
        lam = torch.where(advantages > 0, lambda_pos, lambda_neg)
        return torch.exp(-lam * seq.abs()) * (1.0 + 0.1 * k)


try:
    from trl.trainer.grpo_trainer import GRPOTrainer as _GRPOTrainer
    _TRL_GAMMA = getattr(_GRPOTrainer, "get_gamma_weights", None)
except Exception:  # pragma: no cover
    _GRPOTrainer, _TRL_GAMMA = None, None

CASES = {
    "grpo":         ("grpo", dict(epsilon_high = 0.2)),
    "sapo":         ("sapo", dict()),
    "dr_grpo":      ("dr_grpo", dict(epsilon_high = 0.2)),
    "dapo":         ("dapo", dict(epsilon_high = 0.28)),
    "cispo":        ("cispo", dict(epsilon_high = 5.0)),
    "vespo":        ("vespo", dict(get_gamma_weights = _TRL_GAMMA or _gamma_weights)),
    "reinforce":    ("reinforce", dict()),
    "luspo":        ("luspo", dict(epsilon_high = 0.2)),
    "gspo":         ("grpo", dict(importance_sampling_level = "sequence", epsilon_low = 3e-4, epsilon_high = 4e-4)),
    "gspo_luspo":   ("luspo", dict(importance_sampling_level = "sequence", epsilon_low = 3e-4, epsilon_high = 4e-4)),
    "gspo_dr_grpo": ("dr_grpo", dict(importance_sampling_level = "sequence", epsilon_low = 3e-4, epsilon_high = 4e-4)),
    "gspo_dapo":    ("dapo", dict(importance_sampling_level = "sequence", epsilon_low = 3e-4, epsilon_high = 4e-4)),
    "dual_clip":    ("grpo", dict(epsilon_high = 0.2, delta = 1.5)),
    "sample_weight": ("grpo", dict(sample_weight = SAMPLE_WEIGHT)),
}


def _new_logps(w, rows):
    return torch.log_softmax(X[rows] @ w.T, -1).gather(-1, IDS[rows].unsqueeze(-1)).squeeze(-1)


def _loss(w, rows, loss_type, extra, accumulation, steps_per_generation, beta = 0.04):
    new = _new_logps(w, rows)
    extra = dict(extra)
    if "sample_weight" in extra:
        extra["sample_weight"] = extra["sample_weight"][rows]
    loss, *_ = grpo_compute_loss(
        new.detach() + REF[rows], new, new.detach() + OLD[rows], None, IDS[rows], MASK[rows], beta, ADV[rows],
        loss_type = loss_type, max_completion_length = L_MAX,
        num_items_in_batch = MASK.sum(),  # TRL: gathered over the whole generation batch
        num_processes = 1, current_gradient_accumulation_steps = accumulation,
        steps_per_generation = steps_per_generation, **extra,
    )
    return loss


def _grad(rows, loss_type, extra, accumulation, steps_per_generation):
    w = torch.nn.Parameter(W0.clone())
    _loss(w, rows, loss_type, extra, accumulation, steps_per_generation).backward()
    return w.grad


def _micro(m):
    return list(range(m * ROWS, (m + 1) * ROWS))


def _layouts(loss_type, extra):
    whole = _grad(list(range(N)), loss_type, extra, 1, 1)
    ga = sum(_grad(_micro(m), loss_type, extra, MICRO, MICRO) for m in range(MICRO))
    spg = torch.stack([_grad(_micro(m), loss_type, extra, 1, MICRO) for m in range(MICRO)]).mean(0)
    return whole, ga, spg


@pytest.mark.parametrize("case", sorted(CASES))
def test_ga_and_steps_per_generation_match_the_whole_batch(case):
    loss_type, extra = CASES[case]
    whole, ga, spg = _layouts(loss_type, extra)
    assert whole.abs().max() > 1e-3  # non-zero, else the match is vacuous
    torch.testing.assert_close(ga, whole, rtol = 1e-12, atol = 1e-14)
    torch.testing.assert_close(spg, whole, rtol = 1e-12, atol = 1e-14)


def test_bnpo_is_the_micro_batch_token_mean():
    whole, ga, spg = _layouts("bnpo", {})
    assert (ga - whole).abs().max() > 1e-3
    torch.testing.assert_close(spg, ga, rtol = 1e-12, atol = 1e-14)
    # Closed form: each micro-batch's dapo (global-token-mean) gradient times mean tokens / its own tokens.
    expected = torch.zeros_like(whole)
    for m in range(MICRO):
        w = torch.nn.Parameter(W0.clone())
        _loss(w, _micro(m), "dapo", {"epsilon_high": 0.2}, MICRO, MICRO).backward()
        expected += w.grad * (MASK.sum() / MICRO) / MASK[_micro(m)].sum()
    torch.testing.assert_close(ga, expected, rtol = 1e-12, atol = 1e-14)


@pytest.mark.parametrize("loss_type", ["grpo", "sapo", "bnpo", "dr_grpo", "dapo", "cispo", "luspo"])
@pytest.mark.parametrize("accumulation, steps_per_generation", [(1, 1), (MICRO, MICRO), (1, MICRO)])
def test_fused_route_weights_match_grpo_compute_loss(loss_type, accumulation, steps_per_generation):
    rows = list(range(N)) if accumulation == steps_per_generation == 1 else _micro(1)
    kw = dict(
        loss_type = loss_type, max_completion_length = L_MAX, num_items_in_batch = MASK.sum(), num_processes = 1,
        current_gradient_accumulation_steps = accumulation, steps_per_generation = steps_per_generation,
    )
    w = grpo_loss_token_weights(MASK[rows], kw).double()
    # beta 0, pi_old = pi, A = 1: d(loss)/d(logp) = -1 (sapo's gate and cispo's weight are 1 at ratio 1), so probe.grad = -w.
    probe = torch.zeros(len(rows), T, dtype = torch.float64, requires_grad = True)
    loss, *_ = grpo_compute_loss(
        None, probe, None, None, IDS[rows], MASK[rows], 0.0, torch.ones(len(rows), dtype = torch.float64),
        epsilon_high = 5.0 if loss_type == "cispo" else 0.2, **kw,
    )
    loss.backward()
    assert w.abs().max() > 1e-3
    # Fused weights are float32 by design, hence the 2e-7 rtol.
    torch.testing.assert_close(probe.grad, -w, rtol = 2e-7, atol = 0)


def _trl_supported():
    if _GRPOTrainer is None:
        return []
    src = inspect.getsource(_GRPOTrainer._compute_loss)
    return [t for t in ("grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo") if f'"{t}"' in src]


def _trl_loss(w, rows, loss_type, accumulation, steps_per_generation, beta = 0.04,
              importance_sampling_level = "token", old_pad_shift = 0.0):
    src = inspect.getsource(_GRPOTrainer._compute_loss)
    three = "aux_loss = self._get_per_token_logps_and_entropies" in src
    new = _new_logps(w, rows)

    def logps(*args, **kwargs):
        return (new, torch.zeros_like(new), None) if three else (new, torch.zeros_like(new))

    args = SimpleNamespace(
        delta = None, steps_per_generation = steps_per_generation, use_bias_correction_kl = False,
        sapo_temperature_pos = 1.0, sapo_temperature_neg = 1.05,
        vespo_k_pos = 2.0, vespo_lambda_pos = 3.0, vespo_k_neg = 3.0, vespo_lambda_neg = 2.0,
    )
    me = SimpleNamespace(
        _get_per_token_logps_and_entropies = logps, args = args, aux_loss_enabled = False, beta = beta,
        current_gradient_accumulation_steps = accumulation, epsilon_low = 0.2,
        epsilon_high = 5.0 if loss_type == "cispo" else 0.2, importance_sampling_level = importance_sampling_level,
        loss_type = loss_type, max_completion_length = L_MAX, model = SimpleNamespace(training = True),
        off_policy_mask_threshold = None, top_entropy_quantile = 1.0, use_vllm = False,
        vllm_importance_sampling_correction = False, _entropy_bonus_enabled = False,
        accelerator = SimpleNamespace(
            num_processes = 1, sync_gradients = False, gather = lambda x: x, gather_for_metrics = lambda x: x,
            reduce = lambda x, reduction = "sum": x,
        ),
        _metrics = defaultdict(lambda: defaultdict(list)),
    )
    inputs = dict(
        prompt_ids = torch.zeros(len(rows), 1, dtype = torch.long), prompt_mask = torch.ones(len(rows), 1),
        completion_ids = IDS[rows], completion_mask = MASK[rows], advantages = ADV[rows],
        old_per_token_logps = new.detach() + OLD[rows] + old_pad_shift * (1.0 - MASK[rows]), ref_per_token_logps = new.detach() + REF[rows],
        num_items_in_batch = MASK.sum(),
    )
    return _GRPOTrainer._compute_loss(me, None, inputs)


def _trl_luspo_masks_elementwise():
    """Behaviour probe: does the installed TRL's luspo ignore the per-token loss on padded columns?

    TRL 0.29 - 1.9 aggregate luspo as (per_token_loss * mask.sum(1, keepdim=True)).mean(), which is the masked
    length-weighted sum only when per_token_loss is (B, 1) (sequence level, beta 0). trl#6654 (TRL 1.10) masks
    elementwise, (per_token_loss * mask).sum(-1).mean(), which is what grpo_compute_loss does. Changing pi_old on the
    padded columns only moves the loss on the older form.
    """
    rows = list(range(N))
    with torch.no_grad():
        a = _trl_loss(W0.clone(), rows, "luspo", 1, 1)
        b = _trl_loss(W0.clone(), rows, "luspo", 1, 1, old_pad_shift = 0.5)
    return bool(torch.equal(a, b))


@pytest.mark.parametrize("loss_type", ["grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo"])
def test_matches_installed_trl_per_micro_batch(loss_type):
    if loss_type not in _trl_supported():
        pytest.skip(f"installed TRL has no loss_type={loss_type}")
    eps_high = 5.0 if loss_type == "cispo" else 0.2
    extra, trl_kw, beta = {"epsilon_high": eps_high}, {}, 0.04
    if loss_type == "luspo" and not _trl_luspo_masks_elementwise():
        # Pre-trl#6654 luspo: compare in the paper's setup (sequence level, no KL), where both forms agree.
        extra["importance_sampling_level"] = trl_kw["importance_sampling_level"] = "sequence"
        beta = 0.0
    for rows, accumulation in [(list(range(N)), 1)] + [(_micro(m), MICRO) for m in range(MICRO)]:
        w_ours, w_trl = torch.nn.Parameter(W0.clone()), torch.nn.Parameter(W0.clone())
        ours = _loss(w_ours, rows, loss_type, extra, accumulation, accumulation, beta = beta)
        trl = _trl_loss(w_trl, rows, loss_type, accumulation, accumulation, beta = beta, **trl_kw)
        ours.backward(); trl.backward()
        torch.testing.assert_close(ours, trl, rtol = 1e-12, atol = 1e-15)
        torch.testing.assert_close(w_ours.grad, w_trl.grad, rtol = 1e-12, atol = 1e-15)


def test_luspo_probe_tracks_the_installed_trl_formula():
    """The probe above must flip exactly where TRL's luspo aggregation does, so the gate cannot hide a regression."""
    if "luspo" not in _trl_supported():
        pytest.skip("installed TRL has no loss_type=luspo")
    src = inspect.getsource(_GRPOTrainer._compute_loss)
    assert _trl_luspo_masks_elementwise() == ("mask.sum(1, keepdim=True)).mean()" not in src)
