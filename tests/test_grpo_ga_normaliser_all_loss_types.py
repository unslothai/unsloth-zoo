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

"""Every GRPO loss_type under gradient accumulation and steps_per_generation, in float64.

One generation batch of 8 completions with uneven lengths is trained three ways:
  whole: one step, GA = 1, 8 rows;
  ga:    one optimizer step, GA = 4 micro-batches of 2 rows (steps_per_generation = 4);
  spg:   four optimizer steps, GA = 1, 2 rows each, steps_per_generation = 4 (one generation feeds 4 steps).
At fixed weights the summed GA gradient and the mean per-step spg gradient must equal the whole-batch gradient for
every loss whose normaliser is global (per row, per fixed L_max, or per generation-batch token). bnpo is TRL's
per-micro-batch token mean, so it differs, and it must differ exactly as TRL's own _compute_loss does.
test_grpo_split_batch_invariance.py covers the data-parallel split for six of these types.
"""

import inspect
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.rl_replacements import grpo_compute_loss
from unsloth_zoo.fused_losses.fused_grpo import grpo_loss_token_weights

N, T, H, V, MICRO = 8, 7, 5, 11, 4
ROWS = N // MICRO
LENGTHS = [7, 1, 5, 0, 6, 2, 7, 3]  # uneven per micro-batch: 8, 5, 8, 10 tokens; one fully masked row
L_MAX = T

g = torch.Generator().manual_seed(0)
X = torch.randn(N, T, H, generator = g, dtype = torch.float64)
IDS = torch.randint(0, V, (N, T), generator = g)
MASK = (torch.arange(T)[None] < torch.tensor(LENGTHS)[:, None]).double()
ADV = torch.randn(N, generator = g, dtype = torch.float64)
OLD = 0.3 * torch.randn(N, T, generator = g, dtype = torch.float64)
REF = 0.2 * torch.randn(N, T, generator = g, dtype = torch.float64)
W0 = 0.5 * torch.randn(V, H, generator = g, dtype = torch.float64)
# ScaleRL prompt-level weights: 1 / kept tokens of the generation batch, one row excluded.
_KEPT = MASK.clone(); _KEPT[2] = 0
SAMPLE_WEIGHT = torch.where(torch.arange(N) == 2, 0.0, 1.0 / _KEPT.sum()).double()


def _gamma_weights(advantages, log_ratio_per_token, mask, importance_sampling_ratio, k_pos, lambda_pos, k_neg, lambda_neg):
    """Per-sequence detached weight (shape of TRL's get_gamma_weights); TRL's own is used when installed."""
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

# (loss_type, extra grpo_compute_loss kwargs). gspo = TRL's importance_sampling_level="sequence".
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
    assert whole.abs().max() > 1e-3  # the case trains: an all-zero gradient would match trivially
    torch.testing.assert_close(ga, whole, rtol = 1e-12, atol = 1e-14)
    torch.testing.assert_close(spg, whole, rtol = 1e-12, atol = 1e-14)


def test_bnpo_is_the_micro_batch_token_mean():
    whole, ga, spg = _layouts("bnpo", {})
    # Token counts per micro-batch are 8, 5, 8, 10 against 31 / 4: the split reweights tokens and must not match.
    assert (ga - whole).abs().max() > 1e-3
    torch.testing.assert_close(spg, ga, rtol = 1e-12, atol = 1e-14)  # GA = 1 per step: the same micro-batch means
    # Closed form: sum over micro-batches of (tokens_m / mean tokens) times that micro-batch's token-mean gradient.
    expected = torch.zeros_like(whole)
    for m in range(MICRO):
        w = torch.nn.Parameter(W0.clone())
        _loss(w, _micro(m), "dapo", {"epsilon_high": 0.2}, MICRO, MICRO).backward()  # dapo = global token mean
        expected += w.grad * (MASK.sum() / MICRO) / MASK[_micro(m)].sum()
    torch.testing.assert_close(ga, expected, rtol = 1e-12, atol = 1e-14)


@pytest.mark.parametrize("loss_type", ["grpo", "sapo", "bnpo", "dr_grpo", "dapo", "cispo", "luspo"])
@pytest.mark.parametrize("accumulation, steps_per_generation", [(1, 1), (MICRO, MICRO), (1, MICRO)])
def test_fused_route_weights_match_grpo_compute_loss(loss_type, accumulation, steps_per_generation):
    """The fused route's per-token weights are a second copy of the normaliser: sum(w * loss_i) must equal it."""
    rows = list(range(N)) if accumulation == steps_per_generation == 1 else _micro(1)
    kw = dict(
        loss_type = loss_type, max_completion_length = L_MAX, num_items_in_batch = MASK.sum(), num_processes = 1,
        current_gradient_accumulation_steps = accumulation, steps_per_generation = steps_per_generation,
    )
    w = grpo_loss_token_weights(MASK[rows], kw).double()
    # At beta 0 and pi_old = pi every type's per-token loss is -A * ratio (sapo's soft gate has slope 1 at ratio 1,
    # cispo's weight is a detached 1), so with A = 1 the gradient wrt the log-probs is minus the normaliser weight.
    probe = torch.zeros(len(rows), T, dtype = torch.float64, requires_grad = True)
    loss, *_ = grpo_compute_loss(
        None, probe, None, None, IDS[rows], MASK[rows], 0.0, torch.ones(len(rows), dtype = torch.float64),
        epsilon_high = 5.0 if loss_type == "cispo" else 0.2, **kw,
    )
    loss.backward()
    assert w.abs().max() > 1e-3
    # The fused weights are float32 by design (the op's accumulation dtype): equal up to float32 rounding.
    torch.testing.assert_close(probe.grad, -w, rtol = 2e-7, atol = 0)


# ---- parity with the installed TRL's own GRPOTrainer._compute_loss ----

def _trl_supported():
    if _GRPOTrainer is None:
        return []
    src = inspect.getsource(_GRPOTrainer._compute_loss)
    return [t for t in ("grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo") if f'"{t}"' in src]


def _trl_loss(w, rows, loss_type, accumulation, steps_per_generation, beta = 0.04):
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
        epsilon_high = 5.0 if loss_type == "cispo" else 0.2, importance_sampling_level = "token",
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
        old_per_token_logps = new.detach() + OLD[rows], ref_per_token_logps = new.detach() + REF[rows],
        num_items_in_batch = MASK.sum(),
    )
    return _GRPOTrainer._compute_loss(me, None, inputs)


@pytest.mark.parametrize("loss_type", ["grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo"])
def test_matches_installed_trl_per_micro_batch(loss_type):
    if loss_type not in _trl_supported():
        pytest.skip(f"installed TRL has no loss_type={loss_type}")
    eps_high = 5.0 if loss_type == "cispo" else 0.2
    for rows, accumulation in [(list(range(N)), 1)] + [(_micro(m), MICRO) for m in range(MICRO)]:
        w_ours, w_trl = torch.nn.Parameter(W0.clone()), torch.nn.Parameter(W0.clone())
        ours = _loss(w_ours, rows, loss_type, {"epsilon_high": eps_high}, accumulation, accumulation)
        trl = _trl_loss(w_trl, rows, loss_type, accumulation, accumulation)
        ours.backward(); trl.backward()
        torch.testing.assert_close(ours, trl, rtol = 1e-12, atol = 1e-15)
        torch.testing.assert_close(w_ours.grad, w_trl.grad, rtol = 1e-12, atol = 1e-15)
