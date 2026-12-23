# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""MLX GRPO per-token loss terms, their reductions and metrics for every loss type, as
unsloth_zoo.rl_replacements.grpo_compute_loss computes them on CUDA."""

import math

import mlx.core as mx

CLIPPED_LOSS_TYPES = ("grpo", "bnpo", "dr_grpo", "dapo", "luspo")
GRPO_LOSS_TYPES = (*CLIPPED_LOSS_TYPES, "cispo", "sapo", "vespo", "reinforce")
# Normalized like dapo: by the generation's completion tokens.
TOKEN_NORMALIZED_LOSS_TYPES = ("dapo", "cispo", "vespo")
CLIP_METRICS = ("clip_ratio/low_mean", "clip_ratio/high_mean", "clip_ratio/region_mean")
_FP32_MIN = -3.4028234663852886e38
IMPORTANCE_SAMPLING_MODES = tuple(f"{level}_{kind}" for level in ("token", "sequence", "geometric") for kind in ("truncate", "mask"))


def _scalar(value):
    return mx.array(value, mx.float32)


def clamp(values, low, high):
    """mx.clip with torch.clamp's gradient, which passes through at the bounds too (mx.clip's is 0 there)."""
    return mx.where((values >= low) & (values <= high), values, mx.clip(values, low, high))


def vespo_gamma_weights(advantages, log_ratio, mask, objective, importance=None):
    """TRL's get_gamma_weights: phi(w) = exp(lambda + k log w - lambda w) of each row's ratio w = prod_t pi/pi_old,
    times the rollout importance weights when given, k and lambda by the advantage's sign; no gradient."""
    lower = math.log(1e-8)
    log_w = (mx.clip(log_ratio, -20.0, 20.0) * mask).sum(-1, keepdims=True)
    if importance is not None:
        log_w = log_w + (mx.clip(mx.log(importance), lower, 20.0) * mask).sum(-1, keepdims=True)
    log_w = mx.clip(log_w, lower, 20.0)
    nonneg = advantages >= 0
    k = mx.where(nonneg, _scalar(objective.vespo_k_pos), _scalar(objective.vespo_k_neg))
    lam = mx.maximum(mx.where(nonneg, _scalar(objective.vespo_lambda_pos), _scalar(objective.vespo_lambda_neg)),
                     _scalar(1e-4))
    phi = mx.exp(lam + k * log_w - lam * mx.exp(log_w))
    return mx.stop_gradient(mx.where(mx.isnan(phi) | mx.isinf(phi), _scalar(0.0), phi))


def rollout_mismatch_sums(
    old, sampling, mask, weights, clip_min=None, clip_max=None, logps=True, entropies=None, buckets=None, scored=None,
):
    """CUDA Unsloth's grpo_rollout_mismatch_stats and grpo_rollout_bucket_stats (of buckets, else old and sampling) as
    float32 sums without the max / min fields, then 1; chi2 is centred (expm1) and the weights' second moment kept raw
    and about 1, for float32. logps=False takes a log ratio and zeros (no ppl fields); scored narrows the bucket and
    entropy tokens. Exponents stop at 80, so float32 sums of thousands stay finite (CUDA's 670 is float64's)."""
    zero, keep = _scalar(0.0), (mask > 0) & ~mx.isnan(old - sampling)
    maskd = keep.astype(mx.float32)
    log_ratio = mx.clip(mx.where(keep, old - sampling, zero), -670.0, 670.0)
    w = mx.where(keep, mx.broadcast_to(weights, mask.shape), zero)
    rejected = ((w == 0) & keep).astype(mx.float32)
    counts = maskd.sum(-1)
    rows, per_row = (counts > 0).astype(mx.float32), mx.maximum(counts, _scalar(1.0))
    row_log_ratio = log_ratio.sum(-1)
    chi2 = lambda x: mx.expm1(2.0 * mx.clip(x, -20.0, 20.0))  # noqa: E731
    sums = [
        maskd.sum(), -log_ratio.sum(), (mx.where(keep, mx.expm1(mx.minimum(log_ratio, 80.0)) - log_ratio, zero)).sum(),
        w.sum(), (w * w).sum(), mx.where(keep, (w - 1) ** 2, zero).sum(), rejected.sum(), rows.sum(),
        ((rejected.sum(-1) > 0) * rows).sum(), mx.where(keep, chi2(log_ratio), zero).sum(),
        (chi2(row_log_ratio) * rows).sum(), (chi2(row_log_ratio / per_row) * rows).sum(),
    ]
    if logps:
        train, rollout = (mx.where(keep, mx.clip(x, -670.0, 670.0), zero).sum(-1) / per_row for x in (old, sampling))
        diff = rollout - train
        sums += [rows.sum(), *((f(x) * rows).sum() for x in (train, rollout) for f in (lambda x: mx.exp(mx.minimum(-x, 80.0)), lambda x: -x)),  # noqa: E501
                 (diff * rows).sum(), (mx.abs(diff) * rows).sum(), (mx.exp(mx.minimum(diff, 80.0)) * rows).sum()]
    else:
        sums += [zero] * 8
    if clip_max is not None and clip_max > 0:
        upper = math.log(clip_max)
        lower = -upper if clip_min is None else (math.log(clip_min) if clip_min > 0 else -math.inf)
        sums += [((log_ratio > upper) & keep).sum(), ((log_ratio < lower) & keep).sum(), maskd.sum()]
    else:
        sums += [zero] * 3
    sums.append(((old != sampling) & keep).sum())
    train, rollout = (old, sampling) if buckets is None else buckets
    scored = mask > 0 if scored is None else scored
    finite = scored & ~mx.isnan(train) & ~mx.isinf(train) & ~mx.isnan(rollout) & ~mx.isinf(rollout)
    p = mx.where(finite, mx.exp(rollout), zero)
    gap = mx.where(finite, mx.abs(train - rollout), zero)
    for inside in (finite & (p > 0.9), finite & (p <= 0.9) & (p >= 0.1), finite & (p < 0.1)):
        sums += [inside.sum(), mx.where(inside, gap, zero).sum()]
    sums += [mx.where(finite, -train, zero).sum(), mx.where(finite, -rollout, zero).sum()]
    if entropies is not None:
        scored = scored & ~mx.isnan(entropies) & ~mx.isinf(entropies)
        sums += [scored.sum(), mx.where(scored, entropies, zero).sum()]
    else:
        sums += [zero] * 2
    sums.append(_scalar(1.0))
    return mx.stop_gradient(mx.stack([mx.array(x).astype(mx.float32) for x in sums]))


def rollout_ratio_sums(old, sampling, mask, weights, by_row=False):
    """TRL's sampling_logp_difference mean and max and importance_sampling_ratio min, mean and max of one micro-step, as
    CUDA Unsloth averages them over micro-steps, then 1; by_row takes one ratio per completion."""
    keep, zero, tokens = mask > 0, _scalar(0.0), mx.maximum(mask.sum(), _scalar(1.0))
    gap = mx.abs(old - sampling)
    gap = mx.where(keep & ~mx.isnan(gap), gap, zero)
    w = mx.where(keep, mx.broadcast_to(weights, mask.shape), zero)
    if by_row:  # a row without tokens reads 1, as TRL's
        counts = mask.sum(-1)
        w = mx.where(counts > 0, w.sum(-1) / mx.maximum(counts, _scalar(1.0)), _scalar(1.0))
        low, mean = w.min(), w.mean()
    else:
        low, mean = mx.where(mask.sum() > 0, mx.where(keep, w, _scalar(math.inf)).min(), zero), w.sum() / tokens
    return mx.stop_gradient(mx.stack([gap.sum() / tokens, gap.max(), low, mean, w.max(), _scalar(1.0)]))


def rollout_extremes(old, sampling, mask, weights, logps=True):
    """grpo_rollout_mismatch_stats' fields that pool by max: k3, the weight and its negative, a row's mean log-prob gap
    (without logps, -inf) and its negative; -inf where no token is scored."""
    keep, none = (mask > 0) & ~mx.isnan(old - sampling), _scalar(-math.inf)
    log_ratio = mx.clip(mx.where(keep, old - sampling, _scalar(0.0)), -670.0, 670.0)
    w = mx.broadcast_to(weights, mask.shape)
    counts = keep.astype(mx.float32).sum(-1)
    mean = lambda x: mx.where(keep, mx.clip(x, -670.0, 670.0), _scalar(0.0)).sum(-1) / mx.maximum(counts, _scalar(1.0))  # noqa: E731
    rows, gap = (counts > 0) & logps, mean(sampling) - mean(old)
    return mx.stop_gradient(mx.stack([
        (mx.expm1(mx.minimum(log_ratio, 80.0)) - log_ratio).max(),
        *(mx.where(keep, x, none).max() for x in (w, -w)), *(mx.where(rows, x, none).max() for x in (gap, -gap)),
    ]).astype(mx.float32))


ROLLOUT_MISMATCH_SUMS = 35
ROLLOUT_RATIO_SUMS = 6
ROLLOUT_EXTREMES = 5
_ROLLOUT_BUCKETS = ("p_gt_0.9", "p_0.1_0.9", "p_lt_0.1")


def rollout_ratio_metrics(sums):
    names = ("sampling_logp_difference/mean", "sampling_logp_difference/max", "importance_sampling_ratio/min",
             "importance_sampling_ratio/mean", "importance_sampling_ratio/max")
    return {f"sampling/{name}": float(x) / float(sums[5]) for name, x in zip(names, sums)} if sums[5] > 0 else {}


def rollout_mismatch_metrics(sums, extremes):
    """CUDA Unsloth's grpo_rollout_mismatch_metrics and grpo_rollout_bucket_metrics from pooled sums and rollout_extremes;
    none when no micro-step had inputs."""
    s = [float(x) for x in sums]
    n, k1, k3, w1, w2, c2, rejected, rows, rejected_rows = s[:9]
    if s[34] <= 0:
        return {}
    metrics = {
        "sampling/rollout_kl_k1/mean": k1 / max(n, 1.0), "sampling/rollout_kl_k3/mean": k3 / max(n, 1.0),
        "sampling/importance_sampling_ess": w1 * w1 / (n * w2) if n > 0 and w2 > 0 else 0.0,
        "sampling/importance_sampling_rejected_frac": rejected / max(n, 1.0),
        "sampling/importance_sampling_rejected_seq_frac": rejected_rows / max(rows, 1.0),
        "sampling/rollout_kl_k3/max": float(extremes[0]),
    }
    if n > 0:
        # The second moment nearer the weights; pooled float32 sums still blur a spread under ~1e-3 of the mean.
        mean = w1 / n
        variance = c2 / n - (mean - 1) ** 2 if mean > 0.5 else w2 / n - mean * mean
        metrics.update({
            "sampling/rollout_chi2_token": s[9] / n, "sampling/importance_sampling_weight/mean": mean,
            "sampling/importance_sampling_weight/std": math.sqrt(max(variance, 0.0)) if n > 1 else 0.0,
            "sampling/rollout_logprobs_mismatch_count": s[23],
            "sampling/importance_sampling_weight/max": float(extremes[1]),
            "sampling/importance_sampling_weight/min": -float(extremes[2]),
        })
    if rows > 0:
        metrics["sampling/rollout_chi2_seq"], metrics["sampling/rollout_chi2_seq_geometric"] = s[10] / rows, s[11] / rows
    if s[12] > 0:
        names = ("training_ppl", "training_log_ppl", "rollout_ppl", "rollout_log_ppl", "log_ppl_diff/mean",
                 "log_ppl_diff/abs_mean", "ppl_ratio")
        metrics.update({f"sampling/{name}": value / s[12] for name, value in zip(names, s[13:20])})
        metrics["sampling/log_ppl_diff/max"], metrics["sampling/log_ppl_diff/min"] = float(extremes[3]), -float(extremes[4])
    if s[22] > 0:
        metrics["sampling/importance_sampling_ratio_fraction_high"] = s[20] / s[22]
        metrics["sampling/importance_sampling_ratio_fraction_low"] = s[21] / s[22]
    counts = s[24:30:2]
    tokens = sum(counts)
    for name, count, gap in zip(_ROLLOUT_BUCKETS, counts, s[25:30:2]):
        metrics[f"sampling/logp_abs_diff/{name}"] = gap / count if count > 0 else 0.0
        metrics[f"sampling/token_frac/{name}"] = count / tokens if tokens > 0 else 0.0
    metrics["sampling/policy_nll/mean"] = s[30] / tokens if tokens > 0 else 0.0
    metrics["sampling/rollout_nll/mean"] = s[31] / tokens if tokens > 0 else 0.0
    if s[32] > 0:
        metrics["sampling/policy_entropy/mean"] = s[33] / s[32]
    return metrics


def importance_weights(log_ratio, mask, mode, low, high):
    """CUDA Unsloth's rollout importance weights: per-token log ratios summed (sequence) or averaged (geometric) over
    the mask, exp bounded to exp(+-20), then clipped (*_truncate) or zeroed (*_mask) outside [low, high]; no gradient."""
    # torch.nan_to_num as CUDA Unsloth: masked NaNs to 0, infinities to float32's limits so opposite ones cancel.
    log_w = mx.clip(log_ratio * mask, -3.4028234663852886e38, 3.4028234663852886e38)
    log_w = mx.where(mx.isnan(log_w), _scalar(0.0), log_w)
    if not mode.startswith("token"):
        log_w = log_w.sum(-1, keepdims=True)
        if mode.startswith("geometric"):
            log_w = log_w / mx.maximum(mask.sum(-1, keepdims=True), _scalar(1.0))
    weights = mx.exp(mx.clip(log_w, -20.0, 20.0))
    low = -math.inf if low is None else low
    high = math.inf if high is None else high
    if mode.endswith("truncate"):
        return mx.stop_gradient(mx.clip(weights, low, high))
    return mx.stop_gradient(mx.where((weights >= low) & (weights <= high), weights, _scalar(0.0)))


SCORE_CENTERING_SUMS = 5


def score_centering_correction(train_head, sampler_head, head_mask, weight, eps=1e-6):
    """CUDA Unsloth's score centering (arXiv 2609.20807) per token: sum_H sg[q w(p / q) - alpha p] log p with
    alpha = rho w(1 / rho), rho = (1 - q(H)) / (1 - p(H)), weight mapping log ratios to IS weights; and its sums."""
    zero = _scalar(0.0)
    head_mask = head_mask & mx.isfinite(train_head)  # a masked vocabulary entry (-inf logit) is no head member
    train = mx.where(head_mask, train_head, zero)
    p = mx.where(head_mask, mx.exp(mx.stop_gradient(train)), zero)
    # A non-finite sampler entry has no sampler mass and adds no q w; its trainer mass stays, as CUDA's.
    q_valid = head_mask & mx.isfinite(sampler_head)
    sampler = mx.where(q_valid, sampler_head, zero)
    q = mx.where(q_valid, mx.exp(sampler), zero)
    p_mass, q_mass = p.sum(-1), q.sum(-1)
    rho = mx.maximum(1 - q_mass, eps) / mx.maximum(1 - p_mass, eps)
    alpha = rho * weight(-mx.log(rho))
    q_weighted = mx.where(q_valid, q * weight(mx.stop_gradient(train) - sampler), zero)
    residual = mx.where(head_mask, q_weighted - alpha[..., None] * p, zero)
    return (residual * train).sum(-1), q_mass, p_mass


def score_centering_sums(correction, q_mass, p_mass, head_mask, mask):
    matched = head_mask.any(-1).astype(mx.float32)
    return mx.stop_gradient(mx.stack([
        mask.sum(), matched.sum(), (correction * matched).sum(), (q_mass * matched).sum(), (p_mass * matched).sum(),
    ]).astype(mx.float32))


def score_centering_metrics(sums):
    """CUDA Unsloth's score_centering/* metrics from pooled score_centering_sums."""
    tokens, matched, correction, q_mass, p_mass = (float(x) for x in sums)
    return {
        "score_centering/matched_token_frac": matched / max(tokens, 1.0),
        "score_centering/correction_mean": correction / max(matched, 1.0),
        "score_centering/sampler_head_mass": q_mass / max(matched, 1.0),
        "score_centering/train_head_mass": p_mass / max(matched, 1.0),
    }


def policy_term(objective, new, coef_1, log_ratio, advantages, mask, reinforce_weight=None, importance=None):
    """Per-token policy loss of objective.loss_type; coef_1 is the (token or sequence) importance weight, log_ratio
    its per-token log, advantages [rows, 1]; importance holds the rollout importance weights, which VESPO reads in its
    gamma weights, REINFORCE as its weight, and the others multiply."""
    loss_type = objective.loss_type
    if importance is not None and loss_type not in ("vespo", "reinforce"):
        return policy_term(objective, new, coef_1, log_ratio, advantages, mask) * importance
    if loss_type in CLIPPED_LOSS_TYPES:
        coef_2 = clamp(coef_1, 1 - objective.epsilon, 1 + objective.epsilon_high)
        capped = coef_1 if objective.delta is None else clamp(coef_1, -math.inf, objective.delta)
        return -mx.minimum(capped * advantages, coef_2 * advantages)
    if loss_type == "cispo":
        return -mx.stop_gradient(mx.minimum(coef_1, _scalar(objective.epsilon_high))) * advantages * new
    if loss_type == "sapo":
        temperatures = mx.where(
            advantages > 0, _scalar(objective.sapo_temperature_pos), _scalar(objective.sapo_temperature_neg),
        )
        return -mx.sigmoid(temperatures * (coef_1 - 1)) * 4 / temperatures * advantages
    if loss_type == "vespo":
        if importance is not None:  # a masked-out token leaves the row's weight and the loss, as CUDA Unsloth
            mask, importance = mask * (importance > 0), mx.where(importance > 0, importance, _scalar(1.0))
        return -vespo_gamma_weights(advantages, log_ratio, mask, objective, importance) * advantages * new * mask
    if loss_type == "reinforce":
        weight = importance if reinforce_weight is None else reinforce_weight
        return -advantages * new if weight is None else -weight * advantages * new
    raise ValueError(f"Unsloth MLX GRPO: unknown loss_type {loss_type!r}.")


def sampler_kl(objective, new, sampler, mask):
    """StableReinforce's per-token KL(sampler || policy) on the sampled tokens, k1 or k3; sampler None is the policy
    itself (on-policy), and tokens the sampler left unscored (NaN) or the mask drops add nothing."""
    valid = mask > 0
    if sampler is None:
        sampler = mx.stop_gradient(new)
    else:
        valid = mx.logical_and(valid, mx.logical_not(mx.isnan(sampler)))
    log_ratio = clamp(new - mx.where(valid, sampler, mx.stop_gradient(new)), -20.0, 20.0)
    kl = mx.expm1(log_ratio) - log_ratio if objective.sampler_kl_estimator == "k3" else -log_ratio
    return mx.where(valid, kl, _scalar(0.0))


def token_entropies(logits):
    """Entropy of softmax(logits) via torch's max-shifted log_softmax, log p clamped to the fp32 minimum as on CUDA."""
    shifted = logits - mx.stop_gradient(mx.max(logits, axis=-1, keepdims=True))
    log_p = mx.maximum(shifted - mx.log(mx.exp(shifted).sum(axis=-1, keepdims=True)), _scalar(_FP32_MIN))
    return -(mx.exp(log_p) * log_p).sum(-1)


def high_entropy_mask(entropies, mask, quantile):
    """TRL's get_high_entropy_mask, with torch.quantile's linear interpolation, over the masked tokens sorted first."""
    valid = mask.reshape(-1) > 0
    ordered = mx.sort(mx.where(valid, entropies.reshape(-1), _scalar(math.inf)))
    rank = _scalar(1.0 - quantile) * (valid.sum() - 1).astype(mx.float32)
    below = mx.maximum(rank.astype(mx.int32), 0)
    above = mx.clip(mx.ceil(rank).astype(mx.int32), 0, ordered.shape[0] - 1)
    low, high, weight = ordered[below], ordered[above], rank - below.astype(mx.float32)
    threshold = mx.where(weight < 0.5, low + weight * (high - low), high - (high - low) * (1 - weight))
    return ((entropies * mask >= threshold) & (mask > 0)).astype(mx.float32)


def entropy_terms(objective, entropies, mask, weights=None, keep=None):
    """(policy-term mask or None, bonus) over rows of nonzero sample weight; the bonus is TRL >= 1.10's -entropy_coef
    times the mean entropy of the tokens the policy term acts on, k times CUDA Unsloth's micro-step bonus; tokens
    rollout rejection drops (not keep) leave the bonus, and its count only where the normaliser retains tokens."""
    if weights is not None:
        mask = mask * (weights > 0)[:, None]
    entropy_mask = None
    if objective.top_entropy_quantile < 1.0:
        entropy_mask = high_entropy_mask(mx.stop_gradient(entropies), mask, objective.top_entropy_quantile)
        mask = mask * entropy_mask
    if objective.entropy_coef == 0.0:
        return entropy_mask, _scalar(0.0)
    kept = mask if keep is None else mask * keep
    return entropy_mask, -objective.entropy_coef * (entropies * kept).sum() / mx.maximum(
        (kept if objective.rollout_rs_retained else mask).sum(), _scalar(1.0))


_KL_CAP_LOG_RATIO = 2.6108686381498756  # expm1(x) - x == 10
KL_CAPS = ("clamp", "linear", "none")
ROLLOUT_RS_OPTIONS = (
    "token_k1", "token_k2", "token_k3", "seq_sum_k1", "seq_sum_k2", "seq_sum_k3",
    "seq_mean_k1", "seq_mean_k2", "seq_mean_k3", "seq_max_k2", "seq_max_k3",
)


def parse_rollout_rs(options, thresholds):
    """CUDA Unsloth's grpo_parse_rollout_rs: (option, lower_log, upper) tuples, or None when no option is given."""
    names = []
    for name in str(options or "").split(","):
        name = name.strip()
        if name and name not in ROLLOUT_RS_OPTIONS:
            raise ValueError(f"Unsloth: unknown rollout rejection option {name}; choose from {ROLLOUT_RS_OPTIONS}.")
        if name and name not in names:
            names.append(name)
    if not names:
        return None
    if not str(thresholds or "").strip():
        raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS needs UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD.")
    specs = [spec.strip() for spec in str(thresholds).split(",") if spec.strip()]
    if len(specs) not in (1, len(names)):
        raise ValueError(f"Unsloth: give one rollout rejection threshold or {len(names)}, got {len(specs)}.")
    parsed = []
    for name, spec in zip(names, specs * len(names) if len(specs) == 1 else specs):
        if name.endswith("k1"):
            lower, upper = (float(x) for x in spec.split("_", 1)) if "_" in spec else (1.0 / float(spec), float(spec))
            if not 0 < lower <= upper < math.inf:
                raise ValueError(
                    f"Unsloth: rollout rejection bounds for {name} must be finite with 0 < lower <= upper, got {spec}."
                )
            parsed.append((name, math.log(lower), math.log(upper)))
        elif "_" in spec:
            raise ValueError(f"Unsloth: {name} takes a single upper bound, got {spec}.")
        elif not 0 < float(spec) < math.inf:
            raise ValueError(
                f"Unsloth: rollout rejection threshold for {name} must be positive and finite, got {spec}."
            )
        else:
            parsed.append((name, None, float(spec)))
    return tuple(parsed)


def rollout_rs_keep(log_ratio, mask, rollout_rs):
    """CUDA Unsloth's grpo_rollout_rs_keep: the tokens every rejection option passes (verl's rollout_rs)."""
    valid = mask > 0
    log_ratio = mx.clip(mx.where(valid & ~mx.isnan(log_ratio), log_ratio, _scalar(0.0)), -20.0, 20.0)
    weight = valid.astype(mx.float32)
    keep = mx.ones_like(log_ratio) > 0
    for option, lower, upper in rollout_rs:
        stat = -log_ratio if option.endswith("k1") else 0.5 * log_ratio * log_ratio if option.endswith("k2") else (
            mx.expm1(log_ratio) - log_ratio
        )
        stat = stat * weight
        if option.startswith("seq_sum"):
            stat = stat.sum(-1, keepdims=True)
        elif option.startswith("seq_mean"):
            stat = stat.sum(-1, keepdims=True) / mx.maximum(weight.sum(-1, keepdims=True), _scalar(1.0))
        elif option.startswith("seq_max"):
            stat = stat.max(-1, keepdims=True)
        keep = keep & ((stat <= upper) if lower is None else (stat >= lower) & (stat <= upper))
    return keep


def reference_kl(objective, log_ratio, ratio=None):
    """k3 of the clamped reference log ratio, times the policy's token ratio under use_bias_correction_kl, capped at 10
    as UNSLOTH_GRPO_KL_CAP asks: clamp, linear (its tangent past the cap) or none, as CUDA Unsloth."""
    tangent = objective.kl_cap == "linear" and ratio is None  # with bias correction, linear is clamp
    capped = mx.minimum(log_ratio, _scalar(_KL_CAP_LOG_RATIO)) if tangent else log_ratio
    kl = mx.expm1(capped) - capped
    if tangent:
        return kl + math.expm1(_KL_CAP_LOG_RATIO) * (log_ratio - capped)
    kl = kl if ratio is None else kl * ratio
    return kl if objective.kl_cap == "none" else clamp(kl, -10.0, 10.0)


def reduce_policy_loss(objective, masked, mask, normalizers):
    """k times CUDA Unsloth's micro-step loss of the masked per-token loss, k the window's micro-step count."""
    loss_type = objective.loss_type
    if loss_type in ("grpo", "sapo"):
        return (masked.sum(-1) / mx.maximum(mask.sum(-1), _scalar(1.0))).mean()
    if loss_type == "dr_grpo":
        return masked.sum() / (masked.shape[0] * objective.max_completion_length)
    if loss_type == "bnpo":
        return masked.sum() / mx.maximum(mask.sum(), _scalar(1.0))
    if loss_type in ("luspo", "reinforce"):
        return masked.sum() / masked.shape[0]
    steps_per_generation, generation_tokens = normalizers[0], normalizers[1]
    return steps_per_generation * masked.sum() / mx.maximum(generation_tokens, _scalar(1.0))


def loss_metric_names(objective):
    """Metrics CUDA Unsloth logs for objective.loss_type besides kl and completion_length."""
    if objective.loss_type in CLIPPED_LOSS_TYPES:
        return CLIP_METRICS
    if objective.loss_type == "cispo":
        return ("cispo_clip_ratio",)
    return ()


def loss_metric_values(objective, coef_1, advantages, mask, masked_mean):
    if objective.loss_type in CLIPPED_LOSS_TYPES:
        low = mx.logical_and(coef_1 < 1 - objective.epsilon, advantages < 0).astype(mx.float32)
        high = mx.logical_and(coef_1 > 1 + objective.epsilon_high, advantages > 0).astype(mx.float32)
        region = mx.logical_or(low > 0, high > 0).astype(mx.float32)
        return [masked_mean(low, mask), masked_mean(high, mask), masked_mean(region, mask)]
    if objective.loss_type == "cispo":
        clipped = mx.logical_and(coef_1 > objective.epsilon_high, advantages > 0).astype(mx.float32)
        return [masked_mean(clipped, mask)]
    return []
