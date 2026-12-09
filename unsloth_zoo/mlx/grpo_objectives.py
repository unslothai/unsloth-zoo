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


def entropy_terms(objective, entropies, mask, weights=None):
    """(policy-term mask or None, bonus) over rows of nonzero sample weight; the bonus is TRL >= 1.10's -entropy_coef
    times the mean entropy of the tokens the policy term acts on, k times CUDA Unsloth's micro-step bonus."""
    if weights is not None:
        mask = mask * (weights > 0)[:, None]
    entropy_mask = None
    if objective.top_entropy_quantile < 1.0:
        entropy_mask = high_entropy_mask(mx.stop_gradient(entropies), mask, objective.top_entropy_quantile)
        mask = mask * entropy_mask
    if objective.entropy_coef == 0.0:
        return entropy_mask, _scalar(0.0)
    return entropy_mask, -objective.entropy_coef * (entropies * mask).sum() / mx.maximum(mask.sum(), _scalar(1.0))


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
