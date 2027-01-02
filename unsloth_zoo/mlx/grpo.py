# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Mirrors TRL 0.24's GRPOTrainer as Unsloth patches it on CUDA (rl_replacements.grpo_compute_loss)."""

import asyncio
import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import math
import os
import re
import sys
import threading
import warnings
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from . import generate as generate_module
from .generate import GenerationDefaults, GenerationRequest, SamplingParams
from .preference import (
    PromptVideo, _answer_cross_attention, _bind_prompt_media, _chat_template, _follows_prompt_layout,
    _generation_media, _make_preference_cce_scorer, _prompt_audio, _prompt_inputs, _preference_ids,
    _prepare_scoring_batch, _prompt_has_part, _require_text_turns, _supports_joint_media,
    _preference_logits, _reference_scorer, _response_mask, _supervised_tokens, _vision_media_items, shared_prompt_rung,
)
from .batch_rows import reads_batch_rows
from .utils import (
    compile_step,
    live_state,
    _VIDEO_PART_TYPES,
    _VLM_RELOCATABLE_SIDECAR_KEYS,
    _VLM_WIDTH_GENERATED_KEYS,
    _as_numpy_vlm_field,
    _config_get,
    _extract_vlm_media,
    _finite_batch_schedule,
    _finite_text_pad_width,
    _get_processor_tokenizer,
    _is_vlm_model,
    _mlx_rng_key,
    _length_dependent_ropes,
    _normalize_mlx_messages,
    _normalize_seed,
    _preserved_preprocessing_rng,
    _restore_mlx_rng_key,
    _AudioClip,
    _get_vlm_audio_soft_token_ids,
    _multimodal_config,
    _raw_row_has_audio,
    _row_has_images,
    _right_pad_vlm_rows,
    _vlm_batch_carries_audio,
    _vlm_batch_family,
    _vlm_clip_frames,
    _vlm_family_divergence,
    _vlm_family_is_plannable,
    _vlm_image_encoder,
    _vlm_image_features,
    _vlm_pipeline_disposable_keys,
    _vlm_size_factor,
    _vlm_image_markers,
    _vlm_token_aligned_sidecars,
    _vlm_width_survey,
    encode_mlx_text,
)


CLIPPED_LOSS_TYPES = ("grpo", "bnpo", "dr_grpo", "dapo", "luspo")
GRPO_LOSS_TYPES = (*CLIPPED_LOSS_TYPES, "cispo", "sapo", "vespo", "reinforce")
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
    """TRL's get_gamma_weights per row, times the rollout importance weights when given; no gradient."""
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
    """CUDA Unsloth's grpo_rollout_mismatch_stats as float32 sums. Exponents stop at 80, so sums of thousands stay finite (CUDA's 670 is float64's)."""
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
    """TRL's sampling_logp_difference and importance_sampling_ratio stats of one micro-step, as CUDA Unsloth averages them."""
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
    """grpo_rollout_mismatch_stats' fields that pool by max: k3, the weight and its negative, the row log-prob gap and its negative."""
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
        # c2 (about 1) near the weights' mean, else the raw second moment: float32 sums blur a spread under ~1e-3.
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
    # As torch.nan_to_num on CUDA: infinities go to float32's limits, so opposite ones cancel.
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
    """CUDA Unsloth's score centering (arXiv 2609.20807), per token: sum_H sg[q w(p / q) - alpha p] log p."""
    zero = _scalar(0.0)
    head_mask = head_mask & mx.isfinite(train_head)
    train = mx.where(head_mask, train_head, zero)
    p = mx.where(head_mask, mx.exp(mx.stop_gradient(train)), zero)
    # A non-finite sampler entry has no sampler mass; its trainer mass stays, as CUDA's.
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
    tokens, matched, correction, q_mass, p_mass = (float(x) for x in sums)
    return {
        "score_centering/matched_token_frac": matched / max(tokens, 1.0),
        "score_centering/correction_mean": correction / max(matched, 1.0),
        "score_centering/sampler_head_mass": q_mass / max(matched, 1.0),
        "score_centering/train_head_mass": p_mass / max(matched, 1.0),
    }


def policy_term(objective, new, coef_1, log_ratio, advantages, mask, reinforce_weight=None, importance=None):
    """Per-token policy loss of objective.loss_type; importance is the rollout IS weight: VESPO reads it, REINFORCE weights by it, others multiply."""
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
    """StableReinforce's per-token KL(sampler || policy), k1 or k3; sampler None is the policy itself, and unscored or masked tokens add nothing."""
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


def entropy_terms(objective, entropies, mask, weights=None, keep=None, *, coefficient=None):
    """(policy-term mask or None, bonus): -entropy_coef times the mean entropy of the policy-term tokens; rollout-rejected tokens (not keep) leave it."""
    if weights is not None:
        mask = mask * (weights > 0)[:, None]
    entropy_mask = None
    if objective.top_entropy_quantile < 1.0:
        entropy_mask = high_entropy_mask(mx.stop_gradient(entropies), mask, objective.top_entropy_quantile)
        mask = mask * entropy_mask
    if coefficient is None:
        if objective.entropy_coef == 0.0:
            return entropy_mask, _scalar(0.0)
        coefficient = objective.entropy_coef
    kept = mask if keep is None else mask * keep
    return entropy_mask, -coefficient * (entropies * kept).sum() / mx.maximum(
        (kept if objective.rollout_rs_retained else mask).sum(), _scalar(1.0))


@dataclass
class AdaptiveEntropy:
    coefficient: float
    last_entropy: float | None = None

    def bonus(self, args):
        return self.coefficient if self.last_entropy is not None and self.last_entropy <= args.entropy_target else 0.0

    def update(self, args, totals):
        total, tokens = totals.tolist()
        self.last_entropy = total / max(tokens, 1)
        if self.last_entropy <= args.entropy_target:
            self.coefficient = min(self.coefficient + args.entropy_coef_delta, args.entropy_coef_max)
        else:
            self.coefficient = max(self.coefficient - args.entropy_coef_delta, args.entropy_coef_min)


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
        raise ValueError(
            "Unsloth: UNSLOTH_GRPO_ROLLOUT_RS needs UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD, for example 0.95_1.05 for seq_mean_k1. "
            "k1 limits the ratio vLLM / trainer, so limits for trainer / vLLM like 0.99_1.001 become 0.999_1.0101 here. "
            "k2 and k3 take one upper limit on the divergence, for example 0.001 for seq_mean_k3."
        )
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
    """k3 of the clamped reference log ratio, times the policy's token ratio under bias correction, capped per UNSLOTH_GRPO_KL_CAP."""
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


GRPO_SCALE_REWARDS = ("group", "batch", "none")

# Per micro-step values, averaged over the log window; the loss type's own follow.
GRPO_BASE_METRICS = ("kl", "completion_length")
GRPO_LOSS_METRICS = (*GRPO_BASE_METRICS, *CLIP_METRICS)


@dataclass(frozen=True)
class GRPOObjective:
    loss_type: str = "dapo"
    beta: float = 0.001
    epsilon: float = 0.2
    epsilon_high: float | None = None
    delta: float | None = None
    importance_sampling_level: str = "token"
    temperature: float = 1.0
    max_completion_length: int = 256
    sapo_temperature_pos: float = 1.0
    sapo_temperature_neg: float = 1.05
    vespo_k_pos: float = 2.0
    vespo_lambda_pos: float = 3.0
    vespo_k_neg: float = 3.0
    vespo_lambda_neg: float = 2.0
    sampler_kl_coef: float = 0.0
    sampler_kl_estimator: str = "k1"
    top_entropy_quantile: float = 1.0
    entropy_coef: float = 0.0
    rollout_logps_as_old: bool = False
    importance_sampling_correction: bool = False
    rollout_metrics: bool = True
    rollout_metrics_all_rows: bool = False  # also over micro-steps without an advantage
    vllm_importance_sampling_mode: str = "token_truncate"
    vllm_importance_sampling_clip_min: float | None = 0.0
    vllm_importance_sampling_clip_max: float | None = 2.0
    score_centering: int = 0
    use_bias_correction_kl: bool = False
    off_policy_mask_threshold: float | None = None
    rollout_rs: tuple | None = None
    rollout_rs_retained: bool = False  # token means divide by the tokens rollout_rs keeps
    kl_cap: str = "clamp"
    truncated_support: "GRPOSampling | None" = None
    use_adaptive_entropy: bool = False

    @property
    def measures_rollout(self):
        return self.rollout_logps_as_old or self.importance_sampling_correction

    @property
    def scores_entropy(self):
        return self.use_adaptive_entropy or self.top_entropy_quantile < 1.0 or self.entropy_coef != 0.0

    def __post_init__(self):
        if self.loss_type not in GRPO_LOSS_TYPES:
            raise ValueError(
                f"Unsloth MLX GRPO: loss_type={self.loss_type!r} is not one of "
                f"{', '.join(GRPO_LOSS_TYPES)}, the loss types CUDA Unsloth supports."
            )
        if self.importance_sampling_level not in ("token", "sequence"):
            raise ValueError(
                "Unsloth MLX GRPO: importance_sampling_level must be 'token' or "
                f"'sequence', got {self.importance_sampling_level!r}."
            )
        if self.epsilon_high is None:
            object.__setattr__(self, "epsilon_high", self.epsilon)
        if self.sampler_kl_estimator not in ("k1", "k3"):
            raise ValueError(
                "Unsloth MLX GRPO: unsloth_sampler_kl_estimator must be 'k1' or 'k3', "
                f"not {self.sampler_kl_estimator!r}."
            )
        if not 0.0 <= self.sampler_kl_coef < math.inf:
            raise ValueError(
                f"Unsloth MLX GRPO: unsloth_sampler_kl_coef must be a finite float >= 0, not {self.sampler_kl_coef!r}."
            )
        if self.kl_cap not in KL_CAPS:
            raise ValueError(f"Unsloth MLX GRPO: UNSLOTH_GRPO_KL_CAP must be 'clamp', 'linear' or 'none', not {self.kl_cap!r}.")
        if not 0.0 <= self.top_entropy_quantile <= 1.0:
            raise ValueError(
                f"Unsloth MLX GRPO: top_entropy_quantile must be in [0, 1], not {self.top_entropy_quantile!r}."
            )
        if self.reads_importance_sampling:
            mode, low, high = (self.vllm_importance_sampling_mode, self.vllm_importance_sampling_clip_min,
                               self.vllm_importance_sampling_clip_max)
            if mode not in IMPORTANCE_SAMPLING_MODES:
                raise ValueError(f"Unsloth MLX GRPO: unknown vLLM importance sampling mode {mode!r}.")
            if low is not None and high is not None and low >= high:
                raise ValueError(f"Unsloth MLX GRPO: the importance sampling clip bounds ({low}, {high}) must increase.")
            if low is None and high is None and mode.endswith("_truncate"):
                raise ValueError(f"Unsloth MLX GRPO: {mode} needs an importance sampling clip bound.")
            if self.importance_sampling_correction and self.loss_type == "vespo" and not mode.startswith("token_"):
                raise ValueError(
                    "Unsloth MLX GRPO: VESPO loss requires vllm_importance_sampling_mode to be 'token_truncate' or "
                    f"'token_mask', as on CUDA Unsloth. Got: {mode}."
                )

    @property
    def reads_importance_sampling(self):
        return self.importance_sampling_correction or (self.rollout_logps_as_old and self.loss_type == "reinforce")


def _is_conversational_prompt(prompt):
    return (
        isinstance(prompt, list) and bool(prompt)
        and isinstance(prompt[0], dict) and "role" in prompt[0] and "content" in prompt[0]
    )


class _VLLMRollout:
    """vLLM retains the stop token. Both string and token stops below the cap are deliberate."""

    finish_reason = None

    def __init__(self, completion, eos_id=None, limit=0, head=None):
        ids = list(completion.token_ids)
        eos = _eos_ids(eos_id)
        self.token_ids = ids[:next((i + 1 for i, token in enumerate(ids) if token in eos), len(ids))]
        # Or the engine's own context, or a request it gave up on.
        self.capped = len(ids) >= limit or getattr(completion, "finish_reason", "stop") != "stop"
        if head is not None:  # per token: the sampled one, then the top-k
            rows = lambda values, kind: mx.array(np.array(values, kind).reshape(-1, head + 1)[:len(self.token_ids)])  # noqa: E731
            ids, logps = rows(completion.logprobs.token_ids, np.int32), rows(completion.logprobs.logprobs, np.float32)
            self.logprob_array, self.logprob_head = logps[:, 0], (ids[:, 1:], logps[:, 1:])


# GRPOConfig owns these, so vllm_sampling_params never overrides them (CUDA Unsloth's rule).
_VLLM_CONFIG_OWNED = ("seed", "n", "temperature", "max_tokens", "logprobs")
_VLLM_FILTERS = ("top_p", "top_k", "min_p", "repetition_penalty")
# vLLM applies these before top-k / top-p / min-p, and the trainer replays none of them.
_VLLM_UNREPLAYED = ("presence_penalty", "frequency_penalty", "logit_bias", "min_tokens", "bad_words", "allowed_token_ids",
                    "logits_processors", "structured_outputs")


def _eos_ids(value):
    if value is None:
        return ()
    return (int(value),) if isinstance(value, (int, np.integer)) else tuple(value)


def grpo_vllm_bans_tokens(config):
    """Whether rollout log-probs may be normalised over an allowed-token set: any unreplayed option but the penalties; vllm-metal reports none."""
    user = _vllm_overrides(config.vllm_sampling_params)
    return any(user.get(name) for name in _VLLM_UNREPLAYED[2:])


def _vllm_overrides(vllm_sampling_params):
    """The fields a SamplingParams sets (``_set_kwargs``, else what differs from vLLM's defaults) but GRPOConfig's."""
    if vllm_sampling_params is None:
        return {}
    kind = type(vllm_sampling_params)
    names = inspect.signature(kind).parameters
    overrides = getattr(vllm_sampling_params, "_set_kwargs", None)
    if overrides is None:
        default = kind()
        overrides = {
            name: getattr(vllm_sampling_params, name) for name in names
            if not name.startswith("_") and hasattr(vllm_sampling_params, name)
            and getattr(vllm_sampling_params, name) != getattr(default, name, None)
        }
    return {name: value for name, value in overrides.items() if name in names and name not in _VLLM_CONFIG_OWNED}


def vllm_rollout_params(sampling, eos_id, vllm_sampling_params=None, *, captures=False):
    """SamplingParams kwargs for GRPO rollouts: the config's sampling, then _vllm_overrides; captures owns the log-prob format."""
    params = dict(
        temperature=sampling.temperature, top_p=sampling.top_p, top_k=sampling.top_k or -1,
        min_p=sampling.min_p or 0.0, repetition_penalty=sampling.repetition_penalty,
    )
    overrides = _vllm_overrides(vllm_sampling_params)
    if sampling.min_p_first:  # grpo_sampling merged these already
        overrides = {name: value for name, value in overrides.items() if name not in _VLLM_FILTERS}
    params.update(overrides)
    if captures:
        params.pop("flat_logprobs", None)
        if params.pop("logprob_token_ids", None):
            warnings.warn(
                "Unsloth MLX GRPO: ignoring vllm_sampling_params.logprob_token_ids, which would replace the rollout "
                "log-probs the loss reads.", stacklevel=2,
            )
    # vLLM still honors explicit stop_token_ids under ignore_eos.
    eos = () if params.get("ignore_eos") else _eos_ids(eos_id)
    params["stop_token_ids"] = list(dict.fromkeys((*eos, *(params.get("stop_token_ids") or ()))))
    if params["top_p"] == 0:
        params.update(temperature=0.0, top_p=1.0, top_k=1)
    return params


def cut_completion(token_ids, finish_reason, *, eos_id, pad_id, stop_id=None, whole=False):
    """Native generation omits the stop token; vLLM returns the whole sampled sequence."""
    eos = _eos_ids(eos_id)
    ids = []
    for token in token_ids:
        ids.append(int(token))
        if not whole and ids[-1] in eos:
            break
    else:
        if finish_reason == "stop" and eos:
            ids.append(int(eos[0] if stop_id is None else stop_id))
    truncated = not ids or ids[-1] not in (*eos, pad_id)
    return ids, truncated


def chat_template_end_of_turn_id(processor, tokenizer, chat_template_kwargs=None):
    renders = callable(getattr(processor, "apply_chat_template", None))
    plain = [{"role": "user", "content": "dummy"}, {"role": "assistant", "content": "dummy reply"}]
    parts = [{**message, "content": [{"type": "text", "text": message["content"]}]} for message in plain]
    render = lambda turns, opened: (processor if renders else tokenizer).apply_chat_template(  # noqa: E731
        turns, tokenize=False, **{**(chat_template_kwargs or {}), "add_generation_prompt": opened})

    def last_token(text):
        ids = [int(token) for token in encode_mlx_text(tokenizer, text, add_special_tokens=False)]
        return next((token for token in reversed(ids) if tokenizer.decode([token]).strip()), None)

    for messages in (parts, plain) if renders else (plain,):  # Phi-3-vision's template takes only strings
        try:
            text = render(messages, False)
            token = last_token(text[text.rindex("dummy reply") + len("dummy reply"):])
            # A token that also opens a turn (Llama 3, ERNIE 4.5 Thinking) ends no turn.
            opener = last_token(render(messages[:1], True))
            return token if token != opener and token in set(tokenizer.get_added_vocab().values()) else None
        except Exception:
            continue
    return None


def reward_prompts_and_completions(prompts, completion_texts):
    """As in TRL, a prompt's trailing assistant turn becomes the opening of the completion."""
    reward_prompts, completions = [], []
    for prompt, text in zip(prompts, completion_texts):
        if not _is_conversational_prompt(prompt):
            reward_prompts.append(prompt)
            completions.append(text)
            continue
        prompt = copy.deepcopy(prompt)
        bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
        if isinstance(bootstrap, list):  # an image prompt's text parts; TRL 0.24 fails concatenating them
            bootstrap = "".join(
                part if isinstance(part, str) else part.get("text", "")
                for part in bootstrap if isinstance(part, str) or part.get("type") == "text"
            )
        reward_prompts.append(prompt)
        completions.append([{"role": "assistant", "content": bootstrap + text}])
    return reward_prompts, completions


def reward_function_name(reward_func):
    return getattr(reward_func, "__name__", type(reward_func).__name__)


_REWARD_LOOP, _REWARD_LOOP_LOCK = None, threading.Lock()


def _run_reward_coroutines(coroutines):
    """Await coroutines together on a daemon event loop, since the caller may be inside one (a notebook)."""
    global _REWARD_LOOP
    with _REWARD_LOOP_LOCK:
        if _REWARD_LOOP is None:
            _REWARD_LOOP = asyncio.new_event_loop()
            threading.Thread(target=_REWARD_LOOP.run_forever, name="UnslothMLXRewardLoop", daemon=True).start()

    async def gather():
        return await asyncio.gather(*coroutines)
    return asyncio.run_coroutine_threadsafe(gather(), _REWARD_LOOP).result()


def _is_async_callable(func):
    while isinstance(func, functools.partial):  # iscoroutinefunction unwraps partial, not an async __call__
        func = func.func
    return inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(getattr(func, "__call__", None))


def _reward_callbacks(func, callbacks):
    if not callbacks:
        return {}
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return callbacks
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return callbacks
    return {key: value for key, value in callbacks.items() if key in parameters}


def calculate_rewards(
    reward_funcs, rows, *, prompts, completions, completion_ids, trainer_state,
    log_extra=None, log_metric=None,
):
    """(len(rows), len(reward_funcs)) float32 rewards, NaN where a function returned None; functions are called as TRL calls them."""
    rewards = np.full((len(rows), len(reward_funcs)), np.nan, dtype=np.float32)
    if not reward_funcs:
        return rewards
    columns = dict.fromkeys(
        key for row in rows for key in row if key not in ("prompt", "completion", "completion_ids")
    )
    kwargs = {key: [row.get(key) for row in rows] for key in columns}
    kwargs["trainer_state"] = trainer_state
    logging = {name: value for name, value in (("log_extra", log_extra), ("log_metric", log_metric)) if value}
    call = dict(prompts=prompts, completions=completions, completion_ids=completion_ids, **kwargs)
    calls = [{**call, **_reward_callbacks(func, logging)} for func in reward_funcs]

    def store(index, output):
        output = list(output)
        if len(output) != len(rows):
            raise ValueError(
                f"Unsloth MLX GRPO: reward function "
                f"{reward_function_name(reward_funcs[index])!r} returned {len(output)} "
                f"rewards for {len(rows)} completions."
            )
        rewards[:, index] = [np.nan if value is None else value for value in output]

    async def score(index):
        store(index, await reward_funcs[index](**calls[index]))

    pending = []
    for index, func in enumerate(reward_funcs):
        if _is_async_callable(func):
            pending.append(index)
        else:  # store now: a later sync call may overwrite the buffer returned here
            store(index, func(**calls[index]))
    if pending:
        _run_reward_coroutines([score(index) for index in pending])
    for row in np.flatnonzero(np.isnan(rewards).all(axis=1)):
        details = {key: values[row] for key, values in kwargs.items() if key != "trainer_state"}
        warnings.warn(
            "Unsloth MLX GRPO: every reward function returned None for the "
            f"completion with {details}; it gets no advantage.",
            stacklevel=2,
        )
    return rewards


def weighted_rewards(rewards_per_func, reward_weights):
    rewards = np.nansum(
        rewards_per_func * np.asarray(reward_weights, dtype=np.float32)[None, :], axis=1,
    ).astype(np.float32)
    rewards[np.isnan(rewards_per_func).all(axis=1)] = np.nan
    return rewards


def scored_mean(values):
    values = np.asarray(values)
    scored = values[~np.isnan(values)]
    return float(np.mean(scored)) if scored.size else math.nan


def group_statistics(groups):
    """Constant rows take their exact value, not a mean with rounding residue: residue over 1e-4 would become a real advantage."""
    if groups.shape[1] == 1:
        return groups[:, 0], np.zeros(len(groups), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, std = np.nanmean(groups, axis=1), np.nanstd(groups, axis=1, ddof=1)
        low = np.nanmin(groups, axis=1)
        constant = low == np.nanmax(groups, axis=1)
    return np.where(constant, low, mean), np.where(constant & ~np.isnan(std), np.float32(0), std)


def group_advantages(rewards_per_func, reward_weights, num_generations, scale_rewards):
    """As in TRL 1.6+, an unscored completion stays out and gets no advantage."""
    if not rewards_per_func.shape[1]:
        return np.zeros(len(rewards_per_func), dtype=np.float32), {}
    rewards = weighted_rewards(rewards_per_func, reward_weights)
    mean, std = (np.repeat(value, num_generations) for value in group_statistics(rewards.reshape(-1, num_generations)))
    if scale_rewards == "batch":
        std = np.full_like(rewards, group_statistics(rewards[None])[1][0])
    elif scale_rewards not in ("group", "none"):
        raise ValueError(
            f"Unsloth MLX GRPO: scale_rewards must be one of "
            f"{', '.join(GRPO_SCALE_REWARDS)}, got {scale_rewards!r}."
        )
    advantages = rewards - mean
    if scale_rewards != "none":
        advantages = advantages / (std + np.float32(1e-4))
    return np.nan_to_num(advantages, nan=0.0), {
        "reward": scored_mean(rewards),
        "reward_std": scored_mean(std),
        "frac_reward_zero_std": float(np.isclose(std, 0.0, rtol=1e-5, atol=1e-8).mean()),
    }


def scalerl_sample_weights(rewards, num_generations, lengths, exclude, prompt_level):
    """ScaleRL weights: exclude drops zero-variance groups from both the loss and the token count."""
    groups = rewards.reshape(-1, num_generations)
    # Also drops a NaN std: with fewer than two scored completions the group has no advantage to train on.
    keep = group_statistics(groups)[1] > 1e-8 if exclude else np.ones(len(groups), dtype=bool)
    rows = np.repeat(keep, num_generations).astype(np.float64)
    tokens = (lengths * rows).reshape(-1, num_generations).sum(axis=1)
    if prompt_level:
        # As CUDA: groups with no loss tokens are not averaged in.
        scored = tokens > 0
        weights = np.repeat(scored / np.maximum(tokens, 1.0), num_generations) / max(int(scored.sum()), 1)
    else:
        weights = rows / max(float(tokens.sum()), 1.0)
    return weights.astype(np.float32), float(1.0 - keep.mean())


def completion_logps(model, batch, temperature, entropy=None, head=None, support=None):
    """Per-token log-probs of the batch's ids after the first, at the sampling temperature as TRL scores them; entropy True / False
    also returns token entropies, with / without a gradient; head pairs them with full-vocabulary log-probs; support scores its kept set."""
    logits = _preference_logits(model, batch).astype(mx.float32)
    if temperature != 1.0:
        logits = logits / temperature
    targets = _preference_ids(batch)[:, 1:]
    # An image placeholder may lie outside the head (Mllama's) or be negative (Phi-3 Vision); none is scored.
    targets = mx.where((targets >= 0) & (targets < logits.shape[-1]), targets, 0)
    if support is None:
        logps = -nn.losses.cross_entropy(logits, targets, reduction="none").reshape(targets.shape)
    else:
        logps = kept_set_logps(logits, targets, support)
    scored = logps if entropy is None else (logps, token_entropies(logits if entropy else mx.stop_gradient(logits)))
    if head is None:
        return scored
    at_head = mx.take_along_axis(logits, mx.maximum(head, 0), axis=-1)
    return scored, at_head - mx.logsumexp(logits, axis=-1, keepdims=True)


def kept_set_logps(logits, targets, support):
    """Log-probs of targets renormalised over support's kept set of the detached logits, the target always kept; a tied
    target top-p's sort dropped replaces a kept boundary token, so the set keeps its size (CUDA's _truncated_support_keep)."""
    detached, index, vocab = mx.stop_gradient(logits), targets[..., None], mx.arange(logits.shape[-1])
    keep, selected = hf_logits_filter(support, detached) > -mx.inf, mx.take_along_axis(detached, index, axis=-1)
    smallest = mx.min(mx.where(keep, detached, mx.inf), axis=-1, keepdims=True)
    tied = ~mx.take_along_axis(keep, index, axis=-1) & (selected == smallest)
    boundary = vocab == mx.argmax((keep & (detached == smallest)).astype(mx.int32), axis=-1, keepdims=True)
    keep = (keep & ~(boundary & tied)) | (vocab == index)
    kept = mx.where(keep, logits, -mx.inf)
    return mx.take_along_axis(logits, index, axis=-1)[..., 0] - mx.logsumexp(kept, axis=-1)


def _shared_prefix_hidden(model, batch, prefix):
    """Hidden states are zero over the prefix, which runs once per group of consecutive rows."""
    from .utils import _forward_text_hidden_states, _get_text_backbone, _prefix_cache, _vlm_hidden_states

    backbone = _get_text_backbone(model)
    ids = _preference_ids(batch)
    groups, shared = _preference_ids(prefix).shape
    recorded = _prefix_cache(backbone)
    if isinstance(prefix, Mapping):
        _vlm_hidden_states(model, prefix, cache=recorded)
    else:
        backbone(prefix, cache=recorded)
    extended = _prefix_cache(backbone, recorded, ids.shape[0] // groups, interleaved=True)
    positions = {}
    if isinstance(prefix, Mapping) and prefix.get("_unsloth_collated_position_ids"):
        # The suffix is text, so MRoPE continues past the prompt's largest position on all axes, the image's included.
        start = prefix["position_ids"].max(axis=-1, keepdims=True).max(axis=0, keepdims=True) + 1
        steps = mx.repeat(start, ids.shape[0] // groups, axis=1) + mx.arange(ids.shape[1] - 1 - shared)
        positions["position_ids"] = mx.broadcast_to(steps, (prefix["position_ids"].shape[0], *steps.shape[1:]))
    hidden = _forward_text_hidden_states(model, ids[:, shared:-1], cache=extended, **positions)
    return mx.concatenate([mx.zeros((ids.shape[0], shared, hidden.shape[-1]), hidden.dtype), hidden], axis=1)


def grpo_logps(temperature, scorer=None, *, differentiated, entropy=None, support=None):
    """(model, batch, lengths, indices=None, prefix=None) -> log-probs: the logits path, or scorer's runtime CCE over indices;
    differentiated=False keeps the scorer on its loss-only kernel; support (logits path only) scores its kept set."""
    if scorer is None:
        return lambda model, batch, _lengths, _indices=None, _prefix=None, head=None: completion_logps(
            model, batch, temperature, entropy, head, support,
        )

    def logps(model, batch, lengths, indices=None, prefix=None):
        supervised = _response_mask(_preference_ids(batch)[:, 1:], lengths) > 0
        shared = {} if prefix is None else {"hidden": _shared_prefix_hidden(model, batch, prefix)}
        return -scorer(model, batch, supervised, indices, logit_sums=False, differentiated=differentiated, **shared)[0]

    return logps


def grpo_cce_capacity(rows, width, min_prompt, max_completion):
    """Most completion positions a micro-batch at width holds, rounded up to 256 (a pure function of the shape, so no new compile key); None when that saves nothing."""
    count = rows * max(0, min(width - min_prompt, max_completion))
    capacity = max(256, -(-count // 256) * 256)
    return capacity if capacity < rows * (width - 1) else None


def grpo_cce_indices(lengths, width, capacity):
    """Flat ``rows * (width - 1)`` positions predicting completion tokens, padded with -1."""
    selected = [
        row * (width - 1) + step - 1
        for row, (prompt, end) in enumerate(lengths) for step in range(max(1, int(prompt)), int(end))
    ]
    indices = np.full(capacity, -1, dtype=np.int32)
    indices[:len(selected)] = selected
    return indices


def _scored_as_step(logps, step_compiled):
    """Score as the training step's forward, which MLX runs differently under its trace."""

    toggles, compiled, failed = {}, {}, []

    def traced(model, batch, lengths, indices=None, prefix=None):
        if step_compiled() and not failed:
            # A trace keeps the Python numbers it read, such as adapter scales, so each model and setting gets its own.
            if id(model) not in toggles:
                toggles[id(model)] = [
                    (module, name) for _, module in model.named_modules()
                    for name in ("scale", "_neftune_noise_enabled")
                    if isinstance(getattr(module, name, None), (bool, int, float))
                ]
            key = (id(model), *(getattr(module, name) for module, name in toggles[id(model)]))
            rng = _mlx_rng_key()
            try:
                if key not in compiled:
                    run = lambda batch, lengths, indices, prefix: mx.value_and_grad(
                        lambda anchor: (anchor, logps(model, batch, lengths, indices, prefix)))(mx.array(0.0))[0][1]
                    compiled[key] = reads_batch_rows(model, compile_step(
                        run, model, inputs=[live_state(model), mx.random.state], outputs=[mx.random.state]))
                return compiled[key](batch, lengths, indices, prefix)
            except Exception as error:
                # Scoring runs while a batch is fetched, outside the step's compile fallback: score eagerly instead.
                failed.append(error)
                _restore_mlx_rng_key(rng)
                warnings.warn(f"Unsloth: compiling GRPO scoring failed ({error}); scoring eagerly.", RuntimeWarning)
        run = lambda: (mx.array(0.0), logps(model, batch, lengths, indices, prefix))
        return nn.value_and_grad(model, run)()[0][1]

    return traced


def _masked_mean(values, mask):
    if values.shape[1] == 1 and mask.shape[1] != 1:
        return values.mean()
    return (values * mask).sum() / mx.maximum(mask.sum(), mx.array(1.0))


def _per_token(advantages):
    return advantages if advantages.ndim == 2 else advantages[:, None]


def grpo_rollout_rs_keep(objective, new, mask, old=None, sampling=None):
    """CUDA Unsloth's rollout rejection keep mask: on pi_theta / pi_rollout under the bypass, else pi_old / sampler."""
    if objective.rollout_rs is None:
        return None
    new = mx.stop_gradient(new)
    if isinstance(old, tuple):
        old = mx.where(old[1], old[0], new)
    if objective.rollout_logps_as_old and old is not None:  # an unscored rollout token takes ratio 1
        log_ratio = mx.where(mx.isfinite(old), new - old, mx.array(0.0, mx.float32))
    elif objective.importance_sampling_correction and sampling is not None:
        log_ratio = (new if old is None else old) - sampling
    else:
        return None
    return rollout_rs_keep(log_ratio, mask, objective.rollout_rs)


def grpo_terms(
    objective, new, advantages, mask, *, old=None, ref=None, sampling=None, entropy_mask=None, correction=None,
    rs_keep=None,
):
    """Unsloth's ``grpo_compute_loss`` per-token loss, KL, importance weight and rollout diagnostics; sampling holds the sampler's own log-probs."""
    keep = mask > 0
    zero = mx.array(0.0, mx.float32)
    new = mx.where(keep, new, zero)
    if isinstance(old, tuple):  # old log-probs not yet known are the step's own: no update separates them
        old = mx.where(old[1], old[0], mx.stop_gradient(new))
    old = None if old is None else mx.where(keep, old, zero)
    ref = None if ref is None else mx.where(keep, ref, zero)
    advantages = _per_token(advantages)
    token_log_ratio = log_ratio = new - (mx.stop_gradient(new) if old is None else old)
    bypass = objective.rollout_logps_as_old and old is not None
    if bypass:  # pi_theta / pi_rollout can pass float32 exp's range
        # A token the rollout left unscored takes ratio 1 and is left out of the sampler KL and the metrics, as CUDA.
        unscored = ~mx.isfinite(old)
        old = mx.where(unscored, mx.stop_gradient(new), old)
        marked = mx.where(unscored, mx.array(math.nan, mx.float32), old)
        token_log_ratio = log_ratio = clamp(new - old, -20.0, 20.0)
    ratio_mask = mask
    if rs_keep is not None:  # a rejected token leaves the ratio, and a sequence ratio's mean
        token_log_ratio = log_ratio = mx.where(rs_keep, log_ratio, zero)
        ratio_mask = mask * rs_keep
    if objective.importance_sampling_level == "sequence":
        log_ratio = ((log_ratio * ratio_mask).sum(-1) / mx.maximum(ratio_mask.sum(-1), mx.array(1.0)))[:, None]
        if advantages.shape[1] > 1 and objective.loss_type in CLIPPED_LOSS_TYPES:
            # GSPO-token: clip the sequence ratio but differentiate each token locally.
            log_ratio = mx.stop_gradient(log_ratio) + (token_log_ratio - mx.stop_gradient(token_log_ratio))
    if old is None or bypass:
        coef_1 = mx.exp(log_ratio)
    else:
        # MLX CPU exp can overflow at 88.37, before the last finite fp32 ratio.
        limit = 88.72283172607422
        bounded = mx.where(log_ratio > limit, limit, log_ratio)
        large = bounded > 88.0
        coef_1 = mx.exp(mx.where(large, bounded - 1.0, bounded)) * mx.where(large, math.e, 1.0)
    weights = lambda log_ratio: importance_weights(  # noqa: E731
        log_ratio, mask, objective.vllm_importance_sampling_mode,
        objective.vllm_importance_sampling_clip_min, objective.vllm_importance_sampling_clip_max,
    )
    reinforce_weight = importance = None
    if bypass and objective.loss_type == "reinforce":
        reinforce_weight = weights(mx.stop_gradient(new) - old)
    elif objective.importance_sampling_correction and sampling is not None and not bypass:
        importance = weights((mx.stop_gradient(new) if old is None else old) - sampling)
        if rs_keep is not None:
            importance = mx.where(rs_keep, importance, zero)
    per_token = policy_term(
        objective, new, coef_1, token_log_ratio, advantages, ratio_mask, reinforce_weight, importance,
    )
    # Only the policy loss needs the expanded ratio, not rollout diagnostics.
    if objective.importance_sampling_level == "sequence":
        coef_1 = coef_1[:, :1]
    rollout = None
    if importance is not None:
        rollout = (mx.stop_gradient(new) if old is None else old, sampling, importance, dict(
            clip_min=objective.vllm_importance_sampling_clip_min, clip_max=objective.vllm_importance_sampling_clip_max,
        ))
    elif bypass and coef_1.shape == mask.shape:  # as CUDA: none for a sequence ratio
        ratio = mx.stop_gradient(coef_1) if rs_keep is None else mx.where(rs_keep, mx.stop_gradient(coef_1), zero)
        rollout = (mx.stop_gradient(new) - marked, mx.zeros_like(old), ratio, dict(
            logps=False, buckets=(mx.stop_gradient(new), marked), scored=keep & ~unscored,
        ))
    if correction is not None:  # after the IS weight: a token it rejects keeps its centering term
        per_token = per_token + advantages * correction
    if entropy_mask is not None:
        per_token = per_token * entropy_mask
    if objective.off_policy_mask_threshold is not None:  # TRL's get_off_policy_mask: NaN carries no evidence
        behaviour = marked if bypass else sampling if sampling is not None else old if old is not None else new
        gap = mx.stop_gradient(behaviour - new)
        gap = mx.where(keep & ~mx.isnan(gap), gap, zero).sum(-1, keepdims=True) / mx.maximum(mask.sum(-1, keepdims=True), mx.array(1.0))
        per_token = per_token * ((advantages >= 0) | (gap <= objective.off_policy_mask_threshold))
    if objective.beta != 0.0:
        log_ratio = clamp(ref - new, -20.0, 20.0)
        ratio = None
        if objective.use_bias_correction_kl:
            sequence = objective.importance_sampling_level == "sequence"
            ratio = mx.exp(clamp(token_log_ratio, -20.0, 20.0)) if sequence else coef_1
        kl = reference_kl(objective, log_ratio, ratio)
        per_token = per_token + objective.beta * kl
    else:
        kl = mx.zeros((new.shape[0], 1) if coef_1.shape[1] == 1 else new.shape, mx.float32)
    if objective.sampler_kl_coef != 0.0:
        # Not IS-weighted: the tokens were drawn from the sampler (pi_old, or the policy, without its log-probs).
        per_token = per_token + objective.sampler_kl_coef * sampler_kl(
            objective, new, marked if bypass else old if sampling is None else sampling, mask,
        )
    if rs_keep is not None:
        per_token = mx.where(rs_keep, per_token, zero)
        kl = mx.where(rs_keep, kl, zero) if objective.beta != 0.0 else kl
    return per_token, kl, coef_1, rollout


def _reduce(objective, per_token, mask, normalizers, weights=None, keep=None):
    """k times Unsloth's micro-step loss, which the trainer averages where TRL sums; sample weights replace the normalizer."""
    masked = per_token * mask
    if weights is not None:
        return normalizers[0] * (masked * weights[:, None]).sum()
    return reduce_policy_loss(objective, masked, mask * keep if keep is not None and objective.rollout_rs_retained else mask, normalizers)


def grpo_score_centering(objective, train_head, head, mask, bypass):
    """REINFORCE's score-centering term and sums against the sampler head; under the bypass the head takes the sampled token's IS rule, as CUDA Unsloth."""
    ids, sampler_head = head
    mode = "token_" + objective.vllm_importance_sampling_mode.rsplit("_", 1)[-1]
    low, high = objective.vllm_importance_sampling_clip_min, objective.vllm_importance_sampling_clip_max
    weight = (lambda log_ratio: importance_weights(log_ratio, 1.0, mode, low, high)) if bypass else mx.ones_like  # noqa: E731
    head_mask = (ids >= 0) & (mask > 0)[..., None]
    correction, q_mass, p_mass = score_centering_correction(train_head, sampler_head, head_mask, weight)
    return correction, score_centering_sums(correction, q_mass, p_mass, head_mask, mask)


def grpo_rollout_stats(objective, rollout, mask, entropies=None):
    if rollout is None:
        return mx.zeros((ROLLOUT_MISMATCH_SUMS + ROLLOUT_RATIO_SUMS,)), mx.full((ROLLOUT_EXTREMES,), -math.inf)
    old, sampling, weights, options = rollout
    by_row = not objective.rollout_logps_as_old and not objective.vllm_importance_sampling_mode.startswith("token_")
    return mx.concatenate([
        rollout_mismatch_sums(old, sampling, mask, weights, entropies=entropies, **options),
        rollout_ratio_sums(old, sampling, mask, weights, by_row),
    ]), rollout_extremes(old, sampling, mask, weights, options.get("logps", True))


def grpo_stats(objective, kl, coef_1, advantages, mask, entropies=None):
    """Metric values over the loss's own mask: a truncated row TRL masked counts no tokens."""
    rows = mask.sum(-1)
    mean_kl = (kl * mask).sum() / mx.maximum(mask.sum(), mx.array(1.0))
    values = [
        mean_kl,
        rows.mean(),
        *loss_metric_values(objective, coef_1, _per_token(advantages), mask, _masked_mean),
        *(() if entropies is None else ((entropies * mask).sum() / mx.maximum(mask.sum(), mx.array(1.0)),)),
        mx.array(1.0, mx.float32),
    ]
    return mx.stop_gradient(mx.stack([value.astype(mx.float32) for value in values]))


def grpo_metric_names(objective):
    return (*GRPO_BASE_METRICS, *loss_metric_names(objective), *(("entropy",) if objective.scores_entropy else ()))


def grpo_metric_values(summed, names=GRPO_LOSS_METRICS):
    count = summed[len(names)]
    values = {name: summed[index] / count for index, name in enumerate(names)}
    if "clip_ratio/low_mean" in values:
        # One process: TRL's min / max over gathered processes is the value itself.
        values["clip_ratio/low_min"] = values["clip_ratio/low_mean"]
        values["clip_ratio/high_max"] = values["clip_ratio/high_mean"]
    return values


def make_grpo_loss_fn(objective, *, scorer=None, report_logps=False, differentiated=True):
    """GRPO loss over a micro-batch; kept zeroes rows TRL masks as truncated; report_logps pairs the stats with the per-token log-probs."""
    adaptive = objective.use_adaptive_entropy
    entropy = (adaptive or objective.entropy_coef != 0.0) if objective.scores_entropy else None
    # These need the full logits.
    scorer = None if entropy is not None or objective.score_centering or objective.truncated_support else scorer
    if differentiated and objective.rollout_rs and not (objective.rollout_logps_as_old or objective.importance_sampling_correction):  # noqa: E501
        warnings.warn(
            "Unsloth MLX GRPO: UNSLOTH_GRPO_ROLLOUT_RS needs rollout log-probs, as pi_old (rollout_logprobs_as_old) or "
            "for importance sampling correction, and these rollouts record neither; it is ignored, as on CUDA Unsloth.",
            stacklevel=2,
        )
    logps = grpo_logps(
        objective.temperature, scorer, differentiated=differentiated, entropy=entropy, support=objective.truncated_support,
    )

    def loss_fn(
        model, batch, lengths, normalizers, advantages, kept, old=None, ref=None, cce_indices=None, weights=None,
        prefix=None, sampling=None, head=None,
    ):
        new, entropies = logps(model, batch, lengths, cce_indices, prefix, **({} if head is None else {"head": head[0]})), None
        if head is not None:
            new, train_head = new
        if entropy is not None:
            new, entropies = new
        mask = _response_mask(_preference_ids(batch)[:, 1:], lengths) * kept[:, None].astype(mx.float32)
        keep = grpo_rollout_rs_keep(objective, new, mask, old, sampling)
        entropy_mask, bonus = (None, 0.0) if entropies is None else entropy_terms(
            objective, entropies, mask, weights, keep, coefficient=normalizers[2] if adaptive else None,
        )
        correction = centering = None
        if head is not None:
            correction, centering = grpo_score_centering(objective, train_head, head, mask, bypass=objective.rollout_logps_as_old and old is not None)
        per_token, kl, coef_1, rollout = grpo_terms(
            objective, new, advantages, mask, old=old, ref=ref, sampling=sampling, entropy_mask=entropy_mask,
            correction=correction, rs_keep=keep,
        )
        if not differentiated and objective.rollout_rs_retained and keep is not None and objective.loss_type in TOKEN_NORMALIZED_LOSS_TYPES:
            # An eval batch is a whole generation. Reuse its mask rather than scoring the old policy again.
            normalizers = (normalizers[0], (mask * keep).sum())
        loss = _reduce(objective, per_token, mask, normalizers, weights, keep) + bonus
        stats = grpo_stats(objective, kl, coef_1, advantages, mask, entropies)
        if adaptive:
            active = mask if entropy_mask is None else mask * entropy_mask
            totals = mx.stack([(entropies * active).sum(), active.sum()])
            stats = mx.concatenate([stats, mx.stop_gradient(totals)])
        if objective.measures_rollout:  # summed sufficient statistics after the means' count, pooled before dividing
            sums, extremes = grpo_rollout_stats(objective, rollout, mask, entropies)
            stats = mx.concatenate([stats, sums])
        if objective.score_centering:
            stats = mx.concatenate([stats, mx.zeros((SCORE_CENTERING_SUMS,), mx.float32) if centering is None else centering])
        if objective.measures_rollout:
            stats = mx.concatenate([stats, extremes])
        return loss, mx.array(1, dtype=mx.int32), (stats, mx.stop_gradient(new)) if report_logps else stats

    names = grpo_metric_names(objective)
    loss_fn._unsloth_supervised_tokens = _supervised_tokens
    loss_fn._unsloth_preference_metrics = names
    mismatch_start = len(names) + 1 + 2 * adaptive
    mismatch_end = mismatch_start + ROLLOUT_MISMATCH_SUMS * objective.measures_rollout
    rollout_end = mismatch_end + ROLLOUT_RATIO_SUMS * objective.measures_rollout
    centering_end = rollout_end + SCORE_CENTERING_SUMS * bool(objective.score_centering)
    # The trailing fields pool by max.
    loss_fn._unsloth_preference_stats_max = ROLLOUT_EXTREMES * objective.measures_rollout
    loss_fn._unsloth_preference_stats_width = centering_end + loss_fn._unsloth_preference_stats_max

    def report(summed):
        values = {
            **grpo_metric_values(summed, names),
            **(rollout_mismatch_metrics(summed[mismatch_start:mismatch_end], summed[centering_end:])
               if objective.measures_rollout and objective.rollout_metrics else {}),
            **(rollout_ratio_metrics(summed[mismatch_end:rollout_end]) if objective.measures_rollout else {}),
            **(score_centering_metrics(summed[rollout_end:centering_end]) if objective.score_centering else {}),
        }
        if objective.beta == 0.0:
            del values["kl"]  # No reference model was scored: the KL sum only holds zeros.
        return values

    loss_fn._unsloth_preference_report = report
    loss_fn._unsloth_cce_compaction = bool(getattr(scorer, "compaction", False))
    loss_fn._unsloth_grpo_scorer = scorer
    if scorer is not None:
        loss_fn._unsloth_cce_backend = "runtime-cce"
    return loss_fn


def make_grpo_cce_loss_fn(model, objective, *, report_logps=False):
    """The GRPO loss scored through runtime CCE when the head allows it."""
    return make_grpo_loss_fn(objective, scorer=_make_preference_cce_scorer(
        model, temperature=objective.temperature,
    ), report_logps=report_logps)



def make_grpo_eval_fn(objective, *, scorer=None):
    """The GRPO loss of one eval batch, weighted by its rows as HF's ``eval_loss``."""
    loss_fn = make_grpo_loss_fn(objective, scorer=scorer, differentiated=False)

    def eval_fn(model, batch, *rest):
        loss, _, stats = loss_fn(model, batch, *rest)
        return loss, mx.array(_preference_ids(batch).shape[0], dtype=mx.int32), stats

    eval_fn.__dict__.update(loss_fn.__dict__)
    return eval_fn

_TEMPLATE_RESERVED_COLUMNS = frozenset((
    "prompt", "chosen", "rejected", "completion", "messages", "label",
    "images", "image", "videos", "video", "audios", "audio",
))


def _rollout_media_ids(processor, tokenizer, model_config, suppressed=()):
    suppressed = set(suppressed)
    config = _multimodal_config(model_config)
    vocab = _config_get(_config_get(config, "text_config") or config, "vocab_size")
    for source in (config, processor, tokenizer):
        suppressed.update(generate_module._media_token_ids(source))
        for key in ("img_context_token_id", "video_context_token_id", "sound_context_token_id", "audio_token_id", "audio_token_index"):
            token = _config_get(source, key)
            if token is not None:
                suppressed.add(int(token))
    suppressed.update(_get_vlm_audio_soft_token_ids(processor, config))
    return {token for token in suppressed if token >= 0 and (not vocab or token < vocab)}


def _grpo_images(row):
    """A row's images as TRL 0.24 reads them; an image cell may hold one image or a list, as Unsloth allows."""
    for key in ("images", "image"):
        cell = row.get(key)
        values = cell if isinstance(cell, (tuple, list)) else (cell,)
        images = tuple(item for item in values if item is not None)
        if images:
            return images
    return ()


def _grpo_has_media(item):
    row = {key: item.get(key) for key in ("prompt", "image", "images", "video", "videos", "audio", "audios")}
    return _row_has_images(row) or _raw_row_has_audio(row)


def _place_image_column(row, messages):
    # clear a placeholder that holds an image; an empty one keeps its resize options
    images = _grpo_images(row)
    if not images:
        return
    slots = (part for turn in messages for part in turn["content"] if part.get("type") == "image")
    for part, image in zip(slots, images, strict=True):
        if part.get("image") is not None:
            part.clear()
        part.update(type="image", image=image)
    row.pop("image", None)
    row.pop("images", None)


def _grpo_media(row, processor):
    images = _grpo_images(row)
    video = _prompt_has_part(row["prompt"], _VIDEO_PART_TYPES)
    image = _prompt_has_part(row["prompt"], ("image", "image_url", "input_image"))
    if video and (images or image) and not _supports_joint_media(processor):
        raise ValueError("Unsloth MLX GRPO: this model cannot encode both images and clips in one prompt.")
    clips = row.get("videos")
    if clips is None or isinstance(clips, (tuple, list)) and not clips:
        clips = row.get("video")
    if not video and _row_has_images({"video": clips}):
        raise ValueError("Unsloth MLX GRPO: include a video part in the prompt for each clip.")
    if not video and not image:
        return images, ()
    messages = _normalize_mlx_messages(row["prompt"], is_vlm=True) if _is_conversational_prompt(row["prompt"]) else []
    if image:
        from unsloth_zoo.vlm_tokens import image_places

        messages = _trl_multimodal_messages(messages, len(images), processor)
        for turn in messages:
            parts = []
            for part in turn["content"]:
                if part.get("type") == "text" and images:
                    count = image_places([{"content": part.get("text")}], _vlm_image_markers(processor))
                    parts.extend({"type": "image"} for _ in range(count or 0))
                parts.append(part)
            turn["content"] = parts
        if not images and any(
            part.get("type") == "image" and part.get("image") is None
            for turn in messages for part in turn["content"]
        ):
            raise ValueError("Unsloth: a prompt marks more images than its row provides.")
    item = {"video": clips, "images": list(images)}
    source = _bind_prompt_media(item, messages, "image", "video")
    if image:
        _place_image_column(source, messages)
    images, videos, video_kwargs = _extract_vlm_media(
        source, messages, None,
        size_factor=_vlm_size_factor(processor), clip_frames=_vlm_clip_frames(processor),
        default_video_fps=getattr(processor, "fps", None) or getattr(getattr(processor, "video_processor", None), "fps", None),
    )
    if not (images or videos) or videos and not video:
        raise ValueError("Unsloth MLX GRPO: place each image or video in the prompt with its matching media part.")
    rates = list(video_kwargs.get("fps") or ())
    return tuple(images), tuple(
        PromptVideo(frames, rates[i] if len(rates) == len(videos) else None) for i, frames in enumerate(videos)
    )


def _trl_multimodal_messages(messages, num_images, processor=None):
    """TRL 0.24's ``prepare_multimodal_messages``, on a copy."""
    structured = []
    from unsloth_zoo.vlm_tokens import image_places

    normalized = _normalize_mlx_messages(messages, is_vlm=True) if num_images else []
    placed_turns = [turn for turn in normalized if turn.get("role") != "tool"]
    placed = image_places(placed_turns, _vlm_image_markers(processor)) != 0
    if num_images and not placed:
        bare = [
            part.get("image") is None
            for turn in normalized if turn.get("role") == "tool" and isinstance(turn.get("content"), list)
            for part in turn["content"] if part.get("type") == "image"
        ]
        placed = any(bare) and not all(bare)
        num_images = max(0, num_images - sum(bare))
    for message in messages:
        message = dict(message)
        if message["role"] not in ("system", "user", "assistant", "tool"):
            raise ValueError(
                f"Unsloth MLX GRPO: invalid role in message: {message['role']}. "
                "Expected 'user', 'assistant', 'system', or 'tool'."
            )
        if isinstance(message.get("content"), str):
            message["content"] = [{"type": "text", "text": message["content"]}]
        if num_images and message["role"] == "user" and not placed:
            message["content"] = [{"type": "image"} for _ in range(num_images)] + list(message["content"])
            placed = True
        structured.append(message)
    return structured


def render_grpo_prompt(tokenizer, row, *, num_images=None, processor=None, chat_template_kwargs=None):
    prompt = row["prompt"]
    if not _is_conversational_prompt(prompt):
        if not isinstance(prompt, str):
            raise ValueError(
                "Unsloth MLX GRPO: a prompt must be a string or a list of chat messages."
            )
        return prompt
    if processor is None:
        _require_text_turns(prompt)
    renderer = tokenizer if processor is None else processor
    template = getattr(renderer, "chat_template", None)
    kwargs = {
        key: value for key, value in row.items()
        if isinstance(value, str) and key not in _TEMPLATE_RESERVED_COLUMNS
        and isinstance(template, str) and key in template
    }
    kwargs.update(chat_template_kwargs or {})
    if num_images is not None:
        prompt = _trl_multimodal_messages(prompt, num_images, processor)
    messages = _normalize_mlx_messages(prompt, is_vlm=processor is not None)
    role = messages[-1].get("role")
    if role == "user":
        mode = {"add_generation_prompt": True}
    elif role == "assistant":
        mode = {"continue_final_message": True}
    else:
        raise ValueError(
            "Unsloth MLX GRPO: a conversational prompt must end with a user or "
            "assistant message."
        )
    return _chat_template(
        renderer, messages, tools=None, kwargs=kwargs, is_vlm=processor is not None, **mode,
    )


def _encode_grpo_prompt(tokenizer, row, processor=None, vision=False, chat_template_kwargs=None):
    if vision:
        row = dict(row)
    images, videos = _grpo_media(row, processor) if vision else ((), ())
    row, audio = _prompt_audio(row, processor) if vision else (row, ())
    text = render_grpo_prompt(
        tokenizer, row, num_images=len(_grpo_images(row)) if vision else None, processor=processor,
        chat_template_kwargs=chat_template_kwargs,
    )
    images = (*images, *videos, *audio)
    return _encode_grpo_text(tokenizer, text, images, processor)


def _encode_grpo_text(tokenizer, text, images, processor):
    if not images:
        ids = encode_mlx_text(tokenizer, text, add_special_tokens=False)
        return tuple(int(token) for token in ids), text, images, None
    inputs = _prompt_inputs(processor, [text], [images])
    ids = tuple(int(token) for token in _as_numpy_vlm_field(inputs, "input_ids")[0])
    return ids, text, images, _generation_media(inputs)


def _grpo_vision_batch(processor, model_config, batch, lengths, media, image_token=None):
    """Image-less rows still form a dict since some vision models take no bare ids."""
    outputs = {"input_ids": batch}
    if media is not None and any(images for _, images in media):
        # Some processors (falcon, deepseek_vl_v2) left-pad whatever side is asked for.
        outputs = _prompt_inputs(
            processor, [text for text, _ in media], [images for _, images in media], model_config,
        )
        if "cross_attention_mask" in outputs:
            outputs["cross_attention_mask"] = _answer_cross_attention(
                outputs["cross_attention_mask"], outputs.get("attention_mask"), lengths, batch.shape[1],
            )
        outputs = _right_pad_vlm_rows(outputs, processor)
    ids = _as_numpy_vlm_field(outputs, "input_ids")
    width = batch.shape[1]
    if any(
        ids[row, :prompt_length].tolist() != batch[row, :prompt_length].tolist()
        for row, (prompt_length, _) in enumerate(lengths)
    ):
        raise ValueError(
            "Unsloth MLX GRPO: the processor encodes a prompt differently beside "
            "others than alone, so its rollouts and scores would see different tokens."
        )
    inputs = {
        "input_ids": batch,
        "attention_mask": (np.arange(width)[None, :] < lengths[:, 1:]).astype(np.int32),
    }
    for name, values in _vlm_token_aligned_sidecars(outputs, ids.shape).items():
        causal = name == "token_type_ids" and _config_get(model_config, "model_type") == "paligemma"  # its 0 reads ahead
        inputs[name] = np.full(batch.shape, int(causal), dtype=values.dtype)
        if image_token is not None and (ids == image_token).any():
            inputs[name][batch == image_token] = values[ids == image_token][0]
        for key in ("video_token_id", "video_token_index", "audio_token_id", "audio_token_index"):
            token = _config_get(model_config, key)
            if isinstance(token, int) and (ids == token).any() and (batch == token).sum() == (ids == token).sum():
                inputs[name][batch == token] = values[ids == token]
        for row, (prompt_length, _) in enumerate(lengths):
            inputs[name][row, :prompt_length] = values[row, :prompt_length]
    for key, value in _vision_media_items(outputs, _config_get(model_config, "model_type")):
        if _follows_prompt_layout(key, value, ids.shape):
            raise NotImplementedError(
                f"Unsloth MLX GRPO: {type(processor).__name__} returns {key!r} aligned "
                "with the prompt as it laid it out, which a rollout re-lays. This "
                "model is not supported for GRPO on image prompts."
            )
        inputs[key] = value
    vision = _prepare_scoring_batch(inputs, model_config, processor)
    if tuple(vision["input_ids"].shape) != tuple(batch.shape):
        raise NotImplementedError(
            "Unsloth MLX GRPO: this model expands its image tokens after the "
            "processor, which moves the completion. It is not supported for GRPO "
            "on image prompts."
        )
    return vision


@dataclass(frozen=True)
class GRPOSampling:
    """Rollout sampling as TRL configures it; top_k and min_p None switch that filter off, and max_tokens is the resolved completion length."""

    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float = 1.0
    min_p_first: bool = False  # vLLM's order: min-p before top-k and top-p
    suppressed: tuple = ()

    def __post_init__(self):
        if self.top_k == -1:
            object.__setattr__(self, "top_k", None)
        valid = {
            "max_tokens": self.max_tokens >= 1,
            "temperature": self.temperature > 0,
            "top_p": 0 <= self.top_p <= 1,
            "top_k": self.top_k is None or self.top_k >= 0,
            "min_p": self.min_p is None or 0 <= self.min_p <= 1,
            "repetition_penalty": self.repetition_penalty > 0,
        }
        for name, ok in valid.items():
            if not ok:
                raise ValueError(
                    f"Unsloth MLX GRPO: {name}={getattr(self, name)!r} is out of "
                    "range for sampling."
                )

    @property
    def warps(self):
        return (
            self.temperature != 1.0 or self.top_p < 1.0 or bool(self.top_k)
            or bool(self.min_p) or self.repetition_penalty != 1.0 or bool(self.suppressed)
        )


def hf_logits_warper(sampling, prompt_ids):
    """HF sampling processors for one row: repetition penalty over the prompt and what followed it, then temperature, top-k, top-p and min-p."""
    # The engine shows a processor its last prompt token onward.
    context = mx.array(list(prompt_ids[:-1]), dtype=mx.int32)
    penalty = float(sampling.repetition_penalty)

    def warp(tokens, logits):
        logits = logits.astype(mx.float32)
        if penalty != 1.0:
            vocab = logits.shape[-1]
            seen = mx.concatenate([context, tokens.astype(mx.int32)])
            # Placeholders outside the head land on a dropped column.
            seen = mx.where((seen >= 0) & (seen < vocab), seen, vocab)
            logits = mx.concatenate([logits, mx.zeros_like(logits[:, :1])], axis=-1)
            picked = logits[:, seen]
            logits[:, seen] = mx.where(picked < 0, picked * penalty, picked / penalty)
            logits = logits[:, :vocab]
        return hf_logits_filter(sampling, logits)

    return warp


def hf_logits_filter(sampling, logits):
    """HF's temperature, top-k, top-p and min-p (or vLLM's order) over the last axis of float32 logits, each row on its own."""
    if sampling.temperature != 1.0:
        logits = logits / sampling.temperature
    removed = mx.array(-float("inf"), mx.float32)
    vocab = logits.shape[-1]

    def min_p(logits):
        probs = mx.softmax(logits, axis=-1)
        floor = sampling.min_p * mx.max(probs, axis=-1, keepdims=True)
        return mx.where(probs < floor, removed, logits)
    if sampling.suppressed:
        never = (mx.arange(vocab)[:, None] == mx.array(sampling.suppressed)).any(-1)
        logits = mx.where(never, removed, logits)
    if sampling.min_p and sampling.min_p_first:
        logits = min_p(logits)
    if sampling.top_p == 0:
        return mx.where(mx.arange(vocab) == mx.argmax(logits, axis=-1, keepdims=True), logits, removed)
    if sampling.top_k:
        kept = vocab - min(int(sampling.top_k), vocab)
        cutoff = mx.sort(logits, axis=-1)[..., kept:kept + 1]
        logits = mx.where(logits < cutoff, removed, logits)
    if sampling.top_p < 1.0:
        # Drops by sorted position as HF does, since a value cutoff keeps every tie; the most likely token always survives, as HF's min_tokens_to_keep=1.
        order = mx.argsort(logits, axis=-1)
        ordered = mx.take_along_axis(logits, order, axis=-1)
        below = mx.cumsum(mx.softmax(ordered, axis=-1), axis=-1) <= 1 - sampling.top_p
        below = mx.logical_and(below, mx.arange(vocab) < vocab - 1)
        dropped = mx.take_along_axis(below, mx.argsort(order, axis=-1), axis=-1)
        logits = mx.where(dropped, removed, logits)
    return min_p(logits) if sampling.min_p and not sampling.min_p_first else logits


def _rollout_sampling(sampling, prompt_ids, always_float32=False):
    """A repetition penalty reads each row's own history, so only a batch without one warps every row at once."""
    if sampling.repetition_penalty == 1.0:
        if sampling.warps:
            return None, lambda logits: hf_logits_filter(sampling, logits.astype(mx.float32))
        return None, (lambda logits: logits.astype(mx.float32)) if always_float32 else None
    return (hf_logits_warper(sampling, prompt_ids),), None


def grpo_untruncated_logprobs(config):
    """Rollout log-prob rows stop before top-k / top-p / min-p under importance sampling correction, unless UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS=0."""
    return bool(config.vllm_importance_sampling_correction) and os.environ.get("UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS", "1") != "0"


def _rollout_draw(sampling, untruncated):
    """(the sampling recorded rows follow, a draw filter): untruncated rows leave top-k / top-p / min-p to the draw."""
    if not untruncated or not _filtered(sampling):
        return sampling, None
    kept = dataclasses.replace(sampling, temperature=1.0)
    return (dataclasses.replace(sampling, top_k=None, top_p=1.0, min_p=None),
            lambda logprobs: hf_logits_filter(kept, logprobs.astype(mx.float32)))


def _filtered(sampling):
    return sampling.top_p < 1.0 or bool(sampling.top_k) or bool(sampling.min_p)


def _kv_element_bytes(model):
    """Bytes of a cached K or V element: the embedding's output dtype, which attention keeps; bf16's when unknown."""
    named = getattr(model, "named_modules", None)
    for name, module in named() if callable(named) else ():
        if name.endswith("embed_tokens"):
            values = getattr(module, "scales", None)
            values = getattr(module, "weight", None) if values is None else values
            if values is not None:
                return values.itemsize
    return 2


def _cache_bytes_per_row(model, tokens):
    tokens = -(-int(tokens) // 256) * 256
    config = getattr(model, "args", None) or getattr(model, "config", None)
    config = _config_get(config, "text_config", None) or config
    get = lambda key: _config_get(config, key, None) or 0  # noqa: E731
    layers, attention_heads = get("num_hidden_layers"), get("num_attention_heads")
    heads = get("num_key_value_heads") or attention_heads
    head_dim = get("head_dim") or (get("hidden_size") // attention_heads if attention_heads else 0)
    if not (layers and heads and head_dim):
        return None
    element = _kv_element_bytes(model)
    widest = 2 * element * max(heads, get("num_global_key_value_heads")) * max(head_dim, get("global_head_dim"))
    key_dim = get("linear_num_key_heads") * get("linear_key_head_dim")
    value_dim = get("linear_num_value_heads") * get("linear_value_head_dim")
    conv = max(get("linear_conv_kernel_dim") - 1, 0) * (2 * key_dim + value_dim)
    state = 4 * (value_dim * get("linear_key_head_dim") + conv)
    make_cache = getattr(getattr(model, "language_model", model), "make_cache", None)
    held = sum(widest * min(tokens, cache.max_size) if getattr(cache, "max_size", None)
               else state if state and hasattr(cache, "cache") else widest * tokens
               for cache in (make_cache() if callable(make_cache) else None) or ())
    return max(2 * element * int(layers) * heads * head_dim * tokens, held)


def _rollout_rows(model, rows, tokens):
    floor = GenerationDefaults.completion_batch_size
    per_row = _cache_bytes_per_row(model, tokens) if rows > floor else None
    if per_row is None:
        return floor
    try:
        free = int(mx.device_info(mx.gpu)["max_recommended_working_set_size"]) - int(mx.get_active_memory())
    except Exception:
        return floor
    return max(floor, min(rows, free // 2 // per_row))


def _derived_seed(*parts):
    return int(np.random.SeedSequence([int(part) % (2 ** 32) for part in parts])
               .generate_state(1, np.uint64)[0])


_NPR_ENV = "UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING"


def _npr_settings():
    """ScaleRL No-Positive-Resampling (arXiv 2510.13786) switches, as on CUDA: (pass_reward, pass_rate) or None."""
    if os.environ.get(_NPR_ENV, "0").strip().lower() not in ("1", "true", "on", "yes"):
        return None
    pass_reward = float(os.environ.get("UNSLOTH_GRPO_NPR_PASS_REWARD", "1.0"))
    pass_rate = float(os.environ.get("UNSLOTH_GRPO_NPR_PASS_RATE", "0.9"))
    if not 0.0 < pass_rate <= 1.0:
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_NPR_PASS_RATE must be in (0, 1], got {pass_rate}.")
    return pass_reward, pass_rate


def _npr_row_key(row):
    return hashlib.sha1(repr(_npr_content(row)).encode("utf-8", "surrogatepass")).hexdigest()


def _npr_content(value):
    if isinstance(value, (list, tuple)):
        return [_npr_content(item) for item in value]
    if isinstance(value, Mapping):
        return {name: _npr_content(value[name]) for name in sorted(value, key=str)}
    if hasattr(value, "detach"):
        import torch
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        return (value.dtype, tuple(value.shape), hashlib.sha1(data).hexdigest())
    if isinstance(value, mx.array):
        data = np.asarray(value.reshape(-1).view(mx.uint8))
        return (value.dtype, value.shape, hashlib.sha1(data.tobytes()).hexdigest())
    if getattr(value, "mode", None) in ("P", "PA") and hasattr(value, "convert"):
        value = value.convert("RGBA")
    if getattr(getattr(value, "dtype", None), "hasobject", False):
        return _npr_content(value.tolist())  # object-dtype bytes are addresses, not content
    if hasattr(value, "tobytes") and (hasattr(value, "size") or hasattr(value, "shape")):
        return (hashlib.sha1(value.tobytes()).hexdigest(),
                *(getattr(value, name, None) for name in ("mode", "size", "shape", "dtype")))
    # An opaque object's repr may embed an address, which differs across runs.
    return repr(value) if isinstance(value, str) else re.sub(" at 0x[0-9a-fA-F]+", "", repr(value))


class _RepeatSamplerOrder:
    """TRL's RepeatSampler order: one generator seeded once, one permutation per epoch."""

    def __init__(self, size, seed, shuffle):
        self._size = size
        self._epoch = -1
        self._permute = None
        self._stream = (lambda: None), (lambda state: None)
        if not shuffle:
            return
        try:
            import torch
        except ImportError:
            warnings.warn(
                "Unsloth MLX GRPO: torch is not installed, so prompts are shuffled "
                "with numpy instead of TRL's torch.randperm; the order is seeded but "
                "differs from CUDA's.",
                stacklevel=3,
            )
            rng = np.random.default_rng(seed)
            self._permute = lambda n: rng.permutation(n).tolist()
            self._stream = (lambda: rng.bit_generator.state), (lambda state: setattr(rng.bit_generator, "state", state))
        else:
            generator = torch.Generator()
            generator.manual_seed(seed)
            self._permute = lambda n: torch.randperm(n, generator=generator).tolist()
            self._stream = (lambda: generator.get_state().tolist()), (
                lambda state: generator.set_state(torch.tensor(state, dtype=torch.uint8)))

    def state(self):
        return self._stream[0]()

    def restore(self, epoch, state):
        self._epoch = epoch
        self._stream[1](state)

    def permutation(self, n):
        return list(range(n)) if self._permute is None else self._permute(n)

    def __call__(self, epoch):
        while self._epoch < epoch:
            self._indexes = self.permutation(self._size)
            self._epoch += 1
        return self._indexes


def _grpo_batches(indexes, chunk, repeats):
    return tuple(tuple(indexes[at:at + chunk]) for at in range(0, len(indexes) - chunk + 1, chunk)
                 for _ in range(repeats))


def grpo_row_layout(order, block, key, classes=None):
    """A block must hold micro-steps that share an optimizer step, so every step trains the same rows."""
    if classes is None:
        return np.concatenate([
            sorted(order[start:start + block], key=key) for start in range(0, len(order), block)
        ]).astype(order.dtype)
    laid = order.copy()
    for start in range(0, len(order), block):
        chunk = order[start:start + block]
        for kind in dict.fromkeys(classes[row] for row in chunk):
            positions = [start + i for i, row in enumerate(chunk) if classes[row] == kind]
            laid[positions] = sorted(order[positions], key=key)
    return laid


def _image_class(prompt, images):
    # Images alike in type, size and mode come out of the processor in the same shapes; others stay with their prompt.
    shapes = tuple((type(image).__name__, getattr(image, "shape", None) or getattr(image, "size", None),
                    getattr(image, "mode", None)) for image in images)
    return ("prompt", prompt) if any(shape is None for _, shape, _ in shapes) else shapes


def _media_signature(inputs, length):
    """Token-aligned outputs are left out because batches rebuild them; None if unkeyable."""
    def key(value):
        if isinstance(value, (list, tuple)):
            return tuple(key(item) for item in value)
        if isinstance(value, Mapping):
            return tuple(sorted((name, key(item)) for name, item in value.items()))
        if not hasattr(value, "shape"):
            return value
        shape, dtype = tuple(int(size) for size in value.shape), str(value.dtype)
        exact = "int" in dtype or "bool" in dtype
        return shape, dtype, hashlib.blake2b(np.asarray(value).tobytes(), digest_size=8).digest() if exact else None
    skipped = {"labels", *_VLM_RELOCATABLE_SIDECAR_KEYS, *_VLM_WIDTH_GENERATED_KEYS}
    try:
        signature = tuple(sorted(
            (name, key(value)) for name, value in inputs.items()
            if name not in skipped and tuple(getattr(value, "shape", ())) != (1, length)
        ))
        hash(signature)
    except TypeError:
        return None
    return signature


@dataclass
class _Generation:
    visit: int
    sequences: list
    prompt_lengths: np.ndarray
    advantages: np.ndarray
    kept: np.ndarray
    old: list | None
    ref: list | None
    generation_tokens: int
    media: list | None = None  # (prompt text, images) per row
    skipped: dict | None = None
    weights: np.ndarray | None = None
    eager: bool = False
    features: list | None = None
    vision_inputs: dict | None = None  # (first row, width) -> that micro-batch's vision inputs
    sampling: list | None = None  # the rollout's own log-probs, laid out as old ones
    heads: list | None = None  # the rollout's top-k (ids, log-probs) per row, laid out as old log-probs
    token_advantages: list | None = None


class GRPOBatchPlan:
    """Generations count from start_at, so a resumed run generates at once, as TRL does with an empty buffer."""

    entropy_bonus = None

    def __init__(
        self, dataset, tokenizer, prompt_ids, max_tokens, schedule, *, cycle_length,
        num_generations, batch_size, steps_per_generation, num_iterations,
        sampling, score_temperature, scale_rewards, mask_truncated_completions,
        with_old_logps, with_reference, max_seq_length, seed, has_chat, counts_tokens=True,
        processor=None, model_config=None, vision=False, rollout_old=False, group_by_length=False, layout_block=1,
        skip_zero_advantage=False, forward_zero_advantage=False, sample_weighting=None, media_signatures=None,
        prefix_grouping=False,
        first_pass_slots=0, sampler_logps=False, sampler_head=0, untruncated_logps=False, truncated_support=None,
        retained_rs=None, vllm_placeholders=None, no_positive_resampling=None, token_advantages=False,
        chat_template_kwargs=None,
    ):
        self.chat_template_kwargs = chat_template_kwargs
        self._dataset = dataset
        self.token_advantages = token_advantages
        # (pass reward, pass rate, sampler order, prompts per generation)
        self._npr = no_positive_resampling
        if no_positive_resampling is not None:
            self._npr_stats, self._npr_solved, self._npr_keys, self._npr_epoch = {}, set(), {}, 0
            schedule, self._npr_indexes = list(schedule), no_positive_resampling[2](0)
            # Any prompt may come later: the shortest, and the longest with its completion, bound every width.
            rows = range(len(prompt_ids))
            self._npr_extremes = (min(rows, key=lambda row: len(prompt_ids[row])),
                                  max(rows, key=lambda row: len(prompt_ids[row]) + max_tokens[row]))
        self._first_pass_slots = first_pass_slots
        self._media_signatures = media_signatures
        self._tokenizer = tokenizer
        self._processor = processor
        self._model_config = model_config
        self.vision = vision
        self._prompt_ids = prompt_ids
        self._max_tokens = max_tokens
        self._schedule = schedule
        self._cycle_length = cycle_length
        self.num_generations = num_generations
        self.batch_size = batch_size
        self.steps_per_generation = steps_per_generation
        self._repeats = steps_per_generation * num_iterations
        self.sampling = sampling
        self.score_temperature = score_temperature
        self.scale_rewards = scale_rewards
        self.mask_truncated_completions = mask_truncated_completions
        self.with_old_logps = with_old_logps
        self.rollout_old = rollout_old
        self.sampler_logps = sampler_logps
        self.sampler_head = sampler_head
        self.untruncated_logps = untruncated_logps
        # Scoring embeds the whole sequence. A sampled placeholder would steal the next prompt's features.
        suppressed = set(vllm_placeholders or sampling.suppressed)
        if processor is not None:
            suppressed = _rollout_media_ids(processor, tokenizer, model_config, suppressed)
            blocked = tuple(sorted(suppressed))
            self.sampling = dataclasses.replace(sampling, suppressed=blocked)
            truncated_support = truncated_support and dataclasses.replace(truncated_support, suppressed=blocked)
        self.truncated_support = truncated_support
        self.retained_rs = retained_rs
        self._vllm_placeholders = vllm_placeholders  # None: vLLM takes no image prompts
        self._mismatch_warned = self._all_masked_warned = False
        self._truncation_warned = None
        self.with_reference = with_reference
        self.max_seq_length = max_seq_length
        self.seed = seed
        self.counts_tokens = counts_tokens
        self.group_by_length = group_by_length
        # A zero row advantage still leaves the teacher's per-token term.
        self.skip_zero_advantage = skip_zero_advantage and not token_advantages
        self.forward_zero_advantage = forward_zero_advantage
        self.sample_weighting = sample_weighting
        self._prefix, self._prefix_shapes = prefix_grouping and not (vision and token_advantages), set()
        self._prefix_tokr = float(os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_TOKR", "1.3"))
        self._layout_rows = batch_size * layout_block
        self.eos_id = int(tokenizer.eos_token_id)
        self._end_of_turn = None
        if has_chat and os.environ.get("UNSLOTH_RL_END_OF_TURN_STOP", "1") != "0":
            self._end_of_turn = chat_template_end_of_turn_id(processor, tokenizer, chat_template_kwargs)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        self.pad_id = self.eos_id if pad_id is None else int(pad_id)
        self._anchor = 0
        self._current = None
        self._features = None
        self._model = None
        self._shape_plan = None
        self._cce_bounds = None
        self._families = None  # per schedule entry, once a compiled vision run surveys them
        self._forbidden = frozenset()
        self._family_drift = None
        self._eager_generation = False
        self._metrics = {}
        self._loss_metrics = GRPO_LOSS_METRICS
        self.completions = None

    @property
    def schedule(self):
        return self._schedule

    @property
    def cycle_length(self):
        return self._cycle_length

    def __len__(self):
        return len(self._schedule)

    def batch_index_for_visit(self, absolute_visit):
        return int(absolute_visit) % len(self._schedule)

    def stop_ids_for(self, model):
        ids = {token for token, in generate_module._eos_stop_tokens(self._tokenizer)}
        for config in (getattr(model, "config", None), getattr(model, "_config", None)):
            ids.update(_eos_ids(_config_get(config, "eos_token_id")))
        # Checkpoint's own config only: class defaults add EOS ids it never declared.
        text = _config_get(getattr(model, "_config", None), "text_config")
        ids.update(_eos_ids(_config_get(text, "eos_token_id")))
        ids.update(_eos_ids(getattr(self._processor, "additional_eos_token_ids", None)))
        if self._end_of_turn not in ids | {None}:
            ids.add(self._end_of_turn)
            warnings.warn(
                f"Unsloth MLX: rollouts also stop on the chat template's end-of-turn token "
                f"{self._tokenizer.decode([self._end_of_turn])!r} (id {self._end_of_turn}); "
                "UNSLOTH_RL_END_OF_TURN_STOP=0 turns this off.", stacklevel=2,
            )
        # Older generators omit the sampled ID, so keep the tokenizer's default first.
        return (self.eos_id, *sorted(ids - {self.eos_id, None}))

    def bind(
        self, model, reward_funcs, *, trainer_state, reward_weights=None,
        reference_policy=None, rollout_context=None, keep_completions=False, scorer=None,
        step_compiled=None, vllm_params=None, loss_metrics=None, distillation=None,
    ):
        """scorer must be the loss's runtime CCE, so old and reference log-probs are scored as the loss scores."""
        if self.with_reference and reference_policy is None:
            raise ValueError("Unsloth MLX GRPO: this plan scores a reference policy.")
        if self._prefix and scorer is None:
            raise ValueError("Unsloth MLX GRPO: a shared-prompt plan needs the loss's runtime CCE scorer.")
        self._model = model
        self.stop_ids = self.stop_ids_for(model)
        self._reward_funcs = list(reward_funcs)
        self._reward_weights = (
            [1.0] * len(self._reward_funcs) if reward_weights is None
            else [float(weight) for weight in reward_weights]
        )
        if self.token_advantages != (distillation is not None):
            raise ValueError("Unsloth MLX GRPO: distillation must be given exactly when the plan has token_advantages.")
        self._distillation = distillation
        self._reference_policy = reference_policy
        self._trainer_state = trainer_state
        self._rollout_context = rollout_context or nullcontext
        self._vllm_params = vllm_params
        self._loss_metrics = tuple(loss_metrics or GRPO_LOSS_METRICS)
        self._keep_completions = keep_completions
        self._logps = grpo_logps(self.score_temperature, scorer, differentiated=False, support=self.truncated_support)
        self._reference_logps = grpo_logps(self.score_temperature, _reference_scorer(
            reference_policy, scorer, temperature=self.score_temperature), differentiated=False)
        self._step_compiled = step_compiled or (lambda: False)
        if step_compiled is not None:
            self._logps = _scored_as_step(self._logps, lambda: step_compiled() and not self._eager_generation)
            self._reference_logps = _scored_as_step(self._reference_logps, lambda: step_compiled() and not self._eager_generation)

    def start_at(self, visit):
        """Count generations from ``visit``, the first micro-step a run fetches."""
        self._anchor = int(visit)
        self._current = None

    def _generation_start(self, index):
        return self._anchor + ((index - self._anchor) // self._repeats) * self._repeats

    def _width(self, raw):
        return _finite_text_pad_width(
            raw, pad_to_multiple=32, minimum_width=2, max_seq_length=self.max_seq_length,
        )

    def width_rungs(self, index):
        """Every padded width a micro-step of this entry's generation can take."""
        chunk = self._schedule[self._generation_start(index) % len(self._schedule)]
        if self._npr is not None:
            chunk = self._npr_extremes
        low = self._width(min(len(self._prompt_ids[prompt]) for prompt in chunk) + 1)
        high = self._width(max(
            len(self._prompt_ids[prompt]) + self._max_tokens[prompt] for prompt in chunk
        ))
        return tuple(sorted({self._clear_of_vision_extents(width) for width in (*range(low, high, 32), high)}))

    def _clear_of_vision_extents(self, width):
        # A width equal to an unpadded vision extent would reclassify the batch's family.
        while self._families is not None and width in self._forbidden:
            width += 1
        return width

    def _media_class(self, prompt, images):
        # Equal output signatures give a batch's family its same per-row shapes, unless batches record image token positions.
        if _config_get(self._model_config, "model_type") == "phi3_v":
            return ("prompt", prompt)
        signature = None if self._media_signatures is None else self._media_signatures[prompt]
        return _image_class(prompt, images) if signature is None else ("outputs", signature)

    def _generation_prompts(self, visit):
        return [prompt for prompt in self._schedule[visit % len(self._schedule)] for _ in range(self.num_generations)]

    def _shuffled(self, visit, rows):
        return np.random.default_rng(_derived_seed(self.seed, visit, 1)).permutation(rows)

    def _vision_family(self, inputs):
        # Shared image features follow the images' shapes, which the survey already classes.
        inputs = {key: value for key, value in inputs.items() if key != "cached_image_features"}
        _width, axes, padable, forbidden = _vlm_width_survey(
            inputs, disposable_keys=_vlm_pipeline_disposable_keys(self._model_config),
        )
        return _vlm_batch_family(inputs, symbolic_axes=axes if padable else None), padable, forbidden

    def ensure_descriptors(self):
        if self._families is not None:
            return True
        # An engaged shared prompt lays out whole groups per micro-step, which the surveyed families do not plan.
        # Later epochs are drawn as training reaches them, so the survey cannot cover their prompts.
        if self._processor is None or self._prefix or self._npr is not None:
            return False
        surveyed, entries = {}, []
        with _preserved_preprocessing_rng():
            for index in range(len(self._schedule)):
                start = self._generation_start(index)
                slot = (index - start) % self.steps_per_generation
                if (start, slot) not in surveyed:
                    surveyed[start, slot] = self._survey_slot(start, slot)
                entries.append(surveyed[start, slot])
        if not all(padable and _vlm_family_is_plannable(family) for family, padable, _ in entries):
            return False
        self._forbidden = frozenset().union(*(extents for _, _, extents in entries))
        self._families = tuple(family for family, _, _ in entries)
        return True

    def _survey_slot(self, start, slot):
        prompts = self._generation_prompts(start)
        chosen = [prompts[row] for row in self._shuffled(start, len(prompts))[slot * self.batch_size:][:self.batch_size]]
        media = {prompt: self._reencode(prompt, self._dataset[prompt])[1:3] for prompt in dict.fromkeys(chosen)} if self.vision else None
        width = max(self.width_rungs(start))
        while True:
            batch, lengths = self._pack(
                [self._prompt_ids[prompt] for prompt in chosen], np.array([len(self._prompt_ids[prompt]) for prompt in chosen]),
                width,
            )
            family, padable, forbidden = self._vision_family(_grpo_vision_batch(
                self._processor, self._model_config, batch, lengths, media and [media[prompt] for prompt in chosen],
            ))
            # A placeholder width that equals a vision extent cannot tell the two apart.
            if padable or width not in forbidden:
                return family, padable, forbidden
            width += 1

    def release_unplanned_descriptors(self):
        """Back to eager's layout and widths when the surveyed families were not compiled after all."""
        if self._shape_plan is None:
            self._families, self._forbidden = None, frozenset()

    def pop_family_drift(self):
        drift, self._family_drift = self._family_drift, None
        return drift

    def pop_metrics(self):
        values = {name: scored_mean(recorded) for name, recorded in self._metrics.items()}
        self._metrics = {}
        return values

    def _record(self, name, value):
        self._metrics.setdefault(name, []).append(float(value))

    def _npr_key(self, prompt, row=None):
        if prompt not in self._npr_keys:
            self._npr_keys[prompt] = _npr_row_key(self._dataset[prompt] if row is None else row)
        return self._npr_keys[prompt]

    def _npr_record(self, prompts, rewards):
        pass_reward, pass_rate, *_ = self._npr
        groups = weighted_rewards(rewards, self._reward_weights).reshape(-1, self.num_generations)
        passes = (groups >= pass_reward).sum(axis=1)
        attempts = (~np.isnan(groups)).sum(axis=1)
        for group, (passed, tried) in enumerate(zip(passes.tolist(), attempts.tolist())):
            key = self._npr_keys[prompts[group * self.num_generations]]
            total_passed, total_tried = self._npr_stats.get(key, (0, 0))
            self._npr_stats[key] = (total_passed + passed, total_tried + tried)
            if total_tried + tried and (total_passed + passed) / (total_tried + tried) >= pass_rate:
                self._npr_solved.add(key)
        self._record("npr/solved_prompts", len(self._npr_solved))
        self._record("npr/batch_pass_rate", passes.sum() / max(attempts.sum(), 1))

    def _npr_draw_epoch(self, visit):
        epoch = (visit % len(self._schedule)) // self._cycle_length
        if epoch <= self._npr_epoch:
            return
        order = self._npr[2]
        indexes = order(epoch)
        if self._npr_solved:
            kept = [index for index in indexes if self._npr_key(index) not in self._npr_solved]
            if not kept:
                warnings.warn("Unsloth: No-Positive-Resampling marked every prompt solved; sampling all of them again.",
                              stacklevel=3)
            elif len(kept) < len(indexes):
                pool = sorted(kept)
                while len(kept) < len(indexes):
                    kept.extend(pool[j] for j in order.permutation(len(pool)))
                indexes = kept[:len(indexes)]
        self._npr_schedule(epoch, indexes)

    def _npr_schedule(self, epoch, indexes):
        self._npr_epoch, self._npr_indexes = epoch, indexes
        start = epoch * self._cycle_length
        batches = _grpo_batches(indexes, self._npr[3], self._repeats)
        self._schedule[start:start + self._cycle_length] = batches[:max(0, len(self._schedule) - start)]

    def npr_state(self):
        return None if self._npr is None else {
            "stats": self._npr_stats.copy(), "solved": sorted(self._npr_solved), "epoch": self._npr_epoch,
            "indexes": self._npr_indexes, "stream": self._npr[2].state()}

    def load_npr_state(self, state):
        if self._npr is None or not state:
            return
        self._npr_stats = {key: tuple(counts) for key, counts in state["stats"].items()}
        self._npr_solved = set(state["solved"])
        if len(state["indexes"]) != len(self._dataset):
            raise ValueError("Unsloth MLX GRPO: dataset size changed since the resampling checkpoint.")
        self._npr[2].restore(state["epoch"], state["stream"])
        self._npr_schedule(state["epoch"], state["indexes"])

    def _pack(self, sequences, prompt_lengths, width):
        batch = np.full((len(sequences), width), self.pad_id, dtype=np.int32)
        lengths = np.zeros((len(sequences), 2), dtype=np.int32)
        for row, (sequence, prompt_length) in enumerate(zip(sequences, prompt_lengths)):
            batch[row, :len(sequence)] = sequence
            lengths[row] = (prompt_length, len(sequence))
        return batch, lengths

    def _inputs(self, batch, lengths, media, ids_only=False, features=None, held=None, key=None):
        if self._processor is None:
            return mx.array(batch)
        if ids_only:
            mask = (np.arange(batch.shape[1])[None] < lengths[:, 1:]).astype(np.int32)
            return {"input_ids": mx.array(batch), "attention_mask": mx.array(mask)}
        # A micro-batch's processor outputs serve its old and reference scores and every iteration over it.
        if held is None or key not in held:
            inputs = _grpo_vision_batch(self._processor, self._model_config, batch, lengths, media)
            if held is not None:
                held[key] = inputs
        inputs = dict(inputs if held is None else held[key])
        cached = [value for value in features or () if value is not None]
        if cached:
            inputs["cached_image_features"] = mx.concatenate(cached, axis=-2)
        return inputs

    def _shared_image_features(self, prompts, encoded, order):
        """Per laid-out row, its prompt's image features, encoded once per generation for every pass to read; None
        unless each pass would compute these: a frozen tower without active dropout that the reference leaves as is."""
        distinct = [prompt for prompt in dict.fromkeys(prompts) if encoded and encoded[prompt][2]]
        encoder = _vlm_image_encoder(self._model) if distinct else None
        reference = self._reference_policy if self.with_reference else None
        tokens = list(generate_module._media_token_ids(self._model_config))
        if not tokens or encoder is None or any(
            tree_flatten(module.trainable_parameters()) for module in encoder.modules
        ) or reference is not None and (
            reference.model is not None or not reference.leaves_untouched(encoder.module_ids)
        ):
            return None
        features = {}
        # A micro-batch of prompts per tower run, so no run holds more images than a training forward.
        for start in range(0, len(distinct), self.batch_size):
            chunk = distinct[start:start + self.batch_size]
            ids = [self._prompt_ids[prompt] for prompt in chunk]
            batch, lengths = self._pack(ids, np.array(list(map(len, ids))), self._width(max(map(len, ids))))
            encoded_features = _vlm_image_features(self._model, _grpo_vision_batch(
                self._processor, self._model_config, batch, lengths, [encoded[prompt][1:3] for prompt in chunk],
            ))
            counts = [int(np.isin(prompt_ids, tokens).sum()) for prompt_ids in ids]
            # A tower may pad its output past the valid rows, which come first, prompt by prompt.
            if encoded_features is None or encoded_features.shape[-2] < sum(counts):
                return None
            offsets = np.cumsum([0, *counts])
            features.update(
                (prompt, encoded_features[..., low:high, :])
                for prompt, low, high in zip(chunk, offsets, offsets[1:])
            )
        mx.eval(list(features.values()))
        return [features.get(prompts[row]) for row in order]

    def configure_cce_compaction(self, enabled=True):
        self._cce_bounds = (min(map(len, self._prompt_ids)), max(self._max_tokens)) if enabled else None

    def prepare_cce_batch(self, index, batch):
        """Every fetch, an eager refetch included, already carries the indices old and reference log-probs were scored with."""
        return batch

    def _cce_indices(self, lengths, width):
        if self._cce_bounds is None:
            return None
        capacity = grpo_cce_capacity(len(lengths), width, *self._cce_bounds)
        return None if capacity is None else mx.array(grpo_cce_indices(lengths, width, capacity))

    def _prefix_ids(self, batch, lengths, media=None, features=None):
        """The shared prefix stops short of the last prompt token, which predicts the completion."""
        if not self._prefix or any(isinstance(item, _AudioClip) for _, items in media or () for item in items):
            return None
        size = self.num_generations
        rows, width = batch.shape
        groups, shared = rows // size, int(lengths[:, 0].min()) - 1
        text, shapes = self._processor is None, self._prefix_shapes
        if text:  # every (shared, width) is a compiled shape of its own, which no plan counts
            shared = shared_prompt_rung(shared)
            if (shared, width) not in shapes and len(shapes) >= _PREFIX_MAX_SHAPES:
                shared = max((s for s, w in shapes if w == width and s < shared), default=0)
        else:  # trains eagerly, and a shorter prompt could leave image tokens out
            shared = shared // 32 * 32
        if shared <= 0 or rows % size or (
            batch.reshape(groups, -1, width)[:, :, :shared] != batch[::size, None, :shared]
        ).any():
            return None
        full, split = rows * (width - 1), groups * shared + rows * (width - 1 - shared)
        if full < self._prefix_tokr * split:
            return None
        if text:
            shapes.add((shared, width))
            return mx.array(batch[::size, :shared])
        media = None if media is None else media[::size]
        if media is not None and any(images for _, images in media):
            # A media token past shared would leave its features without a place in the prompt that runs once.
            tokens = generate_module._media_token_ids(self._model_config)
            prompt = np.arange(shared, width)[None] < lengths[::size, :1]
            if not tokens or np.isin(batch[::size, shared:], list(tokens))[prompt].any():
                return None
        return self._inputs(
            batch[::size, :shared], np.full((groups, 2), shared, dtype=np.int32), media,
            features=None if features is None else features[::size],
        )

    @property
    def needs_step_logps(self):
        """Whether the trainer must hand each step's log-probs to keep_old_logps: a later iteration reads them."""
        return self._first_pass_slots > 0 and self._repeats > self.steps_per_generation

    def keep_old_logps(self, index, logps):
        """Keep a micro-step's own log-probs as its slot's old ones if the plan left them unscored."""
        generation = self._current
        if generation is None or generation.old is None or generation.visit != self._generation_start(index):
            raise RuntimeError(f"Unsloth MLX GRPO: micro-step {index}'s generation is not the current one.")
        position = ((index - generation.visit) % self.steps_per_generation) * self.batch_size
        rows = range(position, min(position + self.batch_size, len(generation.sequences)))
        # Deferral and keeping are per slot, so a slot's rows are all known or all not.
        if generation.old[position] is not None:
            return
        logps = np.array(logps, dtype=np.float32)
        for offset, row in enumerate(rows):
            generation.old[row] = logps[offset, :len(generation.sequences[row]) - 1]

    def _score(self, scorer, visit, sequences, prompt_lengths, media, skipped=(), deferred=0, held=None):
        values = []
        for start in range(0, len(sequences), self.batch_size):
            chunk = sequences[start:start + self.batch_size]
            if start // self.batch_size in skipped:
                values.extend(np.zeros(len(sequence) - 1, dtype=np.float32) for sequence in chunk)
                continue
            if start // self.batch_size < deferred:
                values.extend([None] * len(chunk))
                continue
            inputs, lengths, width, prefix = self._slot_inputs(visit, start, chunk, prompt_lengths, media, held)
            logps = np.array(
                scorer(inputs, mx.array(lengths), self._cce_indices(lengths, width), prefix), dtype=np.float32,
            )
            values.extend(logps[row, :len(sequence) - 1] for row, sequence in enumerate(chunk))
        return values

    def _slot_inputs(self, visit, start, chunk, prompt_lengths, media, held=None):
        width = self._planned(self._width(max(len(sequence) for sequence in chunk)), visit + start // self.batch_size)
        batch, lengths = self._pack(chunk, prompt_lengths[start:start + self.batch_size], width)
        media = None if media is None else media[start:start + self.batch_size]
        features = None if self._features is None else self._features[start:start + self.batch_size]
        prefix = self._prefix_ids(batch, lengths, media, features)
        return self._inputs(
            batch, lengths, media, ids_only=prefix is not None, features=features, held=held, key=(start, width),
        ), lengths, width, prefix

    def _generation_family_drift(self, visit, sequences, prompt_lengths, media):
        """The first micro-batch of a generation whose vision family left its survey, found before any is scored."""
        for start in range(0, len(sequences), self.batch_size):
            index = visit + start // self.batch_size
            if index >= len(self._families):
                continue
            inputs = self._slot_inputs(visit, start, sequences[start:start + self.batch_size], prompt_lengths, media)[0]
            divergence = _vlm_family_divergence(self._families[index], self._vision_family(inputs)[0])
            if divergence is not None:
                return f"batch {index}: {divergence}"
        return None

    def _decode(self, ids):
        try:
            return self._tokenizer.decode(list(ids), skip_special_tokens=True)
        except TypeError:
            return self._tokenizer.decode(list(ids))

    def _generate(self, visit):
        if self._model is None:
            raise RuntimeError("Unsloth MLX GRPO: bind the plan before fetching batches.")
        if self._npr is not None:
            self._npr_draw_epoch(visit)
        prompts = self._generation_prompts(visit)
        read = {prompt: self._dataset[prompt] for prompt in dict.fromkeys(prompts)}
        if self._npr is not None:
            for prompt, row in read.items():
                self._npr_key(prompt, row)
        # Read again each generation and held only for it: the plan keeps no pixels.
        encoded = {prompt: self._reencode(prompt, row) for prompt, row in read.items()} if self.vision else {}
        images = any(inputs is not None for *_, inputs in encoded.values())
        if self._vllm_params is not None and (not images or self._vllm_takes(encoded)):
            results = self._generate_vllm(visit, prompts, encoded if images else {})
            if results is not None:
                return self._finish_generation(visit, prompts, read, encoded, results)
        asked = {**(self._vllm_params or {})}
        if asked.get("stop_token_ids") == list(self.stop_ids):
            del asked["stop_token_ids"]
        lost = [name for name in ("stop", "stop_token_ids", *_VLLM_UNREPLAYED) if asked.get(name)]
        if lost:
            warnings.warn(
                f"Unsloth MLX GRPO: image prompts that sample on MLX ignore vllm_sampling_params' {', '.join(lost)}.", stacklevel=2)
        engine = None if images else generate_module.text_engine_model(self._model)
        text = engine is not None
        recorded, draw = _rollout_draw(self.sampling, self.untruncated_logps and self.captures)
        # mlx-vlm records, and the kept set is rebuilt from, the float32 rows its logits processors make.
        processed = not text and (self.captures or self.truncated_support is not None)
        requests = [
            GenerationRequest(
                prompt_token_ids=self._prompt_ids[prompt],
                vision_inputs=encoded[prompt][3] if encoded else None,
                max_tokens=self._max_tokens[prompt],
                sampling=SamplingParams(temperature=1.0, seed=_derived_seed(self.seed, visit, 0, row)),
                logits_processors=(hf_logits_warper(recorded, self._prompt_ids[prompt]),) if processed
                else _rollout_sampling(recorded, self._prompt_ids[prompt])[0],
            )
            for row, prompt in enumerate(prompts)
        ]
        rows = _rollout_rows(self._model, len(requests), max(
            len(request.prompt_token_ids) + request.max_tokens for request in requests))
        # Shared prefixes are held until the generation ends, so share only when it decodes in one wave.
        native = engine is self._model and isinstance(self._model, nn.Module)
        share = rows >= len(requests) and not (native and _length_dependent_ropes(self._model))
        defaults = GenerationDefaults(
            max_tokens=self.sampling.max_tokens, stop_token_ids=self.stop_ids,
            logits_warp=None if processed else _rollout_sampling(recorded, (), self.captures)[1], batched_draws=True,
            logprob_arrays=self.captures, logprob_top_k=self.sampler_head, draw_filter=draw,
            token_ids_only=True,  # completions are decoded once, after the cut
            completion_batch_size=rows, share_prompt_prefill=share,
            # Rows prefilled already start decoding at once; full prompts keep the ordinary prefill width.
            prefill_batch_size=rows if text and share else GenerationDefaults.prefill_batch_size,
        )
        with self._rollout_context():
            results = generate_module.generate_batch(
                engine or self._model,
                (getattr(self._processor, "tokenizer", self._processor) if text else self._processor) or self._tokenizer,
                requests, defaults=defaults,
            )
        return self._finish_generation(visit, prompts, read, encoded, results)

    def _vllm_takes(self, encoded):
        """Whether the engine samples these image prompts; clips stay on MLX, since vLLM would sample their frames again."""
        from PIL import Image

        return self._vllm_placeholders is not None and all(
            isinstance(item, Image.Image) for _, _, media, _ in encoded.values() for item in media
        )

    def _vllm_prompt(self, prompt, encoded):
        media = encoded[prompt][2] if encoded else ()
        if not media:
            return {"prompt_token_ids": list(self._prompt_ids[prompt])}
        ids = encode_mlx_text(self._tokenizer, encoded[prompt][1], add_special_tokens=False)
        return {"prompt_token_ids": [int(token) for token in ids], "multi_modal_data": {"image": list(media)}}

    def _generate_vllm(self, visit, prompts, encoded):
        """Rollouts from the model's vLLM engine with a snapshot of the live adapter; None once vLLM refuses an image
        prompt or expands it to other tokens than the trainer scores."""
        from vllm import SamplingParams as VLLMSamplingParams

        from unsloth_zoo.score_centering import _lift_engine_max_logprobs
        from .vllm_utils import load_lora, release_lora, untruncated_logprobs

        head = self.sampler_head if self.captures else None
        captured = {} if head is None else {"logprobs": head, "flat_logprobs": True}
        _lift_engine_max_logprobs(self._model.vllm_engine, head or 0)
        request = load_lora(self._model, load_tensors=True)
        untruncated = bool(captured) and self.untruncated_logps and _filtered(self.sampling)
        if self.sampling.suppressed:  # the trainer's forward would pair a sampled placeholder with an image
            captured["logit_bias"] = {
                **(self._vllm_params.get("logit_bias") or {}), **dict.fromkeys(self.sampling.suppressed, -math.inf)}
        problem = "expands these image prompts to other tokens than the trainer's"
        try:
            params = [
                VLLMSamplingParams(
                    **{**self._vllm_params, **captured}, max_tokens=self._max_tokens[prompt],
                    seed=_derived_seed(self.seed, visit, 0, row),
                )
                for row, prompt in enumerate(prompts)
            ]
            # An in-process engine runs its MLX layers on this thread.
            with self._rollout_context(), untruncated_logprobs() if untruncated else nullcontext():
                outputs = self._model.vllm_engine.generate(
                    [self._vllm_prompt(prompt, encoded) for prompt in prompts],
                    params, lora_request=request, use_tqdm=False,
                )
        except Exception as error:
            # A failed step, unlike a refusal, leaves requests in the engine that the next generation would run into.
            if not encoded or self._model.vllm_engine.llm_engine.has_unfinished_requests():
                raise
            outputs, problem = None, f"refuses these image prompts ({error})"
        finally:
            release_lora(self._model, request)
        if outputs is None or encoded and any(
            tuple(output.prompt_token_ids) != self._prompt_ids[prompt] for output, prompt in zip(outputs, prompts)
        ):
            self._vllm_placeholders = None
            warnings.warn(f"Unsloth MLX GRPO: vLLM {problem}, so image prompts sample on MLX.", stacklevel=2)
            return None
        eos = () if self._vllm_params.get("ignore_eos") else self.stop_ids
        return [_VLLMRollout(output.outputs[0], eos, self._max_tokens[prompt], head)
                for output, prompt in zip(outputs, prompts)]

    def _finish_generation(self, visit, prompts, read, encoded, results):
        cut = [
            cut_completion(result.token_ids, result.finish_reason, eos_id=self.stop_ids, pad_id=self.pad_id,
                           stop_id=getattr(result, "stop_token_id", None), whole=isinstance(result, _VLLMRollout))
            for result in results
        ]
        completion_ids = [ids for ids, _ in cut]
        rollout = self._rollout_logps(prompts, results, completion_ids) if self.rollout_old or self.sampler_logps else None
        heads = self._rollout_heads(prompts, results) if self.sampler_head else None
        truncated = np.array([flag and getattr(result, "capped", True) for (_, flag), result in zip(cut, results)], dtype=bool)
        rows = [read[prompt] for prompt in prompts]
        texts = [self._decode(ids) for ids in completion_ids]
        lengths = np.array([len(ids) for ids in completion_ids])
        prompt_lengths = np.array([len(self._prompt_ids[prompt]) for prompt in prompts])
        # Counted before rewards, which read it through trainer_state as TRL's do.
        if self.counts_tokens:
            self._trainer_state.num_input_tokens_seen += int(prompt_lengths.sum() + lengths.sum())
        self._metrics["num_tokens"] = [self._trainer_state.num_input_tokens_seen]
        # TRL's placeholders reach the reward functions: it structures the prompts in place.
        reward_prompts, completions = reward_prompts_and_completions([
            _trl_multimodal_messages(
                read[prompt]["prompt"], len(_grpo_images(read[prompt])), self._processor,
            )
            if encoded and _is_conversational_prompt(read[prompt]["prompt"]) else read[prompt]["prompt"]
            for prompt in prompts
        ], texts)
        extra, logged = {}, {}
        rewards = calculate_rewards(
            self._reward_funcs, rows, prompts=reward_prompts, completions=completions,
            completion_ids=completion_ids, trainer_state=self._trainer_state,
            log_extra=lambda column, values: extra.setdefault(column, []).extend(values),
            log_metric=lambda name, value: logged.setdefault(name, []).append(float(value)),
        )
        for name, values in logged.items():
            self._record(name, sum(values) / len(values))
        advantages, reward_stats = group_advantages(
            rewards, self._reward_weights, self.num_generations, self.scale_rewards,
        )
        self._record_generation(lengths, truncated, rewards, reward_stats)
        if self._npr is not None:
            self._npr_record(prompts, rewards)
        kept = ~truncated if self.mask_truncated_completions else np.ones_like(truncated)
        weights = None
        if self.sample_weighting is not None:
            exclude, prompt_level = self.sample_weighting
            weights, excluded = scalerl_sample_weights(
                weighted_rewards(rewards, self._reward_weights), self.num_generations, lengths * kept,
                exclude and bool(self._reward_funcs), prompt_level,  # a teacher alone has no reward variance
            )
            self._record("frac_reward_zero_std_excluded", excluded)
        if self._keep_completions:
            self.completions = {
                # Phi-3 Vision's negative placeholder ids do not decode.
                "prompt": [self._decode(i for i in self._prompt_ids[prompt] if i >= 0) for prompt in prompts],
                "completion": texts,
                "rewards": {
                    reward_function_name(reward_func): rewards[:, column].tolist()
                    for column, reward_func in enumerate(self._reward_funcs)
                },
                "advantage": advantages.tolist(),
                "extra": extra,
            }
        # Shuffled before scoring so each old/reference chunk is one micro-batch at its own width, and a first iteration's ratio is exactly 1 when eager.
        order = self._shuffled(visit, len(prompts))
        # Exactly zero, not TRL's zero std: rewards closer than its tolerance still have a gradient.
        dead = (advantages == 0) & self.skip_zero_advantage
        eager = False
        if self._prefix:
            # Whole groups in each micro-batch; grpo_prefix_grouping admits only layouts whose block is a whole generation.
            size = self.num_generations
            dead_groups = dead.reshape(-1, size).all(axis=1)
            longest = (prompt_lengths + lengths).reshape(-1, size).max(axis=1) * self.group_by_length
            groups = np.array(list(dict.fromkeys(order // size)))
            groups = grpo_row_layout(groups, self._layout_rows // size, lambda g: (dead_groups[g], longest[g]))
            order = (groups[:, None] * size + np.arange(size)).reshape(-1)
        elif self.group_by_length or self.skip_zero_advantage:
            key = lambda row: (dead[row], prompt_lengths[row] + lengths[row] if self.group_by_length else 0)  # noqa: E731
            free = grpo_row_layout(order, self._layout_rows, key)
            if self._families is None:
                order = free
            else:
                # Rows move only between alike images, so families hold; a generation that skips less this way trains eagerly.
                classes = [self._media_class(prompt, encoded[prompt][2] if encoded else ()) for prompt in prompts]
                by_class = grpo_row_layout(order, self._layout_rows, key, classes)
                dead_steps = lambda rows: dead[rows].reshape(-1, self.batch_size).all(axis=1).sum()  # noqa: E731
                eager = bool(dead_steps(free) > dead_steps(by_class))
                order = free if eager else by_class
        skipped = {}
        if self.skip_zero_advantage:
            # The loss's stats for such rows: no KL, no clipping, and their masked completion lengths.
            skipped = {
                slot: self._skipped_stats((lengths * kept)[rows].mean())
                for slot, rows in enumerate(np.split(order, len(order) // self.batch_size))
                if dead[rows].all() and not self.forward_zero_advantage
            }
            self._record("frac_rows_skipped", len(skipped) * self.batch_size / len(order))
        sequences = [
            tuple(self._prompt_ids[prompts[row]]) + tuple(completion_ids[row]) for row in order
        ]
        prompt_lengths = prompt_lengths[order]
        media = [encoded[prompts[row]][1:3] for row in order] if encoded else None
        eager = eager or any(_vlm_batch_carries_audio(inputs) for *_, inputs in encoded.values())
        self._features = None if self.token_advantages else self._shared_image_features(prompts, encoded, order)
        if self._families is not None:
            # A family that left its survey trains eagerly, so its old and reference log-probs are scored eagerly too.
            if not eager and self._step_compiled() and (self.with_old_logps or self.with_reference):
                self._family_drift = self._family_drift or self._generation_family_drift(
                    visit, sequences, prompt_lengths, media,
                )
                eager = self._family_drift is not None
            self._record("frac_generations_eager", eager)
        held = {} if encoded else None
        old = ref = None
        self._eager_generation = eager
        try:
            if self.rollout_old:
                old = [rollout[row] for row in order]
            elif self.with_old_logps:
                old = self._score(
                    lambda batch, lengths, indices, prefix: mx.stop_gradient(
                        self._logps(self._model, batch, lengths, indices, prefix)
                    ),
                    # The retained count reads every row's.
                    visit, sequences, prompt_lengths, media, skipped if self.retained_rs is None else (), self._first_pass_slots, held,
                )
            if self.with_reference:
                ref = self._score(
                    lambda batch, lengths, indices, prefix: self._reference_policy.forward(
                        self._model, batch, lengths,
                        response_scorer=lambda model, batch, lengths: self._reference_logps(model, batch, lengths, indices, prefix),
                    ),
                    visit, sequences, prompt_lengths, media, held=held,
                )
            token_advantages = None
            if self._distillation is not None:
                sampler = None if rollout is None else [rollout[row] for row in order]
                token_advantages = self._distillation_advantages(visit, sequences, prompt_lengths, sampler, kept[order], media)
        finally:
            self._eager_generation = False
        sampling = [rollout[row] for row in order] if self.sampler_logps else None
        return _Generation(
            visit=visit, sequences=sequences, prompt_lengths=prompt_lengths,
            advantages=advantages[order], kept=kept[order].astype(np.int32), old=old, ref=ref,
            generation_tokens=int((lengths * kept).sum()) if self.retained_rs is None
            else self._retained_tokens(old, sampling, prompt_lengths, kept[order]),
            media=media, skipped=skipped,
            weights=None if weights is None else weights[order], eager=eager, features=self._features, vision_inputs=held,
            sampling=sampling,
            heads=None if heads is None else [heads[row] for row in order],
            token_advantages=token_advantages,
        )

    def _distillation_advantages(self, visit, sequences, prompt_lengths, sampler=None, kept=None, media=None):
        """-coef * (log q - log p_teacher) per completion token, zero where either is not finite; q is sampler, else the policy rescored."""
        coef, teacher_logps, terminal = self._distillation
        score = lambda scorer: self._score(  # noqa: E731
            lambda batch, *_: scorer(batch), visit, sequences, prompt_lengths, media,
        )
        # Rollouts sample in eval mode, and one scorer for both sides makes an identical teacher's gap exactly zero.
        flags = generate_module._snapshot_training_flags([module for _, module in self._model.named_modules()])
        try:
            self._model.eval()
            if sampler is None or terminal is not None:
                scored = score(lambda batch: grpo_terminal_logps(
                    self._model, batch, self.score_temperature, terminal, excess=sampler is not None,
                    suppressed=self.sampling.suppressed))
                sampler = scored if sampler is None else [q + e for q, e in zip(sampler, scored)]
            teacher = score(lambda batch: teacher_logps(self._model, batch, terminal, self.sampling.suppressed))
        finally:
            generate_module._restore_training_flags(flags)
        rows, gap, count = [], 0.0, 0
        for row, (q, p, prompt) in enumerate(zip(sampler, teacher, prompt_lengths)):
            with np.errstate(invalid="ignore"):  # a withheld media token is -inf on both sides
                diff = np.asarray(q, np.float32) - np.asarray(p, np.float32)
            diff[:int(prompt) - 1] = 0.0
            diff[~np.isfinite(diff)] = 0.0
            if kept is None or kept[row]:
                gap, count = gap + float(diff.sum()), count + len(diff) - int(prompt) + 1
            rows.append(-float(coef) * diff)
        self._record("distillation/teacher_kl", gap / max(count, 1))
        return rows

    def _retained_tokens(self, old, sampling, prompt_lengths, kept):
        width = max(map(len, old))
        table = lambda rows: mx.array(np.stack([np.pad(row, (0, width - len(row))) for row in rows]))  # noqa: E731
        mask = table([(np.arange(len(row)) >= prompt - 1) * np.float32(keep) for row, prompt, keep in zip(old, prompt_lengths, kept)])
        return int((rollout_rs_keep(table(old) - table(sampling), mask, self.retained_rs) & (mask > 0)).sum().item())

    def _skipped_stats(self, completion_length):
        stats = np.zeros(len(self._loss_metrics) + 1, dtype=np.float32)
        stats[self._loss_metrics.index("completion_length")], stats[-1] = completion_length, 1.0
        return stats

    def _rollout_logps(self, prompts, results, completion_ids):
        """Old log-probs as the rollout sampled each completion id, zero over the prompt, as scoring lays them out."""
        mx.eval([result.logprob_array for result in results])
        rows = []
        for prompt, result, ids in zip(prompts, results, completion_ids):
            sampled = np.array(result.logprob_array.astype(mx.float32))
            if len(sampled) != len(ids):
                raise RuntimeError("Unsloth MLX GRPO: the rollout's log-probs do not line up with its completion.")
            rows.append(np.concatenate([np.zeros(len(self._prompt_ids[prompt]) - 1, np.float32), sampled]))
        return rows

    @property
    def captures(self):
        return self.rollout_old or self.sampler_logps or bool(self.sampler_head)

    def _rollout_heads(self, prompts, results):
        """Each row's sampler head as _rollout_logps lays out its log-probs: id -1 over the prompt."""
        mx.eval([result.logprob_head for result in results])
        rows = []
        for prompt, result in zip(prompts, results):
            ids, logps = np.array(result.logprob_head[0]), np.array(result.logprob_head[1].astype(mx.float32))
            pad = len(self._prompt_ids[prompt]) - 1
            rows.append((np.concatenate([np.full((pad, ids.shape[1]), -1, np.int32), ids.astype(np.int32)]),
                         np.concatenate([np.zeros((pad, ids.shape[1]), np.float32), logps.astype(np.float32)])))
        return rows

    def _reencode(self, prompt, row):
        encoded = _encode_grpo_prompt(
            self._tokenizer, row, self._processor, vision=True, chat_template_kwargs=self.chat_template_kwargs,
        )
        if encoded[0] != self._prompt_ids[prompt]:
            raise ValueError(
                f"Unsloth MLX GRPO: dataset row {prompt} encodes to a different prompt "
                "than when the plan was built; its images must keep their size."
            )
        return encoded

    def warn_rollout_mismatch(self, metrics):
        """CUDA Unsloth's grpo_warn_rollout_mismatch: once a run, on verl's rule of thumb for too large a mismatch."""
        warned, rejected = getattr(self, "_rejected_warned", 0), metrics.get("sampling/importance_sampling_rejected_frac", 0.0)
        level = 2 if rejected >= 1.0 else 1 if rejected >= 0.5 else 0
        if level > warned:
            self._rejected_warned = level
            share = "every answer token" if level == 2 else f"{rejected:.0%} of the answer tokens"
            effect = "these steps learn nothing from their answers" if level == 2 else "only the rest is learned from"
            warnings.warn(
                f"Unsloth MLX GRPO: {share} since the last log was rejected because the trainer and the rollouts differ too "
                f"much (KL per token {metrics.get('sampling/rollout_kl_k3/mean', 0.0):.4f}), so {effect}. Check the sampling "
                "penalties and filters, and quantized KV cache settings, or widen UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD (the clip "
                "limits for a *_mask correction mode).",
                stacklevel=2,
            )
        ess, chi2 = metrics.get("sampling/importance_sampling_ess", 0.0), metrics.get("sampling/rollout_chi2_token", 0.0)
        found = [f"importance sampling ESS {ess:.3f} < 0.3"] * (0.0 < ess < 0.3) + [f"token chi2 {chi2:.3f} > 1.0"] * (chi2 > 1.0)
        if found and not self._mismatch_warned:
            self._mismatch_warned = True
            warnings.warn(
                f"Unsloth MLX GRPO: large train / rollout mismatch ({', '.join(found)}): a few tokens dominate the importance "
                "sampling weights. Check the sampling penalties and filters, and quantized KV cache settings.",
                stacklevel=2,
            )

    def _warn_truncation(self, rate):
        """Warn when the clipped share exceeds UNSLOTH_GRPO_TRUNCATION_WARN, at most every 50 steps; a generation masked whole, once."""
        try:
            threshold = float(os.environ.get("UNSLOTH_GRPO_TRUNCATION_WARN", "0.10"))
        except ValueError:
            threshold = 0.10
        if not self.counts_tokens or threshold <= 0 or rate <= threshold:
            return
        step = int(getattr(self._trainer_state, "global_step", 0))
        limit = f"their length limit (up to {self.sampling.max_tokens} tokens within max_seq_length)"
        if self.mask_truncated_completions and rate >= 1.0:
            if not self._all_masked_warned:
                self._all_masked_warned = True
                warnings.warn(
                    f"Unsloth MLX GRPO: every completion hit {limit} at step {step}, and mask_truncated_completions=True masks "
                    "them all, so the step learns nothing. Raise the limit.", stacklevel=2,
                )
        elif self._truncation_warned is None or step - self._truncation_warned >= 50:
            self._truncation_warned = step
            advice = "" if self.mask_truncated_completions else " or set mask_truncated_completions=True"
            warnings.warn(
                f"Unsloth MLX GRPO: {rate:.0%} of completions hit {limit} at step {step} (warning above {threshold:.0%}, "
                "UNSLOTH_GRPO_TRUNCATION_WARN). Truncation of 10-15% destabilises RL training (ScaleRL, arXiv 2510.13786): "
                f"raise the limit{advice}.", stacklevel=2,
            )

    def _record_generation(self, lengths, truncated, rewards, reward_stats):
        self._warn_truncation(truncated.mean())
        terminated = lengths[~truncated] if (~truncated).any() else np.zeros(1)
        for name, values in (("length", lengths), ("terminated_length", terminated)):
            self._record(f"completions/mean_{name}", values.mean())
            self._record(f"completions/min_{name}", values.min())
            self._record(f"completions/max_{name}", values.max())
        self._record("completions/clipped_ratio", truncated.mean())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for column, reward_func in enumerate(self._reward_funcs):
                name = reward_function_name(reward_func)
                self._record(f"rewards/{name}/mean", np.nanmean(rewards[:, column]))
                self._record(f"rewards/{name}/std", np.nanstd(rewards[:, column], ddof=1))
        for name, value in reward_stats.items():
            self._record(name, value)

    def batch_family(self, index):
        rows = self.batch_size
        held = ((rows, "sequence-1"), "float32")
        # CCE indices are a function of the width, so they name no family of their own.
        family = (
            "grpo_tuple", ((rows, "sequence"), "int32"), ((rows, 2), "int32"),
            ((2,), "float32"), held if self.token_advantages else ((rows,), "float32"), ((rows,), "int32"),
            ((held, ((), "bool")) if self._first_pass_slots else held) if self.with_old_logps else None,
            held if self.with_reference else None,
        )
        if self.sample_weighting is not None:
            family = (*family, ((rows,), "float32"))
        if self.sampler_logps or self.sampler_head:
            family = (*family, held if self.sampler_logps else None)
        if self.sampler_head:
            head = (rows, "sequence-1", self.sampler_head)
            family = (*family, ((head, "int32"), (head, "float32")))
        return family if self._families is None else (*family, self._families[index])

    def set_shape_plan(self, shape_plan):
        if getattr(shape_plan.report, "action", None) not in ("exact", "bucket"):
            raise ValueError("only exact or bucket shape plans can be installed")
        self._shape_plan = shape_plan

    def _planned(self, width, index):
        # Scoring at the training width keeps a first iteration's ratio exactly 1, even after a compile fallback.
        width = self._clear_of_vision_extents(width)
        # A truncated schedule's last generation scores slots it never trains.
        if self._shape_plan is None or self._families is not None and index >= len(self._families):
            return width
        return self._shape_plan.endpoint_for(self.batch_family(index), width)

    def materialize(self, index, *, phase=None):
        """Micro-batch for schedule entry index at its planned width whatever the phase; refetching an entry reuses its generation instead of sampling again."""
        start = self._generation_start(index)
        if self._current is None or self._current.visit != start:
            # Its held vision inputs and image features must not stay alive through the next rollout.
            self._features = self._current = None
            self._current = self._generate(start)
        generation = self._current
        position = ((index - start) % self.steps_per_generation) * self.batch_size
        rows = range(position, min(position + self.batch_size, len(generation.sequences)))
        sequences = [generation.sequences[row] for row in rows]
        width = self._planned(self._width(max(len(sequence) for sequence in sequences)), index)
        batch, lengths = self._pack(sequences, generation.prompt_lengths[position:position + self.batch_size], width)

        def held(values):
            if values is None:
                return None
            table = np.zeros((len(sequences), width - 1), dtype=np.float32)
            for offset, row in enumerate(rows):
                if values[row] is not None:
                    table[offset, :len(values[row])] = values[row]
                elif index - start >= self.steps_per_generation:
                    raise RuntimeError("Unsloth MLX GRPO: a first pass's log-probs were not kept as the old ones.")
            return mx.array(table)

        advantages = mx.array(generation.advantages[position:position + self.batch_size])
        if generation.token_advantages is not None:
            advantages = advantages[:, None] + held(generation.token_advantages)
        old = held(generation.old)
        if old is not None and self._first_pass_slots:
            old = (old, mx.array(generation.old[position] is not None))

        media = None if generation.media is None else generation.media[position:position + self.batch_size]
        features = None if generation.features is None else generation.features[position:position + self.batch_size]
        # The shared prompt carries each group's images, so the rows' own batch skips the processor.
        prefix = self._prefix_ids(batch, lengths, media, features)
        normalizers = [self.steps_per_generation, generation.generation_tokens]
        if self.entropy_bonus is not None:
            normalizers.append(self.entropy_bonus)
        materialized = (
            self._inputs(batch, lengths, media, ids_only=prefix is not None, features=features,
                         held=generation.vision_inputs, key=(position, width)), mx.array(lengths),
            mx.array(normalizers, dtype=mx.float32),
            advantages, mx.array(generation.kept[position:position + self.batch_size]),
            old, held(generation.ref),
        )
        if self._families is not None and phase is not None and self._family_drift is None and not generation.eager:
            divergence = _vlm_family_divergence(self._families[index], self._vision_family(materialized[0])[0])
            if divergence is not None:
                self._family_drift = f"batch {index}: {divergence}"
        indices = self._cce_indices(lengths, width)
        weights = generation.weights
        weights = None if weights is None else mx.array(weights[position:position + self.batch_size])
        if self.sampler_head:
            ids = np.full((len(sequences), width - 1, self.sampler_head), -1, np.int32)
            logps = np.zeros(ids.shape, np.float32)
            for offset, row in enumerate(rows):
                row_ids, row_logps = generation.heads[row]
                ids[offset, :len(row_ids)], logps[offset, :len(row_ids)] = row_ids, row_logps
            return (*materialized, indices, weights, prefix if self._prefix else None, held(generation.sampling),
                    (mx.array(ids), mx.array(logps)))
        if self.sampler_logps:
            return (*materialized, indices, weights, prefix if self._prefix else None, held(generation.sampling))
        if self._prefix:
            return (*materialized, indices, weights, prefix)
        if weights is not None:
            return (*materialized, indices, weights)
        return materialized if indices is None else (*materialized, indices)

    def runs_eager(self, index):
        """Whether a compiled run trains this micro-step eagerly: its generation laid out freely or drifted."""
        generation = self._current
        return generation is not None and generation.visit == self._generation_start(index) and generation.eager

    def skipped_stats(self, index):
        """Stats of a materialized micro-step whose rows all have advantage exactly 0, which the trainer counts unrun."""
        generation = self._current
        if generation is None or generation.visit != self._generation_start(index):
            return None
        return generation.skipped.get((index - generation.visit) % self.steps_per_generation)

    def __getitem__(self, index):
        return self.materialize(index)

    def __iter__(self):
        # One pass, sampling afresh: an evaluation never reuses an earlier one's rollouts.
        self._current = None
        return (self.materialize(index) for index in range(len(self)))


def _encode_grpo_prompts(
    dataset, tokenizer, sampling, max_seq_length, max_prompt_length, processor=None, vision=None,
    chat_template_kwargs=None,
):
    if getattr(tokenizer, "eos_token_id", None) is None:
        raise ValueError("Unsloth MLX GRPO: the tokenizer needs an eos_token_id to stop on.")
    if vision is None:
        rows = (dataset[index] for index in range(len(dataset)))
        vision = processor is not None and any(_grpo_has_media(row) for row in rows if isinstance(row, Mapping))
    prompt_ids, max_tokens, signatures = [], [], []
    long_prompts = capped = 0
    has_chat = holds_images = False
    for index in range(len(dataset)):
        row = dataset[index]
        if not isinstance(row, Mapping) or "prompt" not in row:
            raise ValueError(
                f"Unsloth MLX GRPO: dataset row {index} has no prompt column."
            )
        # TRL tokenizes prompts with add_special_tokens=False: a chat template supplies its own BOS.
        ids, _, images, inputs = _encode_grpo_prompt(tokenizer, row, processor, vision, chat_template_kwargs)
        signatures.append(None if inputs is None else _media_signature(inputs, len(ids)))
        has_chat = has_chat or _is_conversational_prompt(row["prompt"])
        holds_images = holds_images or bool(images)
        if not ids or len(ids) >= max_seq_length:
            raise ValueError(
                f"Unsloth MLX GRPO: dataset row {index} encodes to a {len(ids)}-token "
                f"prompt, which leaves no room to generate within max_seq_length="
                f"{max_seq_length}. Filter the dataset or raise max_seq_length."
            )
        room = max_seq_length - len(ids)
        capped += room < sampling.max_tokens
        long_prompts += max_prompt_length is not None and len(ids) > max_prompt_length
        prompt_ids.append(ids)
        max_tokens.append(min(sampling.max_tokens, room))
    if vision and not holds_images:  # an empty image column: TRL trains such batches as text
        return _encode_grpo_prompts(
            dataset, tokenizer, sampling, max_seq_length, max_prompt_length, processor, False, chat_template_kwargs,
        )
    if long_prompts:
        warnings.warn(
            f"Unsloth MLX GRPO: {long_prompts} prompt(s) exceed max_prompt_length="
            f"{max_prompt_length}, which is not enforced (as on CUDA Unsloth and TRL "
            ">= 0.26); filter the dataset to bound prompt length.",
            stacklevel=3,
        )
    if capped:
        warnings.warn(
            f"Unsloth MLX GRPO: {capped} prompt(s) leave fewer than "
            f"{sampling.max_tokens} tokens within max_seq_length={max_seq_length}; "
            "their completions are capped to the room left.",
            stacklevel=3,
        )
    return prompt_ids, max_tokens, vision, signatures, has_chat


def create_grpo_batch_plan(
    dataset, tokenizer, *, num_generations, batch_size, steps_per_generation,
    num_iterations, grad_accum, sampling, max_seq_length, score_temperature=None, scale_rewards="group",
    mask_truncated_completions=False, with_reference=False, max_prompt_length=None,
    shuffle=True, seed=None, num_batches=None, num_epochs=None, processor=None, model_config=None,
    group_by_length=False, skip_zero_advantage=False, forward_zero_advantage=False, sample_weighting=None,
    prefix_grouping=False,
    first_pass_old_logps=False,
    rollout_logprobs_as_old=False, sampler_logprobs=False, score_old_logps=False, sampler_head=0,
    untruncated_logprobs=False, truncated_support=None, retained_rs=None, vllm_placeholders=None, token_advantages=False,
    chat_template_kwargs=None,
):
    """batch_size counts completions, not prompts."""
    if processor is not None:
        tokenizer = _get_processor_tokenizer(processor)
    prompt_ids, max_tokens, vision, signatures, has_chat = _encode_grpo_prompts(
        dataset, tokenizer, sampling, max_seq_length, max_prompt_length, processor,
        chat_template_kwargs=chat_template_kwargs,
    )
    if batch_size * steps_per_generation % num_generations:
        raise ValueError(
            f"Unsloth MLX GRPO: a generation of {batch_size * steps_per_generation} "
            f"completions is not divisible by num_generations={num_generations}."
        )
    chunk = batch_size * steps_per_generation // num_generations
    repeats = steps_per_generation * num_iterations
    score_temperature = sampling.temperature if score_temperature is None else score_temperature
    rollout_old = bool(rollout_logprobs_as_old)
    sampler_logps = bool(sampler_logprobs) and not rollout_old
    # Only where the correction it serves is on; the retained count needs pi_old before the generation's first step.
    score_old_logps = (score_old_logps or retained_rs is not None) and sampler_logps
    # Score centering's metrics are taken over every micro-step, as CUDA Unsloth's.
    forward_zero_advantage = forward_zero_advantage or bool(sampler_head)
    # Bypass batches take pi_old from the rollout whatever the schedule, as CUDA Unsloth; score_old_logps scores it apart.
    with_old_logps = grad_accum % repeats != 0 or rollout_old or score_old_logps
    # Windows restart with generations, which open a multiple of gcd(repeats, grad_accum) micro-steps in.
    first_pass = math.gcd(repeats, grad_accum) if first_pass_old_logps and with_old_logps and not (rollout_old or score_old_logps) else 0
    order = _RepeatSamplerOrder(len(prompt_ids), _normalize_seed(seed), shuffle)
    npr = _npr_settings()

    def batches_for_epoch(epoch):
        prompts = order(0 if npr else epoch)  # No-Positive-Resampling draws each later epoch as it starts
        return _grpo_batches(prompts, chunk, repeats)

    schedule, cycle_length = _finite_batch_schedule(
        batches_for_epoch, num_batches=num_batches, num_epochs=num_epochs,
        grad_accum=grad_accum,
    )
    if not cycle_length:
        raise ValueError(
            f"Unsloth MLX GRPO: the dataset has {len(prompt_ids)} prompt(s), fewer "
            f"than the {chunk} one generation samples from."
        )
    return GRPOBatchPlan(
        dataset, tokenizer, prompt_ids, max_tokens, schedule,
        cycle_length=cycle_length, num_generations=num_generations,
        batch_size=batch_size, steps_per_generation=steps_per_generation,
        num_iterations=num_iterations, sampling=sampling,
        score_temperature=score_temperature, scale_rewards=scale_rewards,
        mask_truncated_completions=mask_truncated_completions,
        with_old_logps=with_old_logps, with_reference=with_reference,
        max_seq_length=max_seq_length, seed=_normalize_seed(seed),
        processor=processor, model_config=model_config, vision=vision, rollout_old=rollout_old, has_chat=has_chat,
        group_by_length=group_by_length, layout_block=math.gcd(steps_per_generation, grad_accum),
        skip_zero_advantage=skip_zero_advantage, forward_zero_advantage=forward_zero_advantage,
        sample_weighting=sample_weighting, media_signatures=signatures,
        prefix_grouping=prefix_grouping, first_pass_slots=first_pass,
        sampler_logps=sampler_logps, sampler_head=sampler_head, untruncated_logps=untruncated_logprobs,
        truncated_support=truncated_support, retained_rs=retained_rs, vllm_placeholders=vllm_placeholders,
        no_positive_resampling=None if npr is None else (*npr, order, chunk), token_advantages=token_advantages,
        chat_template_kwargs=chat_template_kwargs,
    )



def create_grpo_eval_plan(
    dataset, tokenizer, *, num_generations, batch_size, sampling, max_seq_length,
    score_temperature=None, scale_rewards="group", mask_truncated_completions=False,
    with_reference=False, max_prompt_length=None, seed=None, processor=None, model_config=None, sample_weighting=None,
    rollout_logprobs_as_old=False, sampler_logprobs=False, sampler_head=0, untruncated_logprobs=False,
    truncated_support=None, vllm_placeholders=None, token_advantages=False,
    chat_template_kwargs=None,
):
    """Uses its own seed stream and does not advance num_input_tokens_seen."""
    if processor is not None:
        tokenizer = _get_processor_tokenizer(processor)
    prompt_ids, max_tokens, vision, _, has_chat = _encode_grpo_prompts(
        dataset, tokenizer, sampling, max_seq_length, max_prompt_length, processor,
        chat_template_kwargs=chat_template_kwargs,
    )
    seed = _normalize_seed(seed)
    order = _RepeatSamplerOrder(len(prompt_ids), seed, True)(0)
    chunk = batch_size // num_generations
    schedule = tuple(tuple(order[start:start + chunk]) for start in range(0, len(order), chunk))
    score_temperature = sampling.temperature if score_temperature is None else score_temperature
    rollout_old = bool(rollout_logprobs_as_old)
    return GRPOBatchPlan(
        dataset, tokenizer, prompt_ids, max_tokens, schedule,
        cycle_length=len(schedule), num_generations=num_generations,
        batch_size=batch_size, steps_per_generation=1, num_iterations=1,
        sampling=sampling, score_temperature=score_temperature,
        scale_rewards=scale_rewards, mask_truncated_completions=mask_truncated_completions,
        with_old_logps=rollout_old, with_reference=with_reference, max_seq_length=max_seq_length,
        seed=_derived_seed(seed, 1), counts_tokens=False, sample_weighting=sample_weighting,
        processor=processor, model_config=model_config, vision=vision, rollout_old=rollout_old, has_chat=has_chat,
        sampler_logps=bool(sampler_logprobs) and not rollout_old, sampler_head=sampler_head,
        untruncated_logps=untruncated_logprobs,
        truncated_support=truncated_support, vllm_placeholders=vllm_placeholders, token_advantages=token_advantages,
        chat_template_kwargs=chat_template_kwargs,
    )

_GENERATION_KWARGS = (
    "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "max_new_tokens",
    "do_sample",
)


def grpo_sampling(config, vllm=False):
    """Rollout sampling a GRPO config asks for; generation_kwargs override the named fields, as TRL's GenerationConfig does."""
    kwargs = dict(config.generation_kwargs or {})
    unsupported = sorted(set(kwargs) - set(_GENERATION_KWARGS))
    if unsupported:
        raise ValueError(
            f"Unsloth MLX: generation_kwargs {unsupported} are not supported; "
            f"MLX rollouts take {', '.join(_GENERATION_KWARGS)}."
        )
    if kwargs.pop("do_sample", True) is not True:
        raise ValueError("Unsloth MLX GRPO: GRPO samples its completions, so do_sample must be True.")
    sampling = GRPOSampling(
        max_tokens=kwargs.pop("max_new_tokens", config.max_completion_length),
        **{
            name: kwargs.get(name, getattr(config, name))
            for name in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
        },
    )
    if not vllm:
        return sampling
    params = vllm_rollout_params(sampling, None, config.vllm_sampling_params)
    return dataclasses.replace(
        sampling, temperature=sampling.temperature and max(sampling.temperature, 0.01),  # vLLM's floor
        top_p=0.0 if params["temperature"] == 0 else params["top_p"],
        top_k=max(params["top_k"], 0) or None, min_p=params["min_p"] or None,
        repetition_penalty=params["repetition_penalty"], min_p_first=True,
    )


def grpo_objective(config, *, rollout_logps_as_old=False, importance_sampling=False, score_centering=0, truncated_support=None):
    """rollout_logps_as_old and importance_sampling are the batch plan's decisions, not the config's requests."""
    rollout_rs = parse_rollout_rs(
        os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS", ""), os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", ""),
    )
    metrics = os.environ.get("UNSLOTH_GRPO_ROLLOUT_METRICS", "").strip().lower()
    every_row = metrics in ("1", "true", "yes", "on")
    # TRL scores at the configured temperature whatever generation_kwargs sample at.
    objective = GRPOObjective(
        loss_type=config.loss_type, beta=float(config.beta), epsilon=config.epsilon,
        epsilon_high=config.epsilon_high, delta=config.delta,
        importance_sampling_level=config.importance_sampling_level,
        temperature=config.temperature, max_completion_length=config.max_completion_length,
        **{name: float(getattr(config, name)) for name in _SAPO_VESPO_FIELDS},
        sampler_kl_coef=float(config.unsloth_sampler_kl_coef or 0.0),
        sampler_kl_estimator=config.unsloth_sampler_kl_estimator or "k1",
        top_entropy_quantile=float(config.top_entropy_quantile),
        entropy_coef=float(config.entropy_coef or 0.0),
        use_adaptive_entropy=bool(getattr(config, "use_adaptive_entropy", False)),
        use_bias_correction_kl=bool(getattr(config, "use_bias_correction_kl", False)),
        off_policy_mask_threshold=_optional_float(getattr(config, "off_policy_mask_threshold", None)),
        rollout_rs=rollout_rs, rollout_rs_retained=bool(
            rollout_rs is not None and (rollout_logps_as_old or importance_sampling) and _rollout_rs_retained()
        ),
        kl_cap=os.environ.get("UNSLOTH_GRPO_KL_CAP", "clamp").strip().lower() or "clamp",
        rollout_logps_as_old=rollout_logps_as_old, importance_sampling_correction=importance_sampling,
        score_centering=score_centering, truncated_support=truncated_support,
        rollout_metrics=metrics == "" or every_row, rollout_metrics_all_rows=every_row,
    )
    if objective.reads_importance_sampling:  # a run that reads no weight never parses their settings
        objective = dataclasses.replace(objective, **grpo_importance_sampling(config))
    if rollout_logps_as_old and objective.delta is None:  # verl's dual clip (clip_ratio_c = 3.0), as CUDA Unsloth
        objective = dataclasses.replace(objective, delta=3.0)
    return objective


def _rollout_rs_retained():
    value = (os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", "") or "original").strip().lower()
    if value not in ("original", "retained"):
        raise ValueError(f"Unsloth MLX GRPO: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE must be 'original' or 'retained', got {value!r}.")
    return value == "retained"


def grpo_retained_rs(config, objective):
    """rollout_rs where the loss divides by the whole generation's retained tokens, else None; CUDA Unsloth's refusals."""
    if not objective.rollout_rs_retained:
        return None
    if grpo_sample_weighting(config) is not None:
        raise ValueError(
            "Unsloth MLX GRPO: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot combine with GRPO sample weights, which "
            "fix the normaliser at generation."
        )
    if objective.loss_type not in TOKEN_NORMALIZED_LOSS_TYPES:  # counted per row or micro-batch in the loss
        return None
    if objective.rollout_logps_as_old:
        raise ValueError(
            "Unsloth MLX GRPO: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained with cispo / dapo / vespo needs old-policy "
            "log-probs scored at generation, not rollout_logprobs_as_old."
        )
    return objective.rollout_rs


def grpo_importance_sampling(config):
    """CUDA Unsloth's IS mode and clip bounds: TRL's (0, cap) when clip_max is unset; UNSLOTH_GRPO_VLLM_IS_CLIP is 'lower_upper', either side empty."""
    mode = (os.environ.get("UNSLOTH_GRPO_VLLM_IS_MODE", "") or getattr(config, "vllm_importance_sampling_mode", None)
            or "token_truncate")
    low = getattr(config, "vllm_importance_sampling_clip_min", None)
    high = getattr(config, "vllm_importance_sampling_clip_max", None)
    cap = getattr(config, "vllm_importance_sampling_cap", 2.0)
    if high is None and cap is not None:
        low, high = 0.0, cap
    spec = os.environ.get("UNSLOTH_GRPO_VLLM_IS_CLIP", "")
    if spec:
        if "_" not in spec:
            raise ValueError(
                f"Unsloth MLX GRPO: UNSLOTH_GRPO_VLLM_IS_CLIP must be 'lower_upper' (either side may be empty, "
                f"e.g. '_{spec}' for an upper cap), got {spec!r}."
            )
        low, _, high = spec.partition("_")
        low = float(low) if low.strip() else None
        high = float(high) if high.strip() else None
        if (low is not None and not 0 <= low < math.inf) or (high is not None and not 0 < high < math.inf):
            raise ValueError(f"Unsloth MLX GRPO: UNSLOTH_GRPO_VLLM_IS_CLIP needs a finite lower >= 0 and upper > 0, got {spec!r}.")
        if low is not None and high is not None and low >= high:
            raise ValueError(f"Unsloth MLX GRPO: UNSLOTH_GRPO_VLLM_IS_CLIP lower bound must be below the upper bound in {spec!r}.")
    return {
        "vllm_importance_sampling_mode": mode,
        "vllm_importance_sampling_clip_min": low, "vllm_importance_sampling_clip_max": high,
    }


def _replay_blockers(config, sampling, vllm):
    """What a rollout sampled with that the trainer's scoring does not replay."""
    user = _vllm_overrides(config.vllm_sampling_params) if vllm else {}
    blockers = [f"vllm_sampling_params.{name}" for name in _VLLM_UNREPLAYED if user.get(name)]
    if sampling.repetition_penalty != 1.0:
        blockers.append(f"repetition_penalty={sampling.repetition_penalty}")
    if sampling.temperature != config.temperature:
        blockers.append(f"rollout temperature={sampling.temperature} != trainer temperature={config.temperature}")
    return blockers


def grpo_score_centering_k(config, *, vllm=False, kept_set=False, warn=True):
    """Head size k UNSLOTH_GRPO_SCORE_CENTERING asks for (0 / off, 1 / on = 32, an integer >= 2 = k), 0 where it cannot
    center the loss's own score: REINFORCE only, on the sampler's own distribution, IS-weighted only under the bypass."""
    value = os.environ.get("UNSLOTH_GRPO_SCORE_CENTERING", "0").strip().lower()
    if value in ("", "0", "false", "off", "no"):
        return 0
    try:
        k = 32 if value in ("1", "true", "on", "yes") else int(value)
    except ValueError:
        k = 0
    if k < 2:
        raise ValueError(f"Unsloth MLX GRPO: UNSLOTH_GRPO_SCORE_CENTERING must be 0, 1 or a head size k >= 2, got {value!r}.")
    sampling = grpo_sampling(config, vllm)
    blockers = _replay_blockers(config, sampling, vllm)
    reason = (
        "needs loss_type='reinforce'" if config.loss_type != "reinforce"
        else "needs full-vocabulary trainer log-probs, but kept-set scoring is on (set UNSLOTH_GRPO_TRUNCATED_SUPPORT=0, "
             "or sample without top-k / top-p / min-p)" if kept_set
        else "with importance sampling correction needs rollout_logprobs_as_old, so the head and the sampled token "
             "share one weight" if config.vllm_importance_sampling_correction and not config.rollout_logprobs_as_old
        else "needs the sampler's own log-probs, but the rollouts record them from before top-k / top-p / min-p (set "
             "UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS=0, or sample without those filters)"
        if grpo_untruncated_logprobs(config) and _filtered(sampling)
        else "needs the sampler's q to be the policy's own distribution, but the rollouts use " + ", ".join(blockers)
        if blockers
        else None
    )
    if reason and warn:
        warnings.warn(f"Unsloth MLX GRPO: score centering {reason}; it is off.", stacklevel=2)
    return 0 if reason else k


def _truncated_support_setting():
    value = os.environ.get("UNSLOTH_GRPO_TRUNCATED_SUPPORT", "").strip().lower()
    return "on" if value in ("1", "true", "yes", "on") else "off" if value in ("0", "false", "no", "off") else "default"


def grpo_truncated_support(config, *, vllm=False):
    """The rollouts' filters UNSLOTH_GRPO_TRUNCATED_SUPPORT=1 scores over, else None (with a warning where the kept set cannot be rebuilt)."""
    sampling = grpo_sampling(config, vllm)
    if _truncated_support_setting() != "on" or not _filtered(sampling) or grpo_untruncated_logprobs(config):
        return None
    repeats = config.steps_per_generation * config.num_iterations
    blockers = _replay_blockers(config, sampling, vllm) + [f"beta={config.beta} scores a reference model"] * (
        float(config.beta) != 0.0
    ) + [
        f"num_iterations={config.num_iterations} / steps_per_generation={config.steps_per_generation} reuse rollouts "
        "across optimizer steps"
    ] * (config.gradient_accumulation_steps % repeats != 0)
    if blockers:
        warnings.warn(
            f"Unsloth MLX GRPO: ignoring UNSLOTH_GRPO_TRUNCATED_SUPPORT=1 because {', '.join(blockers)}, so the trainer "
            "cannot rebuild the rollouts' top-k / top-p / min-p kept set. Scoring over the full vocabulary instead.",
            stacklevel=2,
        )
        return None
    return GRPOSampling(top_k=sampling.top_k, top_p=sampling.top_p, min_p=sampling.min_p, min_p_first=sampling.min_p_first)


def grpo_warn_full_vocabulary_scoring(config, plan):
    """CUDA Unsloth's warning for unset UNSLOTH_GRPO_TRUNCATED_SUPPORT when kept-set rows reach the bypass ratio, IS correction or off-policy mask."""
    sampling, mask = plan.sampling, _optional_float(getattr(config, "off_policy_mask_threshold", None)) is not None
    reads = plan.rollout_old or plan.sampler_logps and (bool(config.vllm_importance_sampling_correction) or mask)
    if _truncated_support_setting() != "default" or not reads or not _filtered(sampling) or plan.untruncated_logps:
        return
    warnings.warn(
        f"Unsloth MLX GRPO: rollouts sample with top_k={sampling.top_k}, top_p={sampling.top_p}, min_p={sampling.min_p}, "
        "so their log-probs are renormalised over the kept tokens while the trainer scores the full vocabulary: the "
        "importance ratio / off-policy mask sees a systematic gap of log(kept probability mass) per token. Set "
        "UNSLOTH_GRPO_TRUNCATED_SUPPORT=1 to score the trainer over the same kept set (this also trains the kept-set "
        "renormalised policy, whose gradient is zero where one token is kept), or =0 to silence this.",
        stacklevel=2,
    )


def grpo_warn_unreplayed_penalties(config, vllm=False):
    """CUDA Unsloth's warning for penalties the sampler applies before it records its log-probs, here also for banned tokens."""
    penalty = grpo_sampling(config, vllm).repetition_penalty
    user = _vllm_overrides(config.vllm_sampling_params) if vllm else {}
    found = [f"repetition_penalty={penalty}"] * (penalty != 1.0) + [name for name in _VLLM_UNREPLAYED if user.get(name)]
    reads = [name for name, value in (
        ("importance sampling correction", config.vllm_importance_sampling_correction),
        ("rollout_logprobs_as_old", config.rollout_logprobs_as_old),
        ("off_policy_mask_threshold", _optional_float(config.off_policy_mask_threshold) is not None),
        ("unsloth_sampler_kl_coef", config.unsloth_sampler_kl_coef),
    ) if value]
    if reads and found:
        warnings.warn(
            f"Unsloth MLX GRPO: rollouts use {', '.join(found)} with {', '.join(reads)} "
            "requested. The sampler applies it before it records its log-probs and the trainer does not replay it, so "
            "an importance ratio also corrects for it, and the off-policy mask and sampler KL count it as drift.",
            stacklevel=2,
        )


_SAPO_VESPO_FIELDS = (
    "sapo_temperature_pos", "sapo_temperature_neg",
    "vespo_k_pos", "vespo_lambda_pos", "vespo_k_neg", "vespo_lambda_neg",
)


def grpo_layout_options(objective, *, distributed=False):
    """bnpo and entropies normalize per micro-batch, so are not regrouped; a zero-advantage row has no gradient only without a KL term."""
    regroup = objective.loss_type != "bnpo" and not objective.scores_entropy
    return {
        "group_by_length": regroup,
        "skip_zero_advantage": not distributed and objective.beta == 0 and objective.sampler_kl_coef == 0 and regroup,
        # The same layout, without skipping a forward; a sequence-level bypass measures nothing.
        "forward_zero_advantage": objective.rollout_metrics_all_rows and (
            objective.importance_sampling_correction
            or objective.rollout_logps_as_old and objective.importance_sampling_level == "token"
        ),
    }


def grpo_prefix_grouping(
    config, *, distributed=False, model=None, announced=None, hint=True, score_centering=0, truncated_support=None,
):
    """prefix_grouper=None turns it on for the text models it fits; True warns why it is refused."""
    asked = config.prefix_grouper
    if asked is False or (not asked and model is None):
        return False
    batch_size, size = config.per_device_train_batch_size, config.num_generations
    checks = (
        (config.loss_type == "bnpo", "loss_type='bnpo' normalizes each micro-batch by its own tokens"),
        (grpo_objective(config).scores_entropy, "entropies are scored on the full logits"),
        (score_centering, "score centering scores the full logits"),
        (truncated_support, "kept-set scoring scores the full logits"),
        (batch_size % size, f"per_device_train_batch_size={batch_size} holds no whole groups of num_generations={size}"),
        (config.gradient_accumulation_steps % config.steps_per_generation,
         f"a generation's {config.steps_per_generation} micro-steps span several optimizer steps"),
        (distributed, "distributed processes split each generation"),
        (getattr(config, "neftune_noise_alpha", 0), "NEFTune draws its noise per row"),
    )
    problem = next((message for failed, message in checks if failed), None)
    if problem is None and model is not None:
        scorer = _make_preference_cce_scorer(model, temperature=config.temperature) if config.use_cce else None
        problem = grpo_prefix_problem(model, scorer, config.max_seq_length, dropout_disabled=config.disable_dropout)
    # A vision model gives up its compiled step for the shared prompt, so that trade stays the caller's.
    vision = not asked and problem is None and _is_vlm_model(model)
    message = None
    if asked:
        message = problem and f"Unsloth MLX GRPO: prefix_grouper is off, since {problem}."
    elif vision and hint:
        message = _PREFIX_VLM_HINT.format(size)
    if message and message not in (announced or ()):
        if not asked:
            print(message)
        else:
            # Every rank warns: an "error" filter raising on rank 0 alone would hang the others in a collective.
            caller = sys._getframe(1)
            warnings.warn_explicit(
                message, UserWarning, caller.f_code.co_filename, caller.f_lineno,
                module=caller.f_globals.get("__name__"), registry={},
            )
        if announced is not None:
            announced.add(message)
    return problem is None and not vision


_PREFIX_VLM_HINT = (
    "Unsloth: prefix_grouper=True would run each shared prompt and its images once for its {} completions, in "
    "micro-batches whose prompts share enough tokens; measured at num_generations=8: 12% (Qwen3.5) to 47% (Gemma 4) "
    "less GRPO training time on image prompts."
)
_PREFIX_MAX_SHAPES = 64
# mlx-lm stacks whose attention applies RoPE at cache.offset and masks through cache.make_mask on every layer.
_PREFIX_MODEL_TYPES = ("llama", "qwen2", "qwen3")
# mlx-vlm stacks whose caches the shared-prompt forward covers: qwen3_5's linear attention, gemma4's windows, K/V.
_PREFIX_VLM_MODEL_TYPES = ("qwen3_5", "gemma4")


def grpo_stochastic_forward(model, config):
    """Whether a training forward draws noise: active LoRA dropout or NEFTune."""
    from . import utils

    if float(getattr(config, "neftune_noise_alpha", 0.0) or 0.0) > 0:
        return True
    return not getattr(config, "disable_dropout", False) and any(
        utils._get_mlx_dropout_probability(getattr(module, "dropout", None)) > 0
        for _, module in utils.iter_mlx_lora_modules(model)
    )


def grpo_prefix_problem(model, scorer, max_seq_length, *, dropout_disabled=False):
    """Why a shared-prompt forward cannot run model, or None."""
    from . import utils

    if scorer is None:
        return "it scores through the runtime CCE head, which use_cce=False or this model's head rules out"
    backbone = utils._get_text_backbone(model)
    # mlx-vlm's qwen3_5 wrapper keeps its type only on its config.
    model_type = getattr(model, "model_type", None) or utils._config_get(getattr(model, "config", None), "model_type")
    types = _PREFIX_VLM_MODEL_TYPES if utils._is_vlm_model(model) else _PREFIX_MODEL_TYPES
    if model_type not in types or backbone is None:
        return (
            f"model_type={model_type!r} is not one of {', '.join(_PREFIX_MODEL_TYPES)}, "
            f"or {', '.join(_PREFIX_VLM_MODEL_TYPES)} as a vision model"
        )
    if getattr(model, "_unsloth_text_only_vlm", False):
        return "it is a text-only load of a vision model, which this forward does not cover"
    ropes = utils._length_dependent_ropes(backbone)
    if ropes:
        return f"its RoPE ({', '.join(ropes)}) may depend on the forward's length, not only the position"
    if utils._shared_kv_slot_count(model):
        return "this mlx-vlm leaves its K/V sharing to Unsloth's own slots, which cannot hold a shared prompt"
    if any(getattr(layer, "enable_moe", False) for layer in backbone.layers):
        return "its mixture-of-experts layers are not covered"
    window = getattr(backbone, "sliding_window", None)
    if any(getattr(layer, "use_sliding", False) for layer in backbone.layers) and (window or 0) < max_seq_length:
        return f"its {window}-token sliding window is shorter than max_seq_length={max_seq_length}"
    if not dropout_disabled and any(
        utils._get_mlx_dropout_probability(getattr(module, "dropout", None)) > 0
        for _, module in utils.iter_mlx_lora_modules(model)
    ):
        return "LoRA dropout would draw one mask over each shared prompt instead of one per row"
    return None


def _is_torch_module(func):
    torch = sys.modules.get("torch")  # a caller holding a torch module has imported torch
    return torch is not None and isinstance(func, torch.nn.Module)


def _torch_accelerator():
    import torch
    return torch.device("mps") if torch.backends.mps.is_available() else None


class _RewardModel:
    def __init__(self, model, tokenizer, trust_remote_code=False, place=False, model_init_kwargs=None):
        model.eval()
        device = _torch_accelerator() if place else None
        if device is not None and getattr(model, "hf_device_map", None) is None:
            model.to(device)
        if tokenizer is None:
            from transformers import AutoTokenizer
            keys = ("token", "cache_dir", "local_files_only", "force_download", "subfolder", "trust_remote_code")
            options = {k: v for k, v in (model_init_kwargs or {}).items() if k in keys}
            options.setdefault("trust_remote_code", trust_remote_code)
            tokenizer = AutoTokenizer.from_pretrained(model.config._name_or_path, **options)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
        if hasattr(model.config, "get_text_config"):  # Gemma 3 pools by the nested text config's pad_token_id
            model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
        self.model, self.tokenizer = model, tokenizer
        self.chat_template_kwargs = {}
        self.__name__ = model.config._name_or_path.split("/")[-1]

    def __call__(self, prompts, completions, **_):
        import torch
        # The completion, not the prompt: an assistant-only prompt is empty once its turn moves into the completion.
        texts = [
            self.tokenizer.apply_chat_template(
                prompt + completion, tokenize=False, **{"tools": None, **self.chat_template_kwargs},
            )
            if _is_conversational_prompt(completion) else prompt + completion
            for prompt, completion in zip(prompts, completions)
        ]
        inputs = self.tokenizer(
            text=texts, return_tensors="pt", padding=True, padding_side="right",
            add_special_tokens=False,
        )
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            logits = self.model(**{key: value.to(device) for key, value in inputs.items()}).logits
        return logits[:, 0].float().tolist()


def _load_reward_model(name, model_init_kwargs=None, trust_remote_code=False):
    # TRL drops the policy's revision: it names a commit in the policy's own repo.
    kwargs = {key: value for key, value in (model_init_kwargs or {}).items() if key != "revision"}
    kwargs.setdefault("trust_remote_code", trust_remote_code)
    kwargs["num_labels"] = 1
    try:
        from transformers import AutoModelForSequenceClassification
        return AutoModelForSequenceClassification.from_pretrained(name, **kwargs)
    except ImportError as error:
        raise ImportError(
            f"Unsloth MLX GRPO: reward function {name!r} names a Hugging Face "
            "sequence-classification model, which needs torch and transformers."
        ) from error


def grpo_reward_funcs(reward_funcs, reward_processing_classes=None, *, model_init_kwargs=None, trust_remote_code=False):
    """TRL's reward_funcs: callables, torch reward models, or their ids, each model paired with its entry of reward_processing_classes."""
    if model_init_kwargs and "use_auth_token" in model_init_kwargs:
        model_init_kwargs = dict(model_init_kwargs)
        legacy = model_init_kwargs.pop("use_auth_token")
        if legacy is not None:
            if model_init_kwargs.get("token") is not None:
                raise ValueError("Set only one of token and use_auth_token for the reward model.")
            model_init_kwargs["token"] = legacy
    funcs = list(reward_funcs) if isinstance(reward_funcs, (list, tuple)) else [reward_funcs]
    if not funcs:
        raise ValueError("Unsloth MLX GRPO: reward_funcs needs at least one reward function.")
    if reward_processing_classes is None:
        tokenizers = [None] * len(funcs)
    elif isinstance(reward_processing_classes, (list, tuple)):
        tokenizers = list(reward_processing_classes)
    else:
        tokenizers = [reward_processing_classes]
    if len(tokenizers) != len(funcs):
        raise ValueError(
            f"Unsloth MLX GRPO: {len(tokenizers)} reward_processing_classes for "
            f"{len(funcs)} reward functions."
        )
    for index, func in enumerate(funcs):
        by_id = isinstance(func, str)
        if by_id:
            func = _load_reward_model(func, model_init_kwargs, trust_remote_code)
        if _is_torch_module(func):
            funcs[index] = _RewardModel(func, tokenizers[index], trust_remote_code, place=by_id,
                                        model_init_kwargs=model_init_kwargs if by_id else None)
        elif not callable(func) or hasattr(func, "parameters"):
            raise ValueError(
                f"Unsloth MLX GRPO: reward function {func!r} is neither a callable nor a "
                "torch reward model. Wrap an MLX model in a function that returns one "
                "reward per completion."
            )
    return funcs


_SCALERL_LOSS_TYPES = ("bnpo", *TOKEN_NORMALIZED_LOSS_TYPES)  # token-normalized, so exclusion alone is defined


def grpo_sample_weighting(config):
    """(exclude, prompt_level) for scalerl_sample_weights, or None when the config trains TRL's objective."""
    prompt_level = config.loss_aggregation == "prompt"
    return (bool(config.zero_variance_exclude), prompt_level) if config.zero_variance_exclude or prompt_level else None


def _resolve_scalerl_options(config):
    """ScaleRL env vars are the field defaults; vLLM-only GRPO flags have no MLX counterpart."""
    if config.zero_variance_exclude is None:
        config.zero_variance_exclude = os.environ.get("UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE", "0") == "1"
        if config.zero_variance_exclude:
            warnings.warn(
                "Unsloth MLX GRPO: UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE=1 sets zero_variance_exclude=True, as on CUDA "
                "Unsloth; set the field to choose explicitly.",
                stacklevel=4,
            )
    if config.loss_aggregation is None:
        value = os.environ.get("UNSLOTH_GRPO_LOSS_AGGREGATION", "").strip().lower()
        if value not in ("", "prompt"):
            raise ValueError(
                f"Unsloth MLX GRPO: UNSLOTH_GRPO_LOSS_AGGREGATION must be 'prompt' or unset, got {value!r}."
            )
        config.loss_aggregation = value or "token"
        if value:
            warnings.warn(
                "Unsloth MLX GRPO: UNSLOTH_GRPO_LOSS_AGGREGATION=prompt sets loss_aggregation='prompt', as on CUDA "
                "Unsloth; set the field to choose explicitly.",
                stacklevel=4,
            )
    if config.loss_aggregation not in ("token", "prompt"):
        raise ValueError(
            f"Unsloth MLX GRPO: loss_aggregation must be 'token' or 'prompt', got {config.loss_aggregation!r}."
        )
    if config.loss_aggregation == "prompt" and config.loss_type == "luspo":
        # LUSPO scales each completion by its length; CUDA Unsloth then applies neither ScaleRL weighting.
        warnings.warn(
            "Unsloth MLX GRPO: loss_aggregation='prompt' does not support loss_type='luspo', so it and "
            "zero_variance_exclude are ignored, as on CUDA Unsloth.",
            stacklevel=4,
        )
        config.loss_aggregation, config.zero_variance_exclude = "token", False
    alone = config.zero_variance_exclude and config.loss_aggregation == "token"
    if alone and config.loss_type not in _SCALERL_LOSS_TYPES:
        warnings.warn(
            f"Unsloth MLX GRPO: zero_variance_exclude alone needs a token-normalized loss_type "
            f"({', '.join(_SCALERL_LOSS_TYPES)}), as on "
            f"CUDA Unsloth; it is ignored for loss_type={config.loss_type!r}.",
            stacklevel=4,
        )
        config.zero_variance_exclude = False


def _resolve_prefix_grouper(config):
    value = os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "").strip().lower()
    if config.prefix_grouper is None and value:
        config.prefix_grouper = value not in ("0", "false", "no", "off")
        if config.prefix_grouper:
            warnings.warn(
                f"Unsloth MLX GRPO: UNSLOTH_GRPO_PREFIX_GROUPER={value} sets prefix_grouper=True, as on CUDA Unsloth; "
                "set the field to choose explicitly.",
                stacklevel=4,
            )


def _optional_float(value):
    return None if value is None else float(value)


def grpo_scores_old_apart():
    """pi_old scored in a forward of its own: UNSLOTH_GRPO_SCORE_OLD_LOGPS=1, or CUDA's UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY=0."""
    return (
        os.environ.get("UNSLOTH_GRPO_SCORE_OLD_LOGPS", "0") == "1"
        or os.environ.get("UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY", "1") == "0"
    )


def resolve_grpo_config(config):
    """CUDA Unsloth's GRPOConfig rewrites, then TRL 0.24's ``__post_init__``."""
    for name in ("chat_template_kwargs", "model_init_kwargs"):
        value = getattr(config, name)
        if isinstance(value, str):
            setattr(config, name, json.loads(value))
    if config.use_liger_loss:
        raise ValueError("Unsloth MLX GRPO: use_liger_loss selects a CUDA kernel.")
    default_loss_type = config.loss_type is None
    if default_loss_type:
        config.loss_type = "dapo"
        if config.beta is None:
            warnings.warn(
                "Unsloth MLX GRPO: loss_type defaults to TRL's 'dapo' with beta=0.0, as on "
                "CUDA Unsloth. Set loss_type='bnpo', beta=0.001 for the previous default.",
                stacklevel=3,
            )
    if isinstance(config.loss_type, str) and config.loss_type.lower() in ("dr_grpo", "dapo", "cispo"):
        config.loss_type = config.loss_type.lower()
    if config.beta is None:
        config.beta = 0.0 if config.loss_type in ("dapo", "dr_grpo") else 0.001
    if config.loss_type == "dr_grpo":
        if config.scale_rewards is None:
            config.scale_rewards = True
        elif config.scale_rewards is True or config.scale_rewards == "group":
            warnings.warn(
                "Unsloth MLX GRPO: loss_type='dr_grpo' does not scale rewards, so "
                "scale_rewards is set to False, as on CUDA Unsloth. Set it to None to keep scaling.",
                stacklevel=3,
            )
            config.scale_rewards = False
    # The default keeps TRL's settings: masking truncated rows zeroes an all-truncated update.
    elif config.loss_type == "dapo" and not default_loss_type:
        for name, value in (("mask_truncated_completions", True), ("epsilon_high", 0.28)):
            if getattr(config, name) is None:
                warnings.warn(
                    f"Unsloth MLX GRPO: loss_type='dapo' sets {name}={value}, as on "
                    "CUDA Unsloth.",
                    stacklevel=3,
                )
                setattr(config, name, value)
        if config.beta != 0:
            warnings.warn(
                f"Unsloth MLX GRPO: loss_type='dapo' is usually trained with beta=0; "
                f"beta={config.beta} keeps its KL term.",
                stacklevel=3,
            )
    elif config.loss_type == "cispo":
        if config.epsilon_high is None:
            warnings.warn(
                "Unsloth MLX GRPO: CISPO caps the importance sampling weight at epsilon_high; the ScaleRL paper "
                "recommends epsilon_high=5.0, so it is set, as on CUDA Unsloth.",
                stacklevel=3,
            )
            config.epsilon_high = 5.0
        elif config.epsilon_high < 1.0:
            warnings.warn(
                f"Unsloth MLX GRPO: CISPO caps the importance sampling weight at epsilon_high itself, not "
                f"1 + epsilon_high, so {config.epsilon_high} caps every weight below 1. The ScaleRL paper uses 4 to 8.",
                stacklevel=3,
            )
    elif config.loss_type == "luspo" and config.importance_sampling_level != "sequence":
        warnings.warn(
            "Unsloth MLX GRPO: loss_type='luspo' is defined with importance_sampling_level='sequence', as TRL "
            "warns; the token level keeps its per-token ratios.",
            stacklevel=3,
        )
    if config.mask_truncated_completions is None:
        config.mask_truncated_completions = False
    if getattr(config, "rollout_logprobs_as_old", None) is None:
        config.rollout_logprobs_as_old = os.environ.get("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", "0") == "1"
    if config.rollout_logprobs_as_old and config.loss_type == "vespo":
        warnings.warn(
            "Unsloth MLX GRPO: rollout_logprobs_as_old is off for loss_type='vespo', whose gamma weights read pi_old, "
            "as on CUDA Unsloth.",
            stacklevel=3,
        )
        config.rollout_logprobs_as_old = False
    if not 0 < config.temperature < 10:
        raise ValueError(
            f"Unsloth MLX GRPO: temperature={config.temperature} must lie between 0 "
            "and 10, as on CUDA Unsloth."
        )
    batch_size, generations = config.per_device_train_batch_size, config.num_generations
    if (
        config.steps_per_generation is None and config.generation_batch_size is None
        and batch_size * config.gradient_accumulation_steps % generations
    ):
        warnings.warn(
            f"Unsloth MLX GRPO: per_device_train_batch_size * gradient_accumulation_steps "
            f"is not divisible by num_generations={generations}, so "
            f"per_device_train_batch_size is set to {generations}, as on CUDA Unsloth.",
            stacklevel=3,
        )
        config.per_device_train_batch_size = batch_size = generations
    config.scale_rewards = {True: "group", False: "none"}.get(config.scale_rewards, config.scale_rewards)
    if config.scale_rewards not in GRPO_SCALE_REWARDS:
        raise ValueError(
            f"Unsloth MLX GRPO: scale_rewards must be one of "
            f"{', '.join(GRPO_SCALE_REWARDS)}, got {config.scale_rewards!r}."
        )
    if config.generation_batch_size is not None and config.steps_per_generation is not None:
        raise ValueError(
            "Unsloth MLX GRPO: set generation_batch_size or steps_per_generation, not both."
        )
    if config.generation_batch_size is None:
        config.steps_per_generation = config.steps_per_generation or config.gradient_accumulation_steps
        config.generation_batch_size = batch_size * config.steps_per_generation
    elif config.generation_batch_size % batch_size:
        raise ValueError(
            f"Unsloth MLX GRPO: generation_batch_size={config.generation_batch_size} is "
            f"not divisible by per_device_train_batch_size={batch_size}."
        )
    else:
        config.steps_per_generation = config.generation_batch_size // batch_size
    if config.generation_batch_size % generations:
        raise ValueError(
            f"Unsloth MLX GRPO: generation_batch_size={config.generation_batch_size} is "
            f"not divisible by num_generations={generations}."
        )
    if generations < 2:
        raise ValueError(
            "Unsloth MLX GRPO: num_generations must be at least 2, since advantages "
            "compare completions within a group."
        )
    count = config.num_generations_eval
    if count is not None and (not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1):
        raise ValueError("Unsloth MLX GRPO: num_generations_eval must be a positive integer.")
    _resolve_scalerl_options(config)
    _resolve_prefix_grouper(config)
    grpo_distillation_coef(config)
    grpo_objective(config)
    grpo_sampling(config)


def format_completions(sample, step, limit=None):
    """Plain-text take on TRL's print_prompt_completions_sample table: the first limit rows, where TRL draws them at random."""
    names, extra = list(sample["rewards"]), sample.get("extra") or {}
    count = len(sample["prompt"]) if limit is None else min(int(limit), len(sample["prompt"]))
    lines = [f"Step {step}", " | ".join(("Prompt", "Completion", *extra, *names, "Advantage"))]
    for row in range(count):
        lines.append(" | ".join((
            repr(sample["prompt"][row]), repr(sample["completion"][row]),
            *(repr(values[row]) if row < len(values) else "None" for values in extra.values()),
            *(f"{sample['rewards'][name][row]:.2f}" for name in names),
            f"{sample['advantage'][row]:.2f}",
        )))
    return "\n".join(lines)


def grpo_distillation_coef(config):
    """unsloth_distillation_coef, validated as on CUDA Unsloth; 0 switches on-policy distillation off."""
    coef = float(getattr(config, "unsloth_distillation_coef", 0.0) or 0.0)
    if not (0.0 <= coef < float("inf")):
        raise ValueError(f"Unsloth: unsloth_distillation_coef must be a finite float >= 0, not {coef!r}.")
    return coef


def grpo_distillation_sampler_problem(config, plan, *, vllm=False, terminal=None):
    """Why the run cannot recover its sampler's log q, or None. A terminal set always rescores the policy."""
    sampling, recorded = plan.sampling, plan.rollout_old or plan.sampler_logps
    if recorded and plan.untruncated_logps and _filtered(sampling):
        return (
            "Unsloth: unsloth_distillation_coef needs the sampler's own log-probs, but these rollouts record them from "
            "before top_k / top_p / min_p. Set UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS=0 or sample without those filters."
        )
    if recorded and terminal is None:
        return None
    filters = {"top_k": sampling.top_k, "top_p": sampling.top_p < 1.0, "min_p": sampling.min_p}
    used = [name for name, on in filters.items() if on] + _replay_blockers(config, sampling, vllm)
    if not used:
        return None
    return (
        "Unsloth: unsloth_distillation_coef rescores the sampled tokens over the full vocabulary at args.temperature "
        f"{'for unsloth_distillation_terminal_tokens' if recorded else 'when the rollout keeps no log-probs'}, which does "
        f"not reproduce the sampler under {', '.join(used)}. Leave those at their defaults"
        f"{'' if terminal else ' or set rollout_logprobs_as_old=True'}."
    )


def grpo_terminal_logps(model, batch, temperature, terminal=None, excess=False, suppressed=()):
    """Next-token log-probs where a terminal target scores the log of the set's summed probability; with excess, that minus its own log-prob (zero off the set)."""
    from .distill import DEFAULT_CHUNK_SIZE, _gkd_head_spec, _head_inputs, _project

    targets, spec = _preference_ids(batch)[:, 1:], _gkd_head_spec(model)
    if spec is None:
        chunks = [(_preference_logits(model, batch), targets)]
    else:
        hidden, head = _head_inputs(model, spec, batch if isinstance(batch, Mapping) else batch[:, :-1])
        hidden = hidden[:, :targets.shape[1]]
        spans = (slice(start, start + DEFAULT_CHUNK_SIZE) for start in range(0, targets.shape[1], DEFAULT_CHUNK_SIZE))
        chunks = ((_project(hidden[:, span], head, spec)[0], targets[:, span]) for span in spans)
    if terminal is not None:
        ids = mx.array(terminal, dtype=mx.int32)
        last_id = max(terminal)
    scored = []
    for logits, chunk in chunks:
        if terminal is not None and last_id >= logits.shape[-1]:
            raise ValueError(f"Unsloth: unsloth_distillation_terminal_tokens id {last_id} is past the model's "
                             f"{logits.shape[-1]} logits.")
        logits = logits.astype(mx.float32)
        if temperature != 1.0:
            logits = logits / temperature
        if suppressed:
            banned = (mx.arange(logits.shape[-1])[:, None] == mx.array(suppressed)).any(-1)
            logits = mx.where(banned, -mx.inf, logits)
        chunk = mx.where((chunk >= 0) & (chunk < logits.shape[-1]), chunk, 0)
        total = mx.logsumexp(logits, axis=-1)
        token = mx.take_along_axis(logits, chunk[..., None], axis=-1)[..., 0] - total
        if terminal is not None:
            stop = mx.logsumexp(logits[..., ids], axis=-1) - total
            in_set = (chunk[..., None] == ids).any(axis=-1)
            token = mx.where(in_set, stop - token, 0.0) if excess else mx.where(in_set, stop, token)
        scored.append(mx.stop_gradient(token))
        mx.eval(scored[-1])  # frees this chunk's logits
    return scored[0] if len(scored) == 1 else mx.concatenate(scored, axis=1)


def grpo_distillation_teacher(teacher_model=None, teacher_policy=None):

    def logps(model, batch, terminal=None, suppressed=()):
        if teacher_policy is None:
            return grpo_terminal_logps(teacher_model, batch, 1.0, terminal, suppressed=suppressed)
        with teacher_policy.activate(model) as teacher:
            return grpo_terminal_logps(teacher, batch, 1.0, terminal, suppressed=suppressed)

    return logps


def grpo_distillation_terminal_ids(config, tokenizer):
    """unsloth_distillation_terminal_tokens (comma separated tokens, or a list of tokens or ids) as a tuple of ids."""
    terminal = getattr(config, "unsloth_distillation_terminal_tokens", None)
    if not terminal:
        return None
    if not grpo_distillation_coef(config):
        raise ValueError("Unsloth: unsloth_distillation_terminal_tokens is set but unsloth_distillation_coef is 0.")
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    ids = []
    for item in terminal.split(",") if isinstance(terminal, str) else list(terminal):
        if isinstance(item, str):
            item = item.strip()
            if not item:
                continue
            token_id = tokenizer.convert_tokens_to_ids(item)
            unk = getattr(tokenizer, "unk_token_id", None)
            if not isinstance(token_id, int) or (
                unk is not None and token_id == unk and item != getattr(tokenizer, "unk_token", None)
            ):
                raise ValueError(f"Unsloth: unsloth_distillation_terminal_tokens: {item!r} is not a single token of this tokenizer.")
        else:
            token_id = item
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"Unsloth: unsloth_distillation_terminal_tokens: {item!r} is not a token id of this model.")
        if token_id not in ids:
            ids.append(token_id)
    if len(ids) < 2:
        raise ValueError(
            "Unsloth: unsloth_distillation_terminal_tokens needs at least two distinct tokens, for example "
            "'<|im_end|>,<|endoftext|>'."
        )
    return tuple(ids)
