# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Speculative decoding for MLX generation: draft sources and the policy choosing between them."""

from __future__ import annotations

import copy
import functools
import gc
import importlib
import inspect
import json
import math
import os
import re
import sys
import time
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from pathlib import Path
from statistics import median
from threading import Lock, get_ident
from types import MethodType, SimpleNamespace
from typing import Any, Callable, Iterator, Literal, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from .generate import BatchRowRefused, SamplingParams, _overlapped_prefill

__all__ = [
    "AssistantDrafter",
    "ContextDrafter",
    "DraftController",
    "Eagle3Drafter",
    "EngineRow",
    "HeadDrafter",
    "MTPDrafter",
    "NgramProposer",
    "ReplyStats",
    "RoundPlan",
    "RowPlan",
    "RowState",
    "SpeculativeDraft",
    "SpeculativeEngine",
    "StepOutput",
    "companion_drafter",
    "has_native_mtp_head",
    "install_speculative_seam",
    "native_mtp_drafter",
    "probe_drafter",
    "speculative_unavailable_reason",
]


class NgramProposer:
    """Only the prompt is indexed: a reply repeating itself predicts poorly, one quoting the prompt well."""

    def __init__(
        self,
        prompt_tokens: Sequence[int],
        *,
        min_ngram: int = 4,
        max_extension: int = 8,
        max_candidates: int = 32,
    ):
        if min_ngram < 1:
            raise ValueError("min_ngram must be at least 1")
        self.prompt = [int(token) for token in prompt_tokens]
        self.min_ngram = int(min_ngram)
        self.max_extension = int(max_extension)
        self.max_candidates = int(max_candidates)
        # Link offsets instead of retaining a tuple and list per n-gram for cyclic GC to scan.
        self._index: dict[int, int] = {}
        self._previous = [0] * len(self.prompt)
        n = self.min_ngram
        for end in range(n, len(self.prompt)):
            key = hash(tuple(self.prompt[end - n : end]))
            self._previous[end] = self._index.get(key, 0)
            self._index[key] = end

    def propose(self, history: Sequence[int], limit: int) -> list[int]:
        """Up to ``limit`` tokens following the best prompt match of ``history``'s tail."""
        n = self.min_ngram
        if limit <= 0 or len(history) < n:
            return []
        tail = [int(token) for token in history[-n:]]
        end = self._index.get(hash(tuple(tail)), 0)
        candidates = []
        while end:
            if self.prompt[end - n : end] == tail:
                candidates.append(end)
                if len(candidates) == self.max_candidates:
                    break
            end = self._previous[end]
        if not candidates:
            return []
        if self.max_candidates < 0:
            del candidates[self.max_candidates :]
        best, best_extension = None, -1
        for end in candidates:
            extension = 0
            while (
                extension < self.max_extension
                and end - n - 1 - extension >= 0
                and len(history) - n - 1 - extension >= 0
                and self.prompt[end - n - 1 - extension]
                == int(history[len(history) - n - 1 - extension])
            ):
                extension += 1
            # Newest wins ties: candidates are walked newest first.
            if extension > best_extension:
                best, best_extension = end, extension
        return self.prompt[best : best + limit]


@dataclass(frozen = True)
class RowPlan:
    source: Literal["none", "copy", "draft"] = "none"
    length: int = 0


@dataclass(frozen = True)
class RoundPlan:
    """Deeper-than-planned rounds (nonzero controller_depth) teach acceptance only at that depth."""

    kind: Literal["plain", "round"]
    length: int = 0
    rows: tuple[RowPlan, ...] = ()
    split: bool = False
    controller_depth: int = 0
    trim: bool = False
    tree: int = 0
    mtp_probe: bool = False

    @property
    def width(self) -> int:
        return 1 + max((row.length for row in self.rows), default = 0)


class _Ema:
    """Running mean until ``1 / alpha`` samples, then exponential; a prior counts as ``weight`` samples."""

    __slots__ = ("value", "count")

    def __init__(self, prior: float | None = None, weight: int = 1):
        self.value = prior
        self.count = 0 if prior is None else weight

    def update(self, sample: float, alpha: float) -> None:
        self.count += 1
        rate = max(alpha, 1.0 / self.count)
        self.value = sample if self.value is None else self.value + rate * (sample - self.value)

    def update_time(self, sample: float, alpha: float) -> None:
        """One-off work inflates a sample, never shrinks it: keep the faster of two, then cap at twice the estimate."""
        if self.count == 1:
            self.count, self.value = 2, min(self.value, sample)
            return
        if self.count > 1:
            sample = min(sample, 2.0 * self.value)
        self.update(sample, alpha)


class ReplyStats:
    """One reply's acceptance, seeded from what the load has seen so far."""

    # A bare prior weighs as a few samples, so it yields to a reply's first rounds but not to one of them.
    PRIOR_SAMPLES = 3

    def __init__(self, draft: list[_Ema], copy: _Ema, backoff: int, weight: int = 1, local_doubt: bool = False):
        seed = lambda ema: _Ema(ema.value, min(weight, max(self.PRIOR_SAMPLES, ema.count)))
        self.draft = [seed(ema) for ema in draft]
        self.draft_seed_counts = [ema.count for ema in self.draft] if local_doubt else None
        self.unspeculated = 0
        self.draft_seen = [ema.count > 1 for ema in draft]
        self.copy = seed(copy)
        self.load_draft, self.load_copy = draft, copy
        self.tokens = 0
        self.parallel_plain = False
        # Per source: the doubling back-off, and the token count to retry an unused source at.
        self.backoff = {"copy": backoff, "draft": backoff}
        self.probe_at = {"copy": 0, "draft": 0}
        self.mtp: _MTPReply | None = None

    def observe_offer(self, offer: Sequence[int], emitted: Sequence[int], alpha: float) -> None:
        for guess, token in zip(offer, emitted):
            matched = guess == token
            self.copy.update(float(matched), alpha)
            if not matched:
                break

    def draft_rate(self, position: int) -> float:
        # A position nobody has reached is assumed no better than the one before it.
        if position == 0 or self.draft_seen[position]:
            return self.draft[position].value
        return min(self.draft[position].value, self.draft_rate(position - 1))

    def expected(self, row: RowPlan, optimism: float = 0.0, *, local_samples: bool = False) -> float:
        """Expected emitted tokens, optionally using an upper bound on each acceptance rate."""
        expected, reach = 1.0, 1.0
        for position in range(row.length):
            if row.source == "draft":
                rate, samples = self.draft_rate(position), self.load_draft[position].count
                if local_samples and self.draft_seed_counts is not None:
                    samples = self.draft[position].count - self.draft_seed_counts[position]
            else:
                rate, samples = self.copy.value, self.load_copy.count
            reach *= _upper(rate, samples, optimism) if optimism else rate
            expected += reach
        return expected


def _upper(rate: float, samples: int, z: float) -> float:
    # Wilson score bound, which stays below 1 and needs few samples to rule out a rate near 0.
    samples, z2 = max(samples, 1), z * z
    centre = rate + z2 / (2 * samples)
    spread = z * (rate * (1.0 - rate) / samples + z2 / (4 * samples * samples)) ** 0.5
    return min(1.0, (centre + spread) / (1.0 + z2 / samples))


class _CycleCosts:
    """Recent completed cycles, interpolated through weighted isotonic width means."""

    def __init__(self):
        self.points = {}
        self._samples = deque(maxlen = 64)

    def observe(self, width, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            return
        if self.points.get(width, (0.0, 0))[1] >= 2:
            # Only against the width's own price: clipped to one extrapolated from other widths, a sample could never correct it.
            expected = self.seconds(width)
            seconds = min(max(seconds, 0.5 * expected), 2.0 * expected)
        self._samples.append((width, seconds))
        by_width = {}
        for key, value in self._samples:
            by_width.setdefault(key, []).append(value)
        self.points = {key: (median(values), len(values)) for key, values in by_width.items()}

    @property
    def ready(self):
        return sum(count >= 2 for _, count in self.points.values()) >= 2

    def seconds(self, width):
        blocks = []
        for key, (value, count) in sorted(self.points.items()):
            if count < 2:
                continue
            blocks.append(([key], value * count, count))
            while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] > blocks[-1][1] / blocks[-1][2]:
                keys, total, weight = blocks.pop()
                previous, other, samples = blocks.pop()
                blocks.append((previous + keys, other + total, samples + weight))
        points = [(key, total / weight) for keys, total, weight in blocks for key in keys]
        return DraftController._extrapolate(points, width, 0.0) if points else float("inf")


def _lower_quartile(durations: deque[float], recent_samples: int) -> float:
    ordered = sorted(durations)
    recent = sorted(list(durations)[-recent_samples:])
    return min(ordered[len(ordered) // 4], recent[len(recent) // 4])


@dataclass
class _MTPReply:
    rounds: int = 0
    depth: int | None = None
    depth_since: int = 0
    check_at: int = 0
    trial: int = 0
    attempts: int = 0
    reference: float | None = None
    plain_retry_at: float = 0.0
    plain_gap: int = 1
    copy_retry_at: float = 0.0
    copy_backoff: int = 0
    rechecked: dict[int, int] = field(default_factory = dict)
    trials: dict[int, int] = field(default_factory = dict)


class _Calibration:
    """Conditional acceptance from shortlist confidence, with one shared slope and positional offsets."""

    _RECORDS = 256
    _REFIT_EVERY = 8

    def __init__(self, depth: int, trained: int | None = None):
        self.alpha, self.beta = [0.0] * depth, [1.0] * depth
        self._records = [deque(maxlen = self._RECORDS) for _ in range(depth)]
        self._rounds = 0
        self._trained = depth if trained is None else trained

    @staticmethod
    def _logit(p: float) -> float:
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(p / (1.0 - p))

    def expected(self, confidence: Sequence[float]) -> float:
        expected, reach = 1.0, 1.0
        for position, p in enumerate(confidence):
            if not math.isfinite(p) or not 0 <= p <= 1:
                probability = DraftController._PRIOR_ACCEPTANCE
            else:
                z = self.alpha[position] + self.beta[position] * self._logit(p)
                probability = 1.0 / (1.0 + math.exp(-min(max(z, -30.0), 30.0)))
            reach *= probability
            expected += reach
        return expected

    def observe(self, confidence: Sequence[float], verified: int, accepted: int) -> None:
        for position in range(min(accepted + 1, verified, len(confidence), len(self._records))):
            p = confidence[position]
            if math.isfinite(p) and 0 <= p <= 1:
                self._records[position].append((self._logit(p), float(position < accepted)))
        self._rounds += 1
        if self._rounds % self._REFIT_EVERY == 0 and any(self._records):
            self.alpha, slope = _logistic_fit(self._records, self.alpha, self.beta[0])
            self.beta = [slope] * len(self.beta)
            # An unreached position past the trained depth takes the deepest reached offset, not the identity prior.
            reached = 0.0
            for position, records in enumerate(self._records):
                if records:
                    reached = self.alpha[position]
                elif position >= self._trained:
                    self.alpha[position] = reached


def _logistic_fit(records, alpha, beta):
    labels = [(position, x, y) for position, values in enumerate(records) for x, y in values]
    position, x, y = np.array(labels, np.float64).T
    position = position.astype(np.intp)
    theta, prior = np.array([beta, *alpha]), np.array([1.0, *([0.0] * len(alpha))])

    def objective(parameters):
        z = parameters[0] * x + parameters[1:][position]
        return np.logaddexp(0.0, z).sum() - (y * z).sum() + 0.5 * np.square(parameters - prior).sum()

    for _ in range(12):
        z = theta[0] * x + theta[1:][position]
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        w, residual = p * (1.0 - p), p - y
        gradient = theta - prior
        gradient[0] += (residual * x).sum()
        gradient[1:] += np.bincount(position, residual, minlength = len(alpha))
        diagonal = 1.0 + np.bincount(position, w, minlength = len(alpha))
        cross = np.bincount(position, w * x, minlength = len(alpha))
        curvature = 1.0 + (w * x * x).sum()
        slope_step = (gradient[0] - (cross * gradient[1:] / diagonal).sum()) / (curvature - (cross * cross / diagonal).sum())
        slope_step = min(slope_step, theta[0])
        step = np.r_[slope_step, (gradient[1:] - cross * slope_step) / diagonal]
        value, scale = objective(theta), 1.0
        while scale > 1e-6:
            candidate = theta - scale * step
            candidate[0] = max(0.0, candidate[0])
            if objective(candidate) <= value:
                break
            scale *= 0.5
        else:
            break
        movement = np.max(np.abs(candidate - theta))
        theta = candidate
        if movement < 1e-6:
            break
    return theta[1:].tolist(), float(theta[0])


@dataclass
class RowState:
    """A row as the engine sees it at a round boundary."""

    stats: ReplyStats
    can_draft: bool = True
    copy_available: int = 0
    remaining: int | None = None
    catch_up: int = 0
    folded_replay: bool = False
    priming: int = 0
    mtp_backlog: int | None = None
    copy_offer: Sequence[int] = ()


@dataclass
class _PreparedPlan:
    controller: Any
    epoch: int
    rows: tuple[RowState, ...]
    cycle_ready: bool
    plan: RoundPlan
    changes: dict


def _bucket(batch: int) -> int:
    return 1 if batch <= 1 else min(16, 1 << (batch - 1).bit_length())


class DraftController:

    def __init__(
        self,
        *,
        max_depth: int,
        max_copy: int = 16,
        can_copy: bool = True,
        acceptance_alpha: float = 0.05,
        load_alpha: float = 0.005,
        seed_weight: int = 10,
        cost_alpha: float = 0.2,
        hysteresis: float = 1.03,
        plain_margin: float = 1.05,
        optimism: float = 2.0,
        doubt_half_life: int = 64,
        probe_margin: float = 1.15,
        probe_every: int = 64,
        probe_rounds: int = 3,
        split_every: int = 32,
        stale_after: int = 1024,
        max_stale_after: int = 16384,
        min_window: int = 8,
        max_window: int = 256,
        probe_backoff: int = 32,
        max_probe_backoff: int = 2048,
        explore_fraction: float = 0.02,
        fixed_depth: bool = False,
        full_every: int = 32,
    ):
        self.max_depth = max(0, int(max_depth))
        self.fixed_depth = fixed_depth and self.max_depth > 0
        self.max_copy = max(0, int(max_copy)) if can_copy else 0
        self.max_width = 1 + max(self.max_depth, self.max_copy)
        self.acceptance_alpha = acceptance_alpha
        # A reply's seed: a slow load average worth several samples, so neither one reply's tail nor one unlucky round ends drafting.
        self.load_alpha = load_alpha
        self.seed_weight = seed_weight
        self.cost_alpha = cost_alpha
        self.hysteresis = hysteresis
        self.plain_margin = plain_margin
        self.optimism = optimism
        self.doubt_half_life = doubt_half_life
        self._unspeculated = 0
        self.probe_margin = probe_margin
        self.probe_every = probe_every
        self.probe_rounds = probe_rounds
        self.split_every = split_every
        self._since_split = 0
        self.stale_after = stale_after
        self.max_stale_after = max_stale_after
        self._stale_gap: dict[tuple, int] = {}
        self.min_window = min_window
        self.max_window = max_window
        self._base_backoff = probe_backoff
        self._max_backoff = max_probe_backoff
        self.explore_fraction = explore_fraction
        self._credit = 0.0
        self._parallel_credit = 0.0
        self._mtp_costs: dict[int, deque[float]] | None = None
        self._mtp_plain_cost = _Ema()
        self._mtp_debt = 0.0
        self._mtp_plain_at = 0.0
        self._mtp_priced_at: dict[int, float] = {}
        self._mtp_probe_plain = False
        self._mtp_previous: tuple[_MTPReply, int] | None = None
        self._mtp_interval: tuple[_MTPReply, int, float] | None = None
        self._mtp_charge: tuple[float, float, float] | None = None
        self._calibration_wait: tuple[float, float] | None = None
        # The best candidate's rate while a probe runs: the probe pays its measured shortfall.
        self._reference: float | None = None
        self.draft_acceptance = [_Ema(self._PRIOR_ACCEPTANCE) for _ in range(self.max_depth)]
        self.copy_acceptance = _Ema(self._PRIOR_ACCEPTANCE)
        self.head_misses: deque[list[int]] = deque(maxlen = 15)
        self.head_budget = 0.0
        self.verify_cost: dict[int, dict[int, _Ema]] = {}
        self.plain_cost: dict[int, _Ema] = {}
        self.draft_cost = {depth: _Ema() for depth in range(1, self.max_depth + 1)}
        self.draft_replay_pairs = {depth: 0.0 for depth in self.draft_cost}
        self.catch_up_cost = _Ema()
        self.hidden_drafting: dict[int, _Ema] = {}
        # Rounds the engine drafted past the planned depth: their seconds, emitted tokens, and the tokens the planned depth would have emitted.
        self.deepened_cost, self.deepened_emitted, self.deepened_planned = _Ema(), _Ema(), _Ema()
        # Trimmed deepened rounds: the trim's regular choice and its cycle seconds, the counterfactual the gate compares.
        self.deepened_reference = _Ema()
        self._deepened_baseline: tuple[int, float] | None = None
        self._deepened_pending: tuple[int, int] | None = None
        # While deepening loses: the load's token count at which to retry it, and the gap to that.
        self._deepened_retry: tuple[float, int] | None = None
        self.deepened_profile: tuple[float, dict[int, float]] | None = None
        self.copy_profile: dict[int, float] | None = None
        self.calibrated_depth = self.max_depth
        self._deepened_cycles: dict[int, _Ema] = {}
        self.tokens = 0
        # Probes and staleness run on sequence positions, so a wide batch probes no more often.
        self.steps = 0.0
        self._measured_at: dict[tuple, int] = {}
        self._next_probe = probe_every
        # Halving depths: the widths between are extrapolated until a split round runs them.
        self._warmup = sorted({self.max_depth >> shift for shift in range(self.max_depth.bit_length())}, reverse = True)
        self._current: tuple | None = None
        self._window = min_window
        self._probing_sources: dict[int, str] = {}
        self._probe: tuple | None = None
        self._probe_left = 0
        # Set by an engine whose drafter reports confidences.
        self.trims = False
        self.reply_local_doubt = False
        self.draft_block_depth = 0
        # Set by an engine whose drafter names the verify rows below which a draft round gains nothing.
        self.min_rows = 0
        self.calibration = _Calibration(self.max_depth)
        self.full_every = full_every
        self._since_full = 0
        self.cycle_cost = {}
        self._plan_epoch = 0
        self.round_overhead: dict[int, _Ema] = {}
        self._overhead_ratios: dict[int, deque] = {}
        self._priced_round: tuple[int, float] | None = None

    _PRIOR_ACCEPTANCE = 0.7
    _ROUND_OVERHEAD = 1.2
    _VERIFY_SLOPE = 0.03
    _DRAFT_SLOPE = 0.25
    _CATCH_UP = 0.1
    _BACKLOG_CATCH_UP = 0.005
    _COPY_PROBE = 4
    _STALL_RATIO = 2.0
    _EXHAUSTIVE_ROWS = 6
    _OVERHEAD_HALF_LIFE = 64
    _DEEPENED_TRIAL = 8

    def new_reply(self) -> ReplyStats:
        if self.trims:
            if len(self.calibration.alpha) != self.calibrated_depth:
                self.calibration = _Calibration(self.calibrated_depth, self.max_depth)
            self._deepened_pending = None
            self._since_full = 0
        return self._reply_stats()

    def _reply_stats(self) -> ReplyStats:
        stats = ReplyStats(self.draft_acceptance, self.copy_acceptance, self._base_backoff, self.seed_weight,
                          self.reply_local_doubt or self._mtp_costs is not None)
        if self._mtp_costs is not None:
            stats.mtp = _MTPReply()
        return stats

    def plain_seconds(self) -> float | None:
        cost = self.plain_cost.get(_bucket(1))
        return cost.value if cost is not None and cost.count >= 2 else None

    def _plain_step(self, bucket: int) -> float:
        measured = {b: ema.value for b, ema in self.plain_cost.items() if ema.value is not None}
        if bucket in measured:
            return measured[bucket]
        if not measured:
            return 1.0
        nearest = min(measured, key = lambda b: abs(b.bit_length() - bucket.bit_length()))
        return measured[nearest]

    @staticmethod
    def _extrapolate(points: list[tuple[int, float]], key: int, slope_floor: float) -> float:
        below = [point for point in points if point[0] <= key]
        above = [point for point in points if point[0] >= key]
        if below and above:
            (k0, t0), (k1, t1) = below[-1], above[0]
            return t0 if k1 == k0 else t0 + (t1 - t0) * (key - k0) / (k1 - k0)
        slope = slope_floor
        if len(points) >= 2:
            (k0, t0), (k1, t1) = points[0], points[-1]
            slope = max(slope, (t1 - t0) / (k1 - k0))
        anchor = below[-1] if below else above[0]
        return max(anchor[1] + slope * (key - anchor[0]), 1e-9)

    def _measured(self, table: dict[int, _Ema], replay_pairs: dict[int, float] | None = None) -> list[tuple[int, float]]:
        points = [(key, ema.value) for key, ema in sorted(table.items()) if ema.value is not None]
        if replay_pairs:
            replay = self._catch_up_seconds()
            points = [(key, max(value - replay_pairs.get(key, 0.0) * replay, 1e-9)) for key, value in points]
        once = {key for key, ema in table.items() if ema.value is not None and ema.count < 2}
        if not once or len(once) == len(points):
            return points
        # A key timed once may have paid one-off work: it counts no more than its confirmed neighbours predict.
        confirmed = [point for point in points if point[0] not in once]
        return [(key, min(value, self._extrapolate(confirmed, key, 0.0)) if key in once else value) for key, value in points]

    def _verify_seconds(self, bucket: int, width: int) -> float:
        step = self._plain_step(bucket)
        slope = step * self._VERIFY_SLOPE * bucket
        points = self._measured(self.verify_cost.get(bucket, {}))
        if not points:
            return step * self._ROUND_OVERHEAD + slope * (width - 1)
        return self._extrapolate(points, width, slope)

    def _copy_seconds(self, bucket: int, width: int) -> float:
        table, profile = self.verify_cost.get(bucket, {}), self.copy_profile if bucket == 1 else None
        if profile and width > min(profile) and width in profile and (width not in table or table[width].count < 2):
            anchor = min(profile)
            return self._verify_seconds(bucket, anchor) * profile[width] / profile[anchor]
        return self._verify_seconds(bucket, width)

    def draft_depth(self, depth: int) -> int:
        if depth <= 0 or not self.trims or self.fixed_depth:
            return depth
        return max(depth, self.draft_block_depth or self.max_depth)

    def _draft_seconds(self, depth: int) -> float:
        points = self._measured(self.draft_cost, self.draft_replay_pairs)
        slope = self._plain_step(1) * self._DRAFT_SLOPE
        return slope * depth if not points else self._extrapolate(points, depth, slope * 0.1)

    def _catch_up_seconds(self) -> float:
        value = self.catch_up_cost.value
        return self._plain_step(1) * self._CATCH_UP if value is None else value

    def _row_seconds(self, row: RowPlan, state: RowState) -> float:
        if row.source != "draft":
            return 0.0
        return self._draft_seconds(self.draft_depth(row.length)) + state.catch_up * self._catch_up_seconds()

    def _prefetch_seconds(self, rows: Sequence[RowState], width: int) -> float:
        if not (self.trims and self._cycle_ready(rows)):
            return 0.0
        bucket, width = _bucket(len(rows)), min(width, self.max_depth + 1)  # cycles are timed only at drafted widths
        drafting = len(rows) * self._draft_seconds(self.draft_depth(self.max_depth))
        verified = self._verify_seconds(bucket, width) + self._drafting_paid(bucket, drafting)
        return max(self.cycle_cost[bucket].seconds(width) - verified, 0.0) / len(rows)

    def _replay_pairs(self, rows: Sequence[RowState]) -> int:
        return sum(state.catch_up for state in rows) if any(state.catch_up and not state.folded_replay for state in rows) else 0

    def _drafting_paid(self, bucket: int, drafting: float) -> float:
        hidden = self.hidden_drafting.get(bucket)
        return drafting if hidden is None or hidden.value is None else max(drafting - hidden.value, 0.0)

    def _replay_seconds(self, pairs: int, rows: Sequence[RowState], expected: float | None = None) -> float:
        state = rows[0] if expected is not None and len(rows) == 1 and pairs else None
        if state is None or not state.priming or state.remaining is None or state.remaining <= self.max_depth + 1:
            return pairs * self._catch_up_seconds()
        # A lone row's prompt priming is paid once per reply, so it costs its share over the tokens left; untimed, it replays in chunks.
        value = self.catch_up_cost.value
        per_pair = self._plain_step(1) * self._BACKLOG_CATCH_UP if value is None else value
        return (pairs - state.priming) * self._catch_up_seconds() + state.priming * per_pair * expected / state.remaining

    def round_seconds(self, plan: RoundPlan, rows: Sequence[RowState], width: int | None = None,
                      expected: float | None = None) -> float:
        bucket = _bucket(len(rows))
        drafting = sum(self._draft_seconds(self.draft_depth(row.length)) for row in plan.rows if row.source == "draft")
        draft_rows = [state for row, state in zip(plan.rows, rows) if row.source == "draft"]
        replay = self._replay_pairs(draft_rows)
        if not replay:
            drafting += sum(state.catch_up for state in draft_rows) * self._catch_up_seconds()
        verify = self._copy_seconds if all(row.source == "copy" for row in plan.rows) else self._verify_seconds
        prefetch = len(draft_rows) * self._prefetch_seconds(rows, width or plan.width)
        return (verify(bucket, width or plan.width) + self._replay_seconds(replay, rows, expected)
                + self._drafting_paid(bucket, drafting) + prefetch)

    def score(self, plan: RoundPlan, rows: Sequence[RowState], width: int | None = None, optimism: float = 0.0,
              planning: bool = True) -> float:
        if plan.kind == "plain":
            return len(rows) / self._plain_step(_bucket(len(rows)))
        if (optimism and self.reply_local_doubt and len(rows) == 1
                and getattr(rows[0].stats.expected, "__func__", None) is ReplyStats.expected):
            expected = sum(state.stats.expected(row, optimism, local_samples = True) for row, state in zip(plan.rows, rows))
        else:
            expected = sum(state.stats.expected(row, optimism) for row, state in zip(plan.rows, rows))
        return expected / (self.round_seconds(plan, rows, width, expected if planning else None) * self._overhead(len(rows)))

    def _overhead(self, rows: int) -> float:
        overhead = self.round_overhead.get(_bucket(rows))
        return overhead.value if overhead is not None and overhead.count >= 2 else 1.0

    @staticmethod
    def _cap(state: RowState, length: int) -> int:
        return length if state.remaining is None else max(0, min(length, state.remaining - 1))

    def _round_at(self, width: int, rows: Sequence[RowState], floor: int = 0) -> RoundPlan:
        # Scored at the nominal width, so the first row to draft does not carry the whole widening alone.
        base, options = [], []
        prefetch = self._prefetch_seconds(rows, width)
        for i, state in enumerate(rows):
            copy = self._cap(state, min(state.copy_available, self.max_copy, width - 1))
            base.append(RowPlan("copy", copy) if copy else RowPlan())
            depth = self._cap(state, min(self.max_depth, width - 1))
            if state.can_draft and depth and depth >= self._cap(state, floor):
                draft = RowPlan("draft", depth)
                gain = state.stats.expected(draft) - state.stats.expected(base[i])
                cost = self._row_seconds(draft, state)
                replay = state.catch_up * self._catch_up_seconds()
                options.append((gain, cost + prefetch, i, draft, cost - replay))
        bucket = _bucket(len(rows))
        tokens = sum(state.stats.expected(row) for row, state in zip(base, rows))
        verify = self._verify_seconds(bucket, width)
        has_replay = any(state.catch_up for state in rows)
        options.sort(key = lambda option: option[0] / option[1], reverse = True)
        if len({option[1] for option in options}) > 1 and len(options) <= self._EXHAUSTIVE_ROWS:
            # Drafting hidden behind the verify makes unequal costs a knapsack; few rows try every set.
            scored = [
                (sum(option[0] for option in chosen), chosen)
                for size in range(1, len(options) + 1) for chosen in combinations(options, size)
            ]
        else:
            # With equal costs the best set of each size is a prefix; a required lone drafter may trail it.
            scored, gain = [], 0.0
            for size, option in enumerate(options, 1):
                gain += option[0]
                scored.append((gain, options[:size]))
            scored += [(option[0], (option,)) for option in options]
        best = RoundPlan("round", rows = tuple(base))
        best_score = tokens / self._copy_seconds(bucket, width) if best.width > 1 else 0.0
        for gain, chosen in scored:
            drafting = sum(option[4] for option in chosen)
            pairs = self._replay_pairs([rows[option[2]] for option in chosen]) if has_replay else 0
            replay = self._replay_seconds(pairs, rows, tokens + gain) if pairs else 0.0
            if has_replay and not replay:
                drafting += sum(rows[option[2]].catch_up for option in chosen) * self._catch_up_seconds()
            rate = (tokens + gain) / (verify + replay + self._drafting_paid(bucket, drafting) + len(chosen) * prefetch)
            if rate > best_score:
                plan = list(base)
                for _, _, i, draft, _ in chosen:
                    plan[i] = draft
                best, best_score = RoundPlan("round", rows = tuple(plan)), rate
        return best

    @staticmethod
    def _identity(plan: RoundPlan, bucket: int) -> tuple:
        return (bucket, "plain") if plan.kind == "plain" else (bucket, "round", plan.width)

    def _floor_depth(self, batch: int) -> int:
        """The shallowest draft a round plans: ``min_rows`` of verify rows over the batch, within the controller's depth."""
        return min(self.max_depth, max(0, -(-self.min_rows // batch) - 1))

    _PLANNING_FIELDS = ("_warmup", "_stale_gap", "_probing_sources", "_reference", "_next_probe",
                        "_probe", "_probe_left", "_window", "_current")

    def _cycle_ready(self, rows: Sequence[RowState]) -> bool:
        cycle = self.cycle_cost.get(_bucket(len(rows)))
        return cycle is not None and cycle.ready

    def prepare_plan(self, rows: Sequence[RowState]) -> _PreparedPlan:
        """Choose without publishing probe/window changes while the next draft is running."""
        planner = copy.copy(self)
        fields = self._PLANNING_FIELDS
        if self._mtp_costs is not None and len(rows) == 1:
            fields += ("_mtp_plain_at", "_mtp_probe_plain")
        for name in fields:
            setattr(planner, name, copy.copy(getattr(self, name)))
        plan = planner.plan(rows)
        return _PreparedPlan(self, self._plan_epoch, tuple(replace(row) for row in rows), self._cycle_ready(rows),
                             plan, {name: getattr(planner, name) for name in fields})

    @staticmethod
    def _all_draft(plan: RoundPlan) -> bool:
        return plan.kind == "round" and bool(plan.rows) and all(row.source == "draft" for row in plan.rows)

    def _trimmed_plan(self, plan: RoundPlan, rows: Sequence[RowState], trimmed_ready: bool) -> RoundPlan:
        if trimmed_ready and self._all_draft(plan):
            deepened = tuple(RowPlan("draft", self._cap(state, self.max_depth)) for state in rows)
            return RoundPlan("round", rows = deepened, split = True, trim = True)
        return plan

    def _mtp_plain_step(self) -> float:
        return self._mtp_plain_cost.value or self._plain_step(1)

    def _mtp_plain_recheck(self, reply: _MTPReply, room: int, rate: float) -> RoundPlan | None:
        if room <= self.max_depth + 1 or room < 3:
            return None
        length = min(room, 4)
        loss = length * max(0.0, self._mtp_plain_step() - 1 / rate)
        # A stale estimate cannot veto its own refresh. Charge the measured loss after the window.
        reserve = min(loss, self.probe_every * self.explore_fraction / rate)
        cadence = min(self.stale_after, self.probe_every * (1 if loss <= reserve else 2) * reply.plain_gap)
        if self.steps - self._mtp_plain_at < cadence or reserve > self._credit - self._mtp_debt:
            return None
        self._mtp_plain_at = self.steps
        self._mtp_probe_plain, self._reference = True, rate
        return RoundPlan("plain", length)

    def _mtp_plan(self, rows: Sequence[RowState], room: int) -> RoundPlan | None:
        state, = rows
        if state.mtp_backlog is not None:
            state = replace(state, catch_up = state.mtp_backlog, folded_replay = state.mtp_backlog <= self.max_depth + 1)
            rows = (state,)
        reply, costs = state.stats.mtp, self._mtp_costs
        widest = min(self.max_depth, room - 1)
        if widest < 1:
            return RoundPlan("plain", 1)
        anchor = max(1, (self.max_depth + 1) // 2 - 1)
        samples = SizedTreeBudget.PROBE_SAMPLES

        def round_at(depth: int, probe: bool = False) -> RoundPlan:
            return RoundPlan("round", rows = (RowPlan("draft", depth),), mtp_probe = probe)

        # A depth costs no more than a deeper one, so a stale slow price cannot hide it.
        prices, capped, price = {}, set(), float("inf")
        for depth in sorted(costs, reverse = True):
            if len(costs[depth]) >= 2:
                own = _lower_quartile(costs[depth], samples)
                if own > price:
                    capped.add(depth)
                prices[depth] = price = min(price, own)
        expected = lambda depth: state.stats.expected(RowPlan("draft", depth))
        # Shallower rounds never test the deeper positions, so this reply's own samples bound them.
        upper = lambda depth: state.stats.expected(RowPlan("draft", depth), self.optimism, local_samples = True)
        credit = self._credit - self._mtp_debt
        plain_rate = 1 / self._mtp_plain_step() if 1 in self.plain_cost else 0.0
        plain_worth = plain_rate * self.plain_margin
        pairs = self._replay_pairs(rows)
        replay_per_token = self._replay_seconds(pairs, rows, room) / min(room, SizedTreeBudget.PROBE_SETTLED_EVERY)
        def affordable(depth: int, price: float, rate: float) -> bool:
            loss = price - expected(depth) / rate
            regret = (2 if costs.get(depth) else 3) * max(0.0, loss)
            if state.catch_up > self.max_depth + 1:
                # Untimed, a backlog is assumed to replay in chunks: priced as single pairs it would outgrow the budget unmeasured.
                per_pair = self.catch_up_cost.value or self._mtp_plain_step() * self._BACKLOG_CATCH_UP
                regret += max(0.0, loss + state.catch_up * per_pair)
            # A probe that costs next to nothing need not wait for an earlier one's debt.
            return regret <= max(credit, self.explore_fraction * price)

        rates = {0: plain_rate}
        bound = lambda depth: rates[depth] * upper(depth) / expected(depth)

        def unpriced(rate: float) -> int | None:
            points = sorted(prices.items())
            for depth in range(1, widest + 1):
                if points and depth not in prices and reply.trials.get(depth, 0) < samples:
                    cost = self._extrapolate(points, depth, self._VERIFY_SLOPE / plain_rate if plain_rate else 0.0)
                    if upper(depth) > cost * rate * self.hysteresis and affordable(depth, cost, rate):
                        return depth
            return None

        def stale(rate: float) -> int | None:
            # Gated at a known price: a slow or guessed estimate cannot veto its own refresh.
            others = [depth for depth in range(1, widest + 1) if depth != reply.depth]
            oldest = min(others, key = lambda depth: self._mtp_priced_at.get(depth, 0.0), default = None)
            if (oldest is None or not prices
                    or self.steps - self._mtp_priced_at.get(oldest, 0.0) < 4 * self.probe_every * len(others)):
                return None
            known = max(prices.values())
            price = min(prices.get(oldest, known), prices.get(reply.depth, known))
            return oldest if affordable(oldest, price, rate) else None

        for depth, price in prices.items():
            if depth <= widest:
                emitted = expected(depth)
                seconds = price + replay_per_token * emitted
                rates[depth] = emitted / seconds
        best = max(rates, key = lambda depth: rates[depth] if depth else plain_worth)
        anchored = ((best or not pairs) and anchor in rates and
                    (reply.rounds < samples or reply.depth == anchor and reply.rounds < SizedTreeBudget.PROBE_EVERY
                     and rates[anchor] * self.probe_margin >= rates[best]))
        threshold = max(rates[best], plain_worth)
        if anchored:
            best = anchor
        elif (best or not pairs) and reply.depth in rates and (reply.rounds < reply.check_at
                                                      or rates[reply.depth] * (1 + self.explore_fraction / 2) >= threshold):
            best = reply.depth
        if 0 < reply.trial <= widest and reply.attempts < samples:
            self._reference = reply.reference
            return round_at(reply.trial, True)
        if (best or not pairs or not prices) and room > self.max_depth + 1:
            for depth in (anchor, 1, 2):
                if depth <= widest and depth not in prices and reply.trials.get(depth, 0) < samples:
                    return round_at(depth, True)
        if self.plain_seconds() is None and (pairs or room > self.max_depth + 1):
            return RoundPlan("plain", min(room, 3))
        if threshold and (copies := self._winning_copy(rows, minimum_rate = threshold)):
            rate = self.score(copies, rows)
            if retry := self._mtp_plain_recheck(reply, room, rate):
                return retry
            if room > self.max_depth + 1 and self._due(state, "draft"):
                rival = max((depth for depth in rates if depth), key = bound, default = None)
                if rival is None or bound(rival) <= rate or not affordable(rival, prices[rival], rate):
                    rival = unpriced(rate) or stale(rate)
                if rival:
                    self._reference = rate
                    return round_at(rival, True)
            return copies
        if not prices or not rates[best]:
            return None
        if anchored:
            return round_at(anchor)
        incumbent = round_at(best) if best else RoundPlan("plain", min(room, self.max_window, SizedTreeBudget.PROBE_EVERY))

        if (not best or reply.rounds >= reply.check_at) and room > self.max_depth + 1:
            if not best and state.stats.unspeculated >= self.probe_every and self.steps >= reply.plain_retry_at:
                rival = max((depth for depth in rates if depth), key = rates.get, default = None)
                if rival is not None and room > self.max_depth + rival + 2 and affordable(rival, prices[rival], rates[best]):
                    self._reference = plain_rate
                    return round_at(rival, True)
            elif best and best == reply.depth:
                rivals = [depth for depth in rates if (depth > best or depth in capped - {0, best}) and
                          reply.rounds - reply.rechecked.get(depth, -SizedTreeBudget.PROBE_EVERY) >= SizedTreeBudget.PROBE_EVERY]
                rival = max(rivals, key = rates.get, default = None)
                if rival is not None and rates[rival] * self.probe_margin < rates[best]:
                    rival = max(rivals, key = bound)
                    rival = rival if bound(rival) > rates[best] else None
                if rival is not None and affordable(rival, prices[rival], rates[best]):
                    self._reference = rates[best]
                    return round_at(rival, True)
            if rival := unpriced(rates[best]) or stale(rates[best]):
                self._reference = rates[best] or None
                return round_at(rival, True)
        if best and (retry := self._mtp_plain_recheck(reply, room, rates[best])):
            return retry
        if state.copy_available and self.steps >= reply.copy_retry_at:
            probe, sources = self._source_probe(incumbent, [replace(state, can_draft = False)])
            if sources:
                regret = self.round_seconds(probe, rows) * self._overhead(1) - state.stats.expected(probe.rows[0]) / rates[best]
                if regret <= credit or self._unmeasured(sources, rows):
                    self._reference = rates[best]
                    probe = replace(probe, mtp_probe = True)
                    return self._split_due(probe) if self._measured_parts(probe, rows) else replace(probe, split = True)
        return incumbent

    def plan(self, rows: Sequence[RowState], prepared: _PreparedPlan | None = None) -> RoundPlan:
        """The next round for these rows, or a plain window."""
        valid = (prepared is not None and prepared.controller is self and prepared.epoch == self._plan_epoch
                 and prepared.rows == tuple(rows) and prepared.cycle_ready == self._cycle_ready(rows))
        self._plan_epoch += 1
        if valid:
            self.__dict__.update(prepared.changes)
            return prepared.plan
        bucket = _bucket(len(rows))
        floor = self._floor_depth(len(rows))
        while self._warmup and self._warmup[0] < floor:
            self._warmup.pop(0)
        room = min((state.remaining for state in rows if state.remaining is not None), default = 1 << 30)
        plain = RoundPlan("plain", max(1, min(self._window, room)))
        self._probing_sources, self._reference = {}, None
        if self.fixed_depth:
            exact = tuple(self._exact_row(state) for state in rows)
            return RoundPlan("round", rows = exact) if any(row.length for row in exact) else RoundPlan("plain", 1)
        if self._mtp_costs is not None and len(rows) == 1 and rows[0].stats.mtp is not None and rows[0].can_draft:
            self._mtp_probe_plain = False
            if mtp := self._mtp_plan(rows, room):
                return mtp
        cycle = self.cycle_cost.get(_bucket(len(rows)))
        trimmed_ready = self.trims and cycle is not None and cycle.ready
        parallel = self.trims and len(rows) > 1
        if self.trims and not trimmed_ready and all(state.can_draft for state in rows) and room > 1:
            # A short survivor cannot supply a cycle sample after a parallel plain window.
            if len(rows) == 1 and rows[0].stats.parallel_plain and room <= self.max_depth + 1:
                return self._winning_copy(rows) or RoundPlan("plain", min(self.max_window, room))
            if parallel:
                youngest = min(state.stats.tokens for state in rows)
                # Admissions can interrupt a plain window before the batch pays for a padded probe.
                if bucket not in self.plain_cost:
                    return RoundPlan("plain", min(max(self.min_window, 3), room))
                arriving = not youngest and any(state.stats.tokens for state in rows)
                if (arriving or self._parallel_credit < 0) and (copies := self._winning_copy(rows)):
                    return copies
                retiring = (self._parallel_credit < 0 and youngest > self.min_window and cycle is None
                            and any(b > bucket and curve.ready for b, curve in self.cycle_cost.items()))
                if arriving or retiring:
                    window = self.max_window if retiring else max(self.min_window, 3)
                    return RoundPlan("plain", min(window, room))
            return RoundPlan("round", rows = tuple(RowPlan("draft", self._cap(state, self.max_depth)) for state in rows),
                             split = True, trim = True)
        if self._warmup and not self.trims:
            depth = self._warmup[0]
            warmup = tuple(
                RowPlan("draft", self._cap(state, depth))
                if state.can_draft and self._cap(state, depth) else RowPlan()
                for state in rows
            )
            if any(row.source == "draft" for row in warmup):
                return RoundPlan("round", rows = warmup, split = True)
        if room > 2 and (bucket not in self.plain_cost or self.plain_cost[bucket].count < 2):
            return RoundPlan("plain", min(max(self.min_window, 3), room))

        rounds = {}
        for width in range(2, self.max_width + 1):
            candidate = self._round_at(width, rows, floor)
            if candidate.width > 1:
                rounds.setdefault(candidate.width, candidate)
        candidates = [plain] + list(rounds.values())
        chosen, probing = self._choose(candidates, rows, bucket)
        if parallel and not probing and chosen.kind == "plain" and self._parallel_credit < 0:
            return RoundPlan("plain", max(1, min(self.max_window, room)))
        if not probing:
            # The deepest affordable draft probe: a full-depth one may not fit the credit a reply earns.
            for depth in range(self.max_depth, max(1, floor - 1), -1) or [self.max_depth]:
                probe, sources = self._source_probe(chosen, rows, depth)
                probe = self._trimmed_plan(probe, rows, trimmed_ready)
                if sources and (self._affordable(probe, chosen, rows) or self._unmeasured(sources, rows)):
                    chosen, self._probing_sources, self._reference = probe, sources, self.score(chosen, rows)
                    break
                if "draft" not in sources.values() or probe.trim:
                    break
        chosen = self._trimmed_plan(chosen, rows, trimmed_ready)
        if chosen.trim:
            return chosen
        # A probe's first round re-measures the parts; the rest run fused, as a winner would.
        starting = probing and self._probe_left == self.probe_rounds - 1
        if chosen.kind == "round" and (starting or not self._measured_parts(chosen, rows)):
            chosen = replace(chosen, split = True)
        return self._split_due(chosen)

    def trim(self, plan: RoundPlan, rows: Sequence[RowState], confidences: Sequence[Sequence[float] | None]) -> RoundPlan:
        cycle = self.cycle_cost.get(_bucket(len(rows)))
        deepest = max(row.length for row in plan.rows)

        def expected(row, state, confidence, depth):
            length = min(depth, row.length)
            if confidence is None:
                return state.stats.expected(RowPlan("draft", min(length, self.max_depth)))
            return self.calibration.expected(confidence[:length])

        def rate(depth, seconds):
            tokens = sum(expected(row, state, confidence, depth) for row, state, confidence in zip(plan.rows, rows, confidences))
            return tokens / seconds(depth + 1)
        deepened = plan.controller_depth and self.deepened_profile is not None and cycle is not None and cycle.ready
        self._deepened_baseline = self._deepened_pending = None
        if deepened:
            # What the planned round would have verified of the same drafts, the gate's counterfactual.
            planned = max(range(min(deepest, plan.controller_depth) + 1), key = lambda depth: rate(depth, cycle.seconds))
            self._deepened_baseline = (planned, cycle.seconds(planned + 1))
        self._since_full += 1
        if self._since_full >= self.full_every:
            self._since_full = 0
            return plan
        if cycle is None or not cycle.ready:
            for width in (deepest + 1, max(1, (deepest + 1) // 2)):
                if cycle is None or cycle.points.get(width, (0.0, 0))[1] < 2:
                    return replace(plan, rows = tuple(RowPlan("draft", min(width - 1, row.length)) for row in plan.rows))
            return plan
        seconds = (lambda width: self._deepened_seconds(cycle, width)) if deepened else cycle.seconds
        depth = max(range(deepest + 1), key = lambda depth: rate(depth, seconds))
        trimmed = tuple(RowPlan("draft", min(depth, row.length)) for row in plan.rows)
        return replace(plan, rows = trimmed)

    def _exact_row(self, state: RowState) -> RowPlan:
        draft = RowPlan("draft", self._cap(state, self.max_depth)) if state.can_draft else RowPlan()
        copy = RowPlan("copy", self._cap(state, min(state.copy_available, self.max_copy)))
        best = copy if copy.length and state.stats.expected(copy) > state.stats.expected(draft) else draft
        return best if best.length else RowPlan()

    def _split_due(self, plan: RoundPlan) -> RoundPlan:
        if plan.kind == "round" and not plan.split and self._since_split + 1 >= self.split_every:
            return replace(plan, split = True)
        return plan

    def _measured_parts(self, plan: RoundPlan, rows: Sequence[RowState]) -> bool:
        verify = self.verify_cost.get(_bucket(len(rows)), {}).get(plan.width)
        if verify is None or verify.count < 2:
            return False
        for row, state in zip(plan.rows, rows):
            if row.source == "draft":
                cost = self.draft_cost.get(self.draft_depth(row.length))
                if cost is None or cost.count < 2:
                    return False
                if state.catch_up and not state.folded_replay and self.catch_up_cost.value is None:
                    return False
        return True

    def _choose(self, candidates, rows, bucket) -> tuple[RoundPlan, bool]:
        trimmed_ready = self.trims and self._cycle_ready(rows)
        if self._probe_left > 0:
            # A probe runs a few rounds: one sample moves a rarely drafted position too little.
            probe = next((p for p in candidates if self._identity(p, bucket) == self._probe), None)
            if probe is not None and trimmed_ready and self._all_draft(probe):
                probe = None
            if (probe is not None and probe.kind == "round" and len(rows) == 1 and probe.rows[0].source == "draft"
                    and rows[0].priming and not rows[0].folded_replay):
                # Its width can now draft a prompt still to prime, which only a probe admitted at that price may pay.
                best = max(candidates, key = lambda plan: self.score(plan, rows))
                probe = probe if self._affordable(probe, best, rows) else None
            if probe is not None:
                self._probe_left -= 1
                self._reference = max(self.score(plan, rows) for plan in candidates)
                return self._shorten(probe), True
            self._probe_left = 0
        rounds = [plan for plan in candidates if plan.kind == "round"]
        unspeculated = self._unspeculated
        if self.reply_local_doubt and len(rows) == 1 and rows[0].can_draft:
            # The previous reply's plain run supplies no acceptance evidence for this one.
            unspeculated = rows[0].stats.unspeculated
        optimism = self.optimism * 0.5 ** (unspeculated / self.doubt_half_life)
        doubt = 1.0
        if rounds and optimism:
            point = max(rounds, key = lambda plan: self.score(plan, rows))
            doubt = self.score(point, rows) / max(self.score(plan, rows, optimism = optimism)
                                                  for plan in rounds if plan.width <= point.width)
        worth = lambda plan: self._worth(plan, rows) * (doubt if plan.kind == "plain" else 1.0)
        best = max(candidates, key = worth)
        current = next((p for p in candidates if self._identity(p, bucket) == self._current), None)
        if current is not None and worth(best) < worth(current) * self.hysteresis:
            best = current
        if self.steps >= self._next_probe:
            self._next_probe = self.steps + self.probe_every
            top = self.score(best, rows)

            def stale(plan):
                identity = self._identity(plan, bucket)
                gap = self._stale_gap.get(identity, self.stale_after)
                return self.steps - self._measured_at.get(identity, -gap) >= gap

            rivals = [
                plan for plan in candidates
                if plan is not best
                and not (trimmed_ready and self._all_draft(plan))
                and (plan.kind != "plain" and self.score(plan, rows) * self.probe_margin >= top or stale(plan))
            ]
            probe = min(rivals, key = lambda plan: self._measured_at.get(self._identity(plan, bucket), -1), default = None)
            if probe is not None and self._affordable(self._shorten(probe), best, rows, self.probe_rounds):
                self._probe, self._probe_left = self._identity(probe, bucket), self.probe_rounds - 1
                self._reference = top
                if self.score(probe, rows) * self.probe_margin < top:
                    gap = self._stale_gap.get(self._probe, self.stale_after)
                    self._stale_gap[self._probe] = min(2 * gap, self.max_stale_after)
                return self._shorten(probe), True
        identity = self._identity(best, bucket)
        if best.kind == "plain":
            self._window = min(self._window * 2, self.max_window) if identity == self._current else self.min_window
            best = RoundPlan("plain", min(self._window, best.length))
        else:
            self._window = self.min_window
        held = self._current
        # A reply's last rounds are only as wide as it has tokens left: they do not unseat the width the next reply starts at.
        if held is None or held[1] != "round" or any(state.remaining is None or state.remaining >= held[2] for state in rows):
            self._current = identity
        return best, False

    def _worth(self, plan: RoundPlan, rows: Sequence[RowState]) -> float:
        return self.score(plan, rows) * (self.plain_margin if plan.kind == "plain" else 1.0)

    def _shorten(self, plan: RoundPlan) -> RoundPlan:
        return RoundPlan("plain", min(self.min_window, plan.length)) if plan.kind == "plain" else plan

    def _available(self, state: RowState, source: str, depth: int | None = None) -> int:
        if source == "copy":
            return self._cap(state, min(state.copy_available, self.max_copy, self._COPY_PROBE))
        # Full depth by default: a shallower probe never re-measures the deeper positions.
        return self._cap(state, depth or self.max_depth) if state.can_draft else 0

    def _due(self, state: RowState, source: str) -> bool:
        return bool(self._available(state, source)) and state.stats.tokens >= state.stats.probe_at[source]

    def _regret(self, probe: RoundPlan, best: RoundPlan, rows: Sequence[RowState]) -> float:
        seconds = (self.round_seconds(probe, rows) * self._overhead(len(rows)) if probe.kind == "round"
                   else probe.length * self._plain_step(_bucket(len(rows))))
        return seconds * max(0.0, 1.0 - self.score(probe, rows, planning = False) / self.score(best, rows))

    def _affordable(self, probe: RoundPlan, best: RoundPlan, rows: Sequence[RowState], rounds: int = 1) -> bool:
        credit = self._parallel_credit if self.trims and len(rows) > 1 else self._credit
        return self._regret(probe, best, rows) * rounds <= credit

    def _unmeasured(self, sources: dict[int, str], rows: Sequence[RowState]) -> bool:
        if self.trims and len(rows) > 1 and self._parallel_credit < 0:
            return False
        return any((self.copy_acceptance if source == "copy" else self.draft_acceptance[0]).count <= 1 for source in sources.values())

    def _account(self, batch: int, emitted: int, seconds: float, charged: float | None = None, *, native: bool = False) -> None:
        earned = self.explore_fraction * seconds
        spent = 0.0
        if self._reference is not None:
            charged = seconds if charged is None else charged
            spent = charged * max(0.0, 1.0 - emitted / (charged * self._reference))
        if native:
            self._mtp_debt += spent
        self._credit += earned - (0.0 if native else spent)
        if self.trims and batch > 1:
            # A probe for one reply delays every row in the batch.
            self._parallel_credit += earned / batch - spent

    def _source_probe(self, plan: RoundPlan, rows: Sequence[RowState], depth: int | None = None) -> tuple[RoundPlan, dict[int, str]]:
        # Losing sources get no samples; each row retries unused ones, exponentially rarer.
        base = list(plan.rows) if plan.kind == "round" else [RowPlan()] * len(rows)
        probing = {}
        for i, state in enumerate(rows):
            due = [
                source for source in ("copy", "draft")
                if base[i].source != source and self._due(state, source)
            ]
            if due:
                source = min(due, key = lambda source: state.stats.probe_at[source])
                base[i] = RowPlan(source, self._available(state, source, depth))
                probing[i] = source
        return (RoundPlan("round", rows = tuple(base)), probing) if probing else (plan, probing)

    def interrupts_plain(self, rows: Sequence[RowState]) -> bool:
        """Whether copies now on offer are worth ending a plain window early for."""
        plain_plan = RoundPlan("plain", 1)
        probe, sources = self._source_probe(plain_plan, rows)
        if "copy" in sources.values() and (self._affordable(probe, plain_plan, rows) or self._unmeasured(sources, rows)):
            return True
        return self._winning_copy(rows, first = True) is not None

    def _winning_copy(self, rows: Sequence[RowState], *, first: bool = False, minimum_rate: float | None = None) -> RoundPlan | None:
        if not any(state.copy_available for state in rows):
            return None
        copying = [RowState(state.stats, False, state.copy_available, state.remaining) for state in rows]
        best = None
        rate = minimum_rate if minimum_rate is not None else self.score(RoundPlan("plain", 1), rows) * self.plain_margin
        widest = 1 + min(self.max_copy, max(state.copy_available for state in rows))
        for width in range(2, widest + 1):
            copies = self._round_at(width, copying)
            if copies.width > 1 and (score := self.score(copies, rows)) > rate:
                if first:
                    return copies
                best, rate = copies, score
        if best is None:
            return None
        return self._split_due(best) if self._measured_parts(best, rows) else replace(best, split = True)

    def observe_interval(self, seconds: float) -> None:
        if self._mtp_charge is not None:
            (equivalent, charged, limit), self._mtp_charge = self._mtp_charge, None
            if math.isfinite(seconds):
                self._mtp_debt += max(0.0, min(seconds, limit) - equivalent - charged)
        if self._mtp_interval is not None:
            (reply, depth, inner), self._mtp_interval = self._mtp_interval, None
            if 0 < seconds <= self._STALL_RATIO * inner:
                window = self._mtp_costs.setdefault(depth, deque(maxlen = SizedTreeBudget.PRICE_SAMPLES))
                window.append(seconds)
                if reply.trial == depth and len(window) >= 2:
                    reply.trial, reply.attempts, reply.check_at = 0, 0, reply.rounds
        if self._priced_round is None:
            return
        (bucket, priced), self._priced_round = self._priced_round, None
        if math.isfinite(seconds) and seconds > 0 and priced > 0:
            ratios = self._overhead_ratios.setdefault(bucket, deque(maxlen = 3))
            ratios.append(min(max(seconds / priced, 1.0), 2.0))
            if len(ratios) > 1:
                self.round_overhead.setdefault(bucket, _Ema()).update(median(ratios) if len(ratios) == 3 else min(ratios), self.cost_alpha)

    def record_plain(self, rows: Sequence[RowState], steps: int, seconds: float, step_seconds: float | None = None) -> None:
        if steps <= 0:
            return
        self._plan_epoch += 1
        bucket = _bucket(len(rows))
        native = len(rows) == 1 and rows[0].can_draft and rows[0].stats.mtp is not None
        paid = native and self._mtp_probe_plain
        if self._mtp_costs is not None:
            self._mtp_previous = self._mtp_interval = self._mtp_charge = None
            if len(rows) == 1 and (reply := rows[0].stats.mtp) is not None:
                reply.depth, reply.trial, reply.attempts = None, 0, 0
                if native and step_seconds is not None and math.isfinite(step_seconds) and step_seconds > 0:
                    self._mtp_plain_at = self.steps + steps
                    price = self.plain_cost.get(1)
                    if paid and self._reference is not None:
                        reply.plain_gap = 2 * reply.plain_gap if step_seconds * self._reference > 1 else 1
                    if self._mtp_probe_plain and price is not None and step_seconds < self._mtp_plain_step():
                        self._mtp_plain_cost = _Ema(step_seconds, price.count + 1)
                    elif self._mtp_plain_cost.count:
                        self._mtp_plain_cost.update_time(step_seconds, self.cost_alpha)
                self._mtp_probe_plain = False
        if step_seconds is not None:
            self.plain_cost.setdefault(bucket, _Ema()).update_time(step_seconds, self.cost_alpha)
        for state in rows:
            state.stats.tokens += steps
            state.stats.unspeculated += steps
            if len(rows) > 1:
                state.stats.parallel_plain = True
        self.tokens += steps * len(rows)
        self.steps += steps
        self._unspeculated += steps
        self._priced_round = None
        overhead = self.round_overhead.get(bucket)
        if overhead is not None:
            overhead.value = 1.0 + (overhead.value - 1.0) * 0.5 ** (steps / self._OVERHEAD_HALF_LIFE)
        self._overhead_ratios.pop(bucket, None)
        self._account(len(rows), steps * len(rows), seconds, native = paid)
        self._reference = None
        self._measured_at[(bucket, "plain")] = self.steps

    def deepening_pays(self, plan: RoundPlan, rows: Sequence[RowState], retry: bool = False) -> bool:
        """Deeper rounds are assumed to pay at first; a retry admits one after a doubling gap."""
        if self.deepened_cost.count < self._DEEPENED_TRIAL:
            return True
        reference = self.deepened_reference.value if self.deepened_profile is not None else self.round_seconds(plan, rows)
        if self.deepened_emitted.value * reference > self.deepened_planned.value * self.deepened_cost.value:
            self._deepened_retry = None
            return True
        if not retry:
            return False
        at, gap = self._deepened_retry or (self.tokens + self._base_backoff, self._base_backoff)
        if self.tokens < at:
            self._deepened_retry = (at, gap)
            return False
        gap = min(2 * gap, self._max_backoff)
        self._deepened_retry = (self.tokens + gap, gap)
        return True

    def _deepened_shape(self, width: int) -> float:
        return self._extrapolate(sorted(self.deepened_profile[1].items()), width, 0.0)

    def _deepened_seconds(self, cycle: _CycleCosts, width: int) -> float:
        if width in self._deepened_cycles:
            return self._deepened_cycles[width].value
        scales = [cost.value / self._deepened_shape(rows) for rows, cost in self._deepened_cycles.items()]
        scale = median(scales) if scales else cycle.seconds(self.max_depth + 1) / self.deepened_profile[0]
        return self._deepened_shape(width) * scale

    def observe_cycle(self, plan: RoundPlan, rows: Sequence[RowState], cycle_seconds: float, first_use: bool = False,
                      cold: bool = False) -> None:
        """A cold round also drafted its own block or read a backlog flush, so it prices no width."""
        if self._calibration_wait is not None:
            covered, limit = self._calibration_wait
            self._calibration_wait = None
            self._parallel_credit -= max(0.0, min(cycle_seconds, limit) - covered)
        if cold:
            self._priced_round = None
        if not (self.trims and plan.trim and not first_use and all(row.source == "draft" for row in plan.rows)):
            return
        if plan.controller_depth:
            # The gate's four statistics cover the same rounds: those whose emission was recorded and whose cycle counts.
            pending, self._deepened_pending = self._deepened_pending, None
            if pending is None or cold or not math.isfinite(cycle_seconds) or cycle_seconds <= 0 or any(
                    state.remaining is not None and state.remaining <= max(self.deepened_profile[1]) for state in rows):
                return
            price = self._deepened_cycles.setdefault(plan.width, _Ema())
            seconds = cycle_seconds if price.value is None else min(max(cycle_seconds, 0.5 * price.value), 2.0 * price.value)
            price.update_time(seconds, self.cost_alpha)
            self.deepened_emitted.update(pending[0], self.acceptance_alpha)
            self.deepened_planned.update(pending[1], self.acceptance_alpha)
            self.deepened_cost.update_time(cycle_seconds, self.cost_alpha)
            self.deepened_reference.update(self._deepened_baseline[1], self.cost_alpha)
        elif not cold and all(state.remaining is None or state.remaining > self.max_depth + 1 for state in rows):
            self.cycle_cost.setdefault(_bucket(len(rows)), _CycleCosts()).observe(plan.width, cycle_seconds)

    def record_round(
        self,
        plan: RoundPlan,
        rows: Sequence[RowState],
        accepted: Sequence[int],
        *,
        seconds: float,
        draft_seconds: float = 0.0,
        catch_up_seconds: float = 0.0,
        first_use: bool = False,
        confidences: Sequence[Sequence[float] | None] | None = None,
        cycle_seconds: float | None = None,
    ) -> None:
        """accepted[i] counts row i's accepted drafts; first_use rounds update no cost."""
        self._plan_epoch += 1
        bucket = _bucket(len(rows))
        alpha = self.acceptance_alpha
        native = plan.mtp_probe and len(rows) == 1 and rows[0].can_draft and rows[0].stats.mtp is not None
        if self._mtp_costs is not None:
            self._record_mtp_round(plan, rows, seconds, first_use)
        wall = seconds * self._overhead(len(rows))
        emitted = sum(min(max(0, int(count)), row.length) + 1 for row, count in zip(plan.rows, accepted))
        calibrating = plan.trim and len(rows) > 1 and not self._cycle_ready(rows) and bucket in self.plain_cost
        self._calibration_wait = None
        stall_free = None
        if calibrating or self._reference is not None:
            limit = self._STALL_RATIO * self.round_seconds(plan, rows) * self._overhead(len(rows))
            stall_free = min(wall, limit)
            if calibrating:
                plain = emitted * self._plain_step(bucket) / len(rows)
                self._parallel_credit -= max(0.0, stall_free - plain)
                # The completed cycle can still owe a wait for the next block.
                self._calibration_wait = (max(wall, plain), limit)
        if native and plan.rows[0].source == "draft" and self._reference is not None:
            equivalent = emitted / self._reference
            window = self._mtp_costs.get(plan.rows[0].length)
            if window:
                limit = max(limit, self._STALL_RATIO * _lower_quartile(window, SizedTreeBudget.PROBE_SAMPLES))
            self._mtp_charge = equivalent, max(0.0, stall_free - equivalent), limit
        self._account(len(rows), emitted, wall, stall_free, native = native)
        if native:
            self._probing_sources, self._reference = {}, None
        for i, (row, state, count) in enumerate(zip(plan.rows, rows, accepted)):
            count = max(0, min(int(count), row.length))
            # An engine-deepened round trains only the positions the controller can plan.
            depth = 0 if plan.tree else (min(row.length, plan.controller_depth)
                                         if plan.controller_depth and row.source == "draft" else row.length)
            stats = state.stats
            if self._reference is None:
                stats.unspeculated = 0
            if row.source == "draft":
                stats.parallel_plain = False
            for position in range(min(count + 1, depth)):
                sample = 1.0 if position < count else 0.0
                if row.source == "draft":
                    stats.draft[position].update(sample, alpha)
                    stats.draft_seen[position] = True
                    self.draft_acceptance[position].update(sample, self.load_alpha)
                elif row.source == "copy":
                    stats.copy.update(sample, alpha)
                    self.copy_acceptance.update(sample, self.load_alpha)
            if row.source in stats.backoff:
                # A source resets its back-off only by winning a round, not by riding a probe.
                if i in self._probing_sources:
                    stats.backoff[row.source] = min(stats.backoff[row.source] * 2, self._max_backoff)
                elif self._reference is None:
                    stats.backoff[row.source] = self._base_backoff
            stats.tokens += count + 1
            self.tokens += count + 1
            if row.source in stats.probe_at:
                stats.probe_at[row.source] = stats.tokens + stats.backoff[row.source]
        if self._reference is None:
            self._unspeculated = 0
        self._probing_sources, self._reference = {}, None
        self.steps += (sum(min(int(a), row.length) for a, row in zip(accepted, plan.rows)) + len(rows)) / len(rows)
        if plan.controller_depth and not plan.tree and not first_use:
            count = max(0, min(int(accepted[0]), plan.rows[0].length))
            if self.deepened_profile is None:
                self.deepened_emitted.update(count + 1, alpha)
                self.deepened_planned.update(min(count, plan.controller_depth) + 1, alpha)
                self.deepened_cost.update_time(seconds, self.cost_alpha)
            elif plan.trim and self._deepened_baseline is not None:
                self._deepened_pending = (count + 1, min(count, self._deepened_baseline[0]) + 1)
        for row, count, confidence in zip(plan.rows, accepted, confidences or ()):
            if row.source == "draft" and confidence is not None:
                self.calibration.observe(confidence, row.length, max(0, min(int(count), row.length)))
        self._priced_round = None
        if first_use or plan.controller_depth:
            return

        if cycle_seconds is not None:
            self.observe_cycle(plan, rows, cycle_seconds)

        # A trimmed row's drafting is that of the full block ``plan`` drafted it as.
        depths = [self.draft_depth(self._cap(state, self.max_depth) if plan.trim else row.length)
                  for row, state in zip(plan.rows, rows) if row.source == "draft" and row.length]
        draft_rows = [state for row, state in zip(plan.rows, rows) if row.source == "draft"]
        catch_up = self._replay_pairs(draft_rows)
        solo = len(rows) == 1 and rows[0].stats.mtp is not None
        replayed = rows[0].mtp_backlog if solo and rows[0].mtp_backlog is not None else catch_up
        if replayed and catch_up_seconds > 0 and (plan.split or solo):
            self.catch_up_cost.update_time(catch_up_seconds / replayed, self.cost_alpha)
        verify = self.verify_cost.setdefault(bucket, {}).setdefault(plan.width, _Ema())
        if plan.split:
            self._since_split = 0
            verify.update_time(max(seconds - draft_seconds - catch_up_seconds, 1e-9), self.cost_alpha)
            # Only a round drafting one depth for every row can attribute its drafting time.
            if depths and len(set(depths)) == 1:
                depth, sample = depths[0], draft_seconds / len(depths)
                cost = self.draft_cost.setdefault(depth, _Ema())
                self.draft_replay_pairs.setdefault(depth, 0.0)
                pairs = sum(state.catch_up for state in draft_rows) / len(depths) if not catch_up and not catch_up_seconds else 0.0
                # Replay pairs follow the same minimum/clipping filter as their duration.
                if cost.count == 1:
                    if sample < cost.value:
                        self.draft_replay_pairs[depth] = pairs
                else:
                    if cost.count > 1 and sample > 2 * cost.value:
                        pairs *= 2 * cost.value / sample
                    rate = max(self.cost_alpha, 1.0 / (cost.count + 1))
                    self.draft_replay_pairs[depth] += rate * (pairs - self.draft_replay_pairs[depth])
                cost.update_time(sample, self.cost_alpha)
        else:
            self._since_split += 1
            drafting = sum(self._draft_seconds(depth) for depth in depths)
            if not catch_up:
                drafting += sum(state.catch_up for state in draft_rows) * self._catch_up_seconds()
            if drafting:
                hidden = min(max(self._verify_seconds(bucket, plan.width) + drafting - seconds + catch_up_seconds, 0.0), drafting)
                self.hidden_drafting.setdefault(bucket, _Ema()).update(hidden, self.cost_alpha)
            else:
                verify.update_time(seconds, self.cost_alpha)
        if depths and self._warmup and self._warmup[0] >= max(depths):
            self._warmup.pop(0)
        self._measured_at[self._identity(plan, bucket)] = self.steps
        if verify.count >= 2 and (self._cycle_ready(rows) if plan.trim else not plan.split):
            self._priced_round = (bucket, self.round_seconds(plan, rows))

    def _record_mtp_round(self, plan: RoundPlan, rows: Sequence[RowState], seconds: float, first_use: bool) -> None:
        previous, self._mtp_previous, self._mtp_interval = self._mtp_previous, None, None
        self._mtp_charge = None
        if len(rows) != 1 or not rows[0].can_draft or (reply := rows[0].stats.mtp) is None:
            return
        state, depth = rows[0], plan.rows[0].length
        if plan.rows[0].source != "draft":
            reply.trial, reply.attempts = 0, 0
            if plan.rows[0].source == "copy":
                if plan.mtp_probe:
                    reply.copy_backoff = min(2 * (reply.copy_backoff or self._base_backoff), self._max_backoff)
                    reply.copy_retry_at = self.steps + reply.copy_backoff
                else:
                    reply.copy_retry_at, reply.copy_backoff = 0, 0
            return
        self._mtp_priced_at[depth] = self.steps
        checked = reply.rounds >= reply.check_at
        reply.rounds += 1
        if plan.mtp_probe:
            reply.plain_retry_at = self.steps + self.probe_every
            timed = int(not first_use)
            reply.attempts = timed + (reply.attempts if reply.trial == depth else 0)
            reply.trial = depth
            reply.reference = self._reference
            reply.trials[depth] = reply.trials.get(depth, 0) + timed
            if len(self._mtp_costs.get(depth, ())) >= 2:
                reply.rechecked[depth] = reply.rounds
        else:
            changed = reply.depth != depth
            if changed:
                reply.depth_since = reply.rounds
            reply.trial, reply.attempts, reply.depth = 0, 0, depth
            if reply.rounds > SizedTreeBudget.PROBE_SAMPLES and (checked or changed):
                cadence = (SizedTreeBudget.PROBE_EVERY if reply.rounds - reply.depth_since < SizedTreeBudget.RATE_ROUNDS
                           else SizedTreeBudget.PROBE_SETTLED_EVERY)
                reply.check_at = reply.rounds + cadence
        backlog = state.catch_up if state.mtp_backlog is None else state.mtp_backlog
        if (first_use or plan.split or backlog > self.max_depth + 1
                or state.remaining is not None and state.remaining <= self.max_depth + 1):
            return
        self._mtp_previous = reply, depth
        if previous is not None and previous[0] is reply and previous[1] == depth:
            self._mtp_interval = reply, depth, seconds


class TreeCalibration:
    """P(accept | parent) = sigmoid(alpha + beta * logit q) per depth, ridge-fit to PRIOR: a free fit diverges."""

    RECORDS, MIN_RECORDS, REFIT_EVERY, STEPS, HALVINGS = 512, 32, 32, 4, 12
    ALPHA_BOUND, BETA_BOUNDS = 8.0, (0.4, 4.0)
    # (alpha, beta) about where DFlash2 selectors' fits settle at every depth: a confident q promises more than it keeps.
    PRIOR = (-0.5, 0.65)

    def __init__(self, depths: int):
        self.alpha, self.beta = np.full(depths, self.PRIOR[0]), np.full(depths, self.PRIOR[1])
        self._logits, self._hits = np.zeros((depths, self.RECORDS)), np.zeros((depths, self.RECORDS))
        self._seen = [0] * depths
        self._rounds = 0
        self.parameters = mx.array(np.stack([self.alpha, self.beta]), mx.float32)

    def observe(self, depths: Sequence[int], parents: Sequence[int], logq: Sequence[float], path: Sequence[int]) -> None:
        walked = set(path)   # the verified rows the target took, from row 0
        for row in range(1, len(parents)):
            if parents[row] in walked:
                depth = depths[row] - 1
                at = self._seen[depth] % self.RECORDS
                q = min(max(math.exp(logq[row]), 1e-6), 1.0 - 1e-6)
                self._logits[depth, at], self._hits[depth, at] = math.log(q / (1.0 - q)), row in walked
                self._seen[depth] += 1
        self._rounds += 1
        if self._rounds % self.REFIT_EVERY == 0:
            self._refit()

    def _refit(self) -> None:
        seen = np.array(self._seen)
        ready = seen >= self.MIN_RECORDS
        if not ready.any():
            return
        x, y = self._logits, self._hits
        kept = (np.arange(self.RECORDS) < seen[:, None]).astype(np.float64)
        alpha, beta = self.alpha, self.beta

        def loss(a, b):
            z = a[:, None] + b[:, None] * x
            softplus = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))   # np.logaddexp is 5x slower
            return (kept * (softplus - y * z)).sum(1) + 0.5 * ((a - self.PRIOR[0]) ** 2 + (b - self.PRIOR[1]) ** 2)

        for _ in range(self.STEPS):
            p = 1.0 / (1.0 + np.exp(-(alpha[:, None] + beta[:, None] * x)))
            weight, residual = kept * p * (1.0 - p), kept * (p - y)
            g_alpha, g_beta = alpha - self.PRIOR[0] + residual.sum(1), beta - self.PRIOR[1] + (residual * x).sum(1)
            h_alpha, h_cross, h_beta = 1.0 + weight.sum(1), (weight * x).sum(1), 1.0 + (weight * x * x).sum(1)
            det = h_alpha * h_beta - h_cross * h_cross
            free = beta - (h_alpha * g_beta - h_cross * g_alpha) / det
            next_beta = np.clip(free, *self.BETA_BOUNDS)
            # A slope held at a bound leaves the offset its own step, not its share of a step the slope did not take.
            step = np.where(next_beta == free, (h_beta * g_alpha - h_cross * g_beta) / det, g_alpha / h_alpha)
            next_alpha = np.clip(alpha - step, -self.ALPHA_BOUND, self.ALPHA_BOUND)
            # Full Newton steps oscillate between the bounds once records saturate the sigmoid: halve until the loss falls.
            before, scale = loss(alpha, beta) * (1 + 1e-12), np.ones_like(alpha)   # rounding at the optimum is not a rise
            for halving in range(self.HALVINGS + 1):
                worse = loss(alpha + scale * (next_alpha - alpha), beta + scale * (next_beta - beta)) > before
                if not worse.any():
                    break
                scale = np.where(worse, 0.0 if halving == self.HALVINGS else scale / 2, scale)
            alpha, beta = alpha + scale * (next_alpha - alpha), beta + scale * (next_beta - beta)
        self.alpha, self.beta = np.where(ready, alpha, self.alpha), np.where(ready, beta, self.beta)
        self.parameters = mx.array(np.stack([self.alpha, self.beta]), mx.float32)


_NARROW_TREE_ROWS = 8   # mlx-vlm's DECODE_BLOCK_SIZE
_WIDE_ROUND_LIMIT = 1.25


class SizedTreeBudget:
    calibration: TreeCalibration | None = None
    sampled: SizedTreeBudget | None = None

    COST_ALPHA = 1 / 8
    PRICE_SAMPLES, PRICE_CHANGE = 32, 0.05
    RATE_ALPHA, RATE_ROUNDS = 1 / 64, 16   # until this many rounds set the rate, a round sizes by its own best ratio
    PROBE_EVERY, PROBE_SETTLED_EVERY, PROBE_SAMPLES = 8, 64, 4
    RECENT_ALPHA, YIELD_PROBES = 1 / 4, (3, 48)
    # A round costs about two plain steps.
    MIN_ROUND_TOKENS = 2.0
    pinned = 0
    wide_price: float | None = None

    def __init__(self, tree_work: dict[int, float], *, frontier: bool = False, settle_each_reply: bool = False,
                 plain_prior: float | None = None, compare_chain: bool = False):
        self.prior_work = dict(tree_work)
        self._plain_prior = plain_prior
        self.compare_chain = compare_chain
        self._emitted, self._spent = _Ema(), _Ema()
        # Tree rounds run where a copy was on offer: a drafter also does best where the text repeats its prompt.
        self._copyable = _Ema(), _Ema()
        self._recent, self._yielded, self._probe_after = (_Ema(), _Ema()), 0, self.YIELD_PROBES[0]
        self.yields = 0
        self._rounds, self._reply = 0, None
        self._reply_widths = set() if settle_each_reply else None
        self._best, self._unpriced = None, None
        self.samples = dict.fromkeys(tree_work, 0)
        self._durations = {rows: deque(maxlen = self.PRICE_SAMPLES) for rows in tree_work}
        self._last_sample_round = dict.fromkeys(tree_work, 0)
        self._retest_at, self._retesting = {}, 0
        if frontier:
            self._prices = dict(sorted(tree_work.items()))
            self._probe_due, self._probe_attempted = 0, False
        else:
            self._prices = None
            self.live = {rows: _Ema() for rows in tree_work}

    @property
    def widest(self) -> int:
        return max(self.prior_work)

    def choose(self, room: int | None = None) -> int:
        if room is None or room >= self.widest or not self.compare_chain:
            return self.widest
        return max((rows for rows in self.prior_work if rows <= _NARROW_TREE_ROWS), default = min(self.prior_work))

    def one_pass(self, rows: int) -> bool:
        return self.compare_chain and _NARROW_TREE_ROWS < rows <= self.widest

    def narrows(self) -> bool:
        return self._cost(self.widest) > (1 + self.PRICE_CHANGE) * min(map(self._cost, self.prior_work))

    def yields_to_controller(self, state: RowState, trained: int, plain_seconds: float | None = None) -> bool:
        if state.stats.expected(RowPlan("draft", trained)) >= self.MIN_ROUND_TOKENS:
            return False
        if self.compare_chain:
            return True
        if plain_seconds is None and self._plain_prior is not None:
            # Bound startup sampling even if the initial trees cannot be priced.
            if self._spent.count < self.PROBE_SAMPLES and self._rounds < self.RATE_ROUNDS:
                return False
            plain_seconds = self._plain_prior
        rate, (emitted, spent) = self._rate(), self._recent
        if plain_seconds is not None and (rate is not None and rate * plain_seconds >= 1.0
                                          or emitted.count and emitted.value / spent.value * plain_seconds >= 1.0):
            self._probe_after, self._yielded = self.YIELD_PROBES[0], 0
            return False
        if self._yielded >= self._probe_after:
            return False
        self._yielded += 1
        self.yields += 1
        return True

    def plain_window(self, length: int) -> int:
        return max(1, min(length, self._probe_after - self._yielded + 1))

    def plain_step(self) -> None:
        self._yielded = min(self._yielded + 1, self._probe_after)

    def _rate(self, copyable: bool = False, remaining: int | None = None) -> float | None:
        emitted, spent = self._copyable if copyable else (self._emitted, self._spent)
        if emitted.count < (self.PROBE_SAMPLES if copyable else self.RATE_ROUNDS):
            return None
        return (emitted.value if remaining is None else min(emitted.value, remaining)) / spent.value

    def observe_copyable(self, rows: int, emitted: int) -> None:
        if not self._spent.count:   # until a round is priced, costs are relative work, not seconds
            return
        for ema, sample in zip(self._copyable, (emitted, self._cost(rows))):
            ema.update(sample, self.RATE_ALPHA)

    def _cost(self, rows: int) -> float:
        if self._prices is not None:
            return self._prices[rows]
        live = self.live[rows]
        if live.value is not None:
            return live.value
        measured = [(entry.value, self.prior_work[width]) for width, entry in self.live.items() if entry.value is not None]
        return self.prior_work[rows] * (sum(a for a, _ in measured) / sum(b for _, b in measured) if measured else 1.0)

    def _observed_duration(self, durations: deque[float]) -> float:
        ordered = sorted(durations)
        est = ordered[len(ordered) // 4]
        if len(durations) > self.PROBE_SAMPLES:
            recent = sorted(list(durations)[-self.PROBE_SAMPLES:])
            est = min(est, recent[len(recent) // 4])
        return est

    def _update_prices(self) -> None:
        observed = {
            rows: self._observed_duration(durations)
            for rows, durations in self._durations.items()
            if durations
        }
        scale = median(value / self.prior_work[rows] for rows, value in observed.items())
        for rows, work in self.prior_work.items():
            self._prices[rows] = observed.get(rows, work * scale)

    def size(self, nodes: Sequence[tuple[float, int]]) -> int:
        """The rows to verify, from each node after the anchor, best first: its path probability and depth."""
        self._retesting, offered = 0, len(nodes) + 1
        if self.pinned:
            return min(self.pinned, offered)
        widths = [rows for rows in self.prior_work if rows <= offered]
        if self.compare_chain:
            # 8 rows cost a dense target little more than 3: fewer run only where fewer are offered.
            least = max((rows for rows in widths if rows <= _NARROW_TREE_ROWS), default = 0)
            widths = [rows for rows in widths if rows >= least]
        rate = self._rate()
        tokens, best, most = 1.0, min(self.prior_work), -math.inf
        for rows, (probability, _) in enumerate(nodes, 2):
            tokens += probability
            if rows in widths:
                cost = self._cost(rows)
                value = tokens / cost if rate is None else tokens - rate * cost
                if value > most:
                    best, most = rows, value
        if self.compare_chain:
            ceiling = self._cost(best) * (1 + self.PRICE_CHANGE)
            best = max((rows for rows in widths if best < rows and self._cost(rows) <= ceiling), default = best)
        self._rounds += 1
        probe_round = self._rounds
        self._best = best
        unpriced, self._unpriced = self._unpriced, None
        if unpriced is not None and unpriced[0] in widths:
            self._retesting = unpriced[1]
            return unpriced[0]
        due = probe_round % self.PROBE_EVERY == 0
        if due and self._retest_at:
            for width, ready in list(self._retest_at.items()):
                if ready <= probe_round and width in widths:
                    self._retest_at.pop(width, None)
                    if probe_round - self._last_sample_round[width] >= self.PROBE_EVERY:
                        self._retesting = width
                        return width
        if self._prices is not None:
            if due and (not self._probe_due or probe_round % self.PROBE_SETTLED_EVERY == 0):
                self._probe_due = probe_round
                self._probe_attempted = False
            if not self._probe_due:
                return best
            probe_round = self._probe_due
        elif not due:
            return best
        stale = min(
            widths,
            key = lambda w: (0, self.samples[w], 0) if self.samples[w] < self.PROBE_SAMPLES else (1, self._last_sample_round[w], self.samples[w]),
            default = best,
        )
        settled = self.samples[stale] >= self.PROBE_SAMPLES
        probe = not settled or probe_round % self.PROBE_SETTLED_EVERY == 0
        if self._prices is not None:
            # Retry once so repeated unusable durations cannot turn every round into a probe.
            if not probe or self._probe_attempted:
                self._probe_due = 0
            self._probe_attempted = probe
        return stale if probe else best

    def reply_round(self, reply: ReplyStats) -> None:
        if self._reply_widths is not None and reply is not self._reply:
            self._reply, self._unpriced = reply, None
            self._reply_widths.clear()

    def observe(self, rows: int, ranks: Sequence[int], seconds: float, first_use: bool = False) -> None:
        retesting, self._retesting = self._retesting, 0
        if self._spent.count:
            self._recent[0].update(1 + len(ranks), self.RECENT_ALPHA)
            self._recent[1].update(self._cost(rows), self.RECENT_ALPHA)
        sampled, self._yielded = self._yielded >= self._probe_after, 0
        hot = not first_use
        if self._reply_widths is not None:
            hot = hot and rows in self._reply_widths
            self._reply_widths.add(rows)
        if not hot or not math.isfinite(seconds) or seconds <= 0:
            if rows != self._best:
                self._unpriced = rows, retesting
            return
        if sampled:
            self._probe_after = min(2 * self._probe_after, self.YIELD_PROBES[1])
        win = self._durations[rows]
        prev = self._observed_duration(win) if win else None
        prev_round = self._last_sample_round[rows]
        win.append(seconds)
        self._last_sample_round[rows] = self._rounds
        obs = self._observed_duration(win)
        if prev is not None and len(win) > self.PROBE_SAMPLES:
            if retesting == rows and obs < prev * (1 - self.PRICE_CHANGE):
                fresh = [x for x in list(win)[-self.PROBE_SAMPLES:] if x <= obs]
                win.clear()
                win.extend(fresh)
                obs = self._observed_duration(win)
            elif obs > prev * (1 + self.PRICE_CHANGE):
                self._retest_at.setdefault(rows, self._rounds + 3 * self.PROBE_EVERY)
            elif (self._rounds - prev_round >= self.PROBE_EVERY
                  and seconds < prev * (1 - self.PRICE_CHANGE) and obs >= prev * (1 - self.PRICE_CHANGE)):
                self._retest_at[rows] = self._rounds + self.PROBE_EVERY
        if self._prices is None:
            self.live[rows].count += 1
            self.live[rows].value = obs
        else:
            self._probe_due = 0
            self._update_prices()
        self.samples[rows] += 1
        self._emitted.update(1 + len(ranks), self.RATE_ALPHA)
        self._spent.update(self._cost(rows), self.RATE_ALPHA)


class _AttentionTreeFallback:
    def __init__(self):
        self.samples = deque(maxlen = SizedTreeBudget.RATE_ROUNDS)
        self.plain_end: int | None = None
        self.window = 0

    def observe(self, emitted: int, rows: int, tree_price: float, plain: float) -> None:
        if self.plain_end is not None:
            self.plain_end = None
            if emitted > 1 and emitted * plain >= tree_price:
                self.samples.clear()
                self.window = 0
        self.samples.append((emitted, rows))

    def plain_length(self, emitted: int, plain: float, budget: SizedTreeBudget, min_window: int, max_window: int) -> int:
        if self.plain_end is None:
            if len(self.samples) < self.samples.maxlen:
                return 0
            tokens = sum(count for count, _ in self.samples)
            # A tree that accepts nothing cannot beat one plain step, even with an old price.
            if tokens > len(self.samples):
                seconds = sum(budget._cost(width) for _, width in self.samples)
                if not budget._spent.count or tokens * plain >= seconds:
                    return 0
            # Use the same maximum token gap between retries as the other tree policy.
            limit = min(max_window, SizedTreeBudget.YIELD_PROBES[1])
            self.window = min(limit, max(min_window, 2 * self.window))
            self.plain_end = emitted + self.window
        return max(0, self.plain_end - emitted)


_U64 = (1 << 64) - 1


def _position_seed(seed: int, position: int) -> int:
    # splitmix64 of (seed, position): draws for different positions of one reply are independent.
    x = (seed + (position + 1) * 0x9E3779B97F4A7C15) & _U64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64
    return x ^ (x >> 31)


def _position_keys(seed: int, positions: mx.array) -> mx.array:
    u64 = lambda v: mx.array(np.uint64(v & _U64))
    x = u64(seed) + (positions.astype(mx.uint64) + u64(1)) * u64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> u64(30))) * u64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> u64(27))) * u64(0x94D049BB133111EB)
    x = x ^ (x >> u64(31))
    return mx.stack([(x >> u64(32)).astype(mx.uint32), x.astype(mx.uint32)], axis = -1)


@functools.cache
def _ranked_position_keys_kernel():
    return mx.fast.metal_kernel(
        name = "unsloth_ranked_position_keys",
        input_names = ["positions", "seed"],
        output_names = ["keys"],
        source = """
            const uint i = thread_position_in_grid.x;
            if (i >= uint(positions_shape[0])) return;
            ulong x = seed + (ulong(positions[i]) + 1ul) * 0x9E3779B97F4A7C15ul;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ul;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBul;
            x ^= x >> 31;
            keys[i * 2u] = uint(x >> 32);
            keys[i * 2u + 1u] = uint(x);
        """,
    )


def _ranked_position_keys(seed: int, positions: mx.array) -> mx.array:
    if mx.default_device() != mx.gpu:
        return _position_keys(seed, positions)
    keys, = _ranked_position_keys_kernel()(
        inputs = [positions, mx.array(np.uint64(seed & _U64))],
        grid = (positions.size, 1, 1), threadgroup = (32, 1, 1),
        output_shapes = [(positions.size, 2)], output_dtypes = [mx.uint32],
    )
    return keys


class _RowSampler:
    """A draw depends only on logits and (seed, position), so rounds, batching and rejections leave it unchanged."""

    def __init__(self, params: SamplingParams):
        self.temperature = params.temperature
        self.seed = params.seed
        self.top_p = params.top_p
        self.min_p = params.min_p
        self.top_k = params.top_k
        self.stages = []
        if self.temperature == 0:
            return
        if self.seed is None:
            self.seed = int(mx.random.randint(0, 1 << 31).item())
        from mlx_lm import sample_utils

        if 0 < params.top_p < 1:
            self.stages.append(lambda x: sample_utils.apply_top_p(x, params.top_p))
        if params.min_p:
            self.stages.append(lambda x: sample_utils.apply_min_p(x, params.min_p, 1))
        if params.top_k > 0:
            self.stages.append(lambda x: sample_utils.apply_top_k(x, params.top_k))

    def _keys(self, n: int, position: int | mx.array) -> mx.array:
        if isinstance(position, mx.array):
            if position.ndim == 1 and position.size and position.dtype == mx.int32 and mx.metal.is_available():
                return _ranked_position_keys(self.seed, position)
            return _position_keys(self.seed, position)
        return mx.stack([mx.random.key(_position_seed(self.seed, position + i)) for i in range(n)])

    def draw_from_logits(self, logits: mx.array, position: int | mx.array) -> tuple[mx.array, mx.array] | None:
        if self.temperature == 0 or not 0 < self.top_k <= 64:
            return None
        from .inference import _sampled_top_k_logits

        return _sampled_top_k_logits(
            logits, self._keys(logits.shape[0], position), self.top_k, self.temperature,
            self.top_p, self.min_p, norm = mx.logsumexp(logits, axis = -1),
        )

    def __call__(self, logprobs: mx.array, position: int | mx.array) -> mx.array:
        """Tokens for ``logprobs`` rows ``[n, vocab]`` at ``position`` (int start or per-row array)."""
        if self.temperature == 0:
            return mx.argmax(logprobs, axis = -1)
        keys = self._keys(logprobs.shape[0], position)
        if 0 < self.top_k <= 64:
            from .inference import _sampled_top_k_logits

            fast = _sampled_top_k_logits(
                logprobs, keys, self.top_k, self.temperature, self.top_p, self.min_p, norm = None,
            )
            if fast is not None:
                return fast[0]
        for stage in self.stages:
            logprobs = stage(logprobs)
        scale = 1 / self.temperature
        return mx.vmap(lambda row, key: mx.random.categorical(row * scale, key = key))(logprobs, keys)


@dataclass(eq = False)
class EngineRow:
    """Rows speculate only if drafts and processors set history_only = True, or define settle(tokens)."""

    cache: list
    pending: int
    prompt: Sequence[int]
    sampling: SamplingParams = field(default_factory = SamplingParams)
    max_tokens: int | None = None
    emitted: int = 1
    stop_tokens: frozenset = frozenset()
    processors: Sequence[Callable] = ()
    rope_delta: int = 0
    hidden: Any = None
    uid: Any = None
    drafts: bool = True
    # The prefill's position ids on the model (text: 2D, image / video: 3D); a lone row's step puts them back.
    rope_positions: Any = None
    logprobs: bool = True
    # Positions the prefill ran where it kept only the last rows of ``hidden``: media can fill more than their tokens.
    prompt_rows: int = 0


@dataclass(frozen = True)
class StepOutput:
    """One row's tokens from a step, with its reply's running draft counters."""

    uid: Any
    tokens: list[int]
    finished: bool
    draft_n: int
    draft_n_accepted: int
    logprobs: list[float] | None = None


def _packed_kv(cache: list) -> bool:
    return any(_packed_kv(entry.caches) if hasattr(entry, "caches") else isinstance(getattr(entry, "keys", None), (tuple, list)) for entry in cache)


def _history_only(processors) -> bool:
    return all(getattr(processor, "history_only", False) for processor in processors)


class _Row:
    def __init__(self, row: EngineRow, controller: DraftController, scored: bool = False, normalizes: bool | None = None):
        self.uid = row.uid
        self.pending = int(row.pending)
        self.tokens = [int(token) for token in row.prompt] + [self.pending]
        self.emitted = int(row.emitted)
        self.max_tokens = row.max_tokens
        self.stop_tokens = frozenset(row.stop_tokens)
        self.processors = list(row.processors)
        self.history_only = _history_only(self.processors)
        self.settles = [processor.settle for processor in self.processors if hasattr(processor, "settle")]
        self.speculates = row.drafts and all(getattr(processor, "history_only", False) or hasattr(processor, "settle") for processor in self.processors)
        self.history = mx.array(self.tokens) if self.processors else None
        self.settle()
        self.rope_delta = int(row.rope_delta)
        self.rope_positions = row.rope_positions
        self.sample = _RowSampler(row.sampling)
        self.proposer = NgramProposer(row.prompt)
        self.state = RowState(controller.new_reply(), can_draft = False)
        self.finished = self.pending in self.stop_tokens or self.remaining == 0
        self.draft_n = 0
        self.draft_n_accepted = 0
        self.draft = None
        self.attention_tree_fallback: _AttentionTreeFallback | None = None
        self.scores: list[float] | None = [] if scored else None
        # An engine that keeps logprobs draws every row from normalized logits, so a row's opt-out never moves its argmax.
        self.normalizes = scored if normalizes is None else normalizes

    @property
    def remaining(self) -> int | None:
        return None if self.max_tokens is None else max(0, self.max_tokens - self.emitted)

    @property
    def greedy(self) -> bool:
        return self.speculates and not self.processors and self.sample.temperature == 0 and self.scores is None

    def logprobs(self, logits: mx.array, unseen: mx.array | None = None, ahead: int = 0) -> mx.array:
        """Position j is shown the history and then unseen[: ahead + j], the tokens proposed before it."""
        if self.processors:
            unseen = self.history[:0] if unseen is None else unseen
            logits = self._shown(logits, (unseen[:j] for j in range(ahead, ahead + logits.shape[0])))
        return self.normalize(logits)

    def tree_logprobs(self, logits: mx.array, tokens: Sequence[int], parents: Sequence[int]) -> mx.array:
        """Node j is shown the history and then the tokens on its path below the root, its own last."""
        if self.processors:
            paths = [[]]
            for j in range(1, logits.shape[0]):
                paths.append(paths[parents[j]] + [tokens[j]])
            logits = self._shown(logits, (mx.array(path, self.history.dtype) for path in paths))
        return self.normalize(logits)

    def _shown(self, logits: mx.array, unseen) -> mx.array:
        shown = []
        for i, tokens in enumerate(unseen):
            history = mx.concatenate([self.history, tokens.astype(self.history.dtype)]) if tokens.size else self.history
            position = logits[i : i + 1]
            for processor in self.processors:
                position = processor(history, position)
            shown.append(position)
        return mx.concatenate(shown)

    def normalize(self, logits: mx.array) -> mx.array:
        # Greedy draws skip normalizing, whose rounding can break a near-tie, unless the engine keeps logprobs.
        return logits if self.sample.temperature == 0 and not self.normalizes else logits - mx.logsumexp(logits, axis = -1, keepdims = True)

    def draw(self, logprobs: mx.array, position: int | mx.array) -> tuple[mx.array, mx.array | None]:
        """Tokens for ``logprobs`` from ``position`` on, with their logprobs when the row keeps them."""
        tokens = self.sample(logprobs, position)
        return tokens, None if self.scores is None else mx.take_along_axis(logprobs, tokens[:, None], axis = -1)[:, 0]

    def take(self, tokens: Sequence[int], scores: Sequence[float] | None = None) -> list[int]:
        """Emit ``tokens`` (with their ``scores``) up to a stop token or the budget; the last one taken becomes pending."""
        taken = []
        for token in tokens:
            if self.finished:
                break
            taken.append(int(token))
            self.emitted += 1
            self.finished = int(token) in self.stop_tokens or self.remaining == 0
        if taken:
            self.tokens.extend(taken)
            self.pending = taken[-1]
            if self.history is not None:
                self.history = mx.concatenate([self.history, mx.array(taken)])
            if self.scores is not None:
                self.scores.extend(scores[: len(taken)])
            self.settle()
        return taken

    def settle(self) -> None:
        for settle in self.settles:
            settle(self.history)


def _capture(drafter) -> dict:
    return getattr(drafter, "capture", {"return_hidden": True})


def _features(drafter, out) -> mx.array:
    features = getattr(drafter, "features", None)
    return out.hidden_states[-1] if features is None else features(out)


def probe_drafter(target, drafter, length: int) -> list:
    """Drafter cache after ``length`` prompt tokens from row features; nothing is evaluated."""
    from mlx_vlm.models.cache import make_prompt_cache

    from .inference import native_lane_projections

    lm = getattr(target, "language_model", target)
    with native_lane_projections():
        out = lm(mx.zeros((1, length), mx.int32), cache = make_prompt_cache(lm), **_capture(drafter))
        return drafter.probe(_features(drafter, out))


def _language_call(family: str):
    try:
        module = __import__(f"mlx_vlm.models.{family}.language", fromlist = ["LanguageModel"])
    except ImportError:
        return None
    if family == "qwen3_5":
        from .generate import _ensure_quantized_decode_mask

        _ensure_quantized_decode_mask(module)
    return module.LanguageModel.__call__


def _rows_trimmed(transaction):
    """BatchQSAKVCache lacks keys, so mlx-vlm's commit would trim every row to the longest acceptance."""
    qsa = getattr(sys.modules.get("mlx_vlm.models.qwen4_exp.language"), "BatchQSAKVCache", None)
    if qsa is None or hasattr(qsa, "keys"):
        return transaction
    batched = [cache for cache in transaction.caches if isinstance(cache, qsa)]
    if not batched:
        return transaction
    commit = transaction.commit

    def commit_rows(lengths):
        shown = [cache for cache in batched if "keys" not in vars(cache)]
        for cache in shown:
            cache.keys = cache.kv_cache.keys
        try:
            return commit(lengths)
        finally:
            for cache in shown:
                del cache.keys

    transaction.commit = commit_rows
    return transaction


def _join(batch: list | None, new: list, size: int) -> list:
    if not size:
        return list(new)
    if size == 1:
        return [_batched([entry, row]) for entry, row in zip(batch, new)]
    for entry, row in zip(batch, new):
        entry.extend(_batched([row]))
    return batch


def _batched(rows: list):
    from .generate import _quantized_cache_type

    if isinstance(rows[0], _quantized_cache_type()):
        return rows[0].prefix_cache_merge(rows, [row.offset for row in rows])
    return type(rows[0]).merge(rows)


def _split(batch: list, keep: list[int]) -> list | None:
    if not keep:
        return None
    if len(keep) == 1:
        # A single-row batch cache sends some families down per-row paths that replace it.
        from mlx_vlm.models.cache import KVCache

        # Drafter caches of rows that never drafted hold no entries to extract.
        return [KVCache() if getattr(entry, "keys", 0) is None else entry.extract(keep[0]) for entry in batch]
    indices = mx.array(keep)
    for entry in batch:
        entry.filter(indices)
    return batch


def _committed_eval_state(cache, deferred = None):
    entry = None if not deferred else deferred.get(id(cache))
    if entry is not None:
        skip = entry[1]
        return [value for i, value in enumerate(cache.cache) if i != skip]
    from .inference import qsa_history_parts

    state, pending = cache.state, getattr(cache, "_unsloth_pending", None)
    if "_unsloth_index_history" in vars(cache):
        state = qsa_history_parts(cache, list(state))
    if pending is None:
        return state
    deferred = pending[0]
    if isinstance(state, (list, tuple)):
        return [value for value in state if value is not deferred]
    return [] if state is deferred else state


class _TreeCut(Exception):
    """Stops the verify of a tree wider than its lattice pays for."""


def _initial_tree_rows(model, controller, drafter, row):
    from .inference import tree_verify_fits

    if (not isinstance(drafter, ContextDrafter) or (budget := drafter.budget_for(row.sampling.temperature != 0)) is None
            or not row.drafts
            or not _history_only(row.processors)
            or type(controller).plan is not DraftController.plan or "plan" in vars(controller)
            or type(controller).new_reply is not DraftController.new_reply or "new_reply" in vars(controller)
            or controller.fixed_depth or controller.max_depth < drafter.trained_depth
            or controller._reference is not None
            or not vars(getattr(model, "language_model", model)).get("_unsloth_tree_verify")
            or _packed_kv(row.cache)):
        return 0
    remaining = None if row.max_tokens is None else row.max_tokens - row.emitted
    if remaining is not None and remaining < 2:
        return 0
    rows = budget.choose(None if budget.compare_chain else remaining)
    if not tree_verify_fits(getattr(model, "language_model", model), row.cache, rows):
        return 0
    if budget.yields_to_controller(
            RowState(controller._reply_stats(), can_draft=False), drafter.trained_depth, controller.plain_seconds()):
        return 0
    return rows


# Wide verifies bind whole expert banks; mlx counts their full extent and would split each layer's command buffer.
_VERIFY_BUFFER_MB = 256
# Narrow Fast Verify rounds use fewer command buffers to reduce encoding time.
_NARROW_ROUND_ROWS, _NARROW_ROUND_BUFFER = 4, 400
# mlx's own Metal defaults by architecture suffix; mx.config caches whatever default its first read passes.
_MLX_BUFFER_DEFAULTS = {"MLX_MAX_OPS_PER_BUFFER": {"p": 20, "s": 50, "d": 50}, "MLX_MAX_MB_PER_BUFFER": {"s": 50, "d": 50}}


def _mlx_buffer_setting(name):
    from .attention import mlx_setting

    architecture = str(mx.device_info(mx.gpu).get("architecture", ""))
    return mlx_setting(name, _MLX_BUFFER_DEFAULTS[name].get(architecture[-1:], 40))


def _buffer_budget(**floors):
    if not (hasattr(getattr(mx, "config", None), "scoped_update") and mx.metal.is_available()):
        return nullcontext()
    try:
        raised = {name: max(_mlx_buffer_setting(name), floor) for name, floor in floors.items()}
    except (RuntimeError, ValueError):
        return nullcontext()
    return mx.config.scoped_update(**raised)


def _verify_buffer_budget():
    return _buffer_budget(MLX_MAX_MB_PER_BUFFER = _VERIFY_BUFFER_MB)


def _decode_buffer_floor(model):
    # MLX counts bound inputs in units of 2**20 elements, not bytes.
    state = getattr(model, "__dict__", None)
    if state is None:
        return 0
    floor = state.get("_unsloth_decode_buffer_floor")
    if floor is None:
        banks = {}
        for path, module in model.named_modules():
            experts = getattr(module, "num_experts", None)
            if isinstance(experts, int):
                block = path.rpartition(".")[0]
                banks[block] = banks.get(block, 0) + sum(value.size for _, value in tree_flatten(module.parameters())
                                                         if value.ndim > 1 and value.shape[0] == experts)
        floor = state["_unsloth_decode_buffer_floor"] = math.ceil(max(banks.values(), default = 0) / (1 << 20))
    return floor


def _round_buffer_budget(fast_verify, rows):
    if not (fast_verify and rows <= _NARROW_ROUND_ROWS):
        return nullcontext()
    return _buffer_budget(MLX_MAX_OPS_PER_BUFFER = _NARROW_ROUND_BUFFER, MLX_MAX_MB_PER_BUFFER = _NARROW_ROUND_BUFFER)


_BATCH_PASS_ROWS = 32


def _verify_in_one_pass(model, inputs, cache, **kwargs):
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    transaction = start_speculative_cache(cache, inputs.shape[1])
    try:
        return model(inputs, cache = cache, **kwargs), transaction
    except BaseException:
        transaction.abort()
        raise


class SpeculativeEngine:
    """Rows join and leave only between steps, each holding one pending token; caches hold the rest."""

    _taps: list[int] | None = None
    _round_budget: ExitStack | None = None
    _round_started: float | None = None
    _step_started: float | None = None
    _head_due = True
    _step_resumed: float | None = None
    _step_work: int = 0
    _plain_pipelined: bool = False
    _attention_tree_refused: bool = False
    _ragged_batch_rounds: bool = False

    def __init__(self, model, controller: DraftController, drafter = None, logprobs: bool = False):
        from mlx_vlm.speculative.common import generation_stream, verify_forward

        self.lm = getattr(model, "language_model", model)
        self.controller = controller
        self.drafter = drafter
        self.logprobs = logprobs
        self._verify_forward = verify_forward
        self._stream = generation_stream
        # qwen3_5's exact verifier matches one-token decoding bitwise, alone and batched.
        call = type(self.lm).__call__
        self._exact = call is _language_call("qwen3_5")
        from .inference import layer_taps_served

        supports = getattr(self.lm, "_supports_batch_invariant_decode", None)
        # Only DFlash prefill requests the taps; EAGLE-3 keeps the stock forward's capture.
        taps = isinstance(drafter, ContextDrafter) and _capture(drafter).get("capture_layer_ids")
        self._invariant = (call is _language_call("qwen4_exp") and callable(supports) and supports()
                           and callable(getattr(self.lm, "speculative_verify_logits", None))
                           and (getattr(drafter, "features", None) is None or bool(taps) and layer_taps_served(self.lm)))
        self._taps = list(taps) if self._invariant and taps else None
        # Inkling 2's grouped expert verify kernels need speculative_verify=True; past DECODE_BLOCK_SIZE that call switches kernels.
        self._marked_rows = 0
        if call is _language_call("inkling2"):
            from mlx_vlm.models.linear import DECODE_BLOCK_SIZE

            self._marked_rows = DECODE_BLOCK_SIZE
        # Families whose verify forward was measured to commit ragged acceptance correctly.
        self._batch_rounds = self._exact or self._invariant or call is _language_call("gemma4")
        if getattr(drafter, "confidences", False):
            controller.trims = True
            if isinstance(drafter, ContextDrafter) and not controller.fixed_depth:
                controller.draft_block_depth = drafter.trained_depth
                controller.draft_cost.setdefault(drafter.trained_depth, _Ema())
                controller.draft_replay_pairs.setdefault(drafter.trained_depth, 0.0)
            controller.deepened_profile = getattr(drafter, "deepened_work", None)
            controller.calibrated_depth = (controller.max_depth if controller.deepened_profile is None
                                           else max(controller.max_depth, drafter.extended_depth))
        controller.min_rows = getattr(drafter, "min_verify_rows", 0)
        controller.reply_local_doubt = getattr(drafter, "reply_local_doubt", False)
        controller.copy_profile = getattr(drafter, "copy_work", None)
        if (getattr(drafter, "_native_mtp", False) and controller.max_depth and not controller.fixed_depth
                and controller._mtp_costs is None):
            controller._mtp_costs = {}
        self._mrope = hasattr(self.lm, "_rope_deltas")
        self._rows: list[_Row] = []
        self._deferred: dict = {}
        self.cache: list | None = None
        self.draft_cache: list | None = None
        self.round_refusal: str | None = None
        self.retiring: dict = {}
        self._extension_streak = False
        self._prepared_plan = None
        self.token_wall_cost = _Ema()

    @property
    def cache(self) -> list | None:
        self._materialize_deferred()
        return self._cache

    @cache.setter
    def cache(self, value: list | None) -> None:
        self._materialize_deferred()
        self._cache = value

    def _materialize_deferred(self) -> None:
        owed = self.__dict__.pop("_owed_state", None)
        if owed:
            mx.async_eval(owed)
        deferred = self.__dict__.get("_deferred")
        if deferred:
            from .inference import _materialize_all_deferred

            _materialize_all_deferred(deferred)

    @property
    def rows(self) -> list[Any]:
        return [row.uid for row in self._rows]

    def _reset_scan_timing(self) -> None:
        self._step_started = self._step_resumed = None
        self._plain_pipelined = False
        self.token_wall_cost = _Ema()
        for state in self._rows:
            if (scan := getattr(getattr(state, "draft", None), "scan", None)) is not None:
                scan.miss_budget = 0.0

    def _observe_step_commit(self, taken: Sequence[Sequence[int]]) -> None:
        from .inference import first_use_work

        started, resumed, start_work = self._step_started, self._step_resumed, self._step_work
        self._step_started = self._step_resumed = None
        if started is None:
            return
        now, work = time.perf_counter(), first_use_work()
        committed = sum(len(tokens) for tokens in taken)
        usable = (work == start_work and committed > 0 and now > started
                  and (resumed is None or (now - resumed) > (resumed - started)))
        elapsed = now - started if usable else None
        if usable:
            cost = self.__dict__.get("token_wall_cost")
            if cost is None:
                cost = self.token_wall_cost = _Ema()
            cost.update_time(elapsed / committed, self.controller.cost_alpha)
            # An already-prefetched block keeps its prior budget; the EMA updates subsequent drafts.
            self._update_scan_budget()

    def _scan_miss_budget(self, scan = None) -> float | None:
        draft = getattr(self.drafter, "_draft", None)
        head_seconds = getattr(draft, "head_seconds", None)
        if not callable(head_seconds):
            return None
        if scan is not None and callable(getattr(scan, "below_coverage_cap", None)) and not scan.below_coverage_cap():
            return None
        cost = self.__dict__.get("token_wall_cost")
        token_wall_s = None if cost is None else cost.value
        if token_wall_s is None or token_wall_s <= 0:
            return 0.0
        head_s, self._head_due = head_seconds(self._head_due), False
        if head_s is None:
            return None
        lost, prob = 0.0, 1.0
        for k, ema in enumerate(self.controller.draft_acceptance, 1):
            prob *= ema.value
            lost += k * prob
        return None if lost <= 0 else head_s / (lost * token_wall_s)

    def _update_scan_budget(self) -> None:
        scans = [
            scan for state in self._rows
            if not state.finished and (scan := getattr(getattr(state, "draft", None), "scan", None)) is not None
        ]
        eligible = [s for s in scans if not callable(getattr(s, "below_coverage_cap", None)) or s.below_coverage_cap()]
        if not eligible or (budget := self._scan_miss_budget(eligible[0])) is None:
            return
        self.controller.head_budget = budget
        for scan in eligible:
            scan.miss_budget = budget

    def add(self, row: EngineRow, *, initial_tree_rows=0) -> None:
        if any(existing.uid == row.uid for existing in self._rows):
            raise ValueError(f"row {row.uid!r} is already in the engine")
        self._materialize_deferred()
        self._reset_scan_timing()
        state = _Row(row, self.controller, self.logprobs and row.logprobs, self.logprobs)
        if self.drafter is not None:
            if not state.speculates or (getattr(self.drafter, "reads_target_kv", False) and _packed_kv(row.cache)):
                draft_cache = self.drafter.new_cache()
            elif isinstance(self.drafter, ContextDrafter):
                draft, past = self.drafter._draft, self.controller.head_misses
                scan = draft.head_scan(row.prompt, past) if row.hidden is not None and getattr(draft, "head_scan", None) else None
                if scan is not None:
                    if getattr(draft, "_scan_ratio", None) and draft._drop_scan is None and len(past) == past.maxlen:
                        from .inference import _VERIFY_LOCK
                        with _VERIFY_LOCK:
                            if draft._drop_scan is None and draft._head_seconds and self.controller.head_budget:
                                scan.miss_budget = self.controller.head_budget * draft._wide_head_seconds / min(draft._head_seconds)
                                draft._drop_scan = scan._skips(draft._scan_ratio)
                                if draft._drop_scan:
                                    draft.finish_trial(self.drafter, False)
                    scan.miss_budget = self._scan_miss_budget(scan)
                kwargs = {k: v for k, v in (("tree_rows", initial_tree_rows), ("scan", scan), ("rows", row.prompt_rows)) if v}
                if state.sample.temperature > 0:
                    kwargs["sampling"] = (state.sample.seed, 1.0 / state.sample.temperature)
                    kwargs["emitted"] = state.emitted
                with mx.stream(self._stream) if initial_tree_rows else nullcontext():
                    state.draft, draft_cache = self.drafter.start(row.prompt, row.hidden, state.pending, **kwargs)
            else:
                state.draft, draft_cache = self.drafter.start(row.prompt, row.hidden, state.pending)
            self.draft_cache = _join(self.draft_cache, draft_cache, len(self._rows))
        self._cache = _join(self._cache, row.cache, len(self._rows))
        if not self._rows:
            self._head_due = True
        self._rows.append(state)
        self._refresh_batch_rounds()
        self._prepared_plan = self._round_started = None
        self._interrupt_mtp_trial()

    def remove(self, uid) -> None:
        keep = [i for i, row in enumerate(self._rows) if row.uid != uid]
        if len(keep) == len(self._rows):
            raise KeyError(uid)
        self._materialize_deferred()
        retire = self.retiring.pop(uid, None)
        if retire is not None:
            from .generate import _row_cache

            retire(lambda: _row_cache(self._cache, self.rows.index(uid)))
        self._rows = [self._rows[i] for i in keep]
        self._cache = _split(self._cache, keep)
        self._refresh_batch_rounds()
        if self.drafter is not None:
            self.draft_cache = _split(self.draft_cache, keep)
        self._reset_scan_timing()
        self._prepared_plan = self._round_started = None
        self._interrupt_mtp_trial()

    def _interrupt_mtp_trial(self) -> None:
        controller = self.controller
        if controller._mtp_costs is not None:
            controller._mtp_previous = controller._mtp_interval = controller._mtp_charge = None
            controller._mtp_probe_plain = False
            for row in self._rows:
                if (reply := row.state.stats.mtp) is not None:
                    reply.trial, reply.attempts = 0, 0

    def step(self, waiting: Callable[[], bool] | None = None) -> Iterator[StepOutput]:
        """One round or plain window, each row's tokens as they are decoded. Finished rows leave once it is consumed."""
        from .inference import _AttentionTreeUnavailable, first_use_work

        started = time.perf_counter()
        if self._round_started is not None:
            self.controller.observe_interval(started - self._round_started)
            self._round_started = None
        if not self._rows:
            return
        try:
            self._step_started, self._step_resumed, self._step_work = started, None, first_use_work()
            allowed = self._rounds_allowed()
            tree_budget = self._tree_budget()
            compare_chain = getattr(tree_budget, "compare_chain", False)
            direct = allowed and type(self.controller).plan is DraftController.plan and "plan" not in self.controller.__dict__
            skip_copy = direct and not compare_chain
            states = self._states(skip_copy = skip_copy)
            prepared, self._prepared_plan = self._prepared_plan, None
            yields = getattr(tree_budget, "yields", None)
            run_plain = self._plain
            if allowed:
                plan = self._direct_tree_plan(states) if direct else None
                if compare_chain and plan is not None:
                    self._extension_streak = False
                    if plan.kind == "plain":
                        run_plain = functools.partial(run_plain, tree_budget = tree_budget)
                yielded = yields is not None and tree_budget.yields != yields
                if plan is None:
                    if skip_copy:
                        states = self._states()
                    plan = self.controller.plan(states) if prepared is None else self.controller.plan(states, prepared)
                    plan = self._extend(plan, states)
                    if not direct:
                        plan = self._tree_plan(plan, states)
                    elif plan.kind == "plain" and yielded:
                        plan = replace(plan, length = tree_budget.plain_window(plan.length))
            else:
                yielded = False
                room = min((row.remaining for row in self._rows if row.remaining is not None), default = None)
                plan = RoundPlan("plain", self.controller.max_window if room is None else min(room, self.controller.max_window))
            if plan.kind != "round":
                self._extension_streak = False
                self._materialize_deferred()
            with ExitStack() as budget:
                self._round_budget = budget
                try:
                    emitted = self._round(plan, states) if plan.kind == "round" else None
                except _AttentionTreeUnavailable:
                    if not plan.tree:
                        raise
                    self._attention_tree_refused = True
                    self._rows[0].draft.tree_rows = 0
                    plan = (self._extend(self.controller.plan(states), states) if direct and compare_chain
                            else replace(plan, tree = 0))
                    started = self._step_started = time.perf_counter()
                    self._step_work = first_use_work()
                    emitted = self._round(plan, states, retry = True) if plan.kind == "round" else None
                    if emitted is None:
                        self._extension_streak = False
                finally:
                    self._round_budget = None
            plain = 0
            if emitted is None and plan.mtp_probe:
                self.controller._mtp_probe_plain = True
            for taken in [emitted] if emitted is not None else run_plain(max(1, plan.length), states, waiting):
                plain += emitted is None
                self._observe_step_commit(taken)
                if states and (offer := states[0].copy_offer):
                    if emitted is None or plan.rows[0].source != "copy":
                        states[0].stats.observe_offer(offer, taken[0], self.controller.acceptance_alpha)
                    states[0].copy_offer = ()
                if yielded and plain > 1:   # credited as decoded: a consumer may stop at EOS without resuming the window
                    tree_budget.plain_step()
                yielded_at = time.perf_counter() if emitted is None else None
                yielded_work = first_use_work() if emitted is None else 0
                for row, tokens in zip(self._rows, taken):
                    if tokens or emitted is not None:
                        yield StepOutput(row.uid, tokens, row.finished, row.draft_n, row.draft_n_accepted, row.scores and row.scores[len(row.scores) - len(tokens) :])
                if emitted is None:
                    resumed_at = time.perf_counter()
                    self._step_started = yielded_at if self._plain_pipelined else resumed_at
                    self._step_resumed = resumed_at if self._plain_pipelined else None
                    self._step_work = yielded_work if self._plain_pipelined else first_use_work()
        except BaseException:
            self._reset_scan_timing()
            self._materialize_deferred()
            raise
        self._step_started = self._step_resumed = None
        finished = [row for row in self._rows if row.finished]
        for row in finished:
            self.remove(row.uid)
        if emitted is not None and not finished:
            self._round_started = started

    def _refresh_batch_rounds(self) -> None:
        self._ragged_batch_rounds = False
        if (len(self._rows) < 2 or self._batch_rounds
                or not callable(getattr(self.lm, "requires_uniform_batch_acceptance", None))):
            return
        from mlx_vlm.models import cache
        from mlx_vlm.speculative.common import _requires_uniform_batch_acceptance

        from .inference import _fast_verify_decision

        ragged = getattr(cache, "RaggedBatchKVCache", None)
        self._ragged_batch_rounds = (
            ragged is not None and bool(self._cache)
            and all(type(entry) in (ragged, cache.BatchRotatingKVCache) for entry in self._cache)
            and not _fast_verify_decision(self.lm)
            and not _requires_uniform_batch_acceptance(getattr(self.drafter, "model", self.drafter), self.lm, self._cache)
        )

    def _rounds_allowed(self) -> bool:
        return self.round_refusal is None and (len(self._rows) == 1 or self._batch_rounds or self._ragged_batch_rounds)

    def _states(self, snapshot: bool = False, *, skip_copy: bool = False) -> list[RowState]:
        states = []
        solo_mtp = self.controller._mtp_costs is not None and len(self._rows) == 1
        for row in self._rows:
            state = replace(row.state) if snapshot else row.state
            state.remaining = row.remaining
            offer = row.proposer.propose(row.tokens, self.controller.max_copy) if not skip_copy and row.speculates else ()
            state.copy_offer, state.copy_available = offer if solo_mtp else (), len(offer)
            state.can_draft = row.draft is not None and row.draft.ready
            state.mtp_backlog = len(row.draft.tokens) if solo_mtp and isinstance(row.draft, HeadRow) else None
            state.catch_up = getattr(row.draft, "pending_pairs", 0)
            state.folded_replay = state.catch_up <= self.controller.max_depth + 1
            prefix = getattr(row.draft, "prefix", None)
            state.priming = 0 if prefix is None else len(prefix.tokens)
            states.append(state)
        return states

    def _prepare_next_plan(self) -> None:
        self._prepared_plan = None
        if (self.controller.trims and not self.controller.fixed_depth
                and type(self.controller).plan is DraftController.plan
                and self.controller._cycle_ready(self._rows) and not any(row.finished for row in self._rows)):
            self._prepared_plan = self.controller.prepare_plan(self._states(snapshot = True))

    def _extension_candidate(self, plan: RoundPlan, states: list[RowState]) -> tuple[int, int] | None:
        extended = getattr(self.drafter, "extended_depth", 0)
        trained = getattr(self.drafter, "trained_depth", 0)
        if (not self._exact or len(self._rows) != 1 or extended <= trained or self.controller.fixed_depth
                or plan.kind != "round" or (plan.split and not plan.trim) or plan.controller_depth or len(plan.rows) != 1
                or plan.rows[0] != RowPlan("draft", trained) or self.controller._reference is not None
                or self._rows[0].sample.temperature != 0 or self._rows[0].processors):
            return None
        # Stay within the controller's widest verify, which callers bound through ``max_copy``; a copy-less one never deepens.
        depth = min(extended, self.controller.max_width - 1)
        if states[0].remaining is not None:
            depth = min(depth, states[0].remaining - 1)
        return (trained, depth) if depth > trained and self.drafter.extension_serves(self._rows[0].draft, depth) else None

    def _size_round_budget(self, rows: int):
        # Sized once the verify's rows are known: an adaptive round is planned wide and trimmed after drafting.
        budget, self._round_budget = self._round_budget, None
        if budget is not None:
            # Fast Verify's routes run wherever its scope is installed, as `_verify` reads it; a failed probe installs none.
            lane = getattr(self.lm, "_unsloth_lane_verify_scopes", 0) and not self.lm.training
            budget.enter_context(_round_buffer_budget(lane, rows))

    def _extend(self, plan: RoundPlan, states: list[RowState]) -> RoundPlan:
        candidate = self._extension_candidate(plan, states)
        if candidate is None or not self._extension_streak:
            return plan
        trained, depth = candidate
        stats = states[0].stats
        trims = plan.trim and self.controller.deepened_profile is not None
        if (stats.tokens < 4 * trained or stats.expected(plan.rows[0]) < (trained + 1) / 2
                or (trims and not self.controller._cycle_ready(states))
                or not self.controller.deepening_pays(plan, states, retry = self.drafter.fast_verify)):
            return plan
        return replace(plan, rows = (RowPlan("draft", depth),), controller_depth = trained, trim = trims)

    def _tree_budget(self) -> SizedTreeBudget | None:
        if isinstance(self.drafter, ContextDrafter) and len(self._rows) == 1:
            return self.drafter.budget_for(self._rows[0].sample.temperature != 0)
        return getattr(self.drafter, "tree_budget", None)

    def _direct_tree_plan(self, states: list[RowState]) -> RoundPlan | None:
        budget = self._tree_budget()
        if budget is None or len(states) != 1 or not states[0].can_draft:
            for row in self._rows:
                if row.draft is not None:
                    row.draft.tree_rows = 0
            return None
        depth = self.controller._cap(states[0], self.drafter.trained_depth)
        seed = RoundPlan("round", rows = (RowPlan("draft", depth),))
        plan = self._tree_plan(seed, states)
        return plan if plan is not seed else None

    def _tree_plan(self, plan: RoundPlan, states: list[RowState]) -> RoundPlan:
        from .inference import attention_tree_fits, split_tree_widths, tree_verify_fits

        budget = self._tree_budget()
        compare_chain = getattr(budget, "compare_chain", False)
        yields = getattr(budget, "yields_to_controller", None)
        attention_only = getattr(self.drafter, "attention_tree", False)
        ready = budget is not None and self._drafts_trees()
        if ready and attention_only:
            ready = attention_tree_fits(self.lm, self._cache)
            if ready and not self.drafter.fast_verify:
                widths = tuple(budget.prior_work)
                ready = split_tree_widths(self.lm, self._cache, widths) == widths
        elif ready:
            ready = self.lm.__dict__.get("_unsloth_tree_verify")
        if (not ready or plan.kind != "round" or len(plan.rows) != 1
                or plan.rows[0].source != "draft" or (plan.split and not plan.trim) or self.controller._reference is not None
                or not self._rows[0].history_only or _packed_kv(self._cache)
                or (states[0].remaining is not None and states[0].remaining <= 1)
                or (not attention_only and yields is not None
                    and yields(states[0], self.drafter.trained_depth, self.controller.plain_seconds()))):
            for row in self._rows:
                if row.draft is not None:
                    row.draft.tree_rows = 0
            return plan
        remaining = states[0].remaining
        rows = budget.choose(None if compare_chain else remaining)
        row = self._rows[0]
        draft = row.draft
        if not tree_verify_fits(self.lm, self._cache, rows):
            draft.tree_rows = 0
            return plan
        draft.tree_rows = rows
        if compare_chain:
            plain = self._attention_plain_seconds(budget)
            fallback = row.attention_tree_fallback
            length = 0
            if fallback is not None and plain is not None:
                length = fallback.plain_length(row.emitted, plain, budget,
                                               self.controller.min_window, self.controller.max_window)
                if fallback.plain_end is not None and not length:
                    return replace(plan, tree = rows)
            if (copy := self._attention_copy_plan(states[0], budget, plain if length else None)) is not None:
                draft.tree_rows = 0
                return copy
            if length:
                draft.tree_rows = 0
                return RoundPlan("plain", length if remaining is None else min(length, remaining))
        return replace(plan, tree = rows)

    def _drafts_trees(self) -> bool:
        return not (self._attention_tree_refused or self.controller.fixed_depth
                    or self.controller.max_depth < getattr(self.drafter, "trained_depth", 0))

    def _attention_plain_seconds(self, budget: SizedTreeBudget) -> float | None:
        price, warm = self.controller.plain_cost.get(1), budget._plain_prior
        if price is None or price.value is None:
            return warm
        return min(price.value, warm) if price.count < 2 and warm is not None else price.value

    def _attention_copy_plan(self, state: RowState, budget: SizedTreeBudget, plain: float | None = None) -> RoundPlan | None:
        if not state.copy_available or (tree_rate := budget._rate(remaining = state.remaining)) is None:
            return None
        # A plain window's alternative is a plain step: the slower tree rate can still hold a better past.
        if plain is None:
            if (beside := budget._rate(copyable = True, remaining = state.remaining)) is None:
                return None
            # Copies that win stop refreshing the rate beside them; the overall one keeps moving.
            tree_rate = max(tree_rate, beside)
        from mlx_vlm.speculative.common import DECODE_BLOCK_SIZE
        from .attention import _SPLIT_VERIFY_MAX_ROWS

        measured = self.controller.verify_cost.get(1, {})
        longest = self.controller._cap(state, state.copy_available)
        widest = min(longest + 1, _SPLIT_VERIFY_MAX_ROWS)
        narrow = budget._cost(budget.choose(DECODE_BLOCK_SIZE))
        wide_cost = None
        if budget.wide_price and self._one_pass(1, widest):
            wide_cost = narrow * budget.wide_price
        best, best_rate = None, tree_rate * self.controller.hysteresis if plain is None else 1 / plain
        for count in range(1, longest + 1):
            copy = RowPlan("copy", count)
            if budget.one_pass(count + 1):
                prior = budget._cost(budget.widest)
            elif wide_cost is not None and _NARROW_TREE_ROWS < count + 1 <= widest:
                prior = wide_cost
            else:
                prior = narrow * math.ceil((count + 1) / DECODE_BLOCK_SIZE)
            estimate = measured.get(count + 1)
            seconds = prior if estimate is None or estimate.count < 2 else estimate.value
            rate = state.stats.expected(copy) / seconds
            if rate > best_rate:
                best, best_rate = copy, rate
        return None if best is None else RoundPlan("round", rows = (best,))

    def _short_tree_predraft(self, rows: int, verified: int, hidden: mx.array) -> bool:
        remaining = self._rows[0].remaining
        return (1 < rows <= self.drafter.trained_depth
                and (remaining is None or min(self._tree_budget().prior_work) <= remaining - verified)
                and self.drafter._draft.head_shape(1, rows - 1, None, hidden) is not None)

    def _observe_extension(self, plan: RoundPlan, states: list[RowState], accepted: Sequence[int]) -> None:
        # A wider verify only repays its rows while rounds keep accepting at least the trained depth; a shorter one ends the run.
        trained = getattr(self.drafter, "trained_depth", 0)
        eligible = bool(plan.controller_depth) or self._extension_candidate(plan, states) is not None
        self._extension_streak = eligible and int(accepted[0]) >= trained

    def _row_deltas(self) -> mx.array:
        return mx.array([[row.rope_delta] for row in self._rows])

    def _position_kwargs(self) -> dict:
        # An explicit rope_deltas makes qwen3_5 build three-plane positions whose logits differ in the last bits.
        if not self._mrope:
            return {}
        if len(self._rows) == 1:
            self.lm._rope_deltas = self._row_deltas()
            # Another row's prefill may have left its 3D position layout on the model.
            positions = getattr(self._rows[0], "rope_positions", None)
            if positions is not None:
                self.lm._position_ids = positions
            return {}
        return {"rope_deltas": self._row_deltas()}

    def _kwargs(self) -> dict:
        kwargs = self._position_kwargs()
        if any(row.draft is not None for row in self._rows):
            kwargs.update(_capture(self.drafter))
        return kwargs

    def _hidden(self, out) -> mx.array | None:
        if not any(row.draft is not None for row in self._rows):
            return None
        if not out.hidden_states:
            raise RuntimeError(f"{type(self.lm).__name__} returned no hidden states for the drafter")
        return _features(self.drafter, out)

    @contextmanager
    def _tapped(self):
        """Yields a setter that puts the drafter's layer taps of the forward run inside into an output's hidden states."""
        if self._taps is None or not any(row.draft is not None for row in self._rows):
            yield lambda out: out
            return
        from .inference import layer_taps, layer_taps_served

        if not layer_taps_served(self.lm):
            raise RuntimeError(f"{type(self.lm).__name__}'s forward runs outside the verify scopes, which tap its layers")
        with layer_taps(self.lm, self._taps, getattr(self.drafter, "tap_read", "mixer")) as taps:
            def fill(out):
                if any(tap is None for tap in taps):
                    raise RuntimeError(f"{type(self.lm).__name__}'s forward skipped its layer taps")
                out.hidden_states = list(taps)
                return out
            yield fill

    def _step(self, inputs: mx.array, ahead: int = 0) -> tuple[mx.array, mx.array | None, mx.array | None]:
        """``ahead`` counts tokens already sampled for each row but not yet taken."""
        from .inference import forward_tokens
        self._materialize_deferred()
        kwargs = self._kwargs()
        if self._taps is not None and any(row.draft is not None for row in self._rows):
            # The taps are the captures; mlx-vlm >= 0.8.5 leaves its batch-invariant one-row decode when asked for them.
            kwargs.pop("capture_layer_ids", None)
        with self._tapped() as tapped, forward_tokens(inputs.shape[1]):
            out = tapped(self.lm(inputs, cache = self._cache, **kwargs))
        drawn = [row.draw(row.logprobs(out.logits[i : i + 1, -1], inputs[i], ahead), row.emitted + ahead) for i, row in enumerate(self._rows)]
        scores = mx.concatenate([mx.zeros(token.shape) if score is None else score for token, score in drawn]) if self.logprobs else None
        return mx.concatenate([token for token, _ in drawn]), scores, self._hidden(out)

    @contextmanager
    def _verifying(self, inputs: mx.array):
        from .inference import forward_tokens
        from .matmul import fast_lane_verify

        wide = bool(getattr(self.lm, "_unsloth_lane_verify_scopes", 0)) and inputs.size > 8 and not self.lm.training
        scope = fast_lane_verify.set(wide or fast_lane_verify.get())
        try:
            with _verify_buffer_budget(), forward_tokens(inputs.shape[1]):
                yield
        finally:
            fast_lane_verify.reset(scope)

    def _verify(self, inputs: mx.array):
        with self._verifying(inputs):
            return self._verify_block(inputs)

    def _verify_tree(self, inputs, block, size):
        from .inference import tree_verify, verify_attention_tree

        if not getattr(self.drafter, "attention_tree", False):
            with tree_verify(block, size):
                return self._verify(inputs)
        txn = None
        try:
            with self._verifying(inputs):
                out, txn = verify_attention_tree(self.lm, inputs, self._cache, block, size,
                                                 require_split = not self.drafter.fast_verify, **self._kwargs())
            return out.logits, self._hidden(out), txn
        except BaseException:
            if txn is not None:
                txn.abort()
            raise

    def _one_pass(self, batch: int, width: int) -> bool:
        if self._exact:
            return True
        if width <= _NARROW_TREE_ROWS or batch * width > _BATCH_PASS_ROWS:
            return False
        from .inference import attention_tree_fits, split_tree_widths

        if batch == 1:
            budget = self._tree_budget()
            if isinstance(budget, SizedTreeBudget) and budget.one_pass(width):
                return True
            fits = attention_tree_fits(self.lm, self._cache)
        else:
            fits = self._ragged_batch_rounds
        return fits and bool(split_tree_widths(self.lm, self._cache, (width,)))

    def _verify_block(self, inputs: mx.array):
        if self._exact:
            out = self.lm(inputs, cache = self._cache, speculative_verify = True, **{"capture_layer_ids": [], **self._kwargs()})
            return out.logits, self._hidden(out), out.gdn_states
        if self._invariant:
            from .inference import _verify_with_lazy_replay
            if self._mrope:
                # As a decode step's call would, so the verifier positions each row by its own delta.
                if len(self._rows) == 1:
                    self._position_kwargs()
                else:
                    self.lm._rope_deltas = self._row_deltas()
            with self._tapped() as tapped:
                # The verify submits the committed state the last round left owed.
                self.__dict__.pop("_owed_state", None)
                hidden, _, transaction, logits = _verify_with_lazy_replay(self.lm, inputs, self._cache, lambda logits: logits,
                                                                          [row.greedy for row in self._rows])
                try:
                    out = tapped(SimpleNamespace(hidden_states = [hidden]))
                except BaseException:
                    transaction.abort()
                    raise
            return logits, self._hidden(out), _rows_trimmed(transaction)
        self._materialize_deferred()
        from .inference import submitting_cache_writes, verify_block_attention
        with verify_block_attention():
            if self._marked_rows and inputs.shape[1] <= self._marked_rows:
                out = self.lm(inputs, cache = self._cache, speculative_verify = True, **self._kwargs())
                return out.logits, self._hidden(out), out.gdn_states
            forward = _verify_in_one_pass if self._one_pass(*inputs.shape[:2]) else self._verify_forward
            out, transaction = forward(submitting_cache_writes(self.lm), inputs, self._cache, **self._kwargs())
        return out.logits, self._hidden(out), transaction

    def _plain(self, length: int, states: list[RowState], waiting: Callable[[], bool] | None = None,
               *, tree_budget: SizedTreeBudget | None = None) -> Iterator[list[list[int]]]:
        self._materialize_deferred()
        rows = self._rows
        pipelined = all(row.history_only for row in rows)
        settled = all(row.history_only or len(row.settles) == len(row.processors) for row in rows)
        start = time.perf_counter()
        with mx.stream(self._stream):
            tokens, scores, hidden = self._step(mx.array([[row.pending] for row in rows]))
        steps = completed = 0
        started = None
        try:
            while True:
                steps += 1
                last = steps >= length or any(row.finished for row in rows) or (waiting is not None and waiting())
                upcoming = None
                if not last and pipelined:
                    with mx.stream(self._stream):
                        upcoming = self._step(tokens[:, None], ahead = 1)
                    mx.async_eval(*(array for array in upcoming if array is not None))
                scores, emitted = None if scores is None else scores.tolist(), []
                for i, token in enumerate(tokens.tolist()):
                    taken = rows[i].take([token], scores and scores[i : i + 1])
                    emitted.append(taken)
                    if taken and rows[i].draft is not None:
                        self.drafter.push(rows[i].draft, taken, hidden[i, -1:])
                completed = steps
                failure = None
                if not last and not pipelined and settled and not any(row.finished for row in rows):
                    try:
                        if steps == 1:
                            started = time.perf_counter()
                        with mx.stream(self._stream):
                            upcoming = self._step(tokens[:, None])
                        mx.async_eval(*(array for array in upcoming if array is not None))
                    except Exception as error:
                        failure = error
                self._plain_pipelined = upcoming is not None
                yield emitted
                if failure is not None:
                    raise failure
                if last:
                    break
                if steps == 1 and started is None:
                    started = time.perf_counter()
                if upcoming is None:
                    with mx.stream(self._stream):
                        upcoming = self._step(tokens[:, None])
                elif steps > 1:
                    states_now = self._states()
                    if (self.controller.interrupts_plain(states_now) if tree_budget is None else
                            self._attention_copy_plan(states_now[0], tree_budget, self._attention_plain_seconds(tree_budget)) is not None):
                        length = steps + 1
                tokens, scores, hidden = upcoming
        finally:
            self._plain_pipelined = False
            if completed:
                end = time.perf_counter()
                ran = completed - (2 if pipelined and upcoming is None else 1)
                self.controller.record_plain(states, completed, end - start,
                                             (end - started) / ran if ran > 0 and started is not None else None)

    def _greedy_tree_target(self, row, logits):
        from .inference import _fast_verify_held, _normalized_tree_argmax

        if (self._invariant and _fast_verify_held(self.lm)
                and row.greedy and row.normalizes and mx.metal.is_available()):
            return _normalized_tree_argmax(logits)
        return None

    def _ranked_head_request(self, row, drafted):
        from .inference import _RankedHeadRequest, _fast_verify_held, _verify_shortlist_on

        if (not self._invariant or not _fast_verify_held(self.lm) or row.processors
                or row.scores is not None or not mx.metal.is_available()):
            return None
        seeds = drafted.seed_tokens if drafted.seed_tokens is not None else drafted.tokens
        if row.greedy and row.normalizes:
            if _verify_shortlist_on():   # which costs a greedy round less
                return None
            return _RankedHeadRequest(0, 0.0, 1.0, 0.0, None, seeds, [])
        top_p = row.sample.top_p
        if (1e-30 <= row.sample.temperature <= 1e30 and 0 < row.sample.top_k <= 64
                and not 0 < top_p < 1e-30 and not 1 - 1e-6 < top_p < 1):
            keys = _ranked_position_keys(row.sample.seed, row.emitted + drafted.block.depth)
            return _RankedHeadRequest(row.sample.top_k, row.sample.temperature, top_p,
                                      row.sample.min_p, keys, seeds, [])
        return None

    def _tree_round(self, plan: RoundPlan, states: list[RowState]) -> list[list[int]]:
        """A round verifying a best-first tree as one block: the emitted tokens are the target's along the branch it agrees with."""
        from .inference import (
            _defer_gdn_replay, _ranked_head_fallback, _ranked_head_verify, draft_tree_accept, first_use_work,
            tree_commit, tree_index_rows,
        )

        row, draft = self._rows[0], self._rows[0].draft
        deferred = self.__dict__.get("_deferred")
        if deferred is None:
            deferred = self._deferred = {}
        start, work = time.perf_counter(), first_use_work()
        with mx.stream(self._stream):
            tree = drafted = self.drafter.tree(draft, plan.tree)
            budget = self._tree_budget()
            prefixes = self.drafter.sized_trees
            wide = budget is not None and (prefixes or plan.tree == budget.widest)
            sizes, sized = wide and (prefixes or budget.narrows()), []
            # The drafted tokens the reply has room for.
            room = plan.tree if states[0].remaining is None else states[0].remaining - 1

            def size():
                budget.reply_round(states[0].stats)
                # The verify asks with its first layers submitted, which run while this waits for the lattice.
                mx.eval(tree.score, tree.block.depth)
                nodes = sorted(zip(tree.score.tolist(), tree.block.depth.tolist()), key = lambda node: -node[0])[1:]
                sized.append(budget.size([(math.exp(score) if compare_chain or depth <= room else 0.0, depth) for score, depth in nodes]))
                if sized[-1] < plan.tree and not prefixes:
                    raise _TreeCut
                return sized[-1]
            mx.async_eval(tree.tokens)
        with mx.stream(self._stream):
            ranked_req = self._ranked_head_request(row, drafted)

        def verify():
            nonlocal transaction, plan, tree
            with mx.stream(self._stream), _defer_gdn_replay(deferred), _ranked_head_verify(ranked_req):
                logits, hidden, transaction = self._verify_tree(tree.tokens[None], tree.block, size if sizes and not sized else None)
            if sizes and prefixes:
                if not sized:   # a verify that asked for no size took every row
                    size()
                tree = tree.first(logits.shape[1])
                plan = replace(plan, tree = logits.shape[1])
            return logits, hidden

        transaction = None
        attention_only = getattr(self.drafter, "attention_tree", False)
        compare_chain = budget is not None and budget.compare_chain
        copy = row.proposer.propose(row.tokens, states[0].copy_available) if compare_chain and states[0].copy_available else ()
        if not attention_only:
            try:
                logits, hidden = verify()
            except _TreeCut:
                # Preorder's first rows are no tree: a cut redrafts at the lattice's narrower width.
                plan = replace(plan, tree = sized[-1])
                with mx.stream(self._stream):
                    tree = drafted = self.drafter.tree(draft, plan.tree)
                    ranked_req = self._ranked_head_request(row, drafted)
                logits, hidden = verify()
        try:
            if attention_only:
                logits, hidden = verify()
            with mx.stream(self._stream):
                ranked_hit = ranked_req.out[0] if ranked_req is not None and ranked_req.out else None
                path_unc = None
                if ranked_hit is not None:
                    target, unc, flat_x, base_head, used_keys = ranked_hit
                    scores = None
                else:
                    tree_logits = logits.squeeze(0)
                    target = self._greedy_tree_target(row, tree_logits)
                    if target is None:
                        # Siblings share a position, so a seed keeps the text that one-token steps draw.
                        positions = row.emitted if row.sample.temperature == 0 else row.emitted + tree.block.depth
                        fast = None if row.processors else row.sample.draw_from_logits(tree_logits, positions)
                        if fast is not None:
                            target, scores = fast[0], None if row.scores is None else fast[1]
                        else:
                            if row.processors:
                                # Off the drafted arrays, which the verify already waits on: a slice would be a new op behind it.
                                mx.eval(drafted.tokens, drafted.parent)
                                n = tree.tokens.size
                                logprobs = row.tree_logprobs(tree_logits, drafted.tokens.tolist()[:n], drafted.parent.tolist()[:n])
                            else:
                                logprobs = row.logprobs(tree_logits)
                            target, scores = row.draw(logprobs, positions)
                    else:
                        scores = None
                path, walked = draft_tree_accept(tree, target)
                if ranked_hit is not None:
                    path_unc = mx.any(mx.where(mx.arange(target.size, dtype = mx.int32) <= walked[0],
                                               mx.take(unc, path, axis = 0) != 0, False))
            mx.async_eval(target, path, walked, *([] if scores is None else [scores]),
                          *([] if path_unc is None else [path_unc]))
            with mx.stream(self._stream):
                tree_hidden = hidden.squeeze(0)
                extras = {}
                if compare_chain:
                    extras["short"] = self._short_tree_predraft(draft.tree_rows, tree.tokens.size, hidden)
                if row.sample.temperature != 0:
                    extras["emitted"] = mx.array(row.emitted, mx.int32) + walked[0] + 1
                # A branch as long as the reply's rest may end it.
                if not compare_chain or row.remaining is None or row.remaining > 1 + max(drafted.block.depth.tolist()[: tree.tokens.size]):
                    self.drafter.predraft(draft, mx.take(tree_hidden, path, axis = 0), walked[0], target[walked[1]], **extras)
            if not self._exact and (index_rows := tree_index_rows(self._cache)):
                mx.async_eval(index_rows)
            # Full rank, already submitted by the lattice: a prefix slice would queue behind predraft.
            mx.eval(target, path, walked, drafted.rank, tree.tokens, *([] if scores is None else [scores]),
                    *([] if path_unc is None else [path_unc]))
            if path_unc is not None and path_unc.item():
                draft.prefetched = draft.prefetched_confidence = draft.prefetched_tree = None
                self.drafter.discard(draft)
                with mx.stream(self._stream):
                    target = _ranked_head_fallback(base_head, flat_x, ranked_req, used_keys)
                    path, walked = draft_tree_accept(tree, target)
                mx.eval(target, path, walked)
            # Read off the evaluated arrays: indexing one first would be a new op the host then waits on the GPU for.
            tokens, (count, _) = tree.tokens.tolist(), walked.tolist()
            if tokens[0] != row.pending:
                raise RuntimeError("a draft tree must start from its row's pending token")
            rows = path.tolist()[: count + 1]
            kept = rows[: room + 1]   # the budget and calibration outlive the reply, so they hear every row
            target = target.tolist()
            row.draft_n += plan.tree - 1
            row.draft_n_accepted += len(kept) - 1
            if scores is not None:
                scores = scores.tolist()
                scores = [scores[r] for r in kept]
            taken = row.take([tokens[r] for r in kept[1:]] + [target[kept[-1]]], scores)
            if taken:
                with mx.stream(self._stream):
                    push_hidden = (None if getattr(draft, "predrafted", None) is not None
                                   and type(self.drafter).push is ContextDrafter.push
                                   else mx.take(tree_hidden, mx.array(rows[: len(taken)], mx.int32), axis = 0))
                    self.drafter.push(draft, taken, push_hidden)
            with mx.stream(self._stream), _defer_gdn_replay(deferred):
                # The last token is a plain step.
                self.drafter.prefetch([None if row.finished or compare_chain and row.remaining == 1 else draft])
                tree_commit(transaction, self._cache, kept[: len(taken)])
        except BaseException:
            if transaction is not None:
                transaction.abort()
            self._materialize_deferred()
            if getattr(draft, "predrafted", None) is not None:
                draft.prefetched_tree = None
                self.drafter.discard(draft)
            raise
        if row.finished:
            self._materialize_deferred()
        if self._invariant and not self._exact and not row.finished:
            # The next verify submits each cache's state with its own layer, so its first layer isn't held behind them; anything else submits them first in `_materialize_deferred`.
            self._owed_state = [_committed_eval_state(entry, deferred) for entry in self._cache]
            if self.draft_cache:
                mx.async_eval([_committed_eval_state(entry, deferred) for entry in self.draft_cache])
        elif row.finished or not self._exact or self.draft_cache:
            mx.async_eval([_committed_eval_state(entry, deferred) for entry in [*self._cache, *(self.draft_cache or [])]])
        seconds, first_use = time.perf_counter() - start, first_use_work() != work
        if budget is not None:
            ranks = drafted.rank.tolist()
            if wide:
                budget.observe(tree.tokens.size, {ranks[r] for r in rows[1:]}, seconds, first_use)
            if compare_chain and (plain := self._attention_plain_seconds(budget)) is not None:
                fallback = row.attention_tree_fallback
                if fallback is None:
                    fallback = row.attention_tree_fallback = _AttentionTreeFallback()
                fallback.observe(len(taken), tree.tokens.size, budget._cost(tree.tokens.size), plain)
        if wide and (calibration := getattr(budget, "calibration", None)) is not None:
            # Off the drafted arrays, whose first rows the verified ones are: a slice would be a new op to wait on.
            verified = (values.tolist()[: tree.tokens.size] for values in (drafted.block.depth, drafted.parent, drafted.logq))
            calibration.observe(*verified, rows)
        if copy and wide:
            budget.observe_copyable(tree.tokens.size, len(rows))
            states[0].stats.observe_offer(copy, taken, self.controller.acceptance_alpha)
        self.controller.record_round(
            replace(plan, tree = plan.tree if attention_only else 0,
                    trim = False, split = False, rows = (RowPlan("draft", min(plan.tree - 1, room)),),
                    controller_depth = self.drafter.trained_depth),
            states, [count], seconds = seconds, first_use = first_use)
        if type(self.controller).plan is not DraftController.plan or "plan" in self.controller.__dict__:
            self._prepare_next_plan()
        return [taken]

    def _round(self, plan: RoundPlan, states: list[RowState], *, retry: bool = False) -> list[list[int]] | None:
        from .inference import _checked_draft_chain_accept, _defer_gdn_replay, _fast_verify_held, commit_verified, first_use_work

        if self._round_budget is not None and self._invariant and len(self._rows) == 1 and _fast_verify_held(self.lm):
            self._round_budget.enter_context(_buffer_budget(MLX_MAX_OPS_PER_BUFFER = 512, MLX_MAX_MB_PER_BUFFER = 4096))
        if plan.tree:
            return self._tree_round(plan, states)
        deferred = self.__dict__.get("_deferred")
        if deferred is None:
            deferred = self._deferred = {}
        rows, width = self._rows, plan.width
        proposals = [
            row.proposer.propose(row.tokens, spec.length) if spec.source == "copy" else []
            for row, spec in zip(rows, plan.rows)
        ]
        lengths = [spec.length if spec.source == "draft" else len(proposal) for spec, proposal in zip(plan.rows, proposals)]
        inputs = mx.array(
            [[row.pending, *proposal] + [row.pending] * (width - 1 - len(proposal)) for row, proposal in zip(rows, proposals)]
        )
        start, work = time.perf_counter(), first_use_work()
        depth = max((spec.length for spec in plan.rows if spec.source == "draft"), default = 0)
        draft_rows = [row.draft if spec.source == "draft" else None for row, spec in zip(rows, plan.rows)]
        cold = plan.trim and any(row is not None and (getattr(row, "prefetched", None) is None or getattr(row, "flushed", False))
                                 for row in draft_rows)
        drafts, draft_seconds, catch_up_seconds, confidences, device_chain = None, 0.0, 0.0, None, False
        if depth:
            with mx.stream(self._stream):
                # A round's few pairs replay as drafting; a plain window's backlog is replayed and timed apart.
                if max(getattr(row, "pending_pairs", len(getattr(row, "tokens", ()))) for row in draft_rows) > self.controller.max_depth + 1:
                    self.drafter.catch_up(self.draft_cache, draft_rows)
                    mx.synchronize(self._stream)
                    catch_up_seconds = time.perf_counter() - start
                self.drafter.catch_up(self.draft_cache, draft_rows)
                draft_depth = self.controller.draft_depth(depth)
                args = self.draft_cache, draft_rows, draft_depth, self._cache
                drafts = (self.drafter.draft(*args, retry = True) if retry else self.drafter.draft(*args)).astype(inputs.dtype)
                confidence = (getattr(self.drafter, "confidence", None) or [None] * len(rows)) if plan.trim else []
                if plan.split:
                    mx.eval(drafts, *[array for array in confidence if array is not None])
                    draft_seconds = time.perf_counter() - start - catch_up_seconds
                else:
                    # The head drafts on the GPU while the host builds the verify graph.
                    mx.async_eval(drafts)
                if plan.trim:
                    confidences = [None if array is None else array.tolist()[0] for array in confidence]
                    plan = self.controller.trim(plan, states, confidences)
                    width = plan.width
                    lengths = [spec.length if spec.source == "draft" else len(proposal) for spec, proposal in zip(plan.rows, proposals)]
                    inputs = inputs[:, :width]
                # Decided after the trim, which can leave the row no drafts to accept.
                device_chain = (
                    len(rows) == 1 and 0 < lengths[0] == width - 1 <= draft_depth and self._invariant
                    and type(self.drafter) is ContextDrafter and self.drafter.confidences and self.drafter.predraft_rows
                    and not rows[0].processors and rows[0].sample.temperature == 0
                )
                if device_chain:
                    inputs = mx.concatenate([inputs[:, :1], drafts[:, :lengths[0]]], axis = 1)
                else:
                    columns = mx.arange(width - 1)[None]
                    drafting = mx.array([[spec.length if spec.source == "draft" else 0] for spec in plan.rows])
                    padded = mx.pad(drafts[:, : width - 1], [(0, 0), (0, max(width - 1 - draft_depth, 0))])
                    inputs = mx.concatenate([inputs[:, :1], mx.where(columns < drafting, padded, inputs[:, 1:])], axis = 1)
        self._size_round_budget(inputs.shape[0] * inputs.shape[1])
        entries = list(self._cache)
        with mx.stream(self._stream), _defer_gdn_replay(deferred):
            logits, hidden, transaction = self._verify(inputs)
        if any(now is not before for now, before in zip(self._cache, entries)):
            self._cache[:] = entries
            transaction.abort()
            self._materialize_deferred()
            if depth:
                self.drafter.settle(self.draft_cache, draft_rows, depth - 1, [0] * len(rows))
            self.round_refusal = f"{type(self.lm).__name__} replaced its cache objects during a verify forward"
            return None
        early = retained = None
        device_chain = device_chain and hidden is not None
        try:
            with mx.stream(self._stream):
                drawn = []
                for i, (row, length) in enumerate(zip(rows, lengths)):
                    drawn.append(row.draw(row.logprobs(logits[i, : length + 1], inputs[i, 1:]), row.emitted))
            prepare = getattr(self.drafter, "prepare_replay", None)
            if prepare is not None and depth and len(rows) == 1 and draft_rows[0] is not None and hidden is not None:
                with mx.stream(self._stream):
                    count = mx.cumprod((inputs[0, 1 : lengths[0] + 1] == drawn[0][0][:lengths[0]]).astype(mx.int32)).sum()
                mx.async_eval([array for pair in drawn for array in pair if array is not None] + [count])
                with mx.stream(self._stream):
                    early = prepare(draft_rows[0], hidden[0, : lengths[0] + 1], drawn[0][0], count)
            ahead = []
            if device_chain:
                target, score = drawn[0]
                draft = draft_rows[0]
                with mx.stream(self._stream):
                    predraft = (functools.partial(self.drafter._predraft_retained, draft, hidden[0])
                                if rows[0].remaining is None or rows[0].remaining > lengths[0] + 1 else None)
                    result = _checked_draft_chain_accept(drafts, target, lengths[0], score, predraft)
                device_chain = result is not None
                if not device_chain and predraft is not None:
                    draft.prefetched = draft.prefetched_confidence = draft.prefetched_tree = None
                    self.drafter.discard(draft)
            if device_chain:
                retained, _ = result
            elif depth and getattr(self.drafter, "predraft_rows", 0):
                with mx.stream(self._stream):
                    for i, ((target, _), draft, length) in enumerate(zip(drawn, draft_rows, lengths)):
                        if draft is not None and (rows[i].remaining is None or rows[i].remaining > length + 1):
                            agreed = (inputs[i, 1 : length + 1] == target[:length].astype(inputs.dtype)).astype(mx.int32)
                            ahead.append((i, mx.cumprod(agreed).sum()))
                # Ahead of the blocks drafted from them, so the GPU goes from the verify to the next drafts.
                mx.async_eval([array for pair in drawn for array in pair if array is not None] + [count for _, count in ahead])
                with mx.stream(self._stream):
                    ahead = [(i, count) for i, count in ahead if self.drafter.predraft(draft_rows[i], hidden[i], count, drawn[i][0][count])]
            if not device_chain or early is not None:
                mx.eval([array for pair in drawn for array in pair if array is not None]
                        + ([] if device_chain or drafts is None else [drafts])
                        + [count for _, count in ahead] + ([] if early is None else [early.count]))
            targets = [target.tolist() for target, _ in drawn]
            scores = [None if score is None else score.tolist() for _, score in drawn]
            if depth and not device_chain:
                drafted = drafts.tolist()
                proposals = [
                    drafted[i][:length] if spec.source == "draft" else proposal
                    for i, (spec, length, proposal) in enumerate(zip(plan.rows, lengths, proposals))
                ]
            if device_chain:
                accepted = [retained.item() - 1]
            else:
                accepted = []
                for proposal, target in zip(proposals, targets):
                    count = 0
                    while count < len(proposal) and proposal[count] == target[count]:
                        count += 1
                    accepted.append(count)
            for i, count in ahead:
                if count.item() != accepted[i]:
                    self.drafter.discard(draft_rows[i])
            kept = [0] * len(rows)
            if depth:
                accepted_drafts = [min(count, depth - 1) if spec.source == "draft" else 0 for spec, count in zip(plan.rows, accepted)]
                kept = self.drafter.settle(self.draft_cache, draft_rows, depth - 1, accepted_drafts)
            emitted = []
            for i, (row, length, target, count) in enumerate(zip(rows, lengths, targets, accepted)):
                row.draft_n += length
                row.draft_n_accepted += count
                taken = row.take(target[:count + 1], scores[i])
                if row.draft is not None and len(taken) > kept[i]:
                    # A head that kept its accepted draft entries already holds those pairs; record the rest.
                    with mx.stream(self._stream):
                        self.drafter.push(row.draft, taken[kept[i] :], hidden[i, kept[i] : len(taken)])
                emitted.append(taken)
            if early is not None and not rows[0].finished:
                early(accepted[0])
            if hasattr(self.drafter, "prefetch"):
                if len(rows) == 1 and plan.rows[0].source == "copy":
                    row = rows[0]
                    fallback = row.attention_tree_fallback
                    if (not row.finished and row.remaining != 1 and row.draft is not None and row.history_only
                            and isinstance(budget := self._tree_budget(), SizedTreeBudget) and budget.compare_chain
                            and self._drafts_trees()
                            and (fallback is None or fallback.plain_end is None or row.emitted >= fallback.plain_end)
                            and not row.proposer.propose(row.tokens, self.controller.max_copy)):
                        row.draft.tree_rows = budget.widest
                        draft_rows[0] = row.draft
                with mx.stream(self._stream):
                    self.drafter.prefetch([None if row.finished else draft for row, draft in zip(rows, draft_rows)])
            # On the verify's stream: on another, the next verify would wait on a fence for the commit's writes.
            prefix = list(map(len, emitted)) if len(rows) == 1 or self._ragged_batch_rounds else [count + 1 for count in accepted]
            if device_chain and prefix[0] != accepted[0] + 1:
                retained = None
            with mx.stream(self._stream), _defer_gdn_replay(deferred, retained):
                fast_commit = getattr(transaction, "_unsloth_commit_single", None) if device_chain else None
                if fast_commit is None or not fast_commit(prefix[0]):
                    try:
                        transaction.validate(prefix)
                    except RuntimeError:
                        if len(rows) > 1:
                            raise
                        # State the transaction has no record of (Inkling's short convolutions): undo, forward the accepted prefix again.
                        transaction.abort()
                        self._materialize_deferred()
                        self.lm(inputs[:, : prefix[0]], cache = self._cache, **self._position_kwargs())
                    else:
                        commit_verified(transaction, prefix)
                if len(set(prefix)) > 1:
                    # A ragged commit grows BatchKVCache.left_padding in place, but qwen3_5 memoizes decode pads by that array's identity.
                    for entry in self._cache:
                        padding = getattr(entry, "left_padding", None)
                        if isinstance(padding, mx.array) and not hasattr(entry, "metadata_revision"):
                            entry.left_padding = padding + 0
        except BaseException:
            if early is not None:
                early(None)
            transaction.abort()
            self._materialize_deferred()
            raise
        if any(row.finished for row in rows):
            self._materialize_deferred()
        # A pending replay fold is evaluated by its next verifier.
        committed = [_committed_eval_state(entry, deferred) for entry in [*self._cache, *(self.draft_cache or [])]]
        mx.async_eval(committed)
        seconds, first_use = time.perf_counter() - start, first_use_work() != work
        budget = self._tree_budget()
        self.controller.record_round(
            plan, states, accepted, seconds = seconds, draft_seconds = draft_seconds,
            catch_up_seconds = catch_up_seconds, first_use = first_use, confidences = confidences,
        )
        self._observe_extension(plan, states, accepted)
        if not (len(rows) == 1 and plan.rows[0].source == "copy" and getattr(budget, "compare_chain", False)):
            self._prepare_next_plan()
        self._time_cycle(plan, states, committed, start, first_use, cold)
        return emitted

    def _time_cycle(self, plan: RoundPlan, states: list[RowState], committed: list, start: float, first_use: bool,
                    cold: bool = False) -> None:
        """Wait out the round's committed state and prefetched block; after the bookkeeping, which their drafting hides."""
        # A stop token found at acceptance leaves a block drafted ahead that nothing reads; wait on live rows' blocks only.
        live = [row for row in self._rows if not row.finished]
        if not (self.controller.trims and plan.trim) or not live:
            return
        mx.eval(committed,
                *[row.draft.prefetched for row in live if getattr(row.draft, "prefetched", None) is not None],
                *[row.draft.prefetched_confidence for row in live
                  if getattr(row.draft, "prefetched_confidence", None) is not None])
        self.controller.observe_cycle(plan, states, time.perf_counter() - start, first_use, cold)


@functools.cache
def _history_starts_at_prompt(generate_step) -> bool:
    try:
        return "tokens = input_ids.flatten()" in inspect.getsource(generate_step)
    except (OSError, TypeError):
        return False


def _shown_from(processor: Callable, start: int) -> Callable:
    def shown(tokens, logits):
        return processor(tokens[start:], logits)

    shown.history_only = getattr(processor, "history_only", False)
    if hasattr(processor, "settle"):
        shown.settle = lambda tokens: processor.settle(tokens[start:])
    return shown


_PROMPT_CONTEXT_BYTES = 256 * 1024**2
_UNSLID_CONTEXT_ROWS = 4096  # kept per prompt for a context drafter whose attention does not slide


class _PromptContexts:
    """Recent prompts' drafter features over the window: a prompt-cache hit prefills only the uncached suffix."""

    _TOKEN_ID_BYTES = 8

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._entries = []  # (scope, prompt, first position, features), oldest first

    def complete(self, scope, prompt: Sequence[int], hidden: mx.array, window: int) -> mx.array:
        resumed, needed = len(prompt) - int(hidden.shape[1]), max(len(prompt) - window, 0)
        if resumed < 0 or not window:
            return hidden
        if needed < resumed:
            prefix, best = tuple(prompt[:resumed]), None
            for key, tokens, first, features in reversed(self._entries):
                begin = max(needed, first)
                if key == scope and begin < resumed <= len(tokens) and tokens[:resumed] == prefix and (best is None or begin < best[0]):
                    best = begin, first, features
            if best is not None:
                begin, first, features = best
                hidden = mx.concatenate([features[None, begin - first : resumed - first].astype(hidden.dtype), hidden], axis = 1)
        kept = min(window, int(hidden.shape[1]))
        if kept * hidden.shape[-1] * hidden.itemsize + self._TOKEN_ID_BYTES * len(prompt) <= self.max_bytes:
            # A copy, evaluated now: a view or a pending graph would keep the whole prefill's features alive.
            tail = mx.contiguous(hidden[0, -kept:])
            mx.async_eval(tail)
            prompt = tuple(prompt)
            self._entries = [entry for entry in self._entries if entry[:2] != (scope, prompt)]
            self._entries.append((scope, prompt, len(prompt) - kept, tail))
            self.trim()
        return hidden

    def trim(self) -> None:
        while self._entries and sum(entry[3].nbytes + self._TOKEN_ID_BYTES * len(entry[1]) for entry in self._entries) > self.max_bytes:
            self._entries.pop(0)


class SpeculativeDraft:
    """Call prepare before each generation; set context_scope per request if equal ids can hold different media."""

    def __init__(self, controller: DraftController, drafter = None, context_bytes: int = _PROMPT_CONTEXT_BYTES):
        self.controller = controller
        self.drafter = drafter
        self._request = None
        self._admitted = None
        self.draft_n = self.draft_n_accepted = 0
        self.context_scope = None
        self._contexts = _PromptContexts(context_bytes)

    @property
    def context_bytes(self) -> int:
        return self._contexts.max_bytes

    @context_bytes.setter
    def context_bytes(self, value: int) -> None:
        self._contexts.max_bytes = value
        self._contexts.trim()

    @property
    def context_window(self) -> int:
        """How many of the prompt's last positions the drafter reads features of; 0 when a hit's own suffix serves it."""
        window = (self.drafter.context_rows or _UNSLID_CONTEXT_ROWS) if isinstance(self.drafter, ContextDrafter) else self.prompt_tail
        return window if window > 1 else 0

    @property
    def draft_kind(self) -> str:
        return getattr(self.drafter, "kind", "mtp")

    @property
    def config(self):
        # mlx-vlm reads the capture layers of dflash/eagle3 drafters from here.
        return getattr(self.drafter, "config", None)

    @property
    def prompt_tail(self) -> int:
        """How many of the prompt's last hidden states an MTP drafter starts from; other kinds take the whole prompt."""
        return getattr(self.drafter, "prompt_tail", 1) if self.drafter is not None and self.draft_kind == "mtp" else 0

    def prepare(self, prompt: Sequence[int], sampling: SamplingParams, processors: Sequence[Callable] = ()) -> None:
        self._request = (list(prompt), sampling, list(processors))
        self.draft_n = self.draft_n_accepted = 0

    def admit(self, model, row: EngineRow, input_ids: mx.array, pixel_values = None, mask = None, **kwargs) -> tuple[EngineRow, float]:
        """Prefills the row's prompt alone for SpeculativeEngine.add; needs install_speculative_seam."""
        import importlib

        from .inference import layer_tap_requests

        ar = importlib.import_module("mlx_vlm.generate.ar")
        self._request = row
        generate_step = _overlapped_prefill(ar.generate_step) or ar.generate_step
        with layer_tap_requests():
            for _ in generate_step(input_ids, model, pixel_values, mask, draft_model = self, draft_kind = self.draft_kind, **kwargs):
                pass
        admitted, self._admitted = self._admitted, None
        # Cached-prefix rows pass primed positions as kwargs, which the model never stores.
        positions = kwargs.get("position_ids", None)
        if admitted is not None and admitted[0].rope_positions is None and positions is not None:
            admitted = (replace(admitted[0], rope_positions = positions), admitted[1])
        return admitted

    def rounds(self, model, prompt_cache, input_ids, first_token, logprobs, last_outputs, *, max_tokens, **_):
        if self._request is None:
            raise RuntimeError("SpeculativeDraft.prepare() must be called before each generation")
        request, self._request = self._request, None
        if getattr(last_outputs, "cross_attention_states", None) is not None or getattr(last_outputs, "encoder_outputs", None) is not None:
            raise BatchRowRefused(f"{type(model).__name__} carries encoder state from forward to forward, which speculative decoding does not.")
        if isinstance(request, EngineRow):
            logits = last_outputs.logits[:, -1]
            for processor in request.processors:
                logits = processor(mx.array(request.prompt), logits)
            logits = logits - mx.logsumexp(logits, axis = -1, keepdims = True)
            first = int(_RowSampler(request.sampling)(logits, 0).item())
            self._admitted = (self._started(model, replace(request, cache = prompt_cache, pending = first), last_outputs), logits[0, first].item())
            return
        prompt, sampling, processors = request
        first = int(first_token.item())
        row = EngineRow(prompt_cache, first, prompt, sampling, max_tokens, processors=processors)
        tree_rows = _initial_tree_rows(model, self.controller, self.drafter, row)
        if not tree_rows:
            yield first, logprobs
        # Before 0.7.11 mlx-vlm's first step showed the processors the last prefilled chunk alone.
        start = max(0, len(prompt) - int(input_ids.size))
        if _history_starts_at_prompt(importlib.import_module("mlx_vlm.generate.ar").generate_step):
            start = 0
        processors = [_shown_from(processor, start) for processor in processors]
        engine = SpeculativeEngine(model, self.controller, self.drafter)
        row = self._started(model, replace(row, processors=processors), last_outputs)
        engine.add(row, initial_tree_rows=tree_rows)
        if tree_rows:
            yield first, logprobs
        try:
            while engine.rows:
                for step in engine.step():
                    self.draft_n, self.draft_n_accepted = step.draft_n, step.draft_n_accepted
                    yield from ((token, None) for token in step.tokens)
        finally:
            engine._materialize_deferred()

    def _started(self, model, row: EngineRow, last_outputs) -> EngineRow:
        """``row`` with the prefill's rope delta and the drafter's features of the prompt."""
        lm = getattr(model, "language_model", model)
        deltas = getattr(lm, "_rope_deltas", None)
        hidden = _features(self.drafter, last_outputs) if self.drafter is not None and last_outputs.hidden_states else None
        rows = getattr(last_outputs, "prompt_rows", 0)
        if hidden is not None and rows <= len(row.prompt):
            hidden = self._contexts.complete(self.context_scope, row.prompt, hidden, self.context_window)
        if hidden is not None and self.prompt_tail:
            hidden = hidden[:, -self.prompt_tail :]
        return replace(
            row, rope_delta = 0 if deltas is None else int(mx.array(deltas).reshape(-1)[0].item()), hidden = hidden,
            rope_positions = getattr(lm, "_position_ids", None), prompt_rows = rows,
        )


def install_speculative_seam() -> None:
    """Route ``SpeculativeDraft`` drafters of ``generate_step`` to the engine; others keep mlx-vlm's rounds."""
    import importlib

    if (reason := speculative_unavailable_reason()) is not None:
        raise RuntimeError(reason)
    # The attribute mlx_vlm.generate is not always the package, so go through the module registry.
    ar = importlib.import_module("mlx_vlm.generate.ar")
    if getattr(ar.run_speculative_rounds, "unsloth_upstream", None) is None:
        ar.run_speculative_rounds = _engine_rounds(ar.run_speculative_rounds)
    if getattr(ar.SpeculativePrefill, "unsloth_upstream", None) is None:
        ar.SpeculativePrefill = _prompt_tail_prefill(ar.SpeculativePrefill)
    if getattr(ar._chunked_prefill_enabled, "unsloth_upstream", None) is None:
        ar._chunked_prefill_enabled = _copies_chunk_alike(ar._chunked_prefill_enabled)


def _copies_chunk_alike(upstream: Callable) -> Callable:
    # Copies read no hidden states, so they chunk like an undrafted prefill (mlx-vlm prefills drafted prompts whole).
    def _chunked_prefill_enabled(model, *, draft_model = None, draft_kind = None, **kwargs):
        if isinstance(draft_model, SpeculativeDraft) and draft_model.drafter is None:
            draft_model = draft_kind = None
        return upstream(model, draft_model = draft_model, draft_kind = draft_kind, **kwargs)

    _chunked_prefill_enabled.unsloth_upstream = upstream
    return _chunked_prefill_enabled


def _engine_rounds(upstream: Callable) -> Callable:
    def run_speculative_rounds(model, draft_model, *args, **kwargs):
        if isinstance(draft_model, SpeculativeDraft):
            return draft_model.rounds(model, *args, **kwargs)
        return upstream(model, draft_model, *args, **kwargs)

    run_speculative_rounds.unsloth_upstream = upstream
    return run_speculative_rounds


def _last_rows(chunks, rows):
    kept = []
    for chunk in reversed(chunks):
        if rows <= 0:
            break
        kept.insert(0, [x[:, -rows:] for x in chunk])
        rows -= chunk[0].shape[1]
    return kept


def _prompt_tail_prefill(upstream: type) -> type:
    # Chunked prefill keeps hidden states only for dflash/eagle3; MTP keeps a prompt tail.
    crops = hasattr(upstream, "_retain")   # mlx-vlm >= 0.8.6 crops to `context_limit`

    class SpeculativePrefill(upstream):
        unsloth_upstream = upstream

        def __init__(self, draft_kind, drafter):
            super().__init__(draft_kind, drafter)
            self.tail = drafter.prompt_tail if isinstance(drafter, SpeculativeDraft) else 0
            if self.tail:
                self.kwargs = {"return_hidden": True}
            context = getattr(drafter, "drafter", None) if isinstance(drafter, SpeculativeDraft) else None
            self.window = self.rows = 0
            if (isinstance(context, ContextDrafter) and context.context_rows and drafter._request is not None
                    and context.context_rows >= context.max_lag):
                # Keeping a whole window preserves the initial prefetch trigger.
                self.window = context.context_rows
            if isinstance(context, ContextDrafter) and context.target_language() is not None:
                from .inference import request_layer_taps

                request_layer_taps(context.target_language(), context.capture["capture_layer_ids"], self, context.tap_read)

        def _recorded(self, output):
            from .inference import recorded_layer_taps

            if (taps := recorded_layer_taps(self, getattr(output, "hidden_states", None))) is not None:
                output.hidden_states = taps

        def append(self, output):
            if not self.tail:
                self._recorded(output)
                if self.window:
                    if self.rows is None or not output.hidden_states:
                        self.chunks, self.rows = [], None   # a gap in the context: the row does not draft
                        return
                    self.context_limit = self.window
                    self.rows += output.hidden_states[0].shape[1]
                super().append(output)
                if self.window and not crops:
                    self.chunks = _last_rows(self.chunks, self.window)
                return
            self.chunks = [mx.concatenate([*self.chunks, output.hidden_states[-1]], axis = 1)[:, -self.tail :]]
            mx.async_eval(self.chunks)

        def finish(self, output):
            from .inference import release_layer_taps

            self._recorded(output)
            release_layer_taps(self)
            if self.window and (self.rows is None or not output.hidden_states):
                self.chunks, self.context_limit, output.hidden_states = [], None, []
            elif self.window:
                final = output.hidden_states[0].shape[1]
                output.prompt_rows = self.rows + final
                if not crops:
                    self.chunks = _last_rows(self.chunks, self.window - final)
            if not self.tail or not self.chunks:
                return super().finish(output)
            output.hidden_states = [*output.hidden_states[:-1], mx.concatenate([*self.chunks, output.hidden_states[-1]], axis = 1)]
            self.chunks = []
            return output

    return SpeculativePrefill


def speculative_unavailable_reason() -> str | None:
    """Why the installed mlx-vlm cannot run the engine, or None."""
    import importlib

    try:
        importlib.import_module("mlx_vlm.generate.ar")
        from mlx_vlm.speculative.cache_state import SpeculativeCacheTransaction  # noqa: F401
        from mlx_vlm.speculative.common import generation_stream, verify_forward  # noqa: F401
    except ImportError as exc:
        return f"mlx-vlm lacks the speculative decoding primitives ({exc})"
    return None




class DraftRow:
    """A reply's unconsumed (token, target hidden) pairs from head cache slot ``position``, and the head's last output."""

    def __init__(self, position: int):
        self.position = position
        self.tokens: list[int] = []
        self.hidden: list[mx.array] = []
        self.last: mx.array | None = None

    @property
    def ready(self) -> bool:
        return self.last is not None or bool(self.tokens)


class _MTPRow(DraftRow):
    def __init__(self, position: int, prefix: DraftRow | None):
        super().__init__(position)
        self.prefix = prefix

    @property
    def ready(self) -> bool:
        return self.prefix is not None or super().ready

    @property
    def pending_pairs(self) -> int:
        return len(self.tokens) + (len(self.prefix.tokens) if self.prefix is not None else 0)


_SHORTLIST_BITS, _SHORTLIST_KEEP, _SHORTLIST_GROUP, _SHORTLIST_CHUNK, _SHORTLIST_COLUMNS = 2, 128, 64, 1 << 14, 2048


class _ShortlistHead:
    """A 2-bit copy of the output table's leading columns shortlists draft tokens; a miss costs only acceptance."""

    def __init__(self, table: nn.Module, columns: int, nbytes: int):
        self.table, self.columns, self.nbytes, self._source, self._scan = table, columns, nbytes, None, None

    @classmethod
    def of(cls, lm: nn.Module) -> "_ShortlistHead | None":
        """The shortlist head of a language model's output table; None leaves a table it does not cover to the full head."""
        tied = getattr(getattr(lm, "args", None), "tie_word_embeddings", False)
        table = getattr(getattr(lm, "model", None), "embed_tokens", None) if tied else getattr(lm, "lm_head", None)
        from . import repack
        from .inference import _sparse_head_shape

        if isinstance(table, (repack.RepackedRecordLinear, repack.RepackedLinear)):
            shape = _sparse_head_shape(table)
            return None if shape is None else cls(table, min(shape[1], _SHORTLIST_COLUMNS), 0)
        weight, bits = getattr(table, "weight", None), getattr(table, "bits", None)
        if not isinstance(weight, mx.array) or weight.ndim != 2 or "bias" in table:
            return None
        if bits is not None and not (bits > _SHORTLIST_BITS and getattr(table, "mode", "affine") == "affine"):
            return None
        # Width and size are the same for a quantized table and for the unquantized stand-in a load is sized from.
        sides = weight if bits is None else table.scales
        width = sides.shape[1] * (1 if bits is None else table.group_size)
        if width % _SHORTLIST_GROUP or sides.shape[0] <= _SHORTLIST_KEEP:
            return None
        # A full-width copy pays only below half the table's code bits (a 4-bit head gains nothing); sizing's stand-in keeps it.
        if width <= _SHORTLIST_COLUMNS and bits is not None and bits <= 2 * _SHORTLIST_BITS:
            return None
        columns = min(width, _SHORTLIST_COLUMNS)
        rows = sides.dtype if bits is None else mx.result_type(sides.dtype, table.biases.dtype)
        return cls(table, columns, sides.shape[0] * (columns // _SHORTLIST_GROUP) * (_SHORTLIST_GROUP * _SHORTLIST_BITS // 8 + 2 * rows.size))

    def _rows(self, rows) -> mx.array:
        table = self.table
        if getattr(table, "bits", None) is None:
            return table.weight[rows]
        return mx.dequantize(table.weight[rows], table.scales[rows], table.biases[rows], table.group_size, table.bits, mode = table.mode)

    def prepare(self) -> None:
        """Build the copy, in row chunks so the table is never held dequantized whole; again if the table's weight was replaced."""
        from .repack import RepackedProjection

        if isinstance(self.table, RepackedProjection) or self._source is self.table.weight:
            return
        parts = []
        for start in range(0, self.table.weight.shape[0], _SHORTLIST_CHUNK):
            parts.append(mx.quantize(self._rows(slice(start, start + _SHORTLIST_CHUNK))[:, :self.columns], _SHORTLIST_GROUP, _SHORTLIST_BITS))
            mx.eval(parts[-1])
        self._scan = tuple(mx.concatenate(column) for column in zip(*parts))
        mx.eval(self._scan)
        self._source = self.table.weight
        from .inference import _FIRST_USE_WORK
        _FIRST_USE_WORK[0] += 1

    def _candidates(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        from .inference import _sparse_head_candidates, _sparse_head_shape
        from .repack import RepackedProjection

        if isinstance(self.table, RepackedProjection):
            shape = _sparse_head_shape(self.table)
            picked = None if shape is None else _sparse_head_candidates(self.table, hidden.astype(shape[2]), shape)
            if picked is not None:
                ids, scores = picked
                output = (*hidden.shape[:-1], ids.shape[-1])
                return ids.reshape(output), scores.reshape(output)
            scores = self.table(hidden)
            ids = mx.argpartition(-scores, _SHORTLIST_KEEP, axis=-1)[..., :_SHORTLIST_KEEP]
            return ids, mx.take_along_axis(scores, ids, axis=-1)
        if self._scan is None:
            self.prepare()
        coarse = mx.quantized_matmul(hidden[..., :self.columns], *self._scan, True, _SHORTLIST_GROUP, _SHORTLIST_BITS)
        best = mx.argpartition(-coarse, _SHORTLIST_KEEP, axis = -1)[..., :_SHORTLIST_KEEP]
        rows = self._rows(best.reshape(-1)).reshape(*best.shape, -1)
        return best, (rows @ hidden[..., None].astype(rows.dtype)).squeeze(-1)

    def __call__(self, hidden: mx.array) -> mx.array:
        best, exact = self._candidates(hidden)
        return mx.take_along_axis(best, mx.argmax(exact, axis = -1, keepdims = True), axis = -1).squeeze(-1)

    def vocabulary_argmax(self, hidden: mx.array) -> mx.array:
        """``argmax(self.logits(hidden))`` without the vocabulary-wide row: lowest id among ties, 0 for an all ``-inf`` row."""
        best, exact = self._candidates(hidden)
        ids = best.astype(mx.uint32)
        top = mx.max(exact, axis = -1, keepdims = True)
        lowest = mx.min(mx.where((exact == top) | mx.isnan(exact), ids, mx.array(0xFFFFFFFF, mx.uint32)), axis = -1)
        return mx.where((top == -mx.inf).squeeze(-1), mx.zeros_like(lowest), lowest)

    def logits(self, hidden: mx.array) -> mx.array:
        """The table's logits at the candidates and -inf elsewhere, for a head that takes the argmax of its vocabulary head."""
        best, exact = self._candidates(hidden)
        from . import repack

        record = repack.read_record(self.table)
        with repack.read_repacked(self.table) as tile:
            vocabulary = (record.shape[0] if record is not None else
                          tile.logical_shape[0] if tile is not None else self.table.weight.shape[0])
        dense = mx.full((*best.shape[:-1], vocabulary), -mx.inf, exact.dtype)
        return mx.put_along_axis(dense, best, exact, axis = -1)


class MTPDrafter:
    """Cache slot j holds (token j + 1, target hidden j); pairs replay just before a row drafts."""

    # A longer prompt tail lifts acceptance but grows priming time and prefill hidden states.
    prompt_tail = 4096

    def __init__(self, model: nn.Module, target: nn.Module, max_lag: int = 128):
        from mlx_vlm.speculative.drafters.qwen3_5_mtp import Qwen3_5MTPDraftModel

        if type(model) is not Qwen3_5MTPDraftModel:
            raise ValueError(f"{type(model).__name__} is not a Qwen-style MTP head")
        self.model = model.bind(target)
        lm = getattr(target, "language_model", target)
        self._draft_hidden = getattr(lm, "speculative_draft_hidden", None)
        self._shortlist = _ShortlistHead.of(lm)
        # A longer stretch replays only its tail, leaving a gap the head attends across.
        self.max_lag = max_lag

    def new_cache(self) -> list:
        return self.model.make_cache()

    def start(self, prompt: Sequence[int], hidden: mx.array | None, pending: int) -> tuple[DraftRow, list]:
        """Defer the prompt's last ``[1, N, H]`` hidden states until the row first drafts."""
        count = 0 if hidden is None else min(int(hidden.shape[1]), len(prompt))
        prefix = None
        if count:
            prefix = DraftRow(len(prompt) - count)
            prefix.tokens = [*prompt[len(prompt) - count + 1 :], pending]
            prefix.hidden = [hidden[0, int(hidden.shape[1]) - count :]]
        return _MTPRow(len(prompt), prefix), self.new_cache()

    def push(self, row: DraftRow, tokens: Sequence[int], hidden: mx.array) -> None:
        """Record pairs: ``tokens[k]`` follows the position whose target hidden is ``hidden[k]``."""
        row.tokens.extend(int(token) for token in tokens)
        row.hidden.append(hidden)
        row.last = None
        excess = len(row.tokens) - self.max_lag
        if excess > 0:
            row.hidden = [mx.concatenate(row.hidden)[excess:]]
            row.tokens = row.tokens[excess:]
            row.position += excess

    def _forward(self, cache: list, tokens: mx.array, hidden: mx.array, positions: mx.array) -> mx.array:
        model = self.model
        if self._draft_hidden is not None:
            hidden = self._draft_hidden(hidden)
        embed = model._input_embed(tokens) * model._input_embed_scale
        return model._forward_hidden(embed, hidden, cache, positions)

    def catch_up(self, cache: list, rows: Sequence[DraftRow | None]) -> int:
        """Replay the recorded pairs of ``rows`` (None leaves a row as is); returns how many."""
        primed = 0
        while any(getattr(row, "prefix", None) is not None for row in rows):
            chunks = []
            for row in rows:
                prefix = getattr(row, "prefix", None)
                if prefix is None:
                    chunks.append(None)
                    continue
                count = min(len(prefix.tokens), self.max_lag)
                chunk = DraftRow(prefix.position)
                hidden = mx.concatenate(prefix.hidden)
                chunk.tokens, chunk.hidden = prefix.tokens[:count], [hidden[:count]]
                prefix.tokens, prefix.hidden = prefix.tokens[count:], [hidden[count:]]
                prefix.position += count
                chunks.append(chunk)
            primed += self._catch_up(cache, chunks)
            for row, chunk in zip(rows, chunks):
                if chunk is not None and not row.prefix.tokens:
                    row.last, row.prefix = chunk.last, None
        return primed + self._catch_up(cache, rows)

    def _catch_up(self, cache: list, rows: Sequence[DraftRow | None]) -> int:
        lengths = [len(row.tokens) if row is not None else 0 for row in rows]
        width = max(lengths)
        if not width:
            return 0
        like = next(row.hidden[0] for row in rows if row is not None and row.tokens)
        pads = [width - length for length in lengths]
        tokens = mx.array([(row.tokens if row is not None else []) + [0] * pad for row, pad in zip(rows, pads)])
        hidden = mx.stack([
            mx.pad(mx.concatenate(row.hidden), [(0, pad), (0, 0)]) if length else mx.zeros((width, like.shape[-1]), like.dtype)
            for row, length, pad in zip(rows, lengths, pads)
        ])
        starts = mx.array([row.position if row is not None else 0 for row in rows])
        if any(pads):
            for entry in cache:
                entry.prepare(right_padding = pads)
        out = self._forward(cache, tokens, hidden, starts[:, None] + mx.arange(width))
        if any(pads):
            for entry in cache:
                entry.finalize()
        last = mx.take_along_axis(out, mx.array([max(length - 1, 0) for length in lengths])[:, None, None], axis = 1)
        for i, (row, length) in enumerate(zip(rows, lengths)):
            if length:
                row.last = last[i : i + 1]
                row.position += length
                row.tokens, row.hidden = [], []
        mx.async_eval(last, *(entry.state for entry in cache))
        return sum(lengths)

    def probe(self, hidden: mx.array) -> list:
        cache, length = self.new_cache(), hidden.shape[1]
        self._forward(cache, mx.zeros((1, length), mx.int32), hidden, mx.arange(length)[None])
        return cache

    def draft(self, cache: list, rows: Sequence[DraftRow | None], depth: int, target: list) -> mx.array:
        """Appends depth - 1 entries to every row's cache, which settle trims; rows not caught up get placeholders."""
        if self._shortlist is not None:
            self._shortlist.prepare()
        like = next(row.last for row in rows if row is not None and row.last is not None)
        hidden = mx.concatenate([row.last if row is not None and row.last is not None else mx.zeros_like(like) for row in rows])
        starts = mx.array([row.position if row is not None else 0 for row in rows])[:, None]
        greedy = self.model._greedy_token if self._shortlist is None else self._shortlist
        token = greedy(hidden)
        drafts = [token]
        for step in range(depth - 1):
            hidden = self._forward(cache, token, hidden, starts + step)
            token = greedy(hidden)
            drafts.append(token)
        return mx.concatenate(drafts, axis = 1)

    def settle(self, cache: list, rows: Sequence[DraftRow | None], appended: int, keep: Sequence[int]) -> list[int]:
        """Drops every drafting entry; accepted drafts are re-recorded by the verify forward."""
        if appended:
            for entry in cache:
                entry.trim(appended)
        for row in rows:
            if row is not None:
                row.last = None
        return [0] * len(rows)


class AssistantRow:
    """A reply's pending token and the target hidden that produced it."""

    def __init__(self):
        self.token = 0
        self.hidden: mx.array | None = None

    @property
    def ready(self) -> bool:
        return self.hidden is not None


class AssistantDrafter:
    """Greedy Gemma 4 assistant: no cache, reads target's last full/sliding KV at draft time."""

    reads_target_kv = True

    def __init__(self, model: nn.Module, target: nn.Module):
        from mlx_vlm.speculative.drafters.gemma4_assistant import Gemma4AssistantDraftModel

        if type(model) is not Gemma4AssistantDraftModel:
            raise ValueError(f"{type(model).__name__} is not a Gemma 4 assistant")
        self.model = model.bind(target)
        self.lm = getattr(target, "language_model", target)
        layers = self.lm.model.layers[: self.lm.model.first_kv_shared_layer_idx]
        # Shared-KV layers of each type reuse the last cached layer of that type.
        self.sources = {layer.layer_type: i for i, layer in enumerate(layers)}

    def new_cache(self) -> list:
        return []

    def start(self, prompt: Sequence[int], hidden: mx.array | None, pending: int) -> tuple[AssistantRow, list]:
        row = AssistantRow()
        if hidden is not None:
            self.push(row, [pending], hidden[0, -1:])
        return row, []

    def push(self, row: AssistantRow, tokens: Sequence[int], hidden: mx.array) -> None:
        row.token = int(tokens[-1])
        row.hidden = self.lm.speculative_draft_hidden(hidden[None, -1:])

    def catch_up(self, cache: list, rows: Sequence[AssistantRow | None]) -> int:
        return 0

    def probe(self, hidden: mx.array) -> list:
        return []

    def _shared_kv(self, target: list) -> tuple[dict, mx.array]:
        from mlx_vlm.models.cache import dynamic_roll

        # Each row's keys moved to the front; the assistant's masks drop keys past its valid length.
        shared = {}
        for layer_type, index in self.sources.items():
            entry = target[index]
            keys, values = entry.keys, entry.values
            if not hasattr(entry, "left_padding"):
                keys, values = entry.state[:2]
                if hasattr(entry, "_temporal_order"):
                    keys, values = entry._temporal_order(keys), entry._temporal_order(values)
                shared[layer_type] = (keys, values)
                continue
            if getattr(entry, "rotated", False):
                keys, values = mx.roll(keys, -entry._idx, axis = 2), mx.roll(values, -entry._idx, axis = 2)
            else:
                keys, values = keys[..., : entry._idx, :], values[..., : entry._idx, :]
            padding = mx.maximum(entry.left_padding, 0)[:, None]
            shared[layer_type] = (dynamic_roll(keys, -padding, axis = 2), dynamic_roll(values, -padding, axis = 2))
        lengths = mx.array(target[self.sources["full_attention"]].offset).reshape(-1)
        return shared, lengths

    def draft(self, cache: list, rows: Sequence[AssistantRow | None], depth: int, target: list) -> mx.array:
        """``[B, depth]`` greedy drafts from each row's pending token; rows without a hidden get placeholders."""
        shared, lengths = self._shared_kv(target)
        self.model.set_shared_kv(shared, int(lengths.max().item()), position = lengths - 1, kv_valid_len = lengths)
        like = next(row.hidden for row in rows if row is not None and row.ready)
        hidden = mx.concatenate([row.hidden if row is not None and row.ready else mx.zeros_like(like) for row in rows])
        tokens = mx.array([row.token if row is not None else 0 for row in rows])
        greedy = lambda logits: mx.argmax(logits, axis = -1)
        return self.model.draft_block(tokens, hidden, None, depth + 1, greedy, greedy = True)

    def settle(self, cache: list, rows: Sequence[AssistantRow | None], appended: int, keep: Sequence[int]) -> list[int]:
        return [0] * len(rows)


class HeadRow:
    """A reply's own copy of an MTP head (weights shared) and the pairs it has not consumed."""

    def __init__(self, head: nn.Module):
        self.head = head
        self.cache_only = False
        self.tokens: list[int] = []
        self.hidden: list[mx.array] = []
        self.drafted: mx.array | None = None
        self.saved: list = []

    @property
    def ready(self) -> bool:
        return getattr(self.head, "_seed_token", None) is not None or bool(self.tokens)


_SHORTLIST_HEAD_CONTRACT = {
    "mlx_vlm.speculative.drafters.mtp_base": {
        "AutoregressiveMTPDraftModel._set_seed_from_hidden": "910fcc24485f4661",
        "AutoregressiveMTPDraftModel.draft_block": "3e8498155f0e7edd",
    },
}


def _greedy_shortlist(head: nn.Module) -> _ShortlistHead | None:
    fn = getattr(head, "_lm_head_fn", None)
    owner = getattr(fn, "__self__", None)
    return owner if isinstance(owner, _ShortlistHead) and getattr(fn, "__func__", None) is _ShortlistHead.logits else None


@functools.cache
def _shortlist_head_class(cls: type) -> type:
    pinned = (cls._set_seed_from_hidden, cls.draft_block)

    class _DirectGreedyShortlistHead(cls):
        def _set_seed_from_hidden(self, hidden: mx.array, sampler, greedy: bool) -> None:
            if greedy and (cls._set_seed_from_hidden, cls.draft_block) == pinned and (shortlist := _greedy_shortlist(self)) is not None:
                self._seed_token = shortlist.vocabulary_argmax(hidden)
                self._seed_hidden = hidden
                return
            super()._set_seed_from_hidden(hidden, sampler, greedy)

        def draft_block(self, last_bonus, hidden: mx.array, cache, block_size: int, sampler,
                        token_dtype: mx.Dtype = mx.int32, greedy: bool = False) -> mx.array:
            if not greedy or (cls._set_seed_from_hidden, cls.draft_block) != pinned or (shortlist := _greedy_shortlist(self)) is None:
                return super().draft_block(last_bonus, hidden, cache, block_size, sampler, token_dtype = token_dtype, greedy = greedy)
            if self._input_embed is None:
                raise RuntimeError("bind(target_model) must be called before draft_block() so the drafter can use the target embeddings and LM head.")
            tok = mx.array([[last_bonus]], dtype = token_dtype) if isinstance(last_bonus, int) else last_bonus[:, None].astype(token_dtype)
            h_prev, tokens, self._round_appended = hidden, [], 0
            if self._seed_token is not None and self._seed_hidden is not None:
                tok, h_prev = self._seed_token.astype(token_dtype), self._seed_hidden
                tokens.append(tok)
                self._seed_token = self._seed_hidden = None
            while len(tokens) < block_size - 1:
                logits_hidden, h_prev = self._forward_tokens(tok, h_prev, token_dtype)
                self._round_appended += 1
                tok = shortlist.vocabulary_argmax(logits_hidden)
                tokens.append(tok)
            self._draft_round += 1
            return mx.concatenate(tokens, axis = 1)
    return _DirectGreedyShortlistHead


def _enable_direct_shortlist(head: nn.Module) -> None:
    from .inference import _resolved_bindings

    # mlx-vlm < 0.8 has no mtp_base, and an unimported module resolves as intact.
    base = getattr(sys.modules.get("mlx_vlm.speculative.drafters.mtp_base"), "AutoregressiveMTPDraftModel", None)
    if base is None or _resolved_bindings(_SHORTLIST_HEAD_CONTRACT) is None:
        return
    cls = type(head)
    if isinstance(head, base) and cls._set_seed_from_hidden is base._set_seed_from_hidden and cls.draft_block is base.draft_block:
        head.__class__ = _shortlist_head_class(cls)


class HeadDrafter:
    """Heads keep draft state on the module, so each reply drafts with its own shallow copy."""

    # Greedy heads may take their tokens from the target table's shortlist (`_ShortlistHead`) instead of a full pass.
    shortlist_head = False
    cache_only_priming = False

    def __init__(self, model: nn.Module, target: nn.Module, max_lag: int = 128, prompt_tail: int | None = None):
        self.model = model
        self.target = target
        self.max_lag, self.prompt_tail = max_lag, prompt_tail or max_lag
        self._shortlist = _ShortlistHead.of(getattr(target, "language_model", target)) if self.shortlist_head else None

    def new_cache(self) -> list:
        return []

    def _reset(self, head: nn.Module) -> None:
        head.reset(self.target)
        if self._shortlist is not None:
            self._shortlist.prepare()
            head._lm_head_fn = self._shortlist.logits
            _enable_direct_shortlist(head)

    def start(self, prompt: Sequence[int], hidden: mx.array | None, pending: int) -> tuple[HeadRow, list]:
        head = copy.copy(self.model)
        self._reset(head)
        row = HeadRow(head)
        if hidden is not None:
            count = min(int(hidden.shape[1]), len(prompt))
            if hasattr(head, "_next_position"):
                head._next_position = len(prompt) - count
            tokens, hidden = [*prompt[len(prompt) - count + 1 :], pending], hidden[0, int(hidden.shape[1]) - count :]
            # A tail longer than max_lag primes in max_lag pieces, as MTPDrafter does; EAGLE-3's whole prompt stays one replay.
            piece = self.max_lag if self.prompt_tail > self.max_lag else max(count, 1)
            for begin in range(0, count, piece):
                row.cache_only = self.cache_only_priming and begin + piece < count
                self.push(row, tokens[begin : begin + piece], hidden[begin : begin + piece])
                self.catch_up([], [row])
        return row, []

    def push(self, row: HeadRow, tokens: Sequence[int], hidden: mx.array) -> None:
        row.tokens.extend(int(token) for token in tokens)
        row.hidden.append(hidden)
        if len(row.tokens) >= self.max_lag:
            self.catch_up([], [row])

    def catch_up(self, cache: list, rows: Sequence[HeadRow | None]) -> int:
        replayed = 0
        for row in rows:
            if row is None or not row.tokens:
                continue
            tokens, hidden = row.tokens, mx.concatenate(row.hidden)[None]
            self.hidden_shape, self.hidden_dtype = hidden.shape[2:], hidden.dtype
            row.head.accept_verified_tokens(hidden, mx.array([tokens[:-1]], mx.int32), len(tokens) - 1, tokens[-1:], None, greedy = True)
            # Left lazy, the head's state would keep every replayed hidden alive.
            head = row.head
            if row.cache_only:
                # The next prompt piece supplies its own target hidden states and overwrites the seed.
                mx.async_eval([entry.state for entry in head._cache])
            else:
                mx.async_eval(head.draft_eval_state() if hasattr(head, "draft_eval_state") else [head._seed_token, head._seed_hidden, *(entry.state for entry in head._cache)])
            replayed += len(tokens)
            row.tokens, row.hidden = [], []
        return replayed

    def probe(self, hidden: mx.array) -> list:
        head, length = copy.copy(self.model), hidden.shape[1]
        head.reset(self.target)
        head.accept_verified_tokens(hidden, mx.zeros((1, length - 1), mx.int32), length - 1, [0], None, greedy = True)
        return list(head._cache)

    def draft(self, cache: list, rows: Sequence[HeadRow | None], depth: int, target: list) -> mx.array:
        return mx.concatenate([self._draft(row, depth) if row is not None else mx.zeros((1, depth), mx.int32) for row in rows])

    def _draft(self, row: HeadRow, depth: int) -> mx.array:
        from mlx_vlm.models.cache import RotatingKVCache

        # Trimming a rotating cache cannot bring back the slots a rejected draft overwrote.
        rotating = [entry for entry in getattr(row.head, "_cache", []) if isinstance(entry, RotatingKVCache)]
        row.saved = [(entry, [None if a is None else mx.array(a) for a in (entry.keys, entry.values)], entry.meta_state) for entry in rotating]
        row.drafted = row.head.draft_block(0, None, None, depth + 1, None, greedy = True)
        return row.drafted

    def settle(self, cache: list, rows: Sequence[HeadRow | None], appended: int, keep: Sequence[int]) -> list[int]:
        for row in rows:
            if row is not None:
                # Some heads read the verify block's shape even when nothing is accepted.
                hidden = mx.zeros((1, row.drafted.shape[1] + 1, *self.hidden_shape), self.hidden_dtype)
                row.head.accept_verified_tokens(hidden, row.drafted, 0, [], None, greedy = True)
                for entry, (keys, values), meta in row.saved:
                    entry.keys, entry.values, entry.meta_state = keys, values, meta
                row.saved = []
        return [0] * len(rows)


_HEAD_REPLAY_SHARED = {
    "mlx_vlm.models.qwen4_exp.language": {"QSAKVCache.clear_index_blocks": "9beee61ae16211c8"},
    "mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp": {
        "Qwen4ExpMTPDraftModel._forward_hidden": "cef4894d36046e68", "Qwen4ExpMTPDraftModel.fuse_inputs": "37eced1c4e52a595"},
    "mlx_vlm.models.cache": {"KVCache.trim": "8c4d89141d5ceded"}}
# mlx-vlm 0.8.0 moved the rejected-draft trim into `_prepare_verified_cache`.
_HEAD_REPLAY_CONTRACTS = tuple({**_HEAD_REPLAY_SHARED, "mlx_vlm.speculative.drafters.mtp_base": base} for base in (
    {"AutoregressiveMTPDraftModel.accept_verified_tokens": "c030ed38f8f3254c"},
    {"AutoregressiveMTPDraftModel.accept_verified_tokens": "dc3fa29bf70930e9",
     "AutoregressiveMTPDraftModel._prepare_verified_cache": "f23c30aaf64dade4"}))


def _head_replay_matches(row, replay):
    if (replay is None or replay[0] != tuple(row.tokens) or len(replay[1]) != len(row.hidden)
            or any(a is not b for a, b in zip(replay[1], row.hidden))):
        return False
    if len(replay) == 3:
        return True
    from .inference import _bindings_intact

    original, cache, generation, bindings, native = replay[3]
    return (row.head is original and original._cache is cache and original._draft_round == generation
            and _bindings_intact(bindings) and getattr(original.accept_verified_tokens, "__func__", None) is native)


class _Qwen4HeadDrafter(HeadDrafter):
    shortlist_head = True
    cache_only_priming = True

    def prepare_replay(self, row, hidden, tokens, count):
        """Queue a private native replay; resolve with host acceptance, or None to discard it."""
        from .inference import _ast_fingerprint, _bindings_intact, _first_resolved, _QSA_TRIM_HELD
        from mlx_vlm.speculative.drafters.mtp_base import AutoregressiveMTPDraftModel
        from mlx_vlm.models.qwen4_exp.language import QSAKVCache

        bindings = getattr(self, "_replay_bindings", None)
        if bindings is None or not _bindings_intact(bindings):
            bindings = _first_resolved(_HEAD_REPLAY_CONTRACTS)
            trim, kept = QSAKVCache.trim, []
            native_trim = trim
            for cls, native_trim_fn, route in _QSA_TRIM_HELD[1] if _QSA_TRIM_HELD else ():
                if cls is QSAKVCache and trim is route:
                    native_trim = native_trim_fn
                    kept = inspect.getclosurevars(route).nonlocals["bindings"]
                    break
            try:
                pinned = not hasattr(native_trim, "__wrapped__") and _ast_fingerprint(native_trim) == "408373696f053090"
            except (OSError, TypeError, SyntaxError, AttributeError):
                pinned = False
            if bindings is not None and pinned:
                bindings += [(vars(QSAKVCache), "trim", trim), *kept]
            else:
                bindings = None
            self._replay_bindings, self._replay_verdicts = bindings, {}
        native = AutoregressiveMTPDraftModel.accept_verified_tokens
        original, width = row.head, tokens.size
        if (os.environ.get("UNSLOTH_MLX_EARLY_REPLAY") == "0" or bindings is None or row.tokens or row.hidden
                or row.drafted is None or original.training or not 1 < width <= 4 or width >= self.max_lag
                or hidden.ndim not in (2, 3) or hidden.shape[0] != width or tokens.ndim != 1 or count.size != 1
                or not isinstance(original._next_position, int) or not original._cache
                or any(type(entry) is not QSAKVCache for entry in original._cache)
                or getattr(original.accept_verified_tokens, "__func__", None) is not native):
            return None
        cache, generation = original._cache, original._draft_round
        head = copy.copy(original)
        head._cache = copy.deepcopy(cache)
        head.accept_verified_tokens(hidden[None], row.drafted, 0, [], None, greedy = True)
        streams = head.fc_hidden

        def kept_streams(x):
            # 4 tokens' hc_count stream rows take another matmul kernel than 2 or 3 do: the rows a partial acceptance keeps get their own call.
            full = streams(x)
            return mx.where(count == width - 1, full, mx.concatenate([streams(x[:, : width - 1]), full[:, width - 1 :]], axis = 1))

        if width > 2:
            head.fc_hidden = kept_streams
        try:
            logits, replayed = head._forward_tokens(tokens[None].astype(mx.int32), mx.concatenate([hidden])[None], mx.int32)
        finally:
            head.fc_hidden = streams
        head._set_seed_from_hidden(mx.take(logits, count.reshape(1), axis = 1), None, True)
        head._seed_hidden = mx.take(replayed, count.reshape(1), axis = 1)
        mx.async_eval(head.draft_eval_state())
        published = None

        def resolve(accepted):
            nonlocal published
            if accepted is None:
                if published is not None and getattr(row, "replay", None) is published:
                    row.replay = None
                return False
            if (count.item() != accepted or len(row.tokens) != accepted + 1
                    or row.head is not original or original._cache is not cache or original._draft_round != generation
                    or not _bindings_intact(bindings) or getattr(original.accept_verified_tokens, "__func__", None) is not native):
                return False
            if excess := width - 1 - accepted:
                # A single pair replays natively as a one-row decode step, on other kernels and indexer paths.
                if not accepted:
                    return False
                for entry in head._cache:
                    entry.trim(excess)
                head._next_position -= excess
                if not self._replay_exact(row, head, (width, accepted)):
                    return False
            published = row.replay = tuple(row.tokens), tuple(row.hidden), head, (original, cache, generation, bindings, native)
            return True

        resolve.count = count
        return resolve

    def _replay_exact(self, row, head, key):
        verdicts = self._replay_verdicts
        if key not in verdicts:
            native = HeadRow(copy.copy(row.head))
            native.head._cache = copy.deepcopy(row.head._cache)
            native.tokens, native.hidden = list(row.tokens), list(row.hidden)
            super().catch_up([], [native])
            leaves = lambda h: [h._next_position, *(x for _, x in tree_flatten(h.draft_eval_state()))]
            verdicts[key] = all(type(x) is type(y) and (x == y if not isinstance(x, mx.array) else x.dtype == y.dtype and x.shape == y.shape
                                                        and mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item())
                                for x, y in zip(leaves(native.head), leaves(head)))
        return verdicts[key]

    def prefetch(self, rows: Sequence[HeadRow | None]) -> None:
        for row in rows:
            if row is None or not row.tokens:
                continue
            replay = getattr(row, "replay", None)
            if replay is not None and len(replay) == 4 and _head_replay_matches(row, replay):
                continue
            head = copy.copy(row.head)
            head._cache = copy.deepcopy(row.head._cache)
            ahead = HeadRow(head)
            tokens, hidden = tuple(row.tokens), tuple(row.hidden)
            ahead.tokens, ahead.hidden = list(tokens), list(hidden)
            super().catch_up([], [ahead])
            row.replay = tokens, hidden, ahead.head

    def catch_up(self, cache: list, rows: Sequence[HeadRow | None]) -> int:
        replayed = 0
        for row in rows:
            if row is None:
                continue
            replay = getattr(row, "replay", None)
            row.replay = None
            # A copy/plain round may append pairs: preserve the native replay's original batch and dispatch.
            if _head_replay_matches(row, replay):
                row.head = replay[2]
                replayed += len(row.tokens)
                row.tokens, row.hidden = [], []
            else:
                replayed += super().catch_up(cache, [row])
        return replayed


class Eagle3Drafter(HeadDrafter):
    """Drafts with an EAGLE-3 drafter, whose lifecycle is a head's, from the target layers it was trained on."""

    kind = "eagle3"

    def __init__(self, model: nn.Module, target: nn.Module, max_lag: int = 128):
        from mlx_vlm.speculative.eagle3 import _eagle3_capture_layer_ids

        super().__init__(model, target, max_lag)
        self.capture = {"capture_layer_ids": _eagle3_capture_layer_ids(model)}
        self.max_depth = int(model.config.block_size) - 1

    def start(self, prompt: Sequence[int], hidden: mx.array | None, pending: int) -> tuple[HeadRow | None, list]:
        # Like a DFlash context, EAGLE-3's cache must start from the prompt's features.
        return (None, []) if hidden is None else super().start(prompt, hidden, pending)

    @property
    def config(self):
        return self.model.config

    @staticmethod
    def features(out) -> mx.array:
        return mx.concatenate(out.hidden_states, axis = -1)


class ContextRow:
    def __init__(self, cache: list):
        self.cache = cache
        self.pending = 0
        self.features: list[mx.array] = []
        self.prefetched: mx.array | None = None
        self.prefetched_confidence: mx.array | None = None
        self.prefetched_steps: list[mx.array] | None = None
        # The block a tree round reads, drafted ahead like `prefetched`, for a next round of `tree_rows` rows.
        self.prefetched_tree = self.lattice = None
        self.tree_rows = 0
        # Whether `prefetched` moved a backlog of at least the drafter's `max_lag` rows into the context cache.
        self.flushed = False
        self.predrafted: list | None = None
        self.requested_depth = 0
        self.empty_context: mx.array | None = None
        # The head blocks this reply's drafts shortlist from, where the drafter keeps them.
        self.scan = None
        self.tree_sampling: tuple[int, float] | None = None
        self.emitted = 1

    @property
    def ready(self) -> bool:
        return bool(self.features) or self.prefetched is not None or self.prefetched_tree is not None


class ContextDrafter:
    """Caches only committed features, so rejection needs no undo; scalar offsets can't batch, so rows draft alone."""

    kind = "dflash"
    context_rows = tree_budget = None
    fast_verify = attention_tree = False
    sized_trees = False
    _stepwise = False
    # How much of the target's own noise a sampled reply's draft scores take on.
    tree_noise_share = 0.25
    _vocab_size = 0

    def __init__(self, model: nn.Module, target: nn.Module, max_lag: int = 512):
        from mlx_vlm.speculative.drafters import DFlashDraftModel

        model.bind(target)
        self.model = model
        self.max_lag = max_lag
        self.capture = {"capture_layer_ids": list(model.config.target_layer_ids)}
        lm = getattr(target, "language_model", target)
        self.target_language = weakref.ref(lm)
        weight = getattr(getattr(lm, "lm_head", None), "weight", None)
        if weight is None:
            weight = getattr(getattr(getattr(lm, "model", lm), "embed_tokens", None), "weight", None)
        self._vocab_size = int(weight.shape[0]) if weight is not None else int(getattr(model.config, "vocab_size", 0))
        # SpecForge's Qwen4 DFlash2 accepts more drafts on the next layer's attention read than on mlx-vlm's mixer capture.
        self.tap_read = os.environ.get("UNSLOTH_MLX_QWEN4_DFLASH_TAPS", "next")
        if self.tap_read not in ("next", "mixer"):
            raise ValueError(f"UNSLOTH_MLX_QWEN4_DFLASH_TAPS must be 'next' or 'mixer', not {self.tap_read!r}")
        # The trained block, not mlx-vlm's fixed runtime default: the controller picks the depth below it.
        self.max_depth = int(model.config.block_size) - 1
        self.trained_depth = self.max_depth
        # The engine may draft past the trained block up to this depth, where `_built` admits it.
        self.extended_depth = self.max_depth
        # The greedy shortcut would bypass an overridden draft_block (DFlash2's selector, DSpark's Markov head).
        self._draft = model.draft_block_greedy if type(model).draft_block is DFlashDraftModel.draft_block else model.draft_block
        from .inference import drafts_by_step, fast_verify_requested, predraft_attention

        self._stepwise = drafts_by_step(model)
        self.fast_verify = fast_verify_requested(target)
        self.predraft_rows = predraft_attention(model)
        # When every layer slides, rows before the widest window would be projected only to be dropped.
        attentions = [layer.self_attn for layer in model.layers] if self.predraft_rows else []
        if attentions and all(a.is_sliding for a in attentions):
            self.context_rows = max(a.sliding_window - 1 for a in attentions)
        # Trims rounds by DFlash2 selector probability; dense Fast Verify verifies tiles/trees.
        enabled = not self.fast_verify or any(hasattr(module, "switch_mlp") for _, module in target.named_modules())
        self._selector = getattr(model, "candidate_selector", None) if enabled else None
        if self._selector is not None:
            self._selector.__dict__["_unsloth_wants_confidence"] = True
        self.confidences = self._selector is not None
        self.confidence: list[mx.array | None] = []
        self.deepened_work: tuple[float, dict[int, float]] | None = None
        self.copy_work: dict[int, float] | None = None
        # Set by `warm_speculative_rounds` where this load's rounds may verify draft trees.
        self.tree_budget: SizedTreeBudget | None = None
        self.tree_widths: tuple[int, ...] = ()
        self.wide_rows = 0

    def budget_for(self, sampled: bool) -> SizedTreeBudget | None:
        budget = self.tree_budget
        return budget.sampled if sampled and getattr(budget, "sampled", None) is not None else budget

    def _tree_parameters(self, row: ContextRow | None):
        budget = self.budget_for(row is not None and row.tree_sampling is not None)
        calibration = getattr(budget, "calibration", None)
        return None if calibration is None else calibration.parameters

    @property
    def config(self):
        return self.model.config

    @staticmethod
    def features(out) -> mx.array:
        return mx.concatenate(out.hidden_states, axis = -1)

    def new_cache(self) -> list:
        return []

    def start(self, prompt: Sequence[int], hidden: mx.array | None, pending: int, *, tree_rows: int = 0,
              scan = None, rows: int = 0, sampling: tuple[int, float] | None = None, emitted: int = 1) -> tuple[ContextRow | None, list]:
        """hidden covers all prefilled positions or at least the last window; None means the row does not draft."""
        if hidden is None:
            return None, []
        row = ContextRow(self.model.make_cache())
        rows = max(len(prompt), rows)
        if self.context_rows is not None and rows > hidden.shape[1] >= self.context_rows:
            # A hit's window sits where a whole prompt's trim leaves it; a shorter context fills its caches from position 0.
            for entry in row.cache:
                entry.offset += rows - int(hidden.shape[1])
        row.tree_rows = tree_rows
        row.tree_sampling = sampling
        row.emitted = emitted - 1
        if scan is not None:
            row.scan = scan
        elif (head_scan := getattr(self._draft, "head_scan", None)) is not None:
            row.scan = head_scan(prompt)
        self.push(row, [pending], hidden[0])
        if tree_rows:
            if row.prefetched_tree is None and row.features and hidden.shape[1] > 0:
                self.prefetch([row])
            if row.prefetched_tree is not None:
                mx.eval(row.prefetched_tree.tokens)
        return row, []

    def push(self, row: ContextRow, tokens: Sequence[int], hidden: mx.array) -> None:
        row.emitted += len(tokens)
        if row.scan is not None:
            row.scan.note(tokens)
        if row.predrafted is not None:
            # The predrafted block read exactly these tokens' rows; they join the context it drafted from.
            for entry in row.predrafted:
                entry.append(len(tokens))
            row.pending, row.predrafted = int(tokens[-1]), None
            return
        # A prefetched block drafted from a context these tokens extend; its own context stays cached.
        row.pending, row.prefetched, row.prefetched_confidence, row.flushed = int(tokens[-1]), None, None, False
        row.prefetched_tree = row.lattice = row.prefetched_steps = None
        row.features.append(hidden)
        if sum(len(chunk) for chunk in row.features) >= self.max_lag:
            # The block moving the backlog into the context cache is the next one, so a long prompt drafts at once.
            self.prefetch([row])
            row.flushed = True

    def catch_up(self, cache: list, rows: Sequence[ContextRow | None]) -> int:
        return 0

    def probe(self, hidden: mx.array) -> list:
        row = ContextRow(self.model.make_cache())
        row.features = [hidden[0]]
        self._block(row, 1)
        return row.cache

    def _retain_lattice(self, row):
        if row is not None and getattr(self.budget_for(row.tree_sampling is not None), "compare_chain", False) and hasattr(self._draft, "selector"):
            row.lattice = None
            return {"retain": lambda lattice: setattr(row, "lattice", lattice)}
        return {}

    def _drafted(self, *args, scan = None, row = None) -> tuple[mx.array, mx.array | None, list[mx.array] | None]:
        if self._selector is not None:
            # A draft whose walk leaves none (a native select) must not read an earlier draft's.
            self._selector.__dict__.pop("_unsloth_confidence", None)
        extras = {} if scan is None else {"scan": scan}
        steps = [] if self._stepwise and self._draft == self.model.draft_block else None

        def sampler(logits):
            token = mx.argmax(logits, axis = -1)
            if steps is not None:
                steps.append(token)
            return token

        block = self._draft(*args, sampler, mx.int32, **extras, **self._retain_lattice(row))
        return block, None if self._selector is None else self._selector.__dict__.pop("_unsloth_confidence", None), steps

    def _context(self, row: ContextRow) -> mx.array:
        if row.features:
            context = (row.features[0] if len(row.features) == 1 else mx.concatenate(row.features))[None]
            row.features = []
            if self.context_rows is not None and (skip := context.shape[1] - self.context_rows) > 0:
                # Their positions still count, as the layers' own trim counts them.
                context = context[:, skip:]
                for entry in row.cache:
                    entry.offset += skip
            row.empty_context = mx.zeros((1, 0, context.shape[-1]), context.dtype)
            return context
        # A wider request reuses context without appending it twice.
        if row.empty_context is None:
            raise RuntimeError("a context block needs committed features")
        return row.empty_context

    def _block(self, row: ContextRow, depth: int) -> mx.array:
        if not row.features and (lattice := getattr(row, "lattice", None)) is not None and lattice.hidden.shape[1] >= depth:
            row.lattice = None
            block = lattice.chain(self._draft.selector).astype(mx.int32)[:, :depth]
            if self._selector is not None:
                confidence = self._selector.__dict__.pop("_unsloth_confidence", None)
                row.prefetched_confidence = None if confidence is None else confidence[:, :depth]
            return block
        block, row.prefetched_confidence, row.prefetched_steps = self._drafted(
            row.pending, self._context(row), row.cache, depth + 1, scan = row.scan, row = row)
        return block

    @staticmethod
    def _submit(row: ContextRow) -> None:
        # Evaluate only the steps the last round read; `draft` extends the chain if asked for more.
        steps, read = row.prefetched_steps, row.requested_depth
        mx.async_eval(row.prefetched if steps is None or not read else steps[:read])

    def _tree_noise(self, row: ContextRow | None, base_pos = None):
        if row is None or row.tree_sampling is None or not self._vocab_size:
            return None
        seed, inv_temp = row.tree_sampling
        if inv_temp > 1e30:   # the scaled scores overflow, and their NaN would stay in the calibration
            return None
        return seed, row.emitted if base_pos is None else base_pos, inv_temp, self.tree_noise_share, self._vocab_size

    def tree(self, row: ContextRow, rows: int):
        """Reuse a tree drafted ahead at the scheduled width."""
        tree, row.prefetched_tree = row.prefetched_tree, None
        row.prefetched = row.prefetched_confidence = row.prefetched_steps = None
        if tree is not None and tree.tokens.size == rows:
            return tree
        if (not row.features and (lattice := getattr(row, "lattice", None)) is not None
                and lattice.hidden.shape[1] >= max(self.trained_depth, rows - 1)):
            row.lattice = None
            noise = self._tree_noise(row)
            return lattice.tree(self._draft.selector, rows, self.sized_trees,
                                self._tree_parameters(row), self.attention_tree,
                                **({} if noise is None else {"noise": noise}))
        return self._tree(row.pending, self._context(row), row.cache, rows, row.scan, row = row)

    def _tree(self, anchor, context: mx.array, cache: list, rows: int, scan = None, *, row = None, short = False, noise = None):
        # Rows within the trained block read its lattice, which accepts a little more than a deeper block's first rows.
        depth = self.trained_depth if rows <= self.trained_depth + 1 else self.extended_depth
        if short:
            depth = rows - 1
        # A sized round verifies the first rows of its tree, so its rows go out in the order they were taken.
        extras = {"attention_only": True} if getattr(self, "attention_tree", False) else {}
        if noise is None:
            noise = self._tree_noise(row)
        if noise is not None:
            extras["noise"] = noise
        return self._draft.tree(anchor, context, cache, depth + 1, rows, scan, self.sized_trees,
                                self._tree_parameters(row), **extras, **self._retain_lattice(row))

    def extension_serves(self, row: ContextRow, depth: int) -> bool:
        """Deeper blocks run only on the sparse producer, under Fast Verify's cost model."""
        from .inference import _SparseDrafter

        return (self.fast_verify and isinstance(self._draft, _SparseDrafter)
                and self._draft.head_shape(1, depth, None, row.empty_context) is not None)

    def _prepared_depth(self, row: ContextRow) -> int:
        return min(self.extended_depth, max(self.trained_depth, row.requested_depth))

    def prefetch(self, rows: Sequence[ContextRow | None]) -> None:
        for row in rows:
            if row is not None and row.features and row.tree_rows:
                row.prefetched_tree = self._tree(row.pending, self._context(row), row.cache, row.tree_rows, row.scan, row = row)
                mx.async_eval(row.prefetched_tree.tokens)
            elif row is not None and row.features:
                depth = self._prepared_depth(row)
                row.prefetched = self._block(row, depth).reshape(1, depth)
                self._submit(row)

    def predraft(self, row: ContextRow, hidden: mx.array, accepted: mx.array, anchor: mx.array, *, short = False, emitted = None) -> bool:
        """accepted is a device scalar; push appends the context, discard drops it."""
        return self._predraft_retained(row, hidden, accepted + 1, anchor, short = short, emitted = emitted)

    def _predraft_retained(self, row: ContextRow, hidden: mx.array, retained: mx.array, anchor: mx.array, *, short = False, emitted = None) -> bool:
        if row.features or row.prefetched is not None or row.prefetched_tree is not None or not 0 < hidden.shape[0] <= self.predraft_rows:
            return False
        from .inference import PredraftCache

        valid = mx.arange(hidden.shape[0]) < retained
        positions = {offset: retained + offset for offset in {entry.offset for entry in row.cache}}
        row.predrafted = [PredraftCache(entry, valid, positions[entry.offset]) for entry in row.cache]
        depth = self._prepared_depth(row)
        row.empty_context = mx.zeros((1, 0, hidden.shape[-1]), hidden.dtype)
        if row.tree_rows:
            row.prefetched_tree = self._tree(anchor.reshape(1), hidden[None], row.predrafted, row.tree_rows, row.scan,
                                            row = row, short = short, noise = self._tree_noise(row, emitted))
            mx.async_eval(row.prefetched_tree.tokens)
            return True
        block, row.prefetched_confidence, row.prefetched_steps = self._drafted(
            anchor.reshape(1), hidden[None], row.predrafted, depth + 1, scan = row.scan, row = row)
        row.prefetched = block.reshape(1, depth)
        self._submit(row)
        return True

    def discard(self, row: ContextRow) -> None:
        row.predrafted = row.lattice = row.prefetched_steps = None

    def draft(self, cache: list, rows: Sequence[ContextRow | None], depth: int, target: list, *, retry: bool = False) -> mx.array:
        """Each row's next ``depth`` drafts; ``confidence`` then holds each row's (1, depth) probabilities, or None."""
        blocks, self.confidence = [], []
        for row in rows:
            confidence = None
            # A block drafted ahead as a tree took its context in; this block drafts from the same context.
            stale_tree = row is not None and row.prefetched_tree is not None
            if row is not None:
                row.requested_depth = depth
                row.prefetched_tree = None
            # A refused verify already consumed the context, so its chain retries from empty context.
            if row is None or not (row.ready or stale_tree or retry):
                blocks.append(mx.zeros((1, depth), mx.int32))
            elif row.prefetched is not None:
                block = row.prefetched
                if depth > block.shape[-1]:
                    block = self._block(row, depth).reshape(1, depth)
                elif row.prefetched_steps is not None and 0 < depth < block.shape[-1]:
                    block = mx.stack(row.prefetched_steps[:depth], axis = 1).astype(mx.int32)
                # A slice of a finished block is a kernel the host would wait on, so a block of exactly this depth is used as is.
                blocks.append(block if block.shape[-1] == depth else block[:, :depth])
                if row.prefetched_confidence is not None:
                    confidence = row.prefetched_confidence
                    confidence = confidence if confidence.shape[-1] == depth else confidence[:, :depth]
                row.prefetched = row.prefetched_confidence = row.prefetched_steps = None
                row.flushed = False
            else:
                block = self._block(row, depth)
                confidence, row.prefetched_confidence, row.prefetched_steps = row.prefetched_confidence, None, None
                blocks.append(block.reshape(1, depth))
            self.confidence.append(confidence)
        return blocks[0] if len(blocks) == 1 else mx.concatenate(blocks)

    def settle(self, cache: list, rows: Sequence[ContextRow | None], appended: int, keep: Sequence[int]) -> list[int]:
        return [0] * len(rows)


def _built(wrapper, model: nn.Module, target: nn.Module, *, lazy: bool = False, quantize: bool = False,
           fast_verify: bool | None = None, **kwargs):
    from . import inference
    from .repack import conversion_lock, publication_lock, restore_draft

    language = getattr(target, "language_model", target)
    state = vars(language)
    with conversion_lock:
        already_packed = state.get("_unsloth_repack_done")
        token = inference._DRAFTER_PINNING.set(True)
        try:
            pinned = inference.pin_fast_verify(target, fast_verify)
        finally:
            inference._DRAFTER_PINNING.reset(token)
        with publication_lock:
            if pinned and not already_packed and not inference.nax.nax_available():
                state["_unsloth_trial_packing"] = True
            state[inference._FAST_VERIFY_PIN] = pinned
            state["_unsloth_drafter_leases"] = state.get("_unsloth_drafter_leases", 0) + 1
        was_packed = isinstance(model, nn.Module) and any(
            vars(m).get("_unsloth_repacked_draft") for _, m in model.named_modules()
        )

    def release(owner):
        language = owner()
        if language is not None:
            with publication_lock:
                state = vars(language)
                state["_unsloth_drafter_leases"] -= 1
                if not state["_unsloth_drafter_leases"]:
                    del state["_unsloth_drafter_leases"]
                    if not state.get(inference._FAST_VERIFY_CALLER):
                        state.pop(inference._FAST_VERIFY_PIN, None)

    owner = weakref.ref(language)
    try:
        drafter = _build_pinned(wrapper, model, target, lazy, quantize, kwargs)
        weakref.finalize(drafter, release, owner)
        with publication_lock:
            state.pop("_unsloth_trial_packing", None)
        return drafter
    except BaseException:
        with conversion_lock:
            try:
                if isinstance(model, nn.Module) and not was_packed:
                    restore_draft(model)
            finally:
                release(owner)
                inference._rollback_trial_packing(target)
        raise


def _build_pinned(wrapper, model, target, lazy, quantize, kwargs):
    quantized = any(key.endswith(".scales") for key, _ in tree_flatten(model.parameters()))
    if quantize and wrapper in (MTPDrafter, _Qwen4HeadDrafter, ContextDrafter) and not quantized and (bits := int(os.environ.get("UNSLOTH_MLX_DRAFTER_BITS", "4"))):
        # A checkpoint that quantized its drafter chose what to leave in full precision.
        nn.quantize(model, group_size = 64, bits = bits, class_predicate = lambda name, layer: (
            hasattr(layer, "to_quantized") and not isinstance(layer, nn.Embedding)
            and not name.endswith(("mlp.gate", "shared_expert_gate")) and layer.weight.shape[-1] % 64 == 0
        ))
        # The replaced layers sit in reference cycles: until collected, their weights would be loaded and kept.
        gc.collect()
    if not lazy:
        # An array at a time, so a lazily loaded drafter quantized above never holds its full-precision weights whole.
        for _, value in tree_flatten(model.parameters()):
            mx.eval(value)
    # Counted before the wrapper binds the target: a bound DFlash drafter holds its embedding and head.
    weight_bytes = sum(value.nbytes for _, value in tree_flatten(model.parameters()))
    from .inference import (fused_drafter_layers, fused_drafter_ops, lane_drafter_head, lane_drafter_projections,
                            markov_tree_drafter, share_drafter_vocabulary, sparse_drafter, submitted_drafter_layers)

    fused_drafter_ops(model)
    fused_drafter_layers(model)
    submitted_drafter_layers(model)
    # Before the wrapper binds the target, whose own projections its generation scopes manage.
    model.eval()
    if not lazy and wrapper is ContextDrafter:
        from .repack import repack_draft
        repack_draft(model, target)
    lane_drafter_projections(model)
    drafter = wrapper(model, target, **kwargs)
    language = getattr(target, "language_model", target)
    if not isinstance(drafter, ContextDrafter) or not share_drafter_vocabulary(model, target):
        lane_drafter_head(model, getattr(target, "lm_head", None) or getattr(language, "lm_head", None))
    if isinstance(drafter, ContextDrafter):
        drafter._draft = markov_tree_drafter(model, sparse_drafter(model, target, drafter._draft))
        from .inference import _MarkovTreeDrafter, _SparseDrafter, _VERIFY_GDN_MAX_ROWS, _lane_coverage, attention_tree_target, fast_verify_covers, verify_tile_rows

        covered = fast_verify_covers(target) and (drafter.fast_verify or not attention_tree_target(language))
        can_extend = (isinstance(drafter._draft, _SparseDrafter) and (covered or lazy)
                and drafter.predraft_rows >= _VERIFY_GDN_MAX_ROWS
                and not any(getattr(getattr(layer, "self_attn", None), "is_causal", False) for layer in model.layers))
        dense = can_extend and not any(hasattr(module, "switch_mlp") for _, module in target.named_modules())
        if covered and can_extend:
            rows = _VERIFY_GDN_MAX_ROWS
            if dense:
                # Rows past the tile of most projections pay extra tile multiplies; sparse targets keep the gate alone.
                rows = min(rows, verify_tile_rows(target))
                if drafter.fast_verify:
                    # Rows within the tile cost the same, so a draft round verifies the whole trained block, or the tile.
                    drafter.min_verify_rows = min(drafter.trained_depth + 1, rows)
            drafter.extended_depth = max(drafter.trained_depth, rows - 1)
            # On a sparse target each row brings its own experts, so each round sizes its tree within the trained block.
            if dense:
                drafter.tree_widths = (drafter.trained_depth + 1, 16) if drafter.extended_depth >= 15 else (drafter.trained_depth + 1,)
                drafter.wide_rows = 16 if drafter.trained_depth < 15 else 0
            else:
                drafter.sized_trees = True
                drafter.tree_widths = tuple(range(_MIN_SIZED_TREE, drafter.trained_depth + 2))
        elif (drafter.fast_verify and isinstance(drafter._draft, _SparseDrafter) and covered
                and type(language).__call__ is _language_call("qwen4_exp")):
            drafter.sized_trees = True
            drafter.tree_widths = tuple(range(_MIN_SIZED_TREE, drafter.trained_depth + 2))
        if (isinstance(drafter._draft, _MarkovTreeDrafter) and covered
                and not any(hasattr(module, "switch_mlp") for _, module in target.named_modules())):
            # The block's width verifies at the chain's cost; wider trees cross the next row tile and cost more than they gain.
            drafter.tree_widths = (drafter.trained_depth + 1,)
        if isinstance(drafter._draft, _SparseDrafter) and attention_tree_target(language):
            from .attention import _SPLIT_VERIFY_MAX_ROWS

            drafter.attention_tree = drafter.sized_trees = True
            drafter.tree_widths = tuple(range(_MIN_SIZED_TREE, min(drafter.trained_depth + 1, _NARROW_TREE_ROWS) + 1))
            drafter.wide_rows = min(drafter.trained_depth + 1, _SPLIT_VERIFY_MAX_ROWS) if drafter.trained_depth >= _NARROW_TREE_ROWS else 0
            if 0 < drafter.wide_rows <= verify_tile_rows(target, drafter.fast_verify):
                drafter.tree_widths += (drafter.wide_rows,)
        if drafter.fast_verify and isinstance(drafter._draft, _SparseDrafter) and (drafter.wide_rows == 16 or
                lazy and dense and not drafter.attention_tree and drafter.trained_depth < 15 and _lane_coverage(target, None)[2]):
            drafter._draft._scan_bytes = drafter._draft.scan_bytes(lazy)
            weight_bytes += drafter._draft._scan_bytes
        if not lazy and (drafter.attention_tree or covered):
            language.__dict__["_unsloth_warm_drafter"] = weakref.ref(drafter)  # for `warm_speculative_rounds`
    elif not lazy and isinstance(drafter, _Qwen4HeadDrafter):
        language.__dict__["_unsloth_warm_drafter"] = weakref.ref(drafter)
    drafter.weight_bytes = weight_bytes + getattr(getattr(drafter, "_shortlist", None), "nbytes", 0)
    target._unsloth_speculates = True  # so `warm_inference` runs the verify path's first-use checks at load
    return drafter


def _warm_batched_verify(model, batch_size: int, max_width: int | None, fast_verify: bool | None) -> None:
    from mlx_vlm.models.cache import make_prompt_cache

    from .generate import generation_mode

    engine = SpeculativeEngine(model, DraftController(max_depth = 0))
    if not (engine._exact or engine._invariant):
        return
    width = engine.controller.max_width if max_width is None else max_width
    prompt, cache = list(range(1, _WARM_ROUNDS_PROMPT + 1)), make_prompt_cache(engine.lm)
    with generation_mode(model, call = ("batch", "speculative"), fast_verify = fast_verify), mx.stream(engine._stream):
        out = engine.lm(mx.array([prompt]), cache = cache)
        pending = int(mx.argmax(out.logits[0, -1]).item())
        for uid in range(batch_size):
            engine.add(EngineRow(cache, pending, prompt, uid = uid))
        tokens = mx.full((batch_size, width), pending, mx.int32)
        for rows in range(1, width + 1):
            logits, hidden, txn = engine._verify(tokens[:, :rows])
            try:
                mx.eval(logits, hidden)
            finally:
                txn.abort()


_WARM_ROUNDS_PROMPT = 64
_WARM_DRAFT_CONTEXT_MAX = 4096
_WARM_HEAD_DEPTH = 8   # the deepest draft a server asks of a head, which has no block size of its own
_WARM_HEAD_PAIRS = *range(1, 11), 16, 17, 25, 32   # counts between these share the kernels of the one below
_MIN_SIZED_TREE = 3   # two rows cannot fork


def _verify_work(rows: int, tile: int, sized: bool) -> float:
    if sized:
        return 1.0 + 0.06 * (rows - _MIN_SIZED_TREE)
    return 1.0 + 0.008 * (rows - 1) + (0.10 * ((rows - 1) // tile) if tile else 0)


def _warm_tree_transitions(engine: SpeculativeEngine, widths: tuple[int, ...], sized: bool, warmed: tuple[int, ...] = ()) -> None:
    from .inference import TreeBlock, _VERIFY_GDN_MAX_ROWS, _defer_gdn_replay, tree_commit, tree_verify, tree_verify_fits, warm_tree_select

    widest = max(widths)
    last_chain = min(engine.controller.max_width, _VERIFY_GDN_MAX_ROWS)
    paths = [[0, 1] if row == 1 else [0, *range(2, row + 1)] for row in range(widest)]
    with mx.stream(engine._stream):
        rows = mx.arange(widest)
        none = mx.full((widest,), -1, mx.int32)
        block = TreeBlock(mx.array([len(p) - 1 for p in paths], mx.int32),
                          mx.array([p + [0] * (widest - len(p)) for p in paths], mx.int32),
                          mx.where(rows == 0, 0, none), mx.where(rows == 2, 0, none))
        tokens = mx.full((1, max(widest, last_chain)), engine._rows[0].pending, mx.int32)
        mx.eval(tokens, *block)
        warm_tree_select(engine._cache, getattr(getattr(engine.lm, "model", None), "layers", ()), widths)

    def verify(width, tree, retain):
        # Sized rounds always submit the widest tree's first layers before narrowing it.
        offered = widest if tree and sized else width
        scope = tree_verify(block.first(offered), (lambda: width) if sized else None) if tree else nullcontext()
        with mx.stream(engine._stream), _defer_gdn_replay(engine._deferred):
            with scope:
                logits, hidden, txn = engine._verify(tokens[:, :offered])
            try:
                mx.eval(logits, hidden)
                if retain:
                    if tree:
                        tree_commit(txn, engine._cache, [0, 2] if width >= 3 else [0])
                    else:
                        txn.commit([1])
            except BaseException:
                txn.abort()
                raise
            if not retain:
                txn.abort()

    # The GDN fold specializes on both the retained block's width and the next verify width.
    trees = [(width, True) for width in widths]
    chains = [(width, False) for width in range(_MIN_SIZED_TREE, last_chain + 1)]
    known = {(width, True) for width in warmed}.union(chains)
    try:
        for sources, destinations in ((trees, trees + chains), (chains, trees)):
            for before, after in product(sources, destinations):
                if before in known and after in known:
                    continue
                # Each pair retains up to two tokens: stop before a tree would straddle an indexer's sparse start, which tree_verify_fits refuses; unwarmed pairs compile on first use.
                if not tree_verify_fits(engine.lm, engine._cache, widest + 2):
                    return
                verify(*before, retain = True)
                verify(*after, retain = False)
    finally:
        engine._materialize_deferred()


def _tree_budgets(kind, work, **options):
    # Restoring tree_budget after cold replies must restore both fits and their observations.
    greedy = kind(work, **options)
    greedy.sampled = kind(work, **options)
    for budget in (greedy, greedy.sampled):
        budget.calibration = TreeCalibration(max(work) - 1)
    return greedy


def _round_trip() -> float:
    started = time.perf_counter()
    mx.eval(mx.zeros(1) + 1)
    return time.perf_counter() - started


def _offer_wide_tree(engine: SpeculativeEngine, drafter: ContextDrafter, widths: tuple[int, ...], wide: int) -> tuple[bool, float | None]:
    """Whether `wide`-row trees join the warmed `widths`, and their round time over the widest's (None where a shared GPU hides it)."""
    from .inference import _unless_failed_buffer

    row, narrow, attention_only = engine._rows[0].draft, max(widths), getattr(drafter, "attention_tree", False)
    kept = drafter.tree_budget, drafter.extended_depth
    drafter.tree_budget = budget = SizedTreeBudget({narrow: 1.0, wide: 1.0}, compare_chain = True)
    budget.calibration, drafter.extended_depth = TreeCalibration(wide - 1), max(drafter.trained_depth, wide - 1)
    row.tree_rows = wide
    seconds, trips = {narrow: [], wide: []}, []
    try:
        for turn, rows in enumerate((wide, narrow) * 4):
            trips += [_round_trip() for _ in range(8)]
            budget.pinned = rows
            plan = RoundPlan("round", rows = (RowPlan("draft", wide - 1),), tree = rows)
            started = time.perf_counter()
            if engine._round(plan, engine._states()) is None:
                return False, None
            mx.synchronize(engine._stream)
            if turn > 1:
                seconds[rows].append(time.perf_counter() - started)
        trips.sort()
        ratio = None if trips[len(trips) * 3 // 4] > 1.7 * trips[0] else min(seconds[wide]) / min(seconds[narrow])
        offers = wide in drafter.tree_widths if ratio is None else ratio <= _WIDE_ROUND_LIMIT
        if offers and not attention_only:
            _warm_tree_transitions(engine, (*widths, wide), drafter.sized_trees, widths)
        return offers, ratio
    except RuntimeError as error:
        _unless_failed_buffer(error)
        return False, None
    finally:
        row.tree_rows, (drafter.tree_budget, drafter.extended_depth) = 0, kept


def _warm_trees(engine: SpeculativeEngine, drafter: ContextDrafter, work: Callable[[int], float]) -> None:
    from .inference import _SparseDrafter

    _warm_tree_budget(engine, drafter, work)
    draft = getattr(drafter, "_draft", None)
    if isinstance(draft, _SparseDrafter):
        draft.finish_trial(drafter, drafter.fast_verify and drafter.wide_rows == 16 and drafter.tree_budget is not None)


def _warm_tree_budget(engine, drafter, work):
    from .inference import _AttentionTreeUnavailable, _LANE_LOW_ROWS, _tree_rows_exact, _unless_failed_buffer, attention_tree_fits, split_tree_widths, tree_verify_matches

    drafter.tree_budget = None
    engine._materialize_deferred()
    attention_only = getattr(drafter, "attention_tree", False)
    capable = (attention_tree_fits(engine.lm, engine._cache) if attention_only
               else engine.lm.__dict__.get("_unsloth_tree_verify"))
    if not drafter.tree_widths or not capable:
        return
    wide, exact = getattr(drafter, "wide_rows", 0), _tree_rows_exact(engine.lm)
    if exact and not tree_verify_matches(engine):
        return

    def verified(widths):
        if attention_only:
            return widths if drafter.fast_verify else split_tree_widths(engine.lm, engine._cache, widths)
        if exact and not vars(engine.lm).get("_unsloth_pathsum_verify"):
            return widths
        return tuple(n for n in widths if exact and (n == 4 or n <= _LANE_LOW_ROWS) or tree_verify_matches(engine, n))

    widths = verified(tuple(n for n in drafter.tree_widths if n != wide))
    if not widths:
        return
    row, narrow, dense = engine._rows[0], max(widths), attention_only or not drafter.sized_trees
    drafter.tree_budget = pinned = SizedTreeBudget({n: work(n) for n in widths})
    pinned.calibration = TreeCalibration(narrow - 1)
    row.draft.tree_rows = narrow
    plan = RoundPlan("round", rows = (RowPlan("draft", narrow - 1),), tree = narrow)
    try:
        for width in widths:
            pinned.pinned = width
            if engine._round(plan, engine._states()) is None:
                return
            mx.synchronize(engine._stream)
        if not attention_only:
            _warm_tree_transitions(engine, widths, drafter.sized_trees)
    except _AttentionTreeUnavailable:
        return
    except RuntimeError as error:   # A width whose fused verify block was refused has no tree.
        _unless_failed_buffer(error)
        return
    finally:
        row.draft.tree_rows, drafter.tree_budget = 0, None
    plain_prior = None
    if drafter.fast_verify or dense:
        try:
            for _ in range(2):
                list(engine._plain(4, engine._states()))
            plain_prior = engine.controller.plain_seconds()
        except RuntimeError as error:
            _unless_failed_buffer(error)
    if dense and plain_prior is None:
        return

    def install(widths, work, ratio = None):
        drafter.tree_budget = _tree_budgets(SizedTreeBudget, {n: work(n) for n in widths}, frontier = True, settle_each_reply = not dense,
                                             plain_prior = plain_prior, compare_chain = dense)
        drafter.tree_budget.wide_price = drafter.tree_budget.sampled.wide_price = ratio

    install(widths, work)
    if not wide:
        return
    drafter.extended_depth = drafter.trained_depth
    if not verified((wide,)):
        return
    offered, ratio = _offer_wide_tree(engine, drafter, widths, wide)
    priced = work
    if ratio is not None:
        timed = ratio * work(narrow) / work(wide)
        priced = lambda width: work(width) * (timed if width > narrow else 1.0)
        if drafter.copy_work is not None:
            drafter.copy_work = {width: priced(width) for width in drafter.copy_work}
    if offered:
        drafter.extended_depth = max(drafter.trained_depth, wide - 1)
    install((*widths, wide) if offered else widths, priced, ratio)


def _warm_ranked_head(engine: SpeculativeEngine, drafter: ContextDrafter, row: Callable[[], EngineRow]) -> None:
    """Builds the ranked head's copy and kernels, which greedy rounds leave to the shortlist, so no sampled reply waits for them."""
    from .inference import _unless_failed_buffer, ranked_head_widths, refuse_ranked_head

    budget = drafter.tree_budget
    if not engine._invariant or budget is None:
        return
    try:
        if not (widths := ranked_head_widths(engine.lm, budget.prior_work)):
            return
        drafter.tree_budget = trial = SizedTreeBudget(budget.prior_work)
        trial.calibration = TreeCalibration(budget.widest - 1)
        engine.add(row())
        for width in widths:
            offered = budget.widest if drafter.sized_trees else width
            trial.pinned, engine._rows[0].draft.tree_rows = width, offered
            plan = RoundPlan("round", rows = (RowPlan("draft", offered - 1),), tree = offered)
            if engine._round(plan, engine._states()) is None:
                return
            mx.synchronize(engine._stream)
    except (RuntimeError, ValueError) as error:
        _unless_failed_buffer(error)
        refuse_ranked_head(engine.lm)   # or the first sampled reply would meet the same error
    finally:
        drafter.tree_budget = budget


def _warm_draft_context(drafter: ContextDrafter, prompt: list[int], hidden: mx.array, pending: int) -> None:
    base = hidden[0, -1:]
    for rows in (9, 17, 25, 32):
        if drafter.context_rows is not None and rows > drafter.context_rows:
            continue
        scratch, _ = drafter.start(prompt, hidden[:, :1], pending)
        if scratch is None:
            return
        context = mx.broadcast_to(base, (rows, base.shape[-1]))
        for _ in range(2):
            scratch.features = [context]
            mx.eval(drafter._block(scratch, 1))


def _warm_linear_verify(engine: SpeculativeEngine, pending: int) -> None:
    widths = (2, 8, *((9,) if engine._one_pass(1, 9) else ()))
    tokens = mx.full((1, max(widths)), pending, mx.int32)
    with mx.stream(engine._stream):
        for width in widths:
            logits, hidden, txn = engine._verify(tokens[:, :width])
            try:
                mx.eval(logits, *(() if hidden is None else (hidden,)))
            finally:
                txn.abort()


def _warm_draft_depths(drafter: ContextDrafter, prompt: list[int], hidden: mx.array, pending: int,
                       depths: range) -> None:
    context = hidden[:, -1:]
    scratch, _ = drafter.start(prompt, context, pending)
    for depth in depths:
        mx.eval(drafter._block(scratch, depth))
    if not drafter.context_rows:
        return
    held = min(drafter.context_rows, _WARM_DRAFT_CONTEXT_MAX)
    scratch, _ = drafter.start(prompt, mx.broadcast_to(context, (1, held, context.shape[-1])), pending)
    for depth in depths:
        scratch.features.append(hidden[0, -depth:])
        mx.eval(drafter._block(scratch, depth))
        mx.eval(drafter._block(scratch, depth))


def _warm_head_rounds(model, drafter: _Qwen4HeadDrafter) -> None:
    """A head replays however many pairs a round accepted, and each few-row count has its own kernels and checks."""
    from mlx_vlm.models.cache import make_prompt_cache

    from .generate import generation_mode

    engine = SpeculativeEngine(model, DraftController(max_depth = _WARM_HEAD_DEPTH), drafter)
    if not engine._invariant:
        return
    prompt, cache = list(range(1, _WARM_ROUNDS_PROMPT + 1)), make_prompt_cache(engine.lm)
    with generation_mode(model, call = ("batch", "speculative")):
        with mx.stream(engine._stream):
            out = engine.lm(mx.array([prompt]), cache = cache, **_capture(drafter))
            hidden, pending = _features(drafter, out), int(mx.argmax(out.logits[0, -1]).item())
            # The head selects blocks only once its cache holds more than it keeps.
            selected = max((indexer.block_topk * indexer.compress_ratio for _, indexer in drafter.model.named_modules()
                            if hasattr(indexer, "block_topk")), default = 0)
            rows, last = selected + drafter.max_lag, hidden[:, -1:]
            replayed, _ = drafter.start([pending] * rows, mx.broadcast_to(last, (1, rows, last.shape[-1])), pending)
            for pairs in _WARM_HEAD_PAIRS:
                mx.eval(drafter.draft([], [replayed], 2, []))
                drafter.settle([], [replayed], 1, [0])
                drafter.push(replayed, [pending] * pairs, mx.broadcast_to(last[0], (pairs, last.shape[-1])))
                drafter.catch_up([], [replayed])
        engine.add(EngineRow(cache, pending, prompt, SamplingParams(temperature = 1.0, top_p = 0.95, top_k = 20, seed = 0),
                             hidden = hidden, logprobs = False))
        for depth in range(1, _WARM_HEAD_DEPTH + 1):
            if engine._round(RoundPlan("round", rows = (RowPlan("draft", depth),)), engine._states()) is None:
                return
        mx.synchronize(engine._stream)


def warm_speculative_rounds(model) -> None:
    from .attention import warm_tree_attention
    from .inference import _unless_failed_buffer, fast_verify_enabled, lane_tile_rows

    reference = vars(getattr(model, "language_model", model)).get("_unsloth_warm_drafter")
    drafter = reference() if reference is not None else None
    if isinstance(drafter, _Qwen4HeadDrafter):
        try:
            return _warm_head_rounds(model, drafter)
        except RuntimeError as error:   # replies then build what is missing, as without a warm-up
            return _unless_failed_buffer(error)
    if drafter is None or not (getattr(drafter, "attention_tree", False) or fast_verify_enabled(model)):
        return
    drafter.tree_budget = drafter.copy_work = drafter.deepened_work = None
    engine = SpeculativeEngine(model, DraftController(max_depth = drafter.max_depth), drafter)
    if not (engine._exact or drafter.tree_widths):
        return
    from mlx_vlm.models.cache import make_prompt_cache

    from .generate import generation_mode

    trained, lm, controller = drafter.trained_depth, engine.lm, engine.controller
    tile = 0 if drafter.sized_trees else lane_tile_rows(model)
    work = lambda width: _verify_work(width, tile, drafter.sized_trees)
    with generation_mode(model, call = ("batch", "speculative")):
        if not engine._exact:   # the invariant forward serves a drafter's layer taps only inside the verify scope
            engine = SpeculativeEngine(model, DraftController(max_depth = drafter.max_depth), drafter, logprobs = True)
            if not (engine._invariant or getattr(drafter, "attention_tree", False)):
                return
        prompt = list(range(1, _WARM_ROUNDS_PROMPT + 1))

        def prefilled():
            cache = make_prompt_cache(lm)
            with mx.stream(engine._stream):
                out = lm(mx.array([prompt]), cache = cache, **_capture(drafter))
                return cache, out, _features(drafter, out)
        cache, out, hidden = prefilled()
        pending = int(mx.argmax(out.logits[0, -1]).item())
        engine.add(EngineRow(cache, pending, prompt, hidden = hidden, logprobs = False))
        if not engine._exact:   # its chain rounds settle their checks as they serve; a tree's need settling first
            with warm_tree_attention():
                _warm_trees(engine, drafter, work)

            def sampled():
                cache, _, hidden = prefilled()
                common = SamplingParams(temperature = 1.0, top_p = 0.95, top_k = 20, seed = 0)
                return EngineRow(cache, pending, prompt, common, hidden = hidden, logprobs = False)
            # A row of its own: its rounds would advance the cache, prices and drafts of the greedy one.
            _warm_ranked_head(SpeculativeEngine(model, DraftController(max_depth = drafter.max_depth), drafter, logprobs = True), drafter, sampled)
            if drafter.attention_tree and getattr(drafter.tree_budget, "compare_chain", False):
                try:
                    with mx.stream(engine._stream):
                        _warm_draft_context(drafter, prompt, hidden, pending)
                    _warm_linear_verify(engine, pending)
                except RuntimeError as error:
                    _unless_failed_buffer(error)
            return

        def warm_drafts(depths):
            # Normal warm rounds would slice a prefetched block, skipping the tail's shorter drafts.
            with mx.stream(engine._stream):
                _warm_draft_depths(drafter, prompt, hidden, pending, depths)
            plans = (RoundPlan("round", rows = (RowPlan("draft", depth),), controller_depth = trained if depth > trained else 0) for depth in depths)
            return all(engine._round(plan, engine._states()) is not None for plan in plans)
        if not warm_drafts(range(1, trained + 1)):
            return
        widths = range(trained + 1, controller.max_width + 1)
        for width in widths:
            if engine._round(RoundPlan("round", rows = (RowPlan("copy", width - 1),)), engine._states()) is None:
                return
        drafter.copy_work = {width: work(width) for width in widths}
        with warm_tree_attention():
            _warm_trees(engine, drafter, work)
        widest = drafter.extended_depth
        if (widest == trained or not drafter.extension_serves(SimpleNamespace(empty_context = hidden[:, :0]), widest)
                or not warm_drafts(range(trained + 1, widest + 1)) or not drafter.confidences):
            return
        for width in range(1, widest + 2):
            engine.controller.trim = lambda plan, rows, confidences: replace(plan, rows = (RowPlan("draft", width - 1),))
            plan = RoundPlan("round", rows = (RowPlan("draft", widest),), split = True, trim = True, controller_depth = trained)
            if engine._round(plan, engine._states()) is None:
                return
            mx.synchronize(engine._stream)
        drafter.deepened_work = (work(trained + 1), {width: work(width) for width in range(1, widest + 2)})


def _head_drafter(model: nn.Module, target: nn.Module, **kwargs) -> MTPDrafter | HeadDrafter:
    from mlx_vlm.speculative.drafters.qwen3_5_mtp import Qwen3_5MTPDraftModel

    if type(model) is Qwen3_5MTPDraftModel:
        return _built(MTPDrafter, model, target, **kwargs)
    if type(model) is getattr(sys.modules.get("mlx_vlm.speculative.drafters.qwen4_exp_mtp"), "Qwen4ExpMTPDraftModel", None):
        # On a long prompt, qwen4_exp's head accepts more from the same tail as Qwen3.5's head.
        kwargs.setdefault("prompt_tail", MTPDrafter.prompt_tail)
        return _built(_Qwen4HeadDrafter, model, target, **kwargs)
    return _built(HeadDrafter, model, target, **kwargs)


def _dense_table(model: nn.Module) -> nn.Module:
    # A Gemma assistant's clustered head gathers rows of the embedding table, which a quantized table packs.
    table = model.model.embed_tokens
    if model.masked_embedding is not None and isinstance(table, nn.QuantizedEmbedding):
        model.model.embed_tokens = dense = nn.Embedding(table.num_embeddings, table.dims)
        dense.weight = mx.dequantize(table.weight, table.scales, table.get("biases"), group_size = table.group_size, bits = table.bits, mode = table.mode)
    return model


_DFLASH2_EXPORTS = Lock()
# mlx-vlm's DFlash2 bounds taps by physical depth, but a looped target (Inkling 2) captures each layer visit.
_DFLASH2_LOOP_PARSE = {"mlx_vlm.speculative.drafters.dflash2.config": {
    "DFlash2Config.validate": "f9221cdc370c3626", "DFlash2Config.__post_init__": "472f759e6b8df01f",
    "DFlash2Config.from_dict": "6a5410b760257246", "DFlash2Config.from_hf_dict": "6a5410b760257246"}}
_DFLASH2_LOOP_BIND = {
    "mlx_vlm.speculative.drafters.compatibility": {"validate_dflash_target": "9336c72266b68eaa"},
    "mlx_vlm.speculative.drafters.dflash2.dflash2": {"DFlash2DraftModel.validate_target_compatibility": "772ee640fb134e78",
                                                     "DFlash2DraftModel.bind": "7177e609183b5978",
                                                     "DFlash2DraftModel._embed_input_tokens": "36a9c7511049364f"},
    "mlx_vlm.speculative.drafters.qwen3_dflash.dflash": {"DFlashDraftModel.bind": "d75373a1f7359aa8"},
    "mlx_vlm.models.inkling2.language": {"TextModel.__call__": "8be327f5050339de", "TextModel.embed": "fdc950b23f1d786b"},
}


def _class_entry(cls, name):
    return next((vars(klass)[name] for klass in cls.__mro__ if name in vars(klass)), None)


def _looped_text_model(target, bindings):
    """The text model of a target on the pinned Inkling 2 forward whose schedule revisits a layer; else None."""
    from .inference import _bindings_intact, _loaded_module

    language = getattr(target, "language_model", target)
    inner, text = getattr(language, "model", language), _loaded_module("mlx_vlm.models.inkling2.language")
    if (bindings is None or text is None or not _bindings_intact(bindings)
            or any(_class_entry(type(inner), name) is not vars(text.TextModel).get(name) for name in ("__call__", "embed"))
            or len(set(inner.layer_indices)) == len(inner.layer_indices)):
        return None
    return inner


def _bind_loop_visits(model, bindings):
    from mlx_vlm.speculative.drafters import compatibility

    def validate_target_compatibility(self, target_model):
        inner = _looped_text_model(target_model, bindings)
        if inner is None:
            return _class_entry(type(self), "validate_target_compatibility")(self, target_model)
        config, depth = self.config, len(inner.layer_indices)
        if config.num_target_layers != depth:
            raise ValueError(f"DFlash2 target layer-count mismatch: draft={config.num_target_layers}, target={depth}.")
        if any(i > depth for i in config.target_layer_ids):
            raise ValueError("DFlash2 target layer indices exceed the target depth.")
        physical = copy.copy(config)
        physical.num_target_layers, physical.target_layer_ids = None, []
        compatibility.validate_dflash_target(physical, target_model, "DFlash2")

    def bind(self, target_model):
        names = ("embed_tokens", "embed_scale", "lm_head", "argmax_from_hidden")
        previous, embedding = [getattr(self, name) for name in names], vars(self).get("_unsloth_loop_embedding")
        if embedding is not None and self.embed_tokens is embedding:
            self.embed_tokens = None   # the previous target's: select this one's
        try:
            _class_entry(type(self), "bind")(self, target_model)
            inner, embedding = _looped_text_model(target_model, bindings), None
            if inner is not None:
                self.argmax_from_hidden = None   # its greedy head would skip this model's selector and head
                if self.embed_tokens is inner.embed_tokens:
                    self.embed_tokens = embedding = inner.embed
            vars(self)["_unsloth_loop_embedding"] = embedding
        except BaseException:
            for name, value in zip(names, previous):
                setattr(self, name, value)
            raise
        return self

    vars(model).update(validate_target_compatibility = MethodType(validate_target_compatibility, model), bind = MethodType(bind, model))


@contextmanager
def _dflash2_exports(target: nn.Module):
    """SpecForge exports set num_target_layers null and causal blocks, which mlx-vlm's DFlash2 config refuses."""
    try:
        from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    except ImportError:
        yield [], []
        return
    from .inference import _resolved_bindings

    causal, looped, owner, language = [], [], get_ident(), getattr(target, "language_model", target)
    bindings = _resolved_bindings(_DFLASH2_LOOP_BIND, report = False)

    with _DFLASH2_EXPORTS:
        # Inside the lock: another load's adapted `from_dict` would miss the parse pins.
        inner = _looped_text_model(target, bindings) if _resolved_bindings(_DFLASH2_LOOP_PARSE, report = False) else None
        natives = {name: vars(DFlash2Config)[name] for name in ("from_dict", "from_hf_dict") if name in vars(DFlash2Config)}

        def adapted(native):
            def from_dict(cls, params):
                if get_ident() != owner:
                    return native.__func__(cls, params)
                params = dict(params)
                depth = None if inner is None else len(inner.layer_indices)
                if params.get("is_causal") is True:
                    causal.append(params.pop("is_causal"))
                nested = params.get("dflash_config")
                declared = nested if isinstance(nested, dict) and nested.get("num_target_layers") is not None else params
                if depth is None:
                    if "num_target_layers" in params and params["num_target_layers"] is None:
                        params["num_target_layers"] = len(getattr(language, "model", language).layers)
                    return native.__func__(cls, params)
                if declared is params and params.get("num_target_layers") is None:
                    params["num_target_layers"] = depth   # a looped target's depth is its visit count
                if type(declared["num_target_layers"]) is int and declared["num_target_layers"] == depth:
                    # The stock check, with a tap at the visit count admitted; target validation bounds it per target.
                    widened = {**declared, "num_target_layers": depth + 1}
                    config = native.__func__(cls, {**params, "dflash_config": widened} if declared is nested else widened)
                    config.num_target_layers = depth
                else:
                    config = native.__func__(cls, params)
                # Any depth binds by the visit rules, so a depth other than the visit count is refused at bind.
                looped.append((config, bindings))
                return config
            return classmethod(from_dict)

        for name, native in natives.items():
            setattr(DFlash2Config, name, adapted(native))
        try:
            yield causal, looped
        finally:
            for name, native in natives.items():
                setattr(DFlash2Config, name, native)


def companion_drafter(model_path: str | Path, target: nn.Module, *, lazy: bool = False, fast_verify: bool | None = None, **kwargs) -> ContextDrafter | Eagle3Drafter | AssistantDrafter | MTPDrafter | HeadDrafter:
    """The target keeps fast_verify while a drafter is alive; None reads UNSLOTH_MLX_FAST_VERIFY."""
    from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter
    from mlx_vlm.utils import get_model_path
    from .loader import _ensure_mlx_vlm_family_alias

    source_config = json.loads((get_model_path(str(model_path)) / "config.json").read_text())
    for model_type in (source_config.get("model_type"), getattr(getattr(target, "config", None), "model_type", None)):
        _ensure_mlx_vlm_family_alias(model_type)
    # Always lazy, so quantizing reads the full-precision weights only as it goes.
    with _dflash2_exports(target) as (causal, looped):
        model, kind = load_drafter(str(model_path), lazy = True)
    for config, bindings in looped:
        if model.config is config:
            _bind_loop_visits(model, bindings)
    if any(causal):
        model.config.is_causal = True
        for layer in model.layers:
            layer.self_attn.is_causal = True
    quantize = get_mtp_splitter(source_config = source_config) is None
    if kind not in ("dflash", "eagle3", "mtp"):
        raise ValueError(f"{kind} companion drafters are not supported")
    validate_drafter_compatibility(target, model, kind)
    if kind == "mtp":
        assistant = str(getattr(model.config, "model_type", "")).endswith("_assistant")
        return (_built(AssistantDrafter, _dense_table(model), target, lazy = lazy, fast_verify = fast_verify) if assistant
                else _head_drafter(model, target, lazy = lazy, quantize = quantize, fast_verify = fast_verify, **kwargs))
    drafter = _built({"dflash": ContextDrafter, "eagle3": Eagle3Drafter}[kind], model, target, lazy = lazy, quantize = quantize, fast_verify = fast_verify, **kwargs)
    if kind == "dflash" and isinstance(dflash := source_config.get("dflash_config"), dict):
        from .inference import correct_drafter_selection

        correct_drafter_selection(model, target, dflash.get("selector_softcap_mode"))
    return drafter


def _checkpoint_keys(path: Path) -> dict[str, Path]:
    from mlx_vlm.speculative.drafters.mtp_split import _safetensor_files, _weight_map
    from safetensors import safe_open
    from unsloth_zoo.shard_names import _shard_name_stays_inside

    if weight_map := _weight_map(path):
        return {key: path / file for key, file in weight_map.items() if _shard_name_stays_inside(file)}
    keys = {}
    for file in _safetensor_files(path):
        with safe_open(file, framework = "mlx") as handle:
            keys.update(dict.fromkeys(handle.keys(), file))
    return keys


def _omlx_nextn_key(key: str, text_config: dict) -> str | None:
    match = re.fullmatch(r"mtp\.(\d+)\.(.+)", key)
    if match is None or not isinstance(text_config.get("num_hidden_layers"), int):
        return None
    rest = "shared_head.norm.weight" if match[2] == "norm.weight" else match[2].removeprefix("block.")
    return f"layers.{text_config['num_hidden_layers'] + int(match[1])}.{rest}"


def _omlx_mistral5_splitter():
    from mlx_vlm.models.mistral5.weights import partition_experts
    from mlx_vlm.speculative.drafters.mistral5_mtp import Mistral5MTPSplitter
    from .loader import _global_quant_params, _split_omlx_mistral5

    class Splitter(Mistral5MTPSplitter):
        def select_keys(self, key, text_config):
            return key.startswith("language_model.mtp.")

        def run_sanitize(self, weights, text_config):
            weights = _split_omlx_mistral5(weights, text_config)
            return partition_experts({key.removeprefix("language_model.mtp."): value for key, value in weights.items()}, text_config["moe"])

        def quantization_from_source(self, tensors, source_config):
            # Per-module formats are read off the packed tensors.
            return _global_quant_params(source_config.get("quantization"))

    return Splitter()


def _native_mtp_head(path: Path) -> tuple | None:
    """Returns (splitter, source_config, text_config, rename, [(file, keys)]) or None; rename maps stored keys."""
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter

    from .loader import _ensure_mlx_vlm_family_alias, _mistral5_params_config, _omlx_mistral5_config

    try:
        source_config = _mistral5_params_config(path) or json.loads((path / "config.json").read_text())
    except (OSError, ValueError):
        return None
    _ensure_mlx_vlm_family_alias(source_config.get("model_type"))
    if (mistral5 := _omlx_mistral5_config(source_config)) is not None:
        source_config, splitter = mistral5, _omlx_mistral5_splitter()
    else:
        splitter = get_mtp_splitter(source_config = source_config)
    if splitter is None:
        return None
    text_config = splitter.read_text_config(source_config)
    if selected := list(splitter.iter_selected(path, text_config)):
        return splitter, source_config, text_config, lambda key: key, selected
    nested = {}
    for key, file in _checkpoint_keys(path).items():
        wrapper = re.match(r"(?:(?:model|language_model)\.)+", key)
        parts = wrapper.group().split(".")[:-1] if wrapper else []
        prefixes = [".".join(parts[:end]) + "." for end in range(1, len(parts) + 1)]
        # The splitter's own layout at the top level is the case ``iter_selected`` covered.
        for prefix, omlx in [(prefix, omlx) for prefix in (*prefixes, "") for omlx in (False, True) if prefix or omlx]:
            name = key[len(prefix) :]
            if (name := _omlx_nextn_key(name, text_config) if omlx else name) and splitter.select_keys(name, text_config):
                nested.setdefault((prefix, omlx), {}).setdefault(file, []).append(key)
                break
    if len(nested) != 1:
        return None
    [((prefix, omlx), files)] = nested.items()

    def rename(key):
        key = key.removeprefix(prefix)
        return _omlx_nextn_key(key, text_config) if omlx else key

    for name in ("quantization", "quantization_config"):
        if isinstance(source_config.get(name), dict):
            # Per-module overrides name the head's modules under the wrapper too.
            source_config[name] = {key.removeprefix(prefix): value for key, value in source_config[name].items()}
    return splitter, source_config, text_config, rename, list(files.items())


_MERGED_ASSISTANT_PREFIX = "language_model.mtp."
# The assistants omlx merges, each with the mlx-vlm module that builds it; a checkpoint's config never names a module.
_MERGED_ASSISTANT_MODULES = {
    "gemma4_assistant": "mlx_vlm.speculative.drafters.gemma4_assistant",
    "gemma4_unified_assistant": "mlx_vlm.speculative.drafters.gemma4_unified_assistant",
}


def _merged_assistant(path: Path) -> tuple | None:
    try:
        config = (json.loads((path / "config.json").read_text()).get("text_config") or {}).get("mtp_assistant_config")
    except (OSError, ValueError):
        return None
    if not (isinstance(config, dict) and config.get("model_type") in _MERGED_ASSISTANT_MODULES):
        return None
    files = {}
    for key, file in _checkpoint_keys(path).items():
        if key.startswith(_MERGED_ASSISTANT_PREFIX):
            files.setdefault(file, []).append(key)
    return (config, list(files.items())) if files else None


def has_native_mtp_head(model_path: str | Path) -> bool:
    """Whether ``native_mtp_drafter`` finds an MTP head, or a merged Gemma 4 assistant, in the checkpoint at ``model_path``."""
    return _native_mtp_head(Path(model_path)) is not None or _merged_assistant(Path(model_path)) is not None


def _merged_assistant_drafter(path: Path, target: nn.Module, *, lazy: bool, fast_verify: bool | None = None) -> AssistantDrafter | None:
    merged = _merged_assistant(path)
    if merged is None:
        return None
    config, selected = merged
    module = importlib.import_module(_MERGED_ASSISTANT_MODULES[config["model_type"]])
    model = module.Model(module.ModelConfig.from_dict(config))
    weights = {}
    for file, keys in selected:
        shard = mx.load(str(file))
        weights.update((key.removeprefix(_MERGED_ASSISTANT_PREFIX), shard[key]) for key in keys)
    # omlx keeps the merged assistant unquantized.
    model.load_weights(list(model.sanitize(weights).items()), strict = True)
    return _built(AssistantDrafter, model, target, lazy = lazy, fast_verify = fast_verify)


def native_mtp_drafter(model_path: str | Path, target: nn.Module, *, lazy: bool = False, fast_verify: bool | None = None, **kwargs) -> MTPDrafter | HeadDrafter | ContextDrafter | AssistantDrafter | None:
    """None when the checkpoint has neither an MTP head nor a merged Gemma 4 assistant."""
    from mlx_vlm.fp8 import transform_fp8_weights
    from mlx_vlm.speculative.drafters.mtp_split import _is_mlx_safetensors

    head = _native_mtp_head(Path(model_path))
    if head is None:
        return _merged_assistant_drafter(Path(model_path), target, lazy = lazy, fast_verify = fast_verify)
    splitter, source_config, text_config, rename, selected = head
    module = importlib.import_module(f"mlx_vlm.speculative.drafters.{splitter.output_model_type}")
    if not hasattr(module, "Model"):
        raise ValueError(f"mlx-vlm has no drafter for {splitter.output_model_type} MTP heads")
    tensors, source_is_mlx = {}, False
    for file, keys in selected:
        source_is_mlx = source_is_mlx or (splitter.supports_mlx_source and _is_mlx_safetensors(file))
        tensors.update((rename(key), value) for key, value in splitter.load_shard(file, keys).items())
    tensors, fp8_quantization = transform_fp8_weights(tensors, source_config)
    if fp8_quantization is not None:
        source_config = {**source_config, "quantization": fp8_quantization}
    weights = splitter.transform(tensors, text_config, source_is_mlx)
    quantization = splitter.quantization(weights, source_config, text_config, {})

    config = {
        "model_type": splitter.output_model_type,
        "text_config": text_config,
        "block_size": splitter.depth(text_config) + splitter.block_size_extra,
        "tie_word_embeddings": bool(text_config.get("tie_word_embeddings", splitter.tie_word_embeddings_default)),
        **splitter.extra_config(text_config),
    }
    model = module.Model(module.ModelConfig.from_dict(config))

    def stored(name, layer):
        # Overrides can name checkpoint paths the splitter renamed (``mtp.fc_embedding``); the packed tensors carry their own widths.
        if isinstance(quantization.get(name), dict):
            return quantization[name]
        if not (hasattr(layer, "to_quantized") and f"{name}.scales" in weights):
            return False
        in_dims = layer.weight.shape[-1]
        return {
            "group_size": in_dims // weights[f"{name}.scales"].shape[-1],
            "bits": weights[f"{name}.weight"].shape[-1] * 32 // in_dims,
            "mode": quantization.get("mode", "affine"),
        }

    if quantization is not None:
        nn.quantize(model, class_predicate = stored)
    if splitter.output_model_type == "mistral5_mtp":
        from .loader import _match_mistral5_expert_formats

        weights = _match_mistral5_expert_formats(model, weights)
    model.load_weights(list(weights.items()), strict = True)
    from mlx_vlm.speculative.drafters import DRAFTER_KIND_BY_MODEL_TYPE

    if DRAFTER_KIND_BY_MODEL_TYPE.get(splitter.output_model_type) == "dflash":
        return _built(ContextDrafter, model, target, lazy = lazy, fast_verify = fast_verify, **kwargs)
    if (quantization is None and splitter.output_model_type == "qwen4_exp_mtp" and target is not None
            and any(key.endswith(".scales") for key, _ in tree_flatten(target.parameters()))):
        kwargs.setdefault("quantize", True)
    drafter = _head_drafter(model, target, lazy = lazy, fast_verify = fast_verify, **kwargs)
    if isinstance(drafter, (MTPDrafter, _Qwen4HeadDrafter)):
        drafter._native_mtp = True
    if isinstance(drafter, _Qwen4HeadDrafter):
        drafter.reply_local_doubt = True
    return drafter
