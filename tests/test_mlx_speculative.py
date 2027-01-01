# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth

import itertools
import random
import sys
from collections import Counter, deque
from contextlib import nullcontext
from math import prod
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("mlx.core")
from unsloth_zoo.mlx import inference as I, speculative as S
from unsloth_zoo.mlx.speculative import (
    SizedTreeBudget,
    TreeCalibration,
    DraftController, NgramProposer, RoundPlan, RowPlan, RowState, SpeculativeEngine, _Calibration, _CycleCosts, _Ema, _bucket, _upper,
)


@pytest.fixture(autouse = True)
def _simulated_attention_tree_imports(request, monkeypatch):
    from mlx_simulation import mlx_is_simulated

    if not mlx_is_simulated():
        return
    # By what a test calls, not by its name: a new test that builds an engine is covered too.
    called = request.function.__code__.co_names
    if "_bare_engine" in called:
        monkeypatch.setattr(S.mx, "stream", nullcontext)
    # The simulation hides this package so that nothing reports the engine as available; these tests build one anyway.
    if "_attention_steps" in called or request.node.name.startswith("test_attention_"):
        common = SimpleNamespace(DECODE_BLOCK_SIZE = 8, generation_stream = None, verify_forward = None)
        monkeypatch.setitem(sys.modules, "mlx_vlm.speculative", SimpleNamespace(common = common))
        monkeypatch.setitem(sys.modules, "mlx_vlm.speculative.common", common)
        monkeypatch.setattr(S.mx, "stream", nullcontext)
        monkeypatch.setattr(SpeculativeEngine, "_tree_round", lambda *_: pytest.skip("a tree round needs real mlx arrays and Metal"))


@pytest.mark.parametrize("entrypoint", ["engine", "batch"])
def test_quantized_decode_keeps_each_rows_padding_mask(entrypoint, monkeypatch):
    import mlx.core as mx
    from mlx_vlm.models import cache as caches
    from mlx_vlm.models.qwen3_5 import language
    from unsloth_zoo.mlx import generate, speculative

    # The mask is computed from real mlx-vlm caches; tests/mlx_simulation only stubs these classes.
    if not all(isinstance(getattr(caches, name, None), type) for name in ("BatchQuantizedKVCache", "BatchKVCache")):
        pytest.skip("needs real mlx-vlm batch caches; tests/mlx_simulation only stubs them")
    original = getattr(language, "_create_qwen3_5_attention_mask", None)
    if original is None:
        pytest.skip("mlx-vlm has no affected Qwen3.5 mask fast path")
    while getattr(original, "_unsloth_quantized_padding", False):
        original = original.__wrapped__
    monkeypatch.setattr(language, "_create_qwen3_5_attention_mask", original)
    def install():
        if entrypoint == "engine":
            return speculative._language_call("qwen3_5")
        return generate._resolve_vlm_batch_module()
    install()
    wrapped = language._create_qwen3_5_attention_mask
    install()
    assert language._create_qwen3_5_attention_mask is wrapped

    quantized = caches.BatchQuantizedKVCache([0, 2])
    keys = mx.ones((2, 1, 4, 64))
    quantized.update_and_fetch(keys, keys)
    hidden = mx.zeros((2, 1, 128))
    mask = language._create_qwen3_5_attention_mask(hidden, quantized)
    assert isinstance(mask, mx.array)
    assert mask.tolist() == [[[[True] * 5]], [[[False, False, True, True, True]]]]

    dense = caches.BatchKVCache([0, 2])
    dense.update_and_fetch(keys, keys)
    assert language._create_qwen3_5_attention_mask(hidden, dense) == original(hidden, dense)


def test_ngram_prefers_longer_then_newer_match():
    prompt = [9, 1, 2, 3, 4, 50, 7, 1, 2, 3, 4, 60, 8, 1, 2, 3, 4, 70]
    proposer = NgramProposer(prompt, min_ngram = 4)
    assert proposer.propose([5, 1, 2, 3, 4], 2) == [70]
    assert proposer.propose([7, 1, 2, 3, 4], 3) == [60, 8, 1]
    assert proposer.propose([2, 3, 4], 3) == []
    assert proposer.propose([7, 1, 2, 3, 4], 0) == []
    assert NgramProposer([1, 2, 3, 4], min_ngram = 4).propose([1, 2, 3, 4], 5) == []
    assert NgramProposer([]).propose([1, 2, 3, 4], 1) == []
    collisions = [9, -1, 50, 7, -1, 60, 8, -2, 70]
    assert hash((-1,)) == hash((-2,))
    for bound, token in ((1, 60), (0, 50), (-1, 60)):
        proposer = NgramProposer(collisions, min_ngram = 1, max_candidates = bound)
        assert proposer.propose([9, -1], 1) == [token]


class _Machine:
    """Synthetic costs: batching a plain step is nearly free, verify width costs per row."""

    def __init__(self, *, step = 1.0, draft_slope = 0.2, verify_slope = 0.03, overhead = 1.2):
        self.step, self.draft_slope, self.verify_slope, self.overhead = step, draft_slope, verify_slope, overhead

    def plain(self, batch):
        return self.step * (1 + 0.15 * (batch - 1))

    def verify(self, batch, width):
        return self.plain(batch) * self.overhead + self.step * self.verify_slope * (width - 1) * batch

    def draft(self, depth):
        return self.step * self.draft_slope * depth


def _run(controller, machine, rows, *, rounds, seed = 0, states = None, report = None, copies = 12):
    """``rows``: per row (draft rates, copy rate or None). Returns the choice emitting most recent tokens."""
    rng = random.Random(seed)
    states = states if states is not None else []
    states[:] = [
        RowState(controller.new_reply(), can_draft = bool(draft), copy_available = copies if copy else 0)
        for draft, copy in rows
    ]
    chosen, emitted_total, seconds_total = [], 0, 0.0
    for index in range(rounds):
        plan = controller.plan(states)
        if plan.kind == "plain":
            seconds, emitted, choice = machine.plain(len(rows)) * plan.length, plan.length * len(rows), "plain"
            controller.record_plain(states, plan.length, seconds, machine.plain(len(rows)))
        else:
            accepted, drafting = [], 0.0
            for row, (draft, copy) in zip(plan.rows, rows):
                rates = draft if row.source == "draft" else [copy or 0.0] * row.length
                count = 0
                while count < row.length and rng.random() < rates[count]:
                    count += 1
                accepted.append(count)
                if row.source == "draft":
                    drafting += machine.draft(row.length)
            # A fused round overlaps drafting with building the verify; a split one does not.
            seconds = machine.verify(len(rows), plan.width) + drafting * (1.0 if plan.split else 0.8)
            controller.record_round(plan, states, accepted, seconds = seconds, draft_seconds = drafting)
            emitted, choice = sum(accepted) + len(rows), tuple((row.source, row.length) for row in plan.rows)
        if index >= rounds // 2:
            emitted_total, seconds_total = emitted_total + emitted, seconds_total + seconds
        chosen.append((choice, emitted))
    if report is not None:
        report["rate"], report["choices"] = emitted_total / seconds_total, {choice for choice, _ in chosen}
    return sum((Counter({choice: emitted}) for choice, emitted in chosen[-200:]), Counter()).most_common(1)[0][0]


def _throughput(choice, draft, machine):
    if choice == "plain":
        return 1.0 / machine.plain(1)
    ((_, depth),) = choice
    expected = sum(prod(draft[:k]) for k in range(depth + 1))
    return expected / (machine.verify(1, depth + 1) + machine.draft(depth))


@pytest.mark.parametrize(
    "draft, slope",
    [([0.9, 0.7, 0.3, 0.2], 0.2), ([0.95, 0.9, 0.85, 0.8], 0.1), ([0.3, 0.2, 0.1, 0.1], 0.6)],
)
def test_controller_finds_best_depth_including_plain(draft, slope):
    machine = _Machine(draft_slope = slope)
    best = max(["plain"] + [(("draft", d),) for d in range(1, 5)], key = lambda c: _throughput(c, draft, machine))
    for seed in range(3):
        choice = _run(DraftController(max_depth = 4, can_copy = False), machine, [(draft, None)],
                      rounds = 1500, seed = seed, report = (report := {}))
        assert _throughput(choice, draft, machine) >= 0.95 * _throughput(best, draft, machine)
        assert report["rate"] >= 0.9 * _throughput(best, draft, machine)


def _deepening_engine(controller, temperature = 0):
    engine = object.__new__(SpeculativeEngine)
    engine._exact, engine.controller, engine._extension_streak = True, controller, True
    engine.drafter = SimpleNamespace(trained_depth = 7, extended_depth = 15, fast_verify = True, extension_serves = lambda row, depth: row.serves)
    engine._rows = [SimpleNamespace(sample = SimpleNamespace(temperature = temperature), processors = [],
                                    draft = SimpleNamespace(serves = True))]
    return engine


def test_deeper_rounds_follow_fully_accepted_blocks_within_the_controllers_limits():
    controller = DraftController(max_depth = 7)
    state = RowState(controller.new_reply(), remaining = 512)
    base = RoundPlan("round", rows = (RowPlan("draft", 7),))
    engine = _deepening_engine(controller)
    for accepted in (7, 7, 7, 6):
        controller.record_round(base, [state], [accepted], seconds = 1)
        engine._observe_extension(base, [state], [accepted])
    assert engine._extend(base, [state]) is base
    engine._observe_extension(base, [state], [7])
    wide = engine._extend(base, [state])
    assert (controller.max_depth, wide.width, wide.controller_depth) == (7, 16, 7)
    before = state.stats.tokens
    controller.record_round(wide, [state], [12], seconds = 1)
    assert state.stats.tokens == before + 13 and 16 not in controller.verify_cost.get(1, {})
    engine._observe_extension(wide, [state], [12])
    assert engine._extend(base, [state]).width == 16
    engine._observe_extension(wide, [state], [3])
    assert engine._extend(base, [state]) is base
    engine._observe_extension(RoundPlan("round", rows = (RowPlan("copy", 12),)), [state], [9])
    assert engine._extend(base, [state]) is base

    engine._extension_streak = True
    split = replace(base, split = True)
    assert engine._extend(split, [state]) is split
    budget = replace(base, split = True, trim = True)
    deep_budget = engine._extend(budget, [state])
    assert deep_budget.width == 16 and deep_budget.controller_depth == 7 and not deep_budget.trim
    assert engine._extend(base, [replace(state, remaining = 10)]).width == 10
    assert _deepening_engine(DraftController(max_depth = 7, max_copy = 10))._extend(base, [state]).width == 11
    assert _deepening_engine(DraftController(max_depth = 7, fixed_depth = True))._extend(base, [state]) is base
    assert _deepening_engine(controller, temperature = 0.7)._extend(base, [state]) is base
    for refusal in ("_exact", "rows", "processors", "probe", "producer"):
        refused = _deepening_engine(controller)
        if refusal == "_exact":
            refused._exact = False
        elif refusal == "rows":
            refused._rows = refused._rows * 2
        elif refusal == "processors":
            refused._rows[0].processors = [object()]
        elif refusal == "producer":
            refused._rows[0].draft.serves = False
        else:
            refused.controller = DraftController(max_depth = 7)
            refused.controller._reference = 1.0
        assert refused._extend(base, [state]) is base, refusal
    poor = RowState(controller.new_reply(), remaining = 512)
    for _ in range(32):
        controller.record_round(base, [poor], [0], seconds = 1)
    assert engine._extend(base, [poor]) is base
    cold = RowState(controller.new_reply(), remaining = 512)
    for rate in cold.stats.draft:
        rate.value = 0.95
    cold.stats.draft_seen[:] = [True] * 7
    assert engine._extend(base, [cold]) is base
    engine._extension_streak = True
    engine._rows[0].draft.serves = False
    engine._observe_extension(base, [state], [7])
    assert not engine._extension_streak


def test_copy_candidates_scale_their_width_prior_to_served_steps():
    controller = DraftController(max_depth = 7)
    controller.copy_profile = {8: 0.01, 12: 1.0}
    controller.plain_cost[1] = _Ema(0.01, 2)
    controller.verify_cost[1] = {8: _Ema(0.01, 2)}
    controller.draft_cost[7] = _Ema(0.002, 2)
    state = RowState(controller.new_reply(), copy_available = 11)
    assert controller._round_at(12, [state]).rows == (RowPlan("draft", 7),)
    state.can_draft = False
    assert controller._round_at(12, [state]).rows == (RowPlan("copy", 11),)
    assert controller.round_seconds(controller._round_at(12, [state]), [state]) == 1.0
    controller.verify_cost[1][8] = _Ema(0.02, 2)
    assert controller._copy_seconds(1, 12) == 2.0
    controller.verify_cost[1][12] = _Ema(0.03, 2)
    assert controller._copy_seconds(1, 12) == 0.03


def test_controller_prefers_plain_decoding_over_width_one_rounds():
    # Depth 1 beats a one-token round (1.2 + 0.3) but loses to pipelined decoding.
    machine = _Machine(step = 0.02, draft_slope = 0.3, overhead = 1.2)
    controller = DraftController(max_depth = 1, can_copy = False)
    state = [RowState(controller.new_reply())]
    controller.record_round(controller.plan(state), state, [0], seconds = 0.03, draft_seconds = 0.006)
    assert controller.plan(state).kind == "plain"
    assert _run(controller, machine, [([0.45], None)], rounds = 800) == "plain"
    hopeless, states = DraftController(max_depth = 1, can_copy = False), []
    _run(hopeless, machine, [([0.05], None)], rounds = 300, states = states)
    assert hopeless.plan(states).length == hopeless.max_window


def test_a_round_must_clearly_beat_plain_decoding_at_its_running_step():
    for margin, choice in ((1.0, (("draft", 1),)), (1.05, "plain")):
        assert _run(controller := DraftController(max_depth = 1, can_copy = False, plain_margin = margin), _Machine(draft_slope = 0.8), [([1.0], None)], rounds = 800) == choice
    for window in ((8, 80.0, 2.0), (1, 9.0)):
        controller.record_plain([RowState(controller.new_reply())], *window)
    assert controller.plain_cost[1].value == pytest.approx(1.0 + controller.cost_alpha)
    assert (cold := DraftController(max_depth = 1, can_copy = False)).record_plain([RowState(cold.new_reply())], 1, 9.0) is None and not cold.plain_cost and (short := DraftController(max_depth = 0, can_copy = False, min_window = 1)).plan([RowState(short.new_reply())]).length == 3


def test_controller_follows_cost_drift():
    draft = [0.9, 0.7, 0.4, 0.2]
    controller = DraftController(max_depth = 4, can_copy = False)
    ((source, depth),) = _run(controller, _Machine(draft_slope = 0.05), [(draft, None)], rounds = 800)
    assert source == "draft" and depth >= 2
    assert _run(controller, _Machine(draft_slope = 0.9), [(draft, None)], rounds = 1500, seed = 1) == "plain"


def test_reply_local_doubt_uses_current_samples_and_measured_prices():
    c = DraftController(max_depth = 2)
    c.reply_local_doubt, c._next_probe = True, float("inf")
    c.draft_acceptance[:] = [_Ema(0.45, 10_000), _Ema(0.60, 10_000)]
    c.verify_cost[1] = {2: _Ema(0.018, 2), 3: _Ema(0.020, 2)}
    c.draft_cost = {1: _Ema(0.002, 2), 2: _Ema(0.003, 2)}
    c.record_plain([RowState(c.new_reply())], 256, 3.2768, 0.0128)
    row, plain = RowState(c.new_reply()), RoundPlan("plain", 8)
    plans = [plain, RoundPlan("round", rows = (RowPlan("draft", 2),))]
    assert c._choose(plans, [row], 1)[0] == plans[1]
    c.record_plain([row], 256, 3.2768, 0.0128)
    c._current, c._reference = None, c.score(plain, [row])
    c.record_round(plans[1], [row], [0], seconds = 0.023, first_use = True)
    assert c._choose(plans, [row], 1)[0] == plain
    for accepted in (2, 0, 0, 0):
        c.record_round(plans[1], [row], [accepted], seconds = 0.023, first_use = True)
    assert c._choose(plans, [row], 1)[0] == plans[1]
    first, second = (_upper(row.stats.draft_rate(i), n, 2) for i, n in enumerate((5, 1)))
    assert c.score(plans[1], [row], optimism = 2) == pytest.approx((1 + first + first * second) / 0.023)
    batch, plan = [row, RowState(c.new_reply())], replace(plans[1], rows = plans[1].rows * 2)
    expected = sum(state.stats.expected(plans[1].rows[0], 2) for state in batch)
    assert c.score(plan, batch, optimism = 2) == pytest.approx(expected / c.round_seconds(plan, batch))


def test_controller_copies_only_while_copies_hold():
    machine = _Machine(draft_slope = 0.3)
    ((source, length),) = _run(DraftController(max_depth = 2, max_copy = 12), machine, [([0.6, 0.3], 0.97)], rounds = 1500)
    assert source == "copy" and length >= 8
    poor, states = DraftController(max_depth = 2, max_copy = 12), []
    choice = _run(poor, machine, [([0.6, 0.3], 0.05)], rounds = 1500, states = states)
    assert choice == "plain" or choice[0][0] != "copy"
    assert poor.copy_acceptance.value < 0.3
    assert states[0].stats.backoff["copy"] > poor._base_backoff


def test_controller_prefers_free_copy_over_costlier_drafter():
    machine = _Machine(draft_slope = 0.8)
    choice = _run(DraftController(max_depth = 4, max_copy = 12), machine, [([0.85] * 4, 0.8)], rounds = 1500)
    assert choice != "plain" and choice[0][0] == "copy"


def test_controller_drafts_alone_but_not_in_a_wide_batch():
    machine = _Machine(draft_slope = 0.1, verify_slope = 0.12)
    controller = DraftController(max_depth = 3, can_copy = False)
    alone = _run(controller, machine, [([0.8, 0.6, 0.4], None)], rounds = 1000)
    assert alone == (("draft", 2),)
    assert _run(controller, machine, [([0.8, 0.6, 0.4], None)] * 8, rounds = 1000, seed = 1) == "plain"
    assert _run(fixed := DraftController(max_depth = 3, can_copy = False, fixed_depth = True), machine, [([0.8, 0.6, 0.4], None)] * 8, rounds = 1000, seed = 1, report = (report := {})) == (("draft", 3),) * 8 and "plain" not in report["choices"]
    assert _run(DraftController(max_depth = 3, fixed_depth = True), machine, [([0.8, 0.6, 0.4], 0.95), ([0.8, 0.6, 0.4], None), ([0.8, 0.6, 0.4], 0.1)], rounds = 200) == (("copy", 12), ("draft", 3), ("draft", 3))
    assert [controller.plain_cost[b].value for b in (1, 8)] == pytest.approx([machine.plain(1), machine.plain(8)])


def test_folded_replay_is_not_learned_as_a_free_separately_timed_replay():
    controller = DraftController(max_depth = 2, can_copy = False)
    plan = RoundPlan("round", rows = (RowPlan("draft", 2),), split = True)
    state = RowState(controller.new_reply(), catch_up = 2)
    controller.record_round(plan, [state], [1], seconds = 1.0, draft_seconds = 0.3)
    assert controller.catch_up_cost.value is None
    state.catch_up = 12
    controller.record_round(plan, [state], [1], seconds = 1.0, draft_seconds = 0.3, catch_up_seconds = 0.6)
    assert controller.catch_up_cost.value == pytest.approx(0.05)
    state.catch_up = 2
    controller.record_round(plan, [state], [1], seconds = 1.0, draft_seconds = 0.3)
    assert controller.catch_up_cost.value == pytest.approx(0.05)


def test_folded_replay_does_not_keep_calibrated_drafts_in_split_mode():
    controller = DraftController(max_depth = 2, can_copy = False, split_every = 1000)
    states = []
    _run(controller, _Machine(draft_slope = 0.01, verify_slope = 0.01), [([1.0, 1.0], None)],
         rounds = 100, states = states)
    controller._since_split = 0
    assert controller.plan(states).kind == "round"
    assert not controller.plan(states).split
    states[0].catch_up = 2
    states[0].folded_replay = True
    assert not controller.plan(states).split
    assert controller.catch_up_cost.value is None
    states[0].catch_up = 12
    states[0].folded_replay = False
    assert controller.plan(states).split


def test_folded_replay_is_included_in_drafting_cost_only_once():
    controller = DraftController(max_depth = 2, can_copy = False)
    state = RowState(controller.new_reply(), catch_up = 2)
    state.folded_replay = True
    plan = RoundPlan("round", rows = (RowPlan("draft", 2),), split = True)
    for _ in range(2):
        controller.record_round(plan, [state], [2], seconds = 1.0, draft_seconds = 0.3)
    assert controller.round_seconds(plan, [state]) == pytest.approx(1.0)


@pytest.mark.parametrize("backlogs", [(6,), (6, 1)])
@pytest.mark.parametrize("samples", [((5, 0.012), (5, 0.012)), ((5, 0.012), (2, 0.006)),
                                    ((2, 0.006), (5, 0.012)), ((2, 0.006), (2, 0.006), (5, 0.012))])
def test_a_folded_draft_sample_does_not_bill_replay_twice_after_a_backlog(backlogs, samples):
    controller = DraftController(max_depth = 4, can_copy = False)
    state = RowState(controller.new_reply(), catch_up = 5, folded_replay = True)
    controller.catch_up_cost.update_time(0.002, controller.cost_alpha)
    plan = RoundPlan("round", rows = (RowPlan("draft", 4),), split = True)
    for pairs, duration in samples:
        state.catch_up = pairs
        controller.record_round(plan, [state], [4], seconds = 0.008 + duration, draft_seconds = duration)
    assert controller.round_seconds(plan, [state]) == pytest.approx(0.010 + 0.002 * state.catch_up)
    states = [RowState(controller.new_reply(), catch_up = n, folded_replay = n <= 5) for n in backlogs]
    plan = RoundPlan("round", rows = tuple(RowPlan("draft", 4) for _ in states), split = True)
    controller.verify_cost[len(states)] = {5: _Ema(0.008 * len(states))}
    expected = 0.010 * len(states) + 0.002 * sum(backlogs)
    assert controller.round_seconds(plan, states) == pytest.approx(expected)
    if len(states) == 1:
        controller._warmup.clear()
        controller.plain_cost[1] = _Ema(0.006, 2)
        controller._credit = 0
        states[0].stats.draft = [_Ema(1.0, 100) for _ in range(4)]
        states[0].stats.draft_seen = [True] * 4
        states[0].stats.probe_at["draft"] = states[0].stats.tokens + 1000
        assert controller.plan(states).kind == "round"


def test_folded_replay_does_not_make_a_profitable_draft_lose_to_plain():
    controller = DraftController(max_depth = 1, can_copy = False)
    states = []
    _run(controller, _Machine(draft_slope = 0.3, verify_slope = 0, overhead = 0.7), [([0.2], None)],
         rounds = 500, states = states)
    controller._credit = 0
    states[0].stats.probe_at["draft"] = states[0].stats.tokens + 1000
    assert controller.plan(states).kind == "round"
    states[0].catch_up, states[0].folded_replay = 2, True
    assert controller.plan(states).kind == "round"


def test_a_long_prompt_priming_is_charged_once_per_reply_not_per_round():
    controller = DraftController(max_depth = 1, can_copy = False)
    states = []
    _run(controller, _Machine(draft_slope = 0.3, verify_slope = 0, overhead = 0.7), [([0.2], None)],
         rounds = 500, states = states)
    controller._credit = 0
    state = states[0]
    state.stats.probe_at["draft"] = state.stats.tokens + 1000
    state.catch_up, state.folded_replay, state.priming = 4096, False, 4096
    for timed in (False, True):
        controller.catch_up_cost = _Ema()
        if timed:
            controller.catch_up_cost.update_time(controller._plain_step(1) / 100, 1.0)
        state.remaining = 256
        assert controller.plan(states).kind == "round"
        state.remaining = 2
        assert controller.plan(states).kind == "plain"
    per_pair, state.remaining, state.priming = controller.catch_up_cost.value, 256, 4000
    plan = RoundPlan("round", rows = (RowPlan("draft", 1),), split = True)
    share = 96 * per_pair + 4000 * per_pair * state.stats.expected(plan.rows[0]) / 256
    full = controller.round_seconds(plan, [state])
    assert controller.round_seconds(plan, [state], expected = state.stats.expected(plan.rows[0])) == pytest.approx(full - 4096 * per_pair + share)
    hopeful = state.stats.expected(plan.rows[0], 1.0)
    assert controller.score(plan, [state], optimism = 1.0) == hopeful / controller.round_seconds(plan, [state], expected = hopeful)
    controller._probe, controller._probe_left, controller._credit = controller._identity(plan, 1), 2, 0.0
    assert controller._choose([RoundPlan("plain", 1), plan], [state], 1)[1] is False
    pair = RoundPlan("round", rows = (RowPlan("draft", 1), RowPlan()), split = True)
    controller._probe, controller._probe_left = controller._identity(pair, _bucket(2)), 2
    assert controller._choose([RoundPlan("plain", 1), pair], [state, RowState(state.stats)], _bucket(2))[1] is True
    assert controller._regret(plan, RoundPlan("plain", 1), [state]) == pytest.approx(
        full - state.stats.expected(plan.rows[0]) * controller._plain_step(1))
    state.priming = 0
    assert controller.round_seconds(plan, [state], expected = state.stats.expected(plan.rows[0])) == full
    state.priming = 4000
    lone = RoundPlan("round", rows = (RowPlan("draft", 1), RowPlan()), split = True)
    other = RowState(state.stats, remaining = 256)
    assert controller.round_seconds(lone, [state, other], expected = 3.0) == controller.round_seconds(lone, [state, other])
    assert controller.score(lone, [state, other]) == controller.score(lone, [state, other], planning = False)
    assert controller._replay_seconds(4096, [state, other], 3.0) == 4096 * per_pair
    state.remaining = 2
    assert controller.round_seconds(plan, [state], expected = state.stats.expected(plan.rows[0])) == full
    rows = [SimpleNamespace(state = RowState(controller.new_reply()), remaining = 256, speculates = False,
                            draft = SimpleNamespace(ready = True, pending_pairs = 4096, prefix = prefix))
            for prefix in (SimpleNamespace(tokens = [0] * 4000), None)]
    engine = _bare_engine(SpeculativeEngine, _rows = rows, controller = controller)
    assert [row.priming for row in engine._states()] == [4000, 0]


def test_a_priming_draft_competes_with_a_copy_at_its_share():
    controller = DraftController(max_depth = 1)
    states = []
    _run(controller, _Machine(draft_slope = 0.3, verify_slope = 0, overhead = 0.7), [([0.9], None)], rounds = 500, states = states)
    controller.catch_up_cost.update_time(controller._plain_step(1) / 100, 1.0)
    state = states[0]
    state.catch_up, state.folded_replay, state.priming, state.remaining, state.copy_available = 4096, False, 4096, 256, 1
    state.stats.copy = _Ema(0.0)
    assert [row.source for row in controller._round_at(2, [state]).rows] == ["draft"]


@pytest.mark.parametrize("backlogs", [(10,), (10, 2)])
def test_synchronous_replay_is_not_credited_as_overlapped_drafting(backlogs):
    controller = DraftController(max_depth = 2, can_copy = False)
    states = [RowState(controller.new_reply(), catch_up = count) for count in backlogs]
    for state in states:
        state.folded_replay = state.catch_up <= controller.max_depth + 1
    plan = RoundPlan("round", rows = tuple(RowPlan("draft", 2) for _ in states), split = True)
    replay, drafting = sum(backlogs) * 0.1, len(states) * 0.3
    seconds = 0.7 + replay + drafting
    for _ in range(2):
        controller.record_round(plan, states, [2] * len(states), seconds = seconds,
                                draft_seconds = drafting, catch_up_seconds = replay)
    assert controller.round_seconds(plan, states) == pytest.approx(seconds)
    fused = replace(plan, split = False)
    controller.record_round(fused, states, [2] * len(states), seconds = seconds, catch_up_seconds = replay)
    assert controller.round_seconds(fused, states) == pytest.approx(seconds)


def test_a_draft_probe_shrinks_to_the_deepest_depth_the_credit_affords():
    controller = DraftController(max_depth = 8, can_copy = False)
    _run(controller, _Machine(draft_slope = 0.3, verify_slope = 0.3, overhead = 1.7), [([0.5, 0.2] + [0.1] * 6, None)], rounds = 400)
    controller._credit = 1.5
    assert controller.plan([RowState(controller.new_reply())]).rows == (RowPlan("draft", 2),)


def test_fused_rounds_learn_how_much_drafting_they_hide():
    controller = DraftController(max_depth = 2, can_copy = False, split_every = 4)
    state = [RowState(controller.new_reply())]
    plan = RoundPlan("round", rows = (RowPlan("draft", 2),), split = True)
    controller.record_round(plan, state, [1], seconds = 1.5, draft_seconds = 0.5)
    fused = RoundPlan("round", rows = (RowPlan("draft", 2),))
    for _ in range(40):
        controller.record_round(fused, state, [1], seconds = 1.2)
    assert (controller.verify_cost[1][3].value, controller.draft_cost[2].value) == pytest.approx((1.0, 0.5))
    assert controller.round_seconds(fused, state) == pytest.approx(1.2, rel = 0.01)
    assert controller._split_due(fused).split
    controller.record_round(fused, state, [1], seconds = 1.9, catch_up_seconds = 0.7)
    assert controller.round_seconds(fused, state) == pytest.approx(1.2, rel = 0.01)


def test_a_round_running_first_use_work_updates_no_cost_and_is_measured_again():
    controller = DraftController(max_depth = 2, can_copy = False)
    state = [RowState(controller.new_reply())]
    plan = controller.plan(state)
    controller.record_round(plan, state, [1], seconds = 9.0, draft_seconds = 3.0, first_use = True)
    controller.record_round(RoundPlan("round", rows = (RowPlan("draft", 2),)), state, [1], seconds = 9.0, first_use = True)
    assert controller.verify_cost == {} and controller.draft_cost[2].value is None and controller.hidden_drafting == {}
    assert controller.draft_acceptance[0].count == 3 and controller.steps == 4 and controller._measured_at == {}
    assert controller.plan(state) == plan and plan.split
    controller.record_round(plan, state, [1], seconds = 1.5, draft_seconds = 0.5)
    assert (controller.verify_cost[1][3].value, controller.draft_cost[2].value) == pytest.approx((1.0, 0.5))
    assert controller._measured_at == {(1, "round", 3): 6}


def test_a_first_use_spike_at_each_width_does_not_pin_a_shallow_width():
    # 27B 4-bit on flat verify kernels, in plain steps: each width's first block from 3 rows on pays a 7x compile.
    table, seen, draft = [1.19, 1.29, 1.48, 1.51, 1.53, 1.62, 1.71], set(), [0.85] * 7
    machine = _Machine()
    machine.draft = lambda depth: 0.19
    machine.verify = lambda batch, width: table[width - 2] * (1.0 if width < 3 or width in seen or seen.add(width) else 7.0)
    choice = _run(DraftController(max_depth = 7, can_copy = False), machine, [(draft, None)], rounds = 800, report = (report := {}))
    deepest = sum(prod(draft[:k]) for k in range(8)) / (table[-1] + 0.19)
    assert choice[0][1] >= 6 and report["rate"] >= 0.93 * deepest


def test_timings_resist_one_off_work():
    # The first two keep the faster; later, 100 counts as 2 and 0.1 in full.
    for samples, value in (((5.0, 1.0, 100.0), 4 / 3), ((1.0, 5.0), 1.0), ((1.0, 1.0, 0.1), 0.7)):
        timing = _Ema()
        for sample in samples:
            timing.update_time(sample, 0.2)
        assert (timing.value, timing.count) == pytest.approx((value, len(samples)))
    controller = DraftController(max_depth = 7, can_copy = False)
    controller.verify_cost[1] = {2: _Ema(1.0, 2), 4: _Ema(1.2, 2), 6: _Ema(9.0), 8: _Ema(1.5)}
    assert [value for _, value in controller._measured(controller.verify_cost[1])] == pytest.approx([1.0, 1.2, 1.4, 1.5])
    controller.draft_cost.update({1: _Ema(0.2, 2), 3: _Ema(0.2), 7: _Ema(0.2, 2)})
    rows = [RowState(controller.new_reply())]
    assert [controller._measured_parts(RoundPlan("round", rows = (RowPlan("draft", depth),)), rows) for depth in (1, 3, 7)] == [True, False, False]


def test_a_trimmed_round_verifies_the_width_its_drafts_pay_for(monkeypatch):
    # One import for every name (see test_a_sized_budget_yields_while_its_trees_emit_slower_than_plain_steps).
    from unsloth_zoo.mlx.speculative import (
        ContextDrafter, ContextRow, DraftController, RoundPlan, RowPlan, RowState, SpeculativeEngine, _CycleCosts, _Ema, mx,
    )
    controller = DraftController(max_depth = 7, can_copy = False, full_every = 4)
    def costs(values):
        curve = controller.cycle_cost[1] = _CycleCosts()
        for width, seconds in values:  # twice: a width counts once observed twice
            curve.observe(width, seconds)
            curve.observe(width, seconds)
    costs([(w, 1.0 + 0.5 * (w - 1)) for w in range(1, 9)])
    rows, plan = [RowState(controller.new_reply())], RoundPlan("round", rows = (RowPlan("draft", 7),), split = True, trim = True)
    width = lambda confidence: controller.trim(plan, rows, [confidence]).width
    # A doubtful third draft ends the verify before it, confident drafts all verify, doubtful ones keep one; the fourth is a full round.
    assert [width([0.99, 0.99, 0.2] + [0.99] * 4), width([0.99] * 7), width([0.2] * 7), width([0.2] * 7)] == [3, 8, 1, 8]
    costs([(w, 1.0) for w in range(1, 9)])
    assert width([0.2] * 7) == 8
    # Accounted, the verified positions calibrate, and the drafting is that of the block drafted, not of the rows verified.
    controller.record_round(RoundPlan("round", rows = (RowPlan("draft", 3),), split = True, trim = True), rows, [3], seconds = 2.0,
                            draft_seconds = 0.4, confidences = [[0.9] * 7])
    assert [len(records) for records in controller.calibration._records] == [1, 1, 1, 0, 0, 0, 0]
    assert controller.draft_cost[7].value == pytest.approx(0.4) and controller.draft_cost[3].value is None
    # So is a row's that had no confidences; the fused rounds' hidden drafting is no discount for a round that waited for it.
    controller.record_round(RoundPlan("round", rows = (RowPlan("draft", 3),), split = True, trim = True), rows, [3], seconds = 2.0,
                            draft_seconds = 0.6, confidences = [None])
    assert controller.draft_cost[7].count == 2 and controller.draft_cost[3].value is None
    costs([(w, 5.0 + 0.1 * (w - 1)) for w in range(1, 9)])
    assert width([0.99, 0.6] + [0.2] * 5) == 4
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("the engine round below needs real mlx streams and mlx_vlm.speculative; the controller checks above ran")
    c = DraftController(max_depth = 7, max_copy = 12, min_window = 4, probe_every = 2, probe_backoff = 8)
    c.trims, c.cycle_cost[1], s = True, _CycleCosts(), [RowState(c.new_reply(), remaining = 200)]
    [c.cycle_cost[1].observe(w, 0.02 + 0.002 * w) for w in range(2, 9) for _ in range(2)]
    assert c.plan(s).kind == "plain" and [c.record_plain(s, 4, 0.058, 0.0145) for _ in range(2)]
    c.verify_cost.update({1: {w: _Ema(0.02 + 0.002 * w, 5) for w in range(2, 9)}, 2: {11: _Ema(0.04, 5)}})
    c.draft_cost[7], c.steps, c._next_probe, c._credit, c._measured_at[(1, "plain")] = _Ema(0.005, 5), 100.0, 0.0, 1.0, 100.0
    assert [(c.__dict__.update(_probe = p, _probe_left = 2 if p else 0) or (c.plan(s), c._probe_left)) for p in (None, (1, "round", 4))] == [(RoundPlan("round", rows = (RowPlan("draft", 7),), split = True, trim = True), 0)] * 2
    s2, mixed = [RowState(c.new_reply(), remaining = 200), RowState(c.new_reply(), copy_available = 10, remaining = 200)], RoundPlan("round", rows = (RowPlan("draft", 3), RowPlan("copy", 10)), split = True)
    assert c._row_seconds(mixed.rows[0], s2[0]) == pytest.approx(0.005) and c.round_seconds(mixed, s2) == pytest.approx(0.045) and c._measured_parts(mixed, s2)
    sizes, committed, drafter = [], [], object.__new__(ContextDrafter)
    drafter.__dict__.update(max_lag = 64, max_depth = 7, trained_depth = 7, extended_depth = 7, _selector = SimpleNamespace(), confidences = True, confidence = [], predraft_rows = 0, _draft = lambda p, ctx, ca, sz, sp, dt: sizes.append(sz) or mx.arange(10, 9 + sz, dtype = mx.int32)[None])
    r = [SimpleNamespace(pending = 1 + i, tokens = [], emitted = 0, finished = False, draft_n = 0, draft_n_accepted = 0, draft = ContextRow([]) if i == 0 else None, proposer = SimpleNamespace(propose = lambda _t, n: list(range(50, 50 + n))), logprobs = lambda l, *_a: l, draw = lambda l, _e, t = tgt: (mx.array(t[: l.shape[0]], mx.int32), None), take = lambda tk, _sc: list(tk)) for i, tgt in enumerate(([10, 11, 12, 99], [*range(50, 60), 88]))]
    drafter.push(r[0].draft, [1], mx.zeros((1, 4)))
    emitted = _bare_engine(SpeculativeEngine, controller = c, drafter = drafter, _rows = r, _cache = [], _stream = mx.default_stream(mx.default_device()), _verify = lambda x: (mx.zeros((2, x.shape[1], 4)), mx.zeros((2, x.shape[1], 4)), SimpleNamespace(validate = lambda _a: None, commit = committed.append)), _observe_extension = lambda *_a: None, _prepare_next_plan = lambda: None, _time_cycle = lambda *_a: None)._round(mixed, s2)
    c.record_round(RoundPlan("round", rows = (RowPlan("draft", 2), RowPlan("draft", 5)), split = True), s2, [1, 1], seconds = 0.06, draft_seconds = 0.01)
    c.draft_acceptance[:], s[0].stats.draft[:], c.verify_cost[1], c._current, c._next_probe, s[0].stats.probe_at["draft"] = [_Ema(0.1, 50) for _ in range(7)], [_Ema(0.1, 50) for _ in range(7)], {w: _Ema(0.03 + 0.005 * w, 5) for w in range(2, 9)}, (1, "plain"), 1000, s[0].stats.tokens
    c.cycle_cost[1] = _CycleCosts()
    [c.cycle_cost[1].observe(w, 0.03 + 0.005 * w) for w in range(2, 9) for _ in range(2)]
    d2, d7 = (c._regret(RoundPlan("round", rows = (RowPlan("draft", d),)), RoundPlan("plain", 4), s) for d in (2, 7))
    assert sizes == [8, 8] and emitted == [[10, 11, 12, 99], [*range(50, 60), 88]] and [row.draft_n_accepted for row in r] == [3, 10] and committed == [[4, 11]] and c.draft_cost[7].count == 7 and c.draft_cost[3].value is None and c.draft_cost[2].value is None and d2 < (d2 + d7) / 2 < d7 and [(setattr(c, "_credit", cr) or (c.plan(s), dict(c._probing_sources))) for cr in ((d2 + d7) / 2, d7 + 1e-3)] == [(RoundPlan("plain", 4), {}), (RoundPlan("round", rows = (RowPlan("draft", 7),), split = True, trim = True), {0: "draft"})] and [SpeculativeEngine(SimpleNamespace(language_model = SimpleNamespace()), DraftController(max_depth = 3, fixed_depth = f), drafter).controller.draft_depth(2) for f in (False, True)] == [7, 2] and DraftController(max_depth = 7).draft_depth(3) == 3
    waited, done, live = [], SimpleNamespace(finished = True, draft = SimpleNamespace(prefetched = "unread")), SimpleNamespace(finished = False, draft = SimpleNamespace(prefetched = "next", prefetched_confidence = "sure"))
    monkeypatch.setattr(mx, "eval", lambda *arrays: waited.append(arrays))
    for rows, trim in (([done], True), ([done, live], True), ([live, done], True), ([live], False)):
        e = _bare_engine(SpeculativeEngine, controller = SimpleNamespace(trims = True, observe_cycle = lambda *_a: None), _rows = rows)
        e._time_cycle(RoundPlan("round", rows = (RowPlan("draft", 7),), trim = trim), s, [], 0.0, False)
    assert waited == [([], "next", "sure")] * 2


def test_drafter_confidences_are_calibrated_against_acceptance():
    import math
    calibration, rng = _Calibration(3), random.Random(17)
    offsets = [-0.2, -0.8, -1.3]
    probability = lambda p, pos: 1 / (1 + math.exp(-0.55 * math.log(p / (1-p)) - offsets[pos]))
    for _ in range(2400):
        confidence, accepted = [rng.uniform(0.3, 0.999) for _ in offsets], 0
        while accepted < 3 and rng.random() < probability(confidence[accepted], accepted):
            accepted += 1
        calibration.observe(confidence, 3, accepted)
    assert len(set(calibration.beta)) == 1
    for confidence in ([0.4, 0.8, 0.95], [0.95, 0.4, 0.8]):
        survival, expected = 1.0, 1.0
        for pos, p in enumerate(confidence):
            survival *= probability(p, pos)
            expected += survival
        assert calibration.expected(confidence) == pytest.approx(expected, abs = 0.09)
    cold = _Calibration(3)
    for _ in range(8):
        cold.observe([0.99, 0.99, 0.99], 3, 0)
    assert cold.beta[2] == cold.beta[0] < 1.0
    assert cold.alpha[0] < 0 == cold.alpha[1] == cold.alpha[2]
    deep = _Calibration(3, 1)
    for _ in range(8):
        deep.observe([0.99, 0.99, 0.99], 3, 0)
    assert deep.alpha[2] == deep.alpha[1] == deep.alpha[0] < 0  # unreached deep positions take the last reached offset
    assert cold.expected([0.99] * 3) < 2.0
    before = [list(r) for r in cold._records]
    cold.observe([float("nan"), float("inf"), -0.1], 3, 3)
    assert [list(r) for r in cold._records] == before
    assert 1 < cold.expected([float("nan"), 1.0, 0.0]) <= 4
    fresh = _Calibration(2)
    assert fresh.expected([1.1, 0.9]) == pytest.approx(2.33)
    assert fresh.expected([0.9, -0.1]) == pytest.approx(2.53)


def test_parallel_trim_prices_plain_before_sampling_a_new_batch():
    c = DraftController(max_depth = 7)
    c.trims, c.draft_block_depth = True, 7
    rows = [RowState(c.new_reply(), remaining = 128) for _ in range(8)]
    assert c.plan(rows[:1]).trim
    assert c.plan(rows[:2]).kind == "plain"
    c.record_plain(rows[:2], 8, 0.16, step_seconds = 0.02)
    assert c.plan(rows).kind == "plain"
    c.record_plain(rows, 1, 0.03)
    assert c.plan(rows).kind == "plain"
    c.record_plain(rows, 8, 0.24, step_seconds = 0.03)
    assert c.plan(rows[:5]).trim
    assert c.plan(rows[:4]).kind == "plain"
    c.fixed_depth = True
    assert c.plan(rows[:4]).kind == "round"


def test_parallel_trim_charges_calibration_and_defers_new_probes():
    c = DraftController(max_depth = 7, min_window = 4, max_window = 32)
    c.trims, c.draft_block_depth = True, 7
    rows = [RowState(c.new_reply(), remaining = 512) for _ in range(4)]
    c.record_plain(rows, 8, 0.16, 0.02)
    for i in (0, 3):
        batch = rows.copy()
        batch[i] = RowState(c.new_reply(), remaining = 3)
        assert c.plan(batch) == RoundPlan("plain", 3)
    trial = c.plan(rows)
    assert trial.trim
    c.record_round(trial, rows, [0] * 4, seconds = 0.08)
    assert c._parallel_credit == pytest.approx(0.24 * c.explore_fraction / 4 - 0.06)
    assert c._credit == pytest.approx(0.24 * c.explore_fraction)
    assert c._unspeculated == 0
    assert not c._affordable(trial, trial, rows)
    single = RoundPlan("plain", 1)
    assert c._affordable(single, single, rows[:1])
    assert c.plan(rows).trim
    assert c.plan(rows[:2]).kind == "plain"
    c.record_plain(rows[:2], 4, 0.08, 0.02)
    assert c.plan(rows[:2]).trim
    for width in (4, 8):
        for _ in range(2):
            assert c.plan(rows[:2]).trim
            c.observe_cycle(RoundPlan("round", rows = (RowPlan("draft", width - 1),) * 4, trim = True), rows, 0.08)
    assert c.plan(rows[:2]) == RoundPlan("plain", 32)
    c.copy_acceptance = _Ema(0.99, 100)
    copying = [RowState(c.new_reply(), copy_available = 6) for _ in range(2)]
    for state in copying:
        state.stats.tokens = 32
    assert c.interrupts_plain(copying)
    winner = c.plan(copying)
    assert winner.kind == "round" and winner.split and all(row.source == "copy" for row in winner.rows)
    fresh = [RowState(c.new_reply()) for _ in range(2)]
    for state in fresh:
        state.stats.tokens = c.min_window
    assert c.plan(fresh).trim
    c.record_round(winner, copying, [row.length for row in winner.rows], seconds = 0.02)
    repeat = c.plan(copying)
    assert repeat.kind == "round" and all(row.source == "copy" for row in repeat.rows)
    c.verify_cost[2] = {w: _Ema(0.025, 5) for w in range(2, 8)}
    assert c.plan(copying) == RoundPlan("round", rows = (RowPlan("copy", 6),) * 2)
    c.verify_cost[2][7] = _Ema(0.1, 5)
    assert c.plan(copying) == RoundPlan("round", rows = (RowPlan("copy", 5),) * 2)
    c._since_split = c.split_every - 1
    assert c.plan(copying).split
    c._since_split = 0
    for state in copying:
        state.copy_available = 0
    assert c.plan(copying) == RoundPlan("plain", 32)
    sample = RoundPlan("round", rows = (RowPlan("draft", 7),) * 2, trim = True)
    c.observe_cycle(sample, rows[:2], 0.08)
    assert c.plan(rows[:2]).trim
    del c.cycle_cost[2]
    for _ in range(10):
        assert c.plan(rows[:2]).kind == "plain"
        c.record_plain(rows[:2], 32, 0.64, 0.02)
    assert c.plan(rows[:2]).trim
    c._parallel_credit = 0.0
    assert c.plan(rows[:2]).trim
    for state in copying:
        state.copy_available = 6
    assert c.plan(copying).trim
    c.record_plain(rows[:1], 4, 0.08, 0.02)
    c.record_round(c.plan(rows[:1]), rows[:1], [0], seconds = 0.08)
    assert c._parallel_credit == 0.0


@pytest.mark.parametrize("seconds,cycle", [(0.015, 0.09), (0.06, 0.09), (0.06, 1.0)])
def test_parallel_trim_charges_the_completed_calibration_cycle_once(seconds, cycle):
    c = DraftController(max_depth = 7)
    c.trims, c.draft_block_depth = True, 7
    rows = [RowState(c.new_reply()) for _ in range(2)]
    c.record_plain(rows, 8, 0.16, 0.02)
    trial = c.plan(rows)
    charge = min(cycle, c._STALL_RATIO * c.round_seconds(trial, rows)) - 0.02
    c.record_round(trial, rows, [0, 0], seconds = seconds, cycle_seconds = cycle)
    assert c._parallel_credit == pytest.approx((0.16 + seconds) * c.explore_fraction / 2 - charge)


def test_parallel_trim_finishes_a_short_plain_survivor_without_restarting_calibration():
    c = DraftController(max_depth = 7)
    c.trims = True
    rows = [RowState(c.new_reply(), remaining = n) for n in (9, 8)]
    c.record_plain(rows, 8, 0.16, 0.02)
    assert c.plan(rows[:1]).trim
    assert c.plan(rows[1:]) == RoundPlan("plain", 8)
    c.record_plain(rows[1:], 1, 0.02)
    rows[1].remaining = 7
    assert c.plan(rows[1:]) == RoundPlan("plain", 7)
    c.verify_cost[1] = {2: _Ema(0.025, 4)}
    rows[1].stats.copy = _Ema(0.95, 100)
    rows[1].copy_available = 1
    copy = c.plan(rows[1:])
    assert copy.rows == (RowPlan("copy", 1),)
    c.record_round(copy, rows[1:], [1], seconds = 0.025)
    rows[1].copy_available, rows[1].remaining = 0, 5
    assert c.plan(rows[1:]) == RoundPlan("plain", 5)
    assert c.plan([RowState(c.new_reply(), remaining = 8)]).trim
    c.record_round(c.plan(rows[:1]), rows[:1], [0], seconds = 0.03)
    rows[0].remaining = 8
    assert c.plan(rows[:1]).trim


def test_parallel_trim_keeps_a_profitable_round_when_a_reply_joins():
    c = DraftController(max_depth = 7)
    c.trims, c.draft_block_depth = True, 7
    c.draft_acceptance = [_Ema(0.8, 500) for _ in range(7)]
    c.plain_cost[4] = _Ema(0.02, 5)
    c.verify_cost[4] = {w: _Ema(0.02 + 0.004 * w, 5) for w in range(2, 9)}
    c.draft_cost[7] = _Ema(0.002, 5)
    rows = [RowState(c.new_reply()) for _ in range(4)]
    c._parallel_credit = -0.05
    for width in (4, 8):
        for _ in range(2):
            c.observe_cycle(RoundPlan("round", rows = (RowPlan("draft", width - 1),) * 4, trim = True), rows, 0.02 + 0.004 * width)
    for i in (0, 3):
        c.record_plain(rows, 4, 0.08, 0.02)
        rows[i] = RowState(c.new_reply())
        plan = c.plan(rows)
        assert plan.trim
        before = c._parallel_credit
        c.record_round(plan, rows, [3] * 4, seconds = 0.09)
        assert c._parallel_credit == pytest.approx(before + 0.09 * c.explore_fraction / 4)


def test_parallel_trim_unseen_copy_waits_for_probe_credit():
    c = DraftController(max_depth = 7)
    c.trims = True
    rows = [RowState(c.new_reply(), can_draft = False, copy_available = n) for n in (0, 6)]
    for batch in (1, 2):
        c.plain_cost[batch] = _Ema(0.02, 4)
        c.verify_cost[batch] = {7: _Ema(0.2, 4)}
    c._parallel_credit = -0.01
    assert not c.interrupts_plain(rows) and c.plan(rows) == RoundPlan("plain", c.max_window)
    assert c.interrupts_plain(rows[1:])
    c._parallel_credit = 0.0
    assert c.interrupts_plain(rows) and c.plan(rows).kind == "round"
    c.copy_acceptance = _Ema(0.9, 100)
    c.verify_cost[2] = {7: _Ema(0.03, 5)}
    c.record_plain(rows, 8, 0.16, 0.02)
    for i in (0, 1):
        rows[i] = RowState(c.new_reply(), can_draft = False, copy_available = 6)
        winner = c.plan(rows)
        assert winner.kind == "round" and winner.rows[i].source == "copy" and c._reference is None
        c.record_round(winner, rows, [5, 5], seconds = 0.03)


@pytest.mark.parametrize("drafting", [(True,) * 3, (True,) * 4, (True, True, True, False)])
def test_a_batch_falls_back_to_plain_when_its_trimmed_cycles_cost_more_than_their_verifies(drafting):
    def planned(cycle_seconds):
        c = DraftController(max_depth = 7)
        c.trims, c.draft_block_depth = True, 7
        c.draft_acceptance = [_Ema(0.8, 500) for _ in range(7)]
        c.plain_cost[4] = _Ema(0.02, 5)
        c.verify_cost[4] = {w: _Ema(0.02 + 0.004 * w, 5) for w in range(2, 9)}
        c.draft_cost[7] = _Ema(1e-5, 5)
        timed = [RowState(c.new_reply(), remaining = 500) for _ in range(3)]
        for width in range(2, 9):
            for _ in range(2):
                c.observe_cycle(RoundPlan("round", rows = (RowPlan("draft", width - 1),) * 3, trim = True), timed, cycle_seconds(width))
        c.copy_acceptance = _Ema(0.79, 500)
        copying = [RowState(c.new_reply(), copy_available = 7, remaining = 500) for _ in drafting]
        rows = [RowState(c.new_reply(), can_draft = d, remaining = 500) for d in drafting]
        mixed = RoundPlan("round", rows = tuple(RowPlan("draft", 7) if d else RowPlan() for d in drafting))
        share = sum(drafting) / len(drafting) * (cycle_seconds(8) - 0.052)
        assert c.round_seconds(mixed, rows) == pytest.approx(0.052 + share, abs = 1e-3)
        return c.plan(rows).kind, c._round_at(8, copying).rows[0].source
    assert planned(lambda w: 0.14 + 0.004 * w) == ("plain", "copy")
    assert planned(lambda w: 0.02 + 0.004 * w) == ("round", "draft")


def test_completed_cycle_costs_keep_width_coverage_and_clip_stalls():
    curve = _CycleCosts()
    for width, seconds in ((2, 12.0), (8, 24.0), (2, 12.0)):
        curve.observe(width, seconds)
    assert not curve.ready
    curve.observe(8, 24.0)
    assert curve.ready and curve.seconds(5) == 18.0
    curve.observe(8, 1e6)
    assert curve.seconds(8) == pytest.approx(24.0)
    curve.observe(8, 30.0)
    curve.observe(8, 30.0)
    assert curve.seconds(8) == pytest.approx(30.0)
    before = dict(curve.points)
    for bad in (0, -1, float("nan"), float("inf")):
        curve.observe(8, bad)
    assert curve.points == before
    for _ in range(64):
        curve.observe(4, 18.0)
    assert not curve.ready and curve.points == {4: (18.0, 64)}
    curve.observe(8, 24.0)
    curve.observe(8, 24.0)
    assert curve.ready and curve.seconds(6) == 21.0
    curve = _CycleCosts()
    for seconds in (24.0, 24.0, 1e6, 1e6):
        curve.observe(8, seconds)
    assert curve.points[8] == (36.0, 4)
    curve.points = {2: (23.0, 2), 4: (21.0, 6), 8: (28.0, 8)}
    assert [curve.seconds(w) for w in (2, 4, 6, 8)] == [21.5, 21.5, 24.75, 28.0]


def test_short_budgets_never_plan_empty_drafts():
    controller = DraftController(max_depth = 3, can_copy = False)
    for budgets in ([1], [1, 10], [0, 1]):
        states = [RowState(controller.new_reply(), remaining = budget) for budget in budgets]
        plan = controller.plan(states)
        if plan.kind == "round":
            assert all(row.length for row in plan.rows if row.source == "draft")
            controller.record_round(plan, states, [0] * len(states), seconds = 1.0, draft_seconds = 0.1)


def test_a_reply_running_out_of_tokens_keeps_the_width_the_next_one_starts_at():
    controller, machine, states = DraftController(max_depth = 4, can_copy = False), _Machine(draft_slope = 0.05), []
    _run(controller, machine, [([0.9, 0.7, 0.4, 0.2], None)], rounds = 800, states = states)
    held = controller._current
    assert held[1] == "round" and held[2] > 2
    for budget in (2, 1):
        states[0].remaining = budget
        plan = controller.plan(states)
        assert plan.width < held[2]
        if plan.kind == "round":
            controller.record_round(plan, states, [0], seconds = machine.verify(1, plan.width), draft_seconds = 0.0)
    assert controller._current == held
    controller._current, states[0].remaining = (*held[:2], 2), held[2]
    assert controller.plan(states).width == held[2] and controller._current == held


def test_copy_probe_displaces_a_winning_drafter():
    # Two perfect copy tokens tie a perfect depth-2 draft yet skip its forward, but the copy prior scores below the drafter, so only a probe finds that out.
    controller = DraftController(max_depth = 2, max_copy = 12)
    _run(controller, _Machine(draft_slope = 0.05), [([1.0, 1.0], 1.0)], rounds = 400, copies = 2)
    assert controller.copy_acceptance.count > 1


def test_plain_is_interrupted_only_by_a_worthwhile_copy():
    controller = DraftController(max_depth = 0, max_copy = 16)
    state = [RowState(controller.new_reply(), can_draft = False)]
    controller.record_plain(state, 1, 1.0, 1.0)
    assert not controller.interrupts_plain(state)
    state[0].copy_available = 16
    for width, seconds in ((2, 1.1), (17, 4.0)):
        controller.record_round(RoundPlan("round", rows = (RowPlan("copy", width - 1),), split = True),
                                state, [width - 1], seconds = seconds)
    for rate, credit, interrupts in ((0.01, 0.0, False), (0.01, 100.0, True), (0.5, 0.0, True)):
        state[0].stats.copy.value, state[0].stats.probe_at["copy"], controller._credit = rate, 0, credit
        assert controller.interrupts_plain(state) == interrupts
    fresh = DraftController(max_depth = 0, max_copy = 16)
    unmeasured = [RowState(fresh.new_reply(), can_draft = False, copy_available = 16)]
    fresh.record_plain(unmeasured, 1, 1.0, 1.0)
    fresh.verify_cost[1] = {2: _Ema(3.0), 17: _Ema(12.0)}
    assert fresh.interrupts_plain(unmeasured)


def test_mixed_depth_rounds_keep_flat_drafting_costs():
    # Parallel-block drafters cost the same at any depth; a mixed round must not skew that.
    controller = DraftController(max_depth = 4, can_copy = False)
    states = [RowState(controller.new_reply()) for _ in range(2)]
    for depth in (4, 1):
        split = RoundPlan("round", rows = (RowPlan("draft", depth),) * 2, split = True)
        controller.record_round(split, states, [0, 0], seconds = 1.2, draft_seconds = 0.2)
    mixed = RoundPlan("round", rows = (RowPlan("draft", 1), RowPlan("draft", 4)))
    controller.record_round(mixed, states, [0, 0], seconds = 1.2)
    assert controller.draft_cost[1].value == pytest.approx(0.1)
    assert controller.draft_cost[4].value == pytest.approx(0.1)


def test_drafter_recovers_after_copies_won():
    controller, machine = DraftController(max_depth = 4, max_copy = 12), _Machine(draft_slope = 0.05)
    _run(controller, machine, [([1.0, 1.0, 0.0, 0.0], 1.0)], rounds = 1000, copies = 2)
    assert _run(controller, machine, [([1.0] * 4, 1.0)], rounds = 3000, copies = 2) == (("draft", 4),)



def test_unlucky_rounds_do_not_end_drafting():
    _run(controller := DraftController(max_depth = 3, can_copy = False), machine := _Machine(draft_slope = 0.3), [([0.7] * 3, None)], rounds = 1000)
    _run(controller, machine, [([0.0] * 3, None)], rounds = 80)  # one reply's rejected tail, then the next reply's rejected first round
    assert _run(controller, machine, [([0.0] * 3, None)], rounds = 1, states = (states := [])) and max(controller.score(controller._round_at(width, states), states) for width in range(2, 5)) > controller.score(RoundPlan("plain", 1), states)


def test_plain_must_beat_drafting_at_the_rates_the_loads_samples_allow():
    for optimistic, first in ((True, "round"), (False, "plain")):
        controller = DraftController(max_depth = 2, can_copy = False, **({} if optimistic else {"optimism": 0.0}))
        controller._warmup, controller._next_probe, controller.plain_cost[1], controller.draft_acceptance, controller.verify_cost[1], controller.draft_cost = [], float("inf"), _Ema(1.0), [_Ema(0.4, 4) for _ in range(2)], {w: _Ema(1.4 + 0.03 * (w - 2)) for w in (2, 3)}, {d: _Ema(0.2 * d) for d in (1, 2)}
        choose = lambda states: controller._choose([RoundPlan("plain", 8)] + [controller._round_at(w, states) for w in (2, 3)], states, 1)[0].kind
        assert choose(states := [RowState(controller.new_reply())]) == first
        controller.draft_acceptance[:] = [_Ema(0.4, 40) for _ in range(2)]  # samples the load gathers while this reply runs
        assert choose(states) == "plain"
        if optimistic:
            controller.draft_acceptance[:] = [_Ema(0.4, 4) for _ in range(2)]
            controller.record_plain(states, 4 * controller.doubt_half_life, 1.0)
            for reference, kind in ((1.0, "plain"), (None, "round")):
                controller._reference = reference
                controller.record_round(RoundPlan("round", rows = (RowPlan("draft", 1),)), states, [1], seconds = 1.6, first_use = True)
                assert choose(states) == kind
    assert _upper(0.0, 8, 2.0) == pytest.approx(1 / 3) and 0.4 < _upper(0.4, 4000, 2.0) < 0.42


def test_a_rounds_unpriced_wall_time_scales_its_score_and_probe_charges():
    controller = DraftController(max_depth = 2, can_copy = False)
    controller.plain_cost[1], controller.verify_cost[1], controller.draft_cost = _Ema(1.0), {2: _Ema(1.4, 2), 3: _Ema(1.45, 2)}, {d: _Ema(0.2 * d) for d in (1, 2)}
    plan, rival = (controller._round_at(w, states := [RowState(controller.new_reply())]) for w in (2, 3))
    for record, wall in ((replace(plan, split = True), 3.0), (plan, 1.5), (plan, 0.5), (plan, 1.5)):
        controller.record_round(record, states, [1], seconds = 1.6, draft_seconds = 0.2)
        controller.observe_interval(wall * controller.round_seconds(plan, states))
    scale, reference = controller.round_overhead[1].value, controller.score(plan, states)
    assert scale == pytest.approx(1.25) and reference * controller.round_seconds(plan, states) * scale == pytest.approx(states[0].stats.expected(plan.rows[0]))
    assert controller._regret(plan, rival, states) == pytest.approx(controller.round_seconds(plan, states) * scale * (1 - controller.score(plan, states, planning = False) / controller.score(rival, states)))
    controller._credit, controller._reference = 0.0, reference
    controller.record_round(plan, states, [0], seconds = 1.6)
    assert controller._credit == pytest.approx(controller.explore_fraction * 1.6 * scale - 1.6 * scale * (1 - 1 / (1.6 * scale * reference)))
    controller.record_plain(states, 64 * controller.stale_after, 1.0)
    assert controller.round_overhead[1].value == pytest.approx(1.0)


def test_a_lone_stalled_round_does_not_buy_plain_decoding():
    controller = DraftController(max_depth = 2, can_copy = False)
    controller.plain_cost[1], controller.verify_cost[1], controller.draft_cost = _Ema(1.0, 2), {2: _Ema(1.4, 2), 3: _Ema(1.45, 2)}, {d: _Ema(0.2 * d, 2) for d in (1, 2)}
    plan = controller._round_at(2, states := [RowState(controller.new_reply())])

    def walls(*ratios):
        for ratio in ratios:
            controller.record_round(plan, states, [1], seconds = 1.6, draft_seconds = 0.2)
            controller.observe_interval(ratio * controller.round_seconds(plan, states))
        return controller.round_overhead[1].value

    assert walls(1.0, 1.0, 1.0, 8.0, 1.0, 1.0) == pytest.approx(1.0)
    controller.round_overhead.clear(), controller._overhead_ratios.clear()
    assert walls(8.0, 1.0) == pytest.approx(1.0)
    assert walls(*[1.2] * 24) == pytest.approx(1.2, abs = 0.01)
    controller.record_plain(states, 64, 64.0, 1.0)
    assert controller.round_overhead[1].value == pytest.approx(1.1, abs = 0.01)
    controller.record_plain(states, 512, 512.0, 1.0)
    assert walls(1.0, 1.0) == pytest.approx(1.0, abs = 0.01)


def test_a_fresh_loads_first_reply_drafts_on_its_own_accepted_rounds():
    # Flash-Next's first rounds and plain window, in plain steps; with a cheaper head, unmeasured copies get one probe.
    for copies, draft, first in ((0, 0.70, RowPlan("draft", 3)), (16, 0.05, RowPlan("copy", 4)), (16, 0.05, RowPlan("draft", 3))):
        controller = DraftController(max_depth = 3, can_copy = bool(copies))
        if first.source == "draft" and copies:
            controller.copy_acceptance = _Ema(0.7, controller.seed_weight)
        state = [RowState(controller.new_reply(), copy_available = copies)]
        for accepted, seconds, drafting in ((3, 1.96 + draft, draft), (1, 1.80, 0.18)):
            controller.record_round(controller.plan(state), state, [accepted], seconds = seconds, draft_seconds = drafting)
        for _ in range(2):
            assert controller.plan(state).kind == "plain"
            controller.record_plain(state, 4, 4.0, 1.0)
        assert controller.plan(state).rows == (first,)


@pytest.mark.parametrize("draft, floor", [([1.0], 0.97), ([0.5] * 16, 0.97)])
def test_wide_batch_settles_on_plain_without_endless_probes(draft, floor):
    # At B=16 (plain step 2, width-2 verify 4.3) depth 1 is a close loser probed in bursts longer than the probe interval; depth 16 leaves sixteen stale widths.
    step = 2 / 3.25
    machine, report = _Machine(step = step, draft_slope = 0.01 / step, verify_slope = 1.9 / (16 * step)), {}
    controller = DraftController(max_depth = len(draft), can_copy = False, explore_fraction = 0.05)
    assert _run(controller, machine, [(draft, None)] * 16, rounds = 500, report = report) == "plain"
    assert report["rate"] >= floor * 16 / machine.plain(16)


def test_each_row_probes_its_own_sources():
    controller, states = DraftController(max_depth = 2, max_copy = 12), []
    _run(controller, _Machine(draft_slope = 0.05), [([1.0, 1.0], None), ([1.0, 1.0], 1.0)],
         rounds = 400, copies = 2, states = states)
    assert states[1].stats.copy.count > 1


def test_drafter_recovers_while_plain_wins():
    # Rejected drafts score the drafter below failing copies while plain wins, yet perfect drafts still become the fastest choice.
    controller = DraftController(max_depth = 2, max_copy = 12)
    machine = _Machine(draft_slope = 0.1, overhead = 1.1)
    _run(controller, machine, [([0.0, 0.0], 1e-9)], rounds = 500, copies = 2)
    assert _run(controller, machine, [([1.0, 1.0], 1e-9)], rounds = 3000, copies = 2)[0][0] == "draft"


def test_rows_switch_to_drafting_together():
    # Either row drafting alone widens the verify for both; only both drafting pays for it.
    controller = DraftController(max_depth = 4, max_copy = 1)
    states = [RowState(controller.new_reply(), copy_available = 1) for _ in range(2)]
    for depth in range(4, 0, -1):
        drafts = RoundPlan("round", rows = (RowPlan("draft", depth),) * 2, split = True)
        controller.record_round(drafts, states, [depth] * 2, seconds = 1.2 + 0.62 * depth, draft_seconds = 0.02 * depth)
    for state in states:
        state.stats.copy.value = 1.0
        state.stats.draft = [_Ema(1.0) for _ in range(4)]
        state.stats.probe_at = {"copy": 1 << 30, "draft": 1 << 30}
    for _ in range(2):
        controller.record_plain(states, 1, 5.0, 5.0)
    assert [row.source for row in controller.plan(states).rows] == ["draft", "draft"]
    states[1].stats.draft = [_Ema(0.0) for _ in range(4)]
    states[1].copy_available = 0
    assert [row.source == "draft" for row in controller._round_at(5, states).rows] == [True, False]


def test_lone_drafter_can_trail_the_ratio_order():
    controller = DraftController(max_depth = 1, can_copy = False)
    controller.verify_cost[2], controller.draft_cost[1], controller.catch_up_cost = {2: _Ema(1.0)}, _Ema(0.2), _Ema(0.1)
    states = [RowState(controller.new_reply(), catch_up = n) for n in (8, 0)]
    for state, rate in zip(states, (0.9, 0.1)):
        state.stats.draft, state.stats.draft_seen = [_Ema(rate)], [True]
    assert [row.source == "draft" for row in controller._round_at(2, states).rows] == [False, True]


def test_hidden_drafting_picks_the_best_set_of_unequal_drafters():
    # Drafting up to the hidden time is free, so two cheap rows beat the best ratio.
    controller = DraftController(max_depth = 1, can_copy = False)
    rows = [RowState(controller.new_reply(), catch_up = catch_up) for catch_up in (1, 0, 0)]
    for state, rate in zip(rows, (0.6, 0.45, 0.45)):
        state.stats.draft[0].value = rate
    controller.plain_cost[4] = _Ema(1.0)
    controller.verify_cost[4] = {2: _Ema(1.0)}
    controller.draft_cost[1], controller.catch_up_cost = _Ema(1.0), _Ema(0.2)
    controller.hidden_drafting[4] = _Ema(2.0)
    assert [row.source for row in controller._round_at(2, rows).rows] == ["none", "draft", "draft"]



def test_probes_pay_their_measured_regret_within_the_budget():
    # Plain wins and widths past 8 cost 2.5 times what narrower widths predict: probes may cost 1%.
    machine, report = _Machine(verify_slope = 0.1), {}
    machine.verify = lambda batch, width, verify = machine.verify: verify(batch, width) * (2.5 if width > 8 else 1.0)
    controller = DraftController(max_depth = 16, max_copy = 12, explore_fraction = 0.01)
    assert _run(controller, machine, [([0.3] * 16, 0.2), ([0.3] * 16, None)] * 2, rounds = 600, report = report) == "plain"
    assert report["rate"] >= 0.987 * 4 / machine.plain(4) and DraftController(max_depth = 15)._warmup == [15, 7, 3, 1]



def _init_attributes(cls) -> set[str]:
    """Every ``self.<name> = ...`` target in ``cls.__init__``."""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(cls.__init__)))
    names = set()
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        for target in targets:
            for leaf in ast.walk(target) if target is not None else ():
                if isinstance(leaf, ast.Attribute) and isinstance(leaf.value, ast.Name) and leaf.value.id == "self":
                    names.add(leaf.attr)
    return names


def _bare_engine(cls, **attrs):
    """Hand-built engine skips __init__ (imports mlx_vlm) and sets each attribute to None, so a flag added later (issue 1871's _invariant) takes its default path."""
    engine = object.__new__(cls)
    for name in _init_attributes(cls):
        setattr(engine, name, None)
    for name, value in attrs.items():
        setattr(engine, name, value)
    return engine


def test_the_bare_engine_has_every_attribute_init_sets():
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    names = _init_attributes(SpeculativeEngine)
    # The flags _verify branches on: if the reader stops finding them, the helper is reading nothing.
    assert {"_exact", "_invariant", "_marked_rows", "lm", "cache", "_verify_forward"} <= names
    engine = _bare_engine(SpeculativeEngine)
    assert all(getattr(engine, name) is None for name in names)


def test_committed_cache_submission_defers_only_a_pending_fold_replay():
    from unsloth_zoo.mlx.speculative import _committed_eval_state

    class Cache:
        def __init__(self, state, pending = None):
            self.state = state
            if pending is not None:
                self._unsloth_pending = (pending, object(), object())

    first, replay, last = object(), object(), object()
    assert _committed_eval_state(Cache([first, replay, last], replay)) == [first, last]
    assert _committed_eval_state(Cache([first, last], replay)) == [first, last]
    assert _committed_eval_state(Cache((first, last))) == (first, last)
    assert _committed_eval_state(Cache(replay, replay)) == []
    assert _committed_eval_state(Cache(first, replay)) is first


def test_state_owed_to_the_next_verify_is_submitted_by_anything_else_first(monkeypatch):
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    submitted = []
    monkeypatch.setattr(speculative.mx, "async_eval", lambda *arrays: submitted.append(arrays))
    engine = _bare_engine(SpeculativeEngine)
    owed = [object()]
    engine._owed_state = owed
    engine._materialize_deferred()
    assert submitted == [(owed,)] and "_owed_state" not in vars(engine)
    engine._materialize_deferred()
    assert len(submitted) == 1


def test_only_the_verify_forward_is_built_as_a_verify_block():
    import importlib
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    # _verify's from .inference import resolves via sys.modules; the package attribute can go stale after shim tests purge and restore unsloth_zoo.mlx.
    inference = importlib.import_module("unsloth_zoo.mlx.inference")

    import mlx.core as mx

    raised = hasattr(mx, "config") and mx.metal.is_available()
    before = (budget := (lambda: importlib.import_module("unsloth_zoo.mlx.speculative")._mlx_buffer_setting("MLX_MAX_MB_PER_BUFFER")) if raised else lambda: None)()
    marked = lambda: getattr(inference._VERIFY_STATE, "attention", False)
    seen = []
    engine = _bare_engine(SpeculativeEngine, _kwargs = dict, _hidden = lambda out: None)
    engine._verify_forward = lambda lm, inputs, cache: seen.append((marked(), budget())) or (type("Out", (), {"logits": None}), None)
    tokens = mx.zeros((1, 2), dtype = mx.int32)
    engine._verify(tokens)
    if raised:
        with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER = 512):
            engine._verify(tokens)
    assert seen == ([(True, max(before, 256)), (True, 512)] if raised else [(True, None)]) and not marked() and budget() == before


def _cache_writing_world(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("needs real mlx-vlm caches and verify_forward")
    import threading
    import mlx.core as mx
    import mlx.nn as nn
    cache_types = pytest.importorskip("mlx_vlm.models.cache")
    cache_state = pytest.importorskip("mlx_vlm.speculative.cache_state")
    verify_forward = getattr(pytest.importorskip("mlx_vlm.speculative.common"), "verify_forward", None)
    if verify_forward is None or not all(hasattr(cache_types, name) for name in ("KVCache", "PoolingCache", "RotatingKVCache")) \
            or not hasattr(cache_state, "_RotatingCacheTransaction"):
        pytest.skip("needs mlx-vlm's verify_forward and rotating cache transactions")
    KVCache, PoolingCache, RotatingKVCache = cache_types.KVCache, cache_types.PoolingCache, cache_types.RotatingKVCache
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def __call__(self, x, cache):
            if isinstance(cache, PoolingCache):
                cache.update_and_fetch(x)
            elif cache is not None:
                mine.written.append((x[:, None], -x[:, None]))
                cache.update_and_fetch(*mine.written[-1])
            return self.proj(x)

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = [Layer() for _ in range(3)]

        def __call__(self, x, cache = None):
            mine.built, mine.written = [], []
            for i, layer in enumerate(self.model.layers):
                x = layer(x, cache[i] if cache else None)
                mine.built.append(x)
                if i == 0 and cache:
                    lm.during(cache)
            return SimpleNamespace(logits = x)

    lm, mine, submitted = LM(), threading.local(), []
    lm.eval()
    lm.during = lambda cache: None
    monkeypatch.setattr(inference.mx, "async_eval", lambda *arrays: submitted.append(
        (threading.current_thread().name, len(getattr(mine, "built", ())), arrays)))
    caches = lambda middle = KVCache: [RotatingKVCache(max_size = 8), middle(), RotatingKVCache(max_size = 8)]

    def verify(cache):
        engine = _bare_engine(SpeculativeEngine, lm = lm, _cache = cache, _kwargs = dict, _hidden = lambda out: None,
                              _verify_forward = verify_forward)
        return engine._verify(mx.ones((1, 2, 4)))

    return lm, Layer, caches, verify, submitted, mine, PoolingCache


def test_a_verify_block_submits_each_rotating_cache_write_before_building_the_next_layer(monkeypatch):
    import mlx.core as mx

    lm, _, caches, verify, submitted, mine, _ = _cache_writing_world(monkeypatch)
    expected = lm(mx.ones((1, 2, 4)), caches()).logits
    assert submitted == []
    cache = caches()
    logits, _, transaction = verify(cache)
    # The full-attention cache has no transaction to hook; each rotating write goes before the next layer is built.
    assert [(built, [id(a) for a in arrays]) for _, built, arrays in submitted] == [
        (i, [id(a) for a in mine.written[i]]) for i in (0, 2)]
    assert mx.array_equal(logits, expected).item()
    assert "update_and_fetch" not in vars(cache[1])
    for leaf in (cache[0], cache[2]):
        assert vars(leaf)["update_and_fetch"].update == type(leaf).update_and_fetch.__get__(leaf)
    transaction.commit(1)
    assert all("update_and_fetch" not in vars(c) for c in cache)
    del submitted[:]
    lm(mx.ones((1, 1, 4)), cache)
    assert submitted == []


def test_a_verify_hook_is_invisible_to_the_cache_transactions_and_other_caches(monkeypatch):
    lm, _, caches, verify, submitted, _, PoolingCache = _cache_writing_world(monkeypatch)
    from mlx_vlm.speculative import common
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    started, seen, hooked = [], [], []
    monkeypatch.setattr(common, "start_speculative_cache", lambda *a: started.append(start_speculative_cache(*a)) or started[-1])

    def during(cache):
        try:
            start_speculative_cache([cache[0]], 1)
        except RuntimeError as error:
            seen.append(str(error))
        hooked.extend((leaf, vars(leaf)["update_and_fetch"]) for leaf in (cache[0], cache[2]))
        end(started[-1])

    class Failed(Exception):
        pass

    def fail(transaction):
        raise Failed

    lm.during = during
    for end in (lambda transaction: transaction.abort(), lambda transaction: transaction.commit(2), fail):
        cache = caches(lambda: PoolingCache(4))
        if end is fail:
            with pytest.raises(Failed):
                verify(cache)
        else:
            verify(cache)
            assert cache[1].pooled.shape == (1, 2, 4)
        assert all("update_and_fetch" not in vars(c) for c in cache)
    assert seen == ["A rotating cache transaction is already active."] * 3
    assert [built for _, built, _ in submitted] == [0, 0, 0]
    assert len(hooked) == 6 and all(transaction.update == type(leaf).update_and_fetch.__get__(leaf) for leaf, transaction in hooked)


def test_plain_forwards_and_tap_scopes_are_untouched_by_a_verify(monkeypatch):
    import threading
    import mlx.core as mx
    from unsloth_zoo.mlx import inference

    lm, Layer, caches, verify, submitted, _, _ = _cache_writing_world(monkeypatch)
    layers, seen = lm.model.layers, []

    def during(cache):
        lm.during = lambda cache: None
        seen.append([type(layer) for layer in layers])
        plain = threading.Thread(target = lambda: lm(mx.ones((1, 2, 4)), caches()), name = "plain")
        plain.start()
        plain.join(10)
        seen.append(plain.is_alive())
        inference._hold_tap_recording(layers, True)
        inference._hold_tap_recording(layers, False)

    lm.during = during
    verify(caches())
    assert seen == [[Layer] * 3, False]
    assert [name for name, _, _ in submitted] == ["MainThread"] * 2
    assert all(type(layer) is Layer for layer in layers)


def test_an_invariant_verify_block_tells_the_head_which_rows_draw_greedily(monkeypatch):
    import importlib
    from types import SimpleNamespace

    from unsloth_zoo.mlx.speculative import SpeculativeEngine, _Row

    inference = importlib.import_module("unsloth_zoo.mlx.inference")
    row = lambda processors = (), temperature = 0.0, scores = None, speculates = True: SimpleNamespace(
        processors = list(processors), sample = SimpleNamespace(temperature = temperature), scores = scores, speculates = speculates)
    rows = (row(), row(processors = [object()]), row(temperature = 0.7), row(scores = []), row(speculates = False))
    assert [_Row.greedy.fget(r) for r in rows] == [True, False, False, False, False]
    seen, transaction = [], SimpleNamespace(caches = (), commit = lambda *args: None)
    monkeypatch.setattr(inference, "_verify_with_lazy_replay",
                        lambda lm, inputs, cache, sampler, greedy_rows = (): seen.append(list(greedy_rows)) or ("hidden", None, transaction, "logits"))
    engine = _bare_engine(SpeculativeEngine, _invariant = True, _exact = False, _mrope = False, _cache = [], _hidden = lambda out: None,
                          _rows = [SimpleNamespace(greedy = True), SimpleNamespace(greedy = False)])
    assert engine._verify_block("inputs")[0] == "logits" and seen == [[True, False]]


@pytest.mark.parametrize("family, marked", [("inkling2", True), ("qwen3_5", False)])
def test_only_inkling2_is_verified_through_its_marked_call(family, marked):
    import importlib
    from types import SimpleNamespace

    import mlx.nn as nn
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    try:
        language = importlib.import_module(f"mlx_vlm.models.{family}.language")
        importlib.import_module("mlx_vlm.speculative.common").verify_forward
    except (ImportError, AttributeError):
        pytest.skip(f"mlx-vlm has no {family} or no verify_forward")

    class Bare(language.LanguageModel):
        def __init__(self):
            nn.Module.__init__(self)

    engine = SpeculativeEngine(SimpleNamespace(language_model = Bare()), DraftController(max_depth = 4))
    from mlx_vlm.models.linear import DECODE_BLOCK_SIZE

    assert engine._marked_rows == (DECODE_BLOCK_SIZE if marked else 0)


@pytest.mark.parametrize("length, marked_call", [(8, True), (9, False)])
def test_a_marked_family_verifies_a_decode_sized_block_in_one_call_marked_as_verifying(length, marked_call):
    from types import SimpleNamespace

    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    calls, transaction, inputs = [], object(), mx.zeros((1, length), dtype = mx.int32)

    def lm(inputs, cache, **kwargs):
        calls.append((inputs, cache, kwargs))
        return SimpleNamespace(logits = "logits", gdn_states = transaction)

    def forward(model, inputs, cache, **kwargs):
        calls.append(("verify_forward", inputs, cache, kwargs))
        return SimpleNamespace(logits = "chunked"), "chunks"

    engine = _bare_engine(SpeculativeEngine, _marked_rows = 8, lm = lm, cache = "cache", _kwargs = lambda: {"capture_layer_ids": [5]},
                          _hidden = lambda out: "hidden", _verify_forward = forward)
    if marked_call:
        assert engine._verify(inputs) == ("logits", "hidden", transaction)
        assert calls == [(inputs, "cache", {"speculative_verify": True, "capture_layer_ids": [5]})]
    else:
        assert engine._verify(inputs) == ("chunked", "hidden", "chunks")
        assert calls == [("verify_forward", inputs, "cache", {"capture_layer_ids": [5]})]


@pytest.mark.parametrize("history_only", [True, False])
def test_a_row_kept_off_the_draft_never_drafts_and_pipelines_as_its_processors_allow(history_only, monkeypatch):
    import contextlib

    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import EngineRow, SpeculativeEngine, _Row

    processor = lambda tokens, logits: logits
    processor.history_only = history_only
    controller = DraftController(max_depth = 1, can_copy = False)
    rows = [_Row(EngineRow(None, 1, [1, 2], processors = [processor], drafts = drafts), controller) for drafts in (True, False)]
    assert [row.speculates for row in rows] == [history_only, False]
    queued = []
    step = lambda inputs, ahead = 0: queued.append(ahead) or (mx.array([3, 3]), None, None)
    record = SimpleNamespace(record_plain = lambda *_a: None, interrupts_plain = lambda _s: False)
    monkeypatch.setattr(mx, "stream", lambda _s: contextlib.nullcontext())
    engine = _bare_engine(SpeculativeEngine, _step = step, _stream = None, controller = record)
    engine._rows, engine._states = rows, lambda: []
    list(engine._plain(3, []))
    assert (1 in queued) == history_only


@pytest.mark.parametrize("history_only", [True, False])
def test_closing_a_plain_stream_preserves_its_completed_cost_sample(history_only, monkeypatch):
    import contextlib
    import mlx.core as mx
    from unsloth_zoo.mlx import speculative

    def processor(tokens, logits):
        return logits
    processor.history_only = history_only
    controller = DraftController(max_depth = 0, can_copy = False)
    row = speculative._Row(speculative.EngineRow(None, 1, [1, 2], processors = [processor]), controller)
    recorded = []
    observer = SimpleNamespace(record_plain = lambda *args: recorded.append(args), interrupts_plain = lambda _s: False)
    gpu = {"queued": 0, "finished": 0}

    class Tokens:
        def __getitem__(self, index):
            return self

        def tolist(self):
            gpu["finished"] = gpu["queued"]
            return [3]

    def forward(inputs, ahead = 0):
        gpu["queued"] += 1
        return Tokens(), None, None

    monkeypatch.setattr(speculative.time, "perf_counter", lambda: gpu["finished"])
    monkeypatch.setattr(mx, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(mx, "async_eval", lambda *_args: None)
    engine = _bare_engine(SpeculativeEngine, _stream = None, controller = observer,
                         _step = forward)
    engine._rows, engine._states = [row], lambda: []
    stream = engine._plain(8, [])
    for _ in range(3):
        assert next(stream) == [[3]]
    stream.close()
    assert len(recorded) == 1
    assert recorded[0][1] == 3
    assert recorded[0][2] > 0 and recorded[0][3] == 1
    stream.close()
    assert len(recorded) == 1


@pytest.mark.parametrize("settles", [True, False])
def test_plain_steps_queue_after_settlement_before_yielding_to_the_consumer(settles, monkeypatch):
    import contextlib
    import mlx.core as mx
    from unsloth_zoo.mlx import speculative

    committed, forwards, queued = [], [], []
    def processor(tokens, logits):
        return logits
    if settles:
        processor.settle = lambda tokens: committed.append(tokens.tolist())
    controller = DraftController(max_depth = 0, can_copy = False)
    row = speculative._Row(speculative.EngineRow(None, 1, [1, 2], processors = [processor], max_tokens = 4), controller)
    observer = SimpleNamespace(record_plain = lambda *a: None, interrupts_plain = lambda s: False)

    def step(inputs, ahead = 0):
        assert ahead == 0
        forwards.append((inputs.tolist(), list(committed)))
        return mx.array([3 + len(forwards)]), None, None

    monkeypatch.setattr(mx, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(mx, "async_eval", lambda *a: queued.append(len(forwards)))
    engine = _bare_engine(SpeculativeEngine, _stream = None, controller = observer, _step = step)
    engine._rows, engine._states = [row], lambda: []
    stream = engine._plain(3, [])
    assert next(stream) == [[4]]
    assert len(forwards) == (2 if settles else 1)
    if settles:
        assert forwards[-1] == ([[4]], [[1, 2, 1], [1, 2, 1, 4]])
        assert queued == [2]
    assert list(stream) == [[[5]], [[6]]]
    assert len(forwards) == 3


def test_a_queued_plain_failure_does_not_drop_the_already_committed_token(monkeypatch):
    import contextlib
    import mlx.core as mx
    from unsloth_zoo.mlx import speculative

    def processor(tokens, logits):
        return logits
    processor.settle = lambda tokens: None
    controller = DraftController(max_depth = 0, can_copy = False)
    row = speculative._Row(speculative.EngineRow(None, 1, [1, 2], processors = [processor]), controller)
    calls = []
    failure = ValueError("next token cannot satisfy the grammar")

    def step(inputs, ahead = 0):
        calls.append(inputs.tolist())
        if len(calls) > 1:
            raise failure
        return mx.array([4]), None, None

    monkeypatch.setattr(mx, "stream", lambda s: contextlib.nullcontext())
    observer = SimpleNamespace(record_plain = lambda *a: None, interrupts_plain = lambda s: False)
    engine = _bare_engine(SpeculativeEngine, _stream = None, controller = observer, _step = step)
    engine._rows, engine._states = [row], lambda: []
    stream = engine._plain(3, [])
    assert next(stream) == [[4]]
    assert calls == [[[1]], [[4]]]
    with pytest.raises(ValueError) as raised:
        next(stream)
    assert raised.value is failure


def test_settled_plain_cost_includes_gpu_work_overlapped_with_the_first_consumer(monkeypatch):
    import contextlib
    import mlx.core as mx
    from unsloth_zoo.mlx import speculative

    clock, gpu, samples = [0.0], [0.0], []
    def processor(tokens, logits):
        return logits
    processor.settle = lambda tokens: None
    controller = DraftController(max_depth = 0, can_copy = False)
    row = speculative._Row(speculative.EngineRow(None, 1, [1, 2], processors = [processor]), controller)

    class Tokens:
        def __init__(self, ready):
            self.ready = ready

        def __getitem__(self, index):
            return self

        def tolist(self):
            clock[0] = max(clock[0], self.ready)
            return [3]

    def step(inputs, ahead = 0):
        gpu[0] = max(clock[0], gpu[0]) + 0.01
        return Tokens(gpu[0]), None, None

    monkeypatch.setattr(speculative.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(mx, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(mx, "async_eval", lambda *a: None)
    observer = SimpleNamespace(record_plain = lambda *a: samples.append(a), interrupts_plain = lambda s: False)
    engine = _bare_engine(SpeculativeEngine, _stream = None, controller = observer, _step = step)
    engine._rows, engine._states = [row], lambda: []
    stream = engine._plain(3, [])
    assert next(stream) == [[3]]
    clock[0] += 0.01
    assert list(stream) == [[[3]], [[3]]]
    assert samples[0][3] == pytest.approx(0.01)


def test_a_single_cold_plain_sample_is_confirmed_before_comparing_draft_rates():
    controller = DraftController(max_depth = 1, can_copy = False)
    rows = [RowState(controller.new_reply())]
    draft = RoundPlan("round", rows = (RowPlan("draft", 1),), split = True)
    for _ in range(2):
        controller.record_round(draft, rows, [1], seconds = 0.045, draft_seconds = 0.005)
    controller.record_plain(rows, 3, seconds = 0.105, step_seconds = 0.035)
    assert controller.plain_cost[1].count == 1
    assert controller.plan(rows).kind == "plain"
    controller.record_plain(rows, 3, seconds = 0.03, step_seconds = 0.01)
    assert controller.plain_cost[1].value == pytest.approx(0.01)
    assert controller.plan(rows).kind == "plain"


@pytest.mark.parametrize("bits, width, columns", [(4, 2048, None), (5, 2048, 2048), (8, 2048, 2048), (None, 1024, 1024), (4, 2112, 2048)])
def test_a_full_width_draft_table_takes_the_shortlist_only_where_its_codes_are_under_half(bits, width, columns):
    import mlx.core as mx
    import mlx.nn as nn
    from unsloth_zoo.mlx.speculative import _ShortlistHead

    if not hasattr(mx.float32, "size"):
        pytest.skip("CPU simulation lacks MLX dtype metadata")
    table = nn.Linear(width, 512, bias = False) if bits is None else nn.QuantizedLinear(width, 512, bias = False, bits = bits)
    head = _ShortlistHead.of(SimpleNamespace(args = SimpleNamespace(tie_word_embeddings = False), lm_head = table))
    assert (None if head is None else head.columns) == columns


def test_shortlist_construction_is_not_learned_as_recurring_draft_work(monkeypatch):
    import importlib
    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import _ShortlistHead

    if not hasattr(mx.float32, "size"):
        monkeypatch.setattr(mx, "quantize", lambda value, *args: (value, value, value))
    inference = importlib.import_module("unsloth_zoo.mlx.inference")
    table = SimpleNamespace(weight = mx.zeros((128, 64)))
    head = _ShortlistHead(table, 64, 0)
    controller = DraftController(max_depth = 1, can_copy = False)
    rows = [RowState(controller.new_reply())]
    plan = RoundPlan("round", rows = (RowPlan("draft", 1),), split = True)
    before = inference.first_use_work()
    head.prepare()
    controller.record_round(plan, rows, [1], seconds = 0.514, draft_seconds = 0.502,
                            first_use = inference.first_use_work() != before)
    assert controller.draft_cost[1].value is None and controller.verify_cost == {}
    assert inference.first_use_work() == before + 1
    head.prepare()
    assert inference.first_use_work() == before + 1
    controller.record_round(plan, rows, [1], seconds = 0.014, draft_seconds = 0.002)
    assert controller.draft_cost[1].value == pytest.approx(0.002)
    assert controller.verify_cost[1][2].value == pytest.approx(0.012)
    table.weight = mx.ones((128, 64))
    head.prepare()
    assert inference.first_use_work() == before + 2


def _native_mtp(prices, depth = 3, plain = 0.014):
    c = DraftController(max_depth = depth)
    c._mtp_costs = {i: deque(samples) for i, samples in enumerate(prices, 1)}
    c.plain_cost[1] = _Ema(plain, 2)
    row = RowState(c.new_reply(), remaining = 256)
    row.stats.mtp.rounds = SizedTreeBudget.PROBE_SAMPLES
    return c, row


@pytest.mark.parametrize("depth", [1, 3])
def test_mtp_depth_settles_on_local_acceptance_and_steady_price(depth):
    c, row = _native_mtp([[0.018] * 3, [0.0215] * 3, [0.0245] * 3 + [0.160]])
    low, high = (0.55, 0.45, 0.30), (0.95, 0.95, 0.95)
    row.stats.draft[:] = [_Ema(value, 32) for value in (low if depth == 1 else high)]
    chosen = c.plan([row])
    assert chosen.width == depth + 1 and not chosen.split
    c.record_round(chosen, [row], [0], seconds = 0.020)
    row.stats.draft[:] = [_Ema(value, 32) for value in (high if depth == 1 else low)]
    for _ in range(SizedTreeBudget.PROBE_EVERY):
        held = c.plan([row])
        assert held.width == depth + 1
        c.record_round(held, [row], [int(depth == 1)], seconds = 0.020)
    assert c.plan([row]).width == 5 - depth

@pytest.mark.parametrize("priced", [False, True])
def test_mtp_continuing_probe_keeps_its_incumbent_reference(priced):
    c, row = _native_mtp([[0.018] * 2, [0.021] * 2] + ([[0.0245] * 2] if priced else []))
    row.stats.draft[:] = [_Ema(value, 32) for value in (0.95, 0.95, 0.45 if priced else 0.95)]
    if priced:
        row.stats.mtp.depth, c._credit = 2, 0.050
    plan = c.plan([row])
    reference, credit = c._reference, c._credit
    assert plan.width == 4 and plan.mtp_probe
    c.round_seconds = lambda *_: 0.040
    c._unspeculated = row.stats.unspeculated = 20
    c.record_round(plan, [row], [0], seconds = 0.020, first_use = True)
    assert c._unspeculated == row.stats.unspeculated == 0
    c.observe_interval(1.0 if priced else 0.040)
    assert c._credit - c._mtp_debt == pytest.approx(credit + 0.020 * c.explore_fraction - ((0.080 if priced else 0.040) - 1 / reference))
    assert c._credit == pytest.approx(credit + 0.020 * c.explore_fraction)
    assert c.plan([row]) == plan and c._reference == reference
    if not priced:
        for _ in range(SizedTreeBudget.PROBE_SAMPLES + 1):
            fresh = replace(row, stats = c.new_reply())
            fresh.stats.draft[:] = [_Ema(0.95, 32) for _ in range(3)]
            fresh.stats.mtp.rounds, c._credit = SizedTreeBudget.PROBE_SAMPLES, 0.3
            assert c.plan([fresh]) == plan
            c.record_round(plan, [fresh], [0], seconds = 0.020, first_use = True)
        c.plain_cost.clear()
        tail = RowState(c.new_reply(), remaining = 4, catch_up = 2048, priming = 2048)
        assert c.plan([tail]) == RoundPlan("plain", 3)

@pytest.mark.parametrize("price, warm, accepted", [(0.020, False, 0), (0.060, False, 0), (0.020, True, 0), (0.020, False, 1)])
def test_mtp_reprices_plain_while_drafting(price, warm, accepted):
    c, _ = _native_mtp([[0.016] * 5], depth = 1, plain = price)
    for actual in ([0.020, 0.005] if warm else [0.005]):
        row = RowState(c.new_reply(), remaining = 256)
        row.stats.draft[0] = _Ema(0.999 if accepted else 0.001, 100)
        while row.remaining > 64:
            if (plan := c.plan([row])).kind == "plain":
                c.record_plain([row], plan.length, plan.length * actual, actual)
                row.remaining -= plan.length
                if actual < 0.020:
                    break
            else:
                c.record_round(plan, [row], [accepted], seconds = 0.016)
                c.observe_interval(0.016)
                row.remaining -= accepted + 1
    assert c._mtp_plain_step() == pytest.approx(0.005) and c.plan([row]).kind == "plain"
    assert c.plain_seconds() > c._mtp_plain_step()


def test_mtp_moves_off_plain_when_its_cost_rises():
    c, row = _native_mtp([[0.016] * 5], depth = 1, plain = 0.005)
    c._mtp_plain_cost = _Ema(0.005, 2)
    row.stats.draft[0] = _Ema(0.001, 100)
    for _ in range(16):
        plan = c.plan([row])
        if plan.kind == "round":
            break
        c.record_plain([row], plan.length, plan.length * 0.020, 0.020)
    assert plan.rows == (RowPlan("draft", 1),) and c._mtp_plain_step() > 0.016


def test_mtp_retries_a_priced_depth_after_a_plain_run():
    c, row = _native_mtp([[0.015] * 3], depth = 1, plain = 0.010)
    row.stats.mtp.rounds, row.stats.mtp.check_at, row.catch_up = 10, 18, 6
    c.catch_up_cost = _Ema(0.0001)
    row.stats.draft[0] = _Ema(0.2, 10)
    assert c.plan([row]).kind == "plain"
    c.record_plain([row], c.probe_every, 0.64, 0.010)
    assert c.plan([row]).mtp_probe


def test_mtp_plain_rechecks_back_off_while_plain_keeps_losing():
    c, row = _native_mtp([[0.016] * 5], depth = 1, plain = 0.020)
    row.remaining, row.stats.draft[0], at = None, _Ema(0.999, 100), []
    while c.steps < 2048:
        if (plan := c.plan([row])).kind == "plain":
            at.append(c.steps)
            c.record_plain([row], plan.length, plan.length * 0.020, 0.020)
        else:
            c.record_round(plan, [row], [1], seconds = 0.016)
            c.observe_interval(0.016)
    gaps = [after - before for before, after in zip(at, at[1:])]
    assert len(gaps) >= 2 and all(after > 1.5 * before for before, after in zip(gaps, gaps[1:]))


def test_mtp_finishes_plain_calibration_before_copying():
    c, row = _native_mtp([[0.030] * 3], depth = 1)
    c.plain_cost[1], row.copy_available = _Ema(0.020, 1), 6
    c.verify_cost[1] = {width: _Ema(0.012, 2) for width in range(2, 8)}
    assert c.plan([row]) == RoundPlan("plain", 3)
    c.record_plain([row], 3, 0.060, 0.020)
    assert c.plan([row]).rows[0].source == "copy"


@pytest.mark.parametrize("max_window", [1, 2])
def test_mtp_plain_calibration_is_long_enough_to_time(max_window):
    c, row = _native_mtp([[0.018] * 3] * 3)
    c.max_window = max_window
    c.plain_cost.clear()
    assert c.plan([row]) == RoundPlan("plain", 3)


def test_controller_does_not_spend_two_plain_steps_calibrating_a_two_token_tail():
    controller = DraftController(max_depth=15, max_copy=16, can_copy=True)
    controller.min_rows = 8
    for _ in range(4):
        stats = controller.new_reply()
        controller.record_round(
            RoundPlan("round", rows=(RowPlan("draft", 7),), tree=8, controller_depth=15),
            [RowState(stats, can_draft=True, remaining=100)], [2], seconds=0.063,
        )
        state = RowState(stats, can_draft=True, remaining=2)
        plan = controller.plan([state])
        assert plan.kind == "round" and plan.rows == (RowPlan("draft", 1),)
        controller.record_round(plan, [state], [1], seconds=0.060)
    assert controller.plan([RowState(controller.new_reply(), can_draft=True, remaining=1)]) == RoundPlan("plain", 1)
    assert controller.plan([RowState(controller.new_reply(), can_draft=True, remaining=3)]) == RoundPlan("plain", 3)


@pytest.mark.parametrize("priced", [False, True])
def test_mtp_retries_deeper_positions_an_earlier_load_rejected(priced):
    c, row = _native_mtp([[0.016] * 5] + ([[0.020] * 5, [0.024] * 5] if priced else []))
    c.draft_acceptance[:] = [_Ema(0.99, 10_000), _Ema(0.01, 10_000), _Ema(0.01, 10_000)]
    row, used = RowState(c.new_reply()), []
    while row.stats.tokens < 4096:
        plan = c.plan([row])
        if plan.kind == "plain":
            c.record_plain([row], plan.length, plan.length * 0.014, 0.014)
            continue
        depth = plan.rows[0].length
        seconds = 0.012 + 0.004 * depth
        c.record_round(plan, [row], [depth], seconds = seconds, draft_seconds = 0.002 * depth)
        c.observe_interval(seconds)
        used.append(depth)
    assert set(used[-32:]) == {3}


def test_mtp_copies_must_beat_the_best_depth_not_the_startup_anchor():
    c, row = _native_mtp([[0.030] * 4, [0.032] * 4, [0.034] * 4], plain = 0.020)
    row.stats.mtp.rounds, row.copy_available = 0, 1
    row.stats.draft[:], row.stats.copy = [_Ema(0.99, 100) for _ in range(3)], _Ema(0.99, 100)
    c.verify_cost[1] = {2: _Ema(0.024, 2)}
    assert c.plan([row]).rows == (RowPlan("draft", 1),)
    row.stats.draft[:] = [_Ema(0.1, 100) for _ in range(3)]
    assert c.plan([row]).rows[0].source == "copy"


def test_mtp_first_use_rounds_do_not_exhaust_a_depths_trials():
    c, row = _native_mtp([[]], depth = 1)
    row.stats.mtp.rounds = 0
    c._mtp_costs.clear()
    for index in range(6):
        plan = c.plan([row])
        assert plan.rows == (RowPlan("draft", 1),) and plan.mtp_probe
        c.record_round(plan, [row], [1], seconds = 0.016, first_use = index < 3)
        c.observe_interval(0.016)
        if len(c._mtp_costs.get(1, ())) >= 2:
            break
    assert len(c._mtp_costs[1]) == 2


def test_mtp_retries_drafts_while_copies_win():
    c, _ = _native_mtp([[0.018] * 4], depth = 1, plain = 0.020)
    c.draft_acceptance[0] = _Ema(0.05, 10_000)
    row = RowState(c.new_reply(), copy_available = 1)
    row.stats.mtp.rounds, row.stats.copy, c.verify_cost[1] = 4, _Ema(0.5, 100), {2: _Ema(0.024, 2)}
    assert c.plan([row]).rows[0].source == "copy"
    c._credit = 0.1
    plan = c.plan([row])
    assert plan.rows == (RowPlan("draft", 1),) and plan.mtp_probe


@pytest.mark.parametrize("source", ["catch_up", "mtp_backlog"])
def test_mtp_times_a_backlog_before_pricing_drafts_out_of_a_plain_reply(source):
    c, row = _native_mtp([[0.016] * 4], depth = 1, plain = 0.014)
    row.remaining, row.stats.draft[0], c._credit = None, _Ema(0.1, 100), 0.1
    setattr(row, source, 512)
    c.record_plain([row], 512, 512 * 0.014, 0.014)
    plan = c.plan([row])
    assert plan.rows == (RowPlan("draft", 1),) and plan.mtp_probe
    c.record_round(plan, [row], [1], seconds = 0.026, catch_up_seconds = 0.010)
    assert c.catch_up_cost.value == pytest.approx(0.010 / 512)


@pytest.mark.parametrize("stale, actual, accepted", [
    ([0.030, 0.032, 0.034], [0.010, 0.012, 0.014], 1),
    ([0.016, 0.060, 0.070], [0.016, 0.018, 0.020], 3),
    ([0.020, 0.036, None], [0.020, 0.036, 0.036], 3),
])
def test_mtp_refreshes_stale_and_missing_depth_prices(stale, actual, accepted):
    c, row = _native_mtp([[price] * 8 if price else [] for price in stale], plain = 0.040)
    row.remaining, used = None, []
    row.stats.draft[:] = [_Ema(0.99, 10) for _ in range(3)]
    while row.stats.tokens < 4096:
        plan = c.plan([row])
        if plan.kind == "plain":
            c.record_plain([row], plan.length, plan.length * 0.040, 0.040)
            continue
        depth = plan.rows[0].length
        c.record_round(plan, [row], [min(depth, accepted)], seconds = actual[depth - 1])
        c.observe_interval(actual[depth - 1])
        used.append(depth)
    assert Counter(used[-64:]).most_common(1)[0][0] == accepted


def test_mtp_retries_a_depth_whose_trial_was_stalled():
    c, row = _native_mtp([[0.018] * 8, [0.021] * 8])
    row.remaining, row.stats.draft[:], stalls, used = None, [_Ema(0.97, 100) for _ in range(3)], 3, []
    while row.stats.tokens < 4096:
        plan = c.plan([row])
        if plan.kind == "plain":
            c.record_plain([row], plan.length, plan.length * 0.014, 0.014)
            continue
        depth = plan.rows[0].length
        seconds = (0.018, 0.021, 0.0245)[depth - 1]
        c.record_round(plan, [row], [depth], seconds = seconds)
        stalled = depth == 3 and stalls > 0
        stalls -= stalled
        c.observe_interval(1.0 if stalled else seconds)
        used.append(depth)
    assert Counter(used[-64:]).most_common(1)[0][0] == 3


def test_mtp_tries_an_unpriced_depth_while_copies_win():
    c, row = _native_mtp([[0.030] * 4, [0.032] * 4], plain = 0.050)
    row.stats.draft[:], row.stats.copy = [_Ema(0.99, 100) for _ in range(3)], _Ema(0.99, 100)
    row.copy_available, c.verify_cost[1], c._credit = 1, {2: _Ema(0.018, 2)}, 0.1
    plan = c.plan([row])
    assert plan.rows == (RowPlan("draft", 3),) and plan.mtp_probe


def test_mtp_copy_probes_back_off_without_mutating_shared_backoff():
    c, row = _native_mtp([[0.008] * 3], depth = 1, plain = 0.020)
    c._credit, row.copy_available = 1.0, 6
    row.stats.copy = _Ema(0.02, 10)
    c.verify_cost[1] = {5: _Ema(0.100, 2), 7: _Ema(0.100, 2)}
    probe = c.plan([row])
    assert probe.mtp_probe and probe.rows[0].source == "copy"
    c.record_round(probe, [row], [0], seconds = 0.100)
    assert row.stats.mtp.copy_retry_at == 2 * c._base_backoff and row.stats.backoff["copy"] == c._base_backoff


@pytest.mark.parametrize("prose, draft, native", [(0, 0.018, True), (250, 0.018, True), (250, 0.040, True), (250, 0.018, False)])
def test_mtp_reply_scores_the_copies_it_did_not_run(prose, draft, native):
    passage = list(range(100, 228))
    script = ((passage[:5] + [9]) * 50)[:prose] + passage
    at, copied = 0, []
    c = DraftController(max_depth = 1)
    if native:
        c._mtp_costs = {1: deque([draft] * 4)}
    c.plain_cost[1], c.copy_acceptance = _Ema(0.014, 2), _Ema(0.05, 200)
    row = S._Row(S.EngineRow(None, 1, [7, *passage, 8], max_tokens = 1000), c)
    row.draft = SimpleNamespace(ready = True)
    seed, record_plain = row.state.stats.copy.count, c.record_plain
    c.observe_interval = lambda _: None
    c.record_plain = lambda rows, steps, *_: record_plain(rows, steps, steps * 0.014, 0.014 if steps > 2 else None)

    def step(*_, ahead = 0):
        nonlocal at
        at += 1
        return S.mx.array([script[at - 1]]), None, S.mx.zeros((1, 1, 1))

    def verify(plan, states):
        nonlocal at
        spec, count = plan.rows[0], int(draft < 0.020)
        if spec.source == "copy":
            offer = row.proposer.propose(row.tokens, spec.length)
            count = next((i for i, token in enumerate(offer) if token != script[at + i]), len(offer))
            copied.append((at, count))
        seconds = draft if spec.source == "draft" else 0.018 + 0.0025 * spec.length
        c.record_round(plan, states, [count], seconds = seconds)
        at += count + 1
        return [row.take(script[at - count - 1 : at])]

    engine = _bare_engine(S.SpeculativeEngine, controller = c, cache = [], _rows = [row], _step = step, _round = verify,
                          _stream = S.mx.cpu, drafter = SimpleNamespace(push = lambda *_: None))
    while at < len(script) - 17:
        row.max_tokens = row.emitted + len(script) - at
        start, previous = at, row.state.stats.copy.value
        tokens = [t for out in engine.step() for t in out.tokens]
        assert tokens == script[start:at]
        if start >= prose + 8:
            assert row.state.stats.copy.value >= previous
    late = sum(count for start, count in copied if start >= prose)
    assert (late > 70) == native, late
    assert sum(start < prose for start, _ in copied) < 10
    assert row.state.stats.copy.count - seed <= at


@pytest.mark.parametrize("emitted, samples", [([5, 9, 7], [1, 0]), ([5], [1]), ([5, 6, 7, 8], [1, 1, 1])])
def test_mtp_unused_offer_is_scored_like_a_copy_round(emitted, samples):
    c = DraftController(max_depth = 3, max_copy = 3)
    c._mtp_costs = {}
    row = S._Row(S.EngineRow(None, 4, [1, 2, 3, 4, 5, 6, 7, 1, 2, 3]), c)
    row.state.stats.copy = Mock()
    shared = c.copy_acceptance.value, c.copy_acceptance.count
    c.plan = lambda _: RoundPlan("round", rows = (RowPlan("draft", 3),))
    engine = _bare_engine(SpeculativeEngine, controller = c, lm = SimpleNamespace(), _rows = [row], _round = lambda *_: [row.take(emitted)])
    list(engine.step())
    assert [call.args[0] for call in row.state.stats.copy.update.call_args_list] == samples
    assert (c.copy_acceptance.value, c.copy_acceptance.count) == shared


def test_mtp_short_tail_without_an_eligible_price_uses_plain():
    c, row = _native_mtp([[], [], [0.010] * 2])
    c.plain_cost.clear()
    c._warmup.clear()
    row.remaining, row.copy_available = 3, 1
    assert c.plan([row]) == RoundPlan("plain", 3)


def test_mtp_defers_prompt_replay_without_losing_ragged_prefixes_or_tail_gaps(monkeypatch):
    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import MTPDrafter

    drafter = object.__new__(MTPDrafter)
    drafter.max_lag = 2
    prepared, forwards = [], []
    drafter._shortlist = SimpleNamespace(prepare = lambda: prepared.append(True))
    monkeypatch.setattr(drafter, "new_cache", list)

    def forward(cache, tokens, hidden, positions):
        forwards.append((tokens.tolist(), hidden.tolist(), positions.tolist()))
        return positions.astype(mx.float32)[..., None]

    monkeypatch.setattr(drafter, "_forward", forward)
    first, _ = drafter.start([1, 2, 3, 4, 5], mx.arange(5)[None, :, None], 6)
    second, _ = drafter.start([21, 22, 23], mx.arange(3)[None, :, None], 24)
    assert not prepared and not forwards
    assert first.ready and second.ready
    drafter.push(first, list(range(7, 14)), mx.arange(5, 12)[:, None])
    assert first.pending_pairs == 7 and second.pending_pairs == 3
    assert drafter.catch_up([], [first, second]) == 10
    seen = [[], []]
    for tokens, hidden, positions in forwards:
        assert max(map(len, tokens)) <= 2
        for row in range(2):
            seen[row].extend((token, h[0], position) for token, h, position in zip(tokens[row], hidden[row], positions[row]) if token)
    assert seen == [
        [(2, 0, 0), (3, 1, 1), (4, 2, 2), (5, 3, 3), (6, 4, 4), (12, 10, 10), (13, 11, 11)],
        [(22, 0, 0), (23, 1, 1), (24, 2, 2)],
    ]
    assert first.position == 12 and second.position == 3
    assert first.last.tolist() == [[[11]]] and second.last.tolist() == [[[2]]]
    assert first.pending_pairs == second.pending_pairs == 0
    assert not prepared


def test_a_context_drafter_drafts_the_next_block_ahead_until_a_push_overtakes_it():
    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import ContextDrafter, ContextRow
    sizes, drafter, row = [], object.__new__(ContextDrafter), ContextRow([])
    drafter.max_lag, drafter.max_depth, drafter._selector = 64, 3, None
    drafter.trained_depth = drafter.extended_depth = 3
    # Each draft encodes its block's anchor and context length.
    drafter._draft = lambda pending, context, cache, size, sampler, dtype: sizes.append(size) or mx.array([[100 * pending + 10 * context.shape[1] + i for i in range(size - 1)]])
    drafter.push(row, [1, 2], mx.zeros((2, 4)))
    drafter.prefetch([row, None])
    assert row.ready and drafter.draft([], [row, None], 2, []).tolist() == [[220, 221], [0, 0]] and sizes == [4] and not row.ready
    drafter.push(row, [3], mx.zeros((1, 4)))
    drafter.prefetch([row])
    drafter.push(row, [4], mx.zeros((1, 4)))
    assert drafter.draft([], [row], 2, []).tolist() == [[410, 411]] and sizes == [4, 4, 3]


def test_a_context_drafter_drafts_from_the_block_that_moves_a_long_backlog_into_its_cache():
    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import ContextDrafter, ContextRow
    sizes, drafter, row = [], object.__new__(ContextDrafter), ContextRow([])
    drafter.max_lag, drafter.max_depth, drafter._selector = 64, 3, None
    drafter.trained_depth = drafter.extended_depth = 3
    drafter._draft = lambda pending, context, cache, size, sampler, dtype: sizes.append(size) or mx.array([[100 * pending + 10 * context.shape[1] + i for i in range(size - 1)]])
    drafter.push(row, [1], mx.zeros((63, 4)))
    assert row.ready and row.prefetched is None and not sizes and not row.flushed
    # A prompt past the backlog drafts its first round at once, from the full block that moved it.
    drafter.push(row, [5], mx.zeros((64, 4)))
    assert row.ready and not row.features and sizes == [4] and row.flushed
    assert drafter.draft([], [row], 3, []).tolist() == [[1770, 1771, 1772]] and sizes == [4] and not row.flushed


def test_a_context_drafter_serves_a_prefetched_block_of_the_requested_depth_unsliced():
    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import ContextDrafter, ContextRow
    drafter = object.__new__(ContextDrafter)
    drafter.max_lag, drafter.max_depth, drafter._selector = 64, 3, None
    drafter.trained_depth = drafter.extended_depth = 3
    drafter._draft = lambda pending, context, cache, size, sampler, dtype: mx.arange(size - 1)[None]
    def ready():
        row = ContextRow([])
        drafter.push(row, [1, 2], mx.zeros((2, 4)))
        drafter.prefetch([row])
        row.prefetched_confidence = mx.full((1, 3), 0.5)
        return row
    row = ready()
    block, confidence = row.prefetched, row.prefetched_confidence
    assert drafter.draft([], [row], 3, []) is block and drafter.confidence == [confidence]
    row = ready()
    block, confidence = row.prefetched, row.prefetched_confidence
    served = drafter.draft([], [row], 2, [])
    assert served is not block and served.tolist() == block[:, :2].tolist()
    assert drafter.confidence[0] is not confidence and drafter.confidence[0].shape == (1, 2)
    first, second = ready(), ready()
    assert drafter.draft([], [first, second], 3, []).tolist() == [[0, 1, 2], [0, 1, 2]]


def test_drafter_layers_submit_their_output_when_built_in_eval_mode(monkeypatch):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("needs real mlx.nn.Module: dict-backed children and the training flag")
    import mlx.core as mx
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference

    class Layer(nn.Module):
        def __init__(self, mlp = True):
            super().__init__()
            self.self_attn = nn.Linear(4, 4)
            if mlp:
                self.mlp = nn.Linear(4, 4)

        def __call__(self, x):
            return self.mlp(self.self_attn(x)) if hasattr(self, "mlp") else self.self_attn(x)

    model, submitted = nn.Module(), []
    model.layers = [Layer(), Layer(mlp = False), Layer()]
    model.eval()
    monkeypatch.setattr(inference.mx, "async_eval", lambda *arrays: submitted.extend(arrays))
    x = mx.ones((1, 4))
    expected = [layer(x) for layer in model.layers]  # before reclassing
    assert inference.submitted_drafter_layers(model) == 2 and type(model.layers[1]) is Layer
    outputs = [layer(x) for layer in model.layers]
    assert all(mx.array_equal(out, want).item() for out, want in zip(outputs, expected))
    assert len(submitted) == 2 and submitted[0] is outputs[0] and submitted[1] is outputs[2]
    model.layers[0].train()
    model.layers[0](x)
    assert len(submitted) == 2
    # Inside a function transformation, where submitting is refused, the layer still returns its output.
    monkeypatch.setattr(inference.mx, "async_eval", lambda *arrays: (_ for _ in ()).throw(ValueError("transform")))
    assert mx.array_equal(model.layers[2](x), expected[2]).item()


def test_prepared_plans_preserve_controller_state_and_choices():
    import copy
    import importlib
    import pickle
    # Pickle resolves classes through sys.modules, which another module's MLX world may have re-imported since collection.
    spec = importlib.import_module("unsloth_zoo.mlx.speculative")
    DraftController, RowState, RoundPlan, RowPlan, _CycleCosts = (
        spec.DraftController, spec.RowState, spec.RoundPlan, spec.RowPlan, spec._CycleCosts)
    controller = DraftController(max_depth = 3, min_window = 3, probe_every = 5, stale_after = 8)
    controller.trims = True
    states = [RowState(controller.new_reply(), copy_available = 6), RowState(controller.new_reply())]
    controller.cycle_cost[2] = curve = _CycleCosts()
    curve.observe(2, 0.03)
    curve.observe(2, 0.03)
    curve.observe(4, 0.04)
    curve.observe(4, 0.04)
    baseline, original = copy.deepcopy((controller, states))
    for index in range(160):
        # Reaching a verify floor also changes the warmup list during planning.
        controller.min_rows = baseline.min_rows = 5 if index < 4 else 0
        before = pickle.dumps((controller, states))
        prepared = controller.prepare_plan(states)
        assert pickle.dumps((controller, states)) == before
        for c, s in ((controller, states), (baseline, original)):
            c.observe_cycle(RoundPlan("round", rows = (RowPlan("draft", 3),) * 2, trim = True), s, 0.04)
        actual, expected = controller.plan(states, prepared), baseline.plan(original)
        assert (actual is prepared.plan) == (prepared.cycle_ready == controller._cycle_ready(states))
        assert actual == expected
        assert pickle.dumps((controller, states)) == pickle.dumps((baseline, original))
        for c, s in ((controller, states), (baseline, original)):
            if actual.kind == "round":
                c.record_round(actual, s, [min(r.length, (index + i) % 4) for i, r in enumerate(actual.rows)],
                               seconds = 0.04, draft_seconds = 0.006)
            else:
                c.record_plain(s, actual.length, 0.02 * actual.length, 0.02)
    assert controller.cycle_cost[2].points[4][1] == 64


@pytest.mark.parametrize("settle_each_reply", [False, True])
def test_sized_budget_retries_probes_before_pricing_their_first_use(settle_each_reply):
    budget = SizedTreeBudget({3: 0.014, 5: 0.016}, settle_each_reply = settle_each_reply)
    nodes = [(0.9, 1)] * 4
    budget.reply_round(object())
    for _ in range(1, budget.PROBE_EVERY):
        assert budget.size(nodes) == 5
        budget.observe(5, (), 0.016)
    assert budget.size(nodes) == 3
    budget.observe(3, (), 0.25, first_use = not settle_each_reply)
    assert budget.samples[3] == 0 and budget.size(nodes) == 3
    budget.observe(3, (), 0.014)
    assert budget.samples[3] == 1 and list(budget._durations[3]) == pytest.approx([0.014])


def test_a_sized_tree_budget_verifies_the_rows_its_lattice_pays_for():
    budget = SizedTreeBudget({3: 1.0, 4: 1.1, 5: 1.2})
    assert budget.choose() == 5
    # Confident nodes pay for every row; hopeless ones for none past the narrowest.
    assert budget.size([(0.9, 1), (0.9, 2), (0.9, 3), (0.9, 4)]) == 5
    assert budget.size([(0.1, 1), (0.01, 2), (0.01, 3), (0.01, 4)]) == 3
    budget.pinned = 4
    assert budget.size([(0.9, 1), (0.9, 2), (0.9, 3), (0.9, 4)]) == 4 and budget.size([(0.9, 1)]) == 2
    budget.pinned = 0
    # At the rate rounds ran at, a poor lattice stops paying for the rows its own best ratio would take.
    nodes, poor = [(0.9, 1), (0.6, 2), (0.6, 3), (0.6, 4)], [(0.25, depth) for depth in range(1, 5)]
    budget = SizedTreeBudget({3: 1.0, 5: 1.2})
    for cycle in range(budget.RATE_ROUNDS):
        assert budget.size(poor) == (5 if (cycle + 1) % budget.PROBE_EVERY else 3)   # every few rounds measure the other width
        budget.observe(5, {1, 2, 3}, 1.2)
    assert budget.size(poor) == 3 and budget.size(nodes) == 5
    assert budget.size([(0.5, 1), (0.5, 2), (0.37, 3), (0.37, 4)]) == 5   # pays at the wide rounds' rate, not at the narrow cycle's
    budget = SizedTreeBudget({3: 2.0, 5: 4.0})
    for cycle in range(budget.RATE_ROUNDS):
        assert budget.size(nodes) == (3 if (cycle + 1) % budget.PROBE_EVERY else 5)
        budget.observe(3, set(), 2.0)
    assert budget.size(nodes) == 5
    budget = SizedTreeBudget({3: 1.0, 4: 2.0, 5: 3.0})
    budget.observe(3, (), 2.0)
    assert budget.live[3].value == 2.0 and budget._cost(3) == 2.0 and budget._cost(5) == 6.0
    # Trees of the narrowest width are the floor, even when no wider one is on offer.
    assert SizedTreeBudget({3: 1.0}).size([(0.0, 1), (0.0, 2)]) == 3
    assert SizedTreeBudget({3: 1.0, 4: 1.0}).size([(0.9, 1)]) == 3
    # Every width gets measured, often until each has its samples and rarely after; the rest stay the budget's choice.
    budget, picks = SizedTreeBudget({3: 1.0, 4: 1.0, 5: 1.0}), []
    for cycle in range(128):
        picks.append(budget.size([(0.9, 1), (0.9, 2), (0.9, 3), (0.9, 4)]))
        budget.observe(picks[-1], {1, 2, 3, 4}, 1.0)
    assert [picks[round - 1] for round in range(8, 65, 8)] == [3, 4] * 4 and picks[127] == 3
    assert {pick for round, pick in enumerate(picks, 1) if round % 8 or round > 64 and round % 64} == {5}


@pytest.mark.parametrize("frontier", [False, True])
@pytest.mark.parametrize("served, served_most", [
    ({3: 0.016, 4: 0.0172, 5: 0.019, 6: 0.020, 7: 0.021, 8: 0.022}, 3),
    ({3: 0.0184, 4: 0.01855, 5: 0.0190, 6: 0.0200, 7: 0.0210, 8: 0.0220}, 4),
])
def test_a_width_its_prior_prices_too_high_is_served_once_timed_cheaper(frontier, served, served_most):
    budget = SizedTreeBudget({3: 1.25, 4: 1.31, 5: 1.12, 6: 1.18, 7: 1.24, 8: 1.3}, frontier = frontier, settle_each_reply = frontier)
    nodes = [(0.6, 1), (0.25, 2), (0.05, 2), (0.04, 3), (0.03, 3), (0.02, 4), (0.01, 4)]
    chosen = Counter()
    for round in range(600):
        if round % 50 == 0:
            budget.reply_round(object())
        rows = budget.size(nodes)
        chosen[rows] += round >= 300
        budget.observe(rows, [0], served[rows])
    assert chosen.most_common(1)[0][0] == served_most and chosen[served_most] > 270
    assert min(budget.samples.values()) >= budget.PROBE_SAMPLES
    from unsloth_zoo.mlx.speculative import _verify_work
    assert _verify_work(3, 0, True) < _verify_work(4, 0, True) < _verify_work(5, 0, True)


def test_a_frontier_budget_prices_a_width_by_its_first_timing():
    budget = SizedTreeBudget({5: 1.12, 6: 1.18}, frontier = True)
    for rows, seconds in ((5, 0.019), (6, 0.0185)):
        budget.observe(rows, [0], seconds)
    assert budget._prices == {5: pytest.approx(0.019), 6: pytest.approx(0.0185)}
    for _ in range(200):
        budget.size([(0.5, 1)] * 5)
        budget.observe(5, [0], 0.019)
    assert budget._prices[6] == pytest.approx(0.0185)
    budget.observe(6, [0], 0.017)
    assert budget._prices[6] == pytest.approx(0.017)


@pytest.mark.parametrize("frontier", [False, True])
def test_sized_tree_budget_reprices_slow_short_replies(frontier):
    budget = SizedTreeBudget({5: 1.0}, frontier = frontier, settle_each_reply = frontier)
    for seconds in (0.010, 0.065):
        for _ in range(16):
            budget.reply_round(object())
            for _ in range(4):
                budget.size([(0.9, 1)] * 4)
                budget.observe(5, (), seconds)
        assert budget._cost(5) == pytest.approx(seconds)


def test_deepened_cycle_prices_each_served_width():
    controller = DraftController(max_depth = 4)
    controller.trims, controller.deepened_profile = True, (1.0, {1: 0.9, 5: 1.1})
    controller._deepened_baseline = (4, 0.02)
    for width, seconds in ((5, 0.025), (1, 0.009), (5, 0.025), (5, 0.030)):
        controller._deepened_pending = (1, 1)
        plan = RoundPlan("round", rows = (RowPlan("draft", width - 1),), trim = True, controller_depth = 1)
        controller.observe_cycle(plan, (), seconds)
    assert controller._deepened_seconds(None, 1) == pytest.approx(0.009)
    assert 0.025 < controller._deepened_seconds(None, 5) < 0.030


def test_tree_calibration_refits_each_depth_from_the_children_of_accepted_rows():
    import math
    import mlx.core as mx
    import numpy as np
    rng, calibration, truth = random.Random(0), TreeCalibration(3), ((-1.0, 0.5), (1.0, 1.5))
    prior = calibration.parameters
    assert np.allclose(prior, [[TreeCalibration.PRIOR[0]] * 3, [TreeCalibration.PRIOR[1]] * 3])
    for cycle in range(16 * calibration.REFIT_EVERY):
        # A chain of rows 1, 2 and 4 and row 1's hopeless sibling: a row is accepted at its depth's rate, under an accepted parent.
        qs = [rng.uniform(0.05, 0.95) for _ in range(3)]
        rates = [1 / (1 + math.exp(-(a + b * math.log(q / (1 - q))))) for (a, b), q in zip(truth, qs)]
        path = [0] + ([1, 2][: 1 + (rng.random() < rates[1])] if rng.random() < rates[0] else [])
        rows = 5 if cycle < 20 else 4   # row 4, at the third depth, in too few rounds to fit
        calibration.observe([0, 1, 2, 1, 3][:rows], [-1, 0, 1, 0, 2][:rows], [0.0, *map(math.log, qs[:2]), -30.0, -0.1][:rows], path)
        if cycle + 2 == calibration.REFIT_EVERY:
            assert calibration.parameters is prior
    assert abs(calibration.alpha[0] + 1.0) < 0.4 and abs(calibration.beta[0] - 0.5) < 0.2
    assert abs(calibration.alpha[1] - 1.0) < 0.4 and abs(calibration.beta[1] - 1.5) < 0.4
    assert (calibration.alpha[2], calibration.beta[2]) == TreeCalibration.PRIOR and calibration._seen[2] < calibration.MIN_RECORDS
    assert calibration.parameters.shape == (2, 3) and calibration.parameters.dtype == mx.float32
    assert np.allclose(calibration.parameters, [calibration.alpha, calibration.beta], atol = 1e-6)
    # Records far from the fit, sure nodes all rejected, where a free Newton step leaves any sane fit and comes back.
    calibration = TreeCalibration(2)
    for _ in range(2 * calibration.REFIT_EVERY):
        calibration.observe([0, 1, 1], [-1, 0, 0], [0.0, 0.0, 0.0], [0])
    alpha, beta = calibration.alpha[0], calibration.beta[0]
    assert 1 / (1 + math.exp(-(alpha + beta * 13.8))) < 0.1 and -8 <= alpha < 0 and 0.4 <= beta < 1
    # Records all one way move a depth off the prior only as far as they outweigh it.
    calibration = TreeCalibration(1)
    for _ in range(4 * calibration.REFIT_EVERY):
        calibration.observe([0, 1], [-1, 0], [0.0, math.log(0.5)], [0, 1])
    assert 3.0 < calibration.alpha[0] < 4.2
    # One confident q, a quarter accepted: undamped Newton steps landed at the bounds and promised acceptance near 1.
    calibration, logq = TreeCalibration(1), math.log(1 / (1 + math.exp(-4.0)))
    for round_ in range(4 * calibration.REFIT_EVERY):
        calibration.observe([0, 1], [-1, 0], [0.0, logq], [0, 1] if round_ % 4 == 0 else [0])
        if (round_ + 1) % calibration.REFIT_EVERY == 0:
            promised = 1 / (1 + math.exp(-(calibration.alpha[0] + 4.0 * calibration.beta[0])))
            assert promised < 0.5 and calibration.beta[0] >= 0.4 and (round_ < calibration.REFIT_EVERY or abs(promised - 0.25) < 0.04), (round_, promised)


def test_a_temperature_whose_scores_overflow_drafts_without_noise():
    from unsloth_zoo.mlx.speculative import ContextDrafter

    drafter = SimpleNamespace(_vocab_size = 9, tree_noise_share = 0.25)
    noise = lambda t: ContextDrafter._tree_noise(drafter, SimpleNamespace(tree_sampling = (1, 1.0 / t), emitted = 2))
    assert noise(0.5) == (1, 2, 2.0, 0.25, 9) and noise(1e-40) is None


def test_the_ranked_head_leaves_extreme_sampling_to_the_sampler(monkeypatch):
    monkeypatch.setattr(I, "_fast_verify_held", lambda model: True)
    monkeypatch.setattr(S.mx.metal, "is_available", lambda: True)
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():  # torch has no uint64 addition; which requests are served does not depend on the keys
        monkeypatch.setattr(S, "_ranked_position_keys", lambda seed, positions: positions)
    engine = SimpleNamespace(_invariant = True, lm = None)
    drafted = SimpleNamespace(seed_tokens = None, tokens = S.mx.array([1, 2]), block = SimpleNamespace(depth = S.mx.array([0, 1])))

    def served(**changed):
        sample = SimpleNamespace(**{"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "seed": 3, **changed})
        row = SimpleNamespace(processors = None, scores = None, greedy = False, normalizes = True, sample = sample, emitted = 0)
        return S.SpeculativeEngine._ranked_head_request(engine, row, drafted) is not None

    assert served() and served(top_p = 0) and served(top_p = 1.0)
    for changed in ({"temperature": 1e-40}, {"temperature": 1e38}, {"top_k": 0}, {"top_k": 65}, {"top_p": 1e-46}, {"top_p": 1 - 1e-8}):
        assert not served(**changed), changed
    greedy = SimpleNamespace(processors = None, scores = None, greedy = True, normalizes = True)
    for shortlist, asked in ((None, False), ("1", False), ("0", True)):
        monkeypatch.delenv("UNSLOTH_MLX_VERIFY_HEAD_SHORTLIST", raising = False)
        if shortlist:
            monkeypatch.setenv("UNSLOTH_MLX_VERIFY_HEAD_SHORTLIST", shortlist)
        assert (S.SpeculativeEngine._ranked_head_request(engine, greedy, drafted) is not None) == asked, shortlist


@pytest.mark.parametrize("widths, outcome, pinned", [
    ((4, 6), [[1]], [4, 6]), ((4, 6), None, [4]), ((4, 6), RuntimeError("no such kernel"), [4]),
    ((4, 6), ValueError("no such kernel in this threadgroup size"), [4]),
    ((4, 6), RuntimeError("[METAL] Command buffer execution failed: GPU Timeout"), [4]), ((), [[1]], [])])
@pytest.mark.parametrize("sized", [True, False])
def test_warming_the_ranked_head_leaves_the_greedy_setup_alone(monkeypatch, widths, outcome, pinned, sized):
    work = {4: 1.0, 6: 1.1, 8: 1.2}
    drafter = SimpleNamespace(tree_budget = S._tree_budgets(SizedTreeBudget, work), sized_trees = sized)
    engine, budget, rounds, added = _attention_steps(drafter), drafter.tree_budget, [], []
    engine._invariant, engine._rows[0].draft, engine.add = True, SimpleNamespace(ready = True, tree_rows = 0), added.append
    refused = []
    monkeypatch.setattr(I, "ranked_head_widths", lambda lm, offered: widths)
    monkeypatch.setattr(I, "refuse_ranked_head", refused.append)
    monkeypatch.setattr(S.mx, "synchronize", lambda *_: None)

    def run(plan, states):
        trial = drafter.tree_budget
        rounds.append(trial.pinned)
        assert plan.tree == engine._rows[0].draft.tree_rows == (8 if sized else trial.pinned) and trial not in (budget, budget.sampled)
        trial.observe(trial.pinned, (), 9.0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    engine._round = run
    with pytest.raises(RuntimeError, match = "GPU Timeout") if "Command buffer" in str(outcome) else nullcontext():
        S._warm_ranked_head(engine, drafter, lambda: "its own row")
    assert rounds == pinned and added == ["its own row"] * bool(widths) and drafter.tree_budget is budget
    assert refused == [engine.lm] * ("no such kernel" in str(outcome))
    assert not any(n for kind in (budget, budget.sampled) for n in kind.samples.values())


def test_ranked_head_uses_the_redrafted_tree_after_a_cut(monkeypatch):
    mx = S.mx
    monkeypatch.setattr(mx, "stream", nullcontext)
    budget = SizedTreeBudget({3: 1.0, 5: 2.0})
    budget.pinned = 3
    row = SimpleNamespace(draft = S.ContextRow([]))
    ctrl = DraftController(max_depth = 7)
    wide, narrow = mx.array([0, 1, 2, 3, 1]), mx.array([0, 1, 1])

    def tree(_, rows):
        return SimpleNamespace(tokens = mx.arange(rows), score = mx.zeros(rows),
                               block = SimpleNamespace(depth = wide if rows == 5 else narrow))

    def verify(tokens, block, size):
        if size is not None:
            size()
        assert I._VERIFY_STATE.ranked_head is narrow
        raise RuntimeError("verified the redraft")

    drafter = SimpleNamespace(tree = tree, tree_budget = budget, sized_trees = False)
    engine = _bare_engine(SpeculativeEngine, _rows = [row], controller = ctrl, drafter = drafter,
                          _stream = None, _verify_tree = verify,
                          _ranked_head_request = lambda row, drafted: drafted.block.depth)
    with pytest.raises(RuntimeError, match = "verified the redraft"):
        engine._tree_round(RoundPlan("round", tree = 5), [RowState(ctrl._reply_stats())])


def test_sampled_and_greedy_replies_size_their_trees_apart():
    drafter = object.__new__(S.ContextDrafter)
    drafter.tree_budget = budget = S._tree_budgets(S.SizedTreeBudget, {3: 1.0, 8: 1.3})
    greedy, sampled = object.__new__(SpeculativeEngine), object.__new__(SpeculativeEngine)
    for engine, temperature in ((greedy, 0.0), (sampled, 0.7)):
        engine.drafter, engine._rows = drafter, [SimpleNamespace(sample = SimpleNamespace(temperature = temperature))]
    for engine, expected in ((sampled, budget.sampled), (greedy, budget), (sampled, budget.sampled)):
        assert engine._tree_budget() is expected and drafter.tree_budget is budget
    drafter.tree_budget = None
    assert sampled._tree_budget() is greedy._tree_budget() is None


def test_a_sized_budget_hands_the_controller_poor_drafts():
    controller = DraftController(max_depth = 7)
    controller.trims = True

    def planned(budget, stats):
        engine = object.__new__(SpeculativeEngine)
        draft = SimpleNamespace(tree_rows = None, prefetched_tree = None)
        engine.drafter = SimpleNamespace(trained_depth = 7, tree_budget = budget)
        engine.lm = SimpleNamespace(_unsloth_tree_verify = True)
        engine.controller = controller
        engine.cache = []
        engine._rows = [SimpleNamespace(draft = draft, sample = SimpleNamespace(temperature = 0), processors = [], history_only = True)]
        plan = RoundPlan("round", rows = (RowPlan("draft", 7),), split = True, trim = True)
        return engine._tree_plan(plan, [RowState(stats)]).tree, draft.tree_rows

    def reply(rate, stats = None):
        stats = controller.new_reply() if stats is None else stats
        for position in range(7):
            stats.draft[position].value = rate
            stats.draft_seen[position] = True
        return stats

    sized, good, poor = SizedTreeBudget({3: 1.0, 8: 1.0}), reply(0.8), reply(0.3)
    assert good.expected(RowPlan("draft", 7)) > 2 > poor.expected(RowPlan("draft", 7))
    assert planned(sized, good) == (8, 8) and planned(sized, poor) == (0, 0)
    # Drafts recovering in a later round win the row back.
    for position in range(7):
        poor.draft[position].value = 0.8
    assert planned(sized, poor) == (8, 8)
    from unsloth_zoo.mlx import speculative
    for dense, remaining in ((False, 64), (True, 64), (True, 2)):
        fresh = DraftController(max_depth = 7)
        row = speculative._Row(speculative.EngineRow(None, 1, [1, 2], max_tokens=remaining + 1), fresh)
        reply(0.8, row.state.stats)
        row.draft = SimpleNamespace(ready=True, tree_rows=0, prefetched_tree=None)
        engine = _bare_engine(SpeculativeEngine, controller=fresh, cache=[], _rows=[row],
                              lm=SimpleNamespace(_unsloth_tree_verify=True),
                              drafter=SimpleNamespace(trained_depth=7, tree_budget=SizedTreeBudget({8: 1.0}, compare_chain=dense)))
        seen, calls = [], []
        row.proposer.propose = lambda toks, n, c=calls: c.append(1) or [7, 8]
        engine._round = lambda plan, states: seen.append((plan.tree, plan.tree or plan.width, row.draft.tree_rows, states[0].copy_available)) or [row.take([2, 3])]
        assert next(engine.step()).tokens == [2, 3] and seen == [(8, 8, 8, 2 * dense)] and bool(calls) == dense


def test_sized_tree_sampling_compares_timed_trees_against_plain():
    state = RowState(DraftController(max_depth = 7).new_reply())
    for value in state.stats.draft:
        value.value = 0.2
    costs = {3: 1.0, 8: 1.3}
    assert SizedTreeBudget(costs).yields_to_controller(state, 7)
    for seconds, should_yield in ((0.02, False), (0.04, True)):
        budget = SizedTreeBudget(costs, plain_prior = 0.015)
        for _ in range(budget.PROBE_SAMPLES):
            assert not budget.yields_to_controller(state, 7)
            budget.observe(8, [2], seconds)
        assert budget.yields_to_controller(state, 7) == should_yield
        assert budget.yields_to_controller(state, 7, 0.005)
        assert not budget.yields_to_controller(state, 7, 0.03)

    budget = SizedTreeBudget(costs, plain_prior = 0.015)
    for _ in range(budget.RATE_ROUNDS):
        assert not budget.yields_to_controller(state, 7)
        width = budget.size([(0.4, 1)] * 7)
        budget.observe(width, (), 0.2, first_use = True)
    assert budget.yields_to_controller(state, 7)


def test_a_sized_budget_yields_while_its_trees_emit_slower_than_plain_steps():
    # Import all names at once: after a re-import, collection-time names belong to an older module.
    from unsloth_zoo.mlx.speculative import (
        ContextDrafter, DraftController, RoundPlan, RowPlan, RowState, SizedTreeBudget, SpeculativeEngine, _Ema,
        _initial_tree_rows,
    )
    controller = DraftController(max_depth = 7)
    budget = SizedTreeBudget({3: 1.0, 8: 1.3})
    engine = object.__new__(SpeculativeEngine)
    engine.drafter = SimpleNamespace(trained_depth = 7, tree_budget = budget)
    engine.lm, engine.controller, engine.cache = SimpleNamespace(_unsloth_tree_verify = True), controller, []
    engine._rows = [SimpleNamespace(draft = SimpleNamespace(tree_rows = None, prefetched_tree = None), history_only = True,
                                    sample = SimpleNamespace(temperature = 0), processors = [])]

    def reply(rate):
        stats = controller.new_reply()
        for position in range(7):
            stats.draft[position].value, stats.draft_seen[position] = rate, True
        return stats

    def yields(stats):
        plan = RoundPlan("round", rows = (RowPlan("draft", 7),), split = True, trim = True)
        return not engine._tree_plan(plan, [RowState(stats)]).tree

    def rounds(stats, accepted, seconds, count = 8, first_use = False):
        for _ in range(count):
            budget.reply_round(stats)
            budget.observe(3, list(range(accepted)), seconds, first_use)
            stats.tokens += accepted + 1

    poor = reply(0.45)
    assert [yields(poor) for _ in range(4)] == [True] * 3 + [False]
    controller.plain_cost[1] = _Ema(0.01, 2)
    rounds(poor, 1, 0.016, first_use = True)
    assert not budget._recent[0].count
    assert [yields(poor) for _ in range(4)] == [True] * 3 + [False]
    rounds(poor, 1, 0.016, count = 1)
    assert [yields(poor) for _ in range(7)] == [True] * 6 + [False]
    rounds(poor, 0, 0.016, count = 1, first_use = True)
    assert [yields(poor) for _ in range(7)] == [True] * 6 + [False]
    rounds(poor, 2, 0.016, count = 14)
    assert budget._rate() is None and not yields(poor)
    rounds(poor, 2, 0.016, count = 1)
    assert not yields(poor)
    rounds(poor, 0, 0.3, count = 2)
    assert not yields(poor) and not yields(reply(0.45))
    controller.plain_cost[1] = _Ema(0.005, 2)
    assert yields(poor)
    controller.plain_cost[1] = _Ema(0.01, 2)
    drafter = object.__new__(ContextDrafter)
    drafter.tree_budget, drafter.trained_depth = budget, 7
    first = SimpleNamespace(drafts = True, sampling = SimpleNamespace(temperature = 0), processors = [], cache = [],
                            max_tokens = None, emitted = 0)
    for ema in controller.draft_acceptance:
        ema.value = 0.45
    assert _initial_tree_rows(engine.lm, controller, drafter, first) == 8
    indexer = SimpleNamespace(block_topk = 15, compress_ratio = 128)
    sparse = SimpleNamespace(_unsloth_tree_verify = True, model = SimpleNamespace(layers = [SimpleNamespace(self_attn = SimpleNamespace(indexer = indexer))]))
    for offset, rows in ((2039, 8), (2040, 0)):   # a tree fits while every row attends its whole prefix
        assert _initial_tree_rows(sparse, controller, drafter, SimpleNamespace(**{**vars(first), "cache": [SimpleNamespace(offset = offset)]})) == rows
    controller.plain_cost[1] = _Ema(0.01)
    assert yields(poor) and _initial_tree_rows(engine.lm, controller, drafter, first) == 0
    controller.plain_cost[1] = _Ema(0.01, 2)
    rounds(reply(0.45), 0, 0.016, count = 40)
    assert yields(poor)
    rounds(reply(0.45), 0, 0.016, count = 64)
    assert [yields(poor) for _ in range(5)] == [True, True, True, False, False]
    budget.observe(3, [], 0.016)
    assert [yields(poor) for _ in range(7)] == [True] * 6 + [False]
    budget.observe(8, [0, 1, 2, 3, 4], 0.016, first_use = True)
    assert budget._rate() * 0.01 < 1 and not yields(poor)
    rounds(reply(0.45), 0, 0.016, count = 8)
    assert [yields(poor) for _ in range(3)] == [True] * 3
    controller.plain_cost[1] = _Ema(1.0, 2)
    assert not yields(poor)
    controller.plain_cost[1] = _Ema(0.01, 2)
    budget.observe(3, [], 0.016)
    assert [yields(poor) for _ in range(4)] == [True, True, True, False]
    for _ in range(5):
        budget.observe(3, [], 0.016)
        assert not all([yields(poor) for _ in range(49)])
    assert budget._probe_after == 48
    budget.observe(3, [], 0.016)
    engine._rows[0].history_only, asked = False, budget.yields
    assert yields(poor) and budget.yields == asked
    engine._rows[0].history_only = True
    for position in range(7):
        poor.draft[position].value = 0.6
    assert not yields(poor)


def test_plain_steps_count_toward_a_yielded_sized_budgets_next_tree_sample(monkeypatch):
    # One import for every name (see test_a_sized_budget_yields_while_its_trees_emit_slower_than_plain_steps).
    from unsloth_zoo.mlx.speculative import DraftController, RoundPlan, RowState, SizedTreeBudget, SpeculativeEngine
    budget, asked, ran = SizedTreeBudget({3: 1.0, 8: 1.3}), [], [None]
    stats = DraftController(max_depth = 7).new_reply()
    for position in range(7):
        stats.draft[position].value, stats.draft_seen[position] = 0.45, True
    monkeypatch.setattr(DraftController, "plan", lambda self, states, prepared = None: RoundPlan("plain", 256))

    def plain(length, states, waiting):
        asked.append(length)
        for _ in range(min(length, ran[0] or length)):
            yield [[1]]

    def step(tree, consumed = None):
        row = SimpleNamespace(uid = 0, finished = False, draft_n = 0, draft_n_accepted = 0, scores = None, speculates = False)
        state = RowState(stats)
        engine = _bare_engine(SpeculativeEngine, controller = DraftController(max_depth = 7), _rows = [row],
                              drafter = SimpleNamespace(tree_budget = budget), _plain = plain,
                              _states = lambda snapshot = False, skip_copy = False: [state], _extend = lambda plan, states: plan,
                              _direct_tree_plan = lambda states: (tree and budget.yields_to_controller(state, 7, 0.01), None)[1],
                              _materialize_deferred = lambda: None)
        return len(list(itertools.islice(engine.step(), consumed)))

    budget.observe(8, [], 0.02)
    assert step(True) == 3 and asked == [3]
    assert budget._yielded == 3 and not budget.yields_to_controller(RowState(stats), 7, 0.01)
    budget.observe(3, [], 0.016)
    ran[0] = 2
    assert step(True) == 2 and asked[-1] == 6 and budget._yielded == 2
    ran[0] = None
    assert step(False) == 256 and asked[-1] == 256 and budget._yielded == 2
    assert step(True, consumed = 3) == 3 and asked[-1] == 4 and budget._yielded == 5


def test_a_controller_capped_below_the_drafters_trained_depth_keeps_its_chain():
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    def plan_for(controller):
        engine = object.__new__(SpeculativeEngine)
        draft = SimpleNamespace(tree_rows = None, prefetched_tree = None)
        engine.drafter = SimpleNamespace(trained_depth = 7, tree_budget = SizedTreeBudget({3: 1.0, 8: 1.0}, plain_prior = 1.0))
        engine.lm = SimpleNamespace(_unsloth_tree_verify = True)
        engine.controller = controller
        engine.cache = []
        engine._rows = [SimpleNamespace(draft = draft, sample = SimpleNamespace(temperature = 0), processors = [], history_only = True)]
        plan = RoundPlan("round", rows = (RowPlan("draft", min(7, controller.max_depth)),))
        return engine._tree_plan(plan, [RowState(controller.new_reply(), remaining = 64)]), draft

    for capped in (DraftController(max_depth = 2, fixed_depth = True), DraftController(max_depth = 2)):
        plan, draft = plan_for(capped)
        assert not plan.tree and draft.tree_rows == 0
    plan, draft = plan_for(DraftController(max_depth = 7))
    assert plan.tree == 8 and draft.tree_rows == 8


@pytest.mark.parametrize("dense", [False, True])
def test_a_reply_with_two_tokens_left_can_still_offer_a_tree(monkeypatch, dense):
    from unsloth_zoo.mlx.speculative import (
        ContextDrafter, DraftController, RoundPlan, RowPlan, RowState, SizedTreeBudget, SpeculativeEngine, _initial_tree_rows,
    )
    controller, lm = DraftController(max_depth = 7), SimpleNamespace(_unsloth_tree_verify = True)
    for ema in controller.draft_acceptance:
        ema.value = 0.9
    drafter = object.__new__(ContextDrafter)
    drafter.tree_budget, drafter.trained_depth = SizedTreeBudget({8 if dense else 3: 1.0, 16: 1.3}, compare_chain = dense), 7
    draft = SimpleNamespace(tree_rows = None, prefetched_tree = None)
    engine = _bare_engine(SpeculativeEngine, lm = lm, controller = controller, drafter = drafter, _cache = [], _rows = [SimpleNamespace(
        draft = draft, history_only = True, sample = SimpleNamespace(temperature = 0), processors = [], attention_tree_fallback = None)])
    first = lambda left: _initial_tree_rows(lm, controller, drafter, SimpleNamespace(
        drafts = True, sampling = SimpleNamespace(temperature = 0), processors = [], cache = [], max_tokens = left + 1, emitted = 1))
    later = lambda left: engine._tree_plan(RoundPlan("round", rows = (RowPlan("draft", 7),)), [RowState(controller.new_reply(), remaining = left)]).tree
    for left, rows in ((1, 0), (2, 16), (7, 16), (8, 16), (15, 16), (16, 16)):
        assert (first(left), later(left)) == (rows, rows), left
    with monkeypatch.context() as fit:
        fit.setattr(I, "tree_verify_fits", lambda lm, cache, rows: rows == 8)
        assert first(16) == later(16) == 0
        fit.setattr(drafter.tree_budget, "choose", lambda room: 16 if room is None else 8)
        assert first(16) == later(16) == (0 if dense else 8)
    for ema in controller.draft_acceptance:
        ema.value = 0.01
    assert first(20) == 0


@pytest.mark.parametrize("mode", ["prime", "long", "sampled", "no_budget", "custom", "short"])
def test_initial_tree_finishes_before_first_token_only_when_eligible(monkeypatch, mode):
    from unsloth_zoo.mlx import speculative as s
    from unsloth_zoo.mlx.speculative import DraftController, RoundPlan, RowPlan, RowState, SizedTreeBudget, SpeculativeEngine
    # rounds and the prime path need real mlx arrays and mlx-vlm's generate_step; tests/mlx_simulation stubs neither.
    if not isinstance(s.mx.array([1]).size, int) or not hasattr(pytest.importorskip("mlx_vlm.generate.ar"), "generate_step"):
        pytest.skip("needs real mlx and mlx-vlm; tests/mlx_simulation only stubs them")
    mx, budget, evaluated, drafter = s.mx, SizedTreeBudget({8: 1.0}, compare_chain = True), [], object.__new__(s.ContextDrafter)
    drafter.__dict__.update(model=SimpleNamespace(make_cache=lambda: []), _draft=SimpleNamespace(), max_lag=4,
                            trained_depth=7, extended_depth=7, _selector=None, tree_budget=None if mode == "no_budget" else budget)
    if mode == "sampled":
        drafter.tree_budget = SizedTreeBudget({3: 1.0})
        drafter.tree_budget.sampled = budget
    def tree(anchor, context, cache, rows, scan, **_):
        assert context.shape[1] <= 1 or drafter.start([1], context[:, :1], anchor)[0].prefetched_tree is None
        return SimpleNamespace(tokens=mx.arange(rows) + context.sum())
    drafter._tree, evaluate, controller = tree, mx.eval, DraftController(max_depth=7)
    monkeypatch.setattr(mx, "eval", lambda x, *xs: (evaluate(x, *xs), evaluated.append(x.tolist())))
    if mode == "custom": controller.plan = controller.plan
    (draft := s.SpeculativeDraft(controller, drafter)).prepare([1, 1], s.SamplingParams(temperature=0.5 if mode == "sampled" else 0))
    primed = {"prime": [list(range(8, 16))], "long": [list(range(16, 24))], "sampled": [list(range(8, 16))]}.get(mode)
    if not primed: drafter.features = lambda _: (_ for _ in ()).throw(RuntimeError("late features"))
    rounds = draft.rounds(SimpleNamespace(_unsloth_tree_verify=True), [], mx.array([1, 1]), mx.array(9), None,
                          SimpleNamespace(hidden_states=[mx.ones((1, 4 if mode == "long" else 2, 4))]), max_tokens=2 if mode == "short" else 32)
    monkeypatch.setattr(s.SpeculativeEngine, "step", lambda e, waiting=None: iter([SimpleNamespace(tokens=[(row := e._rows[0].draft).prefetched_tree is e.drafter.tree(row, 8)], draft_n=0, draft_n_accepted=0)]))
    assert next(rounds) == (9, None) and evaluated == (primed or [])
    assert next(rounds) == (True, None) if primed else pytest.raises(RuntimeError, next, rounds).match("late features")
    if mode == "prime":
        from unsloth_zoo.mlx import inference as I; evals, pushed, prepped, c_arr = [], [], [], mx.zeros((1,))
        [monkeypatch.setattr(*p, raising=False) for p in ((s.ContextDrafter, "push", lambda self, d, t, h: pushed.append(h)), (I, "draft_tree_accept", lambda tr, tgt: (mx.array([0, 1], mx.int32), mx.array([1, 1], mx.int32))), (I, "tree_commit", lambda tx, c, r: None), (mx, "async_eval", lambda *a: evals.append(a)), (drafter, "tree_budget", None), (drafter, "tree", lambda d, n: SimpleNamespace(tokens=mx.array([5, 6]), rank=mx.array([0, 1]), block=None)), (drafter, "predraft", lambda *a: None), (drafter, "prefetch", lambda *a: None), (I, "_verify_nax_gpu", lambda: True))]
        assert [(evals.clear(), pushed.clear(), prepped.clear(), (ctrl := DraftController(max_depth=7)), ov and setattr(ctrl, "plan", ctrl.plan), _bare_engine(SpeculativeEngine, _rows=[SimpleNamespace(pending=5, tokens=[5], emitted=0, finished=done, processors=[], draft_n=0, draft_n_accepted=0, draft=SimpleNamespace(predrafted=pre), sample=SimpleNamespace(temperature=0, draw_from_logits=lambda *a: None), logprobs=lambda l: l, draw=lambda l, e: (mx.array([6, 7], mx.int32), None), take=lambda t, sc: t)], controller=ctrl, drafter=drafter, _stream=mx.default_stream(mx.default_device()), cache=[SimpleNamespace(state=[c_arr])], draft_cache=[SimpleNamespace(state=[c_arr])] if dc else None, _exact=ex, _verify=lambda x: (mx.zeros((1, 2, 8)), mx.ones((1, 2, 4)), SimpleNamespace(abort=lambda: None)), _prepare_next_plan=lambda: prepped.append(1))._tree_round(RoundPlan("round", rows=(RowPlan("draft", 7),), tree=2), [RowState(ctrl._reply_stats())]), (None if pushed[0] is None else pushed[0].shape, any(isinstance(a[0], list) and a[0][0][0] is c_arr for a in evals), len(evals), len(prepped)))[-1] for done, ex, dc, pre, ov in ((False, True, False, object(), False), (True, True, False, object(), False), (False, False, False, None, False), (False, True, True, object(), True))] == [(None, False, 2, 0), (None, True, 3, 0), ((2, 4), True, 3, 0), (None, True, 3, 1)]


def test_tree_round_reads_full_rank_and_submits_index_after_predraft(monkeypatch):
    import importlib
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx import speculative as s
    if not isinstance(s.mx.array([1]).size, int):
        pytest.skip("needs real mlx")
    mx, I = s.mx, importlib.import_module("unsloth_zoo.mlx.inference")
    marker, evals, readbacks, predrafts = mx.zeros((1,)), [], [], []
    rank = mx.array([0, 2, 1])
    sliced_rank = SimpleNamespace(tolist = lambda: pytest.fail("rank readback must use the full lattice output"))
    narrowed = SimpleNamespace(tokens = mx.array([5, 6]), rank = sliced_rank)
    tree = SimpleNamespace(tokens = mx.array([5, 6, 8]), rank = rank, score = mx.zeros(3),
                           block = SimpleNamespace(depth = mx.arange(3)), first = lambda rows: narrowed)
    wait = mx.eval

    def index_submitted():
        return any(x is marker for x in evals)

    def predraft(*args):
        predrafts.append(1)
        assert not index_submitted()
        assert not any(x is rank or x is narrowed.rank for x in evals)

    def evaluate(*args):
        if any(x is rank or x is narrowed.rank for x in args):
            assert index_submitted() == (not exact)
            readbacks.extend(x for x in args if x is rank or x is narrowed.rank)
        return wait(*args)

    monkeypatch.setattr(mx, "eval", evaluate)
    drafter = object.__new__(s.ContextDrafter)
    drafter.__dict__.update(
        trained_depth = 7, sized_trees = True, tree = lambda d, n: tree,
        predraft = predraft, prefetch = lambda *a: None,
    )
    monkeypatch.setattr(s.ContextDrafter, "push", lambda *a: None)
    monkeypatch.setattr(I, "draft_tree_accept", lambda tr, tgt: (mx.array([0, 1], mx.int32), mx.array([1, 1], mx.int32)))
    monkeypatch.setattr(I, "tree_commit", lambda tx, c, r: None)
    monkeypatch.setattr(mx, "async_eval", lambda *args: evals.extend(x for _, x in tree_flatten(args)))
    results = []
    for exact, nax_gpu, invariant in ((False, False, True), (False, True, True), (True, False, False), (False, True, False)):
        evals.clear()
        readbacks.clear()
        predrafts.clear()
        budget = s.SizedTreeBudget({2: 1.0, 3: 1.1})
        budget.pinned = 2
        observed = []
        budget.observe = lambda w, ranks, *args: observed.append((w, ranks))
        drafter.tree_budget = budget
        monkeypatch.setattr(I, "_verify_nax_gpu", lambda v = nax_gpu: v)
        ctrl = DraftController(max_depth = 7)
        row = SimpleNamespace(pending = 5, emitted = 0, finished = False, draft_n = 0, draft_n_accepted = 0,
                              processors = (), draft = SimpleNamespace(predrafted = object()),
                              sample = SimpleNamespace(temperature = 0, draw_from_logits = lambda *a: None), logprobs = lambda l: l, draw = lambda l, e: (mx.array([6, 7], mx.int32), None),
                              take = lambda t, sc: t)
        eng = _bare_engine(SpeculativeEngine, _rows = [row], controller = ctrl, drafter = drafter,
                           _stream = mx.default_stream(mx.default_device()), _exact = exact, _invariant = invariant,
                           _cache = [SimpleNamespace(state = [], _unsloth_tree_index = (marker,))],
                           draft_cache = None, _verify = lambda x: (mx.zeros((1, 2, 8)), mx.ones((1, 2, 4)), SimpleNamespace(abort = lambda: None)))
        if nax_gpu: monkeypatch.setattr(eng, "_greedy_tree_target", lambda *_: mx.array([6, 9], mx.uint32))
        taken = eng._tree_round(RoundPlan("round", rows = (RowPlan("draft", 7),), tree = 3), [RowState(ctrl._reply_stats())])
        assert taken == [[6, 9 if nax_gpu else 7]]
        assert predrafts == [1] and len(readbacks) == 1 and readbacks[0] is rank and observed == [(2, {2})]
        results.append(index_submitted())
    assert results == [True, True, False, True]


def test_one_row_steps_position_as_mlx_vlms_decode_step():
    """One row: delta on the model, no ``rope_deltas`` (three-plane positions drift on Metal). Several rows pass theirs."""
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    lm = SimpleNamespace(_rope_deltas = None)
    engine = _bare_engine(SpeculativeEngine, lm = lm, _mrope = True, _rows = [SimpleNamespace(rope_delta = 0)])
    assert engine._position_kwargs() == {}
    assert lm._rope_deltas.tolist() == [[0]]
    engine._rows = [SimpleNamespace(rope_delta = 0), SimpleNamespace(rope_delta = 5)]
    kwargs = engine._position_kwargs()
    assert kwargs["rope_deltas"].tolist() == [[0], [5]]
    engine._mrope = False
    assert engine._position_kwargs() == {}


def test_a_lone_text_row_gets_its_own_prefill_positions_back():
    """qwen3_5 would place a text row in three planes if image position ids stayed on the model."""
    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import DraftController, EngineRow, SpeculativeDraft, SpeculativeEngine, _Row

    text_positions, image_positions = mx.zeros((1, 4), mx.int32), mx.zeros((3, 1, 6), mx.int32)
    lm = SimpleNamespace(_rope_deltas = None, _position_ids = text_positions)
    draft = object.__new__(SpeculativeDraft)
    draft.drafter = None
    text = draft._started(lm, EngineRow(None, 1, [1, 2, 3, 4]), SimpleNamespace(hidden_states = None))
    assert text.rope_positions is text_positions
    lm._position_ids, lm._rope_deltas = image_positions, mx.array([[-2]])
    image = draft._started(lm, EngineRow(None, 1, [5, 6, 7]), SimpleNamespace(hidden_states = None))
    assert image.rope_positions is image_positions and image.rope_delta == -2

    controller = DraftController(max_depth = 2)
    rows = [_Row(text, controller), _Row(image, controller)]
    engine = _bare_engine(SpeculativeEngine, lm = lm, _mrope = True, _rows = rows)
    assert engine._position_kwargs()["rope_deltas"].tolist() == [[0], [-2]]
    assert lm._position_ids is image_positions
    engine._rows = rows[:1]
    assert engine._position_kwargs() == {}
    assert lm._position_ids is text_positions and lm._rope_deltas.tolist() == [[0]]
    engine._rows = rows[1:]
    engine._position_kwargs()
    assert lm._position_ids is image_positions and lm._rope_deltas.tolist() == [[-2]]


def test_a_prompt_cache_hit_hands_the_drafter_its_windows_rows_from_an_earlier_prompt():
    """A hit prefills only the uncached suffix; the window's rows before it come from an earlier prompt sharing the prefix."""
    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import ContextDrafter, EngineRow, SpeculativeDraft

    drafter = object.__new__(ContextDrafter)
    drafter.context_rows = 4
    draft = SpeculativeDraft(DraftController(max_depth = 2), drafter)
    lm = SimpleNamespace(_rope_deltas = None, _position_ids = None)
    # Each feature row holds its position (plus a per-prompt mark), naming where the rows handed over came from.
    started = lambda prompt, start, mark = 0: draft._started(lm, EngineRow(None, 0, prompt), SimpleNamespace(
        hidden_states = [mx.array([[[p + mark] for p in range(start, len(prompt))]], mx.float32)])).hidden[0, :, 0].tolist()
    a = list(range(100, 110))
    assert started(a, 0) == list(range(10))
    assert started(a, 9) == [6, 7, 8, 9]                       # a resend cached to its last token
    assert started(a + [110], 10) == [7, 8, 9, 10]
    assert started(a, 9) == [6, 7, 8, 9]                       # after a longer prompt, the fullest tail serves it
    b = a + [110, 111, 112]
    assert started(b, 10) == [9, 10, 11, 12]                   # a follow-up turn
    assert started(b + [113], 13) == [10, 11, 12, 13]          # a later turn, from the tail the follow-up kept
    assert started(a[:8] + [999], 8) == [6, 7, 8]              # a prompt diverging inside the tail gets what it shares
    assert started(a[:3] + [999] * 7, 9) == [9]
    started(b, 0, mark = 0.5)
    assert started(b + [113], 13) == [10.5, 11.5, 12.5, 13]    # a prompt prefilled again replaces its tail
    draft.context_scope = "another image"
    assert started(a, 9) == [9]
    draft.context_scope, draft.context_bytes = None, 0         # a lowered cap drops what no longer fits
    assert started(a, 9) == [9]
    draft.context_bytes = 4 * 4 + 8 * 10                       # one tail of 4 float32 rows and its 10 token ids
    started(list(range(200, 210)), 0)
    started(list(range(300, 312)), 0)                          # 12 token ids: too big, so it evicts nothing
    assert started(list(range(200, 210)), 9) == [6, 7, 8, 9]
    started(list(range(400, 404)), 0)                          # fits beside nothing: the oldest tail makes room
    assert started(list(range(400, 404)), 3) == [0, 1, 2, 3] and started(list(range(200, 210)), 9) == [9]
    drafter.context_rows = 1                                   # a hit's own suffix serves a one-row window
    assert draft.context_window == 0


def test_a_cached_prefix_row_keeps_its_primed_positions(monkeypatch):
    """admit records a resumed row's explicit position ids, so a lone row never decodes on a departed row's layout."""
    import sys
    import mlx.core as mx
    from unsloth_zoo.mlx.speculative import DraftController, EngineRow, SpeculativeDraft, SpeculativeEngine, _Row

    lm = SimpleNamespace(_rope_deltas = None, _position_ids = None)

    def generate_step(input_ids, model, pixel_values, mask, draft_model = None, draft_kind = None, **kwargs):
        # As mlx-vlm: a drafter resets the model's mRoPE state; the model takes explicit positions without storing them.
        lm._position_ids = None
        lm._rope_deltas = kwargs.get("rope_deltas", None)
        out = SimpleNamespace(
            logits = mx.zeros((1, 1, 8)), hidden_states = None,
            cross_attention_states = None, encoder_outputs = None,
        )
        yield from draft_model.rounds(model, [], input_ids, None, None, out, max_tokens = 4) or ()
        yield 0, None

    monkeypatch.setitem(sys.modules, "mlx_vlm.generate.ar", SimpleNamespace(generate_step = generate_step))
    draft = object.__new__(SpeculativeDraft)
    draft.drafter, draft._admitted, draft._request = None, None, None
    text_positions, image_positions = mx.zeros((1, 6), mx.int32), mx.zeros((3, 1, 9), mx.int32)
    text, _ = draft.admit(
        lm, EngineRow(None, 0, [1, 2, 3, 4, 5, 6]), mx.array([[6]]),
        position_ids = text_positions, rope_deltas = mx.array([[0]]),
    )
    assert text.rope_positions is text_positions
    image, _ = draft.admit(
        lm, EngineRow(None, 0, list(range(9))), mx.array([[8]]),
        position_ids = image_positions, rope_deltas = mx.array([[-2]]),
    )
    assert image.rope_positions is image_positions and image.rope_delta == -2

    # A fresh image row's prefill leaves 3D positions; once it leaves, the lone resumed text row gets its 2D ones.
    lm._position_ids = mx.zeros((3, 1, 5), mx.int32)
    engine = _bare_engine(SpeculativeEngine, lm = lm, _mrope = True, _rows = [_Row(text, DraftController(max_depth = 2))])
    assert engine._position_kwargs() == {}
    assert lm._position_ids is text_positions
    engine._rows = [_Row(image, DraftController(max_depth = 2))]
    engine._position_kwargs()
    assert lm._position_ids is image_positions and lm._rope_deltas.tolist() == [[-2]]


def test_a_drafting_rows_step_carries_its_capture_but_no_rope_deltas():
    """A drafting row's step asks only for the drafter's hidden states."""
    from unsloth_zoo.mlx.speculative import SpeculativeEngine

    lm = SimpleNamespace(_rope_deltas = None)
    row = SimpleNamespace(rope_delta = 2, draft = object())
    engine = _bare_engine(SpeculativeEngine, lm = lm, _mrope = True, _rows = [row])
    assert engine._kwargs() == {"return_hidden": True}
    assert lm._rope_deltas.tolist() == [[2]]


def test_overhead_sampling_boundaries():
    controller = DraftController(max_depth = 2, can_copy = False)
    controller.plain_cost[1], controller.verify_cost[1], controller.draft_cost = _Ema(1.0), {2: _Ema(1.4), 3: _Ema(1.45)}, {d: _Ema(0.2 * d) for d in (1, 2)}
    states = [RowState(controller.new_reply())]
    plan = controller._round_at(2, states)
    expected = lambda: sum(state.stats.expected(row) for row, state in zip(plan.rows, states))
    for record in (plan, replace(plan, split = True)):
        controller.record_round(record, states, [1], seconds = 1.6, draft_seconds = 0.2)
        controller.observe_interval(3 * controller.round_seconds(plan, states))
    assert not controller._overhead_ratios and controller.verify_cost[1][plan.width].count == 2
    for after in (lambda: controller.record_plain(states, 4, 4.0, 1.0),
                  lambda: controller.record_round(plan, states, [1], seconds = 1.6, first_use = True),
                  lambda: controller.observe_cycle(plan, states, 2.0, cold = True)):
        controller.record_round(plan, states, [1], seconds = 1.6)
        after()
        controller.observe_interval(3 * controller.round_seconds(plan, states))
    assert not controller.round_overhead and not controller._overhead_ratios.get(1)
    for wall in (1.5, 1.5, 0.5):
        controller.record_round(plan, states, [1], seconds = 1.6)
        controller.observe_interval(wall * controller.round_seconds(plan, states))
        if controller.round_overhead.get(1) is None or controller.round_overhead[1].count == 1:
            assert controller.score(plan, states) * controller.round_seconds(plan, states) == pytest.approx(expected())
    assert controller.round_overhead[1].value == pytest.approx(1.5)
    controller.record_round(plan, states, [1], seconds = 1.6)
    controller.observe_interval(10 * controller.round_seconds(plan, states))
    assert controller.round_overhead[1].value == pytest.approx(1.5)
    controller.record_round(plan, states, [1], seconds = 1.6)
    controller.observe_interval(10 * controller.round_seconds(plan, states))
    assert controller.round_overhead[1].value == pytest.approx(1.5 + 0.25 * (2.0 - 1.5))
    for seconds in (1.6, 10 * controller.round_seconds(plan, states)):
        reference, scale = controller.score(plan, states), controller.round_overhead[1].value
        charged = min(seconds * scale, controller._STALL_RATIO * controller.round_seconds(plan, states) * scale)
        controller._credit, controller._reference = 0.0, reference
        controller.record_round(plan, states, [0], seconds = seconds)
        assert controller._credit == pytest.approx(controller.explore_fraction * seconds * scale - charged * (1 - 1 / (charged * reference)))


def test_a_trimmed_round_samples_its_overhead_once_its_cycles_are_timed():
    controller = DraftController(max_depth = 2, can_copy = False)
    controller.trims, controller.plain_cost[1], controller.verify_cost[1] = True, _Ema(1.0), {3: _Ema(1.45, 2)}
    states = [RowState(controller.new_reply())]
    plan = RoundPlan("round", rows = (RowPlan("draft", 2),), split = True, trim = True)
    sample = lambda: (controller.record_round(plan, states, [2], seconds = 1.6), controller.observe_interval(1.5 * controller.round_seconds(plan, states)))
    sample()
    assert not controller._overhead_ratios
    for width in (2, 3, 2, 3):
        controller.observe_cycle(replace(plan, rows = (RowPlan("draft", width - 1),)), states, 1.8)
    controller.record_round(plan, states, [2], seconds = 1.6)
    controller.observe_cycle(plan, states, 2.5, cold = True)
    controller.observe_interval(1.5 * controller.round_seconds(plan, states))
    assert not controller._overhead_ratios
    sample()
    assert len(controller._overhead_ratios[1]) == 1


def test_a_close_plain_rival_is_probed_only_once_its_price_is_stale():
    controller = DraftController(max_depth = 2, can_copy = False, optimism = 0.0)
    controller._warmup, controller.plain_cost[1], controller.verify_cost[1], controller.draft_cost = [], _Ema(1.0), {2: _Ema(1.6)}, {1: _Ema(0.1)}
    controller.draft_acceptance[:] = [_Ema(0.9, 400), _Ema(0.9, 400)]
    states = [RowState(controller.new_reply())]
    candidates = [RoundPlan("plain", 8), controller._round_at(2, states)]
    assert controller.score(candidates[0], states) * controller.probe_margin >= controller.score(candidates[1], states) > controller.score(candidates[0], states) * controller.plain_margin
    controller.steps, plain = 2000, controller._identity(candidates[0], 1)
    for measured, probed in ((1990, False), (2000 - controller.stale_after, True)):
        controller._next_probe, controller._measured_at[plain], controller._credit = 0, measured, 10.0
        chosen, probing = controller._choose(candidates, states, 1)
        assert (chosen.kind, probing) == (("plain", True) if probed else ("round", False))


def _attention_steps(drafter):
    engine = SpeculativeEngine(SimpleNamespace(), DraftController(max_depth=7), drafter)
    engine._rows = [S._Row(S.EngineRow([], 1, []), engine.controller)]
    return engine


@pytest.mark.parametrize("recover", [False, True])
def test_attention_tree_plain_fallback_recovers(monkeypatch, recover):
    mx = S.mx
    budget = SizedTreeBudget({8: 0.068}, plain_prior=0.2, compare_chain=True)
    budget.pinned = 8
    budget._cost = lambda _: 0.068
    drafter = SimpleNamespace(attention_tree=True, sized_trees=True, fast_verify=True, trained_depth=7, tree_budget=budget,
                              _draft=Mock(), predraft=Mock(), push=Mock(), prefetch=Mock())
    engine = _attention_steps(drafter)
    engine.controller.trims = True
    engine._cache = []
    depth = mx.arange(8)
    block = I.TreeBlock(depth, depth[:, None], depth, depth)
    drafter.tree = lambda _, width: I.DraftTree(
        mx.concatenate([mx.array([engine._rows[0].pending]), depth[1:]]), depth - 1, block, depth, depth, depth)
    engine._verify_tree = lambda inputs, block, size: (mx.zeros((1, size(), 16)), mx.zeros((1, 8, 2)), Mock())
    engine._greedy_tree_target = lambda *_: depth
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: True)
    monkeypatch.setattr(I, "tree_commit", lambda *_: None)
    monkeypatch.setattr(I, "first_use_work", lambda: 0)
    kept = 0
    monkeypatch.setattr(I, "draft_tree_accept", lambda *_: (depth, mx.array([kept, kept])))

    def reply(limit, accepts):
        nonlocal kept
        row = S._Row(S.EngineRow([], 1, [], max_tokens=limit + 1), engine.controller)
        engine._rows = [row]
        row.draft, row.state.can_draft = S.ContextRow([]), True
        steps, trees = [], 0
        while row.remaining:
            row.state.remaining = row.remaining
            plan = engine._tree_plan(engine.controller.plan([row.state]), [row.state])
            steps.append((row.emitted, plan))
            if plan.tree:
                kept = accepts(row.emitted, trees)
                engine._tree_round(plan, [row.state])
                trees += 1
            elif plan.kind == "plain":
                taken = row.take([1] * plan.length)
                engine.controller.record_plain([row.state], len(taken), len(taken) * 0.048, 0.048)
            else:
                row.take([1])
        return steps

    losing = reply(256, lambda pos, _: 3 if recover and pos >= 80 else 0)
    first_plain = next((pos for pos, p in losing if p.kind == "plain" and p.length >= 4), None)
    assert first_plain == 1 + budget.RATE_ROUNDS
    if recover:
        first_recovered = next(pos for pos, p in losing if pos >= 80 and p.tree)
        assert first_recovered <= 128
        assert all(p.kind == "round" and p.tree for pos, p in losing if first_recovered <= pos < 240)
    else:
        assert sum(p.tree != 0 for _, p in losing) <= budget.RATE_ROUNDS + 7
        assert losing[-1][1].kind == "plain"

    budget._plain_prior = 0.035
    engine.controller.plain_cost[1] = _Ema(0.048, 2)
    weak = reply(96, lambda _, attempt: (attempt + 1) * 7 // 16 - attempt * 7 // 16)
    assert weak[0][1].tree == 8
    assert all(p.kind == "round" and p.tree for pos, p in weak if pos <= 88)


def test_attention_tree_direct_plan_survives_calibrated_controller(monkeypatch):
    budget = SizedTreeBudget({8: 0.068}, plain_prior=0.049, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(attention_tree=True, sized_trees=True, fast_verify=True, trained_depth=7,
                                              tree_budget=budget, push=Mock()))
    controller, engine._cache = engine.controller, []
    controller.trims = True
    sampled = S._Row(S.EngineRow([], 1, [], sampling=S.SamplingParams(temperature=0.8)), controller)
    for width in (4, 8, 4, 8):
        plan = RoundPlan("round", rows=(RowPlan("draft", width - 1),), split=True, trim=True)
        controller.record_round(plan, [sampled.state], [0], seconds=1.0)
        controller.observe_cycle(plan, [sampled.state], 1.0)
    for _ in range(2):
        controller.record_plain([sampled.state], 8, 0.384, 0.048)

    row = engine._rows[0]
    row.draft = SimpleNamespace(ready=True, tree_rows=0)
    state = engine._states()
    assert controller._cycle_ready(state)
    engine._prepared_plan = controller.prepare_plan(state)
    assert engine._prepared_plan.plan.kind == "plain"
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: True)
    stock_plan = DraftController.plan
    monkeypatch.setattr(DraftController, "plan", Mock(side_effect=AssertionError("stock planned an eligible round")))
    controller.interrupts_plain = Mock(return_value=True)
    engine._step = lambda *a, **kw: (S.mx.array([1]), None, S.mx.zeros((1, 1, 1)))

    def verify(plan, states):
        assert not plan.split and not plan.trim
        return [row.take([1] * (4 if row.emitted > budget.RATE_ROUNDS else 1))]

    engine._round = Mock(side_effect=verify)
    assert len(list(engine.step())[0].tokens) == 1
    assert engine._prepared_plan is None and engine._round.call_args.args[0].tree == 8
    budget._emitted, budget._spent = budget._copyable = _Ema(1.0, budget.RATE_ROUNDS), _Ema(0.068, budget.RATE_ROUNDS)
    controller.verify_cost[1][8] = _Ema(0.068, 2)
    row.state.stats.copy = _Ema(0.99)
    row.proposer = SimpleNamespace(propose=lambda *_: [1] * 7)
    list(engine.step())
    assert engine._round.call_args.args[0].rows == (RowPlan("copy", 7),)
    row.proposer = SimpleNamespace(propose=lambda *_: [])

    fallback = row.attention_tree_fallback = S._AttentionTreeFallback()
    for _ in range(budget.RATE_ROUNDS):
        fallback.observe(1, 8, 0.068, 0.048)
    row.emitted = budget.RATE_ROUNDS + 1
    assert len(list(engine.step())) == controller.min_window
    controller.interrupts_plain.assert_not_called()
    assert len(list(engine.step())[0].tokens) == 4
    assert engine._round.call_args.args[0].tree == 8

    monkeypatch.setattr(DraftController, "plan", stock_plan)
    engine._round.reset_mock(side_effect=True)
    engine._round.side_effect = I._AttentionTreeUnavailable
    assert list(engine.step())
    assert engine._attention_tree_refused and row.draft.tree_rows == 0
    engine._round.assert_called_once()
    assert list(engine.step())
    engine._round.assert_called_once()


def test_attention_tree_plain_price_waits_out_a_stalled_first_sample():
    budget = SizedTreeBudget({8: 0.068}, plain_prior=0.048, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(tree_budget=budget))
    rows = engine._states()
    controller = engine.controller
    assert engine._attention_plain_seconds(budget) == 0.048
    for sample, expected in ((0.090, 0.048), (0.051, 0.051), (0.047, (2 * 0.051 + 0.047) / 3)):
        controller.record_plain(rows, 8, 8 * sample, sample)
        assert engine._attention_plain_seconds(budget) == pytest.approx(expected)


@pytest.mark.parametrize("raises", [False, True])
def test_attention_tree_without_a_warm_plain_price_runs_chains(monkeypatch, raises):
    drafter = SimpleNamespace(attention_tree=True, fast_verify=True, sized_trees=True, trained_depth=7, tree_widths=(8,))
    engine = _attention_steps(drafter)
    engine._cache, engine.controller.trims = [], True
    row = engine._rows[0]
    row.draft = SimpleNamespace(ready=True, tree_rows=0)
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: True)
    monkeypatch.setattr(I, "_tree_rows_exact", lambda *_: False)
    engine._round = Mock(return_value=[[1]])
    engine._plain = Mock(side_effect=RuntimeError("warm timing unavailable") if raises else None, return_value=[])
    S._warm_trees(engine, drafter, lambda _: 1.0)
    assert engine._round.call_args.args[0].tree == 8
    assert engine._plain.call_count == (1 if raises else 2)
    assert drafter.tree_budget is None and row.draft.tree_rows == 0
    assert list(engine.step())[0].tokens == [1]
    assert engine._round.call_args.args[0] == RoundPlan("round", rows=(RowPlan("draft", 7),), split=True, trim=True)


@pytest.mark.parametrize("eight, kind", [(0.076, "round"), (0.082, "plain")])
def test_attention_tree_prices_alternating_yield_from_warmup(monkeypatch, eight, kind):
    budget = SizedTreeBudget({5: 0.066, 8: eight}, plain_prior=0.048, compare_chain=True)
    budget.observe(5, [1], 0.066)
    budget.observe(8, [], eight)
    engine = _attention_steps(SimpleNamespace(attention_tree=True, sized_trees=True, fast_verify=True, trained_depth=7, tree_budget=budget))
    engine._cache = []
    row = engine._rows[0]
    row.draft = S.ContextRow([])
    fallback = row.attention_tree_fallback = S._AttentionTreeFallback()
    for i in range(budget.RATE_ROUNDS):
        width, emitted = (8, 1) if i % 2 else (5, 2)
        fallback.observe(emitted, width, budget._cost(width), budget._plain_prior)
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: True)
    plan = engine._tree_plan(RoundPlan("round", rows=(RowPlan("draft", 7),)), [row.state])
    assert plan.kind == kind


def test_attention_tree_copy_must_beat_the_trees_run_where_it_was_on_offer():
    budget = SizedTreeBudget({8: 0.070}, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(tree_budget=budget))
    state = engine._rows[0].state
    state.copy_available, state.remaining, state.stats.copy = 15, 16, _Ema(0.99)
    for trees, beside in ((0, 4), (15, 4), (16, 3)):
        budget._emitted, budget._spent = _Ema(2.0, trees), _Ema(0.070, trees)
        budget._copyable = _Ema(4.0, beside), _Ema(0.070, beside)
        assert engine._attention_copy_plan(state, budget) is None
        assert (engine._attention_copy_plan(state, budget, plain=0.048) is None) == (trees < budget.RATE_ROUNDS)
    budget.observe_copyable(8, 4)
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 7),)
    engine.controller.verify_cost[1] = {16: _Ema(0.112, 2)}
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 15),)
    state.remaining = 5
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 4),)
    state.stats.copy.value = 0.70   # 2.8 tokens: more than the trees' average, fewer than they take at such text
    assert engine._attention_copy_plan(state, budget) is None
    assert engine._attention_copy_plan(state, budget, plain=0.048).rows == (RowPlan("copy", 4),)
    budget._copyable[0].value = 1.0   # a poor start there admits no copy the average tree beats
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 4),)
    state.stats.copy.value = 0.40
    assert engine._attention_copy_plan(state, budget) is None


def test_attention_tree_prices_a_wide_copy_as_one_pass():
    budget = SizedTreeBudget({8: 0.070, 16: 0.080}, frontier=True, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(tree_budget=budget))
    state = engine._rows[0].state
    state.remaining, state.stats.copy = 64, _Ema(0.99)
    for _ in range(budget.RATE_ROUNDS):
        budget.observe(8, {1, 2, 3}, 0.070)
        budget.observe_copyable(8, 4)
    budget._prices[16] = 0.080
    for available, copied in ((7, 7), (15, 15), (16, 15)):
        state.copy_available = available
        assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", copied),)
    budget._prices[16] = 0.200
    state.copy_available = 15
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 7),)


@pytest.mark.parametrize("copyable", [False, True])
def test_attention_tree_copy_prices_only_tokens_left(copyable):
    budget = SizedTreeBudget({8: 0.070}, frontier=True, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(tree_budget=budget))
    state = engine._rows[0].state
    state.stats.copy, state.copy_available = _Ema(0.99), 4
    engine.controller.verify_cost[1] = {5: _Ema(0.055, 2)}
    for _ in range(budget.RATE_ROUNDS):
        budget.observe(8, {1, 2} if copyable else set(range(1, 8)), 0.070)
        budget.observe_copyable(8, 8 if copyable else 3)
    state.remaining = 8
    assert engine._attention_copy_plan(state, budget) is None
    state.remaining = 5
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 4),)


@pytest.mark.parametrize("served, price, copied", [(16, 1.4, 15), (16, 3.0, 7), (0, 1.4, 7), (16, None, 7)])
def test_attention_tree_prices_a_wide_copy_without_wide_trees(monkeypatch, served, price, copied):
    budget = SizedTreeBudget({8: 0.070}, frontier=True, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(tree_budget=budget))
    engine._cache, state = [], engine._rows[0].state
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: True)
    monkeypatch.setattr(I, "split_tree_widths", lambda lm, cache, widths: tuple(n for n in widths if n <= served))
    state.remaining, state.stats.copy, budget.wide_price = 64, _Ema(0.99), price
    for _ in range(budget.RATE_ROUNDS):
        budget.observe(8, set(range(1, 8)), 0.070)
        budget.observe_copyable(8, 7)
    budget._emitted.value = budget._copyable[0].value = 7.0
    state.copy_available = 15
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", copied),)
    if copied > 7:
        engine.controller.verify_cost[1] = {n: _Ema(0.210, 2) for n in range(9, 17)}
        assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 7),)


def test_attention_tree_prices_a_wide_copy_over_an_8_row_round(monkeypatch):
    budget = SizedTreeBudget({3: 0.040, 5: 0.065, 8: 0.085}, frontier=True, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(tree_budget=budget))
    monkeypatch.setattr(engine, "_one_pass", lambda *_: True)
    state, budget.wide_price = engine._rows[0].state, 1.5
    state.remaining, state.stats.copy, state.copy_available = 64, _Ema(0.99), 15
    for _ in range(budget.RATE_ROUNDS):
        for rows, seconds in budget.prior_work.items():
            budget.observe(rows, {1}, seconds)
        budget.observe_copyable(8, 1)
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 15),)
    budget.wide_price = 2.5
    assert engine._attention_copy_plan(state, budget).rows == (RowPlan("copy", 7),)


@pytest.mark.parametrize("batch, width, ragged, fits, fast, served, runs", [
    (1, 9, False, True, False, 16, True), (1, 16, False, True, False, 16, True), (1, 8, False, True, False, 16, False),
    (1, 12, False, False, False, 16, False), (1, 12, False, True, True, 16, True), (1, 12, True, False, False, 16, False),
    (1, 12, False, True, False, 8, False), (2, 16, True, False, False, 16, True), (2, 16, False, True, False, 16, False), (3, 12, True, True, False, 16, False),
])
def test_attention_wide_blocks_run_in_one_pass_where_the_split_kernel_serves_them(monkeypatch, batch, width, ragged, fits, fast, served, runs):
    engine = _attention_steps(SimpleNamespace(tree_budget=SizedTreeBudget({8: 1.0}, compare_chain=True)))
    engine._cache, engine._ragged_batch_rounds = [], ragged
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: fits)
    monkeypatch.setattr(I, "_fast_verify_decision", lambda *_: fast)
    monkeypatch.setattr(I, "split_tree_widths", lambda lm, cache, widths: tuple(n for n in widths if n <= served))
    assert engine._one_pass(batch, width) is runs


@pytest.mark.parametrize("batch, width, ready, calls", [
    (2, 9, True, [9]), (2, 16, True, [16]), (3, 11, True, [8, 3]), (2, 16, False, [8, 8]),
])
def test_ragged_verify_respects_the_batch_budget(monkeypatch, batch, width, ready, calls):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip(reason="Requires mlx-vlm's real block verifier")
    engine = _attention_steps(None)
    engine._ragged_batch_rounds = True
    engine._kwargs, engine._hidden = dict, lambda out: None
    seen = []

    def forward(ids, cache):
        seen.append(ids.shape[1])
        return SimpleNamespace(logits=ids[..., None], hidden_states=None, shared_kv_states=None)

    engine.lm, engine._cache = forward, []
    monkeypatch.setattr(I, "submitting_cache_writes", lambda lm: lm)
    monkeypatch.setattr(I, "split_tree_widths", lambda lm, cache, widths: widths if ready else ())
    ids = S.mx.arange(batch * width).reshape(batch, width)
    logits, _, txn = engine._verify_block(ids)
    txn.abort()
    assert seen == calls and logits[..., 0].tolist() == ids.tolist()


@pytest.mark.parametrize("widths, shape, compare, calls", [
    ((8, 16), (1, 16), True, [16]), ((8, 16), (1, 9), True, [9]), ((8, 16), (1, 13), True, [13]), ((8, 16), (1, 8), True, [8]), ((8, 16), (1, 17), True, [8, 8, 1]),
    ((8, 16), (2, 12), True, [8, 4]), ((4, 8), (1, 12), True, [8, 4]), ((8, 16), (1, 12), False, [8, 4]),
])
def test_attention_chain_verifies_an_offered_width_in_one_pass(monkeypatch, widths, shape, compare, calls):
    from mlx_simulation import mlx_is_simulated

    if mlx_is_simulated():
        pytest.skip("needs real mlx-vlm caches")
    from mlx_vlm.models.cache import KVCache, RotatingKVCache

    mx, ran, window, kept = S.mx, [], 2048, shape[1] - 1
    ids = mx.arange(3000, 3000 + shape[0] * shape[1]).reshape(shape)
    monkeypatch.setattr(I, "submitting_cache_writes", lambda lm: lm)
    engine = _attention_steps(SimpleNamespace(tree_budget=SizedTreeBudget(dict.fromkeys(widths, 1.0), compare_chain=compare)))
    engine._kwargs, engine._hidden = dict, lambda out: None

    def forward(inputs, cache, fail=False):
        ran.append(inputs.shape[1])
        fetched = [entry.update_and_fetch(*[inputs[:, None, :, None]] * 2)[0][:, 0, -window:, 0].tolist() for entry in cache]
        if fail:
            raise RuntimeError("no memory")
        return SimpleNamespace(logits=inputs[..., None], hidden_states=None, shared_kv_states=None, fetched=fetched)

    def prefill():
        cache = [KVCache(), RotatingKVCache(window)]
        forward(mx.broadcast_to(mx.arange(window - 8), (shape[0], window - 8)), cache)
        return cache
    engine.lm, engine._cache, reference = forward, prefill(), prefill()
    ran.clear()
    logits, _, transaction = engine._verify_block(ids)
    assert ran == calls and logits.shape[:2] == shape
    transaction.commit(kept)
    forward(ids[:, :kept], reference)
    engine.lm = lambda *args, **kwargs: forward(*args, **kwargs, fail=True)
    with pytest.raises(RuntimeError, match="no memory"):
        engine._verify_block(mx.zeros(shape, mx.int32))
    assert forward(ids[:, -3:], engine._cache).fetched == forward(ids[:, -3:], reference).fetched
    assert [entry.offset for entry in engine._cache] == [entry.offset for entry in reference]


@pytest.mark.parametrize("trial, offers", [
    ([9.0, 1.12, 1.25, 1.2], True), ([9.0, 5.0, 1.12, 2.0], True), ([1.0, 1.5, 1.4, 1.3], False), ([None], False), ([9.0, None], False),
    ([I._AttentionTreeUnavailable("mask")], False), ([9.0, RuntimeError("refused")], False),
    ([9.0, RuntimeError("[METAL] Command buffer execution failed: Caused GPU Timeout Error")], False),
])
def test_attention_tree_warmup_keeps_a_wide_round_only_at_a_low_price(monkeypatch, trial, offers):
    monkeypatch.setattr(S, "_round_trip", lambda: 1.0)
    now, rounds, prices = 0.0, [], []
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: True)
    monkeypatch.setattr(I, "_tree_rows_exact", lambda *_: False)
    monkeypatch.setattr(S, "time", SimpleNamespace(perf_counter=lambda: now))

    def warmed(widths, trial):
        drafter = SimpleNamespace(attention_tree=True, fast_verify=True, sized_trees=True, trained_depth=15, tree_widths=widths, wide_rows=16 if 16 in widths else 0, copy_work=None)
        engine, outcomes = _attention_steps(drafter), iter(trial)
        engine._cache, engine._rows[0].draft = [], SimpleNamespace(ready=True, tree_rows=0)

        def run(plan, states):
            nonlocal now
            sized = drafter.tree_budget.size([(0.01, 1)] * (plan.tree - 1))
            rounds.append((plan.tree, sized, engine._rows[0].draft.tree_rows, len(drafter.tree_budget.calibration.alpha)))
            drafter.tree_budget.calibration.alpha = drafter.tree_budget.calibration.alpha + 1
            cost = next(outcomes) if sized == 16 else 1.0 if len(rounds) > 1 else 3.0
            if isinstance(cost, Exception):
                raise cost
            now += 0.1 * (cost or 0)
            return None if cost is None else [[1]]
        engine._round, engine._plain = run, lambda *_: rounds.append("plain") or []
        engine.controller.plain_seconds = lambda: 0.05
        rounds.clear()
        failed = "Command buffer" in str(trial)
        with pytest.raises(RuntimeError, match="GPU Timeout") if failed else nullcontext():
            S._warm_trees(engine, drafter, lambda rows: rows / 8)
        budget = drafter.tree_budget
        assert engine._rows[0].draft.tree_rows == 0 and next(outcomes, None) is None and budget.compare_chain and not budget.pinned
        prices.append(budget.wide_price)
        assert budget.sampled.wide_price == budget.wide_price and budget.sampled.prior_work == budget.prior_work and budget.sampled.calibration is not budget.calibration
        assert budget.sampled.calibration.alpha.tolist() == budget.calibration.alpha.tolist()
        return budget.prior_work, budget._prices, budget._plain_prior, budget.calibration.alpha.tolist(), list(rounds)
    narrow, tried = warmed((3, 8), []), warmed((3, 8, 16), trial)
    assert narrow[4] == [(8, 3, 8, 7), (8, 8, 8, 7), "plain", "plain"]
    assert tried[4] == narrow[4] + [(n, n, 16, 15) for n in ([16, 8] * 4)[:8 if len(trial) == 4 else 2 * len(trial) - 1]]
    if offers:
        assert tried[0] == pytest.approx({**narrow[0], 16: 1.12}) and tried[1] == tried[0] and tried[2:4] == (0.05, S.TreeCalibration(15).alpha.tolist())
    else:
        assert tried[:4] == narrow[:4] and narrow[3] == S.TreeCalibration(7).alpha.tolist()
        timed = trial[1:] if len(trial) == 4 else []
        assert prices == [None, pytest.approx(min(timed)) if timed else None]


@pytest.mark.parametrize("on_nax, nax_passes", [(False, False), (True, False), (True, True)])
def test_wide_split_tree_masks_need_a_probe_of_their_own(monkeypatch, on_nax, nax_passes):
    attention, asked = I.attention, []
    monkeypatch.setattr(attention, "mlx_setting", lambda name, default: default)
    monkeypatch.setattr(attention, "_SPLIT_TREE_PROBES", {})
    monkeypatch.setattr(attention.nax, "nax_available", lambda: on_nax)
    monkeypatch.setattr(attention, "split_verify_attention_available", lambda: True)
    monkeypatch.setattr(attention, "split_verify_attention_ready", lambda: True)
    monkeypatch.setattr(attention.nax, "kernel_probe_passed", lambda key, module, probe, available: asked.append((key.split(":")[-1], probe)) or available() and "wide" not in probe)
    monkeypatch.setattr(attention, "_split_tree_nax_kernel", lambda: "built" if nax_passes else None)
    layer = SimpleNamespace(self_attn=SimpleNamespace(n_heads=32, n_kv_heads=2, head_dim=128))
    keys = S.mx.zeros((1, 2, 2048, 128), dtype=S.mx.bfloat16)
    args = SimpleNamespace(model=SimpleNamespace(layers=[layer])), [SimpleNamespace(keys=keys, values=keys)]
    assert I.split_tree_widths(*args, (3, 8)) == (3, 8)
    if on_nax:
        assert asked.pop() == (attention.SPLIT_TREE_NAX_PROBE_KEY.split(":")[-1], "probe_split_tree_nax")
    assert asked == [("tree", "probe_split_tree_attention")]
    for _ in range(2):
        assert I.split_tree_widths(*args, (3, 8, 16)) == (3, 8)
    assert asked[1:] == [("tree16", "probe_wide_split_tree_attention")]
    monkeypatch.setattr(attention, "split_verify_attention_supported", lambda *_: True)
    monkeypatch.setattr(attention, "split_verify_attention", lambda *_, mask, tree_rows: mask)
    monkeypatch.setattr(attention, "_split_tree_nax", lambda *_: "nax")
    monkeypatch.setattr(attention, "_split_tree_steel_rows", lambda *_: 0)
    queries = S.mx.zeros((1, 32, 16, 128), dtype=S.mx.bfloat16)
    launched = lambda: [I._split_tree_attention(queries[:, :, :rows], keys, keys, 1.0, "split") for rows in (8, 16)]
    served = "nax" if nax_passes else "split"
    assert launched() == [served, None]
    attention._SPLIT_TREE_PROBES[":tree16"] = True
    assert launched() == [served, served]


@pytest.mark.parametrize("width, lanes, fast", [(16, 1, True), (8, 1, False), (16, 0, False)])
def test_attention_tree_verifies_on_the_faster_lanes(monkeypatch, width, lanes, fast):
    from unsloth_zoo.mlx.matmul import fast_lane_verify

    engine, seen, depth = _attention_steps(SimpleNamespace(attention_tree=True, fast_verify=True)), [], S.mx.arange(width)
    engine.lm._unsloth_lane_verify_scopes, engine.lm.training = lanes, False
    engine._cache, engine._kwargs, engine._hidden = [], dict, lambda out: None
    monkeypatch.setattr(I, "verify_attention_tree", lambda *_, **__: seen.append(fast_lane_verify.get()) or (SimpleNamespace(logits=1), None))
    engine._verify_tree(SimpleNamespace(size=width, shape=(1, width)), I.TreeBlock(depth, depth[:, None], depth, depth), None)
    assert seen == [fast] and not fast_lane_verify.get()


@pytest.mark.parametrize("width, last_depth, compare, fast", [
    (5, 4, True, False), (8, 7, True, True), (5, 3, True, False), (9, 8, True, False), (5, 4, False, True),
])
def test_attention_tree_forwards_size_to_verify_attention_tree(monkeypatch, width, last_depth, compare, fast):
    mx = S.mx
    engine = _attention_steps(SimpleNamespace(attention_tree=True, sized_trees=True, fast_verify=fast,
                                              tree_budget=SizedTreeBudget({width: 1.0}, compare_chain=compare)))
    engine._cache = []
    engine._kwargs = lambda: {}
    engine._hidden = lambda out: out.hidden
    chain = engine._verify = Mock(return_value=(1, 2, 3))
    size = Mock(return_value=width)
    attention = Mock(return_value=(SimpleNamespace(logits=4, hidden=5), 6))
    monkeypatch.setattr(I, "verify_attention_tree", attention)
    ids = mx.arange(10)[None]
    depth = mx.array([*range(width - 1), last_depth, *([0] * (10 - width))])
    block = I.TreeBlock(depth, depth[:, None], depth, depth)
    assert engine._verify_tree(ids, block, size) == (4, 5, 6)
    size.assert_not_called()
    assert chain.call_count == 0 and attention.call_count == 1
    assert attention.call_args.args[:5] == (engine.lm, ids, engine._cache, block, size)
    assert attention.call_args.kwargs == {"require_split": not fast}


def test_attention_tree_switches_routes_on_the_prefetched_lattice(monkeypatch):
    drafter = object.__new__(S.ContextDrafter)
    drafter.trained_depth = drafter.extended_depth = 15
    drafter._selector = drafter.context_rows = None
    drafter.tree_budget = SizedTreeBudget({16: 1.0}, compare_chain=True)
    drafter.sized_trees = drafter.attention_tree = True
    row, chain = S.ContextRow([]), S.mx.arange(15, dtype=S.mx.int32)[None]
    tree = SimpleNamespace(tokens=chain.reshape(-1))
    lattice = Mock(hidden=S.mx.zeros((1, 15, 2)), chain=Mock(return_value=chain), tree=Mock(return_value=tree))
    model = Mock(config=SimpleNamespace(mask_token_id=0, output_multiplier=1), _hidden=Mock(return_value=S.mx.zeros((1, 16, 2))))
    drafter._draft = I._SparseDrafter(model, None, model.draft_block, ())
    drafter._draft.head_shape = lambda *args: (32, 2)
    monkeypatch.setattr(I, "_sparse_head_candidates", lambda *args: (None, None))
    monkeypatch.setattr(I, "_sparse_proposal_lattice", lambda *args: lattice)
    def run(*args):
        drafter.prefetch([row])
        if row.tree_rows:
            assert drafter.draft([], [row], 7, []).tolist() == [list(range(7))]
        else:
            assert drafter.tree(row, 16) is tree
        assert row.prefetched is None and row.lattice is None
        return [[1]]
    engine = _attention_steps(drafter)
    engine._round = run
    engine.controller.plan = lambda *args: RoundPlan("round", rows=(RowPlan("draft", 7),))
    for row.tree_rows in (0, 16):
        row.features = [S.mx.zeros((1, 2))]
        list(engine.step())
    assert lattice.tree.call_count == drafter._draft.sparse_calls == 2
    lattice.tree.assert_called_with(drafter._draft.selector, 16, True, None, True)


@pytest.mark.parametrize("compare_chain, prices, offered, expected", [
    (True, {4: 0.070, 8: 0.090}, 8, 8),
    (True, {4: 0.070, 8: 0.090}, 7, 4),
    (True, {3: 0.060, 5: 0.070, 7: 0.080, 8: 0.090}, 7, 7),
    (True, {4: 0.060, 8: 0.070, 16: 0.070 * (1 + SizedTreeBudget.PRICE_CHANGE)}, 16, 16),
    (True, {4: 0.060, 8: 0.070, 16: 0.090}, 16, 8),
    (False, {4: 0.070, 8: 0.072}, 8, 4),
])
def test_attention_tree_runs_under_8_rows_only_where_fewer_are_offered(compare_chain, prices, offered, expected):
    budget = SizedTreeBudget(prices, frontier=True, compare_chain=compare_chain)
    nodes = [(0.40, 1), (0.18, 2), (0.08, 3), *[(0.001, 4)] * (offered - 4)]
    assert budget.size(nodes) == expected
    assert budget._best == expected


@pytest.mark.parametrize("width", [5, 8, 15])
def test_attention_tree_predraft_uses_the_rows_it_can_verify(width):
    drafter = object.__new__(S.ContextDrafter)
    drafter.trained_depth = drafter.extended_depth = 15
    drafter.sized_trees = drafter.attention_tree = True
    drafter._draft = Mock()
    drafter.tree_budget = SizedTreeBudget({width: 0.070}, compare_chain=True)
    engine = _attention_steps(drafter)
    row = engine._rows[0]
    row.max_tokens = row.emitted + 2 * width
    context, cache = object(), []

    def block_size(expected):
        short = engine._short_tree_predraft(width, width, context)
        drafter._tree(31, context, cache, width, short=short)
        assert drafter._draft.tree.call_args.args[:5] == (31, context, cache, expected, width)
    block_size(width)
    drafter._draft.head_shape.assert_called_with(1, width - 1, None, context)
    row.max_tokens -= 1
    block_size(16)
    row.max_tokens += 1
    drafter._draft.head_shape.return_value = None
    block_size(16)


@pytest.fixture
def tree_accept(monkeypatch):
    mx = S.mx
    if mx.metal.is_available():
        return

    def walk(tree, target):
        path = [0]
        for i, (parent, token) in enumerate(zip(tree.parent.tolist(), tree.tokens.tolist())):
            if parent == path[-1] and token == target[parent].item():
                path.append(i)
        return mx.array(path + [0] * (tree.tokens.size - len(path))), mx.array([len(path) - 1, path[-1]])

    monkeypatch.setattr(I, "draft_tree_accept", walk)


@pytest.mark.usefixtures("tree_accept")
@pytest.mark.parametrize("remaining, short, offered", [(10, True, True), (9, False, True), (8, False, True), (10, True, False)])
def test_attention_tree_round_predrafts_the_offered_width(remaining, short, offered):
    mx = S.mx
    indices, zeros = mx.arange(8), mx.zeros((8,), dtype=mx.int32)
    block = I.TreeBlock(indices, mx.zeros((8, 8), dtype=mx.int32), zeros - 1, zeros - 1)
    tree = I.DraftTree(indices + 1, indices - 1, block, indices, zeros, zeros)
    budget = SizedTreeBudget({5: 0.060, 8: 0.070}, compare_chain=True)
    budget.pinned = 5
    drafter = SimpleNamespace(attention_tree=True, sized_trees=True, trained_depth=15, tree_budget=budget,
                              tree=Mock(return_value=tree), _draft=Mock(), predraft=Mock(), push=Mock(), prefetch=Mock())
    engine = _attention_steps(drafter)
    engine._cache = []
    row = engine._rows[0]
    row.draft, row.max_tokens = S.ContextRow([]), row.emitted + remaining
    row.draft.tree_rows = 8
    row.state.copy_available = 3 * offered
    row.proposer = SimpleNamespace(propose=lambda *_: [2, 3 if short else 7, 0])
    stats, controller = row.state.stats, engine.controller
    stats.copy = _Ema(0.4, weight=100)
    local_prior, global_prior = stats.draft[0].value, controller.draft_acceptance[0].value
    copy_prior, alpha = stats.copy.value, controller.acceptance_alpha
    hidden = mx.zeros((1, 5, 2))

    def verify(inputs, block, size):
        assert inputs.shape[1] == 8 and size() == 5
        return mx.zeros((1, 5, 9)), hidden, Mock()

    engine._verify_tree = verify
    engine._greedy_tree_target = lambda *_: mx.array([2, 3, 0, 0, 0])
    assert engine._tree_round(RoundPlan("round", rows=(RowPlan("draft", 15),), tree=8), [row.state]) == [[2, 3, 0]]
    assert row.draft_n == 4
    assert (row.emitted, stats.tokens, controller.tokens) == (4, 3, 3)
    assert stats.probe_at["draft"] == stats.tokens + stats.backoff["draft"]
    assert all(ema.value == local_prior for ema in stats.draft) and not any(stats.draft_seen)
    assert all(ema.value == global_prior for ema in controller.draft_acceptance)
    assert drafter.predraft.call_args.kwargs == {"short": short}
    expected = 1 - (1 - copy_prior) * (1 - alpha) ** 3 if short else (copy_prior + (1 - copy_prior) * alpha) * (1 - alpha)
    assert stats.copy.value == pytest.approx(expected if offered else copy_prior)
    assert [(ema.value, ema.count) for ema in budget._copyable] == ([(3, 1), (budget._cost(5), 1)] if offered else [(None, 0)] * 2)
    if short:
        drafter._draft.head_shape.assert_called_once_with(1, 7, None, hidden)


@pytest.mark.usefixtures("tree_accept")
@pytest.mark.parametrize("stop", [None, 4])
@pytest.mark.parametrize("remaining, branch, taken, compare", [
    (None, 0, 8, True), (8, 0, 8, True), (7, 0, 7, True), (3, 0, 3, True), (8, 1, 7, True), (8, 2, 6, True), (4, 5, 3, True), (8, 0, 8, False), (8, 1, 7, False)])
def test_attention_tree_round_cuts_the_commit_at_the_reply_limit(monkeypatch, remaining, branch, taken, compare, stop):
    mx, indices = S.mx, S.mx.arange(8)
    # A chain, its last `branch` rows moved beside row 1.
    depth, parent = (mx.where(indices < 8 - branch, chain, other) for chain, other in ((indices, 1), (indices - 1, 0)))
    tree = I.DraftTree(indices + 1, parent, I.TreeBlock(depth, indices[:, None], indices, indices), indices, indices * 0, indices * 0)
    drafter = SimpleNamespace(attention_tree=True, sized_trees=True, trained_depth=15, tree_budget=SizedTreeBudget(dict.fromkeys(range(3, 9), 1.0), compare_chain=compare),
                              tree=lambda *_: tree, _draft=Mock(), predraft=Mock(), push=Mock(), prefetch=Mock())
    engine = _attention_steps(drafter)
    engine._cache, row = [], engine._rows[0]
    budget = drafter.tree_budget
    budget.calibration = S.TreeCalibration(7)
    monkeypatch.setattr(I, "first_use_work", lambda: 0)
    row.draft, row.state.remaining = S.ContextRow([]), remaining
    row.proposer, row.state.copy_available = SimpleNamespace(propose=lambda *_: [2]), 1
    row.max_tokens = None if remaining is None else row.emitted + remaining
    if stop is not None:
        row.stop_tokens = {stop}
        taken = min(taken, stop - 1)
    txn = Mock()
    engine._verify_tree = lambda inputs, block, size: (mx.zeros((1, size(), 16)), mx.zeros((1, 8, 2)), txn)
    engine._greedy_tree_target = lambda _, logits: mx.arange(2, 2 + logits.shape[0])
    assert engine._tree_round(RoundPlan("round", rows=(RowPlan("draft", 7),), tree=8), [row.state]) == [list(range(2, 2 + taken))]
    txn.commit.assert_called_once_with([taken])
    assert row.finished == (stop is not None or taken == remaining) and row.draft_n == 7
    assert budget._emitted.value == 8 - branch
    assert budget._copyable[0].value == (8 - branch if compare else None)
    assert budget.calibration._hits[:7 - branch, 0].tolist() == [1] * (7 - branch)
    assert drafter.predraft.called == (not compare or remaining is None or remaining > 8 - branch)
    ends = row.finished or compare and remaining == taken + 1
    drafter.prefetch.assert_called_once_with([None if ends else row.draft])


def test_attention_tree_reply_ending_in_plain_steps_keeps_them(monkeypatch):
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: True)
    budget = SizedTreeBudget({3: 0.066, 8: 0.070}, plain_prior=0.048, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(tree_budget=budget, attention_tree=True, sized_trees=True, fast_verify=True, trained_depth=7))
    row, engine._cache = engine._rows[0], []
    row.draft, row.attention_tree_fallback = S.ContextRow([]), S._AttentionTreeFallback()
    budget._emitted, budget._spent = budget._copyable = _Ema(1.0, budget.RATE_ROUNDS), _Ema(0.070, budget.RATE_ROUNDS)
    row.state.remaining, row.state.copy_available, row.state.stats.copy = 6, 5, _Ema(0.99)
    plan = RoundPlan("round", rows=(RowPlan("draft", 7),))
    assert engine._tree_plan(plan, [row.state]).rows == (RowPlan("copy", 5),)
    row.attention_tree_fallback.plain_end = 40
    row.state.copy_available = 0
    assert engine._tree_plan(plan, [row.state]) == RoundPlan("plain", 6)
    row.emitted = 40
    assert engine._tree_plan(plan, [row.state]).tree == 8


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_copy_round_prefetches_next_tree_only_when_copy_run_ends(temperature):
    from mlx_simulation import mlx_is_simulated

    if temperature and mlx_is_simulated():
        pytest.skip(reason = "The torch MLX simulator cannot represent the 64-bit sampling keys")
    budget = SizedTreeBudget({3: 1.0, 8: 1.3}, frontier=True, compare_chain=True)
    prefetched = []

    class FakeDrafter:
        tree_budget = budget

        def push(self, draft, tokens, hidden):
            pass

        def prefetch(self, rows):
            prefetched.append([(None if r is None else r.tree_rows) for r in rows])

    for still_matches, plain_left, left, expected, no_trees in (
        (True, None, 30, [None], ""), (False, None, 30, [8], ""), (False, 3, 30, [None], ""), (False, 2, 30, [8], ""),
        (False, 2, 6, [8], ""), (False, None, 6, [8], ""),
        (False, None, 2, [8], ""), (False, None, 1, [None], ""), (False, None, 0, [None], ""),
        (False, None, 30, [None], "refused"), (False, None, 30, [None], "fixed depth"),
    ):
        prefetched.clear()
        engine = _attention_steps(FakeDrafter())
        engine._cache = []
        engine._attention_tree_refused = no_trees == "refused"
        engine.controller.fixed_depth = no_trees == "fixed depth"
        row = engine._rows[0]
        row.sample = S._RowSampler(S.SamplingParams(temperature=temperature, seed=5))
        if plain_left is not None:
            row.attention_tree_fallback = S._AttentionTreeFallback()
            row.attention_tree_fallback.plain_end = row.emitted + plain_left
        row.draft = S.ContextRow([])
        row.proposer = SimpleNamespace(propose=lambda toks, n, m=still_matches: [9] if (m or len(toks) == 1) else [])
        row.tokens = [1]
        row.pending = 1
        row.max_tokens = row.emitted + 2 + left
        txn = Mock()
        logits = S.mx.full((1, 2, 16), -S.mx.inf)
        logits[0, 0, 9] = 10.0
        logits[0, 1, 7] = 10.0
        engine._verify = lambda inp: (logits, S.mx.zeros((1, 2, 4)), txn)
        plan = RoundPlan("round", rows=(RowPlan("copy", 1),))
        assert engine._round(plan, engine._states()) == [[9, 7]]
        txn.commit.assert_called_once_with([2])
        assert prefetched == [expected]


@pytest.mark.parametrize("fast_verify, ready, widths, remaining, expected, compare", [
    (False, True, (4, 8), 64, 8, True),
    (False, True, (8, 17), 64, 0, True),
    (False, True, (4, 8, 16), 16, 16, True),
    (False, True, (4, 8, 16), 15, 16, True),
    (False, True, (4, 8, 16), 7, 16, True),
    (False, True, (4, 8), 7, 8, True),
    (False, True, (4, 8), 4, 8, True),
    (False, False, (4, 8), 64, 0, True),
    (True, False, (8, 12), 64, 12, True),
    (False, True, (4, 8), 3, 8, True),
    (True, True, (3, 8), 6, 0, False),
])
def test_attention_tree_default_requires_a_split_kernel_for_every_width(monkeypatch, fast_verify, ready, widths, remaining, expected, compare):
    budget = SizedTreeBudget(dict.fromkeys(widths, 1.0), plain_prior=0.02, compare_chain=compare)
    budget._spent = _Ema(0.08, 4)
    drafter = SimpleNamespace(attention_tree=compare, fast_verify=fast_verify, trained_depth=7, tree_budget=budget)
    engine = _attention_steps(drafter)
    row = engine._rows[0]
    row.draft = SimpleNamespace(tree_rows=99)
    layer = SimpleNamespace(self_attn=SimpleNamespace(n_heads=32, n_kv_heads=2, head_dim=128))
    engine.lm = SimpleNamespace(_unsloth_tree_verify=True, model=SimpleNamespace(layers=[layer]))
    keys = S.mx.zeros((1, 2, 16, 128), dtype=S.mx.bfloat16)
    engine._cache = [SimpleNamespace(keys=keys, values=keys)]
    monkeypatch.setattr(I, "attention_tree_fits", lambda *a: True)
    monkeypatch.setattr(I.attention, "split_tree_attention_ready", lambda rows=8: ready)
    row.state.remaining, row.state.stats.draft = remaining, [_Ema(0.15)] * 7
    assert SpeculativeEngine._tree_plan(engine, RoundPlan("round", rows=(RowPlan("draft", 7),)), [row.state]).tree == row.draft.tree_rows == expected
    if compare:
        assert budget.yields == 0
        if expected == 8 <= remaining:
            budget._emitted, budget._spent = budget._copyable = _Ema(3.0, budget.RATE_ROUNDS), _Ema(1.0, budget.RATE_ROUNDS)
            row.state.copy_available, row.state.stats.copy = 7, _Ema(0.99)
            plan = RoundPlan("round", rows=(RowPlan("draft", 7),))
            chosen = engine._tree_plan(plan, [row.state])
            assert chosen.rows == (RowPlan("copy", 7),) and chosen.tree == row.draft.tree_rows == 0
            fallback = row.attention_tree_fallback = S._AttentionTreeFallback()
            for _ in range(budget.RATE_ROUNDS):
                fallback.observe(1, 8, 1.0, 0.02)
            assert engine._tree_plan(plan, [row.state]).kind == "plain"
            engine.controller.verify_cost[1] = {8: _Ema(0.04, 2)}
            assert engine._tree_plan(plan, [row.state]).rows == (RowPlan("copy", 7),)
            row.emitted += engine.controller.min_window
            for _ in range(2):
                assert engine._tree_plan(plan, [row.state]).tree == 8
    else:
        assert (budget.yields, budget.plain_window(remaining)) == (1, 3)
        row.state.stats.draft = [_Ema(0.95)] * 7
        assert engine._tree_plan(RoundPlan("round", rows=(RowPlan("draft", 7),)), [row.state]).tree == 8


def test_attention_copies_compete_with_plain_steps_once_trees_lose(monkeypatch):
    monkeypatch.setattr(I, "attention_tree_fits", lambda *_: True)
    budget = SizedTreeBudget({8: 0.070}, plain_prior=0.048, compare_chain=True)
    engine = _attention_steps(SimpleNamespace(tree_budget=budget, attention_tree=True, sized_trees=True, fast_verify=True, trained_depth=7))
    row, engine._cache = engine._rows[0], []
    row.draft, row.attention_tree_fallback = S.ContextRow([]), S._AttentionTreeFallback()
    row.state.remaining, row.state.copy_available, row.state.stats.copy = 64, 7, _Ema(0.85)
    for accepted, rounds in ((7, 64), (0, budget.RATE_ROUNDS)):
        for _ in range(rounds):
            budget.observe(8, set(range(1, accepted + 1)), 0.070)
            row.attention_tree_fallback.observe(accepted + 1, 8, 0.070, 0.048)
    plan = RoundPlan("round", rows=(RowPlan("draft", 7),))
    copied = row.state.stats.expected(RowPlan("copy", 7)) / budget._cost(8)
    assert 1 / 0.048 < copied < budget._rate()
    assert engine._tree_plan(plan, [row.state]).rows == (RowPlan("copy", 7),)
    row.state.copy_available = 0
    assert engine._tree_plan(plan, [row.state]).kind == "plain"


def test_a_copyable_tree_rate_skips_rounds_before_the_first_price():
    budget = SizedTreeBudget({3: 1.0, 8: 1.3}, plain_prior=0.048, compare_chain=True)
    for first_use in (True, False, False, False, False):
        budget.observe(8, set(range(1, 6)), 0.070, first_use)
        budget.observe_copyable(8, 6)
    assert budget._copyable[0].count == 4
    assert budget._rate(copyable=True) == pytest.approx(6 / 0.070)


def test_native_head_lookup_ignores_shards_outside_the_folder(tmp_path, monkeypatch):
    names = {"a": "../outside.safetensors", "b": str(tmp_path / "outside.safetensors"), "c": "part/x.safetensors"}
    split = SimpleNamespace(_weight_map = lambda path: names, _safetensor_files = lambda path: [])
    monkeypatch.setitem(sys.modules, "mlx_vlm.speculative.drafters.mtp_split", split)
    assert S._checkpoint_keys(tmp_path) == {"c": tmp_path / "part/x.safetensors"}


def test_warm_draft_context_and_linear_verify_cover_copy_bands(monkeypatch):
    monkeypatch.setattr(S.mx, "stream", nullcontext)
    drafter = Mock(context_rows=30)
    drafter.start.side_effect = lambda *_: (S.ContextRow([]), [])
    drafter._block.return_value = S.mx.zeros((1, 1))
    S._warm_draft_context(drafter, [1, 2], S.mx.zeros((1, 4, 8)), 3)
    assert [row.features[0].shape[0] for (row, _), _ in drafter._block.call_args_list] == [9, 9, 17, 17, 25, 25]
    for wide, expected in ((False, [2, 8]), (True, [2, 8, 9])):
        engine, txn = Mock(_stream=None), Mock()
        engine._one_pass.return_value = wide
        engine._verify.return_value = S.mx.zeros((1, 1)), None, txn
        S._warm_linear_verify(engine, 5)
        assert [call.args[0].shape[1] for call in engine._verify.call_args_list] == expected
        assert txn.abort.call_count == len(expected)
