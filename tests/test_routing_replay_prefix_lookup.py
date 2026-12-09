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

"""Routing replay for rows vLLM generated only part of (TRL trims a post-tool completion to
max_completion_length) or more than (a rollout that ends on a tool observation): the shared prefix replays."""

import os

import pytest
import torch

import unsloth_zoo.routing_replay as rr
from test_routing_replay_multiturn import FULL, LAYERS, TOP_K, _two_turns, _request, _routes, P1


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    monkeypatch.delenv("UNSLOTH_GRPO_ROUTING_REPLAY_PREFIX", raising = False)
    rr.reset_routing_replay()
    rr._STATE.pad_token_id = 0
    yield rr
    rr.reset_routing_replay()


def test_imports_this_tree():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(rr.__file__).startswith(here), rr.__file__


def _replayed(row):
    ids = torch.tensor([row])
    out = rr._build_replay(ids, None, torch.ones_like(ids))
    assert out is not None, "no row replayed"
    return out.reshape(len(row), LAYERS, TOP_K).long()


def test_trimmed_row_replays_its_prefix(replay):
    _two_turns()
    whole = _replayed(FULL)
    trimmed = FULL[:-2]  # TRL cut the post-tool completion
    got = _replayed(trimmed)
    assert torch.equal(got, whole[: len(trimmed)])
    assert int((got[:, 0, 0] >= 0).sum()) == len(trimmed)
    assert rr.routing_replay_stats()["prefix_rows"] == len(trimmed)


def test_tool_ended_row_replays_the_capture_and_keeps_the_tail_natural(replay):
    _two_turns()
    whole = _replayed(FULL)
    row = FULL + [13, 14, 15]  # a tool observation vLLM never forwarded
    got = _replayed(row)
    assert torch.equal(got[: len(FULL)], whole)
    assert torch.equal(got[len(FULL) :], torch.full((3, LAYERS, TOP_K), -1))


def test_a_row_that_diverges_from_every_capture_stays_natural(replay):
    _two_turns()
    ids = torch.tensor([FULL[:4] + [40, 41]])
    out = rr._build_replay(ids, None, torch.ones_like(ids))
    # Only a capture the row starts with (or that starts with the row) is a causal history of it.
    assert out is None or bool((out < 0).all())


def test_the_longest_capture_wins_and_siblings_are_not_mixed(replay):
    a, b = _routes(5, 0), _routes(5, 3)
    rr.record_routed_experts([_request(P1, [6, 7, 8], a)])
    rr.record_routed_experts([_request(P1, [16, 17, 18], b)])
    got = _replayed(P1 + [16, 17])
    assert torch.equal(got, torch.as_tensor(b).long()[:5])


def test_exact_matches_are_unchanged(replay):
    _two_turns()
    before = _replayed(FULL)
    assert "prefix_rows" not in rr.routing_replay_stats()
    assert int((before[:, 0, 0] >= 0).sum()) == len(FULL) - 1


def test_opt_out_keeps_exact_matches_only(replay, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_ROUTING_REPLAY_PREFIX", "0")
    _two_turns()
    ids = torch.tensor([FULL[:-2]])
    assert rr._build_replay(ids, None, torch.ones_like(ids)) is None


def test_r2_records_a_prefix_matched_row_and_then_replays_it(replay):
    _two_turns()
    row = FULL + [13, 14, 15]
    ids = torch.tensor([row])
    r2_new = []
    out = rr._build_replay(ids, None, torch.ones_like(ids), use_r2 = True, r2_new = r2_new)
    assert out is not None and r2_new == [(0, 0, len(row))]
    # pi_old's forward recorded the whole row (prefix + its own tail): R2 now wins over the prefix match.
    old = torch.full((len(row), LAYERS, TOP_K), 5, dtype = torch.int16).numpy()
    rr._STATE.r2_on = True
    rr._STATE.r2_exact[tuple(row)] = old
    r2_new = []
    out = rr._build_replay(ids, None, torch.ones_like(ids), use_r2 = True, r2_new = r2_new)
    assert r2_new == [] and bool((out == 5).all())


def test_siblings_sharing_the_trimmed_row_are_reconciled(replay):
    a, b = _routes(5, 0), _routes(5, 0)
    b[4] = _routes(1, 6)[0]
    rr.record_routed_experts([_request(P1, [6, 7, 8], a)])
    rr.record_routed_experts([_request(P1, [6, 7, 9], b)])
    got = _replayed(P1 + [6, 7])
    assert torch.equal(got[:4], torch.as_tensor(a).long()[:4])
    assert torch.equal(got[4], torch.full((LAYERS, TOP_K), -1))


def test_a_missing_current_capture_blocks_an_older_rollout_prefix(replay):
    rr.record_routed_experts([_request(P1, [6, 7], _routes(4, 0))])
    rr._STATE.forwarded_since_record = True
    rr.record_routed_experts([_request(P1, [6, 8], None)])
    ids = torch.tensor([P1 + [6]])
    assert rr._build_replay(ids, None, torch.ones_like(ids)) is None


def test_a_missing_identical_capture_blocks_an_older_rollout_prefix(replay):
    rr.record_routed_experts([_request(P1, [6, 7], _routes(4, 0))])
    rr._STATE.forwarded_since_record = True
    rr.record_routed_experts([_request(P1, [], None)])
    ids = torch.tensor([P1])
    assert rr._build_replay(ids, None, torch.ones_like(ids)) is None
