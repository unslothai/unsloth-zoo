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

"""Multi-turn R3: a later turn's prompt re-prefills the earlier turns, and vLLM returns those
prefill routes for the whole prompt (prompt_start 0, the default; a slept engine or an evicted /
partial prefix-cache block always re-prefills). The earlier turn's tokens were sampled with that
turn's own routes, so replay must keep them. CPU only, no model."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import unsloth_zoo.routing_replay as rr

LAYERS = 2
TOP_K = 2
EXPERTS = 8
TURNS_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_TURNS"


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    monkeypatch.delenv(TURNS_ENV, raising = False)
    rr.reset_routing_replay()
    yield rr
    rr.reset_routing_replay()


def _routes(n, value):
    # Distinct top-k ids per row: (value + row + [0, 1]) mod EXPERTS, the same on every layer.
    base = (np.arange(n)[:, None] + value + np.arange(TOP_K)[None, :]) % EXPERTS
    return np.repeat(base[:, None, :], LAYERS, axis = 1).astype(np.uint8)


def _request(prompt, completion, routed):
    return SimpleNamespace(
        prompt_token_ids = list(prompt),
        outputs = [SimpleNamespace(token_ids = list(completion), routed_experts = routed)],
    )


P1, C1, T1, C2 = [3, 4, 5], [6, 7, 8], [9, 10], [11, 12]
PROMPT2 = P1 + C1 + T1
FULL = PROMPT2 + C2


def _two_turns(llm_calls = None):
    # Turn 1 forwards P1 + C1[:-1] (prefill for P1, decode for C1): 5 rows.
    turn1 = _routes(len(P1 + C1) - 1, 0)
    # Turn 2 re-prefills P1 + C1 + T1 with other routes, then decodes C2[:-1]: 9 rows.
    turn2 = _routes(len(FULL) - 1, 4)
    rr.record_routed_experts([_request(P1, C1, turn1)])
    rr.record_routed_experts([_request(PROMPT2, C2, turn2)])
    return turn1, turn2


def test_later_turn_keeps_the_earlier_turn_routes(replay):
    turn1, turn2 = _two_turns()
    rows = rr._lookup(tuple(FULL)).long()
    # Rows turn 1 forwarded (its prompt and decoded tokens) are turn 1's, not turn 2's re-prefill.
    assert torch.equal(rows[:5], torch.as_tensor(turn1).long())
    # Turn 1 never forwarded its last sampled token: turn 2's prefill row is the only one.
    assert torch.equal(rows[5:9], torch.as_tensor(turn2[5:9]).long())
    assert torch.equal(rows[9], torch.full((LAYERS, TOP_K), -1))
    assert rr.routing_replay_stats()["earlier_turn_rows"] == 5


def test_replay_of_the_training_row_uses_turn_one_routes(replay):
    turn1, turn2 = _two_turns()
    rr._STATE.pad_token_id = 0
    ids = torch.tensor([FULL])
    out = rr._build_replay(ids, None, torch.ones_like(ids)).reshape(len(FULL), LAYERS, TOP_K)
    assert torch.equal(out[:5], torch.as_tensor(turn1).long())
    assert torch.equal(out[5:9], torch.as_tensor(turn2[5:9]).long())


def test_three_turns_chain(replay):
    turn1, turn2 = _two_turns()
    T2, C3 = [13], [14, 15]
    prompt3 = FULL + T2
    turn3 = _routes(len(prompt3 + C3) - 1, 2)
    rr.record_routed_experts([_request(prompt3, C3, turn3)])
    rows = rr._lookup(tuple(prompt3 + C3)).long()
    assert torch.equal(rows[:5], torch.as_tensor(turn1).long())
    assert torch.equal(rows[5:9], torch.as_tensor(turn2[5:9]).long())
    assert torch.equal(rows[9:12], torch.as_tensor(turn3[9:]).long())


def test_sibling_generate_calls_keep_their_own_prompt_rows(replay):
    # One rollout split over two generate calls: same prompt, other completions. Neither call's
    # sequence is a prefix of the other's prompt, so each keeps its own rows.
    a, b = _routes(5, 0), _routes(5, 3)
    rr.record_routed_experts([_request(P1, [6, 7, 8], a)])
    rr.record_routed_experts([_request(P1, [16, 17, 18], b)])
    rr.record_routed_experts([_request(P1, [], _routes(2, 5))])
    assert torch.equal(rr._lookup(tuple(P1 + [16, 17, 18])).long()[:5], torch.as_tensor(b).long())
    assert "earlier_turn_rows" not in rr.routing_replay_stats()


def test_a_new_rollout_never_takes_routes_from_the_previous_one(replay):
    rr.record_routed_experts([_request(P1, C1, _routes(5, 0))])
    rr._STATE.forwarded_since_record = True  # a training forward changed the policy
    turn2 = _routes(len(FULL) - 1, 4)
    rr.record_routed_experts([_request(PROMPT2, C2, turn2)])
    assert torch.equal(rr._lookup(tuple(FULL)).long()[:9], torch.as_tensor(turn2).long())


def test_disagreeing_earlier_captures_leave_the_row_natural(replay):
    first, second = _routes(5, 0), _routes(5, 0)
    second[1] = _routes(1, 6)[0]
    rr.record_routed_experts([_request(P1, C1, first)])
    rr.record_routed_experts([_request(P1, C1, second)])
    rr.record_routed_experts([_request(PROMPT2, C2, _routes(len(FULL) - 1, 4))])
    rows = rr._lookup(tuple(FULL)).long()
    assert torch.equal(rows[1], torch.full((LAYERS, TOP_K), -1))
    assert torch.equal(rows[[0, 2, 3, 4]], torch.as_tensor(first[[0, 2, 3, 4]]).long())


def test_weights_follow_the_kept_routes(replay, monkeypatch):
    monkeypatch.setattr(rr, "_PACKED_TOP_K", None)
    turn1, turn2 = _two_turns()
    store1 = rr._STATE.generations[rr._STATE.generation_id][0][0]
    store2 = rr._STATE.generations[rr._STATE.generation_id][1][0]
    key1, key2 = tuple(P1 + C1), tuple(FULL)
    w1 = torch.full((6, LAYERS, TOP_K), 0.25)
    w2 = torch.full((10, LAYERS, TOP_K), 0.75)
    store1.weights[key1] = w1
    store2.weights[key2] = w2
    # Re-record turn 2 now that turn 1 carries weights.
    rr._STATE.generations[rr._STATE.generation_id].pop()
    out = rr.record_routed_experts([_request(PROMPT2, C2, turn2)])
    assert out == 1
    store2 = rr._STATE.generations[rr._STATE.generation_id][-1][0]
    weights = store2.weights.get(key2, None)
    # This capture has no weights of its own, so only the rows taken from turn 1 carry any.
    assert weights is not None
    assert torch.equal(weights[:5], w1[:5])
    assert torch.isnan(weights[5:]).all()


def test_kill_switch_restores_prefill_routes(replay, monkeypatch):
    monkeypatch.setenv(TURNS_ENV, "0")
    turn1, turn2 = _two_turns()
    assert torch.equal(rr._lookup(tuple(FULL)).long()[:9], torch.as_tensor(turn2).long())
