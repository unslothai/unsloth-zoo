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

"""Routing replay: capture ids outside the router's experts and pad == eos histories. CPU only."""

import os
from types import SimpleNamespace

import pytest
import torch

import unsloth_zoo.routing_replay as rr

EOS = 0


def test_imports_this_tree():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(rr.__file__).startswith(os.path.join(root, "unsloth_zoo") + os.sep)


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    rr.reset_routing_replay()
    yield rr
    rr.reset_routing_replay()


def _record(ids, routes, dtype = None):
    routed = torch.tensor(routes, dtype = dtype).reshape(-1, 1, 2)
    completion = SimpleNamespace(token_ids = ids[-1:], routed_experts = routed)
    request = SimpleNamespace(prompt_token_ids = ids[:-1], outputs = [completion])
    rr.record_routed_experts([request], pad_token_id = EOS)


def _hook(replay_rows):
    # Four experts, natural top-2 [0, 1].
    rr._STATE.current = replay_rows
    rr._STATE.in_forward = True
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]] * replay_rows.shape[0])
    values, natural = logits.topk(2)
    weights = values.softmax(-1)
    router = SimpleNamespace(_unsloth_replay_formula = "softmax_renorm")
    out = rr._router_hook(0)(router, (), (logits, weights, natural))
    return out, logits, natural, weights


def test_out_of_range_capture_keeps_natural_routing(replay):
    _record([1, 2], [[3, 7]])
    rows = rr._build_replay(torch.tensor([[1, 2]]), None)
    assert rows is not None
    out, _, natural, weights = _hook(rows)
    assert out[2][0].tolist() == natural[0].tolist() == [0, 1]
    torch.testing.assert_close(out[1][0], weights[0])


def test_mixed_rows_replay_only_in_range_ones(replay):
    rows = torch.tensor([[[3, 2]], [[3, 4]], [[-1, -1]], [[-1, 2]]], dtype = torch.int16)
    out, logits, natural, weights = _hook(rows)
    assert out[2][0].tolist() == [3, 2]
    torch.testing.assert_close(out[1][0], logits[0, [3, 2]].softmax(-1))
    for i in (1, 2, 3):
        assert out[2][i].tolist() == natural[i].tolist()
        torch.testing.assert_close(out[1][i], weights[i])


def test_wide_capture_id_does_not_wrap_onto_a_real_expert(replay):
    # 65539 narrowed to int16 would read as expert 3.
    _record([1, 2], [[65539, 1]], dtype = torch.int32)
    rows = rr._lookup((1, 2), exact = True)
    assert rows is not None and int(rows[0, 0, 0]) < 0
    out, _, natural, _ = _hook(rr._build_replay(torch.tensor([[1, 2]]), None))
    assert out[2][0].tolist() == natural[0].tolist()


def test_eos_inside_recorded_history_is_not_borrowed(replay):
    # pad == eos: a fully attended [10, 20, 30] is another prefix than the recorded [10, EOS, 20, 30].
    rr._STATE.pad_token_id = EOS
    _record([10, EOS, 20, 30], [[0, 1], [1, 2], [2, 3]])
    ids = torch.tensor([[10, 20, 30]])
    out = rr._build_replay(ids, None, torch.ones_like(ids))
    assert out is None or bool((out < 0).all())
    assert rr.routing_replay_stats()["replayed_tokens"] == 0
    own = torch.tensor([[10, EOS, 20, 30]])
    out = rr._build_replay(own, None, torch.ones_like(own))
    assert out[:3, 0].tolist() == [[0, 1], [1, 2], [2, 3]]


def test_leading_eos_of_recorded_history_is_not_borrowed(replay):
    # pad == eos: a fully attended [10, 20, 30] is another prefix than the recorded [EOS, 10, 20, 30], whose
    # routes for 10 and 20 saw the leading eos.
    rr._STATE.pad_token_id = EOS
    _record([EOS, 10, 20, 30], [[0, 1], [1, 2], [2, 3]])
    ids = torch.tensor([[10, 20, 30]])
    out = rr._build_replay(ids, None, torch.ones_like(ids))
    assert out is None or bool((out < 0).all()), out[:, 0].tolist()
    assert rr.routing_replay_stats()["replayed_tokens"] == 0
    own = torch.tensor([[EOS, 10, 20, 30]])
    out = rr._build_replay(own, None, torch.ones_like(own))
    assert out[:3, 0].tolist() == [[0, 1], [1, 2], [2, 3]]
    # The same eos as left padding outside the mask is the trainer's, not the capture's: still no match.
    padded = torch.tensor([[EOS, 10, 20, 30]])
    out = rr._build_replay(padded, None, torch.tensor([[0, 1, 1, 1]]))
    assert out is None or bool((out < 0).all())


def test_trailing_eos_outside_the_mask_still_replays(replay):
    rr._STATE.pad_token_id = EOS
    _record([10, 20, 30, EOS], [[0, 1], [1, 2], [2, 3]])
    ids = torch.tensor([[EOS, 10, 20, 30]])
    mask = torch.tensor([[0, 1, 1, 1]])
    out = rr._build_replay(ids, None, mask)
    assert out is not None and out[1:, 0].tolist() == [[0, 1], [1, 2], [2, 3]]


def _missing(ids):
    completion = SimpleNamespace(token_ids = ids[-1:], routed_experts = None)
    return SimpleNamespace(prompt_token_ids = ids[:-1], outputs = [completion])


def _routed(ids, routes):
    routed = torch.tensor(routes).reshape(-1, 1, 2)
    completion = SimpleNamespace(token_ids = ids[-1:], routed_experts = routed)
    return SimpleNamespace(prompt_token_ids = ids[:-1], outputs = [completion])


@pytest.mark.parametrize("sibling", [False, True])
def test_missing_capture_does_not_reach_an_older_rollout(replay, sibling):
    rr._STATE.pad_token_id = EOS
    _record([10, 11, 2], [[0, 1], [1, 0]])
    ids = torch.tensor([[10, 11, 2]])
    assert rr._build_replay(ids, None, torch.ones_like(ids)) is not None
    rr._STATE.forwarded_since_record = True  # a scoring forward closed rollout 1
    # Rollout 2 regenerates the same tokens without routes.
    calls = [_missing([10, 11, 2])] + ([_routed([5, 6, 7], [[2, 3], [3, 2]])] if sibling else [])
    rr.record_routed_experts(calls, pad_token_id = EOS)
    assert rr._build_replay(ids, None, torch.ones_like(ids)) is None
    assert rr._build_replay(ids, None) is None
    if sibling:
        other = torch.tensor([[5, 6, 7]])
        out = rr._build_replay(other, None, torch.ones_like(other))
        assert out is not None and out[:2, 0].tolist() == [[2, 3], [3, 2]]
