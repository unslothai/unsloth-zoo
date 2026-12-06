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

"""Routing replay host tables stay on the CPU under a non-CPU default device (torch.set_default_device("cuda")
or `with torch.device(...)` around training). The default device here is "meta", which shows the same misplaced
allocations on a CPU-only runner."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import unsloth_zoo.routing_replay as rr

NUM_LAYERS = 2
TOP_K = 2
NUM_EXPERTS = 8


@pytest.fixture
def replay():
    rr.reset_routing_replay()
    rr._SIGNATURE_PROJECTIONS.clear()
    rr._STATE.num_layers = NUM_LAYERS
    yield rr
    rr.reset_routing_replay()
    rr._SIGNATURE_PROJECTIONS.clear()


def _capture(prompt, completion, routed, weights = None):
    out = SimpleNamespace(token_ids = list(completion), routed_experts = routed)
    if weights is not None:
        out.routed_weights = weights
    return SimpleNamespace(prompt_token_ids = list(prompt), outputs = [out])


def _rows(value, n):
    return np.stack([np.stack([np.arange(TOP_K) + value] * NUM_LAYERS)] * n) % NUM_EXPERTS


IDS = torch.tensor([[1, 2, 3, 4, 9, 10]])
POSITIONS = torch.arange(6).unsqueeze(0)


def _record_and_build(replay):
    # Turn 1, then a turn 2 that reuses turn 1's prefix rows (prompt_starts), then the training-side table.
    replay.record_routed_experts([_capture([1, 2], [3, 4], np.concatenate([_rows(0, 1), _rows(1, 1), _rows(2, 1)]))])
    replay.record_routed_experts([_capture([1, 2, 3, 4, 9], [10], _rows(5, 2))], prompt_starts = [3])
    rows = replay._lookup((1, 2, 3, 4, 9, 10))
    built = replay._build_replay(IDS, POSITIONS)
    return rows, built


def test_rollout_tables_stay_on_the_cpu(replay):
    want_rows, want_built = _record_and_build(replay)
    replay.reset_routing_replay()
    replay._STATE.num_layers = NUM_LAYERS
    with torch.device("meta"):
        rows, built = _record_and_build(replay)
    assert want_built is not None and bool((want_built >= 0).any())
    assert rows.device.type == "cpu" and built.device.type == "cpu"
    assert torch.equal(rows, want_rows)
    assert torch.equal(built, want_built)


def test_signature_projection_stays_on_the_cpu(replay):
    want = replay._signature_projection(8, torch.device("cpu")).clone()
    replay._SIGNATURE_PROJECTIONS.clear()
    with torch.device("meta"):
        got = replay._signature_projection(8, torch.device("cpu"))
    assert got.device.type == "cpu"
    assert torch.equal(got, want)


def test_r2_store_forward_stays_on_the_cpu(replay):
    # The forward's own tensors (built outside the default-device scope, like a model's).
    ids = torch.tensor([[5, 6, 7]])
    routed = torch.tensor([[0, 1], [2, 3], [4, 5]])

    def store():
        replay._STATE.r2_capture = {0: routed, 1: routed + 1}
        replay._STATE.r2_meta = (ids, None, None, [(0, 0, 3)])
        replay._r2_store_forward()
        return replay._STATE.r2_exact[(5, 6, 7)].copy()

    want = store()
    replay._STATE.r2_exact.clear()
    replay._STATE.r2_unpadded.clear()
    with torch.device("meta"):
        got = store()
    assert np.array_equal(got, want)
    assert got[:, 1].tolist() == (routed + 1).tolist()
