# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The "meta" default device shows misplaced allocations on a CPU-only runner."""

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
    # Model tensors are built outside the default-device scope.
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
