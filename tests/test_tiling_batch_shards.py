# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.tiled_mlp import patch_mlp


class _RecordingMLP(torch.nn.Module):

    def __init__(self, hidden):
        super().__init__()
        self.up = torch.nn.Linear(hidden, hidden, bias = False)
        self.rows_seen = []

    def forward(self, x):
        self.rows_seen.append(x.shape[-2])
        return self.up(x)
pass


@pytest.mark.parametrize(("bsz", "qlen"), [(1, 32), (2, 32), (4, 32), (8, 64)])
def test_arctic_tiles_stay_within_one_chunk(bsz, qlen):
    hidden = 8  # arctic chunk size = hd
    mlp = _RecordingMLP(hidden)
    reference = _RecordingMLP.forward
    patch_mlp(mlp, target_arctic = True)
    mlp.rows_seen.clear()

    x = torch.randn(bsz, qlen, hidden)
    out = mlp(x)

    assert mlp.rows_seen, "the tiled forward never called the wrapped MLP"
    assert max(mlp.rows_seen) <= hidden, f"tile of {max(mlp.rows_seen)} rows exceeds chunk size {hidden}"
    assert sum(mlp.rows_seen) == bsz * qlen, "the tiles must cover the flattened batch exactly once"

    expected = reference(mlp, x.reshape(1, -1, hidden)).reshape(bsz, qlen, hidden)
    torch.testing.assert_close(out, expected)
pass
