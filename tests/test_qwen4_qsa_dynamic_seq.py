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

"""Qwen4 QSA: the chunked top-k indexer must not pin the compiled attention to one sequence length.

Packed GRPO rows change length every step. Tracing the row-block loop specialized the length, so the compiled
attention recompiled (about 10 s each) for every new packed length."""
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402

BUDGET, GROUP, HEAD_DIM, ROWS = 16, 4, 8, 64


def _select_topk_indices(scores, budget):
    # transformers' select_topk_indices (non-deterministic branch)
    k = min(budget, scores.shape[-1])
    top_scores, indices = scores.topk(k, dim = -1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def _inputs(seq, generator):
    q = torch.randn(1, seq, 2, HEAD_DIM, generator = generator)
    k = torch.randn(1, -(-seq // GROUP), HEAD_DIM, generator = generator)
    # Two packed documents: the cumulative counts jump at the second document's start.
    split = seq // 3
    counts = torch.cat([torch.arange(split + 1), torch.arange(split + 2, seq + 2)])[None]
    return q, k, counts


def _attention(q, k, counts):
    indices = zoo._qsa_topk_select_rows(
        q * 1.0, k, counts, BUDGET, GROUP, HEAD_DIM, ROWS, _select_topk_indices
    )
    return indices + 0


def test_chunked_indexer_keeps_sequence_length_dynamic():
    from torch._dynamo.testing import CompileCounter

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(_attention, backend = counter, dynamic = True)
    generator = torch.Generator().manual_seed(0)
    frames = []
    for seq in (200, 216, 232, 260):
        q, k, counts = _inputs(seq, generator)
        assert torch.equal(compiled(q, k, counts), _attention(q, k, counts))
        frames.append(counter.frame_count)
    torch._dynamo.reset()
    # The first length compiles; every later packed length reuses it.
    assert frames[1:] == [frames[0]] * 3, frames


@pytest.mark.parametrize("seq", [63, 64, 65, 200])
def test_chunked_indexer_matches_one_block(seq):
    # Row blocks give the same indices as scoring every query row at once.
    q, k, counts = _inputs(seq, torch.Generator().manual_seed(seq))
    chunked = zoo._qsa_topk_select_rows(q, k, counts, BUDGET, GROUP, HEAD_DIM, ROWS, _select_topk_indices)
    whole = zoo._qsa_topk_select_rows(q, k, counts, BUDGET, GROUP, HEAD_DIM, seq, _select_topk_indices)
    assert chunked.shape == (1, seq, BUDGET + GROUP - 1)
    assert torch.equal(chunked, whole)
