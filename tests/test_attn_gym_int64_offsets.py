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

"""Vendored gather_attn reverse map at long context: its CSR offsets reach seq_len * topk and must not wrap.

Qwen4 QSA selects 2051 tokens per query, padded to topk 4096 for the gather kernel, so the offsets pass int32 at
524,288 tokens; the deterministic backward reads them. Shape math runs on the meta device (no memory)."""

import pytest
import torch

pytest.importorskip("triton")
try:
    from unsloth_zoo._vendored.attn_gym._backends.triton import utils
    from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl.triton import backward
except Exception as e:
    pytest.skip(
        reason = f"vendored gather_attn needs Triton >= 3.5 (triton.constexpr_function): {e}",
        allow_module_level = True,
    )


def test_offset_dtype_boundary():
    assert utils.query_map_offset_dtype(524_287, 4096) == torch.int32
    assert utils.query_map_offset_dtype(524_288, 4096) == torch.int64
    assert utils.query_map_offset_dtype(1 << 20, 2048) == torch.int64
    assert utils.query_map_offset_dtype(4096, 512) == torch.int32
    assert utils.query_map_offset_dtype(1 << 40, 0) == torch.int32
    with pytest.raises(ValueError):
        utils.query_map_offset_dtype((1 << 31) + 1, 1)


def test_requires_int64_offsets_at_exact_extent():
    assert not utils.requires_int64_offsets(torch.empty((1 << 31) - 1, device = "meta"))
    assert utils.requires_int64_offsets(torch.empty(1 << 31, device = "meta"))
    assert utils.requires_int64_offsets(None, torch.empty(2, 1 << 30, device = "meta"))


@pytest.mark.parametrize("seq_len, dtype", [(524_287, torch.int32), (524_288, torch.int64)])
def test_reverse_map_widens_at_qwen4_length(seq_len, dtype):
    kv_indices = torch.empty((1, seq_len, 4096), dtype = torch.int32, device = "meta")
    selected, offsets = backward._build_index_query_map(kv_indices, seq_len, None, None)
    assert offsets.dtype == dtype
    assert offsets.shape == (1, seq_len + 1)
    assert selected.dtype == torch.int32


def _reference_map(kv_indices, sparse_seq_len):
    batch, seq_len, topk = kv_indices.shape
    selected, offsets = [], []
    for b in range(batch):
        rows = [[] for _ in range(sparse_seq_len)]
        for q in range(seq_len):
            for slot in range(topk):
                key = int(kv_indices[b, q, slot])
                if 0 <= key < sparse_seq_len:
                    rows[key].append(q)
        # Offsets index the sorted flat selections, so the negative (unused) slots come first.
        offsets.append([int((kv_indices[b] < 0).sum())])
        for r in rows:
            offsets[-1].append(offsets[-1][-1] + len(r))
        selected.append([q for r in rows for q in r])
    return selected, torch.tensor(offsets)


def test_reverse_map_values_unchanged_when_widened(monkeypatch):
    g = torch.Generator().manual_seed(0)
    kv_indices = torch.randint(-1, 23, (2, 37, 8), generator = g, dtype = torch.int32)
    selected32, offsets32 = backward._build_index_query_map(kv_indices, 19, None, None)
    ref_selected, ref_offsets = _reference_map(kv_indices, 19)
    assert offsets32.dtype == torch.int32
    assert torch.equal(offsets32.long(), ref_offsets)
    for b in range(2):
        for key in range(19):
            lo, hi = int(ref_offsets[b, key]), int(ref_offsets[b, key + 1])
            start = int(ref_offsets[b, 0])
            assert sorted(selected32[b, lo:hi].tolist()) == ref_selected[b][lo - start:hi - start]
    monkeypatch.setattr(backward, "query_map_offset_dtype", lambda seq_len, topk: torch.int64)
    selected64, offsets64 = backward._build_index_query_map(kv_indices, 19, None, None)
    assert offsets64.dtype == torch.int64
    assert torch.equal(offsets64, offsets32.long())
    assert torch.equal(selected64, selected32)


def test_fake_state_matches_launcher_dtype():
    from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl import ops  # noqa: F401
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        for seq_len, dtype in ((524_287, torch.int32), (524_288, torch.int64)):
            query = torch.empty((1, 16, seq_len, 512), dtype = torch.bfloat16, device = "cuda")
            sparse_kv = torch.empty((1, 1, seq_len, 512), dtype = torch.bfloat16, device = "cuda")
            kv_indices = torch.empty((1, seq_len, 4096), dtype = torch.int32, device = "cuda")
            sink = torch.empty((16,), dtype = torch.float32, device = "cuda")
            _, _, state = torch.ops.unsloth_attn_gym._gather_attn_fwd(
                query, sparse_kv, None, kv_indices, sink, None, None, 0, True, 1.0, True, "triton",
            )
            assert state[1].dtype == dtype, (seq_len, state[1].dtype)
