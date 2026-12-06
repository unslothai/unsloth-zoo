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

triton = pytest.importorskip("triton")
if not hasattr(triton, "constexpr_function"):
    pytest.skip("vendored gather_attn needs Triton >= 3.5 (triton.constexpr_function)", allow_module_level = True)

from unsloth_zoo._vendored.attn_gym._backends.triton import utils # noqa: E402
from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl.triton import backward # noqa: E402


def test_offset_dtype_boundary():
    assert utils.query_map_offset_dtype(524_287, 4096) == torch.int32
    assert utils.query_map_offset_dtype(524_288, 4096) == torch.int64
    assert utils.query_map_offset_dtype(1 << 20, 2048) == torch.int64
    assert utils.query_map_offset_dtype(4096, 512) == torch.int32
    assert utils.query_map_offset_dtype(1 << 40, 0) == torch.int32
    # int32 offsets leave room for a whole BLOCK_M tile past the last entry.
    headroom = utils.QUERY_MAP_TILE_HEADROOM
    assert utils.query_map_offset_dtype((1 << 31) - headroom, 1) == torch.int32
    assert utils.query_map_offset_dtype((1 << 31) - headroom + 1, 1) == torch.int64
    assert utils.query_map_offset_dtype(((1 << 26) - 1), 32) == torch.int64  # 2**31 - 32


@pytest.mark.parametrize("block_m", [16, 32, 64])
def test_int32_tile_walk_cannot_wrap(block_m):
    # The sparse-KV gradient walks tl.range(entry_start, entry_end, BLOCK_M) and forms
    # entry_tile + arange(BLOCK_M) in the offsets' dtype: with int32 offsets the largest
    # lane of the last tile must stay below 2**31.
    largest_int32_end = (1 << 31) - utils.QUERY_MAP_TILE_HEADROOM
    assert utils.query_map_offset_dtype(largest_int32_end, 1) == torch.int32
    last_tile = largest_int32_end - 1
    assert last_tile + block_m - 1 < (1 << 31)
    assert last_tile + block_m < (1 << 31)  # the loop's next induction value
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


def _check_same_map(kv_indices, sparse_seq_len, selected, offsets, ref_selected, ref_offsets):
    assert offsets.dtype == ref_offsets.dtype
    assert torch.equal(offsets, ref_offsets)
    for b in range(kv_indices.shape[0]):
        lo, hi = int(ref_offsets[b, 0]), int(ref_offsets[b, -1])
        # Every block's query list (the only part kernels read) matches a stable sort exactly.
        assert torch.equal(selected[b, lo:hi], ref_selected[b, lo:hi])


@pytest.mark.parametrize("chunk", [1, 7, 64, 296, 10_000])
def test_chunked_reverse_map_matches_single_sort(monkeypatch, chunk):
    g = torch.Generator().manual_seed(1)
    # Includes negative (unused) and out-of-pool keys, which bucket before and after the pool.
    kv_indices = torch.randint(-3, 26, (2, 37, 8), generator = g, dtype = torch.int32)
    sort_calls = []
    real_sort = torch.sort

    def stable_sort(t, *args, **kwargs):
        sort_calls.append(t.shape[-1])
        kwargs["stable"] = True
        return real_sort(t, *args, **kwargs)

    monkeypatch.setattr(torch, "sort", stable_sort)
    ref_selected, ref_offsets = backward._build_index_query_map(kv_indices, 19, None, None)
    assert sort_calls == [37 * 8]
    sort_calls.clear()

    monkeypatch.setattr(backward, "_SORT_MAX_ELEMENTS", 37 * 8 - 1)
    monkeypatch.setattr(backward, "_REVERSE_MAP_CHUNK", chunk)
    selected, offsets = backward._build_index_query_map(kv_indices, 19, None, None)
    # No single sort sees more than one chunk.
    assert sort_calls and max(sort_calls) <= chunk
    assert selected.shape == ref_selected.shape and selected.dtype == torch.int32
    _check_same_map(kv_indices, 19, selected, offsets, ref_selected, ref_offsets)

    monkeypatch.setattr(backward, "query_map_offset_dtype", lambda seq_len, topk: torch.int64)
    selected64, offsets64 = backward._build_index_query_map(kv_indices, 19, None, None)
    _check_same_map(kv_indices, 19, selected64, offsets64, ref_selected, ref_offsets.long())


def test_long_row_never_sorts_past_cuda_limit(monkeypatch):
    # seq_len * topk = 2**31 (Qwen4 QSA at 524,288 tokens): CUDA torch.sort up to torch 2.15
    # rejects a dimension longer than INT_MAX, so no single sort may see the whole row.
    real_sort = torch.sort
    sizes = []

    def checked_sort(t, *args, **kwargs):
        sizes.append(t.shape[-1])
        return real_sort(t, *args, **kwargs)

    monkeypatch.setattr(torch, "sort", checked_sort)
    kv_indices = torch.empty((1, 524_288, 4096), dtype = torch.int32, device = "meta")
    selected, offsets = backward._build_index_query_map(kv_indices, 524_288, None, None)
    assert sizes and max(sizes) <= backward._SORT_MAX_ELEMENTS
    assert offsets.dtype == torch.int64 and offsets.shape == (1, 524_289)
    assert selected.shape == (1, 1 << 31) and selected.dtype == torch.int32


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("packed", [False, True])
def test_chunked_reverse_map_matches_single_sort_cuda(monkeypatch, packed):
    g = torch.Generator().manual_seed(2)
    kv_indices = torch.randint(-1, 40, (2, 300, 16), generator = g, dtype = torch.int32).cuda()
    cu_seqlens = torch.tensor([0, 100, 300], dtype = torch.int32, device = "cuda") if packed else None
    ref_selected, ref_offsets = backward._build_index_query_map(kv_indices, 33, cu_seqlens, cu_seqlens)
    monkeypatch.setattr(backward, "_SORT_MAX_ELEMENTS", 1000)
    monkeypatch.setattr(backward, "_REVERSE_MAP_CHUNK", 333)
    selected, offsets = backward._build_index_query_map(kv_indices, 33, cu_seqlens, cu_seqlens)
    _check_same_map(kv_indices, 33, selected, offsets, ref_selected, ref_offsets)
