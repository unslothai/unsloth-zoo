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

"""The grouped GGUF fallback decodes expert chunks one at a time: the previous chunk must be freed before the next
decode allocates, so the peak holds one chunk, not two (CPU, weakrefs on the decoded chunks)."""

import weakref

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGMLType as T, dequantize_reference, gguf_grouped_mm
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.testing import random_packed


@pytest.mark.parametrize("device_bounds", [False, True], ids = ["host_counts", "device_counts"])
@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
def test_grouped_fallback_frees_each_chunk_before_the_next(device_bounds, transpose_b, monkeypatch):
    E, N, K = 6, 8, 64
    # One expert per chunk.
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", N * K)
    if device_bounds:
        monkeypatch.setattr(gguf_ops, "_no_host_sync", lambda device: True)
    real = gguf_ops._dequantize_impl
    decoded, alive_at_decode = [], []

    def counting(*args, **kwargs):
        alive_at_decode.append(sum(ref() is not None for ref in decoded))
        out = real(*args, **kwargs)
        decoded.append(weakref.ref(out))
        return out

    monkeypatch.setattr(gguf_ops, "_dequantize_impl", counting)
    packed = random_packed(T.Q8_0, E * N, K, seed = 1, special = False).reshape(E, N, -1)
    counts = torch.tensor([2, 0, 3, 1, 0, 4], dtype = torch.int32)
    M = int(counts.sum())
    x = torch.randn(M, K if transpose_b else N, dtype = torch.float32)
    y = gguf_grouped_mm(x, packed, T.Q8_0, (E, N, K), counts, transpose_b = transpose_b)
    assert len(alive_at_decode) >= 3
    assert max(alive_at_decode) == 0, alive_at_decode
    w = dequantize_reference(packed, T.Q8_0, (E, N, K)).double()
    rows = torch.repeat_interleave(torch.arange(E), counts.long())
    ref = torch.bmm(x.double().unsqueeze(1), w[rows].transpose(1, 2) if transpose_b else w[rows]).squeeze(1)
    torch.testing.assert_close(y.double(), ref, rtol = 1e-4, atol = 1e-4)


@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
def test_grouped_gemm_chunks_free_without_a_per_expert_view(transpose_b, monkeypatch):
    # When the torch grouped GEMM handles a chunk, the per-expert view `we` is never bound: freeing the chunk must
    # not touch it (UnboundLocalError), and the chunk must still be freed before the next decode. The grouped GEMM
    # runs on CUDA only, so it is stood in for here by the same per-expert products.
    E, N, K = 6, 8, 64
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", N * K)
    handled = []

    def grouped(x, w, chunk, trans_b, out):
        for i, (_, start, end) in enumerate(chunk):
            out[start:end] = x[start:end] @ (w[i].t() if trans_b else w[i])
        handled.append(len(chunk))
        return True

    monkeypatch.setattr(gguf_ops, "_chunk_grouped_mm", grouped)
    real = gguf_ops._dequantize_impl
    decoded, alive_at_decode = [], []

    def counting(*args, **kwargs):
        alive_at_decode.append(sum(ref() is not None for ref in decoded))
        out = real(*args, **kwargs)
        decoded.append(weakref.ref(out))
        return out

    monkeypatch.setattr(gguf_ops, "_dequantize_impl", counting)
    packed = random_packed(T.Q8_0, E * N, K, seed = 2, special = False).reshape(E, N, -1)
    counts = torch.tensor([2, 0, 3, 1, 0, 4], dtype = torch.int32)
    M = int(counts.sum())
    x = torch.randn(M, K if transpose_b else N, dtype = torch.float32)
    y = gguf_grouped_mm(x, packed, T.Q8_0, (E, N, K), counts, transpose_b = transpose_b)
    assert sum(handled) == 4 and max(alive_at_decode) == 0, (handled, alive_at_decode)
    w = dequantize_reference(packed, T.Q8_0, (E, N, K)).double()
    rows = torch.repeat_interleave(torch.arange(E), counts.long())
    ref = torch.bmm(x.double().unsqueeze(1), w[rows].transpose(1, 2) if transpose_b else w[rows]).squeeze(1)
    torch.testing.assert_close(y.double(), ref, rtol = 1e-4, atol = 1e-4)
