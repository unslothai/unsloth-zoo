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

"""The chunked grouped GGUF fallback uploads each chunk's routed-expert index from pinned memory with a non-blocking
copy, so a chunk that skips an empty expert no longer synchronizes the stream. Same index, same output;
UNSLOTH_GGUF_GROUPED_ASYNC_INDEX=0 restores the pageable (synchronizing) upload."""

import warnings

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_TYPE_NAMES, GGMLType as T, dequantize_reference, gguf_grouped_mm
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.testing import random_packed

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


def _case(E, N, K, counts, transpose_b, dtype, ggml_type = T.Q4_K, seed = 0, device = "cpu"):
    packed = random_packed(ggml_type, E * N, K, seed = seed, special = False).reshape(E, N, -1).to(device)
    counts = torch.tensor(counts, dtype = torch.int32, device = device)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(int(counts.sum()), K if transpose_b else N, generator = g).to(dtype).to(device)
    return x, packed, counts


def _reference(x, packed, ggml_type, shape, counts, transpose_b):
    E, N, K = shape
    w = dequantize_reference(packed.cpu(), ggml_type, (E, N, K)).double()
    rows = torch.repeat_interleave(torch.arange(E), counts.cpu().long())
    w = w[rows]
    return torch.bmm(x.cpu().double().unsqueeze(1), w.transpose(1, 2) if transpose_b else w).squeeze(1)


@pytest.mark.parametrize("setting", [None, "0"])
def test_expert_index_cpu(setting, monkeypatch):
    if setting is None:
        monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_ASYNC_INDEX", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_ASYNC_INDEX", setting)
    idx = gguf_ops._expert_index([0, 2, 5], torch.device("cpu"))
    assert idx.dtype == torch.int64 and idx.device.type == "cpu" and idx.tolist() == [0, 2, 5]
    assert not idx.is_pinned()


@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
def test_chunks_with_empty_experts_take_the_index(transpose_b, monkeypatch):
    # One chunk of 7 experts with two empty ones: index_select over the routed experts, and the product is right.
    E, N, K = 7, 16, 256
    x, packed, counts = _case(E, N, K, [3, 0, 5, 1, 0, 9, 2], transpose_b, torch.float32)
    seen = []
    real = gguf_ops._expert_index
    monkeypatch.setattr(gguf_ops, "_expert_index", lambda experts, device: seen.append(list(experts)) or real(experts, device))
    y = gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts, transpose_b = transpose_b)
    assert seen == [[0, 2, 3, 5, 6]]
    ref = _reference(x, packed, T.Q4_K, (E, N, K), counts, transpose_b)
    torch.testing.assert_close(y.double(), ref, rtol = 1e-4, atol = 1e-4 * float(ref.abs().max()))


def _sync_warnings(fn):
    torch.cuda.synchronize()
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            out = fn()
        finally:
            torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    # Only the per-operation report: the first use of the debug mode also warns that it is a prototype.
    return out, sum("called a synchronizing cuda operation" in str(w.message).lower() for w in caught)


@cuda
def test_expert_index_cuda_does_not_sync(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_ASYNC_INDEX", raising = False)
    dev = torch.device("cuda", torch.cuda.current_device())
    idx, syncs = _sync_warnings(lambda: gguf_ops._expert_index([1, 4, 7], dev))
    assert syncs == 0 and idx.device == dev and idx.tolist() == [1, 4, 7]
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_ASYNC_INDEX", "0")
    idx, syncs = _sync_warnings(lambda: gguf_ops._expert_index([1, 4, 7], dev))
    assert syncs >= 1 and idx.tolist() == [1, 4, 7]


@cuda
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.IQ1_S, T.Q3_K], ids = lambda t: GGML_TYPE_NAMES[int(t)])
@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
def test_grouped_fallback_bitwise_and_one_sync_per_call(ggml_type, transpose_b, monkeypatch):
    # Host-counts chunked fallback on every GPU; pre-sm80 decodes chunk by chunk (no one-expert path on main).
    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda *a, **k: False)
    monkeypatch.setattr(gguf_ops, "_native_grouped_gemm", lambda index: False)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    E, N, K = 16, 64, 512
    g = torch.Generator().manual_seed(0)
    counts = torch.randint(1, 40, (E,), generator = g).tolist()
    for e in (2, 7, 11):
        counts[e] = 0
    x, packed, counts_t = _case(E, N, K, counts, transpose_b, dtype, ggml_type = ggml_type, device = "cuda")
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", 5 * N * K)  # chunks [0 1 3 4 5] [6 8 9 10 12] [13 14 15]
    run = lambda: gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts_t, transpose_b = transpose_b)
    run()
    monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_ASYNC_INDEX", raising = False)
    got, syncs_head = _sync_warnings(run)
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_ASYNC_INDEX", "0")
    base, syncs_base = _sync_warnings(run)
    assert torch.equal(got, base)
    # Only the host counts sync is left; the pageable index uploads added one per chunk that skips an expert.
    assert syncs_head == 1 and syncs_base == 1 + 2, (syncs_head, syncs_base)
    ref = _reference(x, packed, ggml_type, (E, N, K), counts_t, transpose_b)
    assert float((got.cpu().double() - ref).abs().max()) <= 1e-2 * float(ref.abs().max())
