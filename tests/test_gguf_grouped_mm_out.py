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

"""The chunked grouped GGUF fallback (pre-sm80 training, sm86 / sm89, failed torch grouped GEMM) writes each expert's
product into its rows of the output (mm out=) instead of an indexed copy: same values as the indexed loop, bit for bit,
and UNSLOTH_GGUF_GROUPED_MM_OUT=0 restores the indexed loop. Default ("auto"): CUDA below sm80 only."""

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


def _count_mm_out(monkeypatch):
    real = gguf_ops._chunk_expert_mm
    taken = []

    def counting(*args, **kwargs):
        ok = real(*args, **kwargs)
        taken.append(ok)
        return ok

    monkeypatch.setattr(gguf_ops, "_chunk_expert_mm", counting)
    return taken


@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids = str)
@pytest.mark.parametrize("per", [1, 2, 64], ids = lambda p: f"experts_per_chunk{p}")
def test_mm_out_matches_indexed_loop_bitwise(transpose_b, dtype, per, monkeypatch):
    E, N, K = 7, 16, 256
    counts = [3, 0, 5, 1, 0, 9, 2]
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", per * N * K)
    x, packed, counts_t = _case(E, N, K, counts, transpose_b, dtype)
    taken = _count_mm_out(monkeypatch)
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_MM_OUT", "1")
    got = gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts_t, transpose_b = transpose_b)
    chunks = -(-sum(c > 0 for c in counts) // per)
    assert taken == [True] * chunks, taken
    taken.clear()
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_MM_OUT", "0")
    ref_loop = gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts_t, transpose_b = transpose_b)
    assert taken == [False] * chunks, taken
    assert torch.equal(got, ref_loop)
    ref = _reference(x, packed, T.Q4_K, (E, N, K), counts_t, transpose_b)
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(got.double(), ref, rtol = tol, atol = tol * float(ref.abs().max()))


def test_mm_out_declines_autograd_tracked_inputs(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_MM_OUT", "1")
    E, N, K = 3, 8, 256
    x, packed, counts = _case(E, N, K, [2, 1, 3], True, torch.float32)
    w = dequantize_reference(packed, T.Q4_K, (E, N, K), torch.float32)
    chunk = [(0, 0, 2), (1, 2, 3), (2, 3, 6)]
    out = torch.empty(6, N)
    with torch.enable_grad():
        assert gguf_ops._chunk_expert_mm(x.requires_grad_(), w, chunk, True, out) is False
    with torch.no_grad():
        assert gguf_ops._chunk_expert_mm(x, w, chunk, True, out) is True


def test_mm_out_backward_through_the_op(monkeypatch):
    # dX of gguf_grouped_mm is the transposed grouped product: it takes the same in place path.
    E, N, K = 5, 16, 256
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_MM_OUT", "1")
    x, packed, counts = _case(E, N, K, [4, 0, 2, 3, 1], True, torch.float32, seed = 3)
    taken = _count_mm_out(monkeypatch)
    x.requires_grad_()
    y = gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts, transpose_b = True)
    gy = torch.randn_like(y)
    y.backward(gy)
    assert taken and all(taken), taken
    w = dequantize_reference(packed, T.Q4_K, (E, N, K)).double()
    rows = torch.repeat_interleave(torch.arange(E), counts.long())
    ref = torch.bmm(gy.double().unsqueeze(1), w[rows]).squeeze(1)
    torch.testing.assert_close(x.grad.double(), ref, rtol = 1e-4, atol = 1e-4 * float(ref.abs().max()))


@pytest.mark.parametrize("setting, cap, want", [
    (None, (7, 5), True), ("auto", (7, 0), True), (None, (8, 6), False), (None, (8, 9), False), (None, (9, 0), False),
    ("0", (7, 5), False), ("1", (8, 9), True), ("1", (9, 0), True),
])
def test_mm_out_default_is_pre_sm80_cuda_only(setting, cap, want, monkeypatch):
    if setting is None:
        monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_MM_OUT", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_MM_OUT", setting)
    monkeypatch.setattr(gguf_ops, "_tensor_core_dot", lambda index: cap[0] >= 8)
    assert gguf_ops._grouped_mm_out_on(torch.device("cuda", 0)) is want
    # CPU follows the setting only when forced on.
    assert gguf_ops._grouped_mm_out_on(torch.device("cpu")) is (setting == "1")


@cuda
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.IQ1_S, T.Q3_K, T.Q8_0], ids = lambda t: GGML_TYPE_NAMES[int(t)])
@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
def test_mm_out_cuda_bitwise_vs_indexed_loop(ggml_type, transpose_b, monkeypatch):
    # Force the host-counts fallback on every GPU (sm80+ would otherwise take the fused / torch grouped kernels).
    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda *a, **k: False)
    monkeypatch.setattr(gguf_ops, "_native_grouped_gemm", lambda index: False)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    E, N, K = 16, 64, 512
    g = torch.Generator().manual_seed(0)
    counts = torch.randint(0, 40, (E,), generator = g).tolist()
    counts[3] = 0
    x, packed, counts_t = _case(E, N, K, counts, transpose_b, dtype, ggml_type = ggml_type, device = "cuda")
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", 5 * N * K)
    taken = _count_mm_out(monkeypatch)
    monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_MM_OUT", raising = False)
    auto = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts_t, transpose_b = transpose_b)
    assert taken and all(ok is (torch.cuda.get_device_capability()[0] < 8) for ok in taken), taken
    taken.clear()
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_MM_OUT", "1")
    got = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts_t, transpose_b = transpose_b)
    assert taken and all(taken), taken
    assert torch.equal(got, auto)
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_MM_OUT", "0")
    ref_loop = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts_t, transpose_b = transpose_b)
    assert torch.equal(got, ref_loop)
    ref = _reference(x, packed, ggml_type, (E, N, K), counts_t, transpose_b)
    scale = float(ref.abs().max())
    assert float((got.cpu().double() - ref).abs().max()) <= 1e-2 * scale
