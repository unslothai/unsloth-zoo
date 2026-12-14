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

"""Grouped GGUF GEMM rows-per-expert cutoff: above the per-device cap a grouped call leaves the fused tile kernel for
the chunked dequantize + 16-bit GEMMs (one grouped GEMM per chunk on HBM parts and sm90+), except under CUDA graph capture."""

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_TYPE_NAMES, GGMLType as T, dequantize_reference, gguf_grouped_mm
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.testing import random_packed

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


@pytest.fixture
def fresh_caps(monkeypatch):
    monkeypatch.setattr(gguf_ops, "_GROUPED_ROW_CAPS", {})
    monkeypatch.setattr(gguf_ops, "_NATIVE_GROUPED_GEMM", {})
    monkeypatch.setattr(gguf_ops, "_GROUPED_MAX_ROWS_ENV", None)


@pytest.mark.parametrize("cap, kind", [((8, 9), "other"), ((8, 6), "other"), ((7, 5), "other"), ((12, 0), "sm120"), ((12, 1), "sm120"),
                                       ((8, 0), "hbm"), ((9, 0), "hbm"), ((10, 0), "hbm")])
def test_default_caps_by_device_and_format(cap, kind, fresh_caps, monkeypatch):
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
    k_quant, q6_k, small = {"hbm": gguf_ops._GROUPED_CAP_HBM, "sm120": gguf_ops._GROUPED_CAP_SM120, "other": gguf_ops._GROUPED_CAP_OTHER}[kind]
    assert gguf_ops._default_grouped_row_cap(0, T.Q4_K) == k_quant
    assert gguf_ops._default_grouped_row_cap(0, T.Q2_K) == k_quant
    assert gguf_ops._default_grouped_row_cap(0, T.Q6_K) == q6_k
    assert gguf_ops._default_grouped_row_cap(0, T.Q5_1) == small
    assert gguf_ops._default_grouped_row_cap(0, T.Q8_0) == small
    assert gguf_ops._native_grouped_gemm(0) == (kind == "hbm" or cap[0] >= 9)
    # A100 sweep: Q4_K at 128 rows per expert was 1.44x faster fused, so it must stay below the cap.
    if kind == "hbm":
        assert k_quant >= 128


def test_rocm_keeps_the_fused_kernel(fresh_caps, monkeypatch):
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: True)
    assert gguf_ops._default_grouped_row_cap(0, T.Q4_K) >= 1 << 20
    assert not gguf_ops._native_grouped_gemm(0)


@pytest.mark.parametrize("value, want", [("0", 0), ("7", 7), ("-3", 0)])
def test_env_override(value, want, fresh_caps, monkeypatch):
    monkeypatch.setattr(gguf_ops, "_GROUPED_MAX_ROWS_ENV", value)
    assert gguf_ops._grouped_row_cap(torch.device("cuda", 0), T.Q4_K) == want


def test_chunk_grouped_mm_declines_off_cuda():
    x = torch.randn(4, 8)
    assert gguf_ops._chunk_grouped_mm(x, torch.randn(2, 8, 8), [(0, 0, 2), (1, 2, 4)], True, torch.empty(4, 8)) is False


def _oracle(x, w, counts, transpose_b):
    rows = torch.repeat_interleave(torch.arange(w.shape[0], device = x.device), counts.long())
    b = w.double()[rows].transpose(1, 2) if transpose_b else w.double()[rows]
    return torch.bmm(x.double().unsqueeze(1), b).squeeze(1)


@cuda
@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.Q5_1], ids = lambda t: GGML_TYPE_NAMES[t])
def test_routing_above_and_below_the_cap(ggml_type, transpose_b, fresh_caps, monkeypatch):
    if gguf_ops._fma_dot(torch.device("cuda")) or not gguf_ops._fused_ok(torch.empty(1, device = "cuda", dtype = torch.bfloat16), ggml_type):
        pytest.skip(reason = "below sm80 grouped calls take the fused kernel only under graph capture, so no cutoff to route")
    monkeypatch.setattr(gguf_ops, "_GROUPED_MAX_ROWS_ENV", "4")
    # The host-counts chunks (sm120 would take the device-window chunks, covered in test_gguf_grouped_device_chunks).
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_DEVICE", "0")
    launches, chunks = [], []
    real_mm, real_chunk = gguf_ops._mm_launch, gguf_ops._chunk_grouped_mm
    monkeypatch.setattr(gguf_ops, "_mm_launch", lambda *a, **k: launches.append(a[12]) or real_mm(*a, **k))
    monkeypatch.setattr(gguf_ops, "_chunk_grouped_mm", lambda *a, **k: chunks.append(real_chunk(*a, **k)) or chunks[-1])
    torch.manual_seed(0)
    E, N, K = 6, 64, 256
    packed = random_packed(ggml_type, E * N, K, seed = 2, special = False).reshape(E, N, -1).cuda()
    w = dequantize_reference(packed.cpu(), ggml_type, (E, N, K)).cuda()
    for counts_l, fused in (([1, 0, 3, 4, 2, 1], True), ([9, 0, 7, 3, 12, 5], False)):
        launches.clear()
        chunks.clear()
        counts = torch.tensor(counts_l, dtype = torch.int32, device = "cuda")
        x = (torch.randn(sum(counts_l), K if transpose_b else N, device = "cuda") * 0.1).bfloat16()
        y = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts, transpose_b = transpose_b)
        ref = _oracle(x, w, counts, transpose_b)
        # Stock = bf16 weights in fp32, rounded to the bf16 output like y (an unrounded stock flaked 1 in 15 on L4).
        stock = _oracle(x.float(), w.bfloat16().float(), counts, transpose_b).to(x.dtype)
        assert (y.double() - ref).abs().mean() <= 1.5 * (stock - ref).abs().mean() + 1e-3
        if fused:
            assert launches == [True] and not chunks
        else:
            assert not launches
            assert chunks and all(c == gguf_ops._native_grouped_gemm(0) for c in chunks)
    # Under CUDA graph capture (no host counts) the fused kernel stays, whatever the rows per expert.
    launches.clear()
    monkeypatch.setattr(gguf_ops, "_no_host_sync", lambda device: True)
    gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts, transpose_b = transpose_b)
    assert launches == [True]
