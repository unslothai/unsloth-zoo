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

"""Per-expert weight scales (llama.cpp `<name>.scale`) on the grouped GGUF GEMM: applied in float32 before the
16-bit store, forward and dX. Scaling the 16-bit output afterwards cannot undo an overflow: the unscaled product
below is 96000 (inf in fp16), the scaled one 48000."""

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_TYPE_NAMES, GGMLType as T, dequantize_reference, gguf_grouped_mm
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.testing import random_packed

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


def _q8_0_stack(E, N, K, d = 1.0, q = 100):
    """Q8_0 blocks: float16 scale d, then 32 int8 codes q; every weight is d * q."""
    blocks = torch.empty(E * N * (K // 32), 34, dtype = torch.uint8)
    blocks[:, 0:2] = torch.tensor([d], dtype = torch.float16).view(torch.uint8)
    blocks[:, 2:] = torch.tensor(q, dtype = torch.int8).view(torch.uint8)
    return blocks.reshape(E, N, -1)


def _overflow_case(device):
    E, N, K = 3, 64, 64
    packed = _q8_0_stack(E, N, K).to(device)
    counts = torch.tensor([2, 0, 3], dtype = torch.int32, device = device)
    scales = torch.tensor([0.5, 0.25, 0.5], dtype = torch.float32, device = device)
    # 64 * 100 * 15 = 96000 > 65504 unscaled; 48000 after the 0.5 scale.
    x = torch.full((5, K), 15.0, dtype = torch.float16, device = device, requires_grad = True)
    return packed, counts, scales, x, (E, N, K)


def test_scaled_grouped_mm_does_not_overflow_fp16():
    packed, counts, scales, x, shape = _overflow_case("cpu")
    # The bug: an unscaled 16-bit store overflows before any later per-expert scale.
    with torch.no_grad():
        assert torch.isinf(gguf_grouped_mm(x, packed, T.Q8_0, shape, counts)).all()
    y = gguf_grouped_mm(x, packed, T.Q8_0, shape, counts, scales = scales)
    assert torch.isfinite(y).all()
    assert (y.float() == 48000.0).all()
    # dX = s_e (g @ W_e): 64 rows * 100 * 15 * 0.5 = 48000 per value as well.
    (dx,) = torch.autograd.grad(y, x, torch.full_like(y, 15.0))
    assert torch.isfinite(dx).all() and (dx.float() == 48000.0).all()


def _oracle(x, w, scales, counts, transpose_b):
    E = w.shape[0]
    rows = torch.repeat_interleave(torch.arange(E, device = x.device), counts.long())
    ws = w.double() * scales.double().view(-1, 1, 1)
    b = ws[rows].transpose(1, 2) if transpose_b else ws[rows]
    return torch.bmm(x.double().unsqueeze(1), b).squeeze(1)


def _stock(x, w, scales, counts, transpose_b):
    # The dense model's product: the scaled weight rounded once to x's dtype.
    E = w.shape[0]
    rows = torch.repeat_interleave(torch.arange(E, device = x.device), counts.long())
    ws = (w.float() * scales.float().view(-1, 1, 1)).to(x.dtype)
    b = ws[rows].transpose(1, 2) if transpose_b else ws[rows]
    return torch.bmm(x.unsqueeze(1), b).squeeze(1)


def _check_vs_oracle(device, dtype, ggml_type, transpose_b, monkeypatch, chunk_elems = None):
    if chunk_elems is not None:
        monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", chunk_elems)
    E, N, K = 5, 32, 256
    packed = random_packed(ggml_type, E * N, K, seed = 11, special = False).reshape(E, N, -1).to(device)
    w = dequantize_reference(packed.cpu(), ggml_type, (E, N, K)).to(device)
    counts = torch.tensor([3, 0, 9, 1, 4], dtype = torch.int32, device = device)
    scales = torch.tensor([0.5, 3.0, 0.125, 2.0, 0.75], dtype = torch.float32, device = device)
    M = int(counts.sum())
    x = (torch.randn(M, K if transpose_b else N, device = device) * 0.1).to(dtype).requires_grad_()
    y = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts, transpose_b = transpose_b, scales = scales)
    ref, stock = _oracle(x, w, scales, counts, transpose_b), _stock(x, w, scales, counts, transpose_b)
    assert (y.double() - ref).abs().mean() <= 1.5 * (stock.double() - ref).abs().mean() + 1e-12
    gy = torch.randn_like(y)
    (dx,) = torch.autograd.grad(y, x, gy)
    ref_dx, stock_dx = _oracle(gy, w, scales, counts, not transpose_b), _stock(gy, w, scales, counts, not transpose_b)
    assert (dx.double() - ref_dx).abs().mean() <= 1.5 * (stock_dx.double() - ref_dx).abs().mean() + 1e-12


@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
@pytest.mark.parametrize("chunk", [None, 32 * 256 * 2], ids = ["one_chunk", "one_expert_chunks"])
def test_scaled_grouped_cpu_vs_fp64(transpose_b, chunk, monkeypatch):
    _check_vs_oracle("cpu", torch.float32, T.Q4_K, transpose_b, monkeypatch, chunk)


def test_scales_validation():
    packed, counts, scales, x, shape = _overflow_case("cpu")
    with pytest.raises(ValueError, match = "scales"):
        gguf_grouped_mm(x, packed, T.Q8_0, shape, counts, scales = scales[:2])


@cuda
def test_scaled_grouped_cuda_does_not_overflow_fp16():
    packed, counts, scales, x, shape = _overflow_case("cuda")
    y = gguf_grouped_mm(x, packed, T.Q8_0, shape, counts, scales = scales)
    assert (y.float() == 48000.0).all()
    (dx,) = torch.autograd.grad(y, x, torch.full_like(y, 15.0))
    assert (dx.float() == 48000.0).all()


@cuda
@pytest.mark.parametrize("fused", ["1", "0"], ids = ["fused", "fallback"])
@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.Q8_0, T.NVFP4], ids = lambda t: GGML_TYPE_NAMES[t])
def test_scaled_grouped_cuda_vs_fp64(ggml_type, transpose_b, fused, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_FUSED", fused)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    launches = []
    real = gguf_ops._mm_launch
    monkeypatch.setattr(gguf_ops, "_mm_launch", lambda *a, **k: launches.append(a[-1] if len(a) > 13 else k.get("scales")) or real(*a, **k))
    _check_vs_oracle("cuda", dtype, ggml_type, transpose_b, monkeypatch)
    if fused == "1" and not gguf_ops._fma_dot(torch.device("cuda")):
        assert launches and all(s is not None for s in launches)
    else:
        assert not launches
