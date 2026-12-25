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

"""The fused GGUF kernels load the bias at unit stride (BIAS + rows), so a strided bias must reach them contiguous."""

import contextlib

import pytest
import torch

from unsloth_zoo.gguf_kernels import gguf_linear
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.formats import GGMLType as T
from unsloth_zoo.gguf_kernels.reference import dequantize_reference
from unsloth_zoo.gguf_kernels.testing import random_packed

N, K = 16, 256


def _unit_stride(bias):
    return torch.as_strided(bias, (bias.shape[0],), (1,))


def _ref(x, packed, ggml_type, bias):
    w = dequantize_reference(packed, ggml_type, (N, K), torch.float32)
    return x.float() @ w.t() + bias.float()


@pytest.mark.parametrize("M, rows_cap", [(1, 0), (3, 0), (3, 8)], ids = ["gemv", "tile", "rows"])
def test_cpu_fused_routes_get_a_contiguous_bias(monkeypatch, M, rows_cap):
    seen = []

    def emulate(x2, packed, ggml_type, out, bias):
        seen.append(bias.is_contiguous())
        w = dequantize_reference(packed, ggml_type, (N, K), torch.float32)
        out.copy_((x2.float() @ w.t() + _unit_stride(bias).float()).to(out.dtype))
        return out

    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda x, t: True)
    monkeypatch.setattr(gguf_ops, "_fused_max_rows", lambda *a, **k: 1 << 20)
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(gguf_ops, "_gemv_launch", lambda x1, p, t, out, bias, n, k: emulate(x1, p, t, out, bias))
    monkeypatch.setattr(
        gguf_ops, "_mm_launch", lambda x2, p, t, out, bias, *a: emulate(x2, p, t, out, bias)
    )
    monkeypatch.setattr(gguf_ops, "_gemv_rows_max", lambda device: rows_cap)
    monkeypatch.setattr(gguf_ops, "_gemv_rows_launch", lambda x2, p, t, out, bias, *a: emulate(x2, p, t, out, bias))
    packed = random_packed(T.Q8_0, N, K, special = False)
    x = torch.randn(M, K, dtype = torch.float16)
    store = torch.arange(2 * N, dtype = torch.float16)
    bias = store[::2]
    y = gguf_linear(x, packed, T.Q8_0, (N, K), bias)
    assert seen == [True]
    torch.testing.assert_close(y.float(), _ref(x, packed, T.Q8_0, bias), atol = 2e-2, rtol = 2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("M", [1, 3])
@pytest.mark.parametrize("ggml_type", [T.Q8_0, T.Q4_K])
def test_cuda_strided_bias_matches_reference(M, ggml_type):
    if not gguf_ops._fused_ok(torch.empty(1, device = "cuda", dtype = torch.float16), ggml_type):
        pytest.skip("fused GGUF kernels are off on this device")
    torch.manual_seed(0)
    packed = random_packed(ggml_type, N, K, special = False, device = "cuda")
    x = torch.randn(M, K, dtype = torch.float16, device = "cuda")
    store = torch.randn(2 * N, dtype = torch.float16, device = "cuda")
    bias = store[::2]
    y = gguf_linear(x, packed, ggml_type, (N, K), bias)
    torch.testing.assert_close(y.float(), _ref(x, packed, ggml_type, bias), atol = 5e-2, rtol = 2e-2)
    dense = gguf_linear(x, packed, ggml_type, (N, K), bias.contiguous())
    torch.testing.assert_close(y, dense, atol = 0, rtol = 0)


@pytest.mark.parametrize("rows_cap", [0, 8], ids = ["tile", "rows"])
@pytest.mark.parametrize("lead", [(3,), (1, 3), (3, 1)])
def test_cpu_a_bias_per_output_value_reaches_the_kernels(monkeypatch, rows_cap, lead):
    seen = []

    def emulate(x2, packed, ggml_type, out, bias):
        seen.append((tuple(bias.shape), bias.is_contiguous(), gguf_ops._bias_kind(bias)))
        w = dequantize_reference(packed, ggml_type, (N, K), torch.float32)
        out.copy_((x2.float() @ w.t() + bias.float()).to(out.dtype))
        return out

    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda x, t: True)
    monkeypatch.setattr(gguf_ops, "_fused_max_rows", lambda *a, **k: 1 << 20)
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(gguf_ops, "_gemv_rows_max", lambda device: rows_cap)
    monkeypatch.setattr(gguf_ops, "_gemv_rows_launch", lambda x2, p, t, out, bias, *a: emulate(x2, p, t, out, bias))
    monkeypatch.setattr(gguf_ops, "_mm_launch", lambda x2, p, t, out, bias, *a: emulate(x2, p, t, out, bias))
    packed = random_packed(T.Q8_0, N, K, special = False)
    x = torch.randn(*lead, K, dtype = torch.float16)
    bias = torch.randn(*lead, 2 * N, dtype = torch.float32)[..., ::2]
    y = gguf_linear(x, packed, T.Q8_0, (N, K), bias)
    assert seen == [((3, N), True, 2)] and y.shape == (*lead, N)
    torch.testing.assert_close(y.float(), _ref(x, packed, T.Q8_0, bias), atol = 2e-2, rtol = 2e-2)
    # A bias per row is not one per value: F.linear broadcasts it, and so does a failed launch with any bias.
    per_row = gguf_linear(x.reshape(3, K), packed, T.Q8_0, (N, K), torch.randn(3, 1, dtype = torch.float16))
    assert len(seen) == 1 and per_row.shape == (3, N)

    def fails(*a, **k):
        raise RuntimeError("no launch")

    monkeypatch.setattr(gguf_ops, "_gemv_rows_launch", fails)
    monkeypatch.setattr(gguf_ops, "_mm_launch", fails)
    monkeypatch.setattr(gguf_ops, "_launch_ok", lambda err: True)
    torch.testing.assert_close(gguf_linear(x, packed, T.Q8_0, (N, K), bias).float(), y.float(), atol = 4e-2, rtol = 4e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("M", [2, 7, 24, 100])
@pytest.mark.parametrize("ggml_type", [T.Q8_0, T.Q4_K, T.Q6_K, T.IQ4_XS])
def test_cuda_a_small_lora_part_survives_the_one_rounding(M, ggml_type):
    if not gguf_ops._fused_ok(torch.empty(1, device = "cuda", dtype = torch.float16), ggml_type):
        pytest.skip("fused GGUF kernels are off on this device")
    torch.manual_seed(0)
    packed = random_packed(ggml_type, 512, 1024, special = False, device = "cuda")
    x = torch.randn(M, 1024, dtype = torch.float16, device = "cuda") * 0.1
    base = x.float() @ dequantize_reference(packed.cpu(), ggml_type, (512, 1024), torch.float32).cuda().t()
    part = torch.randn(M, 512, device = "cuda") * base.std() * 2e-4
    y = gguf_linear(x, packed, ggml_type, (512, 1024), part.half())
    kept = ((y.float() - base) * part).sum() / part.square().sum()
    assert abs(kept.item() - 1) < 0.2
