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

"""Grouped decode GEMV of gguf_grouped_mm (at most one row per two experts): route, each row bitwise the one-row
GEMV of its expert, fp64 bound, kill switch, CUDA graph capture with new routing per replay, compile without breaks.
On by default below sm80 only; UNSLOTH_GGUF_GROUPED_GEMV=1 runs it here on any GPU."""

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_BLOCK, GGML_TYPE_NAMES, GGMLType as T, dequantize_reference, gguf_grouped_mm, gguf_linear
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.testing import random_packed

cuda = pytest.mark.skipif(
    not (gguf_ops.gguf_kernels_available() and gguf_ops._dot_lowers(torch.cuda.current_device())),
    reason = "needs CUDA and the Triton GGUF kernels",
)
TYPES = [T.Q4_K, T.Q5_K, T.Q6_K, T.Q8_0, T.Q4_0, T.Q2_K, T.Q3_K, T.IQ4_XS, T.IQ2_XXS, T.MXFP4, T.NVFP4]


def _half():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def _id(t):
    return GGML_TYPE_NAMES[t]


def _row_length(t):
    qk = GGML_BLOCK[t][0]
    return qk * (3 if qk >= 256 else 24)


def _count_launches(monkeypatch):
    calls = {"gemv": 0, "mm": 0, "dequant": 0}
    for name, key in (("_gemv_grouped_launch", "gemv"), ("_mm_launch", "mm"), ("_dequantize_impl", "dequant")):
        real = getattr(gguf_ops, name)

        def wrap(*a, _real = real, _key = key, **k):
            calls[_key] += 1
            return _real(*a, **k)

        monkeypatch.setattr(gguf_ops, name, wrap)
    return calls


def _decode_routing(E, tokens, top_k, seed):
    g = torch.Generator().manual_seed(seed)
    experts = torch.stack([torch.randperm(E, generator = g)[:top_k] for _ in range(tokens)]).reshape(-1)
    counts = torch.bincount(experts, minlength = E).to(torch.int32)
    return experts.sort().values, counts


def _bits_equal(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    same = (a.view(torch.int32) == b.view(torch.int32)) | (torch.isnan(a) & torch.isnan(b)) | ((a == 0) & (b == 0))
    return int((~same).sum())


@cuda
@pytest.mark.parametrize("host_sched", [False, True], ids = ["kernel_sched", "host_sched"])
@pytest.mark.parametrize("dtype", ["half", torch.float32], ids = ["half", "fp32"])
@pytest.mark.parametrize("ggml_type", TYPES, ids = _id)
def test_decode_gemv_rows_are_the_one_row_gemv(ggml_type, dtype, host_sched, monkeypatch):
    if not host_sched and gguf_ops._old_triton():
        pytest.skip("Triton < 3.3 always takes the host schedule")
    gguf_ops._dot_lowers(torch.cuda.current_device())  # cache it with the real Triton version first
    monkeypatch.setattr(gguf_ops, "_OLD_TRITON", host_sched)
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "1")
    dtype = _half() if dtype == "half" else dtype
    # E not a power of two (padded expert lanes), N not a multiple of the 4 output columns per program
    E, N, K = 17, 45, _row_length(ggml_type)
    packed = random_packed(ggml_type, E * N, K, seed = 3, special = False).reshape(E, N, -1).cuda()
    rows, counts = _decode_routing(E, 2, 4, seed = 1)
    counts = counts.cuda()
    M = int(counts.sum())
    x = (torch.randn(M, K, device = "cuda") * 0.05).to(dtype)
    calls = _count_launches(monkeypatch)
    y = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts)
    assert calls == {"gemv": 1, "mm": 0, "dequant": 0}
    for m in range(M):
        e = int(rows[m])
        one = gguf_linear(x[m:m + 1], packed[e], ggml_type, (N, K))
        assert _bits_equal(y[m:m + 1], one) == 0, (m, e)
    w64 = dequantize_reference(packed.cpu(), ggml_type, (E, N, K)).double()
    ref = torch.bmm(x.double().cpu().unsqueeze(1), w64[rows].transpose(1, 2)).squeeze(1)
    stock = torch.bmm(x.cpu().float().unsqueeze(1), w64.float()[rows].transpose(1, 2)).squeeze(1).to(dtype)
    err = (y.double().cpu() - ref).abs()
    # fp32 accumulation (K terms), then one rounding to the output dtype
    abs_dot = torch.bmm(x.double().cpu().abs().unsqueeze(1), w64[rows].abs().transpose(1, 2)).squeeze(1)
    bound = torch.finfo(dtype).eps * ref.abs() + K * torch.finfo(torch.float32).eps * abs_dot + 1e-30
    assert bool((err <= bound).all()), float((err - bound).max())
    assert err.mean() <= 1.5 * (stock.double() - ref).abs().mean() + 1e-12


@cuda
def test_decode_gemv_cutoff_backward_and_kill_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "1")
    dtype = _half()
    E, N, K = 8, 64, 512
    packed = random_packed(T.Q4_K, E * N, K, seed = 5, special = False).reshape(E, N, -1).cuda()
    counts = torch.tensor([1, 0, 2, 0, 0, 1, 0, 0], dtype = torch.int32, device = "cuda")
    x = (torch.randn(4, K, device = "cuda") * 0.05).to(dtype).requires_grad_()
    calls = _count_launches(monkeypatch)
    y = gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts)
    assert calls["gemv"] == 1
    # backward (x @ W[e]) never takes the GEMV
    calls.update(gemv = 0)
    (dx,) = torch.autograd.grad(y, x, torch.randn_like(y))
    assert calls["gemv"] == 0 and dx.shape == x.shape
    # more than one row per two experts: the tile kernel / fallback as before
    x5 = (torch.randn(5, K, device = "cuda") * 0.05).to(dtype)
    c5 = torch.tensor([1, 0, 2, 0, 0, 2, 0, 0], dtype = torch.int32, device = "cuda")
    gguf_grouped_mm(x5, packed, T.Q4_K, (E, N, K), c5)
    assert calls["gemv"] == 0
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "0")
    off = gguf_grouped_mm(x.detach(), packed, T.Q4_K, (E, N, K), counts)
    assert calls["gemv"] == 0
    w = dequantize_reference(packed.cpu(), T.Q4_K, (E, N, K)).double()
    rows = torch.repeat_interleave(torch.arange(E), counts.cpu().long())
    ref = torch.bmm(x.detach().double().cpu().unsqueeze(1), w[rows].transpose(1, 2)).squeeze(1)
    tol = 4 * torch.finfo(dtype).eps * ref.abs().max()
    assert (off.double().cpu() - ref).abs().max() <= tol
    assert (y.detach().double().cpu() - ref).abs().max() <= tol


@cuda
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.Q6_K, T.Q8_0], ids = _id)
def test_decode_gemv_cuda_graph_replays_new_routing(ggml_type, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "1")
    dtype = _half()
    E, N, K = 32, 48, _row_length(ggml_type)
    packed = random_packed(ggml_type, E * N, K, seed = 9, special = False).reshape(E, N, -1).cuda()
    _, counts0 = _decode_routing(E, 2, 8, seed = 0)
    counts = counts0.cuda()
    x = (torch.randn(16, K, device = "cuda") * 0.05).to(dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    calls = _count_launches(monkeypatch)
    with torch.cuda.graph(graph):
        out = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts)
    assert calls["gemv"] == 1 and calls["dequant"] == 0
    monkeypatch.undo()
    # undo() also dropped the switch: the eager reference must take the GEMV too
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "1")
    for seed in range(1, 4):
        _, c = _decode_routing(E, 2, 8, seed = seed)
        counts.copy_(c)
        x.copy_((torch.randn(16, K, device = "cuda") * 0.05).to(dtype))
        graph.replay()
        torch.cuda.synchronize()
        want = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts)
        assert _bits_equal(out, want) == 0


@cuda
def test_decode_gemv_compiles_without_breaks(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "1")
    dtype = _half()
    E, N, K = 16, 32, 256
    packed = random_packed(T.Q5_K, E * N, K, seed = 2, special = False).reshape(E, N, -1).cuda()
    _, counts = _decode_routing(E, 1, 8, seed = 4)
    counts = counts.cuda()
    x = (torch.randn(8, K, device = "cuda") * 0.05).to(dtype)

    def fn(x):
        return gguf_grouped_mm(x, packed, T.Q5_K, (E, N, K), counts) * 2

    torch._dynamo.reset()
    got = torch.compile(fn, fullgraph = True)(x)
    assert _bits_equal(got, fn(x)) == 0


@cuda
def test_decode_gemv_launch_failure_falls_back(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "1")
    dtype = _half()
    E, N, K = 8, 32, 256
    packed = random_packed(T.Q8_0, E * N, K, seed = 6, special = False).reshape(E, N, -1).cuda()
    counts = torch.tensor([1, 0, 0, 1, 0, 0, 1, 0], dtype = torch.int32, device = "cuda")
    x = (torch.randn(3, K, device = "cuda") * 0.05).to(dtype)
    want = gguf_grouped_mm(x, packed, T.Q8_0, (E, N, K), counts)

    def boom(*a, **k):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(gguf_ops, "_gemv_grouped_launch", boom)
    monkeypatch.setattr(gguf_ops, "_WARNED", set())
    with pytest.warns(UserWarning, match = "grouped GEMV"):
        got = gguf_grouped_mm(x, packed, T.Q8_0, (E, N, K), counts)
    tol = 4 * torch.finfo(dtype).eps * want.float().abs().max()
    assert (got.float() - want.float()).abs().max() <= tol
