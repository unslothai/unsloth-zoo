# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""CUDA packed expert stacks (NVFP4 / MXFP8 / MXFP4) on the dequantize + grouped GEMM path: with fewer rows than
7/8 of the experts only as many experts as rows are decoded (every routed one), never the dense (E, N, K) stack;
outputs and dX stay bitwise those of the whole-stack decode. The MXFP4 stacked-experts forward reads no host offsets
when one chunk holds every expert."""

import pytest
import torch

import unsloth_zoo.mxfp4_stacked_experts as mse
from unsloth_zoo.mxfp4_stacked_experts import mxfp4_grouped_linear
from unsloth_zoo.packed_experts import (
    packed_expert_grouped_linear,
    quantize_experts_mxfp4,
    quantize_experts_mxfp8,
    quantize_experts_nvfp4,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA device")


@pytest.fixture(autouse = True)
def _dequantize_path(monkeypatch):
    # The path this covers: no decode-in-GEMM kernel (sm_75, ROCm, or switched off).
    monkeypatch.setenv("UNSLOTH_PACKED_EXPERTS_FUSED", "0")
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", "0")
    monkeypatch.delenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", raising = False)


def _stack(fmt, E, N, K):
    g = torch.Generator().manual_seed(0)
    w = (torch.randn((E, N, K), generator = g) * 0.02).cuda()
    quant = {"nvfp4": quantize_experts_nvfp4, "mxfp8": quantize_experts_mxfp8, "mxfp4": quantize_experts_mxfp4}[fmt]
    return quant(w, torch.bfloat16)


def _routing(E, tokens, top_k, seed = 1):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(E, generator = g)[:top_k] for _ in range(tokens)]).reshape(-1)
    counts = torch.bincount(idx, minlength = E).cuda()
    return counts, int(idx.numel())


def _linear(fmt, x, param, counts, transpose_b):
    if fmt == "mxfp4":
        return mxfp4_grouped_linear(x, param, counts) if transpose_b else None
    return packed_expert_grouped_linear(x, param, counts, transpose_b)


def _run(fmt, param, counts, rows, in_dim, transpose_b, seed = 2):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((rows, in_dim), generator = g).to("cuda", torch.bfloat16).requires_grad_(True)
    out = _linear(fmt, x, param, counts, transpose_b)
    grad = torch.randn(out.shape, generator = g).to("cuda", torch.bfloat16)
    out.backward(grad)
    return out.detach(), x.grad


@pytest.mark.parametrize("fmt,transpose_b", [
    ("nvfp4", True), ("nvfp4", False), ("mxfp8", True), ("mxfp8", False), ("mxfp4", True),
])
@pytest.mark.parametrize("tokens", [1, 3])
def test_routed_only_decode_is_bitwise_the_whole_stack(monkeypatch, fmt, transpose_b, tokens):
    E, N, K, top_k = 32, 128, 256, 4
    param = _stack(fmt, E, N, K)
    counts, rows = _routing(E, tokens, top_k)
    in_dim = K if transpose_b else N
    before = dict(mse.ACTIVE_DEQUANT_STATS)
    out, dx = _run(fmt, param, counts, rows, in_dim, transpose_b)
    # Forward and dX each decoded `rows` experts instead of E.
    assert mse.ACTIVE_DEQUANT_STATS["calls"] - before["calls"] == 2
    assert mse.ACTIVE_DEQUANT_STATS["experts_dequantized"] - before["experts_dequantized"] == 2 * rows
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0")
    before = dict(mse.ACTIVE_DEQUANT_STATS)
    want, want_dx = _run(fmt, param, counts, rows, in_dim, transpose_b)
    assert mse.ACTIVE_DEQUANT_STATS == before   # the kill switch decodes the whole stack
    assert torch.equal(out, want)
    assert torch.equal(dx, want_dx)


def test_peak_holds_the_routed_experts_not_the_stack(monkeypatch):
    E, N, K, top_k, tokens = 64, 512, 1024, 4, 2
    param = _stack("nvfp4", E, N, K)
    counts, rows = _routing(E, tokens, top_k)
    x = torch.randn((rows, K), device = "cuda", dtype = torch.bfloat16)
    expert_bytes = N * K * 2

    def peak():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            out = packed_expert_grouped_linear(x, param, counts, True)
        torch.cuda.synchronize()
        del out
        return torch.cuda.max_memory_allocated() - base

    active = peak()
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0")
    whole = peak()
    assert whole >= E * expert_bytes
    # The routed experts' dense rows plus their gathered packed bytes (a quarter of that for NVFP4).
    assert active < 1.5 * rows * expert_bytes
    assert active * 4 < whole


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8", "mxfp4"])
def test_routed_decode_only_where_it_allocates_less(fmt):
    # Dense rows plus gathered packed bytes must stay within 7/8 of the dense stack: NVFP4 / MXFP4 (0.28 packed
    # bytes per dense byte) up to 0.68 E rows, MXFP8 (0.52) up to 0.57 E.
    E, N, K = 64, 64, 128
    param = _stack(fmt, E, N, K)
    limit = {"nvfp4": 43, "mxfp8": 36, "mxfp4": 44}[fmt]
    for rows, engaged in ((limit, True), (limit + 1, False)):
        counts = torch.zeros(E, dtype = torch.long)
        counts[:rows] = 1
        before = mse.ACTIVE_DEQUANT_STATS["calls"]
        x = torch.randn((rows, K), device = "cuda", dtype = torch.bfloat16)
        with torch.no_grad():
            _linear(fmt, x, param, counts.cuda(), True)
        assert (mse.ACTIVE_DEQUANT_STATS["calls"] - before == 1) == engaged, (fmt, rows)


def test_no_routed_rows_and_full_routing_keep_the_stack_path():
    E, N, K = 16, 64, 128
    param = _stack("nvfp4", E, N, K)
    before = dict(mse.ACTIVE_DEQUANT_STATS)
    empty = packed_expert_grouped_linear(
        torch.empty((0, K), device = "cuda", dtype = torch.bfloat16), param, torch.zeros(E, dtype = torch.long, device = "cuda"), True,
    )
    assert empty.shape == (0, N)
    counts = torch.full((E,), 2, device = "cuda")
    out = packed_expert_grouped_linear(torch.randn((2 * E, K), device = "cuda", dtype = torch.bfloat16), param, counts, True)
    assert out.shape == (2 * E, N)
    assert mse.ACTIVE_DEQUANT_STATS == before


def test_mxfp4_stacked_forward_reads_no_host_offsets(monkeypatch):
    from torch import nn
    E, H, inter, top_k, tokens = 8, 128, 64, 2, 48
    module = mse.Mxfp4StackedExperts(E, H, inter, nn.SiLU(), False, device = "cpu")
    g = torch.Generator().manual_seed(0)
    for name, shape in (("gate_up", (E, 2 * inter, H)), ("down", (E, H, inter))):
        q = quantize_experts_mxfp4(torch.randn(shape, generator = g) * 0.02, torch.bfloat16)
        getattr(module, f"{name}_blocks").data = q.data.clone()
        getattr(module, f"{name}_scales").data = q.mxfp4_scales.clone()
    module = module.finalize().cuda()
    idx = torch.stack([torch.randperm(E, generator = g)[:top_k] for _ in range(tokens)]).cuda()
    weight = torch.rand(tokens, top_k, generator = g).cuda()
    x = torch.randn(tokens, H, generator = g).to("cuda", torch.bfloat16).requires_grad_(True)
    module(x, idx, weight)   # warm-up: one-time probes may sync
    reads = []
    real_tolist = torch.Tensor.tolist

    def counting_tolist(self):
        if self.is_cuda:
            reads.append(tuple(self.shape))
        return real_tolist(self)

    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    out = module(x, idx, weight)
    out.float().sum().backward()
    assert reads == []
    monkeypatch.setenv("UNSLOTH_MXFP4_EAGER_HOST_ENDS", "1")
    module(x, idx, weight)
    assert reads == [(E,)]   # the kill switch restores the eager read


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_routed_decode_captures_in_a_cuda_graph(fmt):
    # Sync-free: the routed-expert selection and its offsets stay on the device, so a decode step can be captured.
    E, N, K = 32, 128, 256
    param = _stack(fmt, E, N, K)
    counts, rows = _routing(E, 2, 4)
    x = torch.randn((rows, K), device = "cuda", dtype = torch.bfloat16)
    with torch.no_grad():
        want = mse._chunked_grouped_mm(x, param, counts, None, torch.bfloat16, True).clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            mse._chunked_grouped_mm(x, param, counts, None, torch.bfloat16, True)
        torch.cuda.current_stream().wait_stream(stream)
        before = mse.ACTIVE_DEQUANT_STATS["calls"]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = mse._chunked_grouped_mm(x, param, counts, None, torch.bfloat16, True)
        assert mse.ACTIVE_DEQUANT_STATS["calls"] - before == 1
        graph.replay()
        torch.cuda.synchronize()
    torch.testing.assert_close(out, want, atol = 2e-2, rtol = 2e-2)


def test_routed_decode_honours_the_learned_chunk_budget(monkeypatch):
    E, N, K = 32, 128, 256
    param = _stack("nvfp4", E, N, K)
    counts, rows = _routing(E, 2, 4)
    x = torch.randn((rows, K), device = "cuda", dtype = torch.bfloat16)
    monkeypatch.setattr(mse, "_CHUNK_BUDGET", {})
    with torch.no_grad():
        want = mse._chunked_grouped_mm(x, param, counts, None, torch.bfloat16, True)
    real = mse._dequantize_experts_by_id

    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("routed experts do not fit")

    monkeypatch.setattr(mse, "_dequantize_experts_by_id", oom)
    before = mse.ACTIVE_DEQUANT_STATS["calls"]
    with torch.no_grad():
        out = mse._chunked_grouped_mm(x, param, counts, None, torch.bfloat16, True)
    # The failed routed decode lowers the budget below its size; the chunked path answers, and later calls skip it.
    budget = mse._CHUNK_BUDGET[x.device.index][0]
    assert budget < rows * N * K * 2
    monkeypatch.setattr(mse, "_dequantize_experts_by_id", real)
    with torch.no_grad():
        again = mse._chunked_grouped_mm(x, param, counts, None, torch.bfloat16, True)
    assert mse.ACTIVE_DEQUANT_STATS["calls"] == before
    assert torch.equal(out, want) and torch.equal(again, want)
