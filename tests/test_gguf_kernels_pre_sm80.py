# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_TYPE_NAMES, GGMLType as T, dequantize_reference, gguf_grouped_mm, gguf_linear, gguf_linear_backward_input
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.testing import random_packed


@pytest.fixture
def spoof(monkeypatch):
    calls = {"mm": 0, "gemv": 0, "rows": 0, "deq": 0}

    def mm(x2, packed, ggml_type, out, *a, **k):
        calls["mm"] += 1
        return out.zero_()

    def gemv(x1, packed, ggml_type, out, *a, **k):
        calls["gemv"] += 1
        return out.zero_()

    def rows(x2, packed, ggml_type, out, *a, **k):
        calls["rows"] += 1
        return out.zero_()

    def deq(packed, ggml_type, shape, dtype):
        calls["deq"] += 1
        return dequantize_reference(packed, ggml_type, shape, dtype)

    def setup(cap):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cap)
        monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
        monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a, **k: False)
        monkeypatch.setattr(gguf_ops, "_triton_ok", lambda t: True)
        monkeypatch.setattr(gguf_ops, "_OLD_TRITON", False)
        monkeypatch.setattr(gguf_ops, "_mm_launch", mm)
        monkeypatch.setattr(gguf_ops, "_gemv_launch", gemv)
        monkeypatch.setattr(gguf_ops, "_gemv_rows_launch", rows)
        monkeypatch.setattr(gguf_ops, "_dequantize_impl", deq)
        monkeypatch.setattr(gguf_ops, "_GEMV_ROWS_ENV", None)
        monkeypatch.delenv("UNSLOTH_GGUF_FUSED", raising = False)
        monkeypatch.delenv("UNSLOTH_GGUF_PRE_SM80_FUSED", raising = False)
        for name in ("_ROW_CAPS", "_DOT_LOWERS", "_NATIVE_BF16", "_TENSOR_CORE_DOT"):
            cache = getattr(gguf_ops, name, None)
            if cache is not None:
                monkeypatch.setattr(gguf_ops, name, {})
        for k in calls:
            calls[k] = 0
        return calls

    return setup


def _dense(M, N = 32, K = 256, ggml_type = T.Q4_K):
    packed = random_packed(ggml_type, N, K, special = False)
    x = torch.randn(M, K, dtype = torch.float16)
    return x, packed, (N, K)


def _route(calls, fn):
    before = dict(calls)
    fn()
    return {k: calls[k] - before[k] for k in calls}


def _grouped_case(E = 6, N = 16, K = 256, counts = (5, 0, 3, 0, 0, 7)):
    packed = random_packed(T.Q4_K, E * N, K, special = False).reshape(E, N, -1)
    counts = torch.tensor(counts, dtype = torch.int32)
    x = torch.randn(int(counts.sum()), K, dtype = torch.float16)
    return x, packed, (E, N, K), counts


def test_sm75_dense_leaves_the_fma_tile_kernel(spoof):
    calls = spoof((7, 5))
    cap = gguf_ops._GEMV_ROWS_MAX
    for M, want in ((1, "gemv"), (2, "rows"), (3, "rows"), (4, "rows"), (8, "rows"), (cap, "rows"), (cap + 1, "deq"), (128, "deq"), (300, "deq")):
        x, packed, shape = _dense(M)
        got = _route(calls, lambda: gguf_linear(x, packed, T.Q4_K, shape))
        assert got[want] == 1 and sum(got.values()) == 1, (M, got)
    x, packed, shape = _dense(4)
    assert _route(calls, lambda: gguf_linear(x.float(), packed, T.Q4_K, shape))["deq"] == 1
    # dX has no GEMV: dequantize + matmul even from one row.
    for M, want in ((1, "deq"), (4, "deq"), (16, "deq")):
        gy = torch.randn(M, 32, dtype = torch.float16)
        got = _route(calls, lambda: gguf_linear_backward_input(gy, packed, T.Q4_K, shape))
        assert got[want] == 1 and sum(got.values()) == 1, (M, got)


@pytest.mark.parametrize("setting, cap", [("0", 0), ("4", 4), ("off", None)])
def test_sm75_gemv_rows_kill_switch(spoof, monkeypatch, setting, cap):
    calls = spoof((7, 5))
    monkeypatch.setattr(gguf_ops, "_GEMV_ROWS_ENV", setting)
    cap = gguf_ops._GEMV_ROWS_MAX if cap is None else cap
    for M in (2, 4, 5):
        x, packed, shape = _dense(M)
        got = _route(calls, lambda: gguf_linear(x, packed, T.Q4_K, shape))
        assert got == {"mm": 0, "gemv": 0, "rows": int(M <= cap), "deq": int(M > cap)}, (setting, M, got)
    x, packed, shape = _dense(1)
    assert _route(calls, lambda: gguf_linear(x, packed, T.Q4_K, shape))["gemv"] == 1


def test_sm80_plus_multi_row_gemv_is_opt_in(spoof, monkeypatch):
    calls = spoof((8, 9))
    x, packed, shape = _dense(4, ggml_type = T.Q8_0)
    assert _route(calls, lambda: gguf_linear(x, packed, T.Q8_0, shape)) == {"mm": 1, "gemv": 0, "rows": 0, "deq": 0}
    monkeypatch.setattr(gguf_ops, "_GEMV_ROWS_ENV", "4")
    for M, want in ((1, "gemv"), (2, "rows"), (4, "rows"), (5, "mm")):
        x, packed, shape = _dense(M, ggml_type = T.Q8_0)
        got = _route(calls, lambda: gguf_linear(x, packed, T.Q8_0, shape))
        assert got[want] == 1 and sum(got.values()) == 1, (M, got)
    gy = torch.randn(4, 32, dtype = torch.float16)
    assert _route(calls, lambda: gguf_linear_backward_input(gy, packed, T.Q8_0, shape))["mm"] == 1


def test_rocm_keeps_its_routes(spoof, monkeypatch):
    calls = spoof((8, 9))
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a, **k: True)
    x, packed, shape = _dense(4)
    assert _route(calls, lambda: gguf_linear(x, packed, T.Q4_K, shape)) == {"mm": 1, "gemv": 0, "rows": 0, "deq": 0}
    monkeypatch.setattr(gguf_ops, "_GEMV_ROWS_ENV", "8")  # the env opt-in does not reach ROCm
    assert _route(calls, lambda: gguf_linear(x, packed, T.Q4_K, shape)) == {"mm": 1, "gemv": 0, "rows": 0, "deq": 0}


def test_sm75_gemv_rows_respects_the_other_switches(spoof, monkeypatch):
    calls = spoof((7, 5))
    x, packed, shape = _dense(4)
    monkeypatch.setenv("UNSLOTH_GGUF_FUSED", "0")
    assert _route(calls, lambda: gguf_linear(x, packed, T.Q4_K, shape))["deq"] == 1
    monkeypatch.delenv("UNSLOTH_GGUF_FUSED")
    assert _route(calls, lambda: gguf_linear(x.bfloat16(), packed, T.Q4_K, shape))["deq"] == 1
    p16 = random_packed(T.F16, 32, 256, special = False)
    assert _route(calls, lambda: gguf_linear(x, p16, T.F16, (32, 256)))["rows"] == 0


def test_sm75_grouped_takes_chunked_dequantize(spoof, monkeypatch):
    calls = spoof((7, 5))
    x, packed, shape, counts = _grouped_case()
    E, N, K = shape
    got = _route(calls, lambda: gguf_grouped_mm(x, packed, T.Q4_K, shape, counts))
    assert got["mm"] == 0 and got["deq"] == 1
    gy = torch.randn(x.shape[0], N, dtype = torch.float16)
    got = _route(calls, lambda: gguf_grouped_mm(gy, packed, T.Q4_K, shape, counts, transpose_b = False))
    assert got["mm"] == 0 and got["deq"] == 1
    monkeypatch.setattr(gguf_ops, "_no_host_sync", lambda device: True)
    assert _route(calls, lambda: gguf_grouped_mm(x, packed, T.Q4_K, shape, counts))["mm"] == 1
    monkeypatch.setattr(gguf_ops, "_no_host_sync", lambda device: False)
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", N * K)
    got = _route(calls, lambda: gguf_grouped_mm(x, packed, T.Q4_K, shape, counts))
    assert got["mm"] == 0 and got["deq"] == 3


def test_sm75_kill_switch_restores_the_tile_kernel(spoof, monkeypatch):
    calls = spoof((7, 5))
    monkeypatch.setenv("UNSLOTH_GGUF_PRE_SM80_FUSED", "1")
    x, packed, shape = _dense(16)
    assert _route(calls, lambda: gguf_linear(x, packed, T.Q4_K, shape))["mm"] == 1
    x, packed, shape = _dense(128)
    assert _route(calls, lambda: gguf_linear(x, packed, T.Q4_K, shape))["mm"] == 1
    x, packed, shape, counts = _grouped_case()
    assert _route(calls, lambda: gguf_grouped_mm(x, packed, T.Q4_K, shape, counts))["mm"] == 1


@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)], ids = str)
def test_sm80_plus_routing_unchanged(spoof, cap):
    calls = spoof(cap)
    hbm = cap in ((8, 0), (9, 0), (10, 0))
    for ggml_type, big in ((T.Q4_K, True), (T.Q8_0, False)):
        limit = (8 if big else 16) if hbm else 128
        for M in sorted({2, 5, limit, limit + 1}):
            x, packed, shape = _dense(M, ggml_type = ggml_type)
            got = _route(calls, lambda: gguf_linear(x, packed, ggml_type, shape))
            assert got == {"mm": int(M <= limit), "gemv": 0, "rows": 0, "deq": int(M > limit)}, (cap, ggml_type, M, got)
    x, packed, shape, counts = _grouped_case()
    for transpose_b in (True, False):
        xx = x if transpose_b else torch.randn(x.shape[0], shape[1], dtype = torch.float16)
        got = _route(calls, lambda: gguf_grouped_mm(xx, packed, T.Q4_K, shape, counts, transpose_b = transpose_b))
        assert got == {"mm": 1, "gemv": 0, "rows": 0, "deq": 0}, (cap, got)


@pytest.mark.parametrize("cap", [(7, 5), (8, 9)], ids = str)
def test_grouped_decode_gemv_routing(spoof, monkeypatch, cap):
    calls = spoof(cap)
    grouped = {"n": 0}

    def gemv(x2, packed, ggml_type, out, *a, **k):
        grouped["n"] += 1
        return out.zero_()

    monkeypatch.setattr(gguf_ops, "_gemv_grouped_launch", gemv)
    monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_GEMV", raising = False)
    pre_sm80 = cap < (8, 0)
    # decode: 3 rows over 6 experts; default on below sm80 only
    x, packed, shape, counts = _grouped_case(counts = (1, 0, 1, 0, 0, 1))
    got = _route(calls, lambda: gguf_grouped_mm(x, packed, T.Q4_K, shape, counts))
    assert grouped["n"] == int(pre_sm80) and got["deq"] == 0 and got["mm"] == int(not pre_sm80), (cap, got)
    # backward and more than one row per two experts keep the old routes
    grouped["n"] = 0
    gy = torch.randn(x.shape[0], shape[1], dtype = torch.float16)
    _route(calls, lambda: gguf_grouped_mm(gy, packed, T.Q4_K, shape, counts, transpose_b = False))
    x4, packed4, shape4, counts4 = _grouped_case(counts = (2, 0, 1, 0, 0, 1))
    _route(calls, lambda: gguf_grouped_mm(x4, packed4, T.Q4_K, shape4, counts4))
    assert grouped["n"] == 0
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "1")
    _route(calls, lambda: gguf_grouped_mm(x, packed, T.Q4_K, shape, counts))
    assert grouped["n"] == 1
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "0")
    got = _route(calls, lambda: gguf_grouped_mm(x, packed, T.Q4_K, shape, counts))
    assert grouped["n"] == 1 and got["deq" if pre_sm80 else "mm"] == 1
    # UNSLOTH_GGUF_PRE_SM80_FUSED=1 restores the tile kernel below sm80
    monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_GEMV")
    monkeypatch.setenv("UNSLOTH_GGUF_PRE_SM80_FUSED", "1")
    got = _route(calls, lambda: gguf_grouped_mm(x, packed, T.Q4_K, shape, counts))
    assert grouped["n"] == 1 and got["mm"] == 1


@pytest.mark.parametrize("gfx", [(12, 0), (11, 5)])
@pytest.mark.parametrize("recorded", [True, False])
def test_radeon_takes_the_few_rows_kernel_in_recorded_steps(monkeypatch, gfx, recorded):
    x, packed, shape, counts = _grouped_case(counts = (1, 0, 1, 0, 0, 1))
    monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_GEMV", raising = False)
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda: True)
    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda *a: True)
    monkeypatch.setattr(gguf_ops, "_fma_dot", lambda device: False)
    monkeypatch.setattr(gguf_ops, "_no_host_sync", lambda device: recorded)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: gfx)
    ok = lambda rows, trans_b = True: gguf_ops._grouped_gemv_ok(x, T.Q4_K, rows, shape[0], trans_b)
    assert ok(3) == (recorded and gfx[0] == 12)
    assert not ok(4) and not ok(3, trans_b = False)
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_GEMV", "0")
    assert not ok(3)
    monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_GEMV")
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda: False)
    assert not ok(3)


def _whole_stack(x, packed, shape, counts, transpose_b):
    E, N, K = shape
    w = dequantize_reference(packed, T.Q4_K, shape, x.dtype)
    out = torch.empty((x.shape[0], N if transpose_b else K), dtype = x.dtype)
    start = 0
    for e, c in enumerate(counts.tolist()):
        if c:
            out[start:start + c] = x[start:start + c] @ (w[e].t() if transpose_b else w[e])
        start += c
    return out


@pytest.mark.parametrize("experts_per_chunk", [1, 2, 4, 64])
@pytest.mark.parametrize("transpose_b", [True, False])
def test_chunked_fallback_is_bitwise_the_whole_stack(monkeypatch, experts_per_chunk, transpose_b):
    E, N, K = 9, 16, 256
    counts = torch.tensor([4, 0, 0, 3, 1, 0, 6, 2, 0], dtype = torch.int32)
    packed = random_packed(T.Q4_K, E * N, K, seed = 3, special = False).reshape(E, N, -1)
    x = torch.randn(int(counts.sum()), K if transpose_b else N, dtype = torch.float32)
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", experts_per_chunk * N * K)
    got = gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts, transpose_b = transpose_b)
    assert torch.equal(got, _whole_stack(x, packed, (E, N, K), counts, transpose_b))


@pytest.mark.parametrize("experts_per_chunk", [1, 4])
def test_chunked_fallback_without_host_counts(monkeypatch, experts_per_chunk):
    # Device-bounds path: chunking is bitwise; vs whole-stack only fp32-close (it multiplies every row by every expert).
    E, N, K = 9, 16, 256
    counts = torch.tensor([4, 0, 0, 3, 1, 0, 6, 2, 0], dtype = torch.int32)
    packed = random_packed(T.Q4_K, E * N, K, seed = 3, special = False).reshape(E, N, -1)
    x = torch.randn(int(counts.sum()), K, dtype = torch.float32)
    monkeypatch.setattr(gguf_ops, "_no_host_sync", lambda device: True)
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", E * N * K)
    one = gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts)
    torch.testing.assert_close(one, _whole_stack(x, packed, (E, N, K), counts, True), rtol = 1e-4, atol = 1e-4)
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", experts_per_chunk * N * K)
    assert torch.equal(gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts), one)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


@cuda
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.Q6_K, T.Q8_0, T.IQ2_XXS, T.MXFP4, T.NVFP4], ids = lambda t: GGML_TYPE_NAMES[t])
@pytest.mark.parametrize("experts_per_chunk", [1, 2, 64])
def test_chunked_fallback_vs_fp64_cuda(monkeypatch, ggml_type, experts_per_chunk):
    """Chunked fallback and fused kernel vs fp64: mean error <= 1.5x, max error <= that of a 16-bit dequantized bmm."""
    from unsloth_zoo.gguf_kernels import GGML_BLOCK
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    E, N = 5, 40
    K = GGML_BLOCK[ggml_type][0] * (2 if GGML_BLOCK[ggml_type][0] == 256 else 4)
    packed = random_packed(ggml_type, E * N, K, seed = 7, special = False).reshape(E, N, -1).cuda()
    w32 = dequantize_reference(packed, ggml_type, (E, N, K))
    counts = torch.tensor([3, 0, 17, 1, 9], dtype = torch.int32, device = "cuda")
    M = int(counts.sum())
    g = torch.Generator(device = "cuda").manual_seed(1)
    x = torch.randn(M, K, device = "cuda", dtype = dtype, generator = g)
    gy = torch.randn(M, N, device = "cuda", dtype = dtype, generator = g)
    rows = torch.repeat_interleave(torch.arange(E, device = "cuda"), counts.long())
    ref = torch.bmm(x.double().unsqueeze(1), w32.double()[rows].transpose(1, 2)).squeeze(1)
    stock = torch.bmm(x.unsqueeze(1), w32.to(dtype)[rows].transpose(1, 2)).squeeze(1)
    ref_dx = torch.bmm(gy.double().unsqueeze(1), w32.double()[rows]).squeeze(1)
    stock_dx = torch.bmm(gy.unsqueeze(1), w32.to(dtype)[rows]).squeeze(1)
    fused = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts)
    fused_dx = gguf_grouped_mm(gy, packed, ggml_type, (E, N, K), counts, transpose_b = False)
    monkeypatch.setenv("UNSLOTH_GGUF_FUSED", "0")
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", E * N * K)
    whole = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts)
    whole_dx = gguf_grouped_mm(gy, packed, ggml_type, (E, N, K), counts, transpose_b = False)
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", experts_per_chunk * N * K)
    y = gguf_grouped_mm(x, packed, ggml_type, (E, N, K), counts)
    dx = gguf_grouped_mm(gy, packed, ggml_type, (E, N, K), counts, transpose_b = False)
    assert torch.equal(y, whole) and torch.equal(dx, whole_dx)
    for got, want, base in ((y, ref, stock), (dx, ref_dx, stock_dx), (fused, ref, stock), (fused_dx, ref_dx, stock_dx)):
        err = (got.double() - want).abs()
        bound = (base.double() - want).abs()
        assert err.mean() <= 1.5 * bound.mean() + 1e-12
        assert err.max() <= bound.max() + torch.finfo(dtype).eps * want.abs().max().item()
    # negative control: a 2^-7 relative error fails the same bound
    bad = (y.double() * (1 + 2 ** -7) - ref).abs()
    assert not (bad.mean() <= 1.5 * (stock.double() - ref).abs().mean() + 1e-12)
