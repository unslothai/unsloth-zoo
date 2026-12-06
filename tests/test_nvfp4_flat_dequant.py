# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""The row-major NVFP4 expert decode (flat kernel) is bitwise equal to the 2-D tile kernel and the torch reference."""
import pytest
import torch

from unsloth_zoo import packed_experts as pe

cuda = pytest.mark.skipif(not torch.cuda.is_available() or not pe._HAS_TRITON, reason = "needs CUDA + Triton")


def _stack(E, N, K, parts, multiply, seed = 0):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    codes = torch.randint(0, 256, (E, N, K // 2), device = "cuda", dtype = torch.uint8, generator = g)
    # every finite e4m3 byte (subnormals and negative scales included); 0x7F / 0xFF are NaN
    scales = torch.randint(0, 256, (E, N, K // 16), device = "cuda", dtype = torch.uint8, generator = g)
    scales = torch.where((scales & 127) == 127, scales - 1, scales)
    glob = torch.rand((E, parts), device = "cuda", generator = g) * 3 + 0.25
    return codes, scales.view(torch.float8_e4m3fn), glob, multiply


def _tile(monkeypatch, *args, **kwargs):
    monkeypatch.setenv("UNSLOTH_NVFP4_FLAT_DEQUANT", "0")
    try:
        return pe.nvfp4_experts_dequantize(*args, **kwargs)
    finally:
        monkeypatch.delenv("UNSLOTH_NVFP4_FLAT_DEQUANT")


@cuda
@pytest.mark.parametrize("shape,parts", [((4, 64, 128), 1), ((3, 96, 48), 2), ((5, 33, 80), 1), ((2, 128, 2304), 4)])
@pytest.mark.parametrize("multiply", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_flat_matches_tile_and_torch(monkeypatch, shape, parts, multiply, dtype):
    E, N, K = shape
    codes, scales, glob, multiply = _stack(E, N, K, parts, multiply)
    before = dict(pe.PACKED_EXPERT_STATS)
    flat = pe.nvfp4_experts_dequantize(codes, scales, glob, dtype, False, multiply)
    tile = _tile(monkeypatch, codes, scales, glob, dtype, False, multiply)
    ref = pe.nvfp4_experts_dequantize_torch(codes, scales, glob, dtype, False, multiply)
    assert pe._flat_decode_ok(codes)
    view = torch.int16 if dtype != torch.float32 else torch.int32
    assert torch.equal(flat.view(view), tile.view(view))
    assert torch.equal(flat.view(view), ref.view(view))
    assert pe.PACKED_EXPERT_STATS == before


@cuda
def test_flat_token_counts_and_slices(monkeypatch):
    codes, scales, glob, _ = _stack(6, 64, 256, 1, False, seed = 1)
    counts = torch.tensor([3, 0, 1, 0, 0, 7], device = "cuda", dtype = torch.int32)
    out = torch.full((6, 64, 256), 7.0, device = "cuda", dtype = torch.bfloat16)
    flat = pe.nvfp4_experts_dequantize(codes, scales, glob, torch.bfloat16, False, False, counts, out = out.clone())
    tile = _tile(monkeypatch, codes, scales, glob, torch.bfloat16, False, False, counts, out = out.clone())
    assert torch.equal(flat.view(torch.int16), tile.view(torch.int16))
    assert torch.equal(flat[1], out[1])  # unrouted expert left untouched
    # expert slices (what dequantize_experts passes) start at 8-byte aligned offsets
    for a, b in [(1, 4), (5, 6)]:
        s = pe.nvfp4_experts_dequantize(codes[a:b], scales[a:b], glob[a:b], torch.bfloat16)
        assert pe._flat_decode_ok(codes[a:b])
        full = pe.nvfp4_experts_dequantize_torch(codes[a:b], scales[a:b], glob[a:b], torch.bfloat16)
        assert torch.equal(s.view(torch.int16), full.view(torch.int16))


@cuda
def test_flat_declines_unaligned_and_transpose(monkeypatch):
    codes, scales, glob, _ = _stack(2, 16, 32, 1, False)
    raw = torch.empty(codes.numel() + 1, device = "cuda", dtype = torch.uint8)[1:].view(codes.shape)
    raw.copy_(codes)
    assert not pe._flat_decode_ok(raw)
    a = pe.nvfp4_experts_dequantize(raw, scales, glob, torch.bfloat16)
    b = pe.nvfp4_experts_dequantize_torch(codes, scales, glob, torch.bfloat16)
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    t = pe.nvfp4_experts_dequantize(codes, scales, glob, torch.bfloat16, transpose = True)
    assert torch.equal(t.view(torch.int16), b.transpose(-2, -1).contiguous().view(torch.int16))
    monkeypatch.setenv("UNSLOTH_NVFP4_FLAT_DEQUANT", "0")
    assert not pe._flat_decode_ok(codes)
