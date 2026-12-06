# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""The row-major NVFP4 expert decode (flat kernel) is bitwise equal to the 2-D tile kernel and the torch reference."""
import pytest
import torch

from unsloth_zoo import packed_experts as pe

from _torch_version_tag import drop_rocm_tag

cuda = pytest.mark.skipif(not torch.cuda.is_available() or not pe._HAS_TRITON, reason = "needs CUDA + Triton")


def _stack(E, N, K, parts, multiply, seed = 0):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    codes = torch.randint(0, 256, (E, N, K // 2), device = "cuda", dtype = torch.uint8, generator = g)
    # every finite e4m3 byte (subnormals and negative scales included); 0x7F / 0xFF are NaN
    scales = torch.randint(0, 256, (E, N, K // 16), device = "cuda", dtype = torch.uint8, generator = g)
    scales = torch.where((scales & 127) == 127, scales - 1, scales)
    glob = torch.rand((E, parts), device = "cuda", generator = g) * 3 + 0.25
    return codes, scales.view(torch.float8_e4m3fn), glob, multiply


def _same(out, want):
    """Bitwise, except fp16 zeros on gfx1151 (ROCm), whose fused kernels store -0.0 as +0.0."""
    if out.dtype == torch.float16:
        nz = want != 0
        return torch.equal(out == 0, ~nz) and torch.equal(out[nz].view(torch.int16), want[nz].view(torch.int16))
    width = torch.int32 if out.dtype == torch.float32 else torch.int16
    return torch.equal(out.view(width), want.view(width))


class _Spy:
    def __init__(self, kernel):
        self.kernel, self.launches = kernel, 0

    def __getitem__(self, grid):
        self.launches += 1
        return self.kernel[grid]


@pytest.fixture
def flat(monkeypatch):
    monkeypatch.setenv("UNSLOTH_NVFP4_FLAT_DEQUANT", "1")
    spy = _Spy(pe._nvfp4_experts_flat_kernel)
    monkeypatch.setattr(pe, "_nvfp4_experts_flat_kernel", spy)
    return spy


def _tile(monkeypatch, *args, **kwargs):
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_NVFP4_FLAT_DEQUANT", "0")
        return pe.nvfp4_experts_dequantize(*args, **kwargs)


@cuda
@pytest.mark.parametrize("shape,parts", [((4, 64, 128), 1), ((3, 96, 48), 2), ((5, 33, 80), 1), ((2, 128, 2304), 4)])
@pytest.mark.parametrize("multiply", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_flat_matches_tile_and_torch(monkeypatch, flat, shape, parts, multiply, dtype):
    E, N, K = shape
    codes, scales, glob, multiply = _stack(E, N, K, parts, multiply)
    before = dict(pe.PACKED_EXPERT_STATS)
    out = pe.nvfp4_experts_dequantize(codes, scales, glob, dtype, False, multiply)
    assert flat.launches == 1
    tile = _tile(monkeypatch, codes, scales, glob, dtype, False, multiply)
    assert flat.launches == 1
    ref = pe.nvfp4_experts_dequantize_torch(codes, scales, glob, dtype, False, multiply)
    view = torch.int16 if dtype != torch.float32 else torch.int32
    assert torch.equal(out.view(view), tile.view(view))
    assert _same(out, ref)
    assert pe.PACKED_EXPERT_STATS == before


@cuda
@pytest.mark.parametrize("shape", [(6, 64, 256), (6, 33, 80), (6, 64, 16), (6, 1, 32)])  # K = 16 / N = 1: Triton constexpr ints
def test_flat_token_counts_and_slices(monkeypatch, flat, shape):
    codes, scales, glob, _ = _stack(*shape, 1, False, seed = 1)
    counts = torch.tensor([3, 0, 1, 0, 0, 7], device = "cuda", dtype = torch.int32)
    out = torch.full(shape, 7.0, device = "cuda", dtype = torch.bfloat16)
    got = pe.nvfp4_experts_dequantize(codes, scales, glob, torch.bfloat16, False, False, counts, out = out.clone())
    assert flat.launches == 1
    tile = _tile(monkeypatch, codes, scales, glob, torch.bfloat16, False, False, counts, out = out.clone())
    assert torch.equal(got.view(torch.int16), tile.view(torch.int16))
    for e in (1, 3, 4):
        assert torch.equal(got[e], out[e])
    # expert slices (what dequantize_experts passes) start at 8-byte aligned offsets
    for a, b in [(1, 4), (5, 6)]:
        s = pe.nvfp4_experts_dequantize(codes[a:b], scales[a:b], glob[a:b], torch.bfloat16)
        assert pe._flat_decode_ok(codes[a:b])
        full = pe.nvfp4_experts_dequantize_torch(codes[a:b], scales[a:b], glob[a:b], torch.bfloat16)
        assert torch.equal(s.view(torch.int16), full.view(torch.int16))
    assert flat.launches == 3


@cuda
def test_flat_declines_unaligned_and_transpose(monkeypatch, flat):
    codes, scales, glob, _ = _stack(2, 16, 32, 1, False)
    raw = torch.empty(codes.numel() + 1, device = "cuda", dtype = torch.uint8)[1:].view(codes.shape)
    raw.copy_(codes)
    assert not pe._flat_decode_ok(raw)
    a = pe.nvfp4_experts_dequantize(raw, scales, glob, torch.bfloat16)
    b = pe.nvfp4_experts_dequantize_torch(codes, scales, glob, torch.bfloat16)
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    t = pe.nvfp4_experts_dequantize(codes, scales, glob, torch.bfloat16, transpose = True)
    assert torch.equal(t.view(torch.int16), b.transpose(-2, -1).contiguous().view(torch.int16))
    assert flat.launches == 0
    monkeypatch.setenv("UNSLOTH_NVFP4_FLAT_DEQUANT", "0")
    assert not pe._flat_decode_ok(codes)


@cuda
def test_flat_decode_traces_without_graph_break(monkeypatch):
    monkeypatch.setenv("UNSLOTH_NVFP4_FLAT_DEQUANT", "1")
    torch._dynamo.reset()
    codes, scales, glob, _ = _stack(4, 64, 64, 1, False)
    explain = torch._dynamo.explain(pe.nvfp4_experts_dequantize)(codes, scales, glob, torch.bfloat16)
    assert (explain.graph_count, explain.graph_break_count) == (1, 0), explain.break_reasons


class _Codes:
    """Packed codes on a CUDA device, for the gate alone (no GPU needed)."""
    device, shape = torch.device("cuda", 0), (2, 4, 8)

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return 0


@pytest.mark.parametrize("hip,version,cap,env,want", [
    (None, None, (12, 0), "", True),
    (None, None, (10, 0), "", False),  # B200: the tile kernel is faster
    (None, None, (9, 0), "", False),
    ("7.0", None, (12, 0), "", False),
    (None, "2.11.0+rocm7.14.0", (12, 0), "", False),  # ROCm SDK wheel without torch.version.hip (gfx1200 is 12.0)
    (None, None, (10, 0), "1", True),
    (None, None, (12, 0), "0", False),
])
def test_flat_decode_arch_gate(monkeypatch, hip, version, cap, env, want):
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    drop_rocm_tag(monkeypatch, torch)
    if version is not None:
        monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: cap)
    monkeypatch.setattr(pe, "_FLAT_ARCH_OK", {}, raising = False)
    monkeypatch.setenv("UNSLOTH_NVFP4_FLAT_DEQUANT", env)
    assert pe._flat_decode_ok(_Codes()) is want


def test_flat_decode_gate_declines_non_cuda_tensors(monkeypatch):
    def no_cuda(device = None):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "get_device_capability", no_cuda)
    monkeypatch.setattr(pe, "_FLAT_ARCH_OK", {}, raising = False)
    monkeypatch.delenv("UNSLOTH_NVFP4_FLAT_DEQUANT", raising = False)
    assert pe._flat_decode_ok(torch.zeros((2, 4, 8), dtype = torch.uint8)) is False
