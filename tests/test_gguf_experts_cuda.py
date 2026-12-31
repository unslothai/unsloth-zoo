# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ctypes
import shutil
import re
import subprocess
import types

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_BLOCK, GGMLType as T, dequantize_reference
from unsloth_zoo.gguf_kernels import cuda_experts as ce, ops
from unsloth_zoo.gguf_kernels.testing import random_packed

KINDS = list(ce._KINDS)
_HOST = r"""
#include <cstring>
#include <cmath>
#define DEV static inline
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
static u32 PRMT(u32 a, u32 b, u32 s) {
  const u64 v = ((u64)b << 32) | a; u32 r = 0;
  for (int i = 0; i < 4; i++) r |= (u32)((v >> (8 * ((s >> (4 * i)) & 7))) & 255) << (8 * i);
  return r;
}
#define POPC(v) __builtin_popcount(v)
#define FUNNEL(lo, hi, by) ((u32)((((u64)(hi) << 32) | (lo)) >> ((by) & 31)))
static u32 bits(float f) { u32 b; memcpy(&b, &f, 4); return b; }
static float HALF(u32 h) {
  const u32 e = (h >> 10) & 31, m = h & 1023; float f = e ? (1024 + m) * (1.0f / 1024) : m * (1.0f / 1024);
  for (int i = 15; i < (int)(e ? e : 1); i++) f *= 2; for (int i = (int)(e ? e : 1); i < 15; i++) f *= 0.5f;
  return h & 0x8000 ? -f : f;
}
static u32 F2H(float f) { const u32 b = bits(f); return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16; }
static float __uint_as_float(u32 v) { float f; memcpy(&f, &v, 4); return f; }
static float WIDE(u32 v) { return __uint_as_float(v << 16); }
static float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
static float __fdiv_rn(float a, float b) { return a / b; }
"""
_RUN = r"""
extern "C" void run(const u8* p, u16* out, int rows, int K, int stride, const u64* grid, const u8* side, int side_stride, const float* global, int part_rows) {
  for (int r = 0; r < rows; r++) {
    held h;
    for (int c = 0; c < K; c += 32) {
      raw f;
      next<!TRANS_B>(f, h, p + (long long)r * stride, c, side + (long long)r * side_stride, global + r / part_rows);
      unpack((u32*)(out + (long long)r * K + c), f, grid, (const u32*)grid);
    }
  }
}
"""


@pytest.mark.parametrize("trans", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_weights_have_the_bits_of_the_reference_decoder(tmp_path, kind, trans):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("needs a C++ compiler")
    source = ce._source(kind, trans, True)
    defines = source[: source.index(ce._COMMON)]
    code = ce._LEVELS if ce._KINDS[kind].family == ce.LEVELS else ce._WIDE
    code = re.sub(r"DEV u32 PACK2\(.*asm.*", "DEV u32 PACK2(float a, float b) { return F2H(a) | (F2H(b) << 16); }", code)
    (tmp_path / "a.cpp").write_text(defines + _HOST + code + _RUN)
    library = str(tmp_path / "a.so")
    subprocess.run([compiler, "-O1", "-w", "-fno-strict-aliasing", "-ffp-contract=off", "-shared", "-fPIC", str(tmp_path / "a.cpp"), "-o", library], check = True)
    rows, K = 66, 768   # three blocks of 256 values per row, so rows start 2 past a multiple of 4
    p, scales, want = ce._sample(kind, 1, rows, K, torch.bfloat16)
    side, factor, _ = scales or (None, None, None)
    side = torch.zeros(1, rows, 1, dtype = torch.uint8) if side is None else side
    factor = torch.ones(1, 1) if factor is None else factor
    got = torch.empty(rows, K, dtype = torch.int16)
    grid = ce._table(kind, torch.device("cpu"), True)
    stride = K // ce._KINDS[kind].values * ce._KINDS[kind].bytes
    a, b, c, d, e = [ctypes.c_void_p(t.data_ptr()) for t in (p, got, grid, side, factor)]
    ctypes.CDLL(library).run(a, b, rows, K, stride, c, d, side.shape[-1], e, rows // factor.shape[1])
    assert torch.equal(got.view(torch.bfloat16).float(), want[0].float())


def test_a_stored_nan_stays_one(tmp_path):
    """The hardware's NaN is 0x7fffffff: rounding it with integers alone gives -0, which hides a diverged run."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("needs a C++ compiler")
    rounding = ce._COMMON.split("#if BF16")[1].split("#else")[0]
    assert "= STORE(p) | (STORE(q) << 16);" in ce._GEMM
    (tmp_path / "a.cpp").write_text(
        "#include <cstring>\n#define DEV static inline\ntypedef unsigned int u32;\n"
        "DEV u32 __float_as_uint(float f) { u32 b; memcpy(&b, &f, 4); return b; }\n"
        "DEV float __uint_as_float(u32 b) { float f; memcpy(&f, &b, 4); return f; }\n"
        "DEV u32 SMIN(u32 a, u32 b) { return (int)a < (int)b ? a : b; }\n" + rounding +
        '\nextern "C" void run(const float* x, unsigned short* y, int n) { for (int i = 0; i < n; i++) y[i] = STORE(x[i]); }\n'
    )
    library = str(tmp_path / "a.so")
    subprocess.run([compiler, "-O1", "-w", "-shared", "-fPIC", str(tmp_path / "a.cpp"), "-o", library], check = True)
    low = torch.tensor([0, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF])
    x = (torch.arange(-(1 << 15), 1 << 15)[:, None] * 65536 + low).flatten().to(torch.int32).view(torch.float32)
    x = torch.cat((x[~x.isnan()], torch.tensor([0x7FFFFFFF, 0x7FC00000, -0x400000], dtype = torch.int32).view(torch.float32)))
    got = torch.empty(x.numel(), dtype = torch.int16)
    ctypes.CDLL(library).run(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(got.data_ptr()), x.numel())
    got, nan = got.view(torch.bfloat16), x.isnan()
    assert torch.equal(got.isnan(), nan) and nan.sum() == 3
    assert torch.equal(got[~nan].view(torch.int16), x[~nan].bfloat16().view(torch.int16))


def _taken(monkeypatch, arch, name = "NVIDIA GeForce RTX", mode = None, kind = T.IQ1_S, N = 640, K = 2560, dtype = torch.bfloat16, trans = True, rows = 100):
    monkeypatch.setattr(ce, "_OK", {})
    monkeypatch.setattr(ce, "_FAILED", set())
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "_compile_kernel", lambda *a, **k: None, raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: arch)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index = None: name)
    monkeypatch.delenv("UNSLOTH_GGUF_EXPERTS_CUDA", raising = False)
    if mode is not None:
        monkeypatch.setenv("UNSLOTH_GGUF_EXPERTS_CUDA", mode)

    class Rows:
        is_contiguous = staticmethod(lambda: True)
        device = torch.device("cuda:0")
        shape = (rows, K)
        data_ptr = staticmethod(lambda: 4096)

    Rows.dtype = dtype
    return ce.cuda_experts_take(Rows, Rows, kind, (8, N, K), trans)


def test_which_products_go_to_the_kernel(monkeypatch):
    for arch in ((8, 6), (12, 0)):
        assert _taken(monkeypatch, arch)
        assert not _taken(monkeypatch, arch, mode = "0")
    assert not _taken(monkeypatch, (8, 6), kind = T.TQ1_0)
    assert not _taken(monkeypatch, (8, 6), dtype = torch.float32)
    assert not _taken(monkeypatch, (8, 6), N = 648)
    assert _taken(monkeypatch, (8, 6), kind = T.Q2_0, N = 2560, K = 640) and not _taken(monkeypatch, (8, 6), kind = T.Q2_0, K = 672)
    # Few rows per expert: the Triton kernel of these types stays.
    assert not _taken(monkeypatch, (8, 6), kind = T.Q4_K) and _taken(monkeypatch, (8, 6), kind = T.Q4_K, mode = "force") and _taken(monkeypatch, (8, 6), kind = T.Q3_K)
    assert _taken(monkeypatch, (8, 6), kind = T.Q2_K, rows = 8 * 32) and not _taken(monkeypatch, (8, 6), kind = T.Q2_K, rows = 8 * 32 - 1)
    assert _taken(monkeypatch, (8, 6), kind = T.Q2_K, rows = 8 * 128) and not _taken(monkeypatch, (8, 6), kind = T.Q2_K, rows = 8 * 128 + 1)
    # Codes and scales in tensors of their own: x @ W only.
    assert not _taken(monkeypatch, (8, 6), kind = ce.MXFP4_SPLIT) and _taken(monkeypatch, (8, 6), kind = ce.MXFP4_SPLIT, trans = False)
    assert not _taken(monkeypatch, (8, 6), kind = ce.NVFP4_SPLIT) and _taken(monkeypatch, (8, 6), kind = ce.NVFP4_SPLIT, trans = False)
    assert _taken(monkeypatch, (8, 6), kind = ce.MXFP4_SPLIT, trans = False, rows = 8 * 512)
    # Many rows per expert: decoding each expert once can be faster.
    assert _taken(monkeypatch, (8, 6), rows = 8 * 256) and not _taken(monkeypatch, (8, 6), rows = 8 * 256 + 1)
    assert _taken(monkeypatch, (8, 6), rows = 8 * 256 + 1, mode = "force")
    # Not timed there: only on request. Turing has a kernel of its own.
    for arch, name in (((8, 0), "NVIDIA A100"), ((9, 0), "NVIDIA H100"), ((12, 0), "NVIDIA RTX PRO 6000"), ((8, 9), "NVIDIA GeForce RTX 4090"),
                       ((8, 6), "NVIDIA RTX A6000"), ((8, 6), "NVIDIA A10G"), ((8, 6), "NVIDIA GeForce RTX 3060 Laptop GPU"), ((12, 0), "NVIDIA GeForce RTX 5080 Laptop GPU")):
        assert not _taken(monkeypatch, arch, name)
        assert _taken(monkeypatch, arch, name, mode = "force")
    assert not _taken(monkeypatch, (7, 5), "Tesla T4", mode = "force")
    monkeypatch.setattr(ce, "_OK", {})
    monkeypatch.delattr(torch.cuda, "_compile_kernel", raising = False)
    assert not ce._card_ok(0)[0]


def test_grouped_product_uses_it_and_falls_back(monkeypatch):
    kind, shape = T.IQ2_S, (4, 32, 256)
    p = random_packed(kind, 4 * 32, 256, seed = 1, special = False)
    x = torch.randn(9, 256, generator = torch.Generator().manual_seed(0)).bfloat16()
    counts = torch.tensor([3, 0, 5, 1], dtype = torch.int32)
    plain = ops._grouped_impl(x, p, kind, shape, counts, True)
    monkeypatch.setattr(ce, "cuda_experts_take", lambda *a: True)
    seen = []
    def product(x_, p_, kind_, shape_, counts_, trans, addend, out, scales):
        seen.append((kind_, shape_, trans, addend is not None))
        out.fill_(7)
        return True
    monkeypatch.setattr(ce, "cuda_experts_mm", product)
    assert (ops._grouped_impl(x, p, kind, shape, counts, True) == 7).all()
    assert (ops._grouped_impl(x, p, kind, shape, counts, True, torch.zeros_like(plain)) == 7).all()
    assert seen == [(kind, shape, True, False), (kind, shape, True, True)]
    def broken(*a):
        raise RuntimeError("no compiler")
    monkeypatch.setattr(ce, "cuda_experts_mm", broken)
    monkeypatch.setattr(ce, "_FAILED", set())
    monkeypatch.setattr(ops, "_WARNED", set())
    with pytest.warns(UserWarning, match = "using the torch path"):
        assert torch.equal(ops._grouped_impl(x, p, kind, shape, counts, True), plain)
    assert ce._FAILED == {(x.device.index, kind, True)}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kind", [k for k in KINDS if k < ce.MXFP4_SPLIT])
def test_product_and_gradient_on_a_card(monkeypatch, kind, dtype):
    if not torch.cuda.is_available() or not ce._card_ok(0)[0] or torch.cuda.get_device_capability(0)[0] < 8:
        pytest.skip("needs an RTX 30 card or newer")
    monkeypatch.setenv("UNSLOTH_GGUF_EXPERTS_CUDA", "force")
    K = 640 if kind == T.Q2_0 else 512   # the width of its released experts, no multiple of 256
    shape, counts = (64, 288, K), [0, 3, 64, 129, 65] + [9] * 59
    before = ce.CUDA_EXPERTS_STATS["calls"]
    p = random_packed(kind, 64 * 288, K, seed = 5, special = False).cuda(0)
    x = (torch.randn(sum(counts), K, device = p.device) * 0.01).to(dtype).requires_grad_()
    y = ops.gguf_grouped_mm(x, p, kind, shape, torch.tensor(counts, device = p.device))
    dy = torch.randn_like(y).mul_(0.01)
    dx, = torch.autograd.grad(y, x, dy)
    assert ce.CUDA_EXPERTS_STATS["calls"] == before + 2 and not ce._FAILED
    w = dequantize_reference(p.cpu(), kind, shape, dtype).double()
    limit = 0.002 if dtype == torch.float16 else 0.004   # one rounding of the largest value
    for result, arg, weights in ((y, x, w.mT), (dx, dy, w)):
        ref = torch.cat([rows @ we for rows, we in zip(arg.detach().cpu().double().split(counts), weights)])
        assert (result.detach().cpu().double() - ref).abs().max() <= limit * ref.abs().max()
    lora = torch.randn_like(y).mul_(float(y.detach().abs().max()) * 1e-3)
    with torch.no_grad(), ops.grouped_addend(lora) as box:
        joined = ops.gguf_grouped_mm(x, p, kind, shape, torch.tensor(counts, device = p.device))
    assert box.used
    ref = torch.cat([rows @ we for rows, we in zip(x.detach().cpu().double().split(counts), w.mT)]) + lora.cpu().double()
    assert (joined.cpu().double() - ref).abs().max() <= limit * ref.abs().max()
    with torch.no_grad():
        lora[7, 3], bad = float("nan"), x.detach().clone()
        bad[80] = float("nan")
        with ops.grouped_addend(lora):
            broken = ops.gguf_grouped_mm(bad, p, kind, shape, torch.tensor(counts, device = p.device)).isnan()
    assert broken[80].all() and broken[7, 3] and broken.sum() == broken.shape[1] + 1


def test_split_scales_reach_the_kernel(monkeypatch):
    """MXFP4 and NVFP4 experts of safetensors files: the kernel gets their scales, and it leaves decode rows alone."""
    from unsloth_zoo import mxfp4_gemm as mg

    seen = []
    def product(x, packed, kind, shape, counts, trans, addend, out, scales):
        seen.append((kind, shape, trans, out.dtype, tuple(scales[0].shape), None if scales[1] is None else tuple(scales[1].shape), scales[2]))
        return True

    monkeypatch.setattr(ce, "cuda_experts_mm", product)
    monkeypatch.setattr(ce, "cuda_experts_take", lambda *a: True)
    monkeypatch.setattr(ce._runtime, "_capturing", lambda device: False)
    monkeypatch.setattr(mg, "is_rocm_torch", lambda torch: False)
    class Cuda(torch.Tensor):
        device = torch.device("cuda", 0)
    def on_card(t):
        t = t.as_subclass(Cuda)
        return t
    x = on_card(torch.zeros(20, 64, dtype = torch.bfloat16))
    codes, scales = on_card(torch.zeros(4, 32, 2, 16, dtype = torch.uint8)), torch.zeros(4, 32, 2, dtype = torch.uint8)
    counts = types.SimpleNamespace(to = lambda **k: None)
    assert mg._cuda_experts(x, codes, scales, None, False, counts, True, None, torch.zeros(20, 32, dtype = x.dtype))
    assert not mg._cuda_experts(x, codes, scales, None, False, counts, True, None, torch.zeros(20, 32))   # a float32 sum
    nv = on_card(torch.zeros(4, 32, 32, dtype = torch.uint8))
    assert mg._cuda_experts(x, nv, torch.zeros(4, 32, 4, dtype = torch.uint8), torch.ones(4, 2), True, counts, True, None, torch.zeros(20, 32, dtype = x.dtype))
    assert seen == [
        (ce.MXFP4_SPLIT, (4, 32, 64), True, torch.bfloat16, (4, 32, 2), None, False),
        (ce.NVFP4_SPLIT, (4, 32, 64), True, torch.bfloat16, (4, 32, 4), (4, 2), True),
    ]
    assert mg._cuda_experts_shape(x[:2], codes, True) is None   # a decode step


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kind", [ce.MXFP4_SPLIT, ce.NVFP4_SPLIT])
def test_split_scales_on_a_card(monkeypatch, kind, dtype):
    if not torch.cuda.is_available() or not ce._card_ok(0)[0] or torch.cuda.get_device_capability(0)[0] < 8:
        pytest.skip("needs an RTX 30 card or newer")
    from unsloth_zoo import mxfp4_gemm as mg

    monkeypatch.setenv("UNSLOTH_GGUF_EXPERTS_CUDA", "force")
    E, N, K, counts = 64, 288, 512, [0, 3, 64, 129, 65] + [9] * 59
    p, scales, w = ce._sample(kind, E, N, K, dtype)
    p, side, factor = p.cuda(0), scales[0].cuda(0), None if scales[1] is None else scales[1].cuda(0)
    n = torch.tensor(counts, device = p.device)
    limit = 0.002 if dtype == torch.float16 else 0.004
    for trans, inner in ((True, K), (False, N)):
        x = (torch.randn(sum(counts), inner, device = p.device) * 0.01).to(dtype)
        ref = torch.cat([rows @ we for rows, we in zip(x.cpu().double().split(counts), (w.mT if trans else w).double())])
        before = ce.CUDA_EXPERTS_STATS["calls"]
        got = mg.mxfp4_grouped_mm(x, p.view(E, N, -1, 16), side, n, trans) if kind == ce.MXFP4_SPLIT else mg.packed_grouped_mm(x, p, side, factor, n, "nvfp4", trans)
        assert (got.cpu().double() - ref).abs().max() <= limit * ref.abs().max()
        assert ce.CUDA_EXPERTS_STATS["calls"] == before + 1 and not ce._FAILED


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_every_layer_of_a_chain_uses_the_kernel(monkeypatch, dtype):
    """Outputs of one layer feed the next, forward and backward, with the limits as they are set."""
    if not torch.cuda.is_available() or not ce._card_ok(0)[0] or not ce._card_ok(0)[1]:
        pytest.skip("needs an RTX 30 card")
    monkeypatch.delenv("UNSLOTH_GGUF_EXPERTS_CUDA", raising = False)
    kind, E, N, K, layers, rows = T.IQ2_XXS, 64, 512, 1024, 4, 64 * 40
    counts = torch.full((E,), rows // E, device = "cuda:0")
    up = [random_packed(kind, E * N, K, seed = i, special = False).cuda(0) for i in range(layers)]
    down = [random_packed(kind, E * K, N, seed = 9 + i, special = False).cuda(0) for i in range(layers)]
    x = h = (torch.randn(rows, K, device = "cuda:0") * 0.01).to(dtype).requires_grad_()
    before = ce.CUDA_EXPERTS_STATS["calls"]
    for i in range(layers):
        order = torch.randperm(rows, device = h.device)
        y = ops.gguf_grouped_mm(h[order], up[i], kind, (E, N, K), counts)
        y = ops.gguf_grouped_mm(y / y.detach().abs().amax(), down[i], kind, (E, K, N), counts)
        h = h + torch.zeros_like(h).index_copy(0, order, y / y.detach().abs().amax())
    assert ce.CUDA_EXPERTS_STATS["calls"] == before + 2 * layers
    h.float().square().mean().backward()
    assert ce.CUDA_EXPERTS_STATS["calls"] == before + 4 * layers and x.grad.isfinite().all()


def _half(kind, E, N, K, other, second, seed = 5):
    """(one half of a stack whose gate and up rows have two types, as a view; the same bytes without gaps)"""
    row = lambda t: K // GGML_BLOCK[t][0] * GGML_BLOCK[t][1]
    p = random_packed(kind, E * N, K, seed = seed, special = False).view(E, N, row(kind)); wide = max(row(kind), row(other))
    stack = torch.zeros(E, 2 * N, wide, dtype = torch.uint8)
    view = stack[:, N * second : N * (second + 1), : row(kind)]
    view.copy_(p)
    return stack, view, p


def test_half_a_stack_reaches_the_kernel_as_a_view(monkeypatch):
    """Gate and up of two types: no copy in front of a kernel that reads strides."""
    kind, shape = T.IQ1_S, (4, 32, 2048)
    _, view, p = _half(kind, *shape, T.IQ2_XS, 1)
    seen = []
    monkeypatch.setattr(ops, "_few_rows", lambda *a: None)
    monkeypatch.setattr(ce, "cuda_experts_take", lambda x, packed, *a: seen.append(packed) or False)
    x, counts = torch.randn(9, 2048).bfloat16(), torch.tensor([3, 0, 5, 1], dtype = torch.int32)
    got = [ops.gguf_grouped_mm(x, q, kind, shape, counts) for q in (view, p)]
    assert torch.equal(*got) and seen[0].data_ptr() == view.data_ptr() and seen[0].stride() == view.stride()


@pytest.mark.parametrize("second", [0, 1])
@pytest.mark.parametrize("kind, other", [(T.IQ1_S, T.IQ2_XS), (T.IQ1_M, T.IQ2_XS), (T.IQ2_XXS, T.IQ2_S)])
def test_half_a_stack_on_a_card(monkeypatch, kind, other, second):
    if not torch.cuda.is_available() or not ce._card_ok(0)[0] or torch.cuda.get_device_capability(0)[0] < 8:
        pytest.skip("needs an RTX 30 card or newer")
    monkeypatch.setenv("UNSLOTH_GGUF_EXPERTS_CUDA", "force")
    shape, counts = (6, 160, 512), torch.tensor([0, 3, 64, 129, 65, 200]).cuda(0)
    stack, _, p = _half(kind, *shape, other, second)
    row = p.shape[2]
    view, p = stack.cuda(0)[:, 160 * second : 160 * (second + 1), :row], p.cuda(0)
    for trans, inner in ((True, 512), (False, 160)):
        x = torch.randn(461, inner, device = p.device).bfloat16()
        want = ops.gguf_grouped_mm(x, p, kind, shape, counts, trans)
        before = ce.CUDA_EXPERTS_STATS["calls"]
        got = ops.gguf_grouped_mm(x, view, kind, shape, counts, trans)
        assert ce.CUDA_EXPERTS_STATS["calls"] == before + 1 and torch.equal(got, want)


def test_the_launch_hands_over_every_argument(monkeypatch):
    """The slots are filled again for each launch, and a PyTorch without a function pointer launches by itself."""
    seen = []

    def launch(*args):
        pointers = args[9]
        seen.append((*args[1:9], *(ctypes.cast(pointers[i], ctypes.POINTER(kind))[0] for i, kind in enumerate((ctypes.c_uint64, ctypes.c_int)))))
        return 0

    library = types.SimpleNamespace(cuLaunchKernel = launch)
    monkeypatch.setattr(torch.cuda._utils, "_get_gpu_runtime_library", lambda: library, raising = False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: types.SimpleNamespace(cuda_stream = 5))
    a, b = torch.zeros(4), torch.zeros(4)
    ready = ce._Ready(types.SimpleNamespace(func = 1), 128, [a, 7])
    ready(3, [a, 7])
    ready(4, [b, -2])
    assert seen == [(3, 1, 1, 128, 1, 1, 0, 5, a.data_ptr(), 7), (4, 1, 1, 128, 1, 1, 0, 5, b.data_ptr(), -2)]
    calls = []
    ce._Ready(lambda **k: calls.append(k), 128, [a, 7])(3, [a, 7])
    assert calls == [{"grid": (3, 1, 1), "block": (128, 1, 1), "args": [a, 7]}] and len(seen) == 2


def test_few_rows_of_some_types_stay_with_the_triton_kernels():
    for kind, trans, rows in ((T.IQ1_S, False, 32), (T.IQ1_M, False, 1), (T.Q2_K, True, 32)):
        assert ce._FROM_ROWS[kind, trans] == rows and (kind, not trans) not in ce._FROM_ROWS
    assert ce._from_rows(T.IQ2_S, False, True) == ce._from_rows(T.IQ1_M, False, True) == 8 and ce._from_rows(T.IQ2_S, False) == 0 and ce._from_rows(T.IQ2_S, True, True) == 1 and ce._from_rows(T.IQ1_S, False, True) == 32
