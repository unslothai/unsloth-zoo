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

"""Grouped GGUF fallback on device-side expert windows: above the fused row cap each chunk of experts decodes and one
Triton grouped GEMM writes that chunk's rows, found on the device (no counts.tolist(), no per-chunk upload)."""

import warnings
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_TYPE_NAMES, GGMLType as T, dequantize_reference, gguf_grouped_mm
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.testing import random_packed

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(gguf_ops, "_DEVICE_CHUNKS_DEFAULT", {})
    monkeypatch.setattr(gguf_ops, "_DEVICE_CHUNKS_FAILED", set())
    # Per-index verdicts: a simulated device must not inherit the previous case's (every fake device is index 0).
    monkeypatch.setattr(gguf_ops, "_DOT_LOWERS", {})
    monkeypatch.delenv("UNSLOTH_GGUF_GROUPED_DEVICE", raising = False)


def _fake_cuda_x(monkeypatch, cap, rocm = False, dtype = torch.bfloat16):
    class X:
        is_cuda = True
        device = torch.device("cuda", 0)
    X.dtype = dtype
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: rocm)
    monkeypatch.setattr(gguf_ops, "_TENSOR_CORE_DOT", {})
    # A Triton that lowers tl.dot on every arch, whatever is installed: the old-Triton cases set their own.
    monkeypatch.setattr(gguf_ops, "_OLD_TRITON", False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    monkeypatch.setattr(mg, "triton_grouped_available", lambda device: True)
    return X()


@pytest.mark.parametrize("cap, want", [((12, 0), True), ((12, 1), True), ((8, 9), True), ((8, 0), True), ((8, 6), False),
                                       ((8, 7), False), ((9, 0), False), ((10, 0), False), ((7, 5), False)])
def test_default_archs(cap, want, fresh, monkeypatch):
    # sm90 / sm100 keep torch's native grouped GEMM, below sm80 the mm loop; sm86 / sm87 unchanged until measured.
    assert gguf_ops._device_chunks_ok(_fake_cuda_x(monkeypatch, cap)) is want


@pytest.mark.parametrize("cap", [(12, 0), (8, 9), (7, 5)])
def test_env_switch(cap, fresh, monkeypatch):
    x = _fake_cuda_x(monkeypatch, cap)
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_DEVICE", "0")
    assert gguf_ops._device_chunks_ok(x) is False
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_DEVICE", "1")
    # Forced on still needs tensor-core tl.dot (sm80+).
    assert gguf_ops._device_chunks_ok(x) is (cap >= (8, 0))


def test_declines_rocm_fp32_cpu_and_failed_devices(fresh, monkeypatch):
    assert gguf_ops._device_chunks_ok(_fake_cuda_x(monkeypatch, (12, 0), rocm = True)) is False
    assert gguf_ops._device_chunks_ok(_fake_cuda_x(monkeypatch, (12, 0), dtype = torch.float32)) is False
    assert gguf_ops._device_chunks_ok(torch.empty(2, 2, dtype = torch.bfloat16)) is False
    x = _fake_cuda_x(monkeypatch, (12, 0))
    gguf_ops._DEVICE_CHUNKS_FAILED.add(0)
    assert gguf_ops._device_chunks_ok(x) is False


def _oracle(x, w, counts, transpose_b):
    rows = torch.repeat_interleave(torch.arange(w.shape[0], device = x.device), counts.long())
    b = w.double()[rows].transpose(1, 2) if transpose_b else w.double()[rows]
    return torch.bmm(x.double().unsqueeze(1), b).squeeze(1)


def _count_completed(monkeypatch, seen, record = lambda a: 1):
    """Count _grouped_device_chunks calls that returned: a launch error the caller swallows (then a numerically correct
    fallback) must not count as engagement."""
    real = gguf_ops._grouped_device_chunks

    def counted(*a, **k):
        y = real(*a, **k)
        seen.append(record(a))
        return y
    monkeypatch.setattr(gguf_ops, "_grouped_device_chunks", counted)


def _device_case(monkeypatch, ggml_type, transpose_b, counts_l, dtype, E = 9, N = 64, K = 256):
    if gguf_ops.is_rocm_torch():
        pytest.skip(reason = "ROCm keeps the fused kernel at every row count; the device-window chunks are CUDA only")
    if not gguf_ops._tensor_core_dot(0):
        pytest.skip(reason = "the device-window chunks need tensor-core tl.dot (sm80+)")
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    if not mg.triton_grouped_available(torch.device("cuda", 0)):
        pytest.skip(reason = "Triton grouped GEMM unavailable")
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_DEVICE", "1")
    monkeypatch.setattr(gguf_ops, "_GROUPED_MAX_ROWS_ENV", "0")
    torch.manual_seed(0)
    packed = random_packed(ggml_type, E * N, K, seed = 4, special = False).reshape(E, N, -1).cuda()
    w = dequantize_reference(packed.cpu(), ggml_type, (E, N, K)).cuda()
    counts = torch.tensor(counts_l, dtype = torch.int32, device = "cuda")
    x = (torch.randn(sum(counts_l), K if transpose_b else N, device = "cuda") * 0.5).to(dtype)
    return x, packed, w, counts, (E, N, K)


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.Q6_K, T.Q8_0, T.IQ2_XXS], ids = lambda t: GGML_TYPE_NAMES[int(t)])
@pytest.mark.parametrize("chunk_experts", [1, 2, 4, 64])
def test_device_chunks_vs_fp64_and_host_chunks(ggml_type, transpose_b, dtype, chunk_experts, fresh, monkeypatch):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip(reason = "bf16 tl.dot needs sm80+")
    counts_l = [5, 0, 37, 1, 0, 130, 2, 0, 19]
    x, packed, w, counts, shape = _device_case(monkeypatch, ggml_type, transpose_b, counts_l, dtype)
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", chunk_experts * shape[1] * shape[2])
    seen = []
    _count_completed(monkeypatch, seen)
    # No host read of the counts on this path.
    real_tolist = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda t: (_ for _ in ()).throw(AssertionError("host read")) if t.is_cuda else real_tolist(t))
    y = gguf_grouped_mm(x, packed, ggml_type, shape, counts, transpose_b = transpose_b)
    monkeypatch.setattr(torch.Tensor, "tolist", real_tolist)
    assert seen == [1]
    ref = _oracle(x, w, counts, transpose_b)
    stock = _oracle(x.float(), w.to(dtype).float(), counts, transpose_b).to(dtype)
    err, stock_err = (y.double() - ref).abs(), (stock.double() - ref).abs()
    assert torch.isfinite(y).all()
    assert err.mean() <= 1.5 * stock_err.mean() + 1e-6
    scale = ref.abs().max().item() or 1.0
    assert err.max() <= stock_err.max() + 2 * torch.finfo(dtype).eps * scale
    # Negative control: a 2^-7 relative error must fail the mean bound.
    assert ((y.double() * (1 + 2 ** -7) - ref).abs().mean() > 1.5 * stock_err.mean() + 1e-6)
    # The host-counts chunks give the same rows within one rounding of the output.
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_DEVICE", "0")
    host = gguf_grouped_mm(x, packed, ggml_type, shape, counts, transpose_b = transpose_b)
    assert ((y.float() - host.float()).abs() <= 2 * torch.finfo(dtype).eps * host.float().abs() + 1e-6).all()


@cuda
def test_backward_takes_the_device_chunks(fresh, monkeypatch):
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    x, packed, w, counts, shape = _device_case(monkeypatch, T.Q4_K, True, [40, 0, 70, 3, 9, 0, 1, 50, 8], dtype)
    seen = []
    _count_completed(monkeypatch, seen, lambda a: a[5])
    x.requires_grad_()
    y = gguf_grouped_mm(x, packed, T.Q4_K, shape, counts)
    g = torch.randn_like(y)
    y.backward(g)
    assert seen == [True, False]
    ref = _oracle(g, w, counts, False)
    stock = _oracle(g.float(), w.to(dtype).float(), counts, False).to(dtype)
    assert (x.grad.double() - ref).abs().mean() <= 1.5 * (stock.double() - ref).abs().mean() + 1e-6


@cuda
def test_launch_failure_falls_back_and_latches(fresh, monkeypatch):
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    x, packed, w, counts, shape = _device_case(monkeypatch, T.Q4_K, True, [12, 0, 30, 1, 9, 0, 1, 5, 8], dtype)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg

    def boom(*a, **k):
        raise RuntimeError("synthetic launch failure")
    monkeypatch.setattr(mg, "grouped_gemm", boom)
    monkeypatch.setattr(gguf_ops, "_WARNED", set())
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        y = gguf_grouped_mm(x, packed, T.Q4_K, shape, counts)
    assert any("device-side chunks" in str(c.message) for c in caught)
    assert 0 in gguf_ops._DEVICE_CHUNKS_FAILED
    ref = _oracle(x, w, counts, True)
    stock = _oracle(x.float(), w.to(dtype).float(), counts, True).to(dtype)
    assert (y.double() - ref).abs().mean() <= 1.5 * (stock.double() - ref).abs().mean() + 1e-6


@cuda
def test_oom_is_not_swallowed(fresh, monkeypatch):
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    x, packed, w, counts, shape = _device_case(monkeypatch, T.Q4_K, True, [12, 0, 30, 1, 9, 0, 1, 5, 8], dtype)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg

    def oom(*a, **k):
        raise torch.OutOfMemoryError("synthetic")
    monkeypatch.setattr(mg, "grouped_gemm", oom)
    with pytest.raises(torch.OutOfMemoryError):
        gguf_grouped_mm(x, packed, T.Q4_K, shape, counts)
    assert 0 not in gguf_ops._DEVICE_CHUNKS_FAILED


@pytest.mark.parametrize("cap", [(8, 0), (8, 9), (8, 6), (12, 0), (12, 1), (9, 0), (7, 5)])
def test_device_chunk_row_caps(cap, monkeypatch):
    monkeypatch.setattr(gguf_ops, "_DEVICE_CHUNK_ROW_CAPS", {})
    monkeypatch.setattr(gguf_ops, "_GROUPED_MAX_ROWS_ENV", None)
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
    table = gguf_ops._GROUPED_CAP_DEVICE.get(cap)
    types = (T.Q4_K, T.Q2_K, T.Q6_K, T.Q8_0, T.Q5_1, T.IQ4_NL, T.IQ2_XXS, T.IQ4_XS, T.IQ1_M)
    for trans_b in (True, False):
        got = [gguf_ops._device_chunk_row_cap(torch.device("cuda", 0), t, trans_b) for t in types]
        if table is None:
            assert got == [None] * 9
        else:
            k, q6, small, iq = table[trans_b]
            assert got == [k, k, q6, small, small, small, iq, iq, iq]
    if table is not None:
        # The fused kernel is relatively faster on x @ W: its caps are never below the x @ W^T ones (Q8_0 on L4 aside).
        assert table[False][0] >= table[True][0] and table[False][1] >= table[True][1] and table[False][3] >= table[True][3]
    # UNSLOTH_GGUF_GROUPED_MAX_ROWS and ROCm keep their own caps.
    monkeypatch.setattr(gguf_ops, "_DEVICE_CHUNK_ROW_CAPS", {})
    monkeypatch.setattr(gguf_ops, "_GROUPED_MAX_ROWS_ENV", "512")
    assert gguf_ops._device_chunk_row_cap(torch.device("cuda", 0), T.Q4_K, True) is None
    monkeypatch.setattr(gguf_ops, "_GROUPED_MAX_ROWS_ENV", None)
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: True)
    assert gguf_ops._device_chunk_row_cap(torch.device("cuda", 0), T.Q4_K, False) is None


@cuda
@pytest.mark.parametrize("cap, device_cap", [(6, 2), (2, 6)], ids = ["device_cap_lower", "device_cap_higher"])
def test_device_chunk_row_cap_routing(cap, device_cap, fresh, monkeypatch):
    if not gguf_ops._fused_ok(torch.empty(1, device = "cuda", dtype = torch.bfloat16), T.Q4_K) or gguf_ops._fma_dot(torch.device("cuda")):
        pytest.skip(reason = "no fused tile kernel cutoff on this device")
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_DEVICE", "1")
    if not gguf_ops._device_chunks_ok(torch.empty(1, device = "cuda", dtype = torch.bfloat16)):
        pytest.skip(reason = "device-side chunks unavailable here")
    monkeypatch.setattr(gguf_ops, "_grouped_row_cap", lambda device, ggml_type: cap)
    monkeypatch.setattr(gguf_ops, "_device_chunk_row_cap", lambda device, ggml_type, trans_b: device_cap)
    paths = []
    real_mm, real_dev = gguf_ops._mm_launch, gguf_ops._grouped_device_chunks
    monkeypatch.setattr(gguf_ops, "_mm_launch", lambda *a, **k: paths.append("fused") or real_mm(*a, **k))
    monkeypatch.setattr(gguf_ops, "_grouped_device_chunks", lambda *a, **k: paths.append("device") or real_dev(*a, **k))
    E, N, K = 4, 64, 256
    packed = random_packed(T.Q4_K, E * N, K, seed = 5, special = False).reshape(E, N, -1).cuda()
    counts = torch.tensor([4, 3, 5, 4], dtype = torch.int32, device = "cuda")
    x = (torch.randn(16, K, device = "cuda") * 0.1).bfloat16()
    # 4 rows per expert, between the two caps: the device cap decides while the device path is on, the fused cap when off.
    gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts, transpose_b = True)
    assert paths == (["device"] if device_cap < cap else ["fused"])
    paths.clear()
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_DEVICE", "0")
    gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts, transpose_b = True)
    assert paths == (["fused"] if cap > 4 else [])


@cuda
def test_device_chunk_row_cap_per_layout(fresh, monkeypatch):
    if not gguf_ops._fused_ok(torch.empty(1, device = "cuda", dtype = torch.bfloat16), T.Q4_K) or gguf_ops._fma_dot(torch.device("cuda")):
        pytest.skip(reason = "no fused tile kernel cutoff on this device")
    monkeypatch.setenv("UNSLOTH_GGUF_GROUPED_DEVICE", "1")
    if not gguf_ops._device_chunks_ok(torch.empty(1, device = "cuda", dtype = torch.bfloat16)):
        pytest.skip(reason = "device-side chunks unavailable here")
    monkeypatch.setattr(gguf_ops, "_grouped_row_cap", lambda device, ggml_type: 3)
    # x @ W^T leaves the fused kernel above 2 rows per expert, x @ W only above 6.
    monkeypatch.setattr(gguf_ops, "_device_chunk_row_cap", lambda device, ggml_type, trans_b: 2 if trans_b else 6)
    paths = []
    real_mm, real_dev = gguf_ops._mm_launch, gguf_ops._grouped_device_chunks
    monkeypatch.setattr(gguf_ops, "_mm_launch", lambda *a, **k: paths.append("fused") or real_mm(*a, **k))
    monkeypatch.setattr(gguf_ops, "_grouped_device_chunks", lambda *a, **k: paths.append("device") or real_dev(*a, **k))
    E, N, K = 4, 64, 256
    packed = random_packed(T.Q4_K, E * N, K, seed = 6, special = False).reshape(E, N, -1).cuda()
    counts = torch.tensor([4, 3, 5, 4], dtype = torch.int32, device = "cuda")
    for transpose_b, want in ((True, "device"), (False, "fused")):
        paths.clear()
        x = (torch.randn(16, K if transpose_b else N, device = "cuda") * 0.1).bfloat16()
        gguf_grouped_mm(x, packed, T.Q4_K, (E, N, K), counts, transpose_b = transpose_b)
        assert paths == [want]


@pytest.mark.parametrize("cap, old_triton, want", [((12, 0), True, False), ((10, 0), True, False), ((8, 0), True, True),
                                                   ((12, 0), False, True), ((8, 9), False, True)])
def test_old_triton_blackwell_guard(cap, old_triton, want, fresh, monkeypatch):
    # Triton < 3.3 aborts the process (an assert, not an exception) lowering tl.dot on sm_100 / sm_120: the device route
    # must decline before the shared grouped GEMM self-check compiles anything, as the fused kernel does.
    x = _fake_cuda_x(monkeypatch, cap)
    # _dot_lowers reads ROCm from unsloth_zoo.rocm_build: fake CUDA there too (ROCm hosts run this test).
    import unsloth_zoo.rocm_build as rocm_build
    monkeypatch.setattr(rocm_build, "is_rocm_torch", lambda *a, **k: False)
    monkeypatch.setattr(gguf_ops, "_OLD_TRITON", old_triton)
    monkeypatch.setattr(gguf_ops, "_DOT_LOWERS", {})
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    probed = []
    monkeypatch.setattr(mg, "triton_grouped_available", lambda device: probed.append(device) or True)
    assert gguf_ops._device_chunks_ok(x) is want
    assert bool(probed) is want


@pytest.mark.parametrize("cap, version, want_probe", [((12, 0), "3.2.0", False), ((10, 0), "3.1.0", False),
                                                      ((8, 0), "3.2.0", True), ((12, 0), "3.3.1", True)])
def test_shared_grouped_gemm_probe_old_triton_blackwell(cap, version, want_probe, monkeypatch):
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    if mg.triton is None:
        pytest.skip(reason = "Triton is not installed, so there is no shared grouped GEMM to probe")
    monkeypatch.setattr(mg, "_GENERIC_SELF_CHECKED", {})
    monkeypatch.setattr(mg, "_GENERIC_DISABLED_REASON", None)
    monkeypatch.setattr(mg.triton, "__version__", version)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(mg, "is_rocm_torch", lambda *a, **k: False)
    checked = []
    monkeypatch.setattr(mg, "_self_check_generic", lambda device: checked.append(device))

    class _Ctx:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(torch.cuda, "device", _Ctx)
    assert mg.triton_grouped_available(torch.device("cuda", 0)) is want_probe
    assert bool(checked) is want_probe
    # The decline is per device, not a process-wide disable.
    assert mg._GENERIC_DISABLED_REASON is None


@cuda
@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
def test_failed_device_launch_reroutes_through_the_default_caps(transpose_b, fresh, monkeypatch):
    # Between the device-path cap and the default fused cap: the first call tries the device path, its launch fails,
    # and that same call must then take the fused kernel (as the default caps route it), as must every later call.
    dtype = torch.bfloat16
    x, packed, w, counts, shape = _device_case(monkeypatch, T.Q6_K, transpose_b, [4, 3, 5, 4, 0, 6, 2, 4, 8], dtype)
    if not gguf_ops._fused_ok(x, T.Q6_K):
        pytest.skip(reason = "no fused tile kernel here")
    monkeypatch.setattr(gguf_ops, "_GROUPED_MAX_ROWS_ENV", None)
    monkeypatch.setattr(gguf_ops, "_grouped_row_cap", lambda device, ggml_type: 16)
    monkeypatch.setattr(gguf_ops, "_device_chunk_row_cap", lambda device, ggml_type, trans_b: 2)
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg

    def boom(*a, **k):
        raise RuntimeError("synthetic launch failure")
    monkeypatch.setattr(mg, "grouped_gemm", boom)
    monkeypatch.setattr(gguf_ops, "_WARNED", set())
    paths = []
    real_mm, real_chunk = gguf_ops._mm_launch, gguf_ops._chunk_grouped_mm
    monkeypatch.setattr(gguf_ops, "_mm_launch", lambda *a, **k: paths.append("fused") or real_mm(*a, **k))
    monkeypatch.setattr(gguf_ops, "_chunk_grouped_mm", lambda *a, **k: paths.append("host") or real_chunk(*a, **k))
    ys = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(3):
            ys.append(gguf_grouped_mm(x, packed, T.Q6_K, shape, counts, transpose_b = transpose_b))
    assert paths == ["fused", "fused", "fused"]
    assert 0 in gguf_ops._DEVICE_CHUNKS_FAILED
    assert torch.equal(ys[0], ys[1]) and torch.equal(ys[1], ys[2])


@cuda
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.Q6_K, T.Q8_0, T.IQ2_XXS], ids = lambda t: GGML_TYPE_NAMES[t])
def test_window_decode_skips_experts_without_rows(ggml_type, fresh, monkeypatch):
    if gguf_ops.is_rocm_torch() or not gguf_ops._tensor_core_dot(0):
        pytest.skip(reason = "device-window chunks are CUDA sm80+ only")
    E, N, K = 6, 48, 256
    packed = random_packed(ggml_type, E * N, K, seed = 7, special = False).reshape(E, N, -1).cuda()
    counts = torch.tensor([0, 0, 0, 3, 0, 1, 0, 0, 2], dtype = torch.int32, device = "cuda")
    e0 = 2
    out = torch.full((E, N, K), float("nan"), dtype = torch.bfloat16, device = "cuda")
    gguf_ops._dequant_window(packed, ggml_type, (E, N, K), torch.bfloat16, counts, e0, out = out)
    full = gguf_ops._dequantize_impl(packed, ggml_type, (E, N, K), torch.bfloat16)
    for e in range(E):
        if int(counts[e0 + e]) > 0:
            assert torch.equal(out[e], full[e]), e
        else:
            assert torch.isnan(out[e]).all(), e


@cuda
@pytest.mark.parametrize("transpose_b", [True, False], ids = ["fwd", "dx"])
@pytest.mark.parametrize("counts_l", [[0, 0, 0, 0, 57, 0, 0, 0, 0], [0, 40, 0, 0, 0, 0, 0, 13, 0]], ids = ["one", "two"])
def test_device_chunks_sparse_routing_vs_fp64(transpose_b, counts_l, fresh, monkeypatch):
    dtype = torch.bfloat16
    x, packed, w, counts, shape = _device_case(monkeypatch, T.Q4_K, transpose_b, counts_l, dtype)
    monkeypatch.setattr(gguf_ops, "_GROUPED_CHUNK_ELEMS", 2 * shape[1] * shape[2])
    seen = []
    _count_completed(monkeypatch, seen)
    # NaN-poisoned windows: a grouped GEMM reading a skipped expert's slice would put NaN into the output.
    window = gguf_ops._dequant_window
    def poisoned(packed, ggml_type, shape, dtype, counts, e0, out = None):
        out = torch.full(shape, float("nan"), dtype = dtype, device = packed.device)
        return window(packed, ggml_type, shape, dtype, counts, e0, out = out)
    monkeypatch.setattr(gguf_ops, "_dequant_window", poisoned)
    y = gguf_grouped_mm(x, packed, T.Q4_K, shape, counts, transpose_b = transpose_b)
    assert seen
    ref = _oracle(x, w, counts, transpose_b)
    stock = _oracle(x.float(), w.to(dtype).float(), counts, transpose_b).to(dtype)
    assert torch.isfinite(y).all()
    assert (y.double() - ref).abs().mean() <= 1.5 * (stock.double() - ref).abs().mean() + 1e-6


def test_old_triton_guard_uses_the_rocm_detector(monkeypatch):
    # An AMD SDK wheel can leave torch.version.hip unset and carry only a +rocm version tag: the guard must ask
    # unsloth_zoo's ROCm detector, else a gfx11 capability (11, x) under Triton 3.2 reads as Blackwell and declines.
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    monkeypatch.setattr(mg, "triton", SimpleNamespace(__version__ = "3.2.0"))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch, "__version__", "2.11.0+rocm7.13.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (11, 5))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert mg._old_triton_blackwell(torch.device("cuda", 0)) is False
    monkeypatch.setattr(mg, "_GENERIC_SELF_CHECKED", {})
    monkeypatch.setattr(mg, "_GENERIC_DISABLED_REASON", None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    checked = []
    monkeypatch.setattr(mg, "_self_check_generic", lambda device: checked.append(device))
    assert mg.triton_grouped_available(torch.device("cuda", 0)) is True and len(checked) == 1
    # Control: the same Triton on a CUDA Blackwell build still declines without compiling.
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (12, 0))
    assert mg._old_triton_blackwell(torch.device("cuda", 0)) is True


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids = ["blackwell_first", "ampere_first"])
def test_unindexed_device_is_keyed_by_the_current_device(order, monkeypatch):
    # torch.device("cuda") is whichever device is current: its verdict must be that device's, not the first one cached.
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    import unsloth_zoo.rocm_build as rocm_build
    caps = {0: (12, 0), 1: (8, 0)}
    current = [0]
    checked = []
    monkeypatch.setattr(mg, "triton", SimpleNamespace(__version__ = "3.2.0"))
    monkeypatch.setattr(mg, "is_rocm_torch", lambda *a, **k: False)
    monkeypatch.setattr(rocm_build, "is_rocm_torch", lambda *a, **k: False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: caps[current[0] if index is None else index])
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(mg, "_GENERIC_SELF_CHECKED", {})
    monkeypatch.setattr(mg, "_GENERIC_DISABLED_REASON", None)
    monkeypatch.setattr(mg, "_self_check_generic", lambda device: checked.append(device))
    got = {}
    for index in order:
        current[0] = index
        got[index] = mg.triton_grouped_available(torch.device("cuda"))
    # sm120 under Triton 3.2 declines, sm80 probes (on its own index).
    assert got == {0: False, 1: True}
    assert checked == [torch.device("cuda", 1)]
    assert mg._GENERIC_SELF_CHECKED == {0: False, 1: True}


def test_failed_device_launch_retries_with_one_output_alive(fresh, monkeypatch):
    # The reroute after a failed device-window launch must not hold this call's first output (or the failed window's
    # decode) while the retry allocates and runs: else recovery needs two outputs and can turn into an OOM.
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    shape = (2, 32, 256)
    E, N, K = shape
    rows = 40
    counts = torch.tensor([rows, 0], dtype = torch.int32)
    x = torch.ones(rows, K, dtype = torch.bfloat16)
    packed = random_packed(T.Q4_K, E * N, K, seed = 15, special = False)
    refs, events = {}, []

    def failed_gemm(a, w, counts, dtype, *, out, **kwargs):
        refs["out"], refs["window"] = weakref.ref(out), weakref.ref(w)
        raise RuntimeError("synthetic launch rejection")

    def fused(x, p, ggml_type, out, *args):
        events.append(("fused", refs["out"]() is None, refs["window"]() is None))
        return out.fill_(3)
    for name, value in (
        ("_grouped_gemv_ok", lambda *a: False), ("_fused_ok", lambda *a: True), ("_fma_dot", lambda device: False),
        ("_no_host_sync", lambda device: False), ("_WARNED", set()),
        ("_device_chunks_ok", lambda x: gguf_ops._device_index(x.device) not in gguf_ops._DEVICE_CHUNKS_FAILED),
        ("_grouped_row_cap", lambda *a: 32), ("_device_chunk_row_cap", lambda *a: 2), ("_mm_launch", fused),
    ):
        monkeypatch.setattr(gguf_ops, name, value)
    monkeypatch.setattr(mg, "generic_gemm_config", lambda *a: ())
    monkeypatch.setattr(mg, "grouped_gemm", failed_gemm)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = gguf_grouped_mm(x, packed, T.Q4_K, shape, counts)
    assert gguf_ops._DEVICE_CHUNKS_FAILED
    # The retry ran (fused, as the default caps route it) with the first output and the failed window already freed.
    assert events == [("fused", True, True)]
    assert torch.equal(y, torch.full_like(y, 3))


def test_window_offset_is_not_specialised():
    # E_OFF (a window's first expert) is 0, 1 or another multiple of 16 from window to window: specialised, the window
    # decoder would compile up to three variants of the same kernel.
    triton = pytest.importorskip("triton")
    from unsloth_zoo.gguf_kernels import triton_kernels as tk
    kernel = getattr(tk, "dequantize_experts_kernel", None)
    if kernel is None or not hasattr(kernel, "params"):
        pytest.skip(reason = "no Triton JIT window decoder here")
    params = {p.name: p for p in kernel.params}
    assert params["E_OFF"].do_not_specialize
    # Control: the other runtime sizes keep Triton's default specialisation.
    assert not params["ROWS"].do_not_specialize
