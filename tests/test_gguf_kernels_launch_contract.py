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

"""GGUF kernel entry points: one output dtype under autocast on every route and under torch.compile, a bias of
another dtype, strided packed views, tiles that do not fit a device's shared memory, and old Triton on Blackwell."""

from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.gguf_kernels import dequantize_gguf, gguf_linear, gguf_linear_backward_input
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.formats import GGMLType as T
from unsloth_zoo.gguf_kernels.testing import random_packed

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


def _weight(rows = 32, cols = 256, seed = 0, device = "cpu"):
    return random_packed(T.Q4_K, rows, cols, seed = seed, special = False, device = device), (rows, cols)


def test_cpu_autocast_output_dtype_matches_under_compile():
    # Eager ran F.linear under autocast (bf16 out) while the op's fake declared x's dtype (float32 compiled).
    packed, shape = _weight()
    x = torch.randn(3, 256, requires_grad = True)
    fn = lambda x: gguf_linear(x, packed, T.Q4_K, shape)
    compiled = torch.compile(fn, backend = "aot_eager", fullgraph = True, dynamic = True)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        eager = fn(x)
        traced = compiled(x)
    assert eager.dtype == traced.dtype == torch.bfloat16
    torch.testing.assert_close(eager.float(), traced.float())
    eager.float().sum().backward()
    grad = x.grad.clone()
    x.grad = None
    traced.float().sum().backward()
    torch.testing.assert_close(grad, x.grad)


def test_cpu_autocast_keeps_a_float64_input():
    # Autocast leaves float64 alone: so does the entry point (dequantize + F.linear returned float64 before).
    packed, shape = _weight()
    x = torch.randn(3, 256, dtype = torch.float64)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        y = gguf_linear(x, packed, T.Q4_K, shape)
    assert y.dtype == torch.float64
    w = dequantize_gguf(packed, T.Q4_K, shape, torch.float64)
    torch.testing.assert_close(y, x @ w.T)


def test_bias_of_another_dtype_outside_autocast():
    packed, shape = _weight()
    x = torch.randn(5, 256, dtype = torch.bfloat16)
    bias = torch.randn(32, dtype = torch.float32)
    y = gguf_linear(x, packed, T.Q4_K, shape, bias)
    w = dequantize_gguf(packed, T.Q4_K, shape, torch.bfloat16)
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y, torch.nn.functional.linear(x, w, bias.to(torch.bfloat16)))


class _OutOfResources(RuntimeError):
    pass


_OutOfResources.__name__ = "OutOfResources"


class _FakeMMKernel:
    """Raises OutOfResources for tiles taller than `fits` rows, as Triton does on a device without the shared memory."""

    def __init__(self, fits):
        self.fits, self.tried = fits, []

    def __getitem__(self, grid):
        def launch(*args, BLOCK_M, **kwargs):
            self.tried.append(BLOCK_M)
            if BLOCK_M > self.fits:
                raise _OutOfResources(f"out of resource: shared memory (BLOCK_M = {BLOCK_M})")
        return launch


@pytest.mark.parametrize("grouped", (False, True))
def test_tile_that_does_not_fit_retries_smaller_and_remembers(monkeypatch, grouped):
    fake = _FakeMMKernel(fits = 32)
    monkeypatch.setattr(gguf_ops, "_tk", SimpleNamespace(mm_kernel = fake))
    monkeypatch.setattr(gguf_ops, "_MM_BLOCK_M_CAP", {}, raising = False)
    packed, (N, K) = _weight()
    M, E = 128, 1
    x2 = torch.zeros(M, K, dtype = torch.float16)
    out = torch.empty(M, N, dtype = torch.float16)
    counts = torch.tensor([M], dtype = torch.int32) if grouped else None
    for _ in range(2):
        assert gguf_ops._mm_launch(x2, packed, T.Q4_K, out, None, counts, M, N, K, E, N, True, grouped) is out
    # 128 and 64 do not fit, 32 does; the second call starts at 32.
    assert fake.tried == [128, 64, 32, 32]
    other = _FakeMMKernel(fits = 0)
    monkeypatch.setattr(gguf_ops, "_tk", SimpleNamespace(mm_kernel = other))
    with pytest.raises(RuntimeError, match = "out of resource"):
        gguf_ops._mm_launch(x2, packed, T.Q6_K, out, None, counts, M, N, K, E, N, True, grouped)
    assert other.tried == [128, 64, 32, 16]


@pytest.mark.parametrize("cap, rocm", [((12, 0), False), ((8, 9), False), ((8, 6), False), ((9, 0), False), ((12, 0), True)])
@pytest.mark.parametrize("ggml_type", (T.IQ2_XXS, T.IQ4_XS, T.Q4_K, T.Q8_0))
def test_grouped_backward_tiles_by_card_and_rows(monkeypatch, cap, rocm, ggml_type):
    seen = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *a, BLOCK_M, num_warps, **k: seen.append((BLOCK_M, num_warps))

    monkeypatch.setattr(gguf_ops, "_tk", SimpleNamespace(mm_kernel = Kernel()))
    monkeypatch.setattr(gguf_ops, "_MM_BLOCK_M_CAP", {})
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: rocm)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
    E, N, K = 2, 32, 256
    packed = random_packed(ggml_type, E * N, K, seed = 0, special = False).reshape(E, N, -1)

    def tiles(rows, trans_b, grouped = True):
        M, inner, outer = rows * E, *((K, N) if trans_b else (N, K))
        x, out = torch.zeros(M, inner, dtype = torch.bfloat16), torch.empty(M, outer, dtype = torch.bfloat16)
        counts = torch.full((E,), rows, dtype = torch.int32) if grouped else None
        gguf_ops._mm_launch(x, packed, ggml_type, out, None, counts, M, outer, inner, E if grouped else 1, N, trans_b, grouped)
        return seen.pop()

    before = {16: (16, 4), 32: (32, 4), 33: (64, 8), 64: (64, 8), 65: (128, 8), 200: (128, 8)}
    four = cap in ((8, 6), (12, 0)) and not rocm and ggml_type != T.Q8_0
    for rows, usual in before.items():
        assert tiles(rows, False) == ((64, 4) if four and rows > 32 else usual), rows
        assert tiles(rows, True) == usual, rows
    # Dense calls keep their tiles: E is 1, so the rows are those of the whole batch.
    assert tiles(32, False, grouped = False) == (64, 8)


def test_old_triton_on_blackwell_keeps_tl_dot_off(monkeypatch):
    # Triton < 3.3 aborts the process lowering tl.dot on sm_100 / sm_120.
    x = SimpleNamespace(is_cuda = True, dtype = torch.bfloat16, device = torch.device("cuda", 0))
    monkeypatch.setattr(gguf_ops, "_HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (12, 0))
    monkeypatch.setattr(torch.version, "hip", None)
    # A ROCm wheel still reads as ROCm through its +rocm version tag: fake the CUDA card all the way.
    from unsloth_zoo import rocm_build
    monkeypatch.setattr(rocm_build, "is_rocm_torch", lambda torch_mod = None: False)
    for old, expected in ((True, False), (False, True)):
        monkeypatch.setattr(gguf_ops, "_OLD_TRITON", old)
        monkeypatch.setattr(gguf_ops, "_DOT_LOWERS", {}, raising = False)
        monkeypatch.setattr(gguf_ops, "_NATIVE_BF16", {})
        assert gguf_ops._fused_ok(x, T.Q4_K) is expected


@cuda
@pytest.mark.parametrize("rows", (1, 5, 40))
def test_strided_packed_view_reads_its_own_bytes(rows):
    # packed[::2] has the logical (rows, row_bytes) shape but a doubled row stride: the fused kernels index rows by
    # row_bytes, so they must see a contiguous copy.
    full, (_, K) = _weight(rows = 64, device = "cuda")
    strided = full[::2]
    assert not strided.is_contiguous()
    shape = (32, K)
    x = torch.randn(rows, K, device = "cuda", dtype = torch.bfloat16)
    g = torch.randn(rows, 32, device = "cuda", dtype = torch.bfloat16)
    want = gguf_linear(x, strided.contiguous(), T.Q4_K, shape)
    got = gguf_linear(x, strided, T.Q4_K, shape)
    assert torch.equal(got, want)
    assert torch.equal(
        gguf_linear_backward_input(g, strided, T.Q4_K, shape),
        gguf_linear_backward_input(g, strided.contiguous(), T.Q4_K, shape),
    )


@cuda
def test_cuda_autocast_output_dtype_does_not_depend_on_rows():
    # The fused kernels wrote x's dtype, dequantize + F.linear the autocast dtype: fp16 in, bf16 autocast.
    # pre-sm80 cannot autocast to bf16: float32 in, fp16 autocast
    if torch.cuda.get_device_capability()[0] >= 8:
        x_dtype, cast = torch.float16, torch.bfloat16
    else:
        x_dtype, cast = torch.float32, torch.float16
    packed, shape = _weight(device = "cuda")
    w = dequantize_gguf(packed, T.Q4_K, shape, torch.float32).double()
    gen = torch.Generator(device = "cuda").manual_seed(0)
    dtypes = set()
    for rows in (1, 5, 40, 300):
        x = torch.randn(rows, 256, device = "cuda", generator = gen).to(x_dtype)
        with torch.autocast("cuda", dtype = cast):
            y = gguf_linear(x, packed, T.Q4_K, shape)
        dtypes.add(y.dtype)
        # outputs reach ~800: a fixed atol sat below one bf16 ulp; stock matmul stays under 0.7 eps * max
        ref = x.double() @ w.t()
        assert (y.double() - ref).abs().max() <= 4 * torch.finfo(cast).eps * ref.abs().max()
    assert dtypes == {cast}


@pytest.mark.parametrize(
    "bias_shape, fused", [((32,), True), ((1, 32), True), ((), False), ((1,), False), ((5, 1), False), ((5, 32), True)]
)
def test_only_a_bias_per_column_or_per_value_reaches_the_fused_kernels(monkeypatch, bias_shape, fused):
    import contextlib

    packed, shape = _weight()
    x = torch.randn(5, 256, dtype = torch.float16)
    bias = torch.randn(bias_shape, dtype = torch.float32)
    launched = []

    def launch(x2, packed, ggml_type, out, bias, M, N, K):
        launched.append(bias)
        w = dequantize_gguf(packed, ggml_type, (N, K), torch.float32)
        out.copy_((x2.float() @ w.T + bias.float()).to(out.dtype))

    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda x, ggml_type: True)
    monkeypatch.setattr(gguf_ops, "_gemv_rows_max", lambda device: 8)
    monkeypatch.setattr(gguf_ops, "_gemv_rows_launch", launch)
    monkeypatch.setattr(gguf_ops, "_FUSED_MAX_ROWS", None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    y = gguf_linear(x, packed, T.Q4_K, shape, bias)
    w = dequantize_gguf(packed, T.Q4_K, shape, torch.float32)
    assert len(launched) == int(fused)
    if fused:
        assert launched[0].dtype == x.dtype
    want = x.float() @ w.T + bias.to(x.dtype).float()
    assert y.shape == (5, 32)
    torch.testing.assert_close(y.float(), want, atol = 0.1, rtol = 1e-2)


def test_a_row_bias_keeps_the_single_token_gemv(monkeypatch):
    # A (1, N) bias is the (N,) column vector the GEMV reads: it must not send decode to dequantize + matmul.
    import contextlib

    packed, shape = _weight()
    x = torch.randn(1, 256, dtype = torch.float16)
    bias = torch.randn(1, 32, dtype = torch.float16)
    launched = []
    w = dequantize_gguf(packed, T.Q4_K, shape, torch.float32)

    def launch(x2, packed, ggml_type, out, bias, N, K):
        launched.append(tuple(bias.shape))
        out.copy_((x2.float() @ w.T + bias.float()).to(out.dtype))

    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda x, ggml_type: True)
    monkeypatch.setattr(gguf_ops, "_gemv_launch", launch)
    monkeypatch.setattr(gguf_ops, "_dequantize_impl", lambda *a: pytest.fail("dense weight materialized"))
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    y = gguf_linear(x, packed, T.Q4_K, shape, bias)
    assert launched == [(32,)] and y.shape == (1, 32)
    torch.testing.assert_close(y.float(), x.float() @ w.T + bias.float(), atol = 0.1, rtol = 1e-2)


def test_fused_max_rows_cap_also_caps_the_multi_row_gemv(monkeypatch):
    import contextlib

    packed, shape = _weight()
    launched = []
    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda x, ggml_type: True)
    monkeypatch.setattr(gguf_ops, "_gemv_rows_max", lambda device: 8)
    monkeypatch.setattr(gguf_ops, "_gemv_rows_launch", lambda *a: launched.append(a[5]))
    monkeypatch.setattr(gguf_ops, "_FUSED_MAX_ROWS", 1)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    gguf_linear(torch.randn(4, 256, dtype = torch.float16), packed, T.Q4_K, shape)
    assert launched == []


@pytest.mark.parametrize("bias_shape", [(32,), (1, 32), (), (1,), (5, 32)])
def test_bias_gradient_has_the_bias_shape(bias_shape):
    packed, shape = _weight()
    x = torch.randn(5, 256, requires_grad = True)
    bias = torch.randn(bias_shape, requires_grad = True)
    gguf_linear(x, packed, T.Q4_K, shape, bias).sum().backward()
    torch.testing.assert_close(bias.grad, torch.ones(5, 32).sum_to_size(bias_shape))


def test_bias_gradient_of_a_one_dim_input_with_a_row_bias():
    # (K,) input with a (1, N) bias: F.linear (torch >= 2.10) returns (N,); the bias gradient keeps (1, N).
    packed, shape = _weight()
    x = torch.randn(256, requires_grad = True)
    bias = torch.randn(1, 32, requires_grad = True)
    try:
        want = torch.nn.functional.linear(x.detach(), torch.zeros(32, 256), bias.detach())
    except RuntimeError:
        pytest.skip("this torch's F.linear rejects a (K,) input with a (1, N) bias")
    out = gguf_linear(x, packed, T.Q4_K, shape, bias)
    assert out.shape == want.shape
    out.backward(torch.arange(32.0).reshape(out.shape))
    torch.testing.assert_close(bias.grad, torch.arange(32.0).reshape(1, 32))
