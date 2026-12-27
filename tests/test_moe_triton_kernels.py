# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch

import unsloth_zoo.temporary_patches.moe_triton_kernels as mk
from unsloth_zoo.temporary_patches.moe_triton_kernels import (
    moe_triton_kernels_available,
    nf4_dequant_triton,
    weighted_unpermute,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA device")
bnb = pytest.importorskip("bitsandbytes")
from bitsandbytes.functional import QuantState, dequantize_4bit, quantize_4bit  # noqa: E402


@pytest.fixture(autouse = True)
def _release_cuda_cache():
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _need_triton():
    if not moe_triton_kernels_available():
        pytest.skip("Triton unavailable")


def _ptxas_fuses_rn_mul_add():
    # ptxas 12.9 (Triton < 3.7) fuses mul.rn + add.rn into FFMA2 on sm_100+ despite --fmad=false.
    import triton
    version = tuple(int(v) for v in triton.__version__.split(".")[:2])
    return torch.cuda.get_device_capability()[0] >= 10 and version < (3, 7)


def _max_fp32_bit_distance(out, ref, step = 1 << 24):
    """int64 because an int32 sign-flip difference (2**31) would wrap negative."""
    a, b = out.reshape(-1).view(torch.int32), ref.reshape(-1).view(torch.int32)
    worst = 0
    for i in range(0, a.numel(), step):
        worst = max(worst, (a[i : i + step].long() - b[i : i + step].long()).abs().max().item())
    return worst


def test_fp32_bit_distance_rejects_a_sign_flip():
    ref = torch.tensor([0.125, -0.25, 1.0, -2.0])
    assert _max_fp32_bit_distance(-ref, ref) >= 2**31 - 1
    assert _max_fp32_bit_distance(torch.nextafter(ref, ref + 1), ref) == 1
    assert _max_fp32_bit_distance(ref, ref, step = 3) == 0


@cuda
@pytest.mark.parametrize("shape", [(8, 64, 128), (3, 5, 64), (128, 1408, 2816), (2, 100 * 64)])
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nf4_dequant_matches_bitsandbytes_bitwise(shape, nested, dtype):
    _need_triton()
    numel = 1
    for s in shape:
        numel *= s
    # Skip only on a short card, never shrink the largest shape.
    need = numel * dtype.itemsize * 2 + numel // 2 + (512 << 20)
    free = torch.cuda.mem_get_info()[0]
    if free < need:
        pytest.skip(f"needs {need / 2**30:.1f} GiB free on the GPU, {free / 2**30:.1f} GiB free")
    torch.manual_seed(0)
    w = torch.randn(*shape, device = "cuda", dtype = dtype)
    q, qs = quantize_4bit(w, blocksize = 64, compress_statistics = nested, quant_type = "nf4")
    del w
    ref = dequantize_4bit(q, qs)
    out = nf4_dequant_triton(q, qs)
    assert out is not None
    assert out.shape == ref.shape and out.dtype == ref.dtype
    if dtype == torch.float16:
        # bnb fp16 rounds some elements one ulp apart.
        bound = 2 ** -10 * ref.abs().max().float().item()
        flat_out, flat_ref = out.reshape(-1), ref.reshape(-1)
        step = 1 << 26
        worst = max(
            (flat_out[i : i + step].float() - flat_ref[i : i + step].float()).abs().max().item()
            for i in range(0, numel, step)
        )
        assert worst <= bound
    elif dtype == torch.float32 and nested and _ptxas_fuses_rn_mul_add():
        # code2 * absmax2 + offset fused: at most 2 fp32 ulp
        assert _max_fp32_bit_distance(out, ref) <= 2
    else:
        assert torch.equal(out, ref)


@cuda
@pytest.mark.parametrize("storage", [torch.bfloat16, torch.float16, torch.float32])
def test_nf4_dequant_other_quant_storage_dtypes(storage):
    _need_triton()
    w = torch.randn(4, 64, 256, device = "cuda", dtype = torch.bfloat16)
    q, qs = quantize_4bit(w, blocksize = 64, compress_statistics = True, quant_type = "nf4", quant_storage = storage)
    assert q.dtype == storage
    out = nf4_dequant_triton(q, qs)
    assert out is not None and torch.equal(out, dequantize_4bit(q, qs))


@cuda
def test_nf4_dequant_reloaded_quant_state():
    _need_triton()
    w = torch.randn(8, 64, 256, device = "cuda", dtype = torch.bfloat16)
    q, qs = quantize_4bit(w, blocksize = 64, compress_statistics = True, quant_type = "nf4")
    qs2 = QuantState.from_dict(qs_dict = qs.as_dict(packed = True), device = torch.device("cuda"))
    assert torch.equal(nf4_dequant_triton(q, qs2), dequantize_4bit(q, qs2))


@cuda
def test_nf4_dequant_offset_as_python_float():
    _need_triton()
    import copy
    w = torch.randn(4, 64, 128, device = "cuda", dtype = torch.bfloat16)
    q, qs = quantize_4bit(w, blocksize = 64, compress_statistics = True, quant_type = "nf4")
    qso = copy.copy(qs)
    qso.offset = float(qs.offset)
    assert torch.equal(nf4_dequant_triton(q, qso), dequantize_4bit(q, qs))


@cuda
def test_nf4_dequant_declines_other_states():
    _need_triton()
    import copy
    w = torch.randn(4, 256, device = "cuda", dtype = torch.bfloat16)
    q, qs = quantize_4bit(w, blocksize = 128, quant_type = "nf4")
    assert nf4_dequant_triton(q, qs) is None
    q, qs = quantize_4bit(w, blocksize = 64, quant_type = "fp4")
    assert nf4_dequant_triton(q, qs) is None
    q, qs = quantize_4bit(w, blocksize = 64, quant_type = "nf4")
    assert nf4_dequant_triton(q, qs, out_shape = (4, 128)) is None
    qsc = copy.copy(qs)
    qsc.code = qs.code.cpu()
    assert nf4_dequant_triton(q, qsc) is None
    w = torch.randn(7, 9, device = "cuda", dtype = torch.bfloat16)   # odd numel: bnb pads a byte
    q, qs = quantize_4bit(w, blocksize = 64, quant_type = "nf4")
    assert nf4_dequant_triton(q, qs) is None


def test_gate_never_takes_a_cpu_tensor():
    assert moe_triton_kernels_available(torch.device("cpu")) is False


def test_env_disable(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_KERNELS", "0")
    assert moe_triton_kernels_available() is False


@cuda
def test_failed_launch_falls_back_and_disables(monkeypatch):
    _need_triton()
    monkeypatch.setattr(mk, "_DISABLED_REASON", None)
    def boom():
        raise RuntimeError("no compiler")
    monkeypatch.setattr(mk, "_get_kernels", boom)
    w = torch.randn(4, 64, 128, device = "cuda", dtype = torch.bfloat16)
    q, qs = quantize_4bit(w, blocksize = 64, quant_type = "nf4")
    assert nf4_dequant_triton(q, qs) is None
    assert mk._DISABLED_REASON is not None and "no compiler" in mk._DISABLED_REASON
    assert moe_triton_kernels_available() is False
    y = torch.randn(8, 16, device = "cuda", dtype = torch.bfloat16)
    assert weighted_unpermute(y, torch.arange(8, device = "cuda"), torch.rand(8, device = "cuda"), 4, 2) is None
    monkeypatch.setattr(mk, "_DISABLED_REASON", None)


def _reference_combine(y, sorted_indices, w_perm, num_tokens, top_k, out_dtype):
    from unsloth_zoo.temporary_patches.moe_utils import combine_permuted_moe_outputs
    return combine_permuted_moe_outputs(
        y * w_perm.unsqueeze(-1), sorted_indices, num_tokens, top_k, out_dtype = out_dtype,
    )


def _assert_combine_matches(out, ref, y, sorted_indices, w, num_tokens, top_k):
    if not (w.dtype == torch.float32 and top_k > 4 and _ptxas_fuses_rn_mul_add()):
        assert torch.equal(out, ref)
        return
    # ptxas fusion gives fp32-level error on sum |w * y|, before bf16 rounding.
    scale = _reference_combine(y.detach().abs(), sorted_indices, w.detach().abs(), num_tokens, top_k, torch.float32)
    diff = (out.float() - ref.float()).abs()
    bound = 2 ** -7 * ref.float().abs() + 2 ** -20 * scale   # 2 ** -7: one bf16 ulp at worst
    assert (diff <= bound).all(), diff.max().item()
    assert (diff != 0).float().mean().item() < 1e-2


@cuda
@pytest.mark.parametrize("num_tokens,top_k,hidden,E", [(2048, 8, 2816, 128), (7, 2, 100, 4), (1, 1, 1024, 2), (33, 4, 1500, 16),
                                                      (300, 6, 512, 64), (128, 10, 768, 32), (64, 16, 256, 32), (50, 3, 100, 8)])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
def test_weighted_unpermute_matches_eager(num_tokens, top_k, hidden, E, w_dtype):
    _need_triton()
    torch.manual_seed(0)
    flat = torch.randint(0, E, (num_tokens * top_k,), device = "cuda")
    sorted_indices = torch.argsort(flat, stable = True)
    y = torch.randn(num_tokens * top_k, hidden, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    w = torch.rand(num_tokens * top_k, device = "cuda", dtype = w_dtype, requires_grad = True)
    out = weighted_unpermute(y, sorted_indices, w, num_tokens, top_k, out_dtype = torch.bfloat16)
    assert out is not None and out.shape == (num_tokens, hidden) and out.dtype == torch.bfloat16
    y2 = y.detach().clone().requires_grad_(True); w2 = w.detach().clone().requires_grad_(True)
    ref = _reference_combine(y2, sorted_indices, w2, num_tokens, top_k, torch.bfloat16)
    _assert_combine_matches(out, ref, y, sorted_indices, w, num_tokens, top_k)
    g = torch.randn_like(ref)
    out.backward(g); ref.backward(g)
    assert torch.equal(y.grad, y2.grad)
    # dw sums over hidden in a different order.
    dw_tol = (2 ** -7 if w_dtype != torch.float32 else 1e-4) * w2.grad.float().abs().max().item() + 1e-6
    assert (w.grad.float() - w2.grad.float()).abs().max().item() <= dw_tol


@cuda
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("y_dtype", [torch.bfloat16, torch.float16])
def test_weighted_unpermute_dtype_pairings(w_dtype, y_dtype):
    _need_triton()
    torch.manual_seed(1)
    num_tokens, top_k, hidden = 33, 4, 1500
    sorted_indices = torch.argsort(torch.randint(0, 16, (num_tokens * top_k,), device = "cuda"), stable = True)
    y = torch.randn(num_tokens * top_k, hidden, device = "cuda", dtype = y_dtype)
    w = torch.rand(num_tokens * top_k, device = "cuda", dtype = w_dtype)
    out = weighted_unpermute(y, sorted_indices, w, num_tokens, top_k, out_dtype = y_dtype)
    assert torch.equal(out, _reference_combine(y, sorted_indices, w, num_tokens, top_k, y_dtype))


@cuda
def test_weighted_unpermute_empty_experts():
    _need_triton()
    num_tokens, top_k, hidden = 256, 8, 512
    sorted_indices = torch.argsort(torch.randint(0, 3, (num_tokens * top_k,), device = "cuda"), stable = True)
    y = torch.randn(num_tokens * top_k, hidden, device = "cuda", dtype = torch.bfloat16)
    w = torch.rand(num_tokens * top_k, device = "cuda")
    out = weighted_unpermute(y, sorted_indices, w, num_tokens, top_k, out_dtype = torch.bfloat16)
    _assert_combine_matches(out, _reference_combine(y, sorted_indices, w, num_tokens, top_k, torch.bfloat16),
                            y, sorted_indices, w, num_tokens, top_k)


@cuda
def test_weighted_unpermute_detached_weights_skip_dw():
    _need_triton()
    num_tokens, top_k, hidden = 16, 2, 64
    sorted_indices = torch.argsort(torch.randint(0, 4, (num_tokens * top_k,), device = "cuda"), stable = True)
    y = torch.randn(num_tokens * top_k, hidden, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    w = torch.rand(num_tokens * top_k, device = "cuda")
    out = weighted_unpermute(y, sorted_indices, w, num_tokens, top_k, out_dtype = torch.bfloat16)
    out.sum().backward()
    assert y.grad is not None and torch.isfinite(y.grad).all()


@cuda
def test_weighted_unpermute_is_deterministic():
    _need_triton()
    num_tokens, top_k, hidden = 512, 8, 1024
    sorted_indices = torch.argsort(torch.randint(0, 32, (num_tokens * top_k,), device = "cuda"), stable = True)
    y = torch.randn(num_tokens * top_k, hidden, device = "cuda", dtype = torch.bfloat16)
    w = torch.rand(num_tokens * top_k, device = "cuda")
    outs = [weighted_unpermute(y, sorted_indices, w, num_tokens, top_k, out_dtype = torch.bfloat16) for _ in range(5)]
    for o in outs[1:]:
        assert torch.equal(o, outs[0])


@cuda
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
def test_a_backward_kernel_failure_finishes_in_eager(monkeypatch, w_dtype):
    _need_triton()
    monkeypatch.setattr(mk, "_DISABLED_REASON", None)
    torch.manual_seed(0)
    num_tokens, top_k, hidden, E = 33, 4, 1500, 16
    flat = torch.randint(0, E, (num_tokens * top_k,), device = "cuda")
    sorted_indices = torch.argsort(flat, stable = True)
    y = torch.randn(num_tokens * top_k, hidden, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    w = torch.rand(num_tokens * top_k, device = "cuda", dtype = w_dtype, requires_grad = True)
    out = weighted_unpermute(y, sorted_indices, w, num_tokens, top_k, out_dtype = torch.bfloat16)
    assert out is not None

    triton, nf4, fwd, _, _ = mk._get_kernels()

    class Broken:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError("backward compile failed")
            return launch

    monkeypatch.setattr(mk, "_get_kernels", lambda: (triton, nf4, fwd, Broken(), Broken()))
    y2 = y.detach().clone().requires_grad_(True); w2 = w.detach().clone().requires_grad_(True)
    ref = _reference_combine(y2, sorted_indices, w2, num_tokens, top_k, torch.bfloat16)
    g = torch.randn_like(ref)
    out.backward(g); ref.backward(g)
    assert mk._DISABLED_REASON is not None and "backward compile failed" in mk._DISABLED_REASON
    assert torch.equal(y.grad, y2.grad)
    dw_tol = (2 ** -7 if w_dtype != torch.float32 else 1e-4) * w2.grad.float().abs().max().item() + 1e-6
    assert (w.grad.float() - w2.grad.float()).abs().max().item() <= dw_tol
    monkeypatch.setattr(mk, "_DISABLED_REASON", None)
