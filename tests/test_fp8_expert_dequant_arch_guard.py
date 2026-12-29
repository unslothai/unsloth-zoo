# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils_fp8 as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _fp8_module():
    try:
        from unsloth.kernels import fp8
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"unsloth.kernels.fp8 is not importable ({type(e).__name__}: {e})")
    if not hasattr(fp8, "_fp8_kernel_unsupported"):
        pytest.skip("unsloth predates the fp8 arch guard")
    return fp8


def _expert_stack():
    torch.manual_seed(0)
    w = (torch.randn(2, 256, 256, device=DEV) * 0.4).to(torch.float8_e4m3fn)
    s = torch.rand(2, 2, 2, device=DEV, dtype=torch.float32) + 0.5
    return w, s


def test_unsupported_device_declines_and_fallback_dequantizes(monkeypatch):
    fp8 = _fp8_module()

    def _no_kernel(*a, **k):
        raise AssertionError("fp8e4nv triton kernel launched on a device that cannot compile it")

    monkeypatch.setattr(fp8, "weight_dequant_block", _no_kernel)
    unsupported_calls = []
    monkeypatch.setattr(fp8, "_fp8_kernel_unsupported", lambda *a, **k: unsupported_calls.append(1) or True)
    # Admit DEV past the device guard so the arch guard itself declines.
    monkeypatch.setattr(F, "_TRITON_DEQUANT_DEVICES", (*F._TRITON_DEQUANT_DEVICES, torch.device(DEV).type))
    w, s = _expert_stack()
    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.bfloat16) is None
    assert unsupported_calls

    out = F._dequantize_full_expert_weights(w, s, torch.bfloat16)
    assert out is not None
    assert torch.equal(out, F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16))
    ref = w.float() * s.repeat_interleave(128, 1).repeat_interleave(128, 2)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)


def test_supported_device_keeps_the_triton_kernel(monkeypatch):
    fp8 = _fp8_module()
    calls = []

    def _stub(x, s, block_size=128, dtype=torch.bfloat16):
        calls.append(block_size)
        return torch.zeros(x.shape, dtype=dtype, device=x.device)

    monkeypatch.setattr(fp8, "weight_dequant_block", _stub)
    monkeypatch.setattr(fp8, "_fp8_kernel_unsupported", lambda *a, **k: False)
    monkeypatch.setattr(F, "_TRITON_DEQUANT_DEVICES", (*F._TRITON_DEQUANT_DEVICES, torch.device(DEV).type))
    w, s = _expert_stack()
    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.bfloat16) is not None
    assert calls == [128]


def _block_scaled(E, M, N, device):
    g = torch.Generator(device = "cpu").manual_seed(0)
    w = (torch.randn(E, M, N, generator = g) * 0.5).to(torch.float8_e4m3fn).to(device)
    s = (torch.rand(E, M // 128, N // 128, generator = g) + 0.5).to(device)
    return w, s


def test_vectorized_block_dequant_in_chunks_matches_one_shot(monkeypatch):
    w, s = _block_scaled(5, 256, 384, "cpu")
    ref = (w.float() * s.float().repeat_interleave(128, 1).repeat_interleave(128, 2)).to(torch.bfloat16)  # one rounding, as the kernel
    # 2 experts per chunk: BF16 out, FP32 scale, two FP32 copies from CPU mul_.
    monkeypatch.setattr(F, "_VECTORIZED_DEQUANT_CHUNK_BYTES", 2 * 256 * 384 * (2 + 4 + 2 * 4))
    torch.testing.assert_close(F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16), ref, rtol = 0, atol = 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA for the peak memory check")
def test_vectorized_block_dequant_peak_stays_near_the_result(monkeypatch):
    w, s = _block_scaled(32, 1024, 1024, "cuda")
    monkeypatch.setattr(F, "_VECTORIZED_DEQUANT_CHUNK_BYTES", 4 * 1024 * 1024 * 2)
    result_bytes = 32 * 1024 * 1024 * 2
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)
    torch.cuda.synchronize()
    assert out.shape == (32, 1024, 1024)
    assert torch.cuda.max_memory_allocated() - base < 1.5 * result_bytes
    assert torch.cuda.max_memory_allocated() - base - result_bytes <= 1.25 * F._VECTORIZED_DEQUANT_CHUNK_BYTES


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_real_device_full_expert_dequant_matches_reference():
    _fp8_module()
    w, s = _expert_stack()
    out = F._dequantize_full_expert_weights(w, s, torch.bfloat16)
    torch.cuda.synchronize()
    ref = w.float() * s.repeat_interleave(128, 1).repeat_interleave(128, 2)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)


def test_block_scaled_dequant_converts_each_expert_once(monkeypatch):
    w, s = _block_scaled(4, 256, 256, "cpu")
    seen = []
    real_to = torch.Tensor.to

    def counting_to(self, *args, **kwargs):
        if self.dtype == torch.float8_e4m3fn:
            seen.append(self.shape[0])
        return real_to(self, *args, **kwargs)

    real_copy = torch.Tensor.copy_

    def counting_copy(self, src, *args, **kwargs):
        if src.dtype == torch.float8_e4m3fn:
            seen.append(src.shape[0])
        return real_copy(self, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", counting_to)
    monkeypatch.setattr(torch.Tensor, "copy_", counting_copy)
    F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)
    monkeypatch.undo()
    assert sum(seen) == 4, seen


def test_block_dequant_accepts_scales_that_require_grad():
    # FP8Experts scales are Parameters, so dequant must run under autograd.
    w, s = _block_scaled(3, 256, 256, "cpu")
    out = F._dequantize_full_expert_weights_vectorized(w, torch.nn.Parameter(s), torch.bfloat16)
    ref = w.to(torch.bfloat16) * s.to(torch.bfloat16).repeat_interleave(128, 1).repeat_interleave(128, 2)
    torch.testing.assert_close(out.detach(), ref, rtol = 0, atol = 0)


def test_frozen_tiled_fp8_does_not_expand_the_scales():
    from unittest.mock import patch

    w, s = _block_scaled(5, 256, 384, DEV)
    w, s = w.transpose(1, 2), s.transpose(1, 2)
    ref = w.float() * s.repeat_interleave(128, 1).repeat_interleave(128, 2)
    with patch.object(F, "_VECTORIZED_DEQUANT_CHUNK_BYTES", 2 * 256 * 384 * 14), \
         patch.object(torch.Tensor, "repeat_interleave", side_effect = AssertionError("expanded scales")):
        for dtype in (torch.bfloat16, torch.float16):
            out = F._dequantize_full_expert_weights_vectorized(w, s, dtype)
            torch.testing.assert_close(out, ref.to(dtype), rtol = 0, atol = 0)


def test_partial_tiles_and_trainable_scales_match_expansion():
    w, s = _block_scaled(3, 256, 384, DEV)
    for matrix in (w, w[:, :251, :291]):
        matrix.block_size = (128, 128)
        scale = s.detach().requires_grad_()
        out = F._dequantize_full_expert_weights_vectorized(matrix, scale, torch.bfloat16)
        tiled = scale.bfloat16().repeat_interleave(128, 1).repeat_interleave(128, 2)
        ref = matrix.bfloat16() * tiled[:, :matrix.shape[1], :matrix.shape[2]]
        torch.testing.assert_close(out, ref, rtol = 0, atol = 0)
        grad = torch.randn_like(out)
        got = torch.autograd.grad(out, scale, grad)[0]
        expected = torch.autograd.grad(ref, scale, grad)[0]
        torch.testing.assert_close(got, expected, rtol = 0, atol = 0)


def test_per_expert_fallback_does_not_cast_the_full_bank():
    from unittest.mock import patch

    w = torch.randn(5, 16, 32, device = DEV).to(torch.float8_e4m3fn)
    scales = torch.rand(5, device = DEV)
    with patch.object(w, "to", side_effect = AssertionError("converted a discarded bank")):
        assert F._dequantize_full_expert_weights(w, scales, torch.bfloat16) is None
    for i in range(len(w)):
        s = F._slice_fp8_quant_state(w, scales, i)
        out = F._dequantize_expert_slice(w[i], s, torch.bfloat16)
        torch.testing.assert_close(out, w[i].bfloat16() * scales[i].bfloat16(), rtol = 0, atol = 0)


@pytest.mark.parametrize("shape", [(5, 1), (5, 16), (5, 32), (16,), (32,)])
def test_supported_fp8_row_scales_still_apply_to_the_bank(shape):
    w = torch.randn(5, 16, 32, device = DEV).to(torch.float8_e4m3fn)
    s = torch.rand(shape, device = DEV, requires_grad = True)
    out = F._dequantize_full_expert_weights(w, s, torch.bfloat16)
    view = (5 if len(shape) == 2 else 1, 16 if shape[-1] == 16 else 1, 32 if shape[-1] == 32 else 1)
    ref = w.bfloat16() * s.bfloat16().view(view)
    torch.testing.assert_close(out, ref, rtol = 0, atol = 0)
    grad = torch.randn_like(out)
    expected = torch.autograd.grad(ref, s, grad)[0]
    torch.testing.assert_close(torch.autograd.grad(out, s, grad)[0], expected, rtol = 0, atol = 0)
