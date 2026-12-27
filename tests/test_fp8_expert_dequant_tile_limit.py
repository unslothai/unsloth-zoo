# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import importlib

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils_fp8 as F

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _needs_the_triton_kernel():
    """Import in-test so GPU-less runners never import unsloth."""
    try:
        from unsloth.kernels.fp8 import weight_dequant_block  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"unsloth.kernels.fp8 is not importable ({type(e).__name__}: {e})")
    unsupported = getattr(importlib.import_module("unsloth.kernels.fp8"), "_fp8_kernel_unsupported", None)
    if unsupported is not None and unsupported(_weight(1, 1, 1, "cuda")):
        pytest.skip(reason = "Triton cannot compile FP8 for this card (CUDA before sm89)")


def _weight(E, M, N, device):
    return torch.zeros(E, M, N, device=device).to(torch.float8_e4m3fn)


@pytest.mark.parametrize("M,N", [(2048, 2048), (4096, 4096), (1088, 1088)])
def test_per_tensor_expert_scale_declines_instead_of_failing_to_compile(M, N, monkeypatch):
    import sys
    import types

    def _no_kernel(*a, **k):
        raise AssertionError("an oversized tile reached the Triton kernel")

    fp8 = types.ModuleType("unsloth.kernels.fp8")
    fp8.weight_dequant_block = _no_kernel
    fp8._fp8_kernel_unsupported = lambda *a, **k: False
    kernels = types.ModuleType("unsloth.kernels")
    kernels.fp8 = fp8
    root = types.ModuleType("unsloth")
    root.kernels = kernels
    monkeypatch.setitem(sys.modules, "unsloth", root)
    monkeypatch.setitem(sys.modules, "unsloth.kernels", kernels)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.fp8", fp8)
    # Admit CPU past the device guard: the tile limit must decline.
    monkeypatch.setattr(F, "_TRITON_DEQUANT_DEVICES", (*F._TRITON_DEQUANT_DEVICES, "cpu"))
    limit_calls = []
    real_limit = F._triton_max_tensor_numel
    monkeypatch.setattr(F, "_triton_max_tensor_numel", lambda: limit_calls.append(1) or real_limit())
    limit = real_limit()
    assert M * N > limit
    w = _weight(2, M, N, "cpu")
    s = torch.ones(2, 1, 1)
    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.bfloat16) is None, (
        f"a {M}x{N} tile exceeds Triton's {limit} element limit but the Triton "
        f"path still claimed it"
    )
    if M & (M - 1) == 0:  # 1088 is declined earlier, by the power-of-two rule
        assert limit_calls, "declined before the tile limit was checked"


@requires_cuda
def test_a_tile_exactly_at_the_limit_is_still_taken():
    _needs_the_triton_kernel()
    M = N = 1024
    torch.manual_seed(0)
    w = (torch.randn(2, M, N, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    s = torch.full((2, 1, 1), 0.05, device="cuda", dtype=torch.float32)
    assert M * N == F._TRITON_MAX_TENSOR_NUMEL
    out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert out is not None, "a legal tile exactly at Triton's limit was declined"
    assert torch.allclose(out, w.to(torch.float32) * 0.05, rtol=1e-6, atol=1e-8)


def test_the_limit_matches_tritons_own():
    triton_language = pytest.importorskip("triton.language")
    theirs = getattr(triton_language, "TRITON_MAX_TENSOR_NUMEL", None)
    # Without a GPU, unsloth stubs Triton, so attributes may be non-None placeholders.
    if type(theirs) is not int:
        pytest.skip("Triton is stubbed or does not export TRITON_MAX_TENSOR_NUMEL")
    assert F._triton_max_tensor_numel() == theirs


def test_the_fallback_is_used_when_triton_cannot_be_read(monkeypatch):
    monkeypatch.setattr(F, "_TRITON_MAX_TENSOR_NUMEL_RESOLVED", None)

    real_import_module = importlib.import_module

    def _no_triton(name, *args, **kwargs):
        if name.startswith("triton"):
            raise ImportError("no triton here")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _no_triton)
    assert F._triton_max_tensor_numel() == F._TRITON_MAX_TENSOR_NUMEL == 2 ** 20


@requires_cuda
@pytest.mark.parametrize("block", [128, 256, 512, 1024])
def test_block_scales_still_take_the_triton_path(block):
    _needs_the_triton_kernel()
    M = N = 2048
    torch.manual_seed(0)
    w = (torch.randn(2, M, N, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    s = torch.rand(2, M // block, N // block, device="cuda") * 0.1 + 0.01
    assert block * block <= F._TRITON_MAX_TENSOR_NUMEL

    out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert out is not None, (
        f"a {block}-element block scale no longer reaches the Triton path"
    )
    vec = F._dequantize_full_expert_weights_vectorized(w, s, torch.float32)
    assert torch.allclose(out, vec, rtol=1e-5, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("M,N", [(4096, 4096), (2048, 4096)])
def test_caller_falls_back_and_returns_correct_values(M, N):
    torch.manual_seed(0)
    E = 2
    ref_hi = (torch.randn(E, M, N, device="cuda") * 0.1)
    w = ref_hi.to(torch.float8_e4m3fn)
    s = torch.full((E, 1, 1), 0.05, device="cuda", dtype=torch.float32)

    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.bfloat16) is None

    out = F._dequantize_full_expert_weights(w, s, torch.bfloat16)
    assert out is not None, "no path answered a per-expert per-tensor FP8 scale"
    assert tuple(out.shape) == (E, M, N) and out.dtype == torch.bfloat16
    # The fallback rounds once in the target dtype: compare at bfloat16 resolution.
    expected = w.to(torch.float32) * s.to(torch.float32)
    assert torch.allclose(out.to(torch.float32), expected, rtol=8e-3, atol=1e-8), (
        f"max abs error {(out.to(torch.float32) - expected).abs().max().item()}"
    )


@requires_cuda
def test_finer_scales_still_go_through_triton_and_agree():
    _needs_the_triton_kernel()
    torch.manual_seed(0)
    E, M, N, block = 2, 1024, 1024, 128
    w = (torch.randn(E, M, N, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    s = torch.rand(E, M // block, N // block, device="cuda") * 0.1 + 0.01

    triton_out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert triton_out is not None, (
        "a 128-block scale no longer reaches the Triton path; the guard narrowed it"
    )
    vec_out = F._dequantize_full_expert_weights_vectorized(w, s, torch.float32)
    assert torch.allclose(triton_out, vec_out, rtol=1e-5, atol=1e-6)


def test_a_per_expert_scalar_scale_is_broadcast_not_materialized(monkeypatch):
    E, M, N = 4, 256, 512
    w = torch.zeros(E, M, N).to(torch.float8_e4m3fn)
    s = torch.full((E, 1, 1), 0.05)

    calls = []
    real = torch.Tensor.repeat_interleave
    monkeypatch.setattr(
        torch.Tensor, "repeat_interleave",
        lambda self, *a, **k: (calls.append(tuple(self.shape)), real(self, *a, **k))[1],
    )
    out = F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)

    assert out is not None and tuple(out.shape) == (E, M, N)
    assert not calls, (
        f"the (E, 1, 1) scale was expanded via repeat_interleave{calls}; it "
        f"broadcasts over (E, M, N) on its own"
    )


@requires_cuda
def test_broadcast_and_expansion_agree_exactly():
    torch.manual_seed(0)
    E, M, N = 4, 256, 512
    w = (torch.randn(E, M, N, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    s = (torch.rand(E, 1, 1, device="cuda") * 0.1 + 0.01)

    got = F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)
    expanded = (
        s.to(torch.bfloat16)
        .repeat_interleave(M, dim=1)[:, :M, :]
        .repeat_interleave(N, dim=2)[:, :, :N]
    )
    assert torch.equal(got, w.to(torch.bfloat16) * expanded)
