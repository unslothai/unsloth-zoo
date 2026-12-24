# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""``mxfp4_transposed`` names the logical shape of a packed MXFP4 stack, not its bytes: a stack that carries
(experts, out, in) takes the fused kernel like one that carries (experts, in, out)."""

from types import SimpleNamespace

import pytest
import torch

import unsloth_zoo.mxfp4_stacked_experts as mse
from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam, mxfp4_dequantize_torch


def _stack(transposed, device = "cpu"):
    g = torch.Generator().manual_seed(0)
    blocks = torch.randint(0, 256, (8, 96, 4, 16), dtype = torch.uint8, generator = g).to(device)
    scales = torch.randint(118, 128, (8, 96, 4), dtype = torch.uint8, generator = g).to(device)
    return Mxfp4ExpertParam(blocks, mxfp4_scales = scales, mxfp4_transposed = transposed)


@pytest.mark.parametrize("transposed", [True, False])
def test_the_fused_kernel_is_picked(monkeypatch, transposed):
    monkeypatch.setattr(mse, "mxfp4_gemm_available", lambda device, dtype: True)
    monkeypatch.setattr(mse, "mxfp4_grouped_gemv_available", lambda device, dtype: True)
    rows = SimpleNamespace(is_cuda = True, device = torch.device("cuda", 0), dtype = torch.bfloat16, shape = (64, 128))
    assert mse._fused(rows, _stack(transposed))
    assert mse._fused_fallback_ok(rows, _stack(transposed))


@pytest.mark.parametrize("fused", ["1", "0"])
@pytest.mark.parametrize("transposed", [True, False])
def test_output_and_input_gradient_match_the_dense_weight(monkeypatch, transposed, fused):
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", fused)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    param = _stack(transposed, device)
    counts = torch.tensor([5, 0, 19, 8, 0, 1, 24, 7], device = device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    x = torch.randn(64, 128, device = device, dtype = dtype, requires_grad = True)
    grad = torch.randn(64, 96, device = device, dtype = dtype)
    out = mse.mxfp4_grouped_linear(x, param, counts)
    out.backward(grad)
    weight = mxfp4_dequantize_torch(param.data, param.mxfp4_scales, dtype = torch.float32)
    weight = weight[torch.repeat_interleave(torch.arange(8, device = device), counts)]
    want = torch.einsum("mk,mnk->mn", x.detach().float(), weight)
    want_grad = torch.einsum("mn,mnk->mk", grad.float(), weight)
    for got, ref in ((out, want), (x.grad, want_grad)):
        torch.testing.assert_close(got.float(), ref, rtol = 2e-2, atol = 2e-2 * ref.abs().max().item())
