# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils
from unsloth_zoo.temporary_patches.moe_utils import forward_triton_grouped_gemm

import test_moe_triton_down_lora_roworder as roworder


def _bf16_setup(monkeypatch, autocast_sum):
    experts, first, second, scaling, X, top_k_index, top_k_weights = roworder._setup(monkeypatch)
    experts.gate_up_proj.data = experts.gate_up_proj.data.bfloat16()
    experts.down_proj.data = experts.down_proj.data.bfloat16()
    if autocast_sum:
        # CPU stand-in for CUDA autocast, whose `sum` returns float32 for bf16.
        real_sum = torch.Tensor.sum
        monkeypatch.setattr(torch.Tensor, "sum", lambda self, *a, **k: real_sum(self.float(), *a, **k))
    return experts, X.bfloat16(), top_k_index, top_k_weights


@pytest.mark.parametrize("autocast_sum", [False, True])
def test_triton_moe_returns_activation_dtype(monkeypatch, autocast_sum):
    experts, X, top_k_index, top_k_weights = _bf16_setup(monkeypatch, autocast_sum)
    out = forward_triton_grouped_gemm(experts, X, top_k_index, top_k_weights)
    assert out.dtype == torch.bfloat16
    monkeypatch.undo()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA autocast")
def test_cuda_autocast_sum_is_float32():
    x = torch.randn(4, 2, 8, device = "cuda", dtype = torch.bfloat16)
    with torch.autocast("cuda", dtype = torch.bfloat16):
        assert x.sum(dim = 1).dtype == torch.float32


def test_gate_up_lora_runs_in_the_compute_dtype(monkeypatch):
    """Compiled code cannot take the eager float32 fallback."""
    experts, first, second, scaling, X, top_k_index, top_k_weights = roworder._setup(monkeypatch)
    experts.gate_up_proj.data = experts.gate_up_proj.data.bfloat16()
    experts.down_proj.data = experts.down_proj.data.bfloat16()
    hidden, rank = experts.gate_up_proj.shape[-1], first.shape[-1]
    up_first = torch.randn(experts.num_experts, hidden, rank)
    up_second = torch.randn(experts.num_experts, rank, experts.gate_up_proj.shape[1])
    experts._unsloth_lora_gate_up_proj = (up_first, up_second, scaling)
    seen = []
    real = moe_utils.native_moe_grouped_mm

    def spy(inputs, weight, offsets):
        seen.append((inputs.dtype, weight.dtype))
        return real(inputs, weight, offsets)

    monkeypatch.setattr(moe_utils, "native_moe_grouped_mm", spy)
    assert moe_utils._triton_moe_compute_dtype(experts, X) == torch.bfloat16
    out = forward_triton_grouped_gemm(experts, X, top_k_index, top_k_weights)
    assert seen, "the gate_up LoRA did not run"
    assert all(pair == (torch.bfloat16, torch.bfloat16) for pair in seen), seen
    assert torch.isfinite(out.float()).all()
