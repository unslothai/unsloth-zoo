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

"""The Triton MoE forward returns the activation dtype. Under CUDA autocast `sum` runs in float32, so the
top-k combine returned float32 and every later layer of a bf16 model ran on a float32 residual stream
(Qwen4: each compiled function compiled twice, once per dtype)."""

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
        # CPU stand-in for CUDA autocast, whose `sum` returns float32 for bf16 input.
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
    # The premise: if this stops holding, the cast above is a no-op, not wrong.
    x = torch.randn(4, 2, 8, device = "cuda", dtype = torch.bfloat16)
    with torch.autocast("cuda", dtype = torch.bfloat16):
        assert x.sum(dim = 1).dtype == torch.float32


def test_gate_up_lora_runs_in_the_compute_dtype(monkeypatch):
    """float32 X into bf16 experts computes in bf16: the gate_up LoRA must hand torch._grouped_mm bf16 operands,
    since compiled code cannot take the eager float32 fallback (Qwen4 decoder layers lost block compile)."""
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
