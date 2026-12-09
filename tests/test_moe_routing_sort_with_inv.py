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

"""Regression & parity tests for fused inverse permutation in Triton MoE routing sort
and zero-scatter consumption by weighted_unpermute."""

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_routing_triton as mr
from unsloth_zoo.temporary_patches import moe_triton_kernels as mk


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required for Triton MoE routing")
@pytest.mark.parametrize("T,E,top_k", [(16, 8, 2), (128, 64, 8), (512, 64, 8), (1024, 128, 8)])
def test_routing_sort_with_inv_matches_scatter_and_skips_scatter(T, E, top_k, monkeypatch):
    """Covers both single-block (N <= 2048) and multi-block (N > 2048) Triton routing kernels."""
    torch.manual_seed(0)
    ids = torch.randint(0, E, (T, top_k), device = "cuda", dtype = torch.int64)
    c_ref, s_ref, o_ref = mr.moe_routing_sort(ids, E)
    c_new, s_new, o_new, inv_new = mr.moe_routing_sort_with_inv(ids, E)

    assert torch.equal(c_new, c_ref)
    assert torch.equal(s_new, s_ref)
    assert torch.equal(o_new, o_ref)

    expected_inv = torch.empty_like(s_ref)
    expected_inv.scatter_(0, s_ref, torch.arange(s_ref.numel(), device = "cuda", dtype = s_ref.dtype))
    assert torch.equal(inv_new, expected_inv)
    assert torch.equal(inv_new[s_new], torch.arange(s_new.numel(), device = "cuda", dtype = s_new.dtype))

    N, H = T * top_k, 256
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    y = torch.randn(N, H, device = "cuda", dtype = dtype, requires_grad = True)
    w = torch.softmax(torch.randn(T, top_k, device = "cuda", dtype = dtype), dim = -1).reshape(-1).requires_grad_(True)
    dout = torch.randn(T, H, device = "cuda", dtype = dtype)

    out_ref = mk.weighted_unpermute(y, s_ref, w, T, top_k)
    gy_ref, gw_ref = torch.autograd.grad(out_ref, (y, w), dout)

    scatter_calls = [0]
    orig_scatter = torch.Tensor.scatter_

    def _spy_scatter(self, *args, **kwargs):
        scatter_calls[0] += 1
        return orig_scatter(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "scatter_", _spy_scatter)
    out_new = mk.weighted_unpermute(y, s_new, w, T, top_k, inv = inv_new)
    assert scatter_calls[0] == 0, f"Expected 0 scatter_ calls with inv provided, got {scatter_calls[0]}"
    gy_new, gw_new = torch.autograd.grad(out_new, (y, w), dout)

    assert torch.equal(out_new, out_ref)
    assert torch.equal(gy_new, gy_ref)
    assert torch.equal(gw_new, gw_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required")
def test_routing_sort_with_inv_fallback_kill_switch_and_create_graph(monkeypatch):
    """Malformed inv safely falls back; kill-switch disables fused inv; create_graph eager replay stays valid."""
    torch.manual_seed(1)
    T, E, top_k, H = 32, 8, 2, 64
    N = T * top_k
    ids = torch.randint(0, E, (T, top_k), device = "cuda", dtype = torch.int64)

    monkeypatch.setattr(mr, "_INV_ENABLED", False)
    _, s, _, inv = mr.moe_routing_sort_with_inv(ids, E)
    assert torch.equal(inv[s], torch.arange(N, device = "cuda", dtype = s.dtype))

    y = torch.randn(N, H, device = "cuda", dtype = torch.float32, requires_grad = True)
    w = torch.randn(N, device = "cuda", dtype = torch.float32, requires_grad = True)
    out_ref = mk.weighted_unpermute(y, s, w, T, top_k)
    out_wrong_len = mk.weighted_unpermute(y, s, w, T, top_k, inv = inv[:-1])
    out_cpu_inv = mk.weighted_unpermute(y, s, w, T, top_k, inv = inv.cpu())
    assert torch.equal(out_wrong_len, out_ref)
    assert torch.equal(out_cpu_inv, out_ref)

    out_ho = mk.weighted_unpermute(y, s, w, T, top_k, inv = inv)
    gy, gw = torch.autograd.grad(out_ho.sum(), (y, w), create_graph = True)
    assert gy.requires_grad and gw.requires_grad
