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

"""Row-tiled NVFP4 / MXFP4 expert packing must give the same bytes as the one-pass conversion it replaced."""
import pytest
import torch

import unsloth_zoo.packed_experts as pe


def _ref_nvfp4(rows, chunk_experts, method):
    # The previous one-pass body.
    method = pe.nvfp4_weight_quant_method(method)
    top = pe._E4M3_MAX_4OVER6 if method == "4over6" else pe._E4M3_MAX
    E, N, K = rows.shape
    codes = torch.empty((E, N, K // 2), dtype = torch.uint8)
    scales = torch.empty((E, N, K // pe.NVFP4_GROUP), dtype = torch.float8_e4m3fn)
    glob = torch.empty((E, 1), dtype = torch.float32)
    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        w = rows[e0:e1].to(torch.float32)
        amax = w.abs().amax(dim = (1, 2))
        g = torch.where(amax > 0, (top * pe._E2M1_MAX) / amax, torch.ones_like(amax)).clamp(max = 2.0 ** 127)
        blocks = w.view(e1 - e0, N, K // pe.NVFP4_GROUP, pe.NVFP4_GROUP)
        q, s = pe._nvfp4_pick_scales(blocks, blocks.abs().amax(dim = -1), g[:, None, None], method)
        codes[e0:e1] = pe._pack_nibbles(q.reshape(e1 - e0, N, K))
        scales[e0:e1] = s
        glob[e0:e1, 0] = g
    return codes, scales, glob


def _ref_mxfp4(rows, chunk_experts, method):
    method = pe.mxfp4_weight_quant_method(method)
    E, N, K = rows.shape
    G = K // pe.MX_GROUP
    blocks = torch.empty((E, N, G, 16), dtype = torch.uint8)
    scales = torch.empty((E, N, G), dtype = torch.uint8)
    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        w = rows[e0:e1].to(torch.float32).view(e1 - e0, N, G, pe.MX_GROUP)
        q, e = pe._mxfp4_pick_exponents(w, method)
        blocks[e0:e1] = pe._pack_nibbles(q)
        scales[e0:e1] = (e + 127).to(torch.uint8)
    return blocks, scales


def _stack(dtype, transposed, E = 5, N = 13, K = 64, seed = 0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(E, N, K, generator = g) * torch.logspace(-3, 2, K)[None, None, :]
    w[1].zero_()                      # zero expert
    w[2, 3, :32] = 0                  # zero blocks inside a live expert
    w[-1, -1, -1] = -1024.0           # largest value in the last row of the last expert
    w[3] *= 1e-30                     # tiny amax, global scale clamp
    w = w.to(dtype)
    if transposed:
        w = w.transpose(1, 2).contiguous().transpose(1, 2)   # same values, (E, N, K) view of an (E, K, N) stack
    return w


# budgets: one row per tile (minimum), a few rows, uneven tiles, and the default (one pass)
BUDGETS = [1, 2 * 64 * 3, 2 * 64 * 5, None]


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("method", ["max6", "4over6"])
def test_nvfp4_row_tiles_bitwise(monkeypatch, method, dtype, transposed, budget):
    if budget is not None:
        monkeypatch.setattr(pe, "_EXPERT_TILE_ELEMS", budget)
    x = _stack(dtype, transposed)
    codes, scales, glob = _ref_nvfp4(x, 2, method)    # E = 5, chunk 2: ragged last batch
    out = pe.quantize_experts_nvfp4(x, dtype, transposed = transposed, chunk_experts = 2, method = method)
    assert torch.equal(out.data, codes)
    assert torch.equal(out.packed_scales.view(torch.uint8), scales.view(torch.uint8))
    assert torch.equal(out.packed_global.view(torch.int32), glob.view(torch.int32))
    assert out.packed_transposed == transposed and out.packed_dtype == dtype
    assert tuple(out.shape) == tuple(pe.quantize_experts_nvfp4(x, dtype, transposed = transposed, method = method).shape)


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("method", ["rtn", "mse"])
def test_mxfp4_row_tiles_bitwise(monkeypatch, method, dtype, transposed, budget):
    if budget is not None:
        monkeypatch.setattr(pe, "_EXPERT_TILE_ELEMS", budget)
    x = _stack(dtype, transposed)
    blocks, scales = _ref_mxfp4(x, 2, method)
    out = pe.quantize_experts_mxfp4(x, dtype, transposed = transposed, chunk_experts = 2, method = method)
    assert torch.equal(out.data, blocks)
    assert torch.equal(out.mxfp4_scales, scales)
    assert out.mxfp4_transposed == transposed and out.mxfp4_dtype == dtype


def test_row_step_bounds_tile():
    assert pe._expert_row_step(8, 4096) == (1 << 25) // (8 * 4096)
    assert pe._expert_row_step(8, 1 << 30) == 1
