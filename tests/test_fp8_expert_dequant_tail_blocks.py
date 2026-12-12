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
"""FP8 expert stacks whose last block is partial dequantize at the declared block size.

The scale grid counts partial tiles, so dividing an extent by it infers the wrong block (192 rows in two
128-row blocks infer 96): the Triton route then asked tl.arange for a 96-wide tile (refused, the forward
raised), and a one-column grid ((ceil(M/128), 1)) was read as per-sub-projection scales split at M / p rows.
"""

import sys
import types

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils_fp8 as F

BLOCK = (128, 128)


@pytest.fixture
def triton_route(monkeypatch):
    """Stand in for unsloth.kernels.fp8.weight_dequant_block with the kernel's own indexing (scale read at
    pid_m * cdiv(N, B) + pid_n, tile edges masked) and tl.arange's power-of-two rule, so the route runs on CPU."""
    calls = []

    def weight_dequant_block(x, s, block_size = 128, dtype = torch.bfloat16):
        if block_size <= 0 or block_size & (block_size - 1):
            raise ValueError("arange's range must be a power of 2")
        M, N = x.shape
        n = -(-N // block_size)
        rows = torch.arange(M) // block_size
        cols = torch.arange(N) // block_size
        flat = s.contiguous().view(-1).to(torch.float64)
        scale = flat[rows[:, None] * n + cols[None, :]]
        calls.append((tuple(x.shape), block_size))
        return (x.to(torch.float64) * scale).to(dtype)

    fp8 = types.ModuleType("unsloth.kernels.fp8")
    fp8.weight_dequant_block = weight_dequant_block
    fp8._fp8_kernel_unsupported = lambda tensor: False
    kernels = types.ModuleType("unsloth.kernels")
    kernels.fp8 = fp8
    root = types.ModuleType("unsloth")
    root.kernels = kernels
    monkeypatch.setitem(sys.modules, "unsloth", root)
    monkeypatch.setitem(sys.modules, "unsloth.kernels", kernels)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.fp8", fp8)
    return calls


def _case(E, M, N, block = BLOCK, tag = True, device = "cpu"):
    torch.manual_seed(0)
    w = torch.randint(-4, 5, (E, M, N)).float().to(torch.float8_e4m3fn).to(device)  # exactly representable
    p, q = -(-M // block[0]), -(-N // block[1])
    # Neighbouring blocks get distinct power-of-two scales, so a misplaced block edge cannot match by chance.
    s = (2.0 ** (torch.arange(E * p * q) % 5 - 2).float().reshape(E, p, q)).to(device)
    ref = (
        w.double()
        * s.double().repeat_interleave(block[0], 1)[:, :M].repeat_interleave(block[1], 2)[:, :, :N]
    )
    if tag:
        F._try_attach_block_size(w, list(block))
        F._try_attach_block_size(s, list(block))
    return w, s, ref


TAIL_SHAPES = [(192, 192), (160, 64), (256, 225), (128, 160), (200, 200)]


@pytest.mark.parametrize("M, N", TAIL_SHAPES)
def test_triton_route_uses_the_declared_block_for_partial_tiles(triton_route, M, N):
    w, s, ref = _case(2, M, N)
    out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert out is not None, "a declared 128 x 128 grid fell off the Triton route"
    assert {b for _, b in triton_route} == {128}
    assert torch.equal(out.double(), ref), int((out.double() != ref).sum())


@pytest.mark.parametrize("M, N", TAIL_SHAPES)
def test_public_entry_matches_the_reference_for_partial_tiles(triton_route, M, N):
    w, s, ref = _case(2, M, N)
    out = F._dequantize_full_expert_weights(w, s, torch.float32)
    assert out is not None and torch.equal(out.double(), ref), int((out.double() != ref).sum())


@pytest.mark.parametrize("M, N", [(160, 64), (192, 96), (130, 128)])
def test_flattened_one_column_grid_keeps_the_declared_row_blocks(triton_route, M, N):
    # (E * ceil(M / 128), 1) scales reach the per-expert slice path; the first scale covers 128 rows, not M / p.
    E = 2
    w, s, ref = _case(E, M, N)
    flat = s.reshape(-1, s.shape[-1]).contiguous()
    F._try_attach_block_size(flat, list(BLOCK))
    out = F._dequantize_full_expert_weights(w, flat, torch.float32)
    assert out is not None and torch.equal(out.double(), ref), int((out.double() != ref).sum())


def test_untagged_per_sub_projection_scales_keep_their_split():
    # Two scalar scales for a stacked gate + up weight, no block tag: still split at M / 2.
    torch.manual_seed(0)
    w = torch.randint(-4, 5, (160, 64)).float().to(torch.float8_e4m3fn)
    s = torch.tensor([[0.5], [2.0]])
    out = F._dequantize_expert_slice(w, s, torch.float32)
    ref = w.float() * s.repeat_interleave(80, 0)
    assert torch.equal(out, ref)


def test_untagged_non_power_of_two_tile_declines_instead_of_raising(triton_route):
    # Without a tag the edges are unknown; a 96-wide inferred tile must not reach tl.arange.
    w, s, _ = _case(2, 192, 192, tag = False)
    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.float32) is None
    assert triton_route == []
    out = F._dequantize_full_expert_weights(w, s, torch.float32)
    inferred = w.double() * s.double().repeat_interleave(96, 1).repeat_interleave(96, 2)
    assert torch.equal(out.double(), inferred)


def test_aligned_stack_keeps_one_flattened_launch(triton_route):
    w, s, ref = _case(3, 256, 384)
    out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert torch.equal(out.double(), ref)
    assert triton_route == [((3 * 256, 384), 128)]


def test_column_tail_keeps_one_flattened_launch(triton_route):
    # Row edges coincide with block edges, so the flattened (E * M, N) launch still indexes the right scale row.
    w, s, ref = _case(3, 256, 225)
    out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert torch.equal(out.double(), ref)
    assert triton_route == [((3 * 256, 225), 128)]


def test_a_tag_that_does_not_explain_the_grid_keeps_the_inferred_block(triton_route):
    # 64 x 64 scales on a stack tagged 128 x 128: the grid wins, as before.
    w, s, ref = _case(2, 256, 256, block = (64, 64), tag = False)
    F._try_attach_block_size(w, list(BLOCK))
    out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert torch.equal(out.double(), ref)
    assert {b for _, b in triton_route} == {64}


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


@requires_cuda
@pytest.mark.parametrize("M, N", TAIL_SHAPES + [(256, 256), (1408, 2048), (1600, 2048)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_real_kernel_matches_the_reference(M, N, dtype):
    try:
        from unsloth.kernels.fp8 import _fp8_kernel_unsupported, weight_dequant_block  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(reason = f"needs unsloth installed for its Triton FP8 kernel ({type(e).__name__}: {e})")
    w, s, ref = _case(4, M, N, device = "cuda")
    if _fp8_kernel_unsupported(w):
        pytest.skip(reason = "fp8e4nv Triton needs sm89+ CUDA or a supported ROCm arch")
    out = F._dequantize_full_expert_weights_unsloth(w, s, dtype)
    assert out is not None, "the Triton route declined a declared 128 x 128 grid"
    assert torch.equal(out, ref.to(dtype)), int((out.double() != ref.to(dtype).double()).sum())
    assert torch.equal(F._dequantize_full_expert_weights(w, s, dtype), ref.to(dtype))
