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
"""FP8 expert stacks whose last block is partial dequantize at the declared block size, not extent / grid."""

import sys
import types

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils_fp8 as F

BLOCK = (128, 128)


@pytest.fixture
def triton_route(monkeypatch):
    """CPU stand-in for weight_dequant_block: the kernel's scale indexing and tl.arange's power-of-two rule."""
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
    # The stand-in runs on CPU tensors; the real kernel is GPU only, so CPU is admitted for this fixture alone.
    monkeypatch.setattr(F, "_TRITON_DEQUANT_DEVICES", (*F._TRITON_DEQUANT_DEVICES, "cpu"))
    return calls


def _case(E, M, N, block = BLOCK, tag = True, device = "cpu"):
    torch.manual_seed(0)
    w = torch.randint(-4, 5, (E, M, N)).float().to(torch.float8_e4m3fn).to(device)  # exactly representable
    p, q = -(-M // block[0]), -(-N // block[1])
    # Distinct neighbouring scales: a misplaced block edge cannot match by chance.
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
    # The first scale covers 128 rows, not M / p.
    E = 2
    w, s, ref = _case(E, M, N)
    flat = s.reshape(-1, s.shape[-1]).contiguous()
    F._try_attach_block_size(flat, list(BLOCK))
    out = F._dequantize_full_expert_weights(w, flat, torch.float32)
    assert out is not None and torch.equal(out.double(), ref), int((out.double() != ref).sum())


def test_untagged_per_sub_projection_scales_keep_their_split():
    torch.manual_seed(0)
    w = torch.randint(-4, 5, (160, 64)).float().to(torch.float8_e4m3fn)
    s = torch.tensor([[0.5], [2.0]])
    out = F._dequantize_expert_slice(w, s, torch.float32)
    ref = w.float() * s.repeat_interleave(80, 0)
    assert torch.equal(out, ref)


def test_untagged_non_power_of_two_tile_declines_instead_of_raising(triton_route):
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
    w, s, ref = _case(3, 256, 225)
    out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert torch.equal(out.double(), ref)
    assert triton_route == [((3 * 256, 225), 128)]


def test_a_tag_that_does_not_explain_the_grid_keeps_the_inferred_block(triton_route):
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


def test_cpu_weights_never_reach_the_gpu_kernel(monkeypatch):
    # Triton has no CPU driver: a tagged, aligned CPU stack must take the vectorized path, not launch the kernel.
    def gpu_only(*args, **kwargs):
        raise RuntimeError("0 active drivers ([]). There should only be one.")

    fp8 = types.ModuleType("unsloth.kernels.fp8")
    fp8.weight_dequant_block = gpu_only
    fp8._fp8_kernel_unsupported = lambda tensor: False
    kernels = types.ModuleType("unsloth.kernels")
    kernels.fp8 = fp8
    root = types.ModuleType("unsloth")
    root.kernels = kernels
    monkeypatch.setitem(sys.modules, "unsloth", root)
    monkeypatch.setitem(sys.modules, "unsloth.kernels", kernels)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.fp8", fp8)
    assert "cpu" not in F._TRITON_DEQUANT_DEVICES
    w, s, ref = _case(2, 256, 192)
    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.float32) is None
    out = F._dequantize_full_expert_weights(w, s, torch.float32)
    assert torch.equal(out.double(), ref)


@pytest.mark.parametrize("grid_block, stale_tag", [((64, 64), (128, 128)), ((128, 128), (64, 64))])
def test_vectorized_path_ignores_a_tag_that_does_not_explain_the_grid(grid_block, stale_tag):
    # CPU stacks and archs the Triton kernel declines dequantize here; a stale tag must not misplace the scales.
    w, s, ref = _case(2, 256, 256, block = grid_block, tag = False)
    F._try_attach_block_size(w, list(stale_tag))
    F._try_attach_block_size(s, list(stale_tag))
    out = F._dequantize_full_expert_weights_vectorized(w, s, torch.float32)
    assert torch.equal(out.double(), ref), int((out.double() != ref).sum())


def _floored_gate_up(E, M, N, tag):
    # Fused gate_up of independently quantized halves (one declared row tile each): one scale row per half.
    torch.manual_seed(0)
    w = torch.randint(-4, 5, (E, M, N)).float().to(torch.float8_e4m3fn)
    q = -(-N // tag[1])
    s = 2.0 ** (torch.arange(E * 2 * q) % 5 - 2).float().reshape(E, 2, q)
    ref = w.double() * s.double().repeat_interleave(M // 2, 1).repeat_interleave(tag[1], 2)[:, :, :N]
    F._try_attach_block_size(w, list(tag))
    F._try_attach_block_size(s, list(tag))
    return w, s, ref


def test_fused_gate_up_floor_scales_each_half():
    w, s, ref = _floored_gate_up(2, 128, 192, BLOCK)
    assert F._expert_scale_block(w, s, 128, 192, 2, 2, vectorized = True) == (128, 128, 128)
    assert F._expert_scale_block(w, s, 128, 192, 2, 2) == (64, 96, None)  # Triton keeps the merge base's inference
    assert torch.equal(F._dequantize_full_expert_weights_vectorized(w, s, torch.float32).double(), ref)


def test_a_half_stale_tag_is_discarded_whole():
    # 127 x 128 on a 64 x 64 grid with a (96, 128) tag: rows fit two tiles but columns do not; keep the grid.
    w, s, ref = _case(2, 127, 128, block = (64, 64), tag = False)
    F._try_attach_block_size(w, [96, 128])
    F._try_attach_block_size(s, [96, 128])
    assert F._expert_scale_block(w, s, 127, 128, 2, 2, vectorized = True) == (64, 64, None)
    assert torch.equal(F._dequantize_full_expert_weights_vectorized(w, s, torch.float32).double(), ref)


def test_fused_gate_up_floor_keeps_the_merge_base_triton_eligibility(triton_route):
    # (2, 128, 96), tag (128, 64), (2, 2) grid: base inferred (64, 48), not square -> vectorized (scales may train).
    w, s, ref = _floored_gate_up(2, 128, 96, (128, 64))
    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.float32) is None
    assert triton_route == []
    assert torch.equal(F._dequantize_full_expert_weights(w, s, torch.float32).double(), ref)


def test_fused_gate_up_floor_single_column_tile_keeps_the_merge_base_triton_route(triton_route):
    # unsloth's Mistral converter: (2, 128, 64) bank, (2, 2, 1) grid, (128, 128) tag -> 64 x 64 tiles, one per half.
    w, s, ref = _floored_gate_up(2, 128, 64, BLOCK)
    out = F._dequantize_full_expert_weights_unsloth(w, s, torch.float32)
    assert {b for _, b in triton_route} == {64}
    assert torch.equal(out.double(), ref)
    assert torch.equal(F._dequantize_full_expert_weights_vectorized(w, s, torch.float32).double(), ref)


def test_trainable_fp8_bank_backward_across_chunks(monkeypatch):
    # FP8Experts weights are float Parameters (requires_grad): chunk slices must not send FP8 grads back.
    w, s, ref = _case(4, 256, 256)
    monkeypatch.setattr(F, "_VECTORIZED_DEQUANT_CHUNK_BYTES", 1)  # one expert per chunk
    w = torch.nn.Parameter(w)
    s = torch.nn.Parameter(s)
    out = F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)
    out.float().sum().backward()
    assert s.grad is not None and s.grad.abs().sum() > 0

def test_frozen_bank_decodes_alike_with_and_without_grad_mode():
    # Reentrant checkpointing: a no_grad forward and the grad-mode replay must decode the same weights.
    w, s, _ = _case(2, 256, 256)
    s = torch.nn.Parameter(s * 1.0038)
    with torch.no_grad():
        a = F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)
    b = F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)
    assert torch.equal(a, b.detach())


def _concatenated_halves(E, half, N, tag):
    # unsloth's Mistral converter: gate and up quantized alone at `tag`, then weights and scales concatenated.
    torch.manual_seed(0)
    w = torch.randint(-4, 5, (E, 2 * half, N)).float().to(torch.float8_e4m3fn)
    ph, q = -(-half // tag[0]), -(-N // tag[1])
    s = 2.0 ** (torch.arange(E * 2 * ph * q) % 5 - 2).float().reshape(E, 2 * ph, q)

    def expand(part):
        return part.double().repeat_interleave(tag[0], 1)[:, :half].repeat_interleave(tag[1], 2)[:, :, :N]

    ref = w.double() * torch.cat((expand(s[:, :ph]), expand(s[:, ph:])), dim = 1)
    F._try_attach_block_size(w, list(tag))
    F._try_attach_block_size(s, list(tag))
    return w, s, ref


@pytest.mark.parametrize("half, N", [(192, 192), (320, 256), (64, 192)])
def test_concatenated_halves_decode_per_half(half, N):
    # 2 x 192 rows on a 4-row grid: a whole-bank 128-row tile predicts 3, so only the per-half layout explains it.
    w, s, ref = _concatenated_halves(2, half, N, BLOCK)
    assert torch.equal(F._dequantize_full_expert_weights_vectorized(w, s, torch.float32).double(), ref)
    assert torch.equal(F._dequantize_full_expert_weights(w, s, torch.float32).double(), ref)


def test_a_row_mismatch_keeps_the_declared_column_tile():
    # The merge base kept the 128-column tile here; inferring 96 from the grid moved the column boundary.
    # 4 scale rows over 384 rows = two 192-row halves of 2 tiles each, so the declared tile stands.
    w = torch.ones(2, 384, 192).to(torch.float8_e4m3fn)
    s = torch.tensor([1.0, 4.0]).repeat(2, 4, 1)  # 4 rows: not a whole-bank 128-row grid
    F._try_attach_block_size(w, [128, 128])
    F._try_attach_block_size(s, [128, 128])
    out = F._dequantize_full_expert_weights_vectorized(w, s, torch.float32)
    ref = torch.tensor([1.0, 4.0]).repeat_interleave(128)[:192].expand(2, 384, 192)
    assert torch.equal(out, ref), int((out != ref).sum())


def test_triton_declines_a_square_tile_that_disagrees_with_the_halves(triton_route):
    # 2 x 128 rows with a (96, 96) tag: the kernel would infer 64 x 64 tiles; per half, rows 96..127 take scale row 1.
    w, s, ref = _concatenated_halves(2, 128, 128, (96, 96))
    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.float32) is None
    assert triton_route == []
    assert torch.equal(F._dequantize_full_expert_weights(w, s, torch.float32).double(), ref)


def test_trainable_fp8_bank_weight_grad_across_chunks(monkeypatch):
    w, s, _ = _case(4, 256, 256)
    monkeypatch.setattr(F, "_VECTORIZED_DEQUANT_CHUNK_BYTES", 1)
    w = torch.nn.Parameter(w)
    s_param = torch.nn.Parameter(s.clone())
    out = F._dequantize_full_expert_weights_vectorized(w, s_param, torch.float32)
    out.sum().backward()
    expected = s.repeat_interleave(128, 1).repeat_interleave(128, 2).to(torch.float8_e4m3fn)
    assert w.grad is not None and torch.equal(w.grad.float(), expected.float())


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason = "needs float8_e8m0fnu")
def test_trainable_ue8m0_scales_backward_across_chunks(monkeypatch):
    w, s, ref = _case(4, 256, 256)
    monkeypatch.setattr(F, "_VECTORIZED_DEQUANT_CHUNK_BYTES", 1)
    s8 = torch.nn.Parameter(torch.exp2(torch.log2(s).round()).to(torch.float8_e8m0fnu))
    out = F._dequantize_full_expert_weights_vectorized(w, s8, torch.bfloat16)
    out.float().sum().backward()
    assert s8.grad is not None and s8.grad.dtype == torch.float8_e8m0fnu


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA for the peak memory check")
def test_trainable_bank_across_chunks_keeps_one_full_copy(monkeypatch):
    g = torch.Generator(device = "cpu").manual_seed(0)
    w = torch.nn.Parameter((torch.randn(16, 1024, 1024, generator = g) * 0.5).to(torch.float8_e4m3fn).cuda())
    s = (torch.rand(16, 8, 8, generator = g) + 0.5).cuda()
    monkeypatch.setattr(F, "_VECTORIZED_DEQUANT_CHUNK_BYTES", 4 * 1024 * 1024 * 4)
    result_bytes = 16 * 1024 * 1024 * 2
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)
    torch.cuda.synchronize()
    assert out.shape == (16, 1024, 1024)
    # Result + the expanded scales autograd keeps; a second converted bank would add another result_bytes.
    assert torch.cuda.max_memory_allocated() - base < 2.5 * result_bytes


def test_triton_layout_check_ignores_the_default_device(triton_route):
    w, s, ref = _concatenated_halves(2, 128, 128, (96, 96))
    with torch.device("meta"):
        assert F._dequantize_full_expert_weights_unsloth(w, s, torch.float32) is None


def test_an_empty_bank_never_reaches_the_kernel(triton_route):
    w = torch.zeros(2, 0, 0).to(torch.float8_e4m3fn)
    s = torch.ones(2, 1, 2)
    assert F._dequantize_full_expert_weights_unsloth(w, s, torch.float32) is None
    assert triton_route == []


@pytest.mark.parametrize("chunk_bytes", [1, 1 << 30])
def test_trainable_scale_grad_sums_repeats_like_the_merge_base(monkeypatch, chunk_bytes):
    # +1 / -1 on the first / last row of each 128-row block and 1/256 elsewhere: the exact grad is 126 * 64 / 256.
    # Accumulating the repeats in BF16 (index_add_) loses the small terms and cancels the grad to zero.
    monkeypatch.setattr(F, "_VECTORIZED_DEQUANT_CHUNK_BYTES", chunk_bytes)
    w = torch.nn.Parameter(torch.ones(2, 256, 128).to(torch.float8_e4m3fn))
    s = torch.nn.Parameter(torch.ones(2, 2, 2))
    F._try_attach_block_size(w, [128, 64])
    F._try_attach_block_size(s, [128, 64])
    g = torch.full((2, 256, 128), 1 / 256)
    g[:, 0::128] = 1.0
    g[:, 127::128] = -1.0
    out = F._dequantize_full_expert_weights_vectorized(w, s, torch.bfloat16)
    out.backward(g.to(torch.bfloat16))
    assert torch.allclose(s.grad, torch.full_like(s.grad, 126 * 64 / 256))
