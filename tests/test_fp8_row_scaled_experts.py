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

import contextlib

import pytest
import torch

from unsloth_zoo.packed_experts import Fp8BlockExpertParam, packed_expert_grouped_linear, quantize_experts_fp8_block
from unsloth_zoo.temporary_patches import moe_fp8_grouped as fp8

_DEVICES = ["cpu", pytest.param("cuda", marks = pytest.mark.skipif(not torch.cuda.is_available(), reason = "no GPU"))]


def _case(device, experts = 4, rows = 64, cols = 128):
    torch.manual_seed(0)
    weight = torch.randn(experts, rows, cols) * torch.logspace(-3, 0, rows).view(1, rows, 1)
    scales = weight.abs().amax(-1, keepdim = True) / 448
    codes = (weight / scales).to(torch.float8_e4m3fn)
    param = Fp8BlockExpertParam(codes.view(torch.uint8).to(device), packed_scales = scales.to(device), packed_block = (1, cols))
    counts = torch.tensor([5, 0, 9, 3], dtype = torch.int32, device = device)
    dense = (codes.float() * scales).to(device)
    return param, counts, dense


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_output_and_input_gradient_match_the_dense_stack(device, compiled, dtype):
    param, counts, dense = _case(device)
    expert = torch.repeat_interleave(torch.arange(4, device = device), counts.long())
    x = torch.randn(len(expert), dense.shape[2], device = device, dtype = dtype, requires_grad = True)

    def run(t):
        return packed_expert_grouped_linear(t, param, counts, True)

    out = (torch.compile(run, backend = "aot_eager") if compiled else run)(x)
    want = torch.einsum("mk,mnk->mn", x.detach().float(), dense[expert])
    assert (out.float() - want).norm() <= 0.01 * want.norm()
    grad = torch.randn_like(out)
    out.backward(grad)
    want = torch.einsum("mn,mnk->mk", grad.float(), dense[expert])
    assert (x.grad.float() - want).norm() <= 0.01 * want.norm()


def _record_launches(monkeypatch, fail = False):
    calls = []

    def launch(x, w, s, counts, out, transpose_b, block, *args):
        calls.append(block)
        if fail:
            raise RuntimeError("launch failed")
        return out.copy_(fp8._fallback(x, w, s, counts, transpose_b, block))

    monkeypatch.setattr(fp8, "_launch", launch)
    monkeypatch.setattr(fp8, "_on_cuda", lambda x: True)
    monkeypatch.setattr(fp8, "FAILED_SHAPES", {})
    monkeypatch.setitem(fp8._CAPABILITY, None, (9, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    return calls


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fail", [False, True])
def test_the_kernel_gets_whole_scale_blocks_and_the_same_product(monkeypatch, dtype, fail):
    """An all-zero row with scale 1, thousands of times the others: small fp16 gradients must survive it."""
    param, counts, dense = _case("cpu")
    codes, scales = param.data.view(torch.float8_e4m3fn).clone(), param.packed_scales * 1e-2
    codes[:, -4:], scales[:, -4:] = 0, 1.0
    dense = codes.float() * scales
    calls = _record_launches(monkeypatch, fail)
    x = (torch.randn(17, 64) * 1e-2).to(dtype)
    expert = torch.repeat_interleave(torch.arange(4), counts.long())
    out = fp8.fp8_block_grouped_mm(x, codes, scales, counts, False, (1, 128))
    want = torch.einsum("mn,mnk->mk", x.float(), dense[expert])
    assert out.dtype == dtype and (out.float() - want).norm() <= 0.01 * want.norm()
    assert calls == [(128, 128)] and bool(fp8.FAILED_SHAPES) == fail


def test_the_scale_left_on_the_codes_does_not_round_them():
    param, counts, dense = _case("cpu")
    codes, x = param.data.view(torch.float8_e4m3fn), torch.randn(17, 64, dtype = torch.bfloat16)
    scaled, top, block = fp8._row_scales_to_input(x, codes, param.packed_scales, counts, False, (1, 128))
    tile = codes.float() * top[:, :1, :1]
    assert block == (128, 128) and torch.equal(tile.to(torch.bfloat16).float(), tile)
    expert = torch.repeat_interleave(torch.arange(4), counts.long())
    want = torch.einsum("mn,mnk->mk", x.double(), (codes.double() * param.packed_scales.double())[expert])
    got = torch.einsum("mn,mnk->mk", scaled.double(), tile.double()[expert])
    assert (got - want).norm() <= 0.003 * want.norm()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_zero_and_subnormal_row_scales_stay_finite(monkeypatch, device, dtype):
    """Expert 0: a few rows of either kind next to normal ones. Expert 2: every scale zero. Expert 3: every scale subnormal."""
    param, counts, _ = _case(device)
    codes, scales = param.data.view(torch.float8_e4m3fn), param.packed_scales.clone()
    scales[0, :4], scales[0, 4:8], scales[2], scales[3] = 0, 1e-40, 0, 1e-40
    if device == "cpu":
        calls = _record_launches(monkeypatch)
    before = dict(fp8.FP8_FUSED_STATS)
    x = torch.randn(17, 64, device = device).to(dtype)
    scaled, top, _ = fp8._row_scales_to_input(x, codes, scales, counts, False, (1, 128))
    assert torch.isfinite(scaled).all() and (scaled.abs() <= 2 * x.abs()).all()
    assert (top > 0).all() and (top <= scales.amax(1, keepdim = True).clamp(min = 2.0 ** -126)).all() and (torch.frexp(top)[0] == 0.5).all()
    out = fp8.fp8_block_grouped_mm(x, codes, scales, counts, False, (1, 128))
    want = torch.einsum("mn,nk->mk", x[:5].float(), codes[0].float() * scales[0])
    assert torch.isfinite(out).all() and (out[:5].float() - want).norm() <= 0.01 * want.norm()
    assert (out[5:14] == 0).all() and (out[14:].abs() <= 1e-34).all()       # 64 terms of up to 448 * 1e-40 * |x|
    assert calls == [(128, 128)] if device == "cpu" else fp8.FP8_FUSED_STATS["dx"] == before["dx"] + 1


@pytest.mark.parametrize("block", [(8, 128), (1, 64)])
def test_other_small_scale_blocks_keep_their_grid(monkeypatch, block):
    param = quantize_experts_fp8_block(torch.randn(4, 64, 128), block = block)
    counts = torch.tensor([5, 0, 9, 3], dtype = torch.int32)
    calls = _record_launches(monkeypatch)
    x = torch.randn(17, 64, dtype = torch.bfloat16)
    out = fp8.fp8_block_grouped_mm(x, param.data.view(torch.float8_e4m3fn), param.packed_scales, counts, False, block)
    expert = torch.repeat_interleave(torch.arange(4), counts.long())
    want = torch.einsum("mn,mnk->mk", x.float(), param.dequantize(dtype = torch.float32)[expert])
    assert (out.float() - want).norm() <= 0.01 * want.norm() and calls == [block]
