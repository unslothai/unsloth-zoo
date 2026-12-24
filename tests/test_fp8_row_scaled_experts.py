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

"""Expert stacks in FP8 with one scale per row, as the FP8 layers of the Qwen3.6-35B-A3B NVFP4 release: same output and
input gradient as the dequantized stack. The kernel's K loop loads one scale per step and cannot run their dX."""

import pytest
import torch

from unsloth_zoo.packed_experts import Fp8BlockExpertParam, packed_expert_grouped_linear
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
def test_output_and_input_gradient_match_the_dense_stack(device, compiled):
    param, counts, dense = _case(device)
    expert = torch.repeat_interleave(torch.arange(4, device = device), counts.long())
    x = torch.randn(len(expert), dense.shape[2], device = device, dtype = torch.bfloat16, requires_grad = True)
    run = lambda t: packed_expert_grouped_linear(t, param, counts, True)
    out = (torch.compile(run, backend = "aot_eager") if compiled else run)(x)
    want = torch.einsum("mk,mnk->mn", x.detach().float(), dense[expert])
    assert (out.float() - want).norm() <= 0.01 * want.norm()
    grad = torch.randn_like(out)
    out.backward(grad)
    want = torch.einsum("mn,mnk->mk", grad.float(), dense[expert])
    assert (x.grad.float() - want).norm() <= 0.01 * want.norm()


def test_the_kernel_gets_whole_scale_blocks_and_the_same_product(monkeypatch):
    """One scale per K step would shrink its K tile to 1: the row scales move to the input."""
    param, counts, dense = _case("cpu")
    codes, x = param.data.view(torch.float8_e4m3fn), torch.randn(17, 64, dtype = torch.bfloat16)
    calls = []

    def launch(x, w, s, counts, out, transpose_b, block, *args):
        calls.append(block)
        return out.copy_(fp8._fallback(x, w, s, counts, transpose_b, block))

    import contextlib
    monkeypatch.setattr(fp8, "_launch", launch)
    monkeypatch.setattr(fp8, "_on_cuda", lambda x: True)
    monkeypatch.setitem(fp8._CAPABILITY, None, (9, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    expert = torch.repeat_interleave(torch.arange(4), counts.long())
    for dtype in (torch.bfloat16, torch.float16):
        out = fp8.fp8_block_grouped_mm(x.to(dtype), codes, param.packed_scales, counts, False, (1, 128))
        want = torch.einsum("mn,mnk->mk", x.float(), dense[expert])
        assert (out.float() - want).norm() <= 0.01 * want.norm()
    assert calls == [(128, 128)] * 2 and not fp8.FAILED_SHAPES
