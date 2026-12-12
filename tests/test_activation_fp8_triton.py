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

"""Regression & bit-parity tests for Triton fused 1x128 blockwise FP8 activation quantize/dequantize."""

import pytest
import torch

from unsloth_zoo import gradient_checkpointing as G

pytestmark = pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason = "torch without float8_e4m3fn")


def test_fp8_triton_kernels_defined_and_enabled_flags():
    assert hasattr(G, "_FP8_TRITON_QUANT_ENABLED"), "Missing kill switch _FP8_TRITON_QUANT_ENABLED"
    assert hasattr(G, "_FP8_TRITON_DEQUANT_ENABLED"), "Missing kill switch _FP8_TRITON_DEQUANT_ENABLED"
    assert hasattr(G, "_quantize_fp8_blockwise_eager"), "Missing eager reference helper"
    assert hasattr(G, "_dequantize_fp8_blockwise_eager"), "Missing eager reference helper"


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required for Triton FP8 parity test")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("numel", [0, 1, 17, 127, 128, 129, 255, 256, 1000, 4097, 16384])
def test_fp8_triton_matches_eager_exact_bytes_and_scales(dtype, numel):
    torch.manual_seed(42 + numel)
    x = torch.randn(numel, device = "cuda", dtype = dtype) * 3.5

    ref_codes, ref_scales = G._quantize_fp8_blockwise_eager(x)
    ref_out = G._dequantize_fp8_blockwise_eager(ref_codes, ref_scales, tuple(x.shape), dtype)

    # Uses fused Triton kernels on SM89+ CUDA and falls back to eager on pre-SM89/ROCm/CPU.
    got_codes, got_scales = G.quantize_fp8_blockwise(x)
    got_out = G.dequantize_fp8_blockwise(got_codes, got_scales, tuple(x.shape), dtype)

    assert torch.equal(got_scales, ref_scales), f"scale mismatch: max diff={(got_scales - ref_scales).abs().max()}"
    assert torch.equal(got_codes, ref_codes), f"code mismatch: {(got_codes != ref_codes).sum().item()} bytes differ"
    assert torch.equal(got_out, ref_out), f"dequant mismatch: {(got_out != ref_out).sum().item()} elems differ"


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required for non-contiguous FP8 parity test")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_triton_non_contiguous_and_cpu_scales(dtype):
    torch.manual_seed(99)
    x = torch.randn(64, 130, device = "cuda", dtype = dtype).transpose(0, 1)
    assert not x.is_contiguous()
    ref_codes, ref_scales = G._quantize_fp8_blockwise_eager(x)
    ref_out = G._dequantize_fp8_blockwise_eager(ref_codes, ref_scales.cpu(), tuple(x.shape), dtype)

    got_codes, got_scales = G.quantize_fp8_blockwise(x)
    got_out = G.dequantize_fp8_blockwise(got_codes, got_scales.cpu(), tuple(x.shape), dtype)

    assert torch.equal(got_scales, ref_scales)
    assert torch.equal(got_codes, ref_codes)
    assert torch.equal(got_out, ref_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required for Triton FP8 special values test")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_triton_special_values_nan_inf_subnormal_zero_tail(dtype):
    # 7 blocks + 5 tail elements = 901 elements covering every special case.
    torch.manual_seed(7)
    x = torch.randn(7 * 128 + 5, device = "cuda", dtype = dtype)
    # Block 0: +Inf and -Inf mixed with normal values
    x[3] = float("inf")
    x[9] = float("-inf")
    # Block 1: all zeros
    x[128:256] = 0.0
    # Block 2: subnormals (fp16 min subnormal ~5.96e-8; bf16 tiny ~1e-38)
    x[256:384] = 1e-7 if dtype == torch.float16 else 1e-38
    # Block 3: single NaN (entire block scale must become NaN and decode to all NaNs)
    x[384 + 77] = float("nan")
    # Block 4: NaN + Inf in same block (NaN must win over Inf!)
    x[512 + 1] = float("inf")
    x[512 + 2] = float("nan")
    # Block 5: all +/-Inf (amax excluding Inf is 0 -> clamped to tiny; codes must be 0x7F/0xFF)
    x[640:704] = float("inf")
    x[704:768] = float("-inf")
    # Block 6: huge finite near dtype max next to -Inf
    x[768 + 0] = 65000.0 if dtype == torch.float16 else 1e30
    x[768 + 1] = float("-inf")
    # Tail block (5 elems): +Inf at elem 2, -0.0 at elem 4
    x[7 * 128 + 2] = float("inf")
    x[7 * 128 + 4] = -0.0

    ref_codes, ref_scales = G._quantize_fp8_blockwise_eager(x)
    ref_out = G._dequantize_fp8_blockwise_eager(ref_codes, ref_scales, tuple(x.shape), dtype)

    got_codes, got_scales = G.quantize_fp8_blockwise(x)
    got_out = G.dequantize_fp8_blockwise(got_codes, got_scales, tuple(x.shape), dtype)

    assert torch.equal(torch.isnan(got_scales), torch.isnan(ref_scales))
    non_nan = ~torch.isnan(ref_scales)
    assert torch.equal(got_scales[non_nan], ref_scales[non_nan])
    for b in range(ref_scales.numel()):
        s_off, e_off = b * 128, (b + 1) * 128
        if torch.isnan(ref_scales[b]):
            assert torch.isnan(got_scales[b])
        else:
            assert torch.equal(got_codes[s_off:e_off], ref_codes[s_off:e_off]), f"block {b} codes differ"
    assert torch.equal(torch.isnan(got_out), torch.isnan(ref_out))
    valid = ~torch.isnan(ref_out)
    assert torch.equal(got_out[valid], ref_out[valid])
