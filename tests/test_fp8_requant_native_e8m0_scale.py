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

import json
import mmap

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from unsloth_zoo import saving_utils as S
from unsloth_zoo.temporary_patches.moe_utils_fp8 import (
    _fp8_dequant_blockwise,
    _fp8_requant_blockwise,
)

E8M0 = getattr(torch, "float8_e8m0fnu", None)
needs_e8m0 = pytest.mark.skipif(E8M0 is None, reason = "torch without float8_e8m0fnu (added in 2.7); uint8 scales still run")

WEIGHT = "model.layers.0.mlp.experts.0.down_proj.weight"
SCALE = "model.layers.0.mlp.experts.0.down_proj.weight_scale_inv"
BLOCK = (1, 32)


def _export(path, codes, scales, delta):
    save_file({WEIGHT: codes.contiguous(), SCALE: scales.contiguous()}, str(path))
    with open(path, "r+b") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_size))
        with mmap.mmap(stream.fileno(), 0, access = mmap.ACCESS_WRITE) as mm, \
                safe_open(str(path), framework = "pt") as file:
            written = set()

            def merge(W, stats, expert_idx, n, dtype):
                return (W + delta).to(dtype)

            assert S._merge_moe_expert_quant_aware(
                "down_proj", WEIGHT, file, header, None, 0, 1, torch.float32,
                mm, header_size, written, merge, BLOCK,
            )
            assert written == {WEIGHT, SCALE}
    with safe_open(str(path), framework = "pt") as file:
        return file.get_tensor(WEIGHT), file.get_tensor(SCALE)


def _oracle(W):
    out = torch.empty_like(W, dtype = torch.float64)
    for c in range(0, W.shape[1], BLOCK[1]):
        blk = W[:, c:c + BLOCK[1]].double()
        s = torch.exp2(torch.ceil(torch.log2((blk.abs().amax(1, keepdim = True) / 448).clamp_min(2.0 ** -127))).clamp(-127, 127))
        out[:, c:c + BLOCK[1]] = (blk / s).clamp(-448, 448).to(torch.float8_e4m3fn).double() * s
    return out


def _source():
    raw = torch.arange(3 * 65, dtype = torch.float32).reshape(3, 65).remainder(17).sub(8).mul(0.21875)
    raw[-1].zero_()
    codes, exps = _fp8_requant_blockwise(raw, BLOCK, torch.uint8)
    return codes, exps, _fp8_dequant_blockwise(codes, exps, block_size = BLOCK)


@needs_e8m0
@pytest.mark.parametrize("case", ["identity", "rank_one"])
def test_native_e8m0_export_matches_uint8_layout(tmp_path, case):
    assert S._apply_moe_quant_load is not None
    codes, exps, real = _source()
    delta = torch.tensor([[0.125], [-0.0625], [0.0]]) @ torch.linspace(-0.75, 0.75, 65).view(1, -1)
    if case == "identity":
        delta = torch.zeros_like(delta)
    q_t, s_t = _export(tmp_path / "typed.safetensors", codes, exps.view(E8M0), delta)
    q_u, s_u = _export(tmp_path / "byte.safetensors", codes, exps, delta)
    assert q_t.dtype == torch.float8_e4m3fn and s_t.dtype == E8M0 and s_t.shape == exps.shape
    decoded = _fp8_dequant_blockwise(q_t, s_t, block_size = BLOCK)
    assert torch.equal(decoded.double(), _oracle(real + delta))
    assert torch.equal(q_t.view(torch.uint8), q_u.view(torch.uint8))
    assert torch.equal(s_t.view(torch.uint8), s_u)
    if case == "identity":
        assert torch.equal(decoded, real)


@needs_e8m0
def test_requant_native_e8m0_returns_native_dtype():
    W = torch.randn(4, 96) * 5
    q, s = _fp8_requant_blockwise(W, (1, 32), E8M0)
    q_u, s_u = _fp8_requant_blockwise(W, (1, 32), torch.uint8)
    assert s.dtype == E8M0
    assert torch.equal(s.view(torch.uint8), s_u)
    assert torch.equal(q.view(torch.uint8), q_u.view(torch.uint8))


def test_float32_scale_path_unchanged():
    W = torch.randn(4, 96) * 5
    q, s = _fp8_requant_blockwise(W, (1, 32), torch.float32)
    block_max = W.reshape(4, 1, 3, 32).abs().amax(dim = (1, 3))
    assert s.dtype == torch.float32
    assert torch.equal(s, (block_max / 448.0).clamp_min(1e-12))


def _flushing():
    return bool(torch.tensor([2.0 ** -127]).mul(1.0)[0] == 0)


@pytest.fixture
def flush_denormal():
    previous = _flushing()
    if not torch.set_flush_denormal(True):
        pytest.skip(reason = "torch.set_flush_denormal is unsupported on this CPU (needs SSE3 / ARM FZ), so the subnormal scale cannot be flushed")
    try:
        yield
    finally:
        torch.set_flush_denormal(previous)


@pytest.mark.parametrize("native", [pytest.param(True, marks = needs_e8m0), False])
def test_zero_block_export_finite_with_flush_denormal(tmp_path, flush_denormal, native):
    # A zero block gets exponent -127, whose scale 2**-127 is subnormal: flushing must not turn 0 / scale into NaN.
    codes, exps, real = _source()
    scales = exps.view(E8M0) if native else exps
    q, s = _export(tmp_path / "flush.safetensors", codes, scales, torch.zeros_like(real))
    assert not torch.isnan(q.float()).any()
    assert torch.equal(q[-1].view(torch.uint8), torch.zeros_like(q[-1].view(torch.uint8)))
    assert torch.equal(s.view(torch.uint8), exps)


@pytest.mark.parametrize("scale_dtype", [pytest.param("e8m0", marks = needs_e8m0), "uint8"])
def test_requant_zero_block_finite_with_flush_denormal(flush_denormal, scale_dtype):
    W = torch.randn(3, 96) * 5
    W[1].zero_()
    W[2, 32:64].zero_()
    q, s = _fp8_requant_blockwise(W, BLOCK, E8M0 if scale_dtype == "e8m0" else torch.uint8)
    assert not torch.isnan(q.float()).any()
    assert int((q.view(torch.uint8) != 0)[1].sum()) == 0
    assert int((q.view(torch.uint8) != 0)[2, 32:64].sum()) == 0


@pytest.mark.parametrize("flush", [False, True])
def test_requant_inf_block_saturates(flush, request):
    # An inf block (an overflowed fp16 merge) gets e = 127, whose 2**-127 is subnormal: inf must still saturate.
    if flush:
        request.getfixturevalue("flush_denormal")
    W = torch.randn(2, 64)
    W[0, 3] = float("inf")
    W[1, 40] = float("-inf")
    q, s = _fp8_requant_blockwise(W, BLOCK, torch.uint8)
    assert not torch.isnan(q.float()).any()
    assert q[0, 3].float() == 448 and q[1, 40].float() == -448
    assert s[0, 0] == 254 and s[1, 1] == 254


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4"])
def test_packed_experts_zero_and_inf_blocks_with_flush_denormal(flush_denormal, fmt):
    from unsloth_zoo import packed_experts as P
    W = torch.randn(2, 4, 64)
    W[1].zero_()
    W[0, 0, 32:].zero_()
    W[0, 1, 5] = float("inf")
    if fmt == "mxfp8":
        p = P.quantize_experts_mxfp8(W)
        codes, scales = p.data, p.packed_scales
        assert not torch.isnan(codes.view(torch.float8_e4m3fn).float()).any()
        assert int(codes[1].count_nonzero()) == 0 and int(codes[0, 0, 32:].count_nonzero()) == 0
        assert codes[0, 1, 5].view(torch.float8_e4m3fn).float() == 448
    else:
        p = P.quantize_experts_mxfp4(W, method = "rtn")
        codes, scales = p.data, p.mxfp4_scales
        assert int(codes[1].count_nonzero()) == 0 and int(codes[0, 0, 1].count_nonzero()) == 0
    assert int(scales[1].count_nonzero()) == 0
