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

"""A 16bit merge dequantizes DeepSeek's released FP8 layout: `<base>.weight` with an e8m0 `<base>.scale`
(the DeepSeek-V4.1 engram tables, one scale per 32 channels), and drops the scale."""

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from unsloth_zoo.saving_utils import _FP8_SCALE_SUFFIXES, _fp8_dequantize_weight, _fp8_scale_key_weight_bases
from unsloth_zoo.temporary_patches.moe_utils_fp8 import _fp8_dequant_blockwise

pytestmark = pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="torch without float8_e8m0fnu")


def _table(rows=12, cols=64, block=32):
    torch.manual_seed(0)
    real = torch.randn(rows, cols) * 3
    blocks = real.unflatten(-1, (-1, block))
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-12) / 448.0)))
    w = (blocks / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn).flatten(-2)
    want = (w.float().unflatten(-1, (-1, block)) * scale.unsqueeze(-1)).flatten(-2)
    return w, scale.to(torch.float8_e8m0fnu), want


def test_e8m0_block_scale_dequantizes_in_float32():
    w, scale, want = _table()
    got = _fp8_dequant_blockwise(w, scale)
    assert got.dtype == torch.float32 and torch.equal(got, want)


@pytest.mark.parametrize("block_size", [None, [32, 32], [128, 128]])
def test_released_dot_scale_companion_is_found_and_dropped(tmp_path, block_size):
    w, scale, want = _table()
    path = str(tmp_path / "m.safetensors")
    key = "model.layers.1.engram.embed.weight"
    save_file({key: w, "model.layers.1.engram.embed.scale": scale}, path)
    with safe_open(path, "pt") as f:
        header = {k: {} for k in f.keys()}
        got, drop = _fp8_dequantize_weight(f, header, key, weight_block_size=block_size)
    assert torch.equal(got.float(), want)
    assert drop == ["model.layers.1.engram.embed.scale"]
    assert ".scale" in _FP8_SCALE_SUFFIXES
    assert key in _fp8_scale_key_weight_bases("model.layers.1.engram.embed.scale")
