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


def test_cross_shard_released_scales_dropped_and_unrelated_scales_kept(tmp_path):
    from collections import defaultdict

    from unsloth_zoo.saving_utils import (
        _collect_fp8_weight_keys, _drop_resolved_fp8_scales_after_rewrite, _merge_and_overwrite_lora_fp8,
    )

    real = torch.randn(64, 96)
    blocks = real.view(2, 32, 3, 32)
    s = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax((1, 3)).clamp_min(1e-12) / 448.0)))
    wkv = (blocks / s[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(64, 96)
    wkv_want = (wkv.float().view(2, 32, 3, 32) * s[:, None, :, None]).view(64, 96)
    emb, emb_scale, emb_want = _table()
    files = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    save_file({"layers.3.attn.wkv.weight": wkv, "layers.1.engram.embed.weight": emb,
               "layers.1.engram.embed.scale": emb_scale}, str(tmp_path / files[0]), metadata={"format": "pt"})
    # FP4 experts (I8 + e8m0 .scale) and a float32 *_scale are not FP8 companions.
    save_file({"layers.3.attn.wkv.scale": s.to(torch.float8_e8m0fnu),
               "layers.3.ffn.experts.0.w1.weight": torch.zeros(64, 32, dtype=torch.int8),
               "layers.3.ffn.experts.0.w1.scale": torch.ones(64, 2).to(torch.float8_e8m0fnu),
               "layers.3.hc_attn_scale": torch.ones(3)}, str(tmp_path / files[1]), metadata={"format": "pt"})
    pre = _collect_fp8_weight_keys(str(tmp_path), files)
    for fn in files:
        _merge_and_overwrite_lora_fp8(str(tmp_path), fn, defaultdict(lambda: None), torch.bfloat16,
                                      "DeepseekV4ForCausalLM", weight_block_size=[32, 32])
    _drop_resolved_fp8_scales_after_rewrite(str(tmp_path), files, pre)
    out = {}
    for fn in files:
        with safe_open(str(tmp_path / fn), "pt") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    assert torch.equal(out["layers.3.attn.wkv.weight"], wkv_want.bfloat16())
    assert torch.equal(out["layers.1.engram.embed.weight"], emb_want.bfloat16())
    assert "layers.3.attn.wkv.scale" not in out and "layers.1.engram.embed.scale" not in out
    assert out["layers.3.ffn.experts.0.w1.weight"].dtype == torch.int8
    assert {"layers.3.ffn.experts.0.w1.scale", "layers.3.hc_attn_scale"} <= set(out)
