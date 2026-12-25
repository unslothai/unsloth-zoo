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
    fp4 = torch.full((64, 32), 0x29, dtype=torch.int8)
    fp4_scale = torch.tensor([[0.5, 4.0]]).repeat(64, 1)
    fp4_want = torch.tensor([-0.5, 1.0]).repeat(32)[None, :] * fp4_scale.repeat_interleave(32, dim=1)
    files = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    save_file({"layers.3.attn.wkv.weight": wkv, "layers.1.engram.embed.weight": emb,
               "layers.1.engram.embed.scale": emb_scale,
               "layers.3.ffn.experts.1.w2.weight": fp4}, str(tmp_path / files[0]), metadata={"format": "pt"})
    save_file({"layers.3.attn.wkv.scale": s.to(torch.float8_e8m0fnu),
               "layers.3.ffn.experts.0.w1.weight": fp4,
               "layers.3.ffn.experts.0.w1.scale": fp4_scale.to(torch.float8_e8m0fnu),
               "layers.3.ffn.experts.1.w2.scale": fp4_scale.to(torch.float8_e8m0fnu),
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
    for key in ("layers.3.ffn.experts.0.w1", "layers.3.ffn.experts.1.w2"):
        assert torch.equal(out[key + ".weight"], fp4_want.bfloat16()), key
        assert key + ".scale" not in out
    assert "layers.3.hc_attn_scale" in out


@pytest.mark.parametrize("split", [False, True])
def test_dot_scale_buffer_never_shadows_a_canonical_scale(tmp_path, split):
    from collections import defaultdict

    from unsloth_zoo.saving_utils import (
        _collect_fp8_weight_keys, _drop_resolved_fp8_scales_after_rewrite, _merge_and_overwrite_lora_fp8,
    )

    weight = torch.ones((32, 32)).to(torch.float8_e4m3fn)
    files = ["model-1.safetensors"]
    first = {"proj.weight": weight, "proj.scale": torch.tensor([7.0])}
    if split:
        files.append("model-2.safetensors")
        save_file({"proj.weight_scale_inv": torch.tensor([2.0])}, str(tmp_path / files[1]))
    else:
        first["proj.weight_scale_inv"] = torch.tensor([2.0])
    save_file(first, str(tmp_path / files[0]))
    pre = _collect_fp8_weight_keys(str(tmp_path), files)
    for fn in files:
        _merge_and_overwrite_lora_fp8(str(tmp_path), fn, defaultdict(lambda: None), torch.bfloat16, "TestForCausalLM")
    _drop_resolved_fp8_scales_after_rewrite(str(tmp_path), files, pre)
    out = {}
    for fn in files:
        with safe_open(str(tmp_path / fn), "pt") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    assert torch.equal(out["proj.weight"], torch.full((32, 32), 2.0, dtype=torch.bfloat16))
    assert torch.equal(out["proj.scale"], torch.tensor([7.0]))
    assert "proj.weight_scale_inv" not in out


@pytest.mark.parametrize("scale_2", [2.0**-13, 3 / 14000])
@pytest.mark.parametrize("split", [False, True, "scales first"])
def test_nvfp4_experts_under_modelopts_names_are_decoded(tmp_path, split, scale_2):
    """NVIDIA's DeepSeek-V4 / V4.1 Flash repos: uint8 `weight`, `weight_scale` per 16 values, `weight_scale_2`."""
    from collections import defaultdict

    from unsloth_zoo.saving_utils import (
        _collect_fp8_weight_keys, _dequantized_shard_bytes, _drop_resolved_fp8_scales_after_rewrite, _merge_and_overwrite_lora_fp8,
    )

    codes = torch.randint(0, 256, (8, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    scale = torch.exp2(torch.arange(32).view(8, 4) % 9 - 4.0)
    b = codes.long()
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    want = torch.cat([e2m1, -e2m1])[torch.stack([b & 15, b >> 4], -1).flatten(-2)] * scale.repeat_interleave(16, -1) * torch.tensor(scale_2)
    base = "layers.0.ffn.experts.0.w1."
    scales = {base + "weight_scale": scale.to(torch.float8_e4m3fn), base + "weight_scale_2": torch.tensor(scale_2),
              base + "input_scale": torch.tensor(0.5)}
    shards = {"model-1.safetensors": {base + "weight": codes, "head.weight": torch.ones(2, 2)}}
    shards["model-2.safetensors" if split else "model-1.safetensors"] = {
        **({} if split else shards["model-1.safetensors"]), **scales}
    for name, tensors in shards.items():
        save_file(tensors, str(tmp_path / name))
    if not split:
        assert _dequantized_shard_bytes(str(tmp_path / "model-1.safetensors"), 2, True) >= 2 * 2 * codes.numel()
    pre = _collect_fp8_weight_keys(str(tmp_path), list(shards))
    assert base + "weight" in pre
    for name in sorted(shards, reverse=split == "scales first"):
        _merge_and_overwrite_lora_fp8(str(tmp_path), name, defaultdict(lambda: None), torch.float32,
                                      "DeepseekV4ForCausalLM", fp4_experts=True)
    _drop_resolved_fp8_scales_after_rewrite(str(tmp_path), list(shards), pre)
    out = {}
    for name in shards:
        with safe_open(str(tmp_path / name), "pt") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    assert set(out) == {base + "weight", "head.weight"}
    assert torch.equal(out[base + "weight"], want)


def test_saved_fp4_ngram_table_is_decoded(tmp_path):
    """A kept V4.1 load saves its MXFP4 n-gram rows as uint8 `weight` beside e8m0 `weight_scale_inv`."""
    from collections import defaultdict

    from unsloth_zoo.saving_utils import _merge_and_overwrite_lora_fp8

    codes = torch.randint(0, 256, (6, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    exponents = torch.randint(120, 134, (6, 2), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    base = "model.engram_tables.14."
    path = tmp_path / "model.safetensors"
    save_file({base + "weight": codes, base + "weight_scale_inv": exponents.view(torch.float8_e8m0fnu)}, str(path))
    _merge_and_overwrite_lora_fp8(str(tmp_path), path.name, defaultdict(lambda: None), torch.float32, "DeepseekV41ForCausalLM")
    b = codes.long()
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    want = torch.cat([e2m1, -e2m1])[torch.stack([b & 15, b >> 4], -1).flatten(-2)]
    want = want * torch.exp2(exponents.float() - 127).repeat_interleave(32, -1)
    with safe_open(str(path), "pt") as f:
        assert set(f.keys()) == {base + "weight"} and torch.equal(f.get_tensor(base + "weight"), want)


def test_fp4_packed_scale_shape_mismatch_raises():
    from unsloth_zoo.saving_utils import _fp4_packed_dequantize

    with pytest.raises(RuntimeError, match="does not match its e8m0"):
        _fp4_packed_dequantize(torch.zeros(4, 32, dtype=torch.int8), torch.ones(4, 3).to(torch.float8_e8m0fnu), "w")


def _rewrite(tmp_path, files, **kw):
    from collections import defaultdict

    from unsloth_zoo.saving_utils import (
        _collect_fp8_weight_keys, _drop_resolved_fp8_scales_after_rewrite, _merge_and_overwrite_lora_fp8,
    )

    pre = _collect_fp8_weight_keys(str(tmp_path), files)
    for fn in files:
        _merge_and_overwrite_lora_fp8(str(tmp_path), fn, defaultdict(lambda: None), torch.bfloat16, "TestForCausalLM",
                                      shard_files=files, **kw)
    _drop_resolved_fp8_scales_after_rewrite(str(tmp_path), files, pre)
    out = {}
    for fn in files:
        with safe_open(str(tmp_path / fn), "pt") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    return out


def test_an_unlisted_older_shard_never_supplies_a_scale(tmp_path):
    # An earlier export left an unindexed shard in the destination; only this export's shards are read.
    save_file({"proj.weight": torch.ones(32, 32).to(torch.float8_e4m3fn),
               "proj.scale": torch.tensor([2.0]).to(torch.float8_e8m0fnu)}, str(tmp_path / "model.safetensors"))
    save_file({"proj.weight_scale_inv": torch.tensor([7.0])}, str(tmp_path / "old.safetensors"))
    out = _rewrite(tmp_path, ["model.safetensors"])
    assert torch.equal(out["proj.weight"], torch.full((32, 32), 2.0, dtype=torch.bfloat16))
    assert "proj.scale" not in out


def test_nested_cross_shard_fp4_expert_is_decoded(tmp_path):
    (tmp_path / "weights").mkdir()
    files = ["weights/model-00001-of-00002.safetensors", "weights/model-00002-of-00002.safetensors"]
    save_file({"e.w1.weight": torch.full((4, 16), 0x29, dtype=torch.int8)}, str(tmp_path / files[0]))
    save_file({"e.w1.scale": torch.ones(4, 1).to(torch.float8_e8m0fnu)}, str(tmp_path / files[1]))
    out = _rewrite(tmp_path, files)
    assert torch.equal(out["e.w1.weight"], torch.tensor([-0.5, 1.0]).repeat(4, 16).bfloat16())
    assert "e.w1.scale" not in out


def test_fp4_expert_without_its_scale_raises():
    from unsloth_zoo.saving_utils import _fp4_packed_dequantize

    with pytest.raises(RuntimeError, match="no e8m0 scale"):
        _fp4_packed_dequantize(torch.full((4, 16), 0x29, dtype=torch.int8), None, "e.w1.weight")


def test_export_refuses_an_fp4_expert_whose_scale_is_missing(tmp_path):
    # Without its e8m0 scale the int8 expert is not classified as fp4; the export must still refuse.
    save_file({"layers.3.ffn.experts.1.w2.weight": torch.full((32, 16), 0x29, dtype=torch.int8),
               "proj.weight": torch.ones(32, 32).to(torch.float8_e4m3fn),
               "proj.scale": torch.tensor([2.0]).to(torch.float8_e8m0fnu)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="experts.1.w2.weight' has no e8m0 scale"):
        _rewrite(tmp_path, ["model.safetensors"])


def test_int8_weight_with_a_canonical_scale_keeps_its_e8m0_buffer(tmp_path):
    # `.scale` beside a canonical weight_scale_inv is the module's buffer: the int8 weight is not fp4-packed.
    packed = torch.full((32, 16), 0x29, dtype=torch.int8)
    buffer = torch.ones(32, 1).to(torch.float8_e8m0fnu)
    save_file({"aux.weight": packed, "aux.scale": buffer, "aux.weight_scale_inv": torch.tensor([2.0]),
               "proj.weight": torch.ones(32, 32).to(torch.float8_e4m3fn),
               "proj.weight_scale_inv": torch.tensor([2.0])}, str(tmp_path / "model.safetensors"))
    out = _rewrite(tmp_path, ["model.safetensors"])
    assert out["aux.weight"].dtype == torch.int8 and torch.equal(out["aux.weight"], packed)
    assert torch.equal(out["aux.scale"].view(torch.uint8), buffer.view(torch.uint8))
    assert torch.equal(out["proj.weight"], torch.full((32, 32), 2.0, dtype=torch.bfloat16))


@pytest.mark.parametrize("buffer_shard_last", [False, True])
def test_fp8_typed_scale_buffer_in_its_own_shard_passes_through(tmp_path, buffer_shard_last):
    # The weight's shard drops the canonical scale when it is rewritten first; the buffer still passes through.
    files = ["a.safetensors", "b.safetensors"]
    save_file({"proj.weight": torch.ones(32, 32).to(torch.float8_e4m3fn),
               "proj.weight_scale_inv": torch.tensor([2.0])}, str(tmp_path / files[0]))
    save_file({"proj.scale": torch.tensor([7.0]).to(torch.float8_e4m3fn)}, str(tmp_path / files[1]))
    out = _rewrite(tmp_path, files if buffer_shard_last else files[::-1])
    assert torch.equal(out["proj.weight"], torch.full((32, 32), 2.0, dtype=torch.bfloat16))
    assert out["proj.scale"].dtype == torch.float8_e4m3fn and out["proj.scale"].float().eq(7).all()


def test_fp8_typed_scale_buffer_beside_a_canonical_scale_passes_through(tmp_path):
    buffer = torch.tensor([7.0]).to(torch.float8_e4m3fn)
    save_file({"proj.weight": torch.ones(32, 32).to(torch.float8_e4m3fn), "proj.scale": buffer,
               "proj.weight_scale_inv": torch.tensor([2.0])}, str(tmp_path / "model.safetensors"))
    out = _rewrite(tmp_path, ["model.safetensors"])
    assert torch.equal(out["proj.weight"], torch.full((32, 32), 2.0, dtype=torch.bfloat16))
    assert out["proj.scale"].dtype == torch.float8_e4m3fn and torch.equal(out["proj.scale"].float(), buffer.float())


def test_e8m0_nan_scale_decodes_to_nan_blocks():
    from unsloth_zoo.saving_utils import _fp4_packed_dequantize

    scale = torch.tensor([[0x7F, 0xFF]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    out = _fp4_packed_dequantize(torch.full((1, 32), 0x12, dtype=torch.int8), scale, "w")
    assert torch.equal(out[0, :32], torch.tensor([1.0, 0.5]).repeat(16))
    assert bool(out[0, 32:].isnan().all())
