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

"""Dequantizing merges write each tensor to disk as soon as it is ready: same bytes as save_file, no decoded shard in RAM."""

import json
import os
import weakref
from collections import defaultdict

import pytest
import torch
from safetensors.torch import load_file, save_file

import unsloth_zoo.saving_utils as su

META = {"format": "pt"}


def _tensors():
    g = torch.Generator().manual_seed(0)
    return {
        "model.b.weight": torch.randn(7, 5, generator = g).bfloat16(),
        "model.a.weight": torch.randn(3, 4, generator = g),
        "model.a.bias": torch.randn(3, generator = g).half(),
        "ids": torch.arange(9),
        "flag": torch.tensor([True, False, True]),
        "scalar": torch.tensor(2.5),
        "empty": torch.zeros(0, 4),
        "codes": torch.arange(11, dtype = torch.uint8),
        "caf\u00e9 \"x\"": torch.ones(2, 2, dtype = torch.int8),
        "scale": torch.ones(4, 1).to(torch.float8_e4m3fn),
    }


def _expected(tensors):
    return {name: (t.dtype, tuple(t.shape)) for name, t in tensors.items()}


def _bytes(path):
    with open(path, "rb") as f:
        return f.read()


def _write(path, tensors, expected, order = None):
    shard = su._ShardOnDisk(str(path), expected, META)
    for name in order or tensors:
        shard[name] = tensors[name]
    shard.save()
    return _bytes(path)


def test_the_file_is_the_one_save_file_writes(tmp_path):
    tensors = _tensors()
    save_file(tensors, tmp_path / "ref", metadata = META)
    ref = _bytes(tmp_path / "ref")
    assert _write(tmp_path / "a", tensors, _expected(tensors)) == ref
    assert _write(tmp_path / "b", tensors, _expected(tensors), sorted(tensors, reverse = True)) == ref


def test_a_wrong_forecast_still_gives_the_same_file(tmp_path):
    tensors = _tensors()
    save_file(tensors, tmp_path / "ref", metadata = META)
    ref = _bytes(tmp_path / "ref")
    good = _expected(tensors)
    for n, change in enumerate((
        {"model.b.weight": (torch.bfloat16, (6, 5))}, {"model.b.weight": (torch.float32, (7, 5))},
        {"never.written": (torch.int64, (100,))},
    )):
        assert _write(tmp_path / str(n), tensors, {**good, **change}) == ref
    assert _write(tmp_path / "none", tensors, {}) == ref
    # The mode of the file it was told to write.
    os.chmod(tmp_path / "none", 0o600)
    _write(tmp_path / "none", tensors, {})
    if os.name != "nt": assert os.stat(tmp_path / "none").st_mode & 0o777 == 0o600
    assert not [f for f in os.listdir(tmp_path) if f.endswith("_tmp")]


def test_the_last_value_of_a_name_counts(tmp_path):
    tensors = _tensors()
    shard = su._ShardOnDisk(str(tmp_path / "a"), _expected(tensors), META)
    for name in tensors: shard[name] = tensors[name]
    shard["model.a.weight"] = tensors["model.a.weight"] = torch.full((3, 4), 7.0)
    shard["ids"] = tensors["ids"] = torch.arange(4)
    shard.save()
    save_file(tensors, tmp_path / "ref", metadata = META)
    assert _bytes(tmp_path / "a") == _bytes(tmp_path / "ref")


def test_no_tensor_is_kept(tmp_path):
    shard = su._ShardOnDisk(str(tmp_path / "a"), {"a": (torch.float32, (4, 4))}, META)
    seen = []
    for name in ("a", "b"):
        value = torch.randn(4, 4)
        seen.append(weakref.ref(value))
        shard[name] = value
        del value
        assert seen[-1]() is None
    shard.save()
    assert sorted(load_file(tmp_path / "a")) == ["a", "b"]


def _fp8_folder(folder, scale = True, layers = 3):
    """Row-scaled FP8 layers, a norm, and the reference 16-bit weights."""
    g = torch.Generator().manual_seed(0)
    disk, ref = {}, {}
    for i in range(layers):
        base = f"model.layers.{i}.mlp.up_proj"
        w = torch.randn(16, 32, generator = g)
        s = w.abs().amax(1, keepdim = True) / 448
        disk[base + ".weight"] = (w / s).to(torch.float8_e4m3fn)
        if scale or i < layers - 1: disk[base + ".weight_scale"] = s
        ref[base + ".weight"] = (disk[base + ".weight"].float() * s).bfloat16()
    disk["model.norm.weight"] = ref["model.norm.weight"] = torch.ones(32, dtype = torch.bfloat16)
    os.makedirs(folder, exist_ok = True)
    save_file(disk, folder / "model.safetensors", metadata = META)
    return ref


def _merge_fp8(folder):
    su._merge_and_overwrite_lora_fp8(
        str(folder), "model.safetensors", defaultdict(lambda: None), torch.bfloat16, "LlamaForCausalLM",
    )


def test_an_fp8_shard_is_streamed(tmp_path, monkeypatch):
    ref = _fp8_folder(tmp_path / "m")
    save_file(ref, tmp_path / "ref", metadata = META)
    monkeypatch.setattr(su, "save_file", None)
    second = []
    monkeypatch.setattr(su, "precreate_private_temp", lambda *a: second.append(a))
    _merge_fp8(tmp_path / "m")
    assert _bytes(tmp_path / "m" / "model.safetensors") == _bytes(tmp_path / "ref")
    # The forecast was right: the shard was written once.
    assert not second


def test_a_failed_merge_leaves_the_base_and_nothing_else(tmp_path):
    _fp8_folder(tmp_path / "m", scale = False)
    before = _bytes(tmp_path / "m" / "model.safetensors")
    with pytest.raises(RuntimeError, match = "no companion weight_scale"):
        _merge_fp8(tmp_path / "m")
    assert os.listdir(tmp_path / "m") == ["model.safetensors"]
    assert _bytes(tmp_path / "m" / "model.safetensors") == before
    assert not su._SHARDS_BEING_WRITTEN


def test_a_full_disk_leaves_nothing_behind(tmp_path, monkeypatch):
    _fp8_folder(tmp_path / "m")
    real = su._ShardOnDisk.__setitem__

    def full(self, name, tensor):
        if len(self) == 2: raise OSError(28, "No space left on device")
        real(self, name, tensor)

    monkeypatch.setattr(su._ShardOnDisk, "__setitem__", full)
    with pytest.raises(OSError, match = "No space left"):
        _merge_fp8(tmp_path / "m")
    assert os.listdir(tmp_path / "m") == ["model.safetensors"]


def test_gpt_oss_experts_are_forecast(tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(0)
    name = "model.layers.0.mlp.experts.gate_up_proj"
    save_file({
        name + "_blocks": torch.randint(0, 256, (2, 8, 4, 16), dtype = torch.uint8, generator = g),
        name + "_scales": torch.randint(120, 135, (2, 8, 4), dtype = torch.uint8, generator = g),
        "model.norm.weight": torch.randn(16, generator = g).bfloat16(),
    }, tmp_path / "model.safetensors", metadata = META)
    monkeypatch.setattr(su, "save_file", None)
    monkeypatch.setattr(su, "precreate_private_temp", None)
    su._merge_and_overwrite_lora_mxfp4(
        str(tmp_path), "model.safetensors", defaultdict(lambda: None), torch.bfloat16, "GptOssForCausalLM",
        base_model_is_quantized = True, quant_type = "mxfp4",
    )
    header = json.loads(_bytes(tmp_path / "model.safetensors")[8:].split(b"}}")[0] + b"}}")
    assert header[name]["shape"] == [2, 128, 8]
    assert os.listdir(tmp_path) == ["model.safetensors"]


def _decoder(folder):
    return su._fp8_shard_decoder(
        str(folder), "model.safetensors", defaultdict(lambda: None), torch.bfloat16, "LlamaForCausalLM",
    )


def test_a_merge_reads_and_writes_the_decoded_shard(tmp_path):
    ref = _fp8_folder(tmp_path / "m")
    names = sorted(ref)
    with _decoder(tmp_path / "m") as shard:
        assert sorted(shard.keys()) == names and shard.header_metadata["__metadata__"] == META
        assert all(torch.equal(shard.get_tensor(name), ref[name]) for name in names)
        file = su._MergedShardReader(shard, shard)
        for _ in range(2):  # a second LoRA on a tensor adds to the first
            merged = file.get_tensor(names[1]) + 1
            assert su._write_tensor_direct_torch(
                shard, shard.header_metadata, shard.length_of_header, names[1], merged, torch.bfloat16, required = True)
    ref[names[1]] = ref[names[1]] + 1 + 1
    save_file(ref, tmp_path / "ref", metadata = META)
    assert _bytes(tmp_path / "m" / "model.safetensors") == _bytes(tmp_path / "ref")


def test_a_failed_expert_merge_leaves_the_base_and_nothing_else(tmp_path, monkeypatch):
    _fp8_folder(tmp_path / "m")
    before = _bytes(tmp_path / "m" / "model.safetensors")

    def fail(*args, **kwargs):
        raise RuntimeError("no room on the card")

    monkeypatch.setattr(su, "_get_bias_overrides", lambda *args, **kwargs: {})
    monkeypatch.setattr(su, "_convert_lora_keys_to_safetensor_format", lambda *args, **kwargs: {})
    decoder = _decoder(tmp_path / "m")
    monkeypatch.setattr(su, "_MergedShardReader", fail)
    with pytest.raises(RuntimeError, match = "no room on the card"):
        su._merge_and_overwrite_lora(
            str(tmp_path / "m"), "model.safetensors", defaultdict(lambda: None), torch.bfloat16, "LlamaForCausalLM",
            decoder = decoder,
        )
    assert os.listdir(tmp_path / "m") == ["model.safetensors"]
    assert _bytes(tmp_path / "m" / "model.safetensors") == before
    assert not su._SHARDS_BEING_WRITTEN
