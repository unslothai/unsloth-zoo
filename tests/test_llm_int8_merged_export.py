# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import json
import os

import pytest
import torch

import _merge_e2e_helpers as H
from safetensors.torch import save_file

_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _checkpoint(root, spec, sharded, kind = "bitsandbytes"):
    plain, packed, decoded_dir = (os.path.join(root, n) for n in ("plain", "tiny-8bit", "decoded"))
    H.set_offline_cpu_env()
    H.build_and_save_base(spec, plain, dtype = torch.bfloat16)
    tensors, decoded = {}, {}
    for key, value in H.read_safetensors_dir(plain).items():
        base = key[: -len(".weight")]
        if not base.endswith("_proj"):
            tensors[key] = decoded[key] = value.contiguous()
            continue
        SCB = value.float().abs().amax(1)
        codes = (value.float() / SCB[:, None] * 127).round().to(torch.int8)
        tensors[key], tensors[base + ".SCB"] = codes, SCB
        tensors[base + ".weight_format"] = torch.tensor(0, dtype = torch.uint8)
        decoded[key] = (codes.float() * (SCB[:, None] / 127)).to(torch.bfloat16)
        if kind == "bitsandbytes": continue
        del tensors[base + ".SCB"], tensors[base + ".weight_format"]
        groups = 2 if kind == "groups" else 1
        rows = value.float().reshape(value.shape[0], groups, -1)
        low, high = rows.amin(-1).clamp(max = 0), rows.amax(-1).clamp(min = 0)
        scale = ((high - low) / 255 if kind == "static" else rows.abs().amax(-1) / 127).to(torch.bfloat16)
        zero = (-128 - low / scale.float()).round().clamp(-128, 127) if kind == "static" else torch.zeros_like(low)
        codes = (rows / scale.float()[..., None] + zero[..., None]).round().clamp(-128, 127)
        decoded[key] = ((codes - zero[..., None]) * scale.float()[..., None]).reshape(value.shape).to(torch.bfloat16)
        tensors[key], tensors[base + ".weight_scale"] = codes.reshape(value.shape).to(torch.int8), scale
        if kind == "static":
            tensors[base + ".weight_zero_point"] = zero.to(torch.int8)
            tensors[base + ".input_scale"], tensors[base + ".input_zero_point"] = torch.ones(1), torch.zeros(1, dtype = torch.int8)
    tensors["model.other_codes.weight"] = torch.arange(6, dtype = torch.int8).reshape(2, 3)  # no scale: not ours
    decoded["model.other_codes.weight"] = tensors["model.other_codes.weight"].clone()
    with open(os.path.join(plain, "config.json")) as f:
        config = json.load(f)
    quant = {"quant_method": "bitsandbytes", "load_in_8bit": True, "load_in_4bit": False, "bnb_4bit_quant_type": "fp4",
             "llm_int8_threshold": 6.0, "llm_int8_skip_modules": None}
    if kind != "bitsandbytes":
        weights = {"num_bits": 8, "type": "int", "strategy": "group" if kind == "groups" else "channel", "symmetric": kind != "static"}
        quant = {"quant_method": "compressed-tensors", "format": "int-quantized", "quantization_status": "compressed", "ignore": ["lm_head"],
                 "config_groups": {"group_0": {"targets": ["Linear"], "weights": weights}}}
    for folder, extra in ((packed, {"quantization_config": quant}), (decoded_dir, {})):
        os.makedirs(folder)
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump({**config, **extra}, f)
    save_file(decoded, os.path.join(decoded_dir, "model.safetensors"), metadata = {"format": "pt"})
    if not sharded:
        save_file(tensors, os.path.join(packed, "model.safetensors"), metadata = {"format": "pt"})
        return packed, decoded_dir
    # MLP scales go in the shard after their codes, attention scales in the shard before.
    where = {k: _SHARDS[("mlp" in k) == k.endswith((".SCB", "_scale", "_zero_point"))] for k in tensors}
    for shard in _SHARDS:
        save_file({k: v for k, v in tensors.items() if where[k] == shard}, os.path.join(packed, shard), metadata = {"format": "pt"})
    with open(os.path.join(packed, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": where}, f)
    return packed, decoded_dir


@pytest.mark.parametrize("kind", ["bitsandbytes", "channel", "groups", "static"])
@pytest.mark.parametrize("scenario", ["attn_only", "full"])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("family", ["llama", "qwen3_moe"])
def test_the_codes_are_decoded_before_the_merge(family, sharded, scenario, kind, tmp_path):
    from transformers import AutoModelForCausalLM

    spec = H.make_spec(family)
    packed, decoded_dir = _checkpoint(str(tmp_path), spec, sharded, kind)
    model = AutoModelForCausalLM.from_pretrained(decoded_dir, torch_dtype = torch.bfloat16)
    model.config._name_or_path = packed
    peft = H.attach_lora(model, spec, scenario)
    adapted = H.extract_adapted(peft)
    out = str(tmp_path / "out")
    H.run_merge(peft, packed, out, save_dtype = torch.bfloat16)
    decoded = H.read_safetensors_dir(decoded_dir)
    assert set(H.read_safetensors_dir(out)) == set(decoded)
    with open(os.path.join(out, "config.json")) as f:
        assert "quantization_config" not in json.load(f)
    if sharded:
        with open(os.path.join(out, "model.safetensors.index.json")) as f:
            assert set(json.load(f)["weight_map"]) == set(decoded)
    H.assert_merge_correct(
        family = family, base_tensors = decoded, out_dir = out, save_dtype = torch.bfloat16, adapted = adapted, base_dir = decoded_dir,
    )
