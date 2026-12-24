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

"""merged_16bit of a checkpoint saved with load_in_8bit = True (bitsandbytes LLM.int8): `<base>.weight` holds int8 codes
and `<base>.SCB` each row's absmax. The codes went into the merged model as if they were the weight."""
from __future__ import annotations

import json
import os

import pytest
import torch

import _merge_e2e_helpers as H
from safetensors.torch import save_file

_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _checkpoint(root, spec, sharded):
    """(LLM.int8 folder, folder holding the same weights decoded to bf16)."""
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
    tensors["model.other_codes.weight"] = torch.arange(6, dtype = torch.int8).reshape(2, 3)  # no SCB: not ours
    decoded["model.other_codes.weight"] = tensors["model.other_codes.weight"].clone()
    with open(os.path.join(plain, "config.json")) as f:
        config = json.load(f)
    quant = {"quant_method": "bitsandbytes", "load_in_8bit": True, "load_in_4bit": False, "bnb_4bit_quant_type": "fp4",
             "llm_int8_threshold": 6.0, "llm_int8_skip_modules": None}
    for folder, extra in ((packed, {"quantization_config": quant}), (decoded_dir, {})):
        os.makedirs(folder)
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump({**config, **extra}, f)
    save_file(decoded, os.path.join(decoded_dir, "model.safetensors"), metadata = {"format": "pt"})
    if not sharded:
        save_file(tensors, os.path.join(packed, "model.safetensors"), metadata = {"format": "pt"})
        return packed, decoded_dir
    # Scales of the attention in the shard before their codes, those of the MLP in the one after them.
    where = {k: _SHARDS[("mlp" in k) == k.endswith(".SCB")] for k in tensors}
    for shard in _SHARDS:
        save_file({k: v for k, v in tensors.items() if where[k] == shard}, os.path.join(packed, shard), metadata = {"format": "pt"})
    with open(os.path.join(packed, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": where}, f)
    return packed, decoded_dir


@pytest.mark.parametrize("scenario", ["attn_only", "full"])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("family", ["llama", "qwen3_moe"])
def test_the_codes_are_decoded_before_the_merge(family, sharded, scenario, tmp_path):
    from transformers import AutoModelForCausalLM

    spec = H.make_spec(family)
    packed, decoded_dir = _checkpoint(str(tmp_path), spec, sharded)
    model = AutoModelForCausalLM.from_pretrained(decoded_dir, torch_dtype = torch.bfloat16)
    model.config._name_or_path = packed
    peft = H.attach_lora(model, spec, scenario)
    adapted = H.extract_adapted(peft)
    out = str(tmp_path / "out")
    H.run_merge(peft, packed, out, save_dtype = torch.bfloat16)
    decoded = H.read_safetensors_dir(decoded_dir)
    assert set(H.read_safetensors_dir(out)) == set(decoded)  # no SCB, no weight_format
    with open(os.path.join(out, "config.json")) as f:
        assert "quantization_config" not in json.load(f)
    if sharded:
        with open(os.path.join(out, "model.safetensors.index.json")) as f:
            assert set(json.load(f)["weight_map"]) == set(decoded)
    H.assert_merge_correct(
        family = family, base_tensors = decoded, out_dir = out, save_dtype = torch.bfloat16, adapted = adapted, base_dir = decoded_dir,
    )
