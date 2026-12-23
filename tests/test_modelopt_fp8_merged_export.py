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

"""merged_16bit of an NVIDIA ModelOpt FP8 checkpoint laid out as nvidia/Llama-3.1-8B-Instruct-FP8: per tensor scales, KV
cache scales in another shard than their projection, and the format declared only in hf_quant_config.json."""
from __future__ import annotations

import json
import os
import shutil

import pytest
import torch

if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("float8_e4m3fn unavailable", allow_module_level = True)

import _merge_e2e_helpers as H
from safetensors.torch import save_file

from unsloth_zoo import saving_utils

_BLOCK = {"quant_algo": "FP8", "kv_cache_quant_algo": "FP8", "exclude_modules": ["lm_head"]}
_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _checkpoint(root, spec, standalone, kv_on_parent):
    """(FP8 folder, {key: decoded bf16 tensor}, folder holding that decoded checkpoint)."""
    plain, packed, decoded_dir = (os.path.join(root, n) for n in ("plain", "tiny-FP8", "decoded"))
    H.set_offline_cpu_env()
    H.build_and_save_base(spec, plain, dtype = torch.bfloat16)
    tensors, decoded = {}, {}
    for key, value in H.read_safetensors_dir(plain).items():
        base = key[: -len(".weight")]
        if not base.endswith("_proj"):
            tensors[key] = decoded[key] = value.contiguous()
            continue
        scale = value.float().abs().max() / 448
        tensors[key] = (value.float() / scale).to(torch.float8_e4m3fn)
        decoded[key] = (tensors[key].float() * scale).to(torch.bfloat16)
        tensors[base + ".weight_scale"], tensors[base + ".input_scale"] = scale, torch.tensor(0.05)
        for name in ("k", "v"):
            if base.endswith(f"self_attn.{name}_proj"):
                owner = base.rpartition(".")[0] if kv_on_parent else base
                tensors[f"{owner}.{name}_scale"] = torch.tensor(0.0625)
    with open(os.path.join(plain, "config.json")) as f:
        config = json.load(f)
    for folder, state in ((packed, None), (decoded_dir, decoded)):
        os.makedirs(folder)
        with open(os.path.join(folder, "config.json"), "w") as f:
            quant = {} if standalone or state else {"quantization_config": {
                "quant_method": "modelopt", "quant_algo": "FP8", "ignore": ["lm_head"],
                "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
            }}
            json.dump({**config, **quant}, f)
        if state:
            save_file(state, os.path.join(folder, "model.safetensors"), metadata = {"format": "pt"})
    with open(os.path.join(packed, "hf_quant_config.json"), "w") as f:
        json.dump({"producer": {"name": "modelopt", "version": "0.27.0"}, "quantization": _BLOCK}, f)
    weight_map = {k: _SHARDS[k.endswith((".k_scale", ".v_scale")) or "mlp" in k] for k in tensors}
    for shard in _SHARDS:
        save_file({k: v for k, v in tensors.items() if weight_map[k] == shard}, os.path.join(packed, shard), metadata = {"format": "pt"})
    with open(os.path.join(packed, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    return packed, decoded, decoded_dir


def _lora_on(spec, packed, decoded_dir, monkeypatch):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(decoded_dir, torch_dtype = torch.bfloat16)
    model.config._name_or_path = packed
    # Unsloth teaches this check about ModelOpt when it loads such a checkpoint.
    status = saving_utils.check_model_quantization_status
    monkeypatch.setattr(
        saving_utils, "check_model_quantization_status",
        lambda name, *a, **k: (True, "fp8") if str(name) == packed else status(name, *a, **k),
    )
    return H.attach_lora(model, spec, "attn_only")


def test_refused_in_place_merge_keeps_the_format_marker(tmp_path, monkeypatch):
    spec = H.make_spec("llama")
    packed, _, decoded_dir = _checkpoint(str(tmp_path), spec, True, False)
    peft = _lora_on(spec, packed, decoded_dir, monkeypatch)
    before = H.read_safetensors_dir(packed)

    def refuse(*args, **kwargs):
        raise RuntimeError("not enough disk")
    monkeypatch.setattr(saving_utils, "_check_disk_for_dequantized_export", refuse)
    with pytest.raises(RuntimeError, match = "not enough disk"):
        H.run_merge(peft, packed, packed, save_dtype = torch.bfloat16)
    after = H.read_safetensors_dir(packed)
    assert {k: v.dtype for k, v in after.items()} == {k: v.dtype for k, v in before.items()}
    assert os.path.exists(os.path.join(packed, "hf_quant_config.json"))


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("standalone, kv_on_parent", [(True, False), (True, True), (False, False)])
def test_only_16bit_weights_are_left(standalone, kv_on_parent, in_place, tmp_path, monkeypatch):
    spec = H.make_spec("llama")
    packed, decoded, decoded_dir = _checkpoint(str(tmp_path), spec, standalone, kv_on_parent)
    peft = _lora_on(spec, packed, decoded_dir, monkeypatch)
    adapted = H.extract_adapted(peft)
    out = packed if in_place else str(tmp_path / "out")
    if not in_place:  # an earlier copy of the quantized checkpoint
        os.makedirs(out)
        shutil.copy(os.path.join(packed, "hf_quant_config.json"), out)
    H.run_merge(peft, packed, out, save_dtype = torch.bfloat16)
    assert set(H.read_safetensors_dir(out)) == set(decoded)
    with open(os.path.join(out, "model.safetensors.index.json")) as f:
        assert set(json.load(f)["weight_map"]) == set(decoded)
    assert not os.path.exists(os.path.join(out, "hf_quant_config.json"))
    with open(os.path.join(out, "config.json")) as f:
        assert "quantization_config" not in json.load(f)
    H.assert_merge_correct(
        family = "llama", base_tensors = decoded, out_dir = out, save_dtype = torch.bfloat16, adapted = adapted, base_dir = decoded_dir,
    )
