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

from __future__ import annotations

import json
import os

import pytest
import torch

import _merge_e2e_helpers as H
from safetensors.torch import save_file
from unsloth_zoo import saving_utils

_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _checkpoint(tmp_path, quant, shards = 1, nested = False):
    H.set_offline_cpu_env()
    spec, plain, folder = H.make_spec("llama"), str(tmp_path / "plain"), str(tmp_path / "packed")
    model = H.build_and_save_base(spec, plain, dtype = torch.bfloat16)
    tensors = {}
    for key, value in H.read_safetensors_dir(plain).items():
        if key.endswith("_proj.weight"):
            base = key[: -len(".weight")]
            tensors[base + ".qweight"] = torch.zeros(value.shape[1] // 8, value.shape[0], dtype = torch.int32)
            tensors[base + ".qzeros"] = torch.zeros(1, value.shape[0] // 8, dtype = torch.int32)
            tensors[base + ".scales"] = torch.ones(1, value.shape[0], dtype = torch.float16)
        else:
            tensors[key] = value.contiguous()
    with open(f"{plain}/config.json") as f:
        config = json.load(f)
    os.makedirs(folder)
    with open(f"{folder}/config.json", "w") as f:
        json.dump({**config, **({"text_config": {"quantization_config": quant}} if nested else {"quantization_config": quant})}, f)
    if shards == 1:
        save_file(tensors, f"{folder}/model.safetensors", metadata = {"format": "pt"})
    else:
        where = {k: _SHARDS[i % 2] for i, k in enumerate(sorted(tensors))}
        for name in _SHARDS:
            save_file({k: v for k, v in tensors.items() if where[k] == name}, f"{folder}/{name}", metadata = {"format": "pt"})
        with open(f"{folder}/model.safetensors.index.json", "w") as f:
            json.dump({"metadata": {}, "weight_map": where}, f)
    model.config._name_or_path = folder
    return H.attach_lora(model, spec, "full"), folder


def _merge(peft_model, folder, out, method, **kwargs):
    return saving_utils.merge_and_overwrite_lora(
        get_model_name = lambda *a, **k: folder, model = peft_model, tokenizer = None, save_directory = out,
        save_method = method, **{"push_to_hub": False, "output_dtype": torch.bfloat16, **kwargs},
    )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("shards", [1, 2])
@pytest.mark.parametrize("quant, why", [
    ({"quant_method": "gptq", "bits": 4, "checkpoint_format": "marlin"}, "marlin"),
    ({"quant_method": "gptq", "bits": 4, "rotation": "hadamard"}, "rotated"),
    ({"quant_method": "awq", "bits": 4, "version": "gemv"}, "gemv"),
    ({"quant_method": "eetq"}, "EETQ"),
], ids = ["marlin", "rotated", "gemv", "eetq"])
def test_a_layout_it_cannot_decode_is_refused_before_anything_is_written(tmp_path, quant, why, shards, nested):
    peft_model, folder = _checkpoint(tmp_path, quant, shards, nested)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match = f"(?s)is a checkpoint packed with.*{why if why.islower() else ''}.*Nothing was written.*save_pretrained.*16-bit model"):
        _merge(peft_model, folder, str(out), "merged_16bit")
    assert not out.exists()


@pytest.mark.parametrize("method", sorted(saving_utils._PACKED_QUANT_METHODS - {"gptq", "awq"}))
def test_every_other_packed_method_is_refused(method):
    spellings = {method, method.upper(), method.replace("-", "_"), f"intel/{method}"}
    for quant in [{"quant_method": name} for name in spellings]:
        with pytest.raises(RuntimeError, match = "cannot be merged"):
            saving_utils._refuse_packed_quant_base(quant, "org/model", "merged_16bit")


@pytest.mark.parametrize("method", ["hqq", "torchao", "bitnet"])
def test_peft_still_merges_into_the_loaded_layers(method):
    saving_utils._refuse_packed_quant_base({"quant_method": method}, "org/model", "merged_4bit")


@pytest.mark.parametrize("quant", [
    None, {}, {"quant_method": "bitsandbytes", "load_in_8bit": True}, {"quant_method": "compressed-tensors"},
    {"quant_method": "fp8"}, {"quant_method": "fbgemm_fp8"}, {"quant_method": "mxfp4"},
    {"quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": "online"},
])
def test_what_the_merge_decodes_is_not_refused(quant):
    saving_utils._refuse_packed_quant_base(quant, "org/model", "merged_16bit")


def test_a_config_object_is_read_like_its_dict():
    from types import SimpleNamespace

    online = SimpleNamespace(quant_method = "bitnet", quantization_mode = "online")
    saving_utils._refuse_packed_quant_base(online, "org/model", "merged_16bit")
    with pytest.raises(RuntimeError, match = "BITNET"):
        saving_utils._refuse_packed_quant_base({"quant_method": "bitnet"}, "org/model", "merged_16bit")
    with pytest.raises(RuntimeError, match = "GPTQ"):
        saving_utils._refuse_packed_quant_base(SimpleNamespace(quant_method = "gptq"), "org/model", "merged_4bit")


def test_a_push_creates_no_repository(tmp_path, monkeypatch):
    peft_model, folder = _checkpoint(tmp_path, {"quant_method": "eetq"})
    monkeypatch.setattr(saving_utils, "create_huggingface_repo", lambda *a, **k: pytest.fail("the repository was created"))
    with pytest.raises(RuntimeError, match = "Nothing was written"):
        _merge(peft_model, folder, "someone/merged", "merged_16bit", push_to_hub = True, token = "x")


def test_a_16_bit_original_is_still_merged(tmp_path):
    """The base name can resolve to the 16-bit model: that one takes the LoRA."""
    peft_model, _ = _checkpoint(tmp_path, {"quant_method": "gptq", "bits": 4})
    out = str(tmp_path / "out")
    _merge(peft_model, str(tmp_path / "plain"), out, "merged_16bit")
    base, adapted = H.read_safetensors_dir(str(tmp_path / "plain")), H.extract_adapted(peft_model)
    H.assert_merge_correct(family = "llama", base_tensors = base, out_dir = out, save_dtype = torch.bfloat16, adapted = adapted)


@pytest.mark.parametrize("save_method", ["merged_4bit", "forced_merged_4bit"])
@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_the_in_place_4bit_merge_is_refused_too(tmp_path, method, save_method):
    quant = {"quant_method": method, "bits": 4}
    peft_model, folder = _checkpoint(tmp_path, quant)
    peft_model.config.quantization_config = quant
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match = f"is a checkpoint packed with {method.upper()}.*merged_16bit"):
        _merge(peft_model, folder, str(out), save_method)
    assert not out.exists()


@pytest.mark.parametrize("save", ["save_pretrained_merged", "push_to_hub_merged", "save_pretrained_gguf"])
def test_the_cpu_exports_name_the_format(tmp_path, monkeypatch, save):
    from unsloth_zoo.cpu import loader

    quant = {"quant_method": "eetq"}
    peft_model, _ = _checkpoint(tmp_path, quant)
    peft_model.config.quantization_config = quant
    monkeypatch.setattr(loader, "_refuse_public_repo_for_private_push", lambda *a: None)
    out = tmp_path / "out"
    with pytest.raises(NotImplementedError, match = "eetq checkpoint.*Nothing was"):
        getattr(loader, save)(peft_model, str(out) if save != "push_to_hub_merged" else "someone/merged", None)
    assert not out.exists() or not [f for _, _, files in os.walk(out) for f in files]
