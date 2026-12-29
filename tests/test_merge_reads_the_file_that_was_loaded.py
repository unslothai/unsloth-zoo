# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""model.safetensors beside the shards of another save: transformers loads the single file, so the merge must read it."""

import json
import os
import shutil

import pytest
import torch
from safetensors.torch import load_file

import _merge_e2e_helpers as H
from test_merge_index_subfolder_shards import REPO, _fake_hub, _merge
from unsloth_zoo import saving_utils as S

FAMILY = "llama"


def _both_layouts(folder):
    """An earlier save in shards, then a later one of the same model in one file."""
    from transformers import AutoModelForCausalLM

    H.set_offline_cpu_env()
    config = H.make_spec(FAMILY).config
    torch.manual_seed(1)
    AutoModelForCausalLM.from_config(config).to(torch.float32).save_pretrained(folder, max_shard_size = "20KB")
    single = folder + "_single"
    torch.manual_seed(2)
    AutoModelForCausalLM.from_config(config).to(torch.float32).save_pretrained(single)
    shutil.copyfile(os.path.join(single, "model.safetensors"), os.path.join(folder, "model.safetensors"))
    index = json.load(open(os.path.join(folder, "model.safetensors.index.json")))
    shards = set(index["weight_map"].values())
    assert len(shards) > 1 and "model.safetensors" not in shards
    return folder, shards


def _with_lora(folder, name = None):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(folder, dtype = torch.float32)
    model.config._name_or_path = name or folder
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"]))
    H.seed_lora(model)
    return model


def _weights(folder):
    return {k: v for f in os.listdir(folder) if f.endswith(".safetensors") for k, v in load_file(os.path.join(folder, f)).items()}


def _expected(model):
    return {k: v.clone() for k, v in model.merge_and_unload().state_dict().items()}


def _assert_same(folder, want):
    got = _weights(folder)
    assert set(got) <= set(want) and len(got) > 5
    assert [k for k, v in got.items() if not torch.allclose(v.float(), want[k].float(), atol = 1e-5)] == []


@pytest.mark.parametrize("where", ["folder", "hub"])
def test_the_merge_reads_the_single_file(monkeypatch, tmp_path, where):
    base, _ = _both_layouts(str(tmp_path / "base"))
    if where == "hub":
        import huggingface_hub
        _fake_hub(monkeypatch, base)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", S.hf_hub_download)  # reads the index
    name = base if where == "folder" else REPO
    model, out = _with_lora(base, name), str(tmp_path / "out")
    _merge(model, name, out)
    assert [f for f in os.listdir(out) if "safetensors" in f] == ["model.safetensors"]
    _assert_same(out, _expected(model))


def test_a_config_that_names_the_index_keeps_the_shards(tmp_path):
    base, shards = _both_layouts(str(tmp_path / "base"))
    path = os.path.join(base, "config.json")
    config = json.load(open(path))
    json.dump({**config, "transformers_weights": "model.safetensors.index.json"}, open(path, "w"))
    os.rename(os.path.join(base, "model.safetensors"), str(tmp_path / "aside"))
    model = _with_lora(base)
    os.rename(str(tmp_path / "aside"), os.path.join(base, "model.safetensors"))
    model.config.transformers_weights = "model.safetensors.index.json"
    out = str(tmp_path / "out")
    _merge(model, base, out)
    assert {f for f in os.listdir(out) if f.endswith(".safetensors")} == shards
    _assert_same(out, _expected(model))


def test_shards_missing_beside_the_single_file_do_not_matter(tmp_path):
    base, shards = _both_layouts(str(tmp_path / "base"))
    os.remove(os.path.join(base, sorted(shards)[0]))
    assert S._local_snapshot_is_complete(base) is True
    model, out = _with_lora(base), str(tmp_path / "out")
    _merge(model, base, out)
    _assert_same(out, _expected(model))
    os.remove(os.path.join(base, "model.safetensors"))
    assert S._local_snapshot_is_complete(base) is False
