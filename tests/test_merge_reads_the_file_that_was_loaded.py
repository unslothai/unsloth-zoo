# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""model.safetensors beside the shards of another save: transformers loads the single file, so the merge must read it."""

import json
import os
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

import _merge_e2e_helpers as H
from test_float32_export_of_quantized_checkpoints import _FORMATS, _write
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


@pytest.mark.parametrize("why", ["config", "vllm"])
def test_a_model_loaded_from_the_index_keeps_the_shards(tmp_path, why):
    base, shards = _both_layouts(str(tmp_path / "base"))
    single, aside = os.path.join(base, "model.safetensors"), str(tmp_path / "aside")
    os.rename(single, aside)
    model = _with_lora(base)
    os.rename(aside, single)
    if why == "vllm":
        model.vllm_engine = object()
    else:
        model.config.transformers_weights = "model.safetensors.index.json"
    out = str(tmp_path / "out")
    _merge(model, base, out)
    assert {f for f in os.listdir(out) if f.endswith(".safetensors")} == shards
    _assert_same(out, _expected(model))


def test_a_named_file_beside_another_save_is_refused(tmp_path):
    base, _ = _both_layouts(str(tmp_path / "base"))
    os.rename(os.path.join(base, "model.safetensors"), os.path.join(base, "named.safetensors"))
    model, out = _with_lora(base), tmp_path / "out"
    model.config.transformers_weights = "named.safetensors"
    with pytest.raises(RuntimeError, match = "loaded from `named.safetensors`"):
        _merge(model, base, str(out))
    assert not list(tmp_path.glob("out/*"))


@pytest.mark.parametrize("other", ["model-00001-of-00002.safetensors", "model.fp16.safetensors", "model.fp16-00001-of-00002.safetensors"])
def test_another_save_without_an_index_is_not_merged(tmp_path, other):
    base, shards = _both_layouts(str(tmp_path / "base"))
    os.rename(os.path.join(base, sorted(shards)[0]), str(tmp_path / other))
    for name in [*shards, "model.safetensors.index.json"]:
        if os.path.exists(os.path.join(base, name)): os.remove(os.path.join(base, name))
    os.rename(str(tmp_path / other), os.path.join(base, other))
    model, out = _with_lora(base), str(tmp_path / "out")
    _merge(model, base, out)
    assert [f for f in os.listdir(out) if "safetensors" in f] == ["model.safetensors"]
    _assert_same(out, _expected(model))


@pytest.mark.parametrize("kind", ["fp8", "block_fp8", "llm_int8", "nvfp4", "mxfp4"])
def test_a_quantized_base_is_decoded_from_the_single_file(tmp_path, kind):
    H.set_offline_cpu_env()
    spec, plain, base, out = H.make_spec(FAMILY), str(tmp_path / "plain"), str(tmp_path / "base"), str(tmp_path / "out")
    model = H.build_and_save_base(spec, plain, dtype = torch.bfloat16)
    pack, quant = _FORMATS[kind]
    saves = []
    for scale in (3.0, 1.0):  # the earlier save, then the loaded one
        tensors, decoded = {}, {}
        for key, value in H.read_safetensors_dir(plain).items():
            tensors[key], decoded[key] = value, value.float()
            if key.endswith("_proj.weight"):
                del tensors[key]
                state, decoded[key] = pack(value.float() * scale)
                tensors.update({key[: -len("weight")] + name: v for name, v in state.items()})
        saves.append(tensors)
    with open(os.path.join(plain, "config.json")) as f:
        _write(base, json.load(f), saves[0], quant)
    save_file({k: v.contiguous() for k, v in saves[1].items()}, os.path.join(base, "model.safetensors"), metadata = {"format": "pt"})
    model.config._name_or_path = base
    peft = H.attach_lora(model, spec, "full")
    _merge(peft, base, out)
    assert [f for f in os.listdir(out) if "safetensors" in f] == ["model.safetensors"]
    H.assert_merge_correct(family = FAMILY, base_tensors = decoded, out_dir = out, save_dtype = torch.float32, adapted = H.extract_adapted(peft), base_dir = plain)


def test_the_cached_revision_is_read_the_same_way(monkeypatch, tmp_path):
    from test_merge_offline_cached_base import REPO as CACHED, REVISION, _offline_cache

    base, shards = _both_layouts(str(tmp_path / "base"))
    os.remove(os.path.join(base, sorted(shards)[0]))  # the load downloaded only the single file
    model, out = _with_lora(base, CACHED), str(tmp_path / "out")
    model.config._commit_hash = REVISION
    _offline_cache(monkeypatch, tmp_path, base)
    _merge(model, CACHED, out)
    _assert_same(out, _expected(model))


@pytest.mark.parametrize("sharded_first", [True, False])
def test_a_second_export_leaves_no_file_of_the_first(tmp_path, sharded_first):
    base, shards = _both_layouts(str(tmp_path / "base"))
    model, out = _with_lora(base), str(tmp_path / "out")
    sharded = str(tmp_path / "sharded")
    shutil.copytree(base, sharded)
    os.remove(os.path.join(sharded, "model.safetensors"))
    for source in (sharded, base) if sharded_first else (base, sharded):
        _merge(model, source, out)
    want = {"model.safetensors"} if sharded_first else shards | {"model.safetensors.index.json"}
    assert {f for f in os.listdir(out) if "safetensors" in f} == want
    if sharded_first: _assert_same(out, _expected(model))


def test_a_merge_into_a_folder_with_two_saves_is_refused(tmp_path):
    base, _ = _both_layouts(str(tmp_path / "base"))
    model, before = _with_lora(base), {f: open(os.path.join(base, f), "rb").read() for f in os.listdir(base)}
    with pytest.raises(RuntimeError, match = "two saves"):
        _merge(model, base, base)
    assert {f: open(os.path.join(base, f), "rb").read() for f in os.listdir(base)} == before


def test_shards_missing_beside_the_single_file_do_not_matter(tmp_path):
    base, shards = _both_layouts(str(tmp_path / "base"))
    os.remove(os.path.join(base, sorted(shards)[0]))
    assert S._local_snapshot_is_complete(base) is True
    model, out = _with_lora(base), str(tmp_path / "out")
    _merge(model, base, out)
    _assert_same(out, _expected(model))
    os.remove(os.path.join(base, "model.safetensors"))
    assert S._local_snapshot_is_complete(base) is False
