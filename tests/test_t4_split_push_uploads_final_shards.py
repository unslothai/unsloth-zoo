# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from unsloth_zoo import saving_utils
from unsloth_zoo.saving_utils import merge_and_overwrite_lora, renumber_safetensor_files

TARGET = "fakeuser/merged"


def _tiny_llama_dir(path):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 4,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64,
        tie_word_embeddings = False,
    )
    LlamaForCausalLM(config).save_pretrained(path, safe_serialization = True)
    assert sorted(f for f in os.listdir(path) if f.endswith(".safetensors")) == ["model.safetensors"]
    return path


def _peft_model(path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype = torch.float32)
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name: param.normal_(0, 0.01)
    return model


@pytest.fixture
def hub_events(monkeypatch, tmp_path):
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")
    from huggingface_hub import HfApi, ModelCard

    events = []
    snapshots = []
    events_snapshots = (events, snapshots)

    def upload_folder(self, *args, folder_path = None, **kwargs):
        names = set()
        for root, _, files in os.walk(folder_path):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), folder_path)
                if not rel.startswith(".cache"): names.add(rel)
        # A finished push removes the local folder, so snapshot it at upload.
        snapshot = {}
        for name in names:
            path = os.path.join(folder_path, name)
            if name.endswith(".safetensors"): snapshot[name] = set(load_file(path))
            elif name == "model.safetensors.index.json":
                with open(path) as f: snapshot[name] = json.load(f)
        events.append(("folder", names))
        snapshots.append(snapshot)

    def upload_file(self, *args, path_or_fileobj = None, path_in_repo = None, **kwargs):
        if not os.path.isfile(path_or_fileobj):
            raise ValueError(f"Provided path: '{path_or_fileobj}' is not a file on the local file system")
        events.append(("file", path_in_repo))

    class _Info:
        private = True

    monkeypatch.setattr(HfApi, "upload_folder", upload_folder)
    monkeypatch.setattr(HfApi, "upload_file", upload_file)
    monkeypatch.setattr(HfApi, "create_repo", lambda self, *a, **k: f"https://huggingface.co/{TARGET}")
    monkeypatch.setattr(HfApi, "repo_info", lambda self, *a, **k: _Info())
    monkeypatch.setattr(HfApi, "list_repo_files", lambda self, *a, **k: [])
    monkeypatch.setattr(HfApi, "create_commit", lambda self, *a, **k: pytest.fail("nothing to delete"))
    monkeypatch.setattr(ModelCard, "push_to_hub", lambda self, *a, **k: None)
    monkeypatch.chdir(tmp_path)
    return events_snapshots


def _as_t4_with_large_single_shard(monkeypatch):
    # Only the 6 GB size is faked; the real should_split_shards decides.
    monkeypatch.setattr(saving_utils, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "Tesla T4")
    real_should_split = saving_utils.should_split_shards
    monkeypatch.setattr(
        saving_utils, "should_split_shards",
        lambda is_t4, config, files, max_size_in_bytes = 0: real_should_split(is_t4, config, files, 6 * 1024**3),
    )
    # Split the tiny shard as the 1.5 GB limit splits a real one.
    real_split = saving_utils.split_safetensor_file
    monkeypatch.setattr(
        saving_utils, "split_safetensor_file",
        lambda filename, save_directory, max_shard_size_gb = 2: real_split(filename, save_directory, 40_000 / 1024**3),
    )


def _shards_on_disk(directory):
    return {f for f in os.listdir(directory) if f.endswith(".safetensors")}


def _final_folder_shards(snapshots):
    return {name: keys for name, keys in snapshots[-1].items() if name.endswith(".safetensors")}


def test_t4_split_push_uploads_the_split_shards(hub_events, tmp_path, monkeypatch):
    events, snapshots = hub_events
    base = _tiny_llama_dir(str(tmp_path / "base"))
    model = _peft_model(base)
    _as_t4_with_large_single_shard(monkeypatch)
    merge_and_overwrite_lora(
        lambda *a, **k: base, model, tokenizer = None, save_directory = TARGET,
        push_to_hub = True, token = "hf_fake", save_method = "merged_16bit", low_disk_space_usage = False,
    )
    assert events[-1][0] == "folder"
    final = _final_folder_shards(snapshots)
    assert len(final) > 1 and "model.safetensors" not in final, sorted(final)
    uploaded = {x for kind, x in events if kind == "file" and x.endswith(".safetensors")}
    assert uploaded == set(final), (uploaded, set(final))
    weight_map = snapshots[-1]["model.safetensors.index.json"]["weight_map"]
    assert set(weight_map.values()) == set(final)
    for shard, keys in final.items():
        for key in keys:
            assert weight_map[key] == shard


def test_push_without_split_uploads_the_original_shard(hub_events, tmp_path):
    events, snapshots = hub_events
    base = _tiny_llama_dir(str(tmp_path / "base"))
    merge_and_overwrite_lora(
        lambda *a, **k: base, _peft_model(base), tokenizer = None, save_directory = TARGET,
        push_to_hub = True, token = "hf_fake", save_method = "merged_16bit", low_disk_space_usage = False,
    )
    shard_uploads = [x for kind, x in events if kind == "file" and x.endswith(".safetensors")]
    assert shard_uploads == ["model.safetensors"]
    assert set(_final_folder_shards(snapshots)) == {"model.safetensors"}


@pytest.mark.parametrize("order", [[2, 1], [3, 1, 2], [2, 3, 1], [3, 2, 1]])
def test_renumber_keeps_every_shard_in_any_listing_order(tmp_path, order):
    total = len(order)
    names = [f"model-{i:05d}-of-{total:05d}.safetensors" for i in order]
    for i, name in zip(order, names):
        save_file({f"w{i}": torch.full((2,), float(i))}, str(tmp_path / name))
    result = renumber_safetensor_files(names, str(tmp_path))
    assert _shards_on_disk(str(tmp_path)) == set(result)
    keys = set()
    for name in result:
        keys |= set(load_file(str(tmp_path / name)))
    assert keys == {f"w{i}" for i in order}
