# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import functools
import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from unsloth_zoo import saving_utils
from unsloth_zoo.saving_utils import merge_and_overwrite_lora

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
    # The old split asked for the card's name and for one file above 5 GB: raising = False, as it is gone.
    monkeypatch.setattr(saving_utils, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: "Tesla T4")
    monkeypatch.setattr(saving_utils, "should_split_shards", lambda *a, **k: True, raising = False)
    real_split = getattr(saving_utils, "split_safetensor_file", None)
    monkeypatch.setattr(
        saving_utils, "split_safetensor_file",
        lambda filename, save_directory, max_shard_size_gb = 2: real_split(filename, save_directory, 40_000 / 1024**3),
        raising = False,
    )


def _shards_on_disk(directory):
    return {f for f in os.listdir(directory) if f.endswith(".safetensors")}


def _final_folder_shards(snapshots):
    return {name: keys for name, keys in snapshots[-1].items() if name.endswith(".safetensors")}


def test_t4_push_keeps_the_single_file_of_the_base(hub_events, tmp_path, monkeypatch):
    events, snapshots = hub_events
    base = _tiny_llama_dir(str(tmp_path / "base"))
    model = _peft_model(base)
    _as_t4_with_large_single_shard(monkeypatch)
    merge_and_overwrite_lora(
        lambda *a, **k: base, model, tokenizer = None, save_directory = TARGET,
        push_to_hub = True, token = "hf_fake", save_method = "merged_16bit", low_disk_space_usage = False,
    )
    assert set(_final_folder_shards(snapshots)) == {"model.safetensors"}
    assert "model.safetensors.index.json" not in snapshots[-1]
    uploaded = [x for kind, x in events if kind == "file" and x.endswith(".safetensors")]
    assert uploaded == ["model.safetensors"]


def test_t4_merge_equals_the_merge_on_other_cards_and_writes_the_shard_once(tmp_path, monkeypatch):
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")
    base = _tiny_llama_dir(str(tmp_path / "base"))
    model = _peft_model(base)
    writers = []
    real_writer = saving_utils._SinglePassShardWriter
    monkeypatch.setattr(saving_utils, "_SinglePassShardWriter", lambda *a: writers.append(a) or real_writer(*a))

    def export(name):
        merge_and_overwrite_lora(
            lambda *a, **k: base, model, tokenizer = None, save_directory = str(tmp_path / name),
            push_to_hub = False, save_method = "merged_16bit",
        )
        return tmp_path / name

    other = export("other")
    # A folder that an older version filled on a T4: its pieces and their index must not stay.
    t4 = tmp_path / "t4"
    t4.mkdir()
    names = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)] + ["temp_split_0a1b2c3d_000.safetensors"]
    for name in names: save_file({"old": torch.zeros(2)}, str(t4 / name))
    (t4 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"old": names[0]}}))
    _as_t4_with_large_single_shard(monkeypatch)
    export("t4")
    assert _shards_on_disk(str(t4)) == {"model.safetensors"}
    assert not (t4 / "model.safetensors.index.json").exists()
    assert (t4 / "model.safetensors").read_bytes() == (other / "model.safetensors").read_bytes()
    assert len(writers) == 2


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


@pytest.mark.parametrize("earlier, now", [("40KB", "5GB"), ("5GB", "40KB"), ("40KB", "20KB")])
def test_four_bit_save_leaves_no_weights_of_an_earlier_export(tmp_path, monkeypatch, earlier, now):
    from transformers import AutoModelForCausalLM, LlamaForCausalLM
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")
    base, out = _tiny_llama_dir(str(tmp_path / "base")), tmp_path / "out"
    AutoModelForCausalLM.from_pretrained(base).save_pretrained(out, max_shard_size = earlier)
    model = _peft_model(base)
    model.config.quantization_config = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    monkeypatch.setattr(
        LlamaForCausalLM, "save_pretrained",
        functools.partialmethod(LlamaForCausalLM.save_pretrained, max_shard_size = now),
    )
    merge_and_overwrite_lora(
        lambda *a, **k: base, model, tokenizer = None, save_directory = str(out), save_method = "merged_4bit",
    )
    index = out / "model.safetensors.index.json"
    if now == "5GB": expected = {"model.safetensors"}
    else: expected = set(json.loads(index.read_text())["weight_map"].values())
    assert _shards_on_disk(str(out)) == expected
    assert index.exists() == (now != "5GB")
