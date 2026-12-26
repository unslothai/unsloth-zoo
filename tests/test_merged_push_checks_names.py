# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A merged push uploads and deletes one shard after the other, so what needs all shards has to come before."""

import json
import os

import pytest
import torch
from safetensors.torch import load, save_file

import _merge_e2e_helpers as H
from test_merged_save_stacks_experts import _build, needs_v5
from unsloth_zoo import saving_utils

SHARDS = [f"model-{i:05}-of-00003.safetensors" for i in (1, 2, 3)]


@pytest.fixture
def uploaded(monkeypatch, tmp_path):
    """{name: bytes} of what reached the Hub."""
    from huggingface_hub import HfApi, ModelCard
    H.set_offline_cpu_env()
    files = {}

    def upload_file(self, *args, path_or_fileobj = None, path_in_repo = None, **kwargs):
        with open(path_or_fileobj, "rb") as f:
            files[path_in_repo] = f.read()

    def upload_folder(self, *args, folder_path = None, **kwargs):
        for name in os.listdir(folder_path):
            if os.path.isfile(os.path.join(folder_path, name)):
                upload_file(self, path_or_fileobj = os.path.join(folder_path, name), path_in_repo = name)

    monkeypatch.setattr(HfApi, "upload_file", upload_file)
    monkeypatch.setattr(HfApi, "upload_folder", upload_folder)
    monkeypatch.setattr(HfApi, "create_repo", lambda self, *args, **kwargs: "https://huggingface.co/someone/merged")
    monkeypatch.setattr(HfApi, "repo_info", lambda self, *args, **kwargs: type("Info", (), {"private": True})())
    monkeypatch.setattr(HfApi, "list_repo_files", lambda self, *args, **kwargs: [])
    monkeypatch.setattr(ModelCard, "push_to_hub", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(saving_utils, "_active_merge_device", lambda: "cpu")
    monkeypatch.setattr(saving_utils, "DEVICE_TYPE", "cpu")
    monkeypatch.chdir(tmp_path)
    return files


def _push(model, folder, low_disk = True):
    """Push `model` with a LoRA, merged into a 16-bit base with one tensor per expert in three shards."""
    from peft import LoraConfig, get_peft_model
    model.save_pretrained(folder / "dense")
    tensors = {}
    for name, x in H.read_safetensors_dir(str(folder / "dense")).items():
        prefix, _, leaf = name.rpartition(".")
        projections = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}.get(leaf)
        if projections is None or not prefix.endswith(".experts"):
            tensors[name] = x
            continue
        for e, expert in enumerate(x):
            for projection, part in zip(projections, expert.chunk(len(projections))):
                tensors[f"{prefix}.{e}.{projection}.weight"] = part.contiguous().clone()
    names = sorted(tensors)
    where = {name: SHARDS[i * 3 // len(names)] for i, name in enumerate(names)}
    (folder / "base").mkdir()
    for shard in SHARDS:
        save_file({n: tensors[n] for n in names if where[n] == shard}, folder / "base" / shard, metadata = {"format": "pt"})
    (folder / "base" / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": where}))
    (folder / "base" / "config.json").write_text((folder / "dense" / "config.json").read_text())
    layers = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.endswith("self_attn.q_proj") and "vision" not in n]
    saving_utils.merge_and_overwrite_lora(
        get_model_name = lambda *args, **kwargs: str(folder / "base"),
        model = get_peft_model(model, LoraConfig(r = 4, target_modules = layers)),
        tokenizer = None, save_directory = "someone/merged", save_method = "merged_16bit", output_dtype = torch.bfloat16,
        low_disk_space_usage = low_disk, push_to_hub = True, token = "hf_fake",
    )


def _tensors(files):
    return {name: x for file, data in files.items() if file.endswith(".safetensors") for name, x in load(data).items()}


@needs_v5
@pytest.mark.parametrize("low_disk", [True, False])
def test_a_push_has_the_experts_as_stacks(tmp_path, uploaded, low_disk):
    model = _build("gemma4")
    _push(model, tmp_path, low_disk)
    want, got = H.read_safetensors_dir(str(tmp_path / "dense")), _tensors(uploaded)
    assert got.keys() == want.keys() and all(torch.equal(got[name], x) for name, x in want.items())
    places = json.loads(uploaded["model.safetensors.index.json"])["weight_map"]
    assert places == {name: file for file in SHARDS for name in load(uploaded[file])}


@needs_v5
def test_names_are_checked_before_the_first_upload(tmp_path, monkeypatch, uploaded):
    seen = []

    def unreadable(names, model):
        seen.append(set(names))
        return ["layers.0.mlp.weight"], ["layers.0.other.weight"]

    monkeypatch.setattr(saving_utils, "names_transformers_cannot_read", unreadable)
    with pytest.raises(RuntimeError, match = "as random numbers"):
        _push(_build("qwen3_moe"), tmp_path)
    assert not _tensors(uploaded) and len(seen) == 1
    assert seen[0] == set(H.read_safetensors_dir(str(tmp_path / "base")))


@needs_v5
def test_a_packed_base_is_checked_with_the_uploaded_names(tmp_path, monkeypatch, uploaded):
    """Its own names differ from those of the 16-bit files."""
    monkeypatch.setattr(saving_utils, "has_single_experts", lambda *args: False)
    model, answers = _build("qwen3_moe"), iter([([], []), (["a.weight"], ["b.weight"])])
    monkeypatch.setattr(saving_utils, "names_transformers_cannot_read", lambda names, model: next(answers))
    with pytest.raises(RuntimeError, match = "someone/merged"):
        _push(model, tmp_path)
    assert _tensors(uploaded)


def _packed_base(monkeypatch, folder, family, kind, shards):
    """Writes a packed base with one tensor per expert and returns its model with a LoRA."""
    from peft import LoraConfig, get_peft_model
    import test_merged_save_stacks_experts as T
    if kind == "int4":
        from test_compressed_int_pack_merge import VARIANTS, _decompress, _group, _pack
        group = _group(VARIANTS["sym_g32"])

        def pack(weight):
            packed = _pack(weight, group)
            return packed, _decompress(packed, group)

        monkeypatch.setitem(T._KINDS, kind, (pack, "pack-quantized", group["weights"]))
    elif kind == "gptq":
        from test_gptq_awq_merge import VARIANTS, _pack
        quant, how = VARIANTS["gptq_int4_asym"]
        monkeypatch.setitem(T._KINDS, kind, (lambda weight: _pack(weight.shape, 0, **how), "", {}))
    model = _build(family)
    T._quantized(model, str(folder), kind, shards)
    if kind == "gptq":
        config = json.loads((folder / "quantized" / "config.json").read_text())
        (folder / "quantized" / "config.json").write_text(json.dumps({**config, "quantization_config": quant}))
    stacks = [n for n, _ in model.named_parameters() if n.endswith((".experts.gate_up_proj", ".experts.down_proj"))]
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"], target_parameters = stacks))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".lora_" in name:
                param.normal_(std = 0.05)
    return model


@needs_v5
@pytest.mark.parametrize("shards", [1, 3])
@pytest.mark.parametrize("family", ["qwen3_moe", "gemma4"])
@pytest.mark.parametrize("kind", ["int4", "gptq", "nvfp4", "fp8"])
def test_a_push_from_a_packed_base_is_the_local_save(tmp_path, monkeypatch, uploaded, family, kind, shards):
    model = _packed_base(monkeypatch, tmp_path, family, kind, shards)
    for push in (False, True):
        saving_utils.merge_and_overwrite_lora(
            get_model_name = lambda *args, **kwargs: str(tmp_path / "quantized"), model = model, tokenizer = None,
            save_directory = "someone/merged" if push else str(tmp_path / "local"), save_method = "merged_16bit",
            output_dtype = torch.bfloat16, low_disk_space_usage = push, push_to_hub = push, token = "hf_fake",
        )
    want, got = H.read_safetensors_dir(str(tmp_path / "local")), _tensors(uploaded)
    assert got.keys() == want.keys() and all(torch.equal(got[name], x) for name, x in want.items())
