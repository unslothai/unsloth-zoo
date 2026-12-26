# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from unsloth_zoo.cpu import loader, modelopt
from unsloth_zoo.empty_model import _resolve_safetensors_index
from unsloth_zoo.frozen_table_store import resolve_tensor_locations
from unsloth_zoo.speculative.mtp import load_mtp_state_dict


def _folder(tmp_path, outside_name):
    folder = tmp_path / "model"
    folder.mkdir()
    save_file({"a.weight": torch.zeros(2)}, str(folder / "model.safetensors"))
    save_file({"b.weight": torch.zeros(2)}, str(folder / "extra.safetensors"))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "a.weight": "model.safetensors", "b.weight": "extra.safetensors", "c.weight": outside_name}}))
    return folder


@pytest.mark.parametrize("kind", ["parent", "absolute"])
def test_index_cannot_open_a_file_outside_the_folder(tmp_path, kind):
    outside = tmp_path / "outside.safetensors"
    save_file({"c.weight": torch.ones(2)}, str(outside))
    folder = _folder(tmp_path, "../outside.safetensors" if kind == "parent" else str(outside))
    files = modelopt._shards_of(str(folder / "model.safetensors"))
    assert sorted(modelopt._Checkpoint(files, safe_open).tensors) == ["a.weight", "b.weight"]


@pytest.mark.parametrize("name", ["\\\\host\\share\\x.safetensors", "//host/share/x.safetensors", "C:\\x.safetensors"])
def test_index_cannot_name_a_network_share_or_drive(tmp_path, name):
    folder = _folder(tmp_path, name)
    files = modelopt._shards_of(str(folder / "model.safetensors"))
    assert [os.path.basename(f) for f in files] == ["extra.safetensors", "model.safetensors"]


def test_subfolder_shards_are_kept(tmp_path):
    folder = _folder(tmp_path, "part/c.safetensors")
    files = modelopt._shards_of(str(folder / "model.safetensors"))
    assert os.path.join(str(folder), "part/c.safetensors") in files and len(files) == 3


def _sharded(tmp_path, shard, key = "mtp.x.weight", tensor = torch.ones(2)):
    folder = tmp_path / "sharded"
    (folder / "part").mkdir(parents = True)
    target = folder / shard
    save_file({key: tensor}, str(target))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: shard}}))
    return str(folder)


@pytest.mark.parametrize("kind", ["parent", "absolute"])
@pytest.mark.parametrize("reader", ["experts", "table", "mtp"])
def test_other_index_readers_refuse_a_file_outside_the_folder(tmp_path, reader, kind):
    folder = _sharded(tmp_path, "../outside.safetensors" if kind == "parent" else str(tmp_path / "outside.safetensors"))
    if reader == "experts":
        assert _resolve_safetensors_index(folder) is None
    elif reader == "table":
        with pytest.raises(KeyError):
            resolve_tensor_locations(folder, names = ["mtp.x.weight"])
    else:
        with pytest.raises(FileNotFoundError):
            load_mtp_state_dict(folder)


@pytest.mark.parametrize("shard, found", [("../outside.safetensors", False), (None, False), ("part/x.safetensors", True)])
def test_cpu_loader_reads_only_shards_inside_the_folder(tmp_path, shard, found):
    key = "model.table.weight"
    folder = _sharded(tmp_path, shard or str(tmp_path / "outside.safetensors"), key, torch.ones(64, 4, dtype = torch.bfloat16))
    assert (loader._checkpoint_tensor(folder, key) is not None) == found
    model = torch.nn.Module()
    model.table = torch.nn.Embedding(64, 4, _weight = torch.ones(64, 4, dtype = torch.bfloat16)).requires_grad_(False)
    model.table._unsloth_bf16_table = True
    assert loader._map_cached_tables(model, folder, None) == int(found)


def test_hub_cache_is_not_asked_for_a_name_outside_the_repo(tmp_path, monkeypatch):
    import huggingface_hub
    index = os.path.join(_sharded(tmp_path, "../outside.safetensors"), "model.safetensors.index.json")
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, **k: asked.append(name) or index)
    assert _resolve_safetensors_index("org/repo") is None
    assert asked == ["model.safetensors.index.json"]


def test_other_index_readers_keep_subfolder_shards(tmp_path):
    folder = _sharded(tmp_path, "part/x.safetensors")
    path = os.path.join(folder, "part/x.safetensors")
    assert _resolve_safetensors_index(folder) == {"mtp.x.weight": path}
    assert resolve_tensor_locations(folder, names = ["mtp.x.weight"])["mtp.x.weight"].path == os.path.realpath(path)
    assert load_mtp_state_dict(folder)[0]["x.weight"].tolist() == [1, 1]


def test_reading_a_shard_does_not_import_the_saving_code(tmp_path):
    code = ("import sys; from unsloth_zoo.cpu import loader; assert loader._checkpoint_tensor(sys.argv[1], 'mtp.x.weight') is not None; "
            "assert 'unsloth_zoo.saving_utils' not in sys.modules")
    env = {**os.environ, "UNSLOTH_FORCE_CPU": "1", "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
    subprocess.run([sys.executable, "-c", code, _sharded(tmp_path, "part/x.safetensors")], env = env, check = True)
