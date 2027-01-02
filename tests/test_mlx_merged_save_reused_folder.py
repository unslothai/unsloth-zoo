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

import json
import sys
import types
from pathlib import Path

import pytest

ADAPTER = {
    name: name.encode() for name in (
        "adapter_config.json", "adapters.safetensors", "adapter_model.safetensors", "adapter_model.bin",
        "unsloth_base_precision.json", "unsloth_gguf.json", "frozen_tables.json", "mtp_head.safetensors", "mtp_head.json",
        "unsloth_lora_init.json",
    )
}
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


@pytest.fixture(autouse = True, scope = "module")
def _install_mlx_torch_shim():
    pytest.importorskip("torch")
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


@pytest.fixture
def save(monkeypatch):
    import unsloth_zoo.mlx.utils as mutils

    def run(folder, weights = ("model.safetensors",), source = None, error = None):
        def save_model_files(path, model, blocks):
            if error:
                raise error
            for name in weights:
                (path / name).write_text("new")
            index = {"weight_map": {str(i): name for i, name in enumerate(weights)}}
            (path / "model.safetensors.index.json").write_text(json.dumps(index))
            return set(weights)

        monkeypatch.setattr(mutils, "_save_model_files", save_model_files)
        fake = types.ModuleType("mlx_lm.utils")
        fake.dequantize_model = lambda model: model
        fake.create_model_card = lambda path, repo: None
        monkeypatch.setitem(sys.modules, "mlx_lm.utils", fake)
        model = types.SimpleNamespace(_src_path = source, named_modules = list)
        tokenizer = types.SimpleNamespace(save_pretrained = lambda path: None)
        mutils._write_merged_model(model, tokenizer, folder, False, False)

    return run


def _write(folder, files):
    folder.mkdir(parents = True, exist_ok = True)
    for name, data in files.items():
        (folder / name).write_bytes(data)


def _read(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


def test_an_earlier_adapter_is_moved_aside_each_time(save, tmp_path):
    for moved_to in ("lora_adapter_before_merge", "lora_adapter_before_merge_2"):
        _write(tmp_path, {**ADAPTER, "notes.txt": b"mine"})
        save(tmp_path)
        assert _read(tmp_path / moved_to) == ADAPTER
        assert not ADAPTER.keys() & _read(tmp_path).keys()
    assert _read(tmp_path)["notes.txt"] == b"mine"
    save(tmp_path)
    assert not (tmp_path / "lora_adapter_before_merge_3").exists()


@pytest.mark.skipif(sys.platform == "win32", reason = "Windows symlinks require developer mode")
def test_backup_preserves_relative_links(save, tmp_path):
    _write(tmp_path / "blobs", ADAPTER)
    folder = tmp_path / "snapshot"
    folder.mkdir()
    for name in ADAPTER.keys() - {"adapters.safetensors", "adapter_model.safetensors"}:
        (folder / name).symlink_to(Path("..") / "blobs" / name)
    (folder / "adapters.safetensors").symlink_to("adapter_model.safetensors")
    (folder / "adapter_model.safetensors").write_bytes(b"shared")
    save(folder)
    assert _read(folder / "lora_adapter_before_merge") == {
        **ADAPTER, "adapters.safetensors": b"shared", "adapter_model.safetensors": b"shared",
    }
    assert not ADAPTER.keys() & _read(folder).keys()


def test_a_failed_save_leaves_the_folder_as_it_was(save, tmp_path):
    files = {**ADAPTER, **dict.fromkeys(SHARDS, b"old")}
    _write(tmp_path, files)
    with pytest.raises(OSError, match = "disk full"):
        save(tmp_path, error = OSError("disk full"))
    assert _read(tmp_path) == files and not (tmp_path / "lora_adapter_before_merge").exists()


OWN = ("generation_config.json", "special_tokens_map.json", "chat_template.jinja", "tokenizer.model")


def test_another_models_stop_tokens_and_template_do_not_stay(save, tmp_path):
    base, out = tmp_path / "base", tmp_path / "out"
    _write(out, {**dict.fromkeys(OWN, b"old"), "notes.txt": b"mine"})
    save(out, source = "someone/a-model")
    assert dict.fromkeys(OWN, b"old").items() <= _read(out).items()
    _write(base, dict.fromkeys(OWN[:2], b"new"))
    save(out, source = str(base))
    left = _read(out)
    assert {name: left.get(name) for name in OWN} == {**dict.fromkeys(OWN[:2], b"new"), **dict.fromkeys(OWN[2:])}
    assert left["notes.txt"] == b"mine"
    _write(base, dict.fromkeys(OWN, b"same folder"))
    save(base, source = str(base))
    assert dict.fromkeys(OWN, b"same folder").items() <= _read(base).items()


def test_what_the_tokenizer_writes_wins_and_its_failure_keeps_the_old_files(save, tmp_path, monkeypatch):
    import unsloth_zoo.mlx.utils as mutils

    base, out = tmp_path / "base", tmp_path / "out"
    _write(base, dict.fromkeys(OWN, b"new"))
    _write(out, dict.fromkeys(OWN, b"old"))

    def fail(tokenizer, folder):
        raise OSError("disk full")

    monkeypatch.setattr(mutils, "_save_tokenizer", fail)
    with pytest.raises(OSError, match = "disk full"):
        save(out, source = str(base))
    assert dict.fromkeys(OWN, b"old").items() <= _read(out).items()
    monkeypatch.setattr(mutils, "_save_tokenizer", lambda tokenizer, folder: _write(folder, {OWN[1]: b"tokenizer's"}))
    save(out, source = str(base))
    assert {name: _read(out)[name] for name in OWN} == {**dict.fromkeys(OWN, b"new"), OWN[1]: b"tokenizer's"}


def test_files_of_the_source_folder_that_redirect_a_load_are_not_copied(save, tmp_path):
    _write(tmp_path / "base", {**ADAPTER, "hf_quant_config.json": b"{}", "generation_config.json": b"{}"})
    save(tmp_path / "out", source = str(tmp_path / "base"))
    copied = _read(tmp_path / "out")
    assert "generation_config.json" in copied and not {"adapter_config.json", "hf_quant_config.json"} & copied.keys()


@pytest.mark.parametrize("before, after", [
    (SHARDS, ("model.safetensors",)),
    (("model.safetensors",), SHARDS),
    (("model-00001-of-00003.safetensors", "model-00003-of-00003.safetensors"), SHARDS),
    (("model.safetensors-00001-of-00002.safetensors", "model-00001.safetensors", "model.tmp.safetensors"), SHARDS),
], ids = ["to_single", "to_shards", "fewer_shards", "other_spellings"])
def test_weights_of_an_earlier_save_are_removed(save, tmp_path, before, after):
    other = dict.fromkeys(("pytorch_model.bin", "model-vision.safetensors", "optimizer.safetensors", "a.gguf"), b"mine")
    _write(tmp_path, {**dict.fromkeys((*before, "hf_quant_config.json"), b"old"), **other})
    save(tmp_path, weights = after)
    left = _read(tmp_path)
    assert {name for name in left if name.startswith("model")} == {*after, "model.safetensors.index.json", "model-vision.safetensors"}
    assert "hf_quant_config.json" not in left and other.items() <= left.items()
