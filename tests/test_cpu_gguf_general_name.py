# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""llama.cpp names a GGUF after the folder that it converts: that has to be the user's folder."""

import os
import tempfile
from types import SimpleNamespace

import pytest

from unsloth_zoo import llama_cpp
from unsloth_zoo.cpu import loader


@pytest.fixture
def export(tmp_path_factory, monkeypatch):
    seen = []
    temporary = tmp_path_factory.mktemp("temporary")
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))

    def save_merged(model, folder, *args, **kwargs):
        os.makedirs(folder)
        open(os.path.join(folder, "config.json"), "w").close()

    def convert(model_name, input_folder, quantization_type, **kwargs):
        assert os.listdir(input_folder) == ["config.json"]
        # A killed export runs no cleanup, so the merged model may not move meanwhile.
        assert os.listdir(os.path.join(os.path.dirname(model_name), "merged_16bit")) == ["config.json"]
        seen.append(os.path.basename(os.path.abspath(input_folder)))
        if quantization_type == "f32":
            raise KeyboardInterrupt
        output = f"{model_name}.{quantization_type.upper()}.gguf"
        open(output, "w").close()
        return [output], False

    monkeypatch.setattr(loader, "_save_merged", save_merged)
    monkeypatch.setattr(loader, "_patched_converter", lambda converter: converter)
    monkeypatch.setattr(loader, "_loaded_remote_code", lambda *args: False)
    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda **kwargs: ("quantizer", "converter"))
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    monkeypatch.setattr(llama_cpp, "quantize_gguf", lambda first, target, *args, **kwargs: open(target, "w").close())
    yield seen, lambda folder, methods: loader._save_gguf(SimpleNamespace(), folder, None, methods, None)
    assert os.listdir(temporary) == []


@pytest.mark.parametrize("folder", ["my-llama-7b", "out/Phi-3-mine/", "merged_16bit", ".", "mein Modell ü 模型"])
def test_the_converted_folder_has_the_name_of_the_users(tmp_path, monkeypatch, export, folder):
    monkeypatch.chdir(tmp_path)
    seen, save = export
    files = save(folder, ["q4_k_m", "f16"])
    assert seen == [os.path.basename(os.path.abspath(folder))] * 2
    assert len(files) == 2 and all(os.path.isfile(file) for file in files)
    assert os.listdir(os.path.join(folder, "merged_16bit")) == ["config.json"]
    assert not [name for name in os.listdir(folder) if name.startswith(".")]


def test_without_symlink_rights(tmp_path, monkeypatch, export):
    def refuse(*args, **kwargs):
        raise OSError("no rights")

    monkeypatch.setattr(os, "symlink", refuse)
    seen, save = export
    assert len(save(str(tmp_path / "model"), ["bf16"])) == 1
    assert seen == ["model" if os.name == "nt" else "merged_16bit"]
    assert os.listdir(tmp_path / "model" / "merged_16bit") == ["config.json"]


def test_a_stopped_conversion_leaves_the_merged_model_in_its_place(tmp_path, export):
    seen, save = export
    with pytest.raises(KeyboardInterrupt):
        save(str(tmp_path / "model"), ["f32"])
    assert seen == ["model"]
    assert os.listdir(tmp_path / "model") == ["merged_16bit"]
    assert os.listdir(tmp_path / "model" / "merged_16bit") == ["config.json"]
