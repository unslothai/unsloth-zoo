# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""llama.cpp names a GGUF after the folder that it converts: that has to be the user's folder."""

import os
from types import SimpleNamespace

import pytest

from unsloth_zoo import llama_cpp
from unsloth_zoo.cpu import loader


@pytest.fixture
def export(monkeypatch):
    seen = []

    def save_merged(model, folder, *args, **kwargs):
        os.makedirs(folder)
        open(os.path.join(folder, "config.json"), "w").close()

    def convert(model_name, input_folder, quantization_type, **kwargs):
        assert os.listdir(input_folder) == ["config.json"]
        seen.append(os.path.basename(os.path.abspath(input_folder)))
        if quantization_type == "f32":
            raise RuntimeError("failed")
        output = f"{model_name}.{quantization_type.upper()}.gguf"
        open(output, "w").close()
        return [output], False

    monkeypatch.setattr(loader, "_save_merged", save_merged)
    monkeypatch.setattr(loader, "_patched_converter", lambda converter: converter)
    monkeypatch.setattr(loader, "_loaded_remote_code", lambda *args: False)
    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda **kwargs: ("quantizer", "converter"))
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    monkeypatch.setattr(llama_cpp, "quantize_gguf", lambda first, target, *args, **kwargs: open(target, "w").close())
    return seen, lambda folder, methods: loader._save_gguf(SimpleNamespace(), folder, None, methods, None)


@pytest.mark.parametrize("folder", ["my-llama-7b", "out/Phi-3-mine/", "merged_16bit", "."])
def test_the_converted_folder_has_the_name_of_the_users(tmp_path, monkeypatch, export, folder):
    monkeypatch.chdir(tmp_path)
    seen, save = export
    files = save(folder, ["q4_k_m", "f16"])
    assert seen == [os.path.basename(os.path.abspath(folder))] * 2
    assert len(files) == 2 and all(os.path.isfile(file) for file in files)
    assert os.listdir(os.path.join(folder, "merged_16bit")) == ["config.json"]
    assert not [name for name in os.listdir(folder) if name.startswith(".")]


def test_a_failed_conversion_leaves_the_merged_model_in_its_place(tmp_path, export):
    seen, save = export
    with pytest.raises(RuntimeError, match = "failed"):
        save(str(tmp_path / "model"), ["f32"])
    assert seen == ["model"]
    assert os.listdir(tmp_path / "model") == ["merged_16bit"]
    assert os.listdir(tmp_path / "model" / "merged_16bit") == ["config.json"]
